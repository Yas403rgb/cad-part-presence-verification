"""Problem 2 prototype: location and dimension check for PRESENT fasteners.

IMPORTANT LIMITATION: everything here lives in the 2-D image plane under one CAD->photo homography.
That is exact only for points on the plane the homography was fitted to (the front face). A production
system must use a calibrated camera and the 6-DoF CAD pose (PnP / render-and-compare), see
docs/ARCHITECTURE.md. This prototype shows the measurement logic and the reporting, not metrology.

Per present small part:
  expected  = CAD part warped by the global homography (no local snap): centre + equivalent diameter
  measured  = the part segmented in the photo itself: dominant circle (Hough) near the expected
              place, radius within +-40 % of expected; fallback = the local-snap position
  scale     = px per mm from the hex heads' across-flats (ISO: M10 -> 16 mm, M8 -> 13 mm)
  flags     = LOCATION_DEVIATION if centre offset > location_tol_mm,
              DIMENSION_DEVIATION if |diameter ratio - 1| > dimension_tol_frac
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

from .config import Config
from .registration import warp_mask


def _equiv(mask: np.ndarray):
    """Centre and equivalent diameter of the FILLED outline (a washer ring is filled to a disc)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (x, y), r = cv2.minEnclosingCircle(c)
    x0, y0, w, h = cv2.boundingRect(c)
    return {"cx": float(x), "cy": float(y), "diam": 2.0 * float(r), "w": float(w), "h": float(h),
            "area": float(cv2.contourArea(c))}


def _across_flats_px(mask: np.ndarray) -> float:
    """Regular hexagon: area = (sqrt(3)/2) * s^2 with s = across-flats."""
    a = float(mask.sum())
    return math.sqrt(2.0 * a / math.sqrt(3.0))


def _thread_size(name: str) -> str | None:
    m = re.search(r"\bM(\d+)", name.replace("_", " "), re.I)
    return f"M{m.group(1)}" if m else None


def px_per_mm(res, cfg: Config) -> tuple[float | None, str]:
    """Scale from every PRESENT hex head (nut/bolt) in the image; median for robustness."""
    vals = []
    for p in res.case.visible_parts:
        if p.category not in ("nut", "bolt") or res.decisions[p.value]["status"] != "PRESENT":
            continue
        m = warp_mask(res.case.masks[p.value], res.reg.H, res.case.real.shape[:2])
        if m.sum() < 200:
            continue
        e = _equiv(m)
        if e is None or max(e["w"], e["h"]) / max(1.0, min(e["w"], e["h"])) > 1.6:
            continue  # edge-on slivers are not usable as rulers
        size = _thread_size(p.name) or "default"
        af_mm = cfg.across_flats_mm.get(size, cfg.across_flats_mm["default"])
        vals.append(_across_flats_px(m) / af_mm)
    if not vals:
        return None, "no usable hex head"
    return float(np.median(vals)), f"median of {len(vals)} hex heads (across-flats ISO 4032/4017)"


def _measure_circle(gray: np.ndarray, cx: float, cy: float, diam: float):
    r = diam / 2
    a, b = int(max(0, cx - 1.8 * r)), int(max(0, cy - 1.8 * r))
    crop = gray[b:int(cy + 1.8 * r), a:int(cx + 1.8 * r)]
    if crop.size == 0:
        return None
    crop = cv2.GaussianBlur(crop, (5, 5), 0)
    circles = cv2.HoughCircles(crop, cv2.HOUGH_GRADIENT, 1.2, r, param1=80, param2=20,
                               minRadius=int(0.6 * r), maxRadius=int(1.4 * r))
    if circles is None:
        return None
    c = circles[0]
    d = np.hypot(c[:, 0] + a - cx, c[:, 1] + b - cy)
    ok = d < 0.6 * r
    if not ok.any():
        return None
    # Prefer the circle closest in size to the expectation among those near the expected centre.
    j = int(np.argmin(np.where(ok, np.abs(c[:, 2] - r), np.inf)))
    return float(c[j, 0] + a), float(c[j, 1] + b), float(2 * c[j, 2])


def geometry_check(res, cfg: Config) -> dict[int, dict]:
    case, H = res.case, res.reg.H
    shape = case.real.shape[:2]
    gray = cv2.cvtColor(case.real, cv2.COLOR_BGR2GRAY)
    ppm, scale_note = px_per_mm(res, cfg)
    out: dict[int, dict] = {}
    for p in case.visible_parts:
        if p.is_large or res.decisions[p.value]["status"] != "PRESENT":
            continue
        exp = _equiv(warp_mask(case.masks[p.value], H, shape))
        if exp is None:
            continue
        elong = max(exp["w"], exp["h"]) / max(1.0, min(exp["w"], exp["h"]))
        meas = _measure_circle(gray, exp["cx"], exp["cy"], exp["diam"]) if elong < 1.6 else None
        if meas is not None:
            mx, my, md = meas
            method = "hough circle in photo"
        else:
            dx, dy = res.refined[p.value]["offset"]
            mx, my, md = exp["cx"] + dx, exp["cy"] + dy, None
            method = "local snap offset (no circle found / not round)"
        off_px = math.hypot(mx - exp["cx"], my - exp["cy"])
        r = {"expected_centre_px": [round(exp["cx"], 1), round(exp["cy"], 1)],
             "measured_centre_px": [round(mx, 1), round(my, 1)],
             "offset_px": round(off_px, 2), "method": method,
             "expected_diam_px": round(exp["diam"], 1), "measured_diam_px": None if md is None else round(md, 1)}
        flags = []
        if ppm:
            r["offset_mm"] = round(off_px / ppm, 2)
            if r["offset_mm"] > cfg.location_tol_mm:
                flags.append("LOCATION_DEVIATION")
        if md is not None:
            ratio = md / exp["diam"]
            r["diam_ratio"] = round(ratio, 3)
            r["area_ratio"] = round(ratio ** 2, 3)
            r["bbox_w_ratio"] = round(md / exp["w"], 3)
            r["bbox_h_ratio"] = round(md / exp["h"], 3)
            if ppm:
                r["expected_diam_mm"] = round(exp["diam"] / ppm, 1)
                r["measured_diam_mm"] = round(md / ppm, 1)
            if abs(ratio - 1) > cfg.dimension_tol_frac:
                flags.append("DIMENSION_DEVIATION")
        r["flags"] = flags or ["OK"]
        r["px_per_mm"] = None if ppm is None else round(ppm, 3)
        r["scale_source"] = scale_note
        out[p.value] = r
    return out


def draw_geometry(res, cfg: Config) -> np.ndarray:
    from .visualize import _to_cv, _to_pil, font, header_bar, label
    from PIL import ImageDraw
    img = res.case.real.copy()
    geo = getattr(res, "geometry", {}) or {}
    th = 2
    for v, g in geo.items():
        ex, ey = g["expected_centre_px"]
        mx, my = g["measured_centre_px"]
        bad = g["flags"] != ["OK"]
        col = (40, 40, 235) if bad else (60, 200, 60)
        cv2.circle(img, (int(ex), int(ey)), int(g["expected_diam_px"] / 2), (255, 255, 0), 1, cv2.LINE_AA)
        if g["measured_diam_px"]:
            cv2.circle(img, (int(mx), int(my)), int(g["measured_diam_px"] / 2), col, th, cv2.LINE_AA)
        # Arrow exaggerated x5 so a few-px offset is visible; the label gives the true value.
        tip = (int(ex + 5 * (mx - ex)), int(ey + 5 * (my - ey)))
        cv2.arrowedLine(img, (int(ex), int(ey)), tip, (0, 0, 0), th + 2, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(img, (int(ex), int(ey)), tip, col, th, cv2.LINE_AA, tipLength=0.25)
    pil = _to_pil(img)
    d = ImageDraw.Draw(pil)
    f = font(15, True)
    for v, g in geo.items():
        ex, ey = g["expected_centre_px"]
        mm = f"{g['offset_mm']:.1f} mm" if "offset_mm" in g else f"{g['offset_px']:.0f} px"
        dr = f", d x{g['diam_ratio']:.2f}" if "diam_ratio" in g else ""
        flag = "" if g["flags"] == ["OK"] else "  " + "/".join(x.split("_")[0] for x in g["flags"])
        txt = f"{v}: {mm}{dr}{flag}"
        tw = d.textbbox((0, 0), txt, font=f)[2]
        r = g["expected_diam_px"] / 2
        # Washers left / heads right, so a stack's two labels never collide.
        cat = next((q.category for q in res.case.parts if q.value == v), "")
        xy = (int(ex - r - tw - 14), int(ey + 4)) if cat == "washer" else (int(ex + r + 4), int(ey - 22))
        label(d, (max(0, xy[0]), max(0, xy[1])), txt, f, border=(235, 40, 40) if flag else (60, 200, 60))
    out = _to_cv(pil)
    ppm = next((g["px_per_mm"] for g in geo.values() if g.get("px_per_mm")), None)
    hdr = header_bar(out.shape[1], f"Geometry check (2-D prototype) - {res.case.case_id} | scale "
                     f"{'%.2f px/mm' % ppm if ppm else 'n/a'} | cyan = CAD expected, green/red = measured, "
                     f"arrow x5 | tol {cfg.location_tol_mm} mm / {cfg.dimension_tol_frac:.0%}", 44, (28, 28, 28), 18)
    return np.vstack([hdr, out])
