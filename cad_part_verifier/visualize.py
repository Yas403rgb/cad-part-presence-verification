"""All output images. cv2 draws anti-aliased geometry; PIL draws text (TrueType, dark label boxes)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .registration import warp_mask, cad_object_mask

# BGR
COL = {"PRESENT": (60, 200, 60), "ABSENT": (40, 40, 235), "UNCERTAIN": (0, 170, 255),
       "NOT_VISIBLE_IN_CAD_VIEW": (160, 160, 160)}
RGB = {k: (v[2], v[1], v[0]) for k, v in COL.items()}
STATUS_ORDER = {"ABSENT": 0, "UNCERTAIN": 1, "PRESENT": 2, "NOT_VISIBLE_IN_CAD_VIEW": 3}


# --------------------------------------------------------------------------------------------
# Fonts / text
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=32)
def font(size: int, bold: bool = False):
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "segoeuib.ttf"] if bold
             else ["DejaVuSans.ttf", "arial.ttf", "segoeui.ttf"])
    try:
        import matplotlib
        mp = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        names = [str(mp / n) for n in names if (mp / n).exists()] + names
    except Exception:
        pass
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def text_size(draw: ImageDraw.ImageDraw, s: str, f) -> tuple[int, int]:
    b = draw.textbbox((0, 0), s, font=f)
    return b[2] - b[0], b[3] - b[1]


def label(draw, xy, s, f, fg=(255, 255, 255), bg=(20, 20, 20), border=None, pad=4, anchor="lt"):
    w, h = text_size(draw, s, f)
    x, y = xy
    if anchor == "c":
        x, y = x - w // 2 - pad, y - h // 2 - pad
    box = [x, y, x + w + 2 * pad, y + h + 2 * pad + 2]
    draw.rounded_rectangle(box, radius=4, fill=bg, outline=border, width=2 if border else 0)
    draw.text((x + pad, y + pad - 1), s, font=f, fill=fg)
    return box


# --------------------------------------------------------------------------------------------
# Primitive drawing
# --------------------------------------------------------------------------------------------
def dashed_rect(img, p0, p1, color, th, dash=14):
    x0, y0 = p0
    x1, y1 = p1
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, L, 2 * dash):
            e = min(L, s + dash)
            pa = (int(a[0] + (b[0] - a[0]) * s / L), int(a[1] + (b[1] - a[1]) * s / L))
            pb = (int(a[0] + (b[0] - a[0]) * e / L), int(a[1] + (b[1] - a[1]) * e / L))
            cv2.line(img, pa, pb, color, th, cv2.LINE_AA)


def contour(img, mask, color, th, fill_alpha=0.0):
    m = mask.astype(np.uint8)
    if fill_alpha > 0:
        over = img.copy()
        over[m > 0] = color
        cv2.addWeighted(over, fill_alpha, img, 1 - fill_alpha, 0, img)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.drawContours(img, cnts, -1, color, th, cv2.LINE_AA)


def bbox_of(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def brighten_cad(cad: np.ndarray) -> np.ndarray:
    """The render is very dark; lift it for display only (gamma on V)."""
    hsv = cv2.cvtColor(cad, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 2] = 255.0 * (hsv[..., 2] / 255.0) ** 0.55
    return cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


# --------------------------------------------------------------------------------------------
# Per-case panel: CAD | Real, annotated
# --------------------------------------------------------------------------------------------
def _crop_box(mask, shape, margin=0.10):
    x0, y0, x1, y1 = bbox_of(mask)
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    return max(0, x0 - mx), max(0, y0 - my), min(shape[1], x1 + mx), min(shape[0], y1 + my)


def annotate_pair(res, statuses: set[str] | None = None, show_large: bool = True, out_height: int = 1100):
    """Return (CAD_annotated, Real_annotated) cropped to the object and scaled to the same height.

    statuses: which statuses to draw (None = all). Large parts are drawn as a thin outline only so they
    do not hide the fasteners.
    """
    case, reg = res.case, res.reg
    cad = brighten_cad(case.cad)
    real = case.real.copy()
    shape = real.shape[:2]
    obj_cad = cad_object_mask(case.cad)
    obj_real = warp_mask(obj_cad, reg.H, shape)
    cb, rb = _crop_box(obj_cad, case.cad.shape[:2]), _crop_box(obj_real, shape)
    s_c = out_height / (cb[3] - cb[1])
    s_r = out_height / (rb[3] - rb[1])

    def prep(img, box, s):
        crop = img[box[1]:box[3], box[0]:box[2]]
        return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)

    def tf(mask, box, s):
        m = mask[box[1]:box[3], box[0]:box[2]].astype(np.uint8) * 255
        return cv2.resize(m, (int(round(m.shape[1] * s)), int(round(m.shape[0] * s))),
                          interpolation=cv2.INTER_LINEAR) >= 128

    A, B = prep(cad, cb, s_c), prep(real, rb, s_r)
    th = max(2, out_height // 380)
    items = []
    for p in sorted(case.visible_parts, key=lambda p: (not p.is_large, STATUS_ORDER[res.decisions[p.value]["status"]])):
        d = res.decisions[p.value]
        st = d["status"]
        if statuses is not None and st not in statuses:
            continue
        if p.is_large and not show_large:
            continue
        col = COL[st]
        mc = tf(case.masks[p.value], cb, s_c)
        if not mc.any():
            continue
        if p.is_large:
            contour(A, mc, col, max(1, th - 1))
        else:
            contour(A, mc, col, th, fill_alpha=0.28 if st != "PRESENT" else 0.18)
        r = res.refined.get(p.value)
        if st == "ABSENT" or r is None:
            # Draw where the CAD says the part should be (global homography, no local snap).
            mr = tf(warp_mask(case.masks[p.value], reg.H, shape), rb, s_r)
        else:
            mr = tf(r["mask_real"], rb, s_r)
        if mr.any():
            if st == "PRESENT":
                contour(B, mr, col, max(1, th - 1) if p.is_large else th, 0.0 if p.is_large else 0.15)
            else:
                x0, y0, x1, y1 = bbox_of(mr)
                g = max(6, th * 3)
                dashed_rect(B, (x0 - g, y0 - g), (x1 + g, y1 + g), (0, 0, 0), th + 2)
                dashed_rect(B, (x0 - g, y0 - g), (x1 + g, y1 + g), col, th)
        items.append((p, st, d, mc, mr))

    # Text pass (PIL)
    pa, pb = _to_pil(A), _to_pil(B)
    da, db = ImageDraw.Draw(pa), ImageDraw.Draw(pb)
    fid = font(max(14, out_height // 48), bold=True)
    fmiss = font(max(13, out_height // 55), bold=True)
    placed_a, placed_b = [], []
    for p, st, d, mc, mr in items:
        if p.is_large:
            continue
        for draw, m, placed, side in ((da, mc, placed_a, "cad"), (db, mr, placed_b, "real")):
            if not m.any():
                continue
            text = str(p.value)
            if side == "real" and st == "ABSENT":
                text = f"{p.value} MISSING: {p.display_name}"
            elif side == "real" and st == "UNCERTAIN":
                text = f"{p.value} UNCERTAIN"
            f = fmiss if len(text) > 3 else fid
            box = _place(draw, m, text, f, placed, draw.im.size)
            label(draw, box[:2], text, f, fg=(255, 255, 255), bg=(15, 15, 15), border=RGB[st])
            placed.append(box)
    # Large-part ids in a corner of their outline
    for p, st, d, mc, mr in items:
        if not p.is_large:
            continue
        for draw, m, placed in ((da, mc, placed_a), (db, mr, placed_b)):
            if m.any():
                x0, y0, x1, y1 = bbox_of(m)
                f = fmiss
                text = f"{p.value} {p.display_name}"
                w, h = text_size(draw, text, f)
                xy = (x0 + 6, max(0, y0 + 6))
                box = (xy[0], xy[1], xy[0] + w + 8, xy[1] + h + 10)
                if any(_overlap(box, q) for q in placed):
                    xy = (x0 + 6, y1 - h - 16)
                label(draw, xy, text, f, bg=(15, 15, 15), border=RGB[st])
    return _to_cv(pa), _to_cv(pb)


def _overlap(a, b, pad=3):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _place(draw, mask, text, f, placed, size):
    """Try positions around the part (right, left, above, below, diagonals) avoiding earlier labels."""
    w, h = text_size(draw, text, f)
    w, h = w + 8, h + 10
    x0, y0, x1, y1 = bbox_of(mask)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cands = [(cx - w // 2, cy - h // 2), (x1 + 4, cy - h // 2), (x0 - w - 4, cy - h // 2), (cx - w // 2, y0 - h - 4),
             (cx - w // 2, y1 + 4), (x1 + 4, y0 - h), (x0 - w - 4, y0 - h), (x1 + 4, y1), (x0 - w - 4, y1)]
    W, Hh = size
    best = None
    for (x, y) in cands:
        x, y = int(min(max(0, x), W - w)), int(min(max(0, y), Hh - h))
        box = (x, y, x + w, y + h)
        if not any(_overlap(box, q) for q in placed):
            return box
        best = best or box
    return best


def header_bar(width: int, text: str, height: int = 54, bg=(28, 28, 28), size: int = 26, bold=True) -> np.ndarray:
    img = Image.new("RGB", (width, height), bg[::-1])
    d = ImageDraw.Draw(img)
    f = font(size, bold=bold)
    w, h = text_size(d, text, f)
    d.text((16, (height - h) // 2 - 2), text, font=f, fill=(255, 255, 255))
    return _to_cv(img)


def summary_text(res) -> str:
    c = res.counts()
    return (f"Case: {res.case.case_id}  |  Visible parts: {c['visible']}  |  Present: {c['PRESENT']}  |  "
            f"Absent: {c['ABSENT']}  |  Uncertain: {c['UNCERTAIN']}  |  Not visible in CAD view: {c['NOT_VISIBLE_IN_CAD_VIEW']}")


def table_panel(res, width: int, row_h: int = 30, title: bool = True, max_rows: int | None = None) -> np.ndarray:
    parts = sorted(res.case.parts, key=lambda p: (STATUS_ORDER[res.decisions[p.value]["status"]], p.value))
    vis = [p for p in parts if res.decisions[p.value]["status"] != "NOT_VISIBLE_IN_CAD_VIEW"]
    hid = [p for p in parts if res.decisions[p.value]["status"] == "NOT_VISIBLE_IN_CAD_VIEW"]
    if max_rows:
        vis = vis[:max_rows]
    f = font(max(12, row_h // 2), False)
    fb = font(max(12, row_h // 2), True)
    if width >= 640:
        cols = [("ID", 0.06), ("Part", 0.34), ("Category", 0.15), ("Status", 0.27), ("p(present)", 0.18)]
    else:  # narrow panel: drop the category column rather than overlap text
        cols = [("ID", 0.08), ("Part", 0.42), ("Status", 0.30), ("p", 0.20)]
    hid_txt = "Not visible in CAD view (cannot be verified from this viewpoint): " + \
              ", ".join(p.display_name for p in hid) if hid else ""
    # wrap the hidden-part line
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines, cur = [], ""
    for word in hid_txt.split(" "):
        t = (cur + " " + word).strip()
        if text_size(tmp, t, f)[0] > width - 24:
            lines.append(cur)
            cur = word
        else:
            cur = t
    if cur:
        lines.append(cur)
    height = row_h * (len(vis) + 1) + 12 + len(lines) * (row_h - 6) + 10
    img = Image.new("RGB", (width, height), (245, 245, 245))
    d = ImageDraw.Draw(img)
    x = 10
    for name, frac in cols:
        d.text((x, 8), name, font=fb, fill=(30, 30, 30))
        x += int(frac * (width - 20))
    d.line([(10, row_h + 2), (width - 10, row_h + 2)], fill=(120, 120, 120), width=2)
    for i, p in enumerate(vis):
        dec = res.decisions[p.value]
        y = row_h * (i + 1) + 8
        if i % 2 == 0:
            d.rectangle([6, y - 3, width - 6, y + row_h - 5], fill=(232, 232, 232))
        st = dec["status"]
        pv = "-" if dec.get("p_present") is None else f"{dec['p_present']:.2f}"
        vals = {"ID": str(p.value), "Part": p.display_name, "Category": p.category, "Status": st,
                "p(present)": pv, "p": pv}
        x = 10
        for name, frac in cols:
            v = vals[name]
            if name == "Status":
                d.rounded_rectangle([x - 2, y - 2, x + text_size(d, v, fb)[0] + 8, y + row_h - 8], radius=4,
                                    fill=RGB[st])
                d.text((x + 3, y), v, font=fb, fill=(255, 255, 255))
            else:
                d.text((x, y), v, font=f, fill=(20, 20, 20))
            x += int(frac * (width - 20))
    y = row_h * (len(vis) + 1) + 14
    for ln in lines:
        d.text((10, y), ln, font=f, fill=(90, 90, 90))
        y += row_h - 6
    return _to_cv(img)


def legend_strip(width: int, height: int = 40) -> np.ndarray:
    img = Image.new("RGB", (width, height), (245, 245, 245))
    d = ImageDraw.Draw(img)
    f = font(17, True)
    x = 14
    for st, txt in (("PRESENT", "PRESENT (contour on both sides)"), ("ABSENT", "ABSENT (red on CAD, dashed box where it should be on Real)"),
                    ("UNCERTAIN", "UNCERTAIN (needs human review)")):
        d.rounded_rectangle([x, 11, x + 22, 29], radius=3, fill=RGB[st])
        d.text((x + 30, 10), txt, font=f, fill=(30, 30, 30))
        x += 40 + text_size(d, txt, f)[0] + 20
    return _to_cv(img)


def side_by_side(res, statuses=None, title_extra: str = "", out_height: int = 1000, with_table=True) -> np.ndarray:
    A, B = annotate_pair(res, statuses, out_height=out_height)
    gap = np.full((out_height, 12, 3), 255, np.uint8)
    hdrA = header_bar(A.shape[1], "CAD render (brightened for display)", 40, (60, 60, 60), 20)
    hdrB = header_bar(B.shape[1], "Real photo", 40, (60, 60, 60), 20)
    body = np.hstack([np.vstack([hdrA, A]), np.vstack([np.full((40, 12, 3), 255, np.uint8), gap]),
                      np.vstack([hdrB, B])])
    W = body.shape[1]
    parts = [header_bar(W, summary_text(res) + title_extra, 54, (28, 28, 28), 22), legend_strip(W), body]
    if with_table:
        parts.append(table_panel(res, W))
    return np.vstack(parts)


def absent_tiles(res, tile: int = 260) -> np.ndarray | None:
    """Zoomed CAD | Real crops for every ABSENT / UNCERTAIN part (the evidence behind the call)."""
    case, reg = res.case, res.reg
    rows = []
    cad_b = brighten_cad(case.cad)
    for p in case.visible_parts:
        d = res.decisions[p.value]
        if d["status"] not in ("ABSENT", "UNCERTAIN") or p.is_large:
            continue
        m = case.masks[p.value]
        x0, y0, x1, y1 = bbox_of(m)
        cx, cy, r = (x0 + x1) // 2, (y0 + y1) // 2, int(1.0 * max(x1 - x0, y1 - y0)) + 10
        mr = warp_mask(m, reg.H, case.real.shape[:2])
        rx0, ry0, rx1, ry1 = bbox_of(mr)
        rcx, rcy = (rx0 + rx1) // 2, (ry0 + ry1) // 2

        def crop(img, cx, cy, mask):
            a, b = max(0, cx - r), max(0, cy - r)
            c = img[b:cy + r, a:cx + r].copy()
            mm = mask[b:cy + r, a:cx + r]
            contour(c, mm, COL[d["status"]], 1)
            return cv2.resize(c, (tile, tile), interpolation=cv2.INTER_CUBIC)
        t = np.hstack([crop(cad_b, cx, cy, m), np.full((tile, 6, 3), 255, np.uint8), crop(case.real, rcx, rcy, mr)])
        cap = header_bar(t.shape[1], f"{p.value} {p.display_name}: {d['status']} (p={d['p_present']:.2f})", 34,
                         COL[d["status"]], 17)
        rows.append(np.vstack([cap, t]))
    if not rows:
        return None
    sep = np.full((rows[0].shape[0], 14, 3), 255, np.uint8)
    out = rows[0]
    for r_ in rows[1:]:
        out = np.hstack([out, sep, r_])
    return out


def fit_width(img: np.ndarray, width: int) -> np.ndarray:
    s = width / img.shape[1]
    return cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def pad_to_width(img: np.ndarray, width: int, color=255) -> np.ndarray:
    if img.shape[1] >= width:
        return img
    pad = np.full((img.shape[0], width - img.shape[1], 3), color, np.uint8)
    return np.hstack([img, pad])


def absent_view(res) -> np.ndarray:
    sb = side_by_side(res, statuses={"ABSENT", "UNCERTAIN"}, title_extra="   [ABSENT / UNCERTAIN parts only]",
                      with_table=False)
    tiles = absent_tiles(res)
    if tiles is None:
        note = header_bar(sb.shape[1], "No part is absent in the real image.", 60, (40, 120, 40), 24)
        return np.vstack([sb, note])
    tiles = fit_width(tiles, sb.shape[1]) if tiles.shape[1] > sb.shape[1] else pad_to_width(tiles, sb.shape[1])
    hdr = header_bar(sb.shape[1], "Evidence: CAD (left) vs Real (right) at the expected location", 40, (60, 60, 60), 20)
    return np.vstack([sb, hdr, tiles])


def present_view(res) -> np.ndarray:
    return side_by_side(res, statuses={"PRESENT"}, title_extra="   [PRESENT parts only]", with_table=False)


def submission_composite(results: list, width: int, title: str) -> np.ndarray:
    """One row per case: CAD | Real | table. This is the image uploaded to the Google Form."""
    rows = [header_bar(width, title, 70, (20, 20, 20), 32), legend_strip(width, 44)]
    for res in results:
        A, B = annotate_pair(res, None, out_height=620)
        pair = np.hstack([A, np.full((A.shape[0], 8, 3), 255, np.uint8), B])
        tw = width - pair.shape[1] - 16
        if tw < 420:
            pair = fit_width(pair, width - 436)
            tw = 420
        tbl = table_panel(res, tw, row_h=27)
        h = max(pair.shape[0], tbl.shape[0])
        pair = np.vstack([pair, np.full((h - pair.shape[0], pair.shape[1], 3), 255, np.uint8)])
        tbl = np.vstack([tbl, np.full((h - tbl.shape[0], tbl.shape[1], 3), 245, np.uint8)])
        body = np.hstack([pair, np.full((h, 16, 3), 255, np.uint8), tbl])
        body = pad_to_width(body, width)[:, :width]
        rows += [header_bar(width, summary_text(res), 44, (55, 55, 55), 21), body,
                 np.full((10, width, 3), 255, np.uint8)]
    return np.vstack(rows)
