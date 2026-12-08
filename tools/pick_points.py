"""Manual correspondence picker (guaranteed registration fallback).

Usage:
    python tools/pick_points.py data/AI_sample_CAD            # dataset folder (CAD + one real photo)
    python tools/pick_points.py data/AI_sample_CAD --seed     # non-interactive: seed from mask + Hough circles

Interactive: two windows open (CAD, Real). Click a point in CAD, then the matching point in Real;
repeat >= 4 times (box corners, bolt centres). Keys: u = undo last pair, s = save, q = quit.
Points are stored at FULL resolution in data/manual_points/<dataset>.json and are picked up by
run_all.py automatically (validated like every other candidate).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cad_part_verifier.io import file_role, read_image, read_image_raw, decode_stencil, load_part_map, part_category  # noqa: E402

OUT = ROOT / "data" / "manual_points"
DISPLAY = 1000


def _files(folder: Path):
    roles = {}
    for f in sorted(folder.iterdir()):
        r = file_role(f) if f.is_file() else None
        if r:
            roles.setdefault(r, []).append(f)
    real = next((p for p in roles["real"] if p.stem.upper().startswith("BG_00") and p.stem.upper() == "BG_00"),
                roles["real"][0])
    return roles["cad"][0], real, roles["mask"][0], roles["json"][0]


def interactive(folder: Path) -> None:
    cad_p, real_p, _, _ = _files(folder)
    cad, real = read_image(cad_p), read_image(real_p)
    s = DISPLAY / max(cad.shape[:2])
    show_c = cv2.convertScaleAbs(cv2.resize(cad, None, fx=s, fy=s), alpha=2.0)
    show_r = cv2.resize(real, None, fx=s, fy=s)
    pts_c, pts_r = [], []
    state = {"want": "cad"}

    def on_cad(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and state["want"] == "cad":
            pts_c.append([x / s, y / s]); state["want"] = "real"

    def on_real(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and state["want"] == "real":
            pts_r.append([x / s, y / s]); state["want"] = "cad"

    cv2.namedWindow("CAD"); cv2.namedWindow("Real")
    cv2.setMouseCallback("CAD", on_cad); cv2.setMouseCallback("Real", on_real)
    while True:
        a, b = show_c.copy(), show_r.copy()
        for i, p in enumerate(pts_c):
            cv2.circle(a, (int(p[0] * s), int(p[1] * s)), 5, (0, 0, 255), 2)
            cv2.putText(a, str(i), (int(p[0] * s) + 6, int(p[1] * s)), 0, 0.6, (0, 0, 255), 2)
        for i, p in enumerate(pts_r):
            cv2.circle(b, (int(p[0] * s), int(p[1] * s)), 5, (0, 0, 255), 2)
            cv2.putText(b, str(i), (int(p[0] * s) + 6, int(p[1] * s)), 0, 0.6, (0, 0, 255), 2)
        cv2.imshow("CAD", a); cv2.imshow("Real", b)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("u") and pts_c:
            if len(pts_r) == len(pts_c):
                pts_r.pop()
            pts_c.pop(); state["want"] = "cad"
        elif k == ord("s"):
            n = min(len(pts_c), len(pts_r))
            if n < 4:
                print("need >= 4 pairs"); continue
            save(folder.name, pts_c[:n], pts_r[:n], "interactive clicks")
        elif k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def save(name: str, pc, pr, how: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    p.write_text(json.dumps({"how": how, "resolution": "full", "cad_points": [list(map(float, q)) for q in pc],
                             "real_points": [list(map(float, q)) for q in pr]}, indent=2), encoding="utf-8")
    print("saved", p, len(pc), "pairs")
    return p


def seed(folder: Path) -> None:
    """Non-interactive seeding: CAD fastener centres come straight from the stencil mask; the matching
    real centres are the nearest Hough circle (washer / bolt head) found in the photo itself."""
    cad_p, real_p, mask_p, json_p = _files(folder)
    real = read_image(real_p)
    st = decode_stencil(read_image_raw(mask_p))
    parts = load_part_map(json_p)
    s = 1000 / max(real.shape[:2])
    g = cv2.medianBlur(cv2.cvtColor(cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY), 5)
    pc, pr = [], []
    # Fastener stacks: centre of the largest visible washer / bolt of each stack.
    cands = []
    # One planar ring per stack: washers sit flat on the panel, so their centres obey the face homography
    # (bolt heads stick out and shift with parallax). Without washers, use the bolts (or their empty holes).
    cats = [part_category(p["name"]) for p in parts]
    use = "washer" if sum(1 for p, c in zip(parts, cats) if c == "washer" and (st == p["value"]).sum() > 8000) >= 4         else "bolt"
    for p in parts:
        cat = part_category(p["name"])
        if cat != use:
            continue
        m = (st == p["value"]).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if m.sum() < 8000:
            continue
        ys, xs = np.nonzero(m)
        r_full = np.sqrt(m.sum() / np.pi)
        w, h = xs.max() - xs.min(), ys.max() - ys.min()
        if max(w, h) / max(1, min(w, h)) > 1.6:
            continue  # grazing-angle slivers are not circles
        # Enclosing circle, not centroid: the head occludes part of the washer ring and biases the centroid.
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (ecx, ecy), er = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
        cands.append((ecx, ecy, er))
    for cx, cy, r in cands:
        rr = r * s
        circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, rr, param1=80, param2=18,
                                   minRadius=int(rr * 0.5), maxRadius=int(rr * 1.3))
        if circles is None:
            continue
        c = circles[0]
        d = np.hypot(c[:, 0] / s - cx, c[:, 1] / s - cy)
        j = int(np.argmin(d))
        if d[j] < 3 * r:
            pc.append([cx, cy]); pr.append([float(c[j, 0] / s), float(c[j, 1] / s)])
    if len(pc) < 4:
        print("seeding found only", len(pc), "pairs; use the interactive mode")
        return
    save(folder.name, pc, pr, "seeded: CAD centroids from stencil, real centres from Hough circles; review overlay")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seed", action="store_true")
    a = ap.parse_args()
    seed(a.folder) if a.seed else interactive(a.folder)
