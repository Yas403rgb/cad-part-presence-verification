"""CAD render -> real photo registration.

Several candidate homographies are produced (learned matcher, SIFT, manual points, identity prior),
each is validated, the best validated one is optionally refined with ECC on gradient images, and
finally every fastener stack gets a local NCC snap because one homography cannot model a 3-D object.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------------------------
def clahe_gray(img: np.ndarray, clip: float = 3.0) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(g)


def gradient_map(img: np.ndarray, blur: float = 1.5) -> np.ndarray:
    """sqrt-compressed, blurred gradient magnitude of the CLAHE image.

    Raw colours are useless across the render/photo gap (rusty brown CAD bolts vs shiny grey real
    ones); geometry survives in the gradients. sqrt compresses specular spikes; blur tolerates 1-2 px.
    """
    g = cv2.medianBlur(clahe_gray(img, 2.0), 5).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(np.sqrt(gx * gx + gy * gy))
    if blur > 0:
        mag = cv2.GaussianBlur(mag, (0, 0), blur)
    return mag


def edges(img: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Structural edges. A median filter first, because the CAD render carries a fine scratch/rust
    texture that CLAHE would turn into a carpet of edges with no counterpart in the photo."""
    g = cv2.medianBlur(clahe_gray(img, 2.0), smooth)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    hi, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.Canny(g, 0.5 * hi * 0.5, hi * 0.5)


def label_edges(stencil: np.ndarray) -> np.ndarray:
    """Boundaries between stencil labels: texture-free CAD geometry (part outlines + silhouette)."""
    s = stencil.astype(np.int16)
    e = np.zeros(s.shape, bool)
    e[:, 1:] |= s[:, 1:] != s[:, :-1]
    e[1:, :] |= s[1:, :] != s[:-1, :]
    return e.astype(np.uint8) * 255


def cad_structure_edges(cad: np.ndarray, stencil_work: np.ndarray | None = None) -> np.ndarray:
    obj = cad_object_mask(cad)
    e = edges(cad, 7) * (cv2.erode(obj.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    e = e.astype(np.uint8)
    if stencil_work is not None:
        e = np.maximum(e, label_edges(stencil_work))
    # Silhouette outline always counts.
    cnts, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(e, cnts, -1, 255, 1)
    return e


def cad_object_mask(cad: np.ndarray) -> np.ndarray:
    """Non-black pixels of the render, largest component, holes filled."""
    g = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)
    m = (g > 8).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(bool)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled.astype(bool)


def warp(img: np.ndarray, H: np.ndarray, shape: tuple[int, int], nearest: bool = False) -> np.ndarray:
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpPerspective(img, H, (shape[1], shape[0]), flags=interp, borderMode=cv2.BORDER_CONSTANT)


def warp_mask(mask: np.ndarray, H: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return warp(mask.astype(np.uint8) * 255, H, shape) >= 128


def _scale_H(H: np.ndarray, s_from: float, s_to: float) -> np.ndarray:
    """Re-express H estimated at resolution s_from (both images) at resolution s_to."""
    S = np.diag([s_to / s_from, s_to / s_from, 1.0])
    return S @ H @ np.linalg.inv(S)


# --------------------------------------------------------------------------------------------
# Candidate generators
# --------------------------------------------------------------------------------------------
def _resize_long(img: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    s = min(1.0, long_side / max(img.shape[:2]))
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def match_loftr(cad: np.ndarray, real: np.ndarray, obj_mask: np.ndarray, cfg: Config):
    """Kornia LoFTR on CLAHE grey images. Returns (pts_cad, pts_real) at working res or raises."""
    import torch
    import kornia.feature as KF

    c, s = _resize_long(clahe_gray(cad), cfg.match_long_side)
    r, _ = _resize_long(clahe_gray(real), cfg.match_long_side)

    def to_t(x):
        h, w = (x.shape[0] // 8) * 8, (x.shape[1] // 8) * 8
        return torch.from_numpy(x[:h, :w]).float()[None, None] / 255.0

    matcher = _loftr_model(cfg.loftr_weights)
    with torch.inference_mode():
        out = matcher({"image0": to_t(c), "image1": to_t(r)})
    k0 = out["keypoints0"].cpu().numpy() / s
    k1 = out["keypoints1"].cpu().numpy() / s
    conf = out["confidence"].cpu().numpy()
    keep = conf > 0.3
    k0, k1 = k0[keep], k1[keep]
    return _filter_to_object(k0, k1, obj_mask)


_LOFTR = {}


def _loftr_model(weights: str):
    if weights not in _LOFTR:
        import kornia.feature as KF
        _LOFTR[weights] = KF.LoFTR(pretrained=weights).eval()
    return _LOFTR[weights]


def match_sift(cad: np.ndarray, real: np.ndarray, obj_mask: np.ndarray, cfg: Config):
    """SIFT on CLAHE images and on gradient images (edge-enhanced), pooled, Lowe ratio 0.8."""
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=0.01)
    pts0, pts1 = [], []
    for prep in (lambda x: clahe_gray(x), lambda x: cv2.normalize(gradient_map(x, 1.0), None, 0, 255,
                                                                     cv2.NORM_MINMAX).astype(np.uint8)):
        c, s = _resize_long(prep(cad), cfg.match_long_side)
        r, _ = _resize_long(prep(real), cfg.match_long_side)
        m, _ = _resize_long((obj_mask * 255).astype(np.uint8), cfg.match_long_side)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        k0, d0 = sift.detectAndCompute(c, m)
        k1, d1 = sift.detectAndCompute(r, None)
        if d0 is None or d1 is None or len(k0) < 4 or len(k1) < 4:
            continue
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance:
                pts0.append(np.array(k0[pair[0].queryIdx].pt) / s)
                pts1.append(np.array(k1[pair[0].trainIdx].pt) / s)
    if not pts0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.array(pts0), np.array(pts1)


def _filter_to_object(k0, k1, obj_mask):
    m = cv2.dilate(obj_mask.astype(np.uint8), np.ones((15, 15), np.uint8))
    h, w = m.shape
    xi = np.clip(k0[:, 0].astype(int), 0, w - 1)
    yi = np.clip(k0[:, 1].astype(int), 0, h - 1)
    keep = m[yi, xi] > 0
    return k0[keep], k1[keep]


def homography_from_matches(p0, p1, cfg: Config, match_scale: float):
    if len(p0) < 4:
        return None, 0
    # Threshold is specified at match resolution; points are at working resolution.
    thr = cfg.ransac_thresh_px / match_scale
    H, inl = cv2.findHomography(p0.astype(np.float32), p1.astype(np.float32), cv2.USAC_MAGSAC, thr,
                                maxIters=20000, confidence=0.999)
    if H is None:
        return None, 0
    return H, int(inl.sum())


def manual_points_path(case_id: str, dataset: str, root: Path) -> Path | None:
    """Manual correspondences are per dataset (all photos of a dataset share the camera pose)."""
    for name in (case_id, dataset):
        p = root / f"{name}.json"
        if p.exists():
            return p
    return None


def homography_from_manual(path: Path, scale: float):
    d = json.loads(path.read_text(encoding="utf-8"))
    p0 = np.array(d["cad_points"], np.float64) * scale
    p1 = np.array(d["real_points"], np.float64) * scale
    if len(p0) < 4 or len(p0) != len(p1):
        raise ValueError(f"{path}: need >=4 matching points")
    H, _ = cv2.findHomography(p0, p1, 0)
    rmse = float(np.sqrt(np.mean(np.sum((cv2.perspectiveTransform(p0[None], H)[0] - p1) ** 2, 1))))
    return H, len(p0), rmse


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------
@dataclass
class Candidate:
    method: str
    H: np.ndarray | None
    inliers: int = 0
    valid: bool = False
    chamfer: float = float("inf")
    reasons: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"method": self.method, "inliers": self.inliers, "valid": self.valid,
                "chamfer_px": None if not np.isfinite(self.chamfer) else round(self.chamfer, 3),
                "reasons": self.reasons, **self.extra}


def chamfer_score(H, cad_edges, real_dist, shape, trunc) -> float:
    """Mean distance from each warped CAD edge pixel to the nearest real edge (truncated)."""
    we = warp(cad_edges, H, shape, nearest=True) > 0
    if we.sum() < 50:
        return float("inf")
    return float(np.minimum(real_dist[we], trunc).mean())


def validate(c: Candidate, obj_mask, cad_edges, real_dist, shape, cfg: Config, need_inliers: bool) -> Candidate:
    H = c.H
    if H is None:
        c.reasons.append("no homography")
        return c
    H = H / H[2, 2]
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    cond = float(np.linalg.cond(A)) if det > 0 else float("inf")
    c.extra.update(det=round(det, 4), cond=round(cond, 3), persp=[float(H[2, 0]), float(H[2, 1])])
    if need_inliers and c.inliers < cfg.min_inliers:
        c.reasons.append(f"inliers {c.inliers} < {cfg.min_inliers}")
    if not (0.2 < det < 5.0):
        c.reasons.append(f"degenerate det {det:.3f}")
    if cond > cfg.max_affine_cond:
        c.reasons.append(f"condition number {cond:.1f} too high")
    if max(abs(H[2, 0]), abs(H[2, 1])) > cfg.max_perspective:
        c.reasons.append("extreme perspective terms")
    if not c.reasons:
        wm = warp_mask(obj_mask, H, shape)
        # Fraction of the silhouette that landed inside the frame (area-corrected by det).
        inside = float(wm.sum()) / max(1.0, obj_mask.sum() * det)
        c.extra["inside_frac"] = round(inside, 3)
        if inside < cfg.min_inside_frac:
            c.reasons.append(f"warped silhouette leaves the image ({inside:.2f})")
        c.chamfer = chamfer_score(H, cad_edges, real_dist, shape, cfg.chamfer_trunc_px)
        if c.chamfer > cfg.max_chamfer_px:
            c.reasons.append(f"chamfer {c.chamfer:.2f} px > {cfg.max_chamfer_px}")
    c.valid = not c.reasons
    c.H = H
    return c


def ecc_refine(H0, cad, real, obj_mask, cfg: Config):
    """Photometric refinement on gradient images. ECC is zero-mean normalised so it tolerates the
    render/photo contrast difference; restricted to the (dilated) object so the bedsheet does not pull."""
    s = min(1.0, cfg.ecc_long_side / max(cad.shape[:2]))
    gc = gradient_map(cv2.resize(cad, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 2.0)
    gr = gradient_map(cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 2.0)
    Hs = _scale_H(H0, 1.0, s).astype(np.float32)
    mask_r = warp_mask(cv2.resize(obj_mask.astype(np.uint8), (gc.shape[1], gc.shape[0])) > 0, Hs, gr.shape)
    mask_r = cv2.dilate(mask_r.astype(np.uint8), np.ones((9, 9), np.uint8))
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        cc, Hs = cv2.findTransformECC(gc, gr, Hs, cv2.MOTION_HOMOGRAPHY, crit, mask_r, 5)
    except cv2.error as e:  # did not converge
        log.info("ECC failed: %s", str(e).splitlines()[-1] if str(e) else e)
        return None, None
    return _scale_H(Hs.astype(np.float64), s, 1.0), float(cc)


# --------------------------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------------------------
@dataclass
class Registration:
    H: np.ndarray
    method: str
    chamfer: float
    candidates: list[dict]
    obj_mask: np.ndarray
    log: list[str] = field(default_factory=list)


def label_image(masks: dict[int, np.ndarray], shape) -> np.ndarray:
    lab = np.zeros(shape, np.uint8)
    for v, m in sorted(masks.items(), key=lambda kv: -kv[1].sum()):   # small parts drawn last (on top)
        lab[m] = v
    return lab


def register(cad: np.ndarray, real: np.ndarray, cfg: Config, scale: float,
             manual_path: Path | None = None, methods: tuple = ("loftr", "sift", "manual", "identity"),
             masks: dict[int, np.ndarray] | None = None) -> Registration:
    shape = real.shape[:2]
    obj = cad_object_mask(cad)
    cad_e = cad_structure_edges(cad, label_image(masks, cad.shape[:2]) if masks else None)
    real_e = edges(real)
    real_dist = cv2.distanceTransform((real_e == 0).astype(np.uint8), cv2.DIST_L2, 3)
    match_scale = min(1.0, cfg.match_long_side / max(cad.shape[:2]))
    notes: list[str] = []
    cands: list[Candidate] = []

    if "loftr" in methods:
        try:
            p0, p1 = match_loftr(cad, real, obj, cfg)
            H, n = homography_from_matches(p0, p1, cfg, match_scale)
            cands.append(Candidate("loftr", H, n, extra={"matches": int(len(p0))}))
        except Exception as e:  # missing torch/kornia or weights download blocked
            notes.append(f"LoFTR unavailable: {type(e).__name__}: {e}")
            log.warning(notes[-1])
    if "sift" in methods:
        p0, p1 = match_sift(cad, real, obj, cfg)
        H, n = homography_from_matches(p0, p1, cfg, match_scale)
        cands.append(Candidate("sift", H, n, extra={"matches": int(len(p0))}))
    if "manual" in methods and manual_path is not None:
        H, n, rmse = homography_from_manual(manual_path, scale)
        cands.append(Candidate("manual", H, n, extra={"points": n, "fit_rmse_px": round(rmse, 2),
                                                        "file": manual_path.name}))
    if "identity" in methods and cad.shape[:2] == real.shape[:2]:
        # The CAD camera was set up to mimic the photo, so "no warp" is a legitimate prior candidate.
        cands.append(Candidate("identity", np.eye(3)))

    for c in cands:
        validate(c, obj, cad_e, real_dist, shape, cfg, need_inliers=c.method in ("loftr", "sift"))

    valid = [c for c in cands if c.valid]
    if not valid:
        # Nothing passed: use the lowest-chamfer finite candidate rather than crash, and say so loudly.
        finite = [c for c in cands if c.H is not None and np.isfinite(c.chamfer)] or [c for c in cands if c.H is not None]
        if not finite:
            raise RuntimeError("Registration failed: no candidate homography at all")
        best = min(finite, key=lambda c: c.chamfer)
        notes.append(f"WARNING: no candidate passed validation; using {best.method}")
    else:
        best = min(valid, key=lambda c: c.chamfer)

    H, method, cham = best.H, best.method, best.chamfer
    if cfg.use_ecc_refinement:
        # Refine every validated candidate: a slightly worse start can converge to a better optimum.
        for c in list(valid) or [best]:
            He, cc = ecc_refine(c.H, cad, real, obj, cfg)
            if He is None:
                continue
            ce = validate(Candidate(f"{c.method}+ecc", He, c.inliers), obj, cad_e, real_dist, shape, cfg,
                          need_inliers=False)
            ce.extra["ecc_cc"] = round(cc, 4)
            cands.append(ce)
            if ce.valid and ce.chamfer < cham:
                H, method, cham = ce.H, ce.method, ce.chamfer
    notes.append(f"selected {method} (chamfer {cham:.2f} px)")
    log.info(notes[-1])
    return Registration(H, method, cham, [c.summary() for c in cands], obj, notes)


# --------------------------------------------------------------------------------------------
# Per-part local refinement
# --------------------------------------------------------------------------------------------
def _masked_ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    if m.sum() < 10:
        return 0.0
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 1e-9 else 0.0


def _bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


N_BINS = 8


def oriented_distance_maps(real: np.ndarray) -> np.ndarray:
    """One distance transform per edge-orientation bin (each bin also accepts its two neighbours).

    Chamfer matching with orientation ignores edges that merely happen to be close but run the wrong
    way, e.g. random bedsheet texture or a scribble over a missing bolt head.
    """
    g = cv2.medianBlur(clahe_gray(real, 2.0), 5).astype(np.float32)
    e = edges(real) > 0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    b = (np.floor((np.arctan2(gy, gx) % np.pi) / (np.pi / N_BINS)).astype(np.int32)) % N_BINS
    out = np.empty((N_BINS,) + e.shape, np.float32)
    for k in range(N_BINS):
        sel = e & ((b == k) | (b == (k + 1) % N_BINS) | (b == (k - 1) % N_BINS))
        out[k] = cv2.distanceTransform((~sel).astype(np.uint8), cv2.DIST_L2, 3)
    return out


def outline_points(mask: np.ndarray):
    """Boundary pixels of a binary mask + the orientation bin of the boundary's normal."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2), int), np.zeros(0, int)
    pts = np.concatenate([c[:, 0, :] for c in cnts], 0)
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)[pts[:, 1], pts[:, 0]]
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)[pts[:, 1], pts[:, 0]]
    b = (np.floor((np.arctan2(gy, gx) % np.pi) / (np.pi / N_BINS)).astype(np.int32)) % N_BINS
    return pts, b


def chamfer_at(dts: np.ndarray, pts: np.ndarray, bins: np.ndarray, dx: int, dy: int, trunc: float):
    H, W = dts.shape[1:]
    x = np.clip(pts[:, 0] + dx, 0, W - 1)
    y = np.clip(pts[:, 1] + dy, 0, H - 1)
    d = np.minimum(dts[bins, y, x], trunc)
    return float(d.mean()), d


def snap_outline(dts, pts, bins, radius: float, penalty: float, trunc: float = 10.0):
    """Integer shift minimising oriented chamfer + penalty*|shift| (coarse-to-fine grid search)."""
    if len(pts) < 10:
        return (0, 0), trunc
    r = int(np.ceil(radius))
    best = (chamfer_at(dts, pts, bins, 0, 0, trunc)[0], 0, 0)
    for step, rng, centre in ((3, r, (0, 0)), (1, 3, None)):
        cx, cy = centre if centre is not None else (best[1], best[2])
        for dy in range(cy - rng, cy + rng + 1, step):
            for dx in range(cx - rng, cx + rng + 1, step):
                c = chamfer_at(dts, pts, bins, dx, dy, trunc)[0] + penalty * np.hypot(dx, dy)
                if c < best[0]:
                    best = (c, dx, dy)
    return (best[1], best[2]), best[0]


def stack_groups(masks: dict[int, np.ndarray], large: set[int], dilate_px: int = 5) -> list[list[int]]:
    """Group small parts whose masks touch (bolt head + washer + nut): they move rigidly together."""
    vals = [v for v in masks if v not in large]
    k = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
    dil = {v: cv2.dilate(masks[v].astype(np.uint8), k) > 0 for v in vals}
    parent = {v: v for v in vals}

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v
    for i, a in enumerate(vals):
        for b in vals[i + 1:]:
            if (dil[a] & dil[b]).any():
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for v in vals:
        groups.setdefault(find(v), []).append(v)
    return list(groups.values())


def refine_parts(cad: np.ndarray, real: np.ndarray, H: np.ndarray, masks: dict[int, np.ndarray],
                 large: set[int], cfg: Config, dts: np.ndarray | None = None) -> dict[int, dict]:
    """Per-part local snap. Returns {value: {'offset', 'mask_real', 'stack', 'chamfer', 'support'}}.

    Uses the texture-free stencil outline (not render pixels) and oriented chamfer against photo edges.
    The whole stack (head + washer) is snapped first, as it moves rigidly; then each part may move
    refine_part_radius_px more (a protruding head shows parallax w.r.t. its washer). A shift penalty
    keeps a *missing* part from wandering off to whatever texture happens to be nearby.
    """
    shape = real.shape[:2]
    if dts is None:
        dts = oriented_distance_maps(real)
    wm = {v: warp_mask(m, H, shape) for v, m in masks.items()}
    wm = {v: m for v, m in wm.items() if m.any()}
    out: dict[int, dict] = {}
    for v in large:
        if v in wm:
            pts, b = outline_points(wm[v])
            c, d = chamfer_at(dts, pts, b, 0, 0, 10.0)
            out[v] = {"offset": (0, 0), "mask_real": wm[v], "stack": [v], "chamfer": c,
                      "support": float((d <= 2.0).mean()) if len(d) else 0.0}
    for grp in stack_groups(wm, large):
        union = np.zeros(shape, bool)
        for v in grp:
            union |= wm[v]
        x0, y0, x1, y1 = _bbox(union)
        size = max(x1 - x0, y1 - y0)
        radius = max(cfg.refine_min_radius_px, cfg.refine_radius_frac * size)
        # Outline of every member (internal boundaries included: head-on-washer edges are real edges).
        pts_list, bin_list = zip(*[outline_points(wm[v]) for v in grp])
        pts, bins = np.concatenate(pts_list), np.concatenate(bin_list)
        (gdx, gdy), _ = snap_outline(dts, pts, bins, radius, cfg.refine_shift_penalty)
        for v, p_, b_ in zip(grp, pts_list, bin_list):
            p2 = p_ + np.array([gdx, gdy])
            (pdx, pdy), _ = snap_outline(dts, p2, b_, cfg.refine_part_radius_px, cfg.refine_shift_penalty)
            dx, dy = gdx + pdx, gdy + pdy
            c, d = chamfer_at(dts, p_, b_, dx, dy, 10.0)
            out[v] = {"offset": (int(dx), int(dy)), "stack_offset": (int(gdx), int(gdy)),
                      "mask_real": _shift(wm[v], dx, dy), "stack": grp, "chamfer": c,
                      "support": float((d <= 2.0).mean()) if len(d) else 0.0}
    return out


def _shift(m: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return m
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(m.astype(np.uint8), M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0


def _shift_f(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return img
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR)


def overlay_image(real: np.ndarray, cad: np.ndarray, H: np.ndarray, masks: dict[int, np.ndarray] | None = None,
                  refined: dict[int, dict] | None = None, method: str = "") -> np.ndarray:
    """Sanity view: photo with the warped CAD silhouette + slot/rim edges (yellow), the warped part
    outlines from the global homography (cyan) and after local refinement (magenta)."""
    shape = real.shape[:2]
    out = real.copy()
    obj = cad_object_mask(cad)
    geo = edges(cad, 7) * (cv2.erode(obj.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if masks:
        # Only the big-part interior edges (rim, slots); fastener texture would hide the photo.
        small = np.zeros(obj.shape, bool)
        for m in masks.values():
            if m.sum() < 0.05 * obj.sum():
                small |= m
        geo[cv2.dilate(small.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
    wg = warp(geo, H, shape, nearest=True) > 0
    out[wg] = (0, 230, 255)
    sil = warp_mask(obj, H, shape).astype(np.uint8)
    cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (0, 230, 255), 2, cv2.LINE_AA)
    for v, m in (masks or {}).items():
        wm = warp_mask(m, H, shape).astype(np.uint8)
        cnts, _ = cv2.findContours(wm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 255, 0), 1, cv2.LINE_AA)
    for v, r in (refined or {}).items():
        if r["offset"] != (0, 0):
            cnts, _ = cv2.findContours(r["mask_real"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"registration: {method}  yellow=silhouette/rim  cyan=parts (global H)  magenta=after local snap",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, f"registration: {method}  yellow=silhouette/rim  cyan=parts (global H)  magenta=after local snap",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def checkerboard(real: np.ndarray, cad: np.ndarray, H: np.ndarray, tile: int = 80) -> np.ndarray:
    """Alternating tiles of photo and warped (contrast-stretched) render: misalignment shows as broken lines."""
    shape = real.shape[:2]
    wc = warp(cv2.cvtColor(cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), H, shape)
    wc = cv2.normalize(wc, None, 0, 255, cv2.NORM_MINMAX)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    sel = ((yy // tile + xx // tile) % 2).astype(bool)
    out = real.copy()
    out[sel] = wc[sel]
    return out
