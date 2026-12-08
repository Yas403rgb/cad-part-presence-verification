"""Per-part presence features and the fused PRESENT / ABSENT / UNCERTAIN decision.

Core idea for small parts: compare two hypotheses at the registered location.
  * present: the photo should look like the CAD part (edges, outline, DINOv2 features);
  * absent : the photo should look like the surrounding host surface. We synthesise that view by
    inpainting the part's footprint from its own surroundings ("what bare panel looks like here").
Features are differences/ratios, so they are comparable across images, lighting and part sizes.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .registration import clahe_gray, gradient_map, warp, _masked_ncc, _bbox

log = logging.getLogger(__name__)

FEATURES_ALL = ("f_edge", "f_outline", "f_feat", "f_resid", "f_texture", "f_hole")


# --------------------------------------------------------------------------------------------
# Feature extractor (DINOv2 with HOG fallback)
# --------------------------------------------------------------------------------------------
class Embedder:
    """DINOv2-small CLS embeddings; falls back to HOG if torch/transformers or the weights are missing."""

    def __init__(self, cfg: Config):
        self.kind = "hog"
        self.note = ""
        try:
            import torch
            from transformers import AutoModel
            self.torch = torch
            self.model = AutoModel.from_pretrained(cfg.dinov2_model).eval()
            self.kind = "dinov2"
        except Exception as e:  # offline, blocked download, no torch...
            self.note = f"DINOv2 unavailable ({type(e).__name__}: {e}); using HOG features"
            log.warning(self.note)

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, 1), np.float32)
        if self.kind == "dinov2":
            return self._dino(crops)
        return self._hog(crops)

    def _prep(self, c: np.ndarray, size: int) -> np.ndarray:
        # Grey + CLAHE for both domains: colour is the least transferable cue (cyan render vs grey paint).
        g = clahe_gray(c, 2.0)
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC if g.shape[0] < size else cv2.INTER_AREA)
        return g

    def _dino(self, crops):
        t = self.torch
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        batch = []
        for c in crops:
            g = self._prep(c, 224).astype(np.float32) / 255.0
            rgb = (np.repeat(g[..., None], 3, 2) - mean) / std
            batch.append(rgb.transpose(2, 0, 1))
        x = t.from_numpy(np.stack(batch))
        out = []
        with t.inference_mode():
            for i in range(0, len(x), 32):
                h = self.model(pixel_values=x[i:i + 32]).last_hidden_state
                # CLS + mean patch token: CLS is global, the patch mean keeps local structure.
                f = t.cat([h[:, 0], h[:, 1:].mean(1)], 1)
                out.append(t.nn.functional.normalize(f, dim=1).numpy())
        return np.concatenate(out)

    def _hog(self, crops):
        from skimage.feature import hog
        fs = []
        for c in crops:
            g = self._prep(c, 64)
            f = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
            fs.append(f / (np.linalg.norm(f) + 1e-9))
        return np.stack(fs).astype(np.float32)


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------
def _square(box, scale, shape, min_side=32):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(min_side, scale * max(x1 - x0, y1 - y0))
    a, b = int(round(cx - side / 2)), int(round(cy - side / 2))
    a, b = max(0, a), max(0, b)
    c, d = min(shape[1], a + int(side)), min(shape[0], b + int(side))
    return a, b, c, d


def _ring(mask: np.ndarray, inner: int, outer: int) -> np.ndarray:
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner + 1, 2 * inner + 1))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outer + 1, 2 * outer + 1))
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, k_out) > 0) & ~(cv2.dilate(m, k_in) > 0)


def _fill(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out > 0


# --------------------------------------------------------------------------------------------
# Feature computation
# --------------------------------------------------------------------------------------------
@dataclass
class PartFeatures:
    value: int
    feats: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def compute_features(case, H: np.ndarray, refined: dict[int, dict], embedder: Embedder, cfg: Config) -> dict[int, PartFeatures]:
    real, cad = case.real, case.cad
    shape = real.shape[:2]
    real_g = gradient_map(real)
    cad_w = warp(cad, H, shape)
    cad_g = gradient_map(cad_w)
    lab = cv2.cvtColor(real, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY).astype(np.float32)

    small = {v: r for v, r in refined.items() if v not in {p.value for p in case.parts if p.is_large}}
    all_small = np.zeros(shape, bool)
    for r in small.values():
        all_small |= r["mask_real"]

    out: dict[int, PartFeatures] = {}
    crops_cad, crops_real, crops_abs, owners = [], [], [], []
    for v, r in refined.items():
        pf = PartFeatures(v)
        m = r["mask_real"]
        if not m.any():
            continue
        dx, dy = r["offset"]
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        cg = cv2.warpAffine(cad_g, M, (shape[1], shape[0])) if (dx or dy) else cad_g
        reg = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        pf.feats["f_edge"] = _masked_ncc(cg, real_g, reg)
        pf.feats["f_outline"] = r.get("support", 0.0)
        box = _bbox(m)
        size = max(box[2] - box[0], box[3] - box[1])
        pf.info.update(bbox=box, size_px=size, offset=(dx, dy), area_px=int(m.sum()))
        if v in small:
            # Absent hypothesis: inpaint the part's own footprint (plus a 3 px seam) from its surroundings.
            # Pixels of *other* small parts are left as they are, so a head on a washer is inpainted from
            # washer, and a washer from panel.
            fp = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8))
            a, b, c, d = _square(box, 3.0, shape)
            patch = real[b:d, a:c]
            inp = cv2.inpaint(patch, fp[b:d, a:c], 7, cv2.INPAINT_TELEA)
            absent_img = real.copy()
            absent_img[b:d, a:c] = inp
            lab_abs = cv2.cvtColor(absent_img[b:d, a:c], cv2.COLOR_BGR2LAB).astype(np.float32)
            mm = m[b:d, a:c]
            diff = np.linalg.norm(lab[b:d, a:c][mm] - lab_abs[mm], axis=1)
            # Normalise by the local texture level so a busy and a smooth surface are comparable.
            ring = _ring(m, cfg.ring_inner_px, max(6, int(cfg.ring_outer_frac * size / 2))) & ~all_small
            ring_std = float(np.linalg.norm(lab[ring].std(0))) if ring.sum() > 20 else 10.0
            pf.feats["f_resid"] = float(np.median(diff) / (ring_std + 5.0))
            ge_part = float(real_g[m].mean())
            ge_ring = float(real_g[ring].mean()) if ring.sum() > 20 else ge_part
            pf.feats["f_texture"] = float(np.log((ge_part + 1e-3) / (ge_ring + 1e-3)))
            pf.feats["f_hole"] = _hole_score(gray, m, ring)
            pf.info["ring_px"] = int(ring.sum())
            sq = _square(box, cfg.crop_scale, shape)
            crops_cad.append(cad_w[sq[1]:sq[3], sq[0]:sq[2]] if not (dx or dy) else
                             cv2.warpAffine(cad_w, M, (shape[1], shape[0]))[sq[1]:sq[3], sq[0]:sq[2]])
            crops_real.append(real[sq[1]:sq[3], sq[0]:sq[2]])
            crops_abs.append(absent_img[sq[1]:sq[3], sq[0]:sq[2]])
            owners.append(v)
        out[v] = pf
    if owners:
        e = embedder(crops_cad + crops_real + crops_abs)
        n = len(owners)
        ec, er, ea = e[:n], e[n:2 * n], e[2 * n:]
        for i, v in enumerate(owners):
            s_present = float(ec[i] @ er[i])
            s_absent = float(ec[i] @ ea[i])
            out[v].feats["f_feat"] = s_present - s_absent
            out[v].info.update(sim_cad_real=round(s_present, 4), sim_cad_absent=round(s_absent, 4),
                               embedder=embedder.kind)
    return out


def _hole_score(gray: np.ndarray, m: np.ndarray, ring: np.ndarray) -> float:
    """Evidence of an empty hole: a dark, roughly circular blob near the part centre.

    Returns (ring brightness - inner-disc brightness) / ring std, but only when the dark area is
    circular (Hough on the crop). Positive = hole-like (absent evidence); 0 when there is no circle.
    """
    filled = _fill(m)
    ys, xs = np.nonzero(filled)
    if len(xs) < 20 or ring.sum() < 20:
        return 0.0
    cx, cy = xs.mean(), ys.mean()
    r = math.sqrt(filled.sum() / math.pi)
    a, b = int(max(0, cx - 1.5 * r)), int(max(0, cy - 1.5 * r))
    crop = cv2.GaussianBlur(gray[b:int(cy + 1.5 * r), a:int(cx + 1.5 * r)].astype(np.uint8), (5, 5), 0)
    if crop.size == 0:
        return 0.0
    circles = cv2.HoughCircles(crop, cv2.HOUGH_GRADIENT, 1.2, r, param1=60, param2=14,
                               minRadius=int(0.35 * r), maxRadius=int(1.0 * r))
    if circles is None:
        return 0.0
    best = 0.0
    yy, xx = np.mgrid[:crop.shape[0], :crop.shape[1]]
    ring_mean, ring_std = float(gray[ring].mean()), float(gray[ring].std()) + 3.0
    for ccx, ccy, cr in circles[0][:3]:
        if math.hypot(ccx + a - cx, ccy + b - cy) > 0.5 * r:
            continue
        inner = (xx - ccx) ** 2 + (yy - ccy) ** 2 <= (0.7 * cr) ** 2
        if inner.sum() < 10:
            continue
        best = max(best, (ring_mean - float(crop[inner].mean())) / ring_std)
    return float(best)


# --------------------------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------------------------
@dataclass
class FusionModel:
    features: tuple
    mean: list
    scale: list
    coef: list
    bias: float
    source: str  # "logistic(LOIO)", "logistic(all)", "hand-tuned"

    def prob(self, feats: dict) -> float:
        z = self.bias
        for f, mu, sd, w in zip(self.features, self.mean, self.scale, self.coef):
            z += w * ((feats.get(f, 0.0) - mu) / sd)
        return 1.0 / (1.0 + math.exp(-z))

    def to_json(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_json(cls, d: dict) -> "FusionModel":
        return cls(**d)


def hand_tuned(cfg: Config) -> FusionModel:
    w = cfg.fallback_weights
    feats = tuple(cfg.fusion_features)
    return FusionModel(feats, [0.0] * len(feats), [1.0] * len(feats), [w.get(f, 0.0) for f in feats],
                       w.get("bias", 0.0), "hand-tuned")


def fit_logistic(X: np.ndarray, y: np.ndarray, feats: tuple, cfg: Config, source: str) -> FusionModel:
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    # class_weight balanced: 5 ABSENT vs ~50 PRESENT; without it the model just says PRESENT.
    clf = LogisticRegression(C=cfg.fusion_C, class_weight="balanced", max_iter=1000)
    clf.fit((X - mu) / sd, y)
    return FusionModel(feats, mu.tolist(), sd.tolist(), clf.coef_[0].tolist(), float(clf.intercept_[0]), source)


def decide(p: float, cfg: Config) -> str:
    if p >= cfg.p_present:
        return "PRESENT"
    if p <= cfg.p_absent:
        return "ABSENT"
    return "UNCERTAIN"


def large_part_probability(feats: dict, cfg: Config) -> float:
    """Box / covers / plates: present if the warped outline is supported by photo edges.

    No absent examples exist for large parts, so this is a calibrated rule, not a learned model:
    support at the threshold maps to p=0.5 and every +-0.1 of support moves the logit by ~1.5.
    """
    s = feats.get("f_outline", 0.0)
    z = 15.0 * (s - cfg.large_part_min_outline_support)
    return 1.0 / (1.0 + math.exp(-z))
