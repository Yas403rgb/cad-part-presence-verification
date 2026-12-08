"""All tunable thresholds live here so they are shared across every image (no per-image tuning).

Values can be overridden with a YAML file (``config.yaml`` at the repo root, or ``--config``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any


@dataclass
class Config:
    # ---------------- working resolution ----------------
    # 12 MP photos are far more than needed for a 1-2 cm fastener; ~1600 px keeps a bolt head at ~70 px.
    work_long_side: int = 1600

    # ---------------- mask decoding ----------------
    # The stencil BMP was resampled by the renderer, so every boundary between two stencil values
    # produces a 1-2 px line of *intermediate* values (e.g. value 1 along the 0|2 border). An opening
    # at full resolution removes those slivers without eroding real parts.
    mask_open_kernel_fullres: int = 5
    min_component_px_fullres: int = 400
    # A part with fewer pixels than this (at working resolution) cannot be judged reliably.
    min_visible_px: int = 150
    large_categories: tuple = ("box", "cover", "plate")

    # ---------------- registration ----------------
    match_long_side: int = 960          # resolution fed to LoFTR / SIFT
    ransac_thresh_px: float = 4.0       # at match resolution
    min_inliers: int = 15
    max_affine_cond: float = 20.0       # condition number of the 2x2 linear part of H
    max_perspective: float = 2e-3       # |h31|,|h32| at working resolution
    min_inside_frac: float = 0.95       # warped CAD silhouette must lie inside the photo
    chamfer_trunc_px: float = 20.0
    max_chamfer_px: float = 10.0        # mean truncated CAD-edge -> real-edge distance (working res)
    use_ecc_refinement: bool = True
    ecc_long_side: int = 800
    loftr_weights: str = "outdoor"

    # ---------------- per-part local refinement ----------------
    refine_min_radius_px: float = 15.0
    refine_radius_frac: float = 0.5
    refine_shift_penalty: float = 0.04  # chamfer px added per px of shift: a missing part must not wander
    refine_part_radius_px: float = 4.0  # extra per-part search after the stack-level snap

    # ---------------- presence ----------------
    dinov2_model: str = "facebook/dinov2-small"
    crop_scale: float = 1.6             # crop side = crop_scale * part size
    ring_inner_px: int = 4
    ring_outer_frac: float = 0.6
    p_present: float = 0.6
    p_absent: float = 0.4
    fusion_C: float = 0.3               # inverse L2 strength of the logistic fusion (small = strong reg.)
    fusion_features: tuple = ("f_edge", "f_outline", "f_feat", "f_resid")
    # Fallback weights in raw feature units (used when no ground truth / no compatible saved model):
    # the all-image logistic fit, rounded. Outline support dominates, as expected.
    fallback_weights: dict = field(default_factory=lambda: {
        "bias": -5.4, "f_edge": 2.2, "f_outline": 11.2, "f_feat": 7.6, "f_resid": 0.5})
    # Large parts: fraction of the warped outline that has a real edge within 3 px.
    large_part_min_outline_support: float = 0.25

    # ---------------- geometry check (Problem 2 prototype) ----------------
    # ISO 4032 / ISO 4017 across-flats: M10 -> 16 mm, M8 -> 13 mm. Used as an in-image ruler.
    across_flats_mm: dict = field(default_factory=lambda: {"M10": 16.0, "M8": 13.0, "default": 16.0})
    # Set just above the 2-D prototype's noise floor (parallax of heads standing ~8 mm proud of the face,
    # Hough jitter): ~3 mm mean / 6 mm max offset and +-20 % diameter on the clean photo. A calibrated
    # 6-DoF pose (docs/ARCHITECTURE.md) is what makes production tolerances like +-2 mm meaningful.
    location_tol_mm: float = 6.0
    dimension_tol_frac: float = 0.25

    # ---------------- drawing ----------------
    submission_width: int = 1920
    author: str = "Yaswanth Bandaru"
    author_email: str = "yaswanthbandaru04@gmail.com"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            default = Path(__file__).resolve().parent.parent / "config.yaml"
            path = default if default.exists() else None
        if path is not None:
            import yaml
            data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            known = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k not in known:
                    raise KeyError(f"Unknown config key in {path}: {k}")
                if isinstance(getattr(cfg, k), tuple) and isinstance(v, list):
                    v = tuple(v)
                setattr(cfg, k, v)
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
