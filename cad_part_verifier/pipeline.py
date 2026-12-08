"""Glue: load -> register -> refine -> features. Decisions are made in run_all (they need the fusion model)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config
from .io import Case, CaseSpec, load_case
from .presence import Embedder, PartFeatures, compute_features
from .registration import Registration, manual_points_path, oriented_distance_maps, refine_parts, register

log = logging.getLogger(__name__)


@dataclass
class CaseResult:
    case: Case
    reg: Registration
    refined: dict[int, dict]
    features: dict[int, PartFeatures]
    timings: dict = field(default_factory=dict)
    decisions: dict[int, dict] = field(default_factory=dict)   # filled by decide_case


def analyze_case(spec: CaseSpec, cfg: Config, embedder: Embedder, manual_root: Path | None,
                 methods: tuple = ("loftr", "sift", "manual", "identity")) -> CaseResult:
    t = {}
    t0 = time.time()
    case = load_case(spec, cfg)
    t["load_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    mp = manual_points_path(spec.case_id, spec.dataset, manual_root) if manual_root else None
    reg = register(case.cad, case.real, cfg, case.scale, mp, methods, case.masks)
    t["register_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    large = {p.value for p in case.visible_parts if p.is_large}
    dts = oriented_distance_maps(case.real)
    refined = refine_parts(case.cad, case.real, reg.H, case.masks, large, cfg, dts)
    t["refine_s"] = round(time.time() - t0, 2)

    t0 = time.time()
    feats = compute_features(case, reg.H, refined, embedder, cfg)
    t["features_s"] = round(time.time() - t0, 2)
    return CaseResult(case, reg, refined, feats, t)


def feature_matrix(results: list[CaseResult], gt: dict | None, feats: tuple):
    """Rows for every small visible part with a PRESENT/ABSENT label. Returns X, y, groups, keys."""
    X, y, g, keys = [], [], [], []
    for r in results:
        labels = (gt or {}).get("cases", {}).get(r.case.case_id, {}).get("parts", {})
        for p in r.case.visible_parts:
            if p.is_large or p.value not in r.features:
                continue
            lab = labels.get(str(p.value), {}).get("status")
            if lab not in ("PRESENT", "ABSENT"):
                continue
            X.append([r.features[p.value].feats.get(f, 0.0) for f in feats])
            y.append(1 if lab == "PRESENT" else 0)
            g.append(r.case.case_id)
            keys.append((r.case.case_id, p.value))
    return np.array(X, float), np.array(y, int), np.array(g), keys


def _counts(self: CaseResult) -> dict:
    c = {"PRESENT": 0, "ABSENT": 0, "UNCERTAIN": 0, "NOT_VISIBLE_IN_CAD_VIEW": 0}
    for d in self.decisions.values():
        c[d["status"]] += 1
    c["visible"] = c["PRESENT"] + c["ABSENT"] + c["UNCERTAIN"]
    return c


CaseResult.counts = _counts


def explain(feats: dict, status: str) -> str:
    """One-line, human-readable reason built from the evidence that drove the decision."""
    bits = []
    o, e, r, f = (feats.get(k) for k in ("f_outline", "f_edge", "f_resid", "f_feat"))
    if o is not None:
        bits.append(f"outline support {o:.2f}")
    if e is not None:
        bits.append(f"edge NCC {e:+.2f}")
    if r is not None:
        bits.append(f"residual vs inpainted surroundings {r:.2f}")
    if f is not None:
        bits.append(f"DINOv2 CAD-vs-real minus CAD-vs-bare {f:+.2f}")
    if feats.get("f_hole", 0) > 0.3:
        bits.append(f"dark circular hole {feats['f_hole']:.2f}")
    head = {"PRESENT": "matches CAD", "ABSENT": "surface looks like bare panel / foreign object",
            "UNCERTAIN": "conflicting evidence"}[status]
    return f"{head}: " + ", ".join(bits)


def decide_case(res: CaseResult, model, cfg: Config) -> None:
    from .presence import decide, large_part_probability
    for p in res.case.parts:
        if p.visibility != "VISIBLE":
            res.decisions[p.value] = {"status": "NOT_VISIBLE_IN_CAD_VIEW", "p_present": None,
                                      "reason": p.visibility_reason}
            continue
        pf = res.features.get(p.value)
        if pf is None:
            res.decisions[p.value] = {"status": "UNCERTAIN", "p_present": None,
                                      "reason": "warped part falls outside the photo"}
            continue
        if p.is_large:
            prob = large_part_probability(pf.feats, cfg)
            st = decide(prob, cfg)
            reason = (f"large part: {pf.feats['f_outline']:.0%} of the warped outline has a matching photo edge "
                      f"(threshold {cfg.large_part_min_outline_support:.0%})")
        else:
            prob = model.prob(pf.feats)
            st = decide(prob, cfg)
            reason = explain(pf.feats, st)
        res.decisions[p.value] = {"status": st, "p_present": round(float(prob), 4), "reason": reason,
                                  "model": "large-part rule" if p.is_large else model.source}
