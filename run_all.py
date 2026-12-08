"""Run every case found under ./data and write ./outputs.

    python run_all.py                 # full pipeline (LoFTR + SIFT + manual points + identity prior)
    python run_all.py --fast          # skip the learned matcher (CPU-friendly, same results here)
    python run_all.py --cases BG_00_TestImage TestCase2_BG_00
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from cad_part_verifier.config import Config
from cad_part_verifier.io import discover_cases
from cad_part_verifier.pipeline import analyze_case, decide_case, feature_matrix
from cad_part_verifier.presence import Embedder, FusionModel, fit_logistic, hand_tuned
from cad_part_verifier.registration import checkerboard, overlay_image
from cad_part_verifier.report import evaluate, metrics_markdown, write_case_report
from cad_part_verifier import visualize as viz

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("run_all")


def imwrite(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))   # survives non-ASCII Windows paths


def build_models(results, gt, cfg: Config, embedder_kind: str, model_path: Path, save: bool = True):
    """Return ({case_id: model used for that case}, note, ablation rows).

    With ground truth: each case is decided by a model trained WITHOUT that image (leave-one-image-out),
    so reported metrics are honest; a model trained on all images is saved for new data (app.py).
    Without ground truth: the saved model if it was trained with the same embedder, else hand-tuned.
    """
    feats = tuple(cfg.fusion_features)
    X, y, groups, _ = feature_matrix(results, gt, feats) if gt else (np.zeros((0, len(feats))), np.zeros(0), [], [])
    per_case: dict[str, FusionModel] = {}
    ablation = []
    if gt and len(set(y.tolist())) == 2:
        try:
            for r in results:
                cid = r.case.case_id
                tr = groups != cid
                if len(set(y[tr].tolist())) < 2:
                    per_case[cid] = hand_tuned(cfg)
                    continue
                per_case[cid] = fit_logistic(X[tr], y[tr], feats, cfg, "logistic, leave-one-image-out")
            full = fit_logistic(X, y, feats, cfg, f"logistic (all GT images, embedder={embedder_kind})")
            if save and len(set(groups.tolist())) >= 2:
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.write_text(json.dumps({**full.to_json(), "embedder": embedder_kind}, indent=2),
                                      encoding="utf-8")
            note = (f"L2 logistic regression on {list(feats)} (C={cfg.fusion_C}, balanced classes), "
                    f"{len(y)} labelled small parts ({int((y == 0).sum())} ABSENT). Each image is scored by a model "
                    f"trained on the other images only. Weights trained on all images saved to {model_path.name}.")
            ablation = _ablation(results, gt, cfg)
            return per_case, note, ablation
        except ImportError as e:
            log.warning("sklearn unavailable (%s); falling back", e)
    model = None
    if model_path.exists():
        d = json.loads(model_path.read_text(encoding="utf-8"))
        if d.pop("embedder", None) == embedder_kind:
            model = FusionModel.from_json(d)
            note = f"saved model {model_path.name} ({model.source})"
    if model is None:
        model = hand_tuned(cfg)
        note = "hand-tuned weights from config (no ground truth / no compatible saved model)"
    return {r.case.case_id: model for r in results}, note, ablation


def _ablation(results, gt, cfg):
    import itertools
    all_f = ("f_edge", "f_outline", "f_feat", "f_resid", "f_texture", "f_hole")
    rows = []
    sets = [tuple(cfg.fusion_features)] + [s for k in (1, 2) for s in itertools.combinations(all_f, k)] + [all_f]
    for fs in sets:
        X, y, g, _ = feature_matrix(results, gt, fs)
        P = np.zeros(len(y))
        for cid in sorted(set(g)):
            tr = g != cid
            if len(set(y[tr].tolist())) < 2:
                P[~tr] = 0.5
                continue
            m = fit_logistic(X[tr], y[tr], fs, cfg, "")
            P[~tr] = [m.prob(dict(zip(fs, row))) for row in X[~tr]]
        pred = np.where(P >= cfg.p_present, 1, np.where(P <= cfg.p_absent, 0, -1))
        rows.append((fs, (int(((pred == 0) & (y == 0)).sum()), int(((pred != 0) & (y == 0)).sum()),
                          int(((pred == 0) & (y == 1)).sum()), int((pred == -1).sum()))))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--fast", action="store_true", help="skip LoFTR (learned matcher)")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--work-long-side", type=int, default=None, help="override working resolution")
    ap.add_argument("--no-gt", action="store_true",
                    help="ignore data/ground_truth.json (use the saved fusion model, no metrics)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = Config.load(a.config)
    if a.work_long_side:
        cfg.work_long_side = a.work_long_side
    specs = discover_cases(a.data)
    if a.cases:
        specs = [s for s in specs if s.case_id in a.cases]
    if not specs:
        log.error("No cases found under %s (need real + CAD + mask + json in one folder)", a.data)
        return 1
    log.info("Cases: %s", ", ".join(s.case_id for s in specs))
    methods = ("sift", "manual", "identity") if a.fast else ("loftr", "sift", "manual", "identity")

    t0 = time.time()
    embedder = Embedder(cfg)
    results = []
    for spec in specs:
        log.info("== %s", spec.case_id)
        r = analyze_case(spec, cfg, embedder, a.data / "manual_points", methods)
        log.info("   registration: %s (chamfer %.2f px) timings %s", r.reg.method, r.reg.chamfer, r.timings)
        results.append(r)

    gt_path = a.data / "ground_truth.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() and not a.no_gt else None
    publish = a.out.resolve() == (ROOT / "outputs").resolve()   # only the canonical run updates repo artefacts
    models, model_note, ablation = build_models(results, gt, cfg, embedder.kind,
                                                ROOT / "models" / "fusion_model.json", save=publish)
    log.info("Fusion: %s", model_note)

    try:
        from cad_part_verifier.geometry_check import geometry_check, draw_geometry
    except ImportError:
        geometry_check = None

    a.out.mkdir(parents=True, exist_ok=True)
    for r in results:
        decide_case(r, models[r.case.case_id], cfg)
        od = a.out / r.case.case_id
        if geometry_check is not None:
            r.geometry = geometry_check(r, cfg)
            imwrite(od / "geometry_check.png", draw_geometry(r, cfg))
        imwrite(od / "registration_overlay.png",
                overlay_image(r.case.real, r.case.cad, r.reg.H, r.case.masks, r.refined, r.reg.method))
        imwrite(od / "registration_checkerboard.png", checkerboard(r.case.real, r.case.cad, r.reg.H))
        imwrite(od / "result_side_by_side.png", viz.side_by_side(r))
        imwrite(od / "present_parts.png", viz.present_view(r))
        imwrite(od / "absent_parts.png", viz.absent_view(r))
        write_case_report(r, od, {"embedder": embedder.kind, "embedder_note": embedder.note,
                                  "fusion_model": models[r.case.case_id].to_json()})
        c = r.counts()
        log.info("   %s: present %d absent %d uncertain %d not-visible %d", r.case.case_id, c["PRESENT"],
                 c["ABSENT"], c["UNCERTAIN"], c["NOT_VISIBLE_IN_CAD_VIEW"])
        for p in r.case.visible_parts:
            d = r.decisions[p.value]
            if d["status"] != "PRESENT":
                log.info("      %s %s -> %s (p=%s)", p.value, p.display_name, d["status"], d["p_present"])

    if gt:
        ev = evaluate(results, gt)
        (a.out / "metrics.md").write_text(metrics_markdown(ev, model_note, ablation), encoding="utf-8")
        log.info("metrics -> %s", a.out / "metrics.md")

    # Submission composite: cases with missing parts first (one per dataset at least), then the rest.
    by_id = {r.case.case_id: r for r in results}
    chosen = [by_id[c] for c in ("BG_00_TestImage", "BG_00_TestImage3", "TestCase2_BG_00") if c in by_id]
    if not chosen:
        chosen = sorted(results, key=lambda r: -r.counts()["ABSENT"])[:3]
    sub = viz.submission_composite(chosen, cfg.submission_width,
                                   f"CAD vs Real Part Presence Verification – {cfg.author} ({cfg.author_email})")
    imwrite(a.out / "SUBMISSION_SCREENSHOT.png", sub)
    # Final images for the README (docs/images is tracked by git; outputs/ is not).
    if not publish:
        log.info("Done in %.1f s (outputs in %s)", time.time() - t0, a.out)
        return 0
    docs = ROOT / "docs" / "images"
    docs.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.out / "SUBMISSION_SCREENSHOT.png", docs / "SUBMISSION_SCREENSHOT.png")
    for r in results:
        for name in ("result_side_by_side.png", "registration_overlay.png", "absent_parts.png", "geometry_check.png"):
            src = a.out / r.case.case_id / name
            if src.exists():
                img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
                imwrite(docs / f"{r.case.case_id}__{name.replace('.png', '.jpg')}", viz.fit_width(img, 1600))
    log.info("Done in %.1f s. Upload: %s", time.time() - t0, a.out / "SUBMISSION_SCREENSHOT.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
