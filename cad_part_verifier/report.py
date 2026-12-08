"""report.json / report.csv per case, metrics.md across cases."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

STATUSES = ("PRESENT", "ABSENT", "UNCERTAIN")


def part_rows(res) -> list[dict]:
    rows = []
    inv = 1.0 / res.case.scale
    for p in res.case.parts:
        d = res.decisions[p.value]
        pf = res.features.get(p.value)
        r = res.refined.get(p.value)
        row = {"id": p.value, "name": p.name, "display_name": p.display_name, "category": p.category,
               "status": d["status"], "p_present": d.get("p_present"), "reason": d["reason"],
               "mask_px_fullres": p.px_full, "mask_px_work": p.px_work}
        if r is not None and r["mask_real"].any():
            ys, xs = np.nonzero(r["mask_real"])
            row["bbox_real_fullres"] = [round(float(xs.min()) * inv), round(float(ys.min()) * inv),
                                        round(float(xs.max() + 1) * inv), round(float(ys.max() + 1) * inv)]
            row["local_offset_px_work"] = list(r["offset"])
        if pf is not None:
            row["features"] = {k: round(float(v), 4) for k, v in pf.feats.items()}
        if p.value in getattr(res, "geometry", {}):
            row["geometry"] = res.geometry[p.value]
        rows.append(row)
    return rows


def write_case_report(res, out_dir: Path, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = part_rows(res)
    rep = {"case": res.case.case_id, "dataset": res.case.spec.dataset,
           "files": {k: str(getattr(res.case.spec, k).name) for k in ("real_path", "cad_path", "mask_path", "json_path")},
           "working_scale": res.case.scale, "summary": res.counts(),
           "registration": {"method": res.reg.method, "chamfer_px": round(res.reg.chamfer, 3),
                            "H_cad_to_real_work": np.round(res.reg.H, 6).tolist(),
                            "candidates": res.reg.candidates, "notes": res.reg.log},
           "timings_s": res.timings, "parts": rows}
    if extra:
        rep.update(extra)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2, default=_jsonable), encoding="utf-8")
    keys = ["id", "display_name", "name", "category", "status", "p_present", "reason", "mask_px_work",
            "bbox_real_fullres", "local_offset_px_work"]
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def evaluate(results, gt: dict) -> dict:
    """Confusion matrix of GT {PRESENT, ABSENT} vs prediction {PRESENT, ABSENT, UNCERTAIN}."""
    per_case, errors, ambiguous = {}, [], []
    total = {g: {p: 0 for p in STATUSES} for g in ("PRESENT", "ABSENT")}
    for res in results:
        labels = gt.get("cases", {}).get(res.case.case_id, {}).get("parts", {})
        if not labels:
            continue
        cm = {g: {p: 0 for p in STATUSES} for g in ("PRESENT", "ABSENT")}
        for p in res.case.visible_parts:
            g = labels.get(str(p.value), {}).get("status")
            pred = res.decisions[p.value]["status"]
            if g == "AMBIGUOUS":
                ambiguous.append((res.case.case_id, p, pred, res.decisions[p.value], labels[str(p.value)]["evidence"]))
                continue
            if g not in ("PRESENT", "ABSENT") or pred not in STATUSES:
                continue
            cm[g][pred] += 1
            total[g][pred] += 1
            if pred != g:
                errors.append((res.case.case_id, p, g, pred, res.decisions[p.value]))
        per_case[res.case.case_id] = cm
    return {"per_case": per_case, "total": total, "errors": errors, "ambiguous": ambiguous}


def _scores(cm) -> dict:
    n = sum(sum(r.values()) for r in cm.values())
    correct = cm["PRESENT"]["PRESENT"] + cm["ABSENT"]["ABSENT"]
    tp = cm["ABSENT"]["ABSENT"]
    pred_abs = cm["PRESENT"]["ABSENT"] + cm["ABSENT"]["ABSENT"]
    gt_abs = sum(cm["ABSENT"].values())
    unc = cm["PRESENT"]["UNCERTAIN"] + cm["ABSENT"]["UNCERTAIN"]
    return {"n": n, "accuracy": correct / n if n else float("nan"),
            "precision_absent": tp / pred_abs if pred_abs else float("nan"),
            "recall_absent": tp / gt_abs if gt_abs else float("nan"),
            "false_alarms": cm["PRESENT"]["ABSENT"], "uncertain": unc}


def _f(x):
    return "n/a" if x != x else f"{x:.3f}"


def metrics_markdown(ev: dict, model_note: str, ablation: list[tuple] | None = None) -> str:
    L = ["# Metrics: part presence vs `data/ground_truth.json`", "",
         f"Fusion model: {model_note}", "",
         "Accuracy counts UNCERTAIN as *not correct* (it is a request for human review, not an error type we hide). "
         "Parts labelled AMBIGUOUS in the ground truth are excluded and listed separately.", "",
         "## Per case", "",
         "| Case | Parts scored | Accuracy | Precision (ABSENT) | Recall (ABSENT) | False alarms | Uncertain |",
         "|---|---|---|---|---|---|---|"]
    for cid, cm in ev["per_case"].items():
        s = _scores(cm)
        L.append(f"| {cid} | {s['n']} | {_f(s['accuracy'])} | {_f(s['precision_absent'])} | {_f(s['recall_absent'])} | "
                 f"{s['false_alarms']} | {s['uncertain']} |")
    s = _scores(ev["total"])
    L.append(f"| **All** | **{s['n']}** | **{_f(s['accuracy'])}** | **{_f(s['precision_absent'])}** | "
             f"**{_f(s['recall_absent'])}** | **{s['false_alarms']}** | **{s['uncertain']}** |")
    L += ["", "## Confusion matrix (all cases)", "", "| GT \\ Predicted | PRESENT | ABSENT | UNCERTAIN |", "|---|---|---|---|"]
    for g in ("PRESENT", "ABSENT"):
        r = ev["total"][g]
        L.append(f"| **{g}** | {r['PRESENT']} | {r['ABSENT']} | {r['UNCERTAIN']} |")
    L += ["", "## Misclassifications / uncertain calls", ""]
    if not ev["errors"]:
        L.append("None.")
    for cid, p, g, pred, d in ev["errors"]:
        L.append(f"- **{cid}**, part {p.value} *{p.display_name}*: GT {g}, predicted {pred} "
                 f"(p={d.get('p_present')}). Reason: {d['reason']}")
    L += ["", "## Ambiguous ground truth (excluded from scores)", ""]
    for cid, p, pred, d, why in ev["ambiguous"]:
        L.append(f"- **{cid}**, part {p.value} *{p.display_name}*: predicted {pred} (p={d.get('p_present')}). GT note: {why}")
    if ablation:
        L += ["", "## Feature ablation (leave-one-image-out, same thresholds)", "",
              "Small data warning: 5 ABSENT examples. The feature set was chosen by reasoning (one cue each for "
              "outline geometry, gradient structure, learned appearance and 'something is there'), not by this table.", "",
              "| Features | ABSENT detected | Missed | False alarms | Uncertain |", "|---|---|---|---|---|"]
        for feats, (tp, miss, fa, unc) in ablation:
            L.append(f"| {', '.join(feats)} | {tp} | {miss} | {fa} | {unc} |")
    return "\n".join(L) + "\n"
