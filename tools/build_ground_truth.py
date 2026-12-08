"""Build data/ground_truth.json and evidence crops.

The pixel diff against the golden photo BG_00.png is used ONLY here, to find where the edited test
images were changed. The verdict for each changed region was then decided by looking at the crops
(saved to data/gt_evidence/). The detector itself never sees BG_00 as a reference.

Labels: PRESENT, ABSENT, AMBIGUOUS (cannot be judged from the photo; excluded from metrics).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cad_part_verifier.config import Config  # noqa: E402
from cad_part_verifier.io import discover_cases, load_case, read_image  # noqa: E402

DATA = ROOT / "data"
EVID = DATA / "gt_evidence"

# Human decisions made after inspecting the evidence crops. Keyed by case id -> stencil value.
# Everything visible and not listed here is PRESENT.
DECISIONS: dict[str, dict[int, tuple[str, str]]] = {
    "BG_00": {},
    "BG_00_TestImage": {
        24: ("ABSENT", "Top-right hex head painted out with panel colour (diff region 2608-2952 x 874-1144)"),
        10: ("ABSENT", "Top-right large washer painted out together with the head"),
    },
    "BG_00_TestImage2": {
        24: ("PRESENT", "Region edited: head+washer re-pasted rotated ~180 deg, upscaled/pixelated, same centre "
                        "and size. A hex head is still physically there -> PRESENT (tampered appearance)"),
        10: ("PRESENT", "Washer ring still visible around the re-pasted head (tampered appearance)"),
    },
    "BG_00_TestImage3": {
        25: ("ABSENT", "Top-left hex head replaced by a brown scribble pattern (diff region 1456-1636 x 984-1150); "
                       "foreign object -> original part ABSENT"),
        7: ("PRESENT", "Washer ring around the scribble is untouched"),
    },
    "TestCase2_BG_00": {
        30: ("ABSENT", "Top-left plate bolt missing: empty hole visible"),
        31: ("ABSENT", "Top-right plate bolt missing: empty hole visible"),
    },
}
# Parts whose presence cannot be judged from the photo at all (applies to every photo of that dataset).
AMBIGUOUS: dict[str, dict[int, str]] = {
    "AI_sample_CAD": {
        27: "Exterior nut on the left wall is a 35-px grazing sliver in the CAD view; the photo's viewpoint "
            "does not show the box's left exterior, so presence cannot be judged",
    },
}


def diff_regions(ref: np.ndarray, img: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    d = np.abs(img.astype(np.int32) - ref.astype(np.int32)).sum(2) > 60
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(d)
    return [(int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3]), int(st[i, 4]))
            for i in range(1, n) if st[i, 4] > 3000]


def main() -> None:
    cfg = Config()
    EVID.mkdir(parents=True, exist_ok=True)
    gt: dict = {"_doc": __doc__.strip(), "cases": {}}
    golden_cache: dict[Path, np.ndarray] = {}
    for spec in discover_cases(DATA):
        case = load_case(spec, cfg)
        golden_path = spec.real_path.parent / "BG_00.png"
        entry: dict = {"dataset": spec.dataset, "real": spec.real_path.name, "diff_regions_fullres": [], "parts": {}}
        if golden_path.exists() and golden_path != spec.real_path:
            golden = golden_cache.setdefault(golden_path, read_image(golden_path))
            regions = diff_regions(golden, case.real_full)
            entry["diff_regions_fullres"] = [list(r) for r in regions]
            for i, (x1, y1, x2, y2, _) in enumerate(regions):
                pad = 120
                a, b = max(0, x1 - pad), max(0, y1 - pad)
                crop = np.hstack([golden[b:y2 + pad, a:x2 + pad], case.real_full[b:y2 + pad, a:x2 + pad]])
                cv2.imwrite(str(EVID / f"{spec.case_id}_region{i}_golden_vs_test.png"), crop)
                # Which CAD parts overlap this region (hint only: CAD and photo are roughly aligned).
                hits = np.unique(case.stencil_full[y1:y2, x1:x2], return_counts=True)
                print(spec.case_id, "region", (x1, y1, x2, y2), "CAD stencil hits:",
                      {int(v): int(c) for v, c in zip(*hits) if v and c > 2000})
        for p in case.visible_parts:
            status, why = "PRESENT", "Visually present in the photo"
            amb = AMBIGUOUS.get(spec.dataset, {}).get(p.value)
            if amb:
                status, why = "AMBIGUOUS", amb
            if p.value in DECISIONS.get(spec.case_id, {}):
                status, why = DECISIONS[spec.case_id][p.value]
            entry["parts"][str(p.value)] = {"name": p.name, "display_name": p.display_name,
                                            "status": status, "evidence": why}
        gt["cases"][spec.case_id] = entry
        # Evidence crop of every non-trivial decision.
        for v, (status, _) in DECISIONS.get(spec.case_id, {}).items():
            ys, xs = np.nonzero(case.stencil_full == v)
            cx, cy, r = int(xs.mean()), int(ys.mean()), 260
            crop = case.real_full[max(0, cy - r):cy + r, max(0, cx - r):cx + r].copy()
            cv2.putText(crop, f"{v} {status}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
            cv2.imwrite(str(EVID / f"{spec.case_id}_part{v}_{status}.png"), crop)
    out = DATA / "ground_truth.json"
    out.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    n = {s: sum(1 for c in gt["cases"].values() for p in c["parts"].values() if p["status"] == s)
         for s in ("PRESENT", "ABSENT", "AMBIGUOUS")}
    print("wrote", out, n)


if __name__ == "__main__":
    main()
