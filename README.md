# CAD vs Real: Part Presence Verification

VizExperts AI Developer Intern assignment, by **Yaswanth Bandaru**.

Given a **real photo** of an assembly, a **CAD render** of it, a per-part **stencil mask** of the render and a
**JSON** part map, decide for every part whether it is **PRESENT** or **ABSENT** in the real photo (Problem 1), and
design how to also verify each present part's **location and dimensions** against the CAD (Problem 2, with a working
2-D prototype).

![submission](docs/images/SUBMISSION_SCREENSHOT.png)

## Run it (3 commands)

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt
python run_all.py
```

The data is expected in `./data/AI_sample_CAD/...` (unzip `AI_sample_CAD-*.zip` into `./data/`). Results go to
`./outputs/<case>/`, plus `outputs/SUBMISSION_SCREENSHOT.png` and `outputs/metrics.md`. A full CPU run takes
about 1.5 min; `--fast` skips the learned matcher. Other entry points: `python -m pytest -q` (35 tests) and
`streamlit run app.py` (demo where you can upload your own four files).

## Approach

![pipeline](docs/pipeline_p1.png)

1. **Load.** Both file-naming conventions are accepted. The stencil is the red channel of the BMP. A 5×5 opening
   removes the 1–2 px lines of in-between label values that the renderer leaves along part borders. Parts with 0 px
   (or only such slivers, or <150 px) become `NOT_VISIBLE_IN_CAD_VIEW` ("cannot be verified from this viewpoint"),
   never ABSENT.
2. **Register CAD → photo.** Candidates: LoFTR, SIFT (CLAHE + gradient images), manual/seeded point pairs, and the
   identity prior. Each is validated (inliers, determinant, condition number, perspective, silhouette inside the
   frame, edge chamfer), refined by ECC on gradient images, and the lowest chamfer wins. On this data the learned
   and handcrafted matchers fail across the render→photo gap and are *rejected by validation*; the prior/manual
   candidates refined by ECC are selected (chamfer 4.9–8.3 px).
3. **Local snap per fastener stack.** One homography cannot model a 3-D object. Each head+washer stack is snapped by
   **oriented chamfer** matching of its *texture-free stencil outline* against photo edges, with a shift penalty,
   then each part may move ±4 px more.
4. **Evidence per part, present vs absent hypothesis.** The "absent" view is made by **inpainting the part's footprint
   from its own surroundings**, i.e. what bare panel would look like there. Features:
   * `f_outline`: fraction of the CAD outline with a same-orientation photo edge within 2 px;
   * `f_edge`: NCC of gradient maps over the part's own pixels;
   * `f_feat`: DINOv2-small cos(CAD, real) − cos(CAD, inpainted);
   * `f_resid`: colour residual real vs inpainted, normalised by local texture.
5. **Fuse.** L2-regularised logistic regression, evaluated **leave-one-image-out** (each photo is decided by a model
   that never saw it). p ≥ 0.6 PRESENT, p ≤ 0.4 ABSENT, otherwise **UNCERTAIN** (human review). Large parts (box,
   covers) use an outline-support rule. All thresholds are shared by every image. The golden `BG_00.png` is **never**
   used by the detector; it was used only to build the ground truth.

Details and every judgment call: [DECISIONS.md](DECISIONS.md).

## Results

Ground truth: `data/ground_truth.json` (5 photos, 60 scored parts, 5 ABSENT). Evidence crops are in
`data/gt_evidence/`.

| Case | What was changed in the photo | Detector says | Correct? |
|---|---|---|---|
| BG_00 | nothing (all 13 scored parts present) | 14 PRESENT | ✅ |
| BG_00_TestImage | top-right hex head + washer painted out | **ABSENT: Hex nut .021, Large washer 1** | ✅ |
| BG_00_TestImage2 | top-right head+washer re-pasted rotated and pixelated | 13 PRESENT, washer **UNCERTAIN** (p=0.59) | ⚠️ review |
| BG_00_TestImage3 | top-left hex head covered by a scribble | **ABSENT: Hex nut .017** | ✅ |
| TestCase2_BG_00 | top two plate bolts missing (empty holes) | **ABSENT: M8 Bolt 2, M8 Bolt 1** | ✅ |

**All cases:** accuracy 0.983 (UNCERTAIN counted as wrong), ABSENT precision 1.00, ABSENT recall 1.00,
**0 false alarms**, 1 uncertain. Full table, confusion matrix and ablation: `outputs/metrics.md`.

Fallback check: in a fresh environment where `transformers` failed to install, the pipeline fell back to HOG features automatically. It still found all 5 ABSENT parts with 0 false alarms, but flagged 4 more parts UNCERTAIN (accuracy 0.917).

| TestImage (painted out) | TestCase2 (missing bolts) |
|---|---|
| ![](docs/images/BG_00_TestImage__absent_parts.jpg) | ![](docs/images/TestCase2_BG_00__absent_parts.jpg) |

Registration sanity check (yellow = warped silhouette and rim, cyan = warped part outlines, magenta = after local snap):

![](docs/images/BG_00_TestImage3__registration_overlay.jpg)

### Per-case outputs (`outputs/<case>/`)
* `result_side_by_side.png`: CAD (left) | Real (right). Green = present, red = absent (dashed box +
  `MISSING: name` on the photo), amber = uncertain. Matching IDs on both sides; table and summary bar included.
* `present_parts.png` / `absent_parts.png`: assignment points 1 and 2 separately; the latter includes zoomed CAD vs
  Real evidence tiles.
* `registration_overlay.png`, `registration_checkerboard.png`, `geometry_check.png` (Problem 2 prototype),
  `report.json`, `report.csv`.

## Problem 2: location and dimension verification

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers capture → calibration → 6-DoF CAD pose (PnP + render-and-compare)
→ part registration → presence → location (back-projection to the part's plane, mm) → dimensions (instance
segmentation trained on CAD synthetics, IoU / Hausdorff in mm) → tolerance engine with guard bands → HMI/MES. It also
covers synthetic data, deployment and failure modes.

![architecture](docs/architecture.png)

Prototype: `cad_part_verifier/geometry_check.py` measures each present fastener in the photo (Hough circle), compares
it with the warped CAD part, converts to mm using the hex heads' across-flats (M10 = 16 mm, M8 = 13 mm) and flags
`LOCATION_DEVIATION` / `DIMENSION_DEVIATION`. It is a **2-D homography approximation**. Heads standing proud of the
face already show 2–6 mm of parallax, which is why production needs the calibrated pose.

![geometry](docs/images/BG_00__geometry_check.jpg)

## Limitations

* **Tiny labelled set** (5 ABSENT parts across 2 assemblies). The fusion weights and LOIO metrics are indicative, not a
  validated error rate. The feature set was fixed by reasoning, not by searching on these labels.
* **Registration relies on a prior** (CAD camera ≈ photo camera) or manual points. Off-the-shelf LoFTR/SIFT did not
  bridge the render→photo gap here. A very different viewpoint would need clicked points (`tools/pick_points.py`) or
  a fixture.
* **Grazing slivers.** Part 27 (a nut seen edge-on at the box's left edge) cannot be judged from the photo's viewpoint
  but is predicted PRESENT from bedsheet edges. It is labelled AMBIGUOUS and excluded from the scores.
* **Tampered-but-present parts** (TestImage2) come out UNCERTAIN, not PRESENT. That is the right outcome for a review
  queue, but it counts against accuracy.
* The geometry check is a 2-D approximation with loose tolerances (6 mm / 25 %).

## Future work

Synthetic training data from the CAD (stencil = free labels; render with parts hidden for "absent" examples);
render-and-compare 6-DoF pose; multi-view fusion; a learned instance segmenter for true dimensions; and an appearance
"tamper/anomaly" score to separate *different* from *missing*.

## Repository layout

```
cad_part_verifier/   io.py registration.py presence.py pipeline.py visualize.py report.py config.py geometry_check.py
run_all.py           one command for every case in ./data
app.py               Streamlit demo
tools/               build_ground_truth.py, pick_points.py (manual/seeded points), draw_architecture.py
data/                ground_truth.json, manual_points/, gt_evidence/   (images not committed)
models/              fusion_model.json (trained on all GT images)
docs/                ARCHITECTURE.md, diagrams, images/ (final screenshots)
report/              VizExperts_Assignment_Report.pdf
tests/               pytest
```

## Publishing to GitHub

The repo is initialised and committed locally. To publish it (with the GitHub CLI):

```powershell
gh repo create cad-part-presence-verification --public --source . --push
```

or create an empty public repo `cad-part-presence-verification` on github.com and run:

```powershell
git remote add origin https://github.com/<your-user>/cad-part-presence-verification.git; git push -u origin main
```
