# Decisions log

Choices made while building the submission. Each entry gives the reason and, where it matters, what was tried first.

## Data

1. **File naming.** The e-mail promised `*_Real.jpeg / *_CAD.png / *_Mask.png / *_PartNamesToPixelMap.json`, but the
   zip has `BG_* / FG_* / Mask_* / 0000.json`. `io.file_role` accepts both. Every folder with one CAD, mask and JSON
   plus ≥1 real photo becomes one case per photo. Case ids: `BG_00`, `BG_00_TestImage[2,3]`, `TestCase2_BG_00`.
2. **JSON top-level key is ignored.** TestCase2's key is `0000_00.bmp`, which is not the mask's file name. A flat
   `{name: value}` map is also accepted.
3. **Stencil = red channel** (OpenCV index 2); G and B are checked to be 0. Grey masks are accepted too.
4. **Stencil resampling slivers.** Many part values occur only as 1–2 px lines along borders between other parts. For
   example, value 1 (`side_cover`) appears as 4333 px along the 0|2 boundary. These come from the renderer
   interpolating label values. A 5×5 opening at full resolution plus a 400 px minimum component removes them. Such
   parts are reported as `NOT_VISIBLE_IN_CAD_VIEW` ("only N px of boundary slivers"), never ABSENT. After cleaning:
   **14 visible parts in dataset 1, 8 in TestCase2**.
5. **Alpha is dropped.** TestImage2's 304 alpha<255 pixels sit exactly in the edited region; they are an editing
   artefact.
6. **Working resolution** is 1600 px on the long side (scale 0.397 / 0.551). Bolt heads stay ~70 px wide. Reports give
   bounding boxes in full-resolution coordinates.
7. **Category** comes from regex on the name. The case-1 parts called "hex nut … BRep" are, visually, the hex heads on
   the front washers. They keep category `nut` (from the name) but are treated like any small fastener.

## Ground truth (`data/ground_truth.json`, `tools/build_ground_truth.py`)

8. Diff against `BG_00.png` (|ΔRGB|>60, 5×5 opening, components >3000 px) is used **only** to locate the edits. The
   detector never reads BG_00 as a reference. Each changed region was then inspected visually (crops in
   `data/gt_evidence/`):
   * **TestImage**: top-right hex head (24) and its washer (10) painted over with panel colour → both ABSENT.
   * **TestImage3**: top-left hex head (25) covered by a brown scribble → ABSENT (foreign object replaces the part).
     Its washer (7) is untouched → PRESENT.
   * **TestImage2**: judgment call. The top-right head+washer region was cut out and the same head+washer pasted back
     rotated ~180°, upscaled and pixelated, at the same centre and size. A bolt head and a washer are still physically
     at that location, so the ground truth says **PRESENT (tampered appearance)**. The detector flags the washer as
     UNCERTAIN, which is the behaviour we want for a human-review path. Under a strict "edited = absent" reading,
     these two labels would flip.
   * **TestCase2**: top two plate bolts (30, 31) ABSENT (empty holes). The mask has no washer or nut pixels there.
9. **Part 27 is AMBIGUOUS** (excluded from metrics). It is the exterior nut on the left wall, a 35 px grazing sliver in
   the CAD view. The photo is taken from a slightly different viewpoint that does not show the box's left exterior.
   The detector calls it PRESENT, because outline support there comes from bedsheet edges. This is listed in
   `metrics.md` and in the limitations.

## Registration

10. **Candidates:** LoFTR (kornia, outdoor weights) → SIFT (CLAHE + gradient images) → manual points → identity prior.
    Every candidate is validated: ≥15 inliers for matchers; det of the linear part in (0.2, 5); condition number < 20;
    |h31|,|h32| < 2e-3; ≥95 % of the warped silhouette inside the image; mean truncated chamfer (CAD structural edges →
    photo Canny) < 10 px. ECC on gradient images then refines **every** valid candidate, and the lowest chamfer wins.
11. **What happened:** LoFTR found 60 matches / 20 inliers (case 1) and 21 / 8 (case 2). Validation rejected both (the
    silhouette left the frame, extreme perspective). SIFT gets ≤19 inliers with degenerate geometry and is rejected.
    The render/photo domain gap is too large for off-the-shelf matchers on these images. The **identity prior**
    (the CAD camera was clearly set up to mimic the photo) and the **seeded manual points**, both refined by ECC, pass
    validation with chamfer 4.9–8.3 px. Every overlay was checked by eye: `outputs/*/registration_overlay.png`,
    `registration_checkerboard.png`.
12. **Manual points** (`data/manual_points/<dataset>.json`) were seeded by `tools/pick_points.py --seed`. CAD
    centres come from the stencil (enclosing circle of each washer, or bolt in TestCase2). Real centres are Hough
    circles found in the photo itself, independent of any homography. Washers (flat on the face) were used rather than
    heads because heads stand proud and show parallax. The interactive click mode is still available.
13. **Chamfer threshold raised 8 → 10 px.** The edited PNGs were re-saved smoother, so they have fewer photo edges; the
    same geometry scores ~1 px worse. A 60 px shift still scores >11 px and is rejected (unit-tested).
14. **CAD edges for validation and overlays** = stencil label boundaries + silhouette + Canny on a median-filtered
    render. Plain Canny on the render was dominated by its rust/scratch texture.
15. **Local refinement: oriented chamfer instead of NCC.** The first version snapped parts with NCC on gradient
    magnitude. Looking at the overlays showed it locked onto render texture and real shadows, moving washers *off*
    target. It was replaced by an oriented-chamfer search of the texture-free stencil outline: 8 orientation bins,
    coarse-to-fine grid, penalty 0.04 px per px of shift so a missing part does not wander. The whole stack
    (head + washer) is snapped together first, then each part may move another ±4 px (parallax of the head). Absent
    parts are drawn at the global-homography position, not the snapped one.

## Presence

16. **Absent hypothesis by inpainting.** "What bare panel looks like here" is made by inpainting the part's footprint
    (Telea) from its own surroundings. This works better than a context-ring crop: it is the same size and place, and
    it has the right background (washer under a head, panel under a washer).
17. **Features (4, chosen by reasoning, one per cue):** `f_outline` (oriented-chamfer support of the CAD outline),
    `f_edge` (masked NCC of gradient maps), `f_feat` (DINOv2-small cos(CAD, real) − cos(CAD, inpainted)) and
    `f_resid` (Lab difference real vs inpainted, normalised by local texture). `f_texture` and `f_hole`
    (dark-circle Hough) are still computed and reported. They are not in the model: with 5 positives, every extra
    weight is a liability, and `f_hole` only fires on one kind of absence. The ablation table in `metrics.md` is shown
    for transparency; it was not used to pick the set.
18. **DINOv2 on grey + CLAHE crops** for both domains, CLS ⊕ mean-patch embedding. Colour is the least transferable cue
    (cyan render vs grey paint, yellow CAD bolts vs silver ones). If the weights cannot be downloaded, HOG is used,
    logged, and the saved model is not applied (it was trained on DINOv2 features); hand-tuned weights are used instead.
19. **Fusion:** L2 logistic regression (C=0.3, balanced classes) fitted with **leave-one-image-out**. Each image is
    decided by a model that never saw it, so `metrics.md` is not trained-on-test. The model trained on all images is
    saved to `models/fusion_model.json` for new data (app, `--no-gt`). Thresholds: p≥0.6 PRESENT, p≤0.4 ABSENT,
    otherwise UNCERTAIN. Results were stable for C ∈ {0.1, 0.3, 1}.
20. **Large parts** (box, covers, plates) have no absent examples, so they use a fixed rule: logistic on outline
    support centred at 25 %.

## Problem 2

21. **Prototype is 2-D on purpose.** It shows the measurement and reporting logic. A homography cannot give mm-accurate
    positions for parts standing off the fitted plane, as noted in code and docs. The scale comes from hex-head
    across-flats (ISO M10 = 16 mm, M8 = 13 mm). On the clean photo the noise floor is about 3 mm (max 6 mm) and ±20 %
    diameter, so the prototype tolerances are 6 mm / 25 %. ±2 mm needs the calibrated pose described in
    `docs/ARCHITECTURE.md`.

## Engineering

22. Python 3.11 venv (the machine default is 3.14, for which CPU torch wheels are less certain). CPU torch from the
    PyTorch CPU index. Mermaid CLI is not installed (it needs a headless Chromium), so diagrams are drawn with
    matplotlib (`tools/draw_architecture.py`); a Mermaid block in ARCHITECTURE.md renders on GitHub.
23. `gh` CLI is not installed, so the repo is initialised and committed locally, and the README gives the exact push
    commands.
24. Images are written with `cv2.imencode(...).tofile()` and read with `np.fromfile` + `imdecode`, so non-ASCII
    Windows paths work.
