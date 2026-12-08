# Problem 2: Verifying location and dimensions of present parts against CAD

![architecture](architecture.png)

Problem 1 answers *is the part there?*. Problem 2 asks whether a part that is there sits **where the
CAD says** and has **the size the CAD says**, within tolerance. This document describes a production design.
`cad_part_verifier/geometry_check.py` is a small working prototype of steps 6–8 on top of the Problem 1 registration.

```mermaid
flowchart LR
  A[1 Capture<br/>fixed rig, controlled light] --> B[2 Calibration<br/>K, distortion, extrinsics]
  B --> C[3 CAD pose 6-DoF<br/>PnP+RANSAC, render-and-compare]
  C --> D[4 Part registration<br/>project parts, local snap]
  D --> E[5 Presence<br/>Problem 1]
  E --> F[6 Location check<br/>centroid offset in mm]
  F --> G[7 Dimension check<br/>instance mask vs CAD outline]
  G --> H[8 Tolerance engine<br/>per-part GD&T bands]
  H --> I[9 Decision + HMI<br/>PASS / FAIL / REVIEW]
  I --> J[10 MES logging]
  T[(Synthetic CAD renders<br/>+ real labels)] -.trains.-> G
  I -.review labels.-> T
```

## 1. Pipeline

| # | Stage | What it does | Output |
|---|---|---|---|
| 1 | Capture | Fixed camera rig or a jig that seats the assembly the same way each time. Diffuse dome or ring light, and a cross-polariser for bare steel. Triggered by the PLC. One to three views (front plus oblique) so every critical part is seen roughly face-on in at least one of them. | images + rig id |
| 2 | Calibration | Intrinsics `K` and lens distortion from a ChArUco/checkerboard (OpenCV `calibrateCamera`, reprojection error < 0.3 px). Extrinsics of each camera relative to the fixture. A daily self-check images a fiducial plate and raises an alarm if reprojection error drifts. | `K`, `dist`, `T_cam_fixture` |
| 3 | CAD pose estimation | 6-DoF pose of the assembly. A coarse pose comes from the fixture (known nominal pose) or from 2D–3D correspondences: CAD keypoints such as box corners and bolt-hole centres, matched with a learned matcher (LoFTR/LightGlue) between the photo and a CAD render at the nominal pose, then `solvePnPRansac`. It is then refined by **render-and-compare**: render CAD edges/silhouette at the current pose and minimise oriented chamfer / edge distance (or use a learned refiner like MegaPose). | `R, t` (CAD→camera) |
| 4 | Part-level registration | Project each part's 3-D mesh with `K[R|t]` and get its visible outline from the renderer's z-buffer (this replaces our stencil mask and also handles occlusion). A local 2-D snap per part (as in Problem 1) absorbs small residuals; its size is itself a location signal. | per-part projected mask, snap offset |
| 5 | Presence | Problem 1 (implemented). Absent parts skip steps 6–7. | PRESENT / ABSENT / UNCERTAIN |
| 6 | Location check | See §2. | offset (mm) per part |
| 7 | Dimension check | See §3. | size errors (mm, %), IoU, Hausdorff |
| 8 | Tolerance engine | Compare each measurement with that part's tolerance, minus the measurement uncertainty. | per-part verdicts |
| 9 | Decision + HMI | PASS / FAIL / **NEEDS REVIEW**, annotated image, part table. The operator's confirmation of a review case becomes a new label. | unit verdict |
| 10 | Logging / MES | Store images, CAD revision, model versions, all scores and verdicts, and latency per unit. Statistical process control on offsets (drift before failure). | audit trail |

## 2. Location verification

1. **Pose.** Using `K` and the CAD pose `R, t`, project every part's reference point `X_i` (its centroid, or better its
   *functional* point: the bolt axis where it meets the mating face) to `x̂_i = π(K(R X_i + t))`.
2. **Measurement.** Detect the real part's centre `x_i` in the image. Take the centroid of its instance mask (§3); for
   round or hexagonal fasteners, use a circle/ellipse fit to the head or washer, which is sub-pixel and robust to
   partial occlusion.
3. **Image offset → millimetres.** Back-project `x_i` onto the CAD plane the part sits on (the mating face,
   `n·X = d` in camera coordinates): intersect the ray `K⁻¹x_i` with that plane to get `X_i^meas`. The location error is
   `‖X_i^meas − X_i‖`, also split into in-plane (u, v) components on the face. For parts standing proud of the face
   (bolt heads, studs), use the plane at the head's height. This removes the parallax that a plain homography gets
   wrong; it is visible in our prototype (§6).
4. **Depth (optional).** With a structured-light or stereo depth camera, measure `X_i` directly. This also catches
   out-of-plane errors (a bolt not fully seated, i.e. standing proud) that one view cannot see.
5. **Multi-view and occlusion.** Each part is measured in the views where the CAD z-buffer says it is ≥ 70 % visible.
   Estimates are fused by uncertainty-weighted average (triangulate when two views see it). A part visible in no view
   is reported `NOT_VERIFIABLE`, as Problem 1 already does with `NOT_VISIBLE_IN_CAD_VIEW`.

## 3. Dimension verification

* **Scale.** Pixel → mm comes from calibration (`K`, pose, plane), not from guessing. Two independent cross-checks:
  a **fiducial** (ArUco/AprilTag of known size on the fixture), and **known standard parts**. An M10 hex head is
  16 mm across flats and an M8 head is 13 mm (ISO 4017/4032). The prototype uses only the latter, because the sample
  photos have no fiducial.
* **Segmentation of the real part.** Instance segmentation trained on synthetic CAD renders (§4): YOLOv8-seg or Mask R-CNN
  for speed, SAM / SAM-2 prompted with the projected CAD box for accuracy. Refine the boundary with sub-pixel edges
  (Canny + ellipse/line fit) when tolerances are tight.
* **Comparison with CAD.** Re-project the CAD outline at the estimated pose and compare in mm on the part's plane:
  width, height, diameter or across-flats, hole diameter, **IoU**, and the symmetric **Hausdorff / 95th-percentile
  boundary distance**. A wrong-size part (M8 instead of M10) changes diameter by about 20 %, which is far above the
  noise.
* **Tolerances** come from CAD PMI / GD&T (position tolerance, size ± tolerance) when available. Otherwise a per-part
  YAML (`config.yaml`-style) gives defaults per category, e.g. fasteners ±2 mm position and ±5 % size, panels ±1 mm
  edge position.
* **Measurement uncertainty.** Each measurement has a standard uncertainty (calibration residual, segmentation
  boundary noise, pose covariance from PnP). The tolerance engine uses **guard bands**: PASS if error + 2σ < tol, FAIL
  if error − 2σ > tol, otherwise NEEDS REVIEW. This follows ISO 14253-1 decision rules.

## 4. Training data

* **Synthetic first.** The CAD is the dataset. Render it in Blender (BlenderProc) or Unreal with domain randomisation:
  PBR materials (painted, galvanised, rusty), HDRI lighting, random backgrounds (the sample photos are on bedsheets
  and cushions), camera jitter around the rig pose, motion blur, and sensor noise. The **stencil pass gives
  pixel-perfect instance masks for free**, exactly like the `Mask_*.bmp` we were given. Rendering the same scene with
  parts **hidden** gives the "missing part" class, and rendering wrong-size or shifted parts gives location and
  dimension faults with exact ground truth.
* **Real data.** A few hundred labelled real images. Use SAM-assisted labelling, and build the queue by
  **active learning** from NEEDS-REVIEW cases.
* **Domain adaptation.** Fine-tune on the real set; apply style randomisation or translation (photo-like textures on
  renders); align features (e.g. DANN); and use gradient/edge-based inputs for geometric steps. Problem 1 already
  relies on edges because colour does not transfer from render to photo.

## 5. Production concerns

* **Fixture + lighting** reduce the problem far more than any model does. A jig fixes the pose to within a few mm and
  degrees, so the CAD pose only needs refining. Cross-polarised diffuse light removes most specular glare on bolts.
* **Confidence and human review.** Every stage emits a confidence. Low registration quality (chamfer, PnP inliers),
  UNCERTAIN presence or a measurement inside its guard band all route to **NEEDS REVIEW**, never a silent PASS.
* **Latency.** Target < 300 ms per view on an edge GPU (Jetson Orin / RTX A2000): matcher at 640 px, segmenter
  INT8 TensorRT, local snaps on CPU in parallel. Models are exported to **ONNX → TensorRT**.
* **Versioning.** Every verdict records the CAD revision, calibration id, and model + config hash. New models run in
  shadow mode against the current one before promotion. Score distributions are monitored for drift (new paint
  colour, new supplier's bolts).
* **Per-part configuration.** A YAML/DB record per part number gives tolerance bands, the critical/cosmetic class
  (critical parts can never be auto-passed while UNCERTAIN), the minimum visible fraction, and the preferred view.

## 6. Failure modes and mitigations

| Failure mode | Effect | Mitigation |
|---|---|---|
| Specular reflections on metal | false edges, blown highlights, missed heads | cross-polarised light, HDR capture, edge/geometry cues over colour, multi-view |
| Occlusion (cables, hands, other parts) | part looks absent | CAD z-buffer gives the expected visible fraction; occluded → NOT_VERIFIABLE, not ABSENT; second view |
| Look-alike parts (M8 vs M10, washer types) | wrong part passes presence | dimension check in mm (§3); markings on the head (OCR) if available |
| Pose ambiguity (symmetric box, planar face) | parts mapped to the wrong hole | fixture, fiducials, asymmetric features in PnP, render-and-compare with silhouette |
| One-view parallax (heads stand proud of the face) | apparent offsets of several mm | full 6-DoF pose + per-part plane (§2.3), not a single homography |
| Domain gap (render vs photo) | matcher fails (seen here: LoFTR got only 20 inliers) | fixture prior, edge-based registration, synthetic training with randomisation |
| Tampered / re-pasted image content (TestImage2) | presence ambiguous | appearance-consistency score → UNCERTAIN → human review |
| Camera bumped | systematic offsets on every part | daily calibration self-check, SPC alarm on mean offset |

## 7. What the prototype in this repo does (and does not)

`geometry_check.py` runs on every PRESENT small part, using the Problem 1 registration:

* expected centre/diameter = CAD part warped by the global homography;
* measured centre/diameter = a Hough circle fitted in the **photo** near the expected place (fallback: the local-snap
  offset);
* scale = median px/mm from the visible hex heads' across-flats (16 mm M10, 13 mm M8);
* reports offset (px, mm), diameter/area/bbox ratios and flags `LOCATION_DEVIATION` / `DIMENSION_DEVIATION` against
  `Config.location_tol_mm` / `dimension_tol_frac`; drawn to `outputs/<case>/geometry_check.png` with offset arrows.

**Honest limitation.** A homography is a 2-D approximation. It is exact only for the face it was fitted to. Bolt heads
stand roughly 8–10 mm proud of the panel, which already causes about 2–6 mm apparent offsets in the clean photo; Hough
fits on shiny metal add jitter. The prototype therefore runs with loose tolerances (6 mm / 25 %, the noise floor
measured on the clean photo). Production tolerances such as ±2 mm need a calibrated camera, a full CAD pose, and
per-part planes, as described above.
