"""Build report/VizExperts_Assignment_Report.pdf from the latest outputs (run run_all.py first)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT))

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceAfter=6, spaceBefore=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, spaceAfter=4, spaceBefore=8)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.0, leading=11.8, spaceAfter=3)
SM = ParagraphStyle("sm", parent=B, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=19, spaceAfter=2)
SUB = ParagraphStyle("s", parent=B, alignment=TA_CENTER, fontSize=10.5, textColor=colors.HexColor("#333333"))
W = A4[0] - 3.2 * cm


def img(path: Path, width: float, max_h: float | None = None):
    from PIL import Image as PImage
    w, h = PImage.open(path).size
    hh = width * h / w
    if max_h and hh > max_h:
        width, hh = max_h * w / h, max_h
    return Image(str(path), width=width, height=hh)


def bullets(items):
    return [Paragraph(f"&bull;&nbsp;{t}", B) for t in items]


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.2), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")])]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b2b2b")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.2)]
    t.setStyle(TableStyle(st))
    return t


def metrics_rows():
    from cad_part_verifier.report import _scores  # reuse the exact metric definitions
    rows = [["Case", "Scored", "Accuracy", "Prec. ABSENT", "Recall ABSENT", "False alarms", "Uncertain"]]
    gt = json.loads((ROOT / "data" / "ground_truth.json").read_text())
    total = {g: {p: 0 for p in ("PRESENT", "ABSENT", "UNCERTAIN")} for g in ("PRESENT", "ABSENT")}
    for cid in gt["cases"]:
        rep = json.loads((OUT / cid / "report.json").read_text())
        pred = {str(p["id"]): p["status"] for p in rep["parts"]}
        cm_ = {g: {p: 0 for p in ("PRESENT", "ABSENT", "UNCERTAIN")} for g in ("PRESENT", "ABSENT")}
        for v, lab in gt["cases"][cid]["parts"].items():
            if lab["status"] in ("PRESENT", "ABSENT") and pred.get(v) in cm_["PRESENT"]:
                cm_[lab["status"]][pred[v]] += 1
                total[lab["status"]][pred[v]] += 1
        s = _scores(cm_)
        rows.append([cid, s["n"], f"{s['accuracy']:.3f}", _f(s["precision_absent"]), _f(s["recall_absent"]),
                     s["false_alarms"], s["uncertain"]])
    s = _scores(total)
    rows.append(["All", s["n"], f"{s['accuracy']:.3f}", _f(s["precision_absent"]), _f(s["recall_absent"]),
                 s["false_alarms"], s["uncertain"]])
    return rows, total


def _f(x):
    return "n/a" if x != x else f"{x:.2f}"


def build():
    doc = SimpleDocTemplate(str(ROOT / "report" / "VizExperts_Assignment_Report.pdf"), pagesize=A4,
                            leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title="CAD vs Real Part Presence Verification", author="Yaswanth Bandaru (yaswanthbandaru04@gmail.com)")
    S = []
    S += [Paragraph("CAD vs Real Part Presence Verification", TITLE),
          Paragraph("VizExperts AI Developer Intern assignment &middot; Yaswanth Bandaru &middot; yaswanthbandaru04@gmail.com &middot; 9 Dec 2026", SUB),
          Spacer(1, 8)]
    S += [Paragraph("1. Problem", H2), Paragraph(
        "Each test case provides a real photo of a physical assembly, a CAD render of the same assembly, a stencil "
        "mask aligned pixel-perfect with the render (one value per part) and a JSON map from part names to stencil values. "
        "<b>Problem 1</b>: for every listed part, decide whether it is PRESENT or ABSENT in the real photo and highlight "
        "both groups. <b>Problem 2</b>: design an architecture that also checks the location and dimensions of the "
        "present parts. The data has two assemblies: dataset 1, with a golden photo and three edited test photos, and "
        "TestCase2, a different face whose plate is missing two bolts.", B)]
    S += [Paragraph("2. Data findings that shaped the design", H2)] + bullets([
        "File names differ from the e-mail (BG_/FG_/Mask_ vs *_Real/*_CAD/*_Mask). The loader accepts both and ignores "
        "the JSON's top-level key (TestCase2's key does not even match the mask's file name).",
        "The stencil is the <b>red channel</b> of a 24-bit BMP. The renderer resampled it, so borders between parts "
        "carry 1&ndash;2 px lines of in-between values (e.g. 'side_cover' = 4333 px of border lines only). A 5&times;5 "
        "opening removes them. Parts with 0 px, or only slivers, are <b>NOT_VISIBLE_IN_CAD_VIEW</b>, never ABSENT. "
        "14 parts are visible in dataset 1 and 8 in TestCase2.",
        "The CAD render is dark and textured (rust, scratches) while the photo is grey paint on a busy bedsheet. Colour "
        "does not transfer between the two domains; geometry (edges and outlines) does.",
        "Ground truth (5 photos, 60 scored parts, 5 ABSENT) was built from a pixel diff against the golden photo, used "
        "only to locate edits, plus visual inspection of crops. The detector never uses the golden photo. TestImage2 "
        "(head+washer re-pasted rotated and pixelated) is labelled PRESENT/tampered. One grazing sliver (part 27) is "
        "AMBIGUOUS and excluded."])
    S += [Paragraph("3. Method (Problem 1)", H2), img(DOCS / "pipeline_p1.png", W * 0.92)]
    S += [Paragraph("<b>Registration.</b> The candidates are LoFTR (kornia), SIFT on CLAHE and gradient images, "
                    "manual/seeded point pairs (washer centres from the stencil &harr; Hough circles in the photo), and "
                    "the identity prior. Every homography is validated: &ge;15 inliers for matchers; determinant, "
                    "condition number and perspective bounds; &ge;95&nbsp;% of the warped silhouette inside the frame; "
                    "and mean truncated chamfer from structural CAD edges to photo edges &lt; 10 px. Valid candidates "
                    "are refined with ECC on gradient images and the lowest chamfer wins. LoFTR found only 20/8 inliers "
                    "and SIFT gave degenerate fits, so validation <i>rejected</i> both. The ECC-refined prior/manual "
                    "candidates were chosen (chamfer 4.9&ndash;8.3 px) and every overlay was checked by eye.", B),
          Paragraph("<b>Local snap.</b> A homography is only exact for one plane. Each fastener stack is therefore "
                    "snapped by <i>oriented chamfer</i> matching of its texture-free stencil outline against photo "
                    "edges, with a shift penalty, and each part may then move &plusmn;4 px more (head parallax). An "
                    "earlier NCC-on-gradients snap locked onto render texture and shadows; I could see this in the "
                    "overlays, so it was replaced.", B),
          Paragraph("<b>Presence evidence.</b> Two hypotheses are compared at the registered location. The "
                    "<i>absent</i> view is synthesised by inpainting the part's footprint from its own surroundings "
                    "(bare panel under a washer, washer under a head). Four features, one per cue: "
                    "<b>f_outline</b>, the fraction of the CAD outline with a same-orientation photo edge within 2 px; "
                    "<b>f_edge</b>, gradient-map NCC on the part's own pixels; <b>f_feat</b>, DINOv2-small "
                    "cos(CAD, real) &minus; cos(CAD, inpainted); and <b>f_resid</b>, the colour residual between real "
                    "and inpainted, normalised by local texture.", B),
          Paragraph("<b>Fusion.</b> An L2 logistic regression (C=0.3, balanced classes) is fitted "
                    "<b>leave-one-image-out</b>, so every photo is judged by a model that never saw it. p&ge;0.6 is "
                    "PRESENT, p&le;0.4 is ABSENT, and anything in between is UNCERTAIN, which goes to human review. "
                    "Large parts use an outline-support rule. Thresholds are shared by all images.", B)]
    S.append(PageBreak())
    rows, total = metrics_rows()
    S += [Paragraph("4. Results", H2),
          table([[str(c) for c in r] for r in rows], [4.2 * cm, 1.5 * cm, 1.8 * cm, 2.2 * cm, 2.3 * cm, 2.2 * cm, 1.9 * cm]),
          Spacer(1, 5),
          Paragraph(f"Confusion (GT &rarr; predicted): PRESENT &rarr; {total['PRESENT']['PRESENT']} present / "
                    f"{total['PRESENT']['ABSENT']} absent / {total['PRESENT']['UNCERTAIN']} uncertain; ABSENT &rarr; "
                    f"{total['ABSENT']['ABSENT']} absent / {total['ABSENT']['PRESENT']} present / "
                    f"{total['ABSENT']['UNCERTAIN']} uncertain. All five missing parts were found: two painted-out "
                    "parts, a scribbled-over head and two empty bolt holes. There were no false alarms. The single "
                    "UNCERTAIN call is the tampered washer in TestImage2 (p=0.59), which is exactly the case a review "
                    "queue is for. The same results hold with the hand-tuned fallback weights.", B),
          img(OUT / "SUBMISSION_SCREENSHOT.png", W, max_h=15.5 * cm),
          Paragraph("Submitted screenshot: CAD (left) and Real (right) with matching IDs. Green is present; red is "
                    "absent, with a dashed box and 'MISSING' label where the part should be; amber is uncertain.", SM)]
    S.append(PageBreak())
    S += [Paragraph("Evidence and registration", H2),
          img(OUT / "BG_00_TestImage3" / "absent_parts.png", W, max_h=9.5 * cm),
          Paragraph("Absent-parts view with zoomed CAD-vs-Real evidence tiles (TestImage3, scribbled-over head).", SM),
          Table([[img(OUT / "TestCase2_BG_00" / "registration_overlay.png", W * 0.49, max_h=8 * cm),
                  img(OUT / "BG_00" / "geometry_check.png", W * 0.49, max_h=8 * cm)]], colWidths=[W * 0.5, W * 0.5]),
          Paragraph("Left: registration overlay (TestCase2): yellow = warped silhouette/rim, cyan = warped part "
                    "outlines, magenta = after local snap. Right: working 2-D Problem 2 prototype (geometry_check.py): "
                    "photo-measured circle vs warped CAD, offset arrows (&times;5), mm from hex-head across-flats. On the "
                    "clean photo, head parallax and Hough jitter put the noise floor at about 3 mm, which is why "
                    "production needs the calibrated pose.", SM)]
    S.append(PageBreak())
    S += [Paragraph("5. Problem 2: location and dimension verification", H2),
          img(DOCS / "architecture.png", W),
          Paragraph("<b>Location.</b> Calibrate the camera (ChArUco) and estimate the 6-DoF CAD pose with PnP+RANSAC "
                    "on CAD keypoints, then refine it by render-and-compare. Project each part's reference point, "
                    "measure the real part's centre (instance-mask centroid or circle fit), and back-project onto the "
                    "part's own CAD plane. This gives the offset in mm and removes the parallax that a single "
                    "homography cannot handle. Use multiple views where the CAD z-buffer says a part is occluded.", B),
          Paragraph("<b>Dimensions.</b> Take the scale from calibration, cross-checked with a fiducial and with "
                    "standard parts (M10 head = 16 mm across flats). Segment the real part with YOLO-seg/SAM trained on "
                    "synthetic CAD renders (the stencil pass gives free labels; hiding parts gives 'missing' "
                    "examples). Compare width, height and diameter, IoU and Hausdorff distance against the projected "
                    "CAD outline in mm. A tolerance engine applies GD&amp;T bands with measurement-uncertainty guard "
                    "bands, giving PASS / FAIL / NEEDS REVIEW.", B),
          Paragraph("<b>Production.</b> Use a fixture and cross-polarised lighting, a confidence-driven review path "
                    "(never a silent PASS), ONNX/TensorRT on an edge GPU (&lt;300 ms/view), model and CAD versioning "
                    "per verdict, SPC on offsets, and a daily calibration self-check. Failure modes and their "
                    "mitigations (specular metal, occlusion, look-alike M8/M10 parts, pose ambiguity, domain gap) are "
                    "tabulated in docs/ARCHITECTURE.md.", B)]
    S += [Paragraph("6. Limitations and next steps", H2)] + bullets([
        "Only 5 ABSENT examples, so the metrics are indicative. The feature set was fixed by reasoning; the ablation "
        "in metrics.md is reported for transparency only.",
        "Registration depends on a viewpoint prior or clicked points; off-the-shelf matchers did not bridge the "
        "render/photo gap. Next steps: synthetic-trained matching or render-and-compare.",
        "Edge-on slivers (part 27) cannot be judged from one view, and tampered-but-present parts end up UNCERTAIN.",
        "Next: CAD-synthetic training data, 6-DoF pose, a learned segmenter for true dimensions, and multi-view fusion."])
    S += [Spacer(1, 4), Paragraph("Code, outputs and decisions log: https://github.com/Yas403rgb/cad-part-presence-verification "
                                  "(README.md, DECISIONS.md, docs/ARCHITECTURE.md).", SM)]
    (ROOT / "report").mkdir(exist_ok=True)
    doc.build(S)
    print("wrote", ROOT / "report" / "VizExperts_Assignment_Report.pdf")


if __name__ == "__main__":
    build()
