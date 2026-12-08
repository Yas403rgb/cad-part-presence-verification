"""Render docs/architecture.png (Problem 2) and docs/pipeline_p1.png (Problem 1) with matplotlib.
(Mermaid CLI needs a headless Chromium; matplotlib keeps the repo dependency-light.)"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs"

C_IN, C_P1, C_P2, C_OUT, C_DATA = "#dbe9f6", "#d9f2d9", "#fde7c8", "#eadcf5", "#eeeeee"


def box(ax, x, y, w, h, title, body, color, tdy=0.022, bdy=0.062):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                fc=color, ec="#444444", lw=1.2))
    ax.text(x + w / 2, y + h - tdy, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - bdy, body, ha="center", va="top", fontsize=8.2, linespacing=1.35)


def arrow(ax, a, b, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#333333",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.012, text, ha="center", fontsize=7.5, color="#333333")


def architecture():
    fig, ax = plt.subplots(figsize=(16, 9.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.985, "Problem 2 - Production architecture: presence + location + dimension verification against CAD",
            ha="center", va="top", fontsize=14, weight="bold")
    W, H = 0.175, 0.175
    row1 = 0.73
    box(ax, 0.01, row1, W, H, "1. Capture", "fixed rig / jig, 1-3 calibrated\ncameras, controlled diffuse\nlight (+ polariser for metal),\ntrigger from PLC", C_IN)
    box(ax, 0.21, row1, W, H, "2. Calibration", "intrinsics K, distortion\n(checkerboard / ChArUco),\nextrinsics vs fixture,\nre-checked daily", C_IN)
    box(ax, 0.41, row1, W, H, "3. CAD pose (6-DoF)", "2D-3D keypoints (corners,\nbolt centres) -> PnP+RANSAC,\nthen render-and-compare\nrefinement (edges / silhouette)", C_P2)
    box(ax, 0.61, row1, W, H, "4. Part registration", "project every CAD part with\nK,[R|t]; local snap per part\n(chamfer / NCC) gives the\nresidual offset", C_P1)
    box(ax, 0.81, row1, W, H, "5. Presence", "Problem 1 pipeline: outline,\nedges, DINOv2 vs inpainted\n'bare' hypothesis, fused\n-> PRESENT/ABSENT/UNCERTAIN", C_P1)
    row2 = 0.43
    box(ax, 0.81, row2, W, H, "6. Location check", "measured centroid (instance\nmask) vs projected CAD\ncentroid; back-project to the\npart's plane -> offset in mm", C_P2)
    box(ax, 0.61, row2, W, H, "7. Dimension check", "segment real part (SAM /\nYOLO-seg trained on CAD\nsynthetics); width, height,\ndiameter, IoU, Hausdorff (mm)", C_P2)
    box(ax, 0.41, row2, W, H, "8. Tolerance engine", "per-part tolerances from\nCAD / GD&T (e.g. +-2 mm pos,\n+-5 % size); measurement\nuncertainty -> 3 bands", C_P2)
    box(ax, 0.21, row2, W, H, "9. Decision + HMI", "PASS / FAIL / NEEDS REVIEW,\nannotated image, part table;\noperator confirms review\ncases (labels feed back)", C_OUT)
    box(ax, 0.01, row2, W, H, "10. MES / logging", "per-unit record: images,\nmodel + CAD versions, scores,\nverdicts, latency; audit\ntrail, SPC dashboards", C_OUT)
    for x in (0.185, 0.385, 0.585, 0.785):
        arrow(ax, (x + 0.002, row1 + H / 2), (x + 0.023, row1 + H / 2))
    arrow(ax, (0.81 + W / 2, row1), (0.81 + W / 2, row2 + H))
    for x in (0.81, 0.61, 0.41, 0.21):
        arrow(ax, (x - 0.002, row2 + H / 2), (x - 0.023, row2 + H / 2))
    # data / training lane
    row3 = 0.08
    box(ax, 0.01, row3, 0.30, 0.25, "Training data (offline)",
        "CAD -> Blender/Unreal synthetic renders with domain\nrandomisation (textures, HDRI light, backgrounds,\nblur, noise); stencil masks = free pixel labels;\n"
        "'missing part' variants by hiding parts in the render;\n+ a few hundred real labelled images (active learning\nfrom NEEDS-REVIEW cases); domain adaptation\n(style transfer, feature alignment, fine-tune on real)", C_DATA)
    box(ax, 0.35, row3, 0.30, 0.25, "Models & deployment",
        "matcher (LoFTR / LightGlue), segmenter (YOLO-seg /\nSAM-adapter), presence fusion; exported to ONNX /\nTensorRT on an edge GPU (Jetson Orin) - target\n< 300 ms per view; model registry + versioning,\nshadow-mode rollout, drift monitors on score\ndistributions", C_DATA)
    box(ax, 0.69, row3, 0.30, 0.25, "Failure modes -> mitigations",
        "specular metal -> cross-polarised light, HDR, edge cues\nocclusion -> multi-view, visibility from CAD z-buffer\nlook-alike parts (M8 vs M10) -> metric size check\npose ambiguity (symmetric box) -> fiducials / jig\nlow confidence -> NEEDS REVIEW, never silent PASS\ncamera bumped -> daily calibration self-check", C_DATA)
    arrow(ax, (0.29, row3 + 0.25), (0.66, row2 - 0.005), "trains segmenter")
    arrow(ax, (0.50, row3 + 0.25), (0.50, row2 - 0.005), "deploys")
    arrow(ax, (0.25, row2 - 0.005), (0.20, row3 + 0.255), "review labels")
    ax.text(0.99, 0.355, "green = built in this repo (prototype)   orange = designed (Problem 2)   blue = setup   purple = outputs",
            ha="right", fontsize=8.5, color="#333333")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "architecture.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pipeline_p1():
    fig, ax = plt.subplots(figsize=(16, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.97, "Problem 1 pipeline (implemented)", ha="center", va="top", fontsize=13, weight="bold")
    steps = [
        ("Load", "both naming conventions;\nstencil = R channel;\nopen 5x5 removes\nresampling slivers;\n0-px -> NOT_VISIBLE", C_IN),
        ("Register CAD->Real", "LoFTR | SIFT | manual pts |\nidentity prior; validate\n(inliers, det, cond, inside,\nchamfer); ECC refine;\npick lowest chamfer", C_P1),
        ("Local snap", "per fastener stack:\noriented chamfer of the\nstencil outline vs photo\nedges, shift penalty;\nthen +-4 px per part", C_P1),
        ("Features", "f_outline: oriented support\nf_edge: gradient NCC\nf_feat: DINOv2(CAD,real) -\nDINOv2(CAD,inpainted bare)\nf_resid: real vs inpainted", C_P1),
        ("Fuse + decide", "L2 logistic, LOIO CV;\np>=0.6 PRESENT,\np<=0.4 ABSENT,\nelse UNCERTAIN;\nlarge parts: outline rule", C_P1),
        ("Outputs", "side-by-side CAD|Real,\npresent / absent views,\nreport.json/.csv,\nmetrics.md, overlay,\ngeometry check (P2)", C_OUT),
    ]
    w, gap = 0.152, 0.0145
    for i, (t, b, c) in enumerate(steps):
        x = 0.01 + i * (w + gap)
        box(ax, x, 0.12, w, 0.70, t, b, c, tdy=0.05, bdy=0.17)
        if i:
            arrow(ax, (x - gap + 0.001, 0.47), (x - 0.001, 0.47))
    fig.savefig(OUT / "pipeline_p1.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    pipeline_p1()
    print("wrote", OUT / "architecture.png", OUT / "pipeline_p1.png")
