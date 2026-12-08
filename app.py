"""Streamlit demo:  streamlit run app.py

Pick a bundled case or upload Real + CAD + Mask + JSON; shows the CAD|Real verdict, the part table and
download buttons. Uses the fusion model saved by run_all.py (models/fusion_model.json).
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cad_part_verifier import visualize as viz  # noqa: E402
from cad_part_verifier.config import Config  # noqa: E402
from cad_part_verifier.io import CaseSpec, discover_cases  # noqa: E402
from cad_part_verifier.pipeline import analyze_case, decide_case  # noqa: E402
from cad_part_verifier.presence import Embedder, FusionModel, hand_tuned  # noqa: E402
from cad_part_verifier.report import part_rows  # noqa: E402

st.set_page_config(page_title="CAD vs Real part presence", layout="wide")
st.title("CAD vs Real: part presence verification")
st.caption("Registration (learned matcher / SIFT / manual points / identity prior, validated, ECC-refined) → "
           "per-part features → fused PRESENT / ABSENT / UNCERTAIN. Thresholds are shared across all images.")


@st.cache_resource
def get_embedder():
    return Embedder(Config())


def get_model(kind: str):
    p = ROOT / "models" / "fusion_model.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.pop("embedder", None) == kind:
            return FusionModel.from_json(d)
    return hand_tuned(Config())


def to_png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


src = st.sidebar.radio("Input", ["Bundled case", "Upload"])
use_loftr = st.sidebar.checkbox("Try learned matcher (LoFTR, slower)", value=False)
cfg = Config()
spec = None
if src == "Bundled case":
    cases = discover_cases(ROOT / "data")
    if not cases:
        st.warning("No bundled data found in ./data. Use Upload.")
    else:
        cid = st.sidebar.selectbox("Case", [c.case_id for c in cases], index=min(1, len(cases) - 1))
        spec = next(c for c in cases if c.case_id == cid)
else:
    up = {k: st.sidebar.file_uploader(k, type=t) for k, t in
          (("Real photo", ["png", "jpg", "jpeg"]), ("CAD render", ["png", "jpg", "jpeg"]),
           ("Mask", ["bmp", "png"]), ("Part map JSON", ["json"]))}
    if all(up.values()):
        tmp = Path(tempfile.mkdtemp())
        names = {"Real photo": "upload_Real", "CAD render": "upload_CAD", "Mask": "upload_Mask",
                 "Part map JSON": "upload_PartNamesToPixelMap"}
        paths = {}
        for k, f in up.items():
            p = tmp / (names[k] + Path(f.name).suffix.lower())
            p.write_bytes(f.getvalue())
            paths[k] = p
        spec = CaseSpec("upload", "upload", paths["Real photo"], paths["CAD render"], paths["Mask"], paths["Part map JSON"])
    else:
        st.info("Upload all four files (real, CAD, mask, JSON).")

if spec is not None and st.sidebar.button("Run", type="primary"):
    emb = get_embedder()
    methods = ("loftr", "sift", "manual", "identity") if use_loftr else ("sift", "manual", "identity")
    with st.spinner("Registering and scoring parts..."):
        res = analyze_case(spec, cfg, emb, ROOT / "data" / "manual_points", methods)
        model = get_model(emb.kind)
        decide_case(res, model, cfg)
    c = res.counts()
    cols = st.columns(5)
    for col, (k, v) in zip(cols, [("Visible", c["visible"]), ("Present", c["PRESENT"]), ("Absent", c["ABSENT"]),
                                  ("Uncertain", c["UNCERTAIN"]), ("Not visible in CAD view", c["NOT_VISIBLE_IN_CAD_VIEW"])]):
        col.metric(k, v)
    st.caption(f"Registration: {res.reg.method} (chamfer {res.reg.chamfer:.2f} px) · features: {emb.kind} · "
               f"fusion: {model.source}")
    sbs = viz.side_by_side(res)
    st.image(cv2.cvtColor(sbs, cv2.COLOR_BGR2RGB), use_container_width=True)
    rows = part_rows(res)
    st.dataframe([{k: r.get(k) for k in ("id", "display_name", "category", "status", "p_present", "reason")}
                  for r in rows], use_container_width=True, hide_index=True)
    tabs = st.tabs(["Absent parts", "Present parts", "Registration overlay"])
    absent = viz.absent_view(res)
    present = viz.present_view(res)
    from cad_part_verifier.registration import overlay_image
    ov = overlay_image(res.case.real, res.case.cad, res.reg.H, res.case.masks, res.refined, res.reg.method)
    for tab, img in zip(tabs, (absent, present, ov)):
        tab.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
    d1, d2, d3 = st.columns(3)
    d1.download_button("result_side_by_side.png", to_png(sbs), "result_side_by_side.png", "image/png")
    d2.download_button("report.json", json.dumps(rows, indent=2, default=str), "report.json", "application/json")
    buf = io.StringIO()
    buf.write("id,display_name,category,status,p_present,reason\n")
    for r in rows:
        buf.write(f"{r['id']},\"{r['display_name']}\",{r['category']},{r['status']},{r['p_present']},\"{r['reason']}\"\n")
    d3.download_button("report.csv", buf.getvalue(), "report.csv", "text/csv")
