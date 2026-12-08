"""pytest suite: mask decoding, loaders, visibility, homography validation, end-to-end smoke test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cad_part_verifier.config import Config  # noqa: E402
from cad_part_verifier.io import (decode_stencil, discover_cases, display_name, file_role,  # noqa: E402
                                  load_case, load_part_map, part_category)
from cad_part_verifier.registration import (Candidate, cad_object_mask, cad_structure_edges, edges,  # noqa: E402
                                            label_image, validate)

DATA = ROOT / "data"
HAS_DATA = (DATA / "AI_sample_CAD" / "TestCase2" / "Mask_00_00.bmp").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="sample data not present in ./data")


# ---------------------------------------------------------------- mask decoding
def test_stencil_is_red_channel():
    bgr = np.zeros((4, 5, 3), np.uint8)
    bgr[1, 2, 2] = 7       # R channel in OpenCV's BGR order
    bgr[3, 4, 2] = 32
    st = decode_stencil(bgr)
    assert st[1, 2] == 7 and st[3, 4] == 32 and st.sum() == 39


def test_stencil_rejects_non_stencil_colour_mask():
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[0, 0] = (5, 9, 7)
    with pytest.raises(ValueError):
        decode_stencil(bgr)


def test_stencil_accepts_grey_mask():
    g = np.full((3, 3, 3), 4, np.uint8)
    assert (decode_stencil(g) == 4).all()


@needs_data
def test_real_mask_has_g_and_b_zero():
    m = cv2.imread(str(DATA / "AI_sample_CAD" / "TestCase2" / "Mask_00_00.bmp"))
    assert m[..., 0].max() == 0 and m[..., 1].max() == 0 and m[..., 2].max() > 0


# ---------------------------------------------------------------- JSON loader
@pytest.mark.parametrize("key", ["Mask_00_00.bmp", "0000_00.bmp", "anything.json"])
def test_part_map_ignores_top_level_key(tmp_path, key):
    p = tmp_path / "map.json"
    p.write_text(json.dumps({key: [{"NodeId": 0, "Name": "box", "StencilValue": 2},
                                   {"NodeId": 0, "Name": "Bolts_M8_1", "StencilValue": 31}]}))
    parts = load_part_map(p)
    assert parts == [{"value": 2, "name": "box"}, {"value": 31, "name": "Bolts_M8_1"}]


def test_part_map_flat_dict(tmp_path):
    p = tmp_path / "x_PartNamesToPixelMap.json"
    p.write_text(json.dumps({"bolt_a": 3, "washer_b": 4}))
    assert {d["name"]: d["value"] for d in load_part_map(p)} == {"bolt_a": 3, "washer_b": 4}


@needs_data
def test_both_shipped_jsons_load():
    a = load_part_map(DATA / "AI_sample_CAD" / "0000.json")
    b = load_part_map(DATA / "AI_sample_CAD" / "TestCase2" / "0000.json")
    assert len(a) == 32 and len(b) == 32


# ---------------------------------------------------------------- naming
@pytest.mark.parametrize("name,role", [("BG_00.png", "real"), ("BG_00_TestImage3.png", "real"),
                                       ("Case1_Real.jpeg", "real"), ("FG_00.png", "cad"), ("Case1_CAD.png", "cad"),
                                       ("Mask_00_00.bmp", "mask"), ("Case1_Mask.png", "mask"),
                                       ("Case1_PartNamesToPixelMap.json", "json"), ("notes.txt", None)])
def test_file_roles_both_conventions(name, role):
    assert file_role(Path(name)) == role


@pytest.mark.parametrize("name,disp,cat", [
    ("hex nut style 1 gradeab_iso-7_BRep_1.019", "Hex nut .019", "nut"),
    ("Bolts_M8_2", "M8 Bolt 2", "bolt"), ("Large_washer-3", "Large washer 3", "washer"),
    ("Side cover-1", "Side cover 1", "cover"), ("slanted_plate", "Slanted plate", "plate"), ("Box", "Box", "box")])
def test_display_name_and_category(name, disp, cat):
    assert display_name(name).lower() == disp.lower()
    assert part_category(name) == cat


def test_naming_convention_case_discovery(tmp_path):
    d = tmp_path / "set"
    d.mkdir()
    for n in ("A_Real.jpeg", "A_CAD.png", "A_Mask.png"):
        cv2.imwrite(str(d / n), np.zeros((8, 8, 3), np.uint8))
    (d / "A_PartNamesToPixelMap.json").write_text(json.dumps({"k": [{"Name": "box", "StencilValue": 1}]}))
    cases = discover_cases(tmp_path)
    assert len(cases) == 1 and cases[0].real_path.name == "A_Real.jpeg"


# ---------------------------------------------------------------- visibility
@needs_data
def test_zero_pixel_parts_are_not_visible():
    spec = next(s for s in discover_cases(DATA) if s.case_id == "TestCase2_BG_00")
    case = load_case(spec, Config(), work_long_side=600)
    by_val = {p.value: p for p in case.parts}
    assert by_val[1].px_full_raw == 0 and by_val[1].visibility == "NOT_VISIBLE_IN_CAD_VIEW"   # Side cover 2
    assert by_val[24].px_full_raw > 0 and by_val[24].visibility == "NOT_VISIBLE_IN_CAD_VIEW"  # slivers only
    assert by_val[31].visibility == "VISIBLE" and by_val[32].visibility == "VISIBLE"
    assert all(v in case.masks for v in (2, 15, 19, 28, 29, 30, 31, 32))


# ---------------------------------------------------------------- homography validation
def _synthetic_scene():
    cad = np.zeros((300, 400, 3), np.uint8)
    cv2.rectangle(cad, (100, 60), (300, 240), (120, 90, 60), -1)
    for c in ((140, 100), (260, 100), (140, 200), (260, 200)):
        cv2.circle(cad, c, 14, (200, 200, 200), -1)
    real = cv2.GaussianBlur(cad, (3, 3), 0)
    return cad, real


def _validate(H, cad, real, inliers=100):
    cfg = Config()
    obj = cad_object_mask(cad)
    ce = cad_structure_edges(cad)
    rd = cv2.distanceTransform((edges(real) == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return validate(Candidate("t", H, inliers), obj, ce, rd, real.shape[:2], cfg, need_inliers=True)


def test_validation_accepts_correct_homography():
    cad, real = _synthetic_scene()
    assert _validate(np.eye(3), cad, real).valid


@pytest.mark.parametrize("H", [
    np.array([[0.0, 0, 0], [0, 0.0, 0], [0, 0, 1]]),          # degenerate
    np.array([[-1.0, 0, 400], [0, 1, 0], [0, 0, 1]]),          # mirror (det < 0)
    np.array([[8.0, 0, 0], [0, 0.2, 0], [0, 0, 1]]),           # extreme anisotropy
    np.array([[1.0, 0, 600], [0, 1, 0], [0, 0, 1]]),           # object pushed out of the image
    np.array([[1.0, 0, 0], [0, 1, 0], [0.01, 0.0, 1]]),        # wild perspective
])
def test_validation_rejects_garbage(H):
    cad, real = _synthetic_scene()
    assert not _validate(H, cad, real).valid


def test_validation_rejects_too_few_inliers():
    cad, real = _synthetic_scene()
    c = _validate(np.eye(3), cad, real, inliers=5)
    assert not c.valid and any("inliers" in r for r in c.reasons)


@needs_data
def test_validation_rejects_shifted_registration_on_real_data():
    spec = discover_cases(DATA)[0]
    cfg = Config()
    case = load_case(spec, cfg)
    cad, real = case.cad, case.real
    obj = cad_object_mask(cad)
    ce = cad_structure_edges(cad, label_image(case.masks, cad.shape[:2]))
    rd = cv2.distanceTransform((edges(real) == 0).astype(np.uint8), cv2.DIST_L2, 3)
    good = validate(Candidate("id", np.eye(3)), obj, ce, rd, real.shape[:2], cfg, need_inliers=False)
    bad = validate(Candidate("shift", np.array([[1.0, 0, 60], [0, 1, 30], [0, 0, 1]])), obj, ce, rd,
                   real.shape[:2], cfg, need_inliers=False)
    assert good.valid and not bad.valid and bad.chamfer > good.chamfer


# ---------------------------------------------------------------- end-to-end smoke test
@needs_data
def test_end_to_end_testcase2_low_res(tmp_path):
    """Low resolution, no learned matcher, HOG-or-DINO features: the two missing top bolts must come out
    ABSENT and the two bottom bolts PRESENT, with the saved fusion model (or hand-tuned weights)."""
    import run_all
    rc = run_all.main(["--fast", "--cases", "TestCase2_BG_00", "--out", str(tmp_path), "--work-long-side", "1000", "--no-gt"])
    assert rc == 0
    rep = json.loads((tmp_path / "TestCase2_BG_00" / "report.json").read_text())
    st = {p["id"]: p["status"] for p in rep["parts"]}
    assert st[30] == "ABSENT" and st[31] == "ABSENT"
    assert st[28] == "PRESENT" and st[29] == "PRESENT" and st[32] == "PRESENT"
    assert st[1] == "NOT_VISIBLE_IN_CAD_VIEW"
    for f in ("result_side_by_side.png", "present_parts.png", "absent_parts.png", "registration_overlay.png",
              "report.csv"):
        assert (tmp_path / "TestCase2_BG_00" / f).exists()
