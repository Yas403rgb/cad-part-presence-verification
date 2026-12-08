"""Loading cases (both file-naming conventions), decoding the stencil mask and building the part table."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config

log = logging.getLogger(__name__)

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# --------------------------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------------------------
def file_role(path: Path) -> str | None:
    """Classify a file as real / cad / mask / json.

    The assignment e-mail promises ``*_Real.jpeg``, ``*_CAD.png``, ``*_Mask.png`` and
    ``*_PartNamesToPixelMap.json`` but the shipped data uses ``BG_*`` / ``FG_*`` / ``Mask_*``.
    Both are accepted so the tool works on whichever the evaluator feeds it.
    """
    suffix = path.suffix.lower()
    stem = path.stem.lower()
    if suffix == ".json":
        return "json"
    if suffix not in IMG_EXT:
        return None
    if stem.startswith("mask") or "_mask" in stem:
        return "mask"
    if stem.startswith("fg") or stem.startswith("cad") or "_cad" in stem:
        return "cad"
    if stem.startswith("bg") or stem.startswith("real") or "_real" in stem:
        return "real"
    return None


@dataclass
class CaseSpec:
    case_id: str
    dataset: str
    real_path: Path
    cad_path: Path
    mask_path: Path
    json_path: Path


def discover_cases(data_root: Path) -> list[CaseSpec]:
    """Every folder that holds one CAD, one mask, one JSON and >=1 real photo yields one case per photo."""
    data_root = Path(data_root)
    cases: list[CaseSpec] = []
    dirs = [data_root] + sorted(p for p in data_root.rglob("*") if p.is_dir())
    for d in dirs:
        roles: dict[str, list[Path]] = {}
        for f in sorted(d.iterdir()):
            if f.is_file():
                r = file_role(f)
                if r:
                    roles.setdefault(r, []).append(f)
        if not all(k in roles for k in ("real", "cad", "mask", "json")):
            continue
        if len(roles["cad"]) > 1 or len(roles["mask"]) > 1 or len(roles["json"]) > 1:
            log.warning("Ambiguous files in %s (several CAD/mask/json); taking the first of each", d)
        first_dataset = not cases
        for real in roles["real"]:
            # The first dataset keeps bare photo names (BG_00, BG_00_TestImage...); later ones are prefixed
            # with their folder so ids stay unique (TestCase2_BG_00).
            case_id = real.stem if first_dataset else f"{d.name}_{real.stem}"
            cases.append(CaseSpec(case_id, d.name, real, roles["cad"][0], roles["mask"][0], roles["json"][0]))
    return cases


# --------------------------------------------------------------------------------------------
# Image / mask / JSON reading
# --------------------------------------------------------------------------------------------
def read_image(path: Path) -> np.ndarray:
    """Read as 8-bit BGR. ``np.fromfile`` + ``imdecode`` survives non-ASCII Windows paths."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Cannot read image {path}")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        # Alpha is ignored on purpose: the photos are opaque, and the few alpha<255 pixels in
        # TestImage2 are an editing artefact, not transparency we should composite.
        img = img[:, :, :3]
    return np.ascontiguousarray(img)


def decode_stencil(mask_img: np.ndarray) -> np.ndarray:
    """Return the per-pixel stencil value.

    The renderer writes the stencil into the RED channel of a 24-bit BMP (G = B = 0). OpenCV loads
    BGR, so red is channel index 2. Grey-scale masks (all channels equal) are also accepted.
    """
    if mask_img.ndim == 2:
        return mask_img.astype(np.uint8)
    b, g, r = mask_img[..., 0], mask_img[..., 1], mask_img[..., 2]
    if not g.any() and not b.any():
        return r.copy()
    if np.array_equal(r, g) and np.array_equal(g, b):
        return r.copy()
    raise ValueError("Mask is neither R-channel stencil (G=B=0) nor grey-scale; cannot decode part ids")


def load_part_map(json_path: Path) -> list[dict]:
    """Return ``[{'value': int, 'name': str}, ...]`` whatever the top-level key is called.

    Shipped files use ``{"Mask_00_00.bmp": [...]}`` and ``{"0000_00.bmp": [...]}`` (the latter does not
    even match the mask's file name), so the key is ignored. A flat ``{name: value}`` map is also accepted.
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    items = None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if len(lists) == 1:
            items = lists[0]
        elif all(isinstance(v, (int, float)) for v in data.values()):
            items = [{"Name": k, "StencilValue": int(v)} for k, v in data.items()]
    if items is None:
        raise ValueError(f"Unrecognised part-map JSON layout in {json_path}")
    out = []
    for it in items:
        name = it.get("Name") or it.get("name") or it.get("PartName")
        val = it.get("StencilValue", it.get("value", it.get("PixelValue")))
        if name is None or val is None:
            raise ValueError(f"Part entry without name/value in {json_path}: {it}")
        out.append({"value": int(val), "name": str(name)})
    return out


# --------------------------------------------------------------------------------------------
# Part naming
# --------------------------------------------------------------------------------------------
_CATEGORY_RULES = [
    (re.compile(r"washer", re.I), "washer"),
    (re.compile(r"bolt|screw", re.I), "bolt"),
    (re.compile(r"nut", re.I), "nut"),
    (re.compile(r"cover", re.I), "cover"),
    (re.compile(r"plate", re.I), "plate"),
    (re.compile(r"box|housing|frame", re.I), "box"),
]


def part_category(name: str) -> str:
    for rx, cat in _CATEGORY_RULES:
        if rx.search(name):
            return cat
    return "other"


def display_name(name: str) -> str:
    """Human-readable label: 'hex nut style 1 gradeab_iso-7_BRep_1.019' -> 'Hex nut .019',
    'Bolts_M8_2' -> 'M8 bolt 2', 'Large_washer-3' -> 'Large washer 3'."""
    m = re.search(r"brep_\d+\.(\d+)$", name, re.I)
    if m and re.search(r"nut", name, re.I):
        return f"Hex nut .{m.group(1)}"
    tokens = [t for t in re.split(r"[\s_\-]+", name) if t]
    size = next((t.upper() for t in tokens if re.fullmatch(r"[mM]\d+", t)), None)
    number = tokens[-1] if tokens and tokens[-1].isdigit() else None
    words = [t.lower() for t in tokens if t.upper() != size and t != number]
    words = [{"nuts": "nut", "bolts": "bolt", "washers": "washer"}.get(w, w) for w in words]
    label = " ".join(words).capitalize() if words else name
    if size:
        label = f"{size} {label}"
    if number:
        label = f"{label} {number}"
    return label


# --------------------------------------------------------------------------------------------
# Case loading
# --------------------------------------------------------------------------------------------
@dataclass
class Part:
    value: int
    name: str
    display_name: str
    category: str
    px_full_raw: int = 0
    px_full: int = 0
    px_work: int = 0
    visibility: str = "VISIBLE"          # or NOT_VISIBLE_IN_CAD_VIEW
    visibility_reason: str = ""
    is_large: bool = False

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class Case:
    spec: CaseSpec
    real_full: np.ndarray
    cad_full: np.ndarray
    stencil_full: np.ndarray
    scale: float                          # working = full * scale
    real: np.ndarray                      # working resolution BGR
    cad: np.ndarray
    parts: list[Part]
    masks: dict[int, np.ndarray] = field(default_factory=dict)   # value -> bool mask (CAD frame, working res)

    @property
    def case_id(self) -> str:
        return self.spec.case_id

    @property
    def visible_parts(self) -> list[Part]:
        return [p for p in self.parts if p.visibility == "VISIBLE"]


def _resize(img: np.ndarray, scale: float, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def clean_part_mask(binary: np.ndarray, cfg: Config) -> np.ndarray:
    """Remove the stencil-interpolation slivers (see Config.mask_open_kernel_fullres)."""
    k = cfg.mask_open_kernel_fullres
    opened = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    keep = np.zeros_like(opened)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= cfg.min_component_px_fullres:
            keep[lab == i] = 1
    return keep


def load_case(spec: CaseSpec, cfg: Config, work_long_side: int | None = None) -> Case:
    real = read_image(spec.real_path)
    cad = read_image(spec.cad_path)
    stencil = decode_stencil(read_image_raw(spec.mask_path))
    if stencil.shape[:2] != cad.shape[:2]:
        raise ValueError(f"Mask {stencil.shape} and CAD {cad.shape} must be pixel-aligned")
    if real.shape[:2] != cad.shape[:2]:
        # Registration handles any geometric difference; we only need both on a comparable scale.
        s = cad.shape[1] / real.shape[1]
        real = _resize(real, s, cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    long_side = work_long_side or cfg.work_long_side
    scale = min(1.0, long_side / max(cad.shape[:2]))
    real_w, cad_w = _resize(real, scale), _resize(cad, scale)

    parts: list[Part] = []
    masks: dict[int, np.ndarray] = {}
    for entry in load_part_map(spec.json_path):
        v, name = entry["value"], entry["name"]
        cat = part_category(name)
        p = Part(v, name, display_name(name), cat, is_large=cat in cfg.large_categories)
        raw = stencil == v
        p.px_full_raw = int(raw.sum())
        if p.px_full_raw == 0:
            p.visibility, p.visibility_reason = "NOT_VISIBLE_IN_CAD_VIEW", "0 pixels in mask (occluded in this CAD view)"
            parts.append(p)
            continue
        clean = clean_part_mask(raw, cfg)
        p.px_full = int(clean.sum())
        mw = _resize(clean.astype(np.float32), scale) >= 0.5
        p.px_work = int(mw.sum())
        if p.px_full == 0:
            p.visibility = "NOT_VISIBLE_IN_CAD_VIEW"
            p.visibility_reason = f"only {p.px_full_raw} px of boundary slivers (occluded in this CAD view)"
        elif p.px_work < cfg.min_visible_px:
            p.visibility = "NOT_VISIBLE_IN_CAD_VIEW"
            p.visibility_reason = f"too small to verify ({p.px_work} px < {cfg.min_visible_px})"
        else:
            masks[v] = mw
        parts.append(p)
    return Case(spec, real, cad, stencil, scale, real_w, cad_w, parts, masks)


def read_image_raw(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read mask {path}")
    return img
