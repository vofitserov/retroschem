"""
Frozen Golden Evaluation Benchmark for RetroSchem Self-Improvement Loop.

Evaluates candidate YOLOv11n-pose (20-class or 23-class) and Electronics OCR ONNX
models against the strictly held-out, spatially disjoint Frozen Golden Eval Set
(`training/benchmarks/golden/manifest.json`) spanning Pioneer SX-550, Yamaha CR-620,
and Toshiba SA-725 (circuit tiles + hard-negative tiles).

Design invariants:
- Pure-stdlib at module import time (zero eager CV/ML/OCR imports) so importing
  from API or CLI startup paths incurs zero latency overhead.
- Candidate weights are mounted ONLY inside a `try ... finally` context manager
  that clears ONNX runtime caches before & after, leaving active server weights
  and caches 100% untouched.
- Verifies zero auto-numbered RefDes violations across every evaluated tile.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .golden_routing_audit import (
    aggregate_routing_quality,
    audit_schematic_routing_quality,
)
from .utils import (
    iou_xyxy as _bbox_iou_norm,
    levenshtein as _levenshtein,
    sha256_file as _sha256_file,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GOLDEN_MANIFEST_PATH: Path = _REPO_ROOT / "training" / "benchmarks" / "golden" / "manifest.json"

RARE_CLASSES: Tuple[str, ...] = (
    "varres",
    "varcap",
    "diode",
    "zener",
    "ic",
    "opamp",
    "transformer",
)
_RARE_CLASS_SET: Set[str] = set(RARE_CLASSES)

IGNORED_GT_TYPES: Set[str] = {"other", "switch", "gnd", "junction", "crossing", "cap_plus", "ext_port", "ic_pin"}

TYPE_FAMILY: Dict[str, str] = {
    "res": "res",
    "varres": "res",
    "cap": "cap",
    "varcap": "cap",
    "polcap": "cap",
    "ind": "mag",
    "transformer": "mag",
    "crystal": "crystal",
    "antenna": "antenna",
    "diode": "diode",
    "zener": "diode",
    "npn": "transistor",
    "pnp": "transistor",
    "njf": "transistor",
    "pjf": "transistor",
    "nmos": "transistor",
    "pmos": "transistor",
    "opamp": "ic",
    "opamp2": "ic",
    "ic": "ic",
    "voltage": "source",
    "current": "source",
    "gnd": "gnd",
    "ext_port": "ext_port",
}

_SUBSCRIPT_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

# In-process cache for harvested golden OCR crops keyed by resolved manifest path
_GOLDEN_OCR_CROPS_CACHE: Dict[str, List[Dict[str, Any]]] = {}


@dataclass
class _GTElement:
    id: str
    raw_type: str
    effective_type: str
    family: str
    refdes: Optional[str]
    value: Optional[str]
    part_number: Optional[str]
    cx_norm: float
    cy_norm: float
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x1, y1, x2, y2) in 0..1
    is_partial_on_border: bool = False


def _resolve_repo_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    cand = _REPO_ROOT / p
    if cand.exists():
        return cand
    data_root = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if data_root:
        alt = Path(data_root) / p
        if alt.exists():
            return alt
    return cand


def _canonical_comp_type(raw_type: Optional[str], refdes: Optional[str] = None) -> str:
    """Normalize component type (including opamp2->opamp & VR*/VC*/TC* rare-class inference on legacy GT)."""
    t = (raw_type or "").strip().lower()
    if t == "opamp2":
        t = "opamp"
    r = _norm_refdes(refdes)
    if t == "res" and (r.startswith("VR") or r.startswith("RV")):
        return "varres"
    if t in ("cap", "polcap") and (r.startswith("VC") or r.startswith("TC")):
        return "varcap"
    if t == "diode" and r.startswith("ZD"):
        return "zener"
    return t


def _norm_refdes(refdes: Optional[str]) -> str:
    if not refdes:
        return ""
    s = str(refdes).translate(_SUBSCRIPT_TRANS).strip().upper()
    s = re.sub(r"\s+", "", s)
    return s


def _refdes_prefix(refdes: Optional[str]) -> str:
    s = _norm_refdes(refdes)
    m = re.match(r"^([A-Z]{1,3})", s)
    return m.group(1) if m else ""


def _parse_si_value(raw: Optional[str], family: str) -> Optional[float]:
    """
    Parse vintage schematic component values into canonical SI base units via
    `backend.vintage_library.parse_spice_value`, normalizing vintage notation
    (`47/25` == `47u`, `0.018` == `18n`, `100K A2` == `100k`, `4.7M` == `4.7Meg`).
    """
    if not raw or family not in ("res", "cap", "mag"):
        return None
    from backend.vintage_library import parse_spice_value

    s = re.sub(r"\([^)]*\)", "", str(raw)).strip()
    if "/" in s and family == "cap":
        s = s.split("/", 1)[0].strip()
    s = re.sub(r"\s+[A-Za-z]\d*$", "", s).strip().replace(",", ".")
    if not s:
        return None

    if family == "res":
        s = re.sub(r"(?i)(\d)\s*w$", r"\1", s)
        s = re.sub(r"(?i)(\d)\s*m$", r"\1Meg", s)
        val = parse_spice_value(s)
    elif family == "cap":
        s = re.sub(r"(?i)(\d)\s*mfd?$", r"\1uF", s)
        s = re.sub(r"(\d)\s*[fF]$", r"\1Farad", s)
        val = parse_spice_value(s)
        if val is not None and re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)", s):
            return val * 1e-6
    else:
        val = parse_spice_value(s)

    if val is not None:
        return val
    m_lead = re.match(r"^(\d+[RrKkMmUuµμNnPp]\d+|\d*\.?\d+\s*(?:[mM][eE][gG]|[A-Za-zµμΩ]+)?)", s)
    if m_lead and m_lead.group(1).strip() != s:
        return _parse_si_value(m_lead.group(1).strip(), family)
    return None


def _values_match(gt_val: Optional[str], pred_val: Optional[str], family: str) -> bool:
    if not gt_val or not pred_val:
        return False
    g_si = _parse_si_value(gt_val, family)
    p_si = _parse_si_value(pred_val, family)
    if g_si is not None and p_si is not None and g_si > 0 and p_si > 0:
        rel_err = abs(g_si - p_si) / max(g_si, p_si)
        if rel_err <= 0.025:
            return True
    # Fallback normalized string match
    gs = re.sub(r"[^A-Z0-9./]", "", str(gt_val).upper())
    ps = re.sub(r"[^A-Z0-9./]", "", str(pred_val).upper())
    return bool(gs and ps and gs == ps)


def _norm_ocr_text(text: Optional[str]) -> str:
    if not text:
        return ""
    s = str(text).translate(_SUBSCRIPT_TRANS).strip().upper()
    s = re.sub(r"\s+", "", s)
    return s


def load_golden_manifest(
    manifest_path: Optional[Path] = None,
    *,
    verify_checksums: bool = False,
) -> Dict[str, Any]:
    """Load the frozen golden eval manifest JSON (optionally verifying SHA-256 integrity)."""
    p = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Frozen golden eval manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if verify_checksums:
        check = verify_golden_manifest_integrity(p)
        if not check["valid"]:
            raise ValueError(f"Frozen golden eval integrity check failed: {check['mismatches']}")
    return data


def verify_golden_manifest_integrity(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Verify SHA-256 checksums of every frozen golden image and annotation file."""
    p = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    mismatches: List[Dict[str, Any]] = []
    checked = 0
    for tile in data.get("tiles", []):
        tid = tile["tile_id"]
        img_p = _resolve_repo_path(tile["image_path"])
        checked += 1
        if not img_p.is_file():
            mismatches.append({"tile_id": tid, "field": "image_path", "error": "missing"})
        else:
            actual = _sha256_file(img_p)
            expected = tile.get("image_sha256")
            if expected and actual != expected:
                mismatches.append(
                    {"tile_id": tid, "field": "image_sha256", "expected": expected, "actual": actual}
                )
        ann_rel = tile.get("annotation_path")
        if ann_rel:
            ann_p = _resolve_repo_path(ann_rel)
            checked += 1
            if not ann_p.is_file():
                mismatches.append({"tile_id": tid, "field": "annotation_path", "error": "missing"})
            else:
                actual = _sha256_file(ann_p)
                expected = tile.get("annotation_sha256")
                if expected and actual != expected:
                    mismatches.append(
                        {"tile_id": tid, "field": "annotation_sha256", "expected": expected, "actual": actual}
                    )
    return {
        "valid": len(mismatches) == 0,
        "manifest_path": str(p),
        "files_checked": checked,
        "mismatches": mismatches,
    }


def load_golden_exclusions(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Return structured zero-leakage exclusion tables from `training/benchmarks/golden/manifest.json`:
      - `all_excluded_tile_ids`: set of excluded tile IDs
      - `exclusion_rects_by_brand`: `{brand: [(x, y, w, h), ...]}`
      - `exclusion_rects_by_schematic`: `{schematic_path: [(x, y, w, h), ...]}`
      - `excluded_image_sha256s`: set of excluded image SHA-256 hex strings
    """
    from .exclusions import load_golden_exclusions as _load_golden_exclusions

    p = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH
    return _load_golden_exclusions(p)


@contextlib.contextmanager
def temporary_model_weights(
    *,
    yolo_weights: Optional[Path] = None,
    ocr_weights: Optional[Path] = None,
    yolo_text_weights: Optional[Path] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Temporarily point `detector`, `electronics_ocr`, and/or `schematic_ocr_engine` (`yolo_text`)
    at candidate ONNX weights, clearing ONNX session caches before and after so active server
    weights are untouched.
    """
    state: Dict[str, Any] = {
        "yolo_override": str(Path(yolo_weights).resolve()) if yolo_weights is not None else None,
        "ocr_override": str(Path(ocr_weights).resolve()) if ocr_weights is not None else None,
        "yolo_text_override": str(Path(yolo_text_weights).resolve()) if yolo_text_weights is not None else None,
        "ocr_module_available": False,
        "yolo_text_module_available": False,
    }

    det_mod = None
    orig_det_default = None
    orig_det_singleton = None

    ocr_mod = None
    orig_ocr_attrs: Dict[str, Any] = {}
    orig_ocr_override = None

    ytext_mod = None
    orig_ytext_override = None

    if yolo_weights is not None:
        yolo_p = Path(yolo_weights).resolve()
        if not yolo_p.is_file():
            raise FileNotFoundError(f"Candidate YOLO weights not found: {yolo_p}")
        from backend.vision_model import detector as det_mod

        orig_det_default = det_mod.DEFAULT_WEIGHTS_PATH
        orig_det_singleton = getattr(det_mod, "_DEFAULT_DETECTOR", None)
        det_mod.DEFAULT_WEIGHTS_PATH = yolo_p
        if hasattr(det_mod, "_DEFAULT_DETECTOR"):
            det_mod._DEFAULT_DETECTOR = None
        det_mod.clear_session_cache()

    if ocr_weights is not None:
        ocr_p = Path(ocr_weights).resolve()
        if not ocr_p.is_file():
            raise FileNotFoundError(f"Candidate Electronics OCR weights not found: {ocr_p}")
        try:
            from backend.ocr import electronics_ocr as ocr_mod

            state["ocr_module_available"] = True
            for attr in (
                "DEFAULT_WEIGHTS_PATH",
                "DEFAULT_OCR_WEIGHTS_PATH",
                "DEFAULT_ELECTRONICS_OCR_WEIGHTS",
            ):
                if hasattr(ocr_mod, attr):
                    orig_ocr_attrs[attr] = getattr(ocr_mod, attr)
                    setattr(ocr_mod, attr, ocr_p)
            if hasattr(ocr_mod, "set_electronics_ocr_weights_override"):
                orig_ocr_override = getattr(ocr_mod, "_WEIGHTS_OVERRIDE", None)
                ocr_mod.set_electronics_ocr_weights_override(ocr_p)
            if hasattr(ocr_mod, "clear_electronics_ocr_cache"):
                ocr_mod.clear_electronics_ocr_cache()
        except ImportError:
            ocr_mod = None
            state["ocr_module_available"] = False

    if yolo_text_weights is not None:
        ytext_p = Path(yolo_text_weights).resolve()
        if not ytext_p.is_file():
            raise FileNotFoundError(f"Candidate YOLO-Text weights not found: {ytext_p}")
        try:
            from backend.ocr import schematic_ocr_engine as ytext_mod

            state["yolo_text_module_available"] = True
            orig_ytext_override = getattr(ytext_mod, "_WEIGHTS_OVERRIDE", None)
            if hasattr(ytext_mod, "set_yolo_text_weights_override"):
                ytext_mod.set_yolo_text_weights_override(ytext_p)
            if hasattr(ytext_mod, "clear_yolo_text_cache"):
                ytext_mod.clear_yolo_text_cache()
        except ImportError:
            ytext_mod = None
            state["yolo_text_module_available"] = False

    try:
        yield state
    finally:
        if det_mod is not None:
            det_mod.DEFAULT_WEIGHTS_PATH = orig_det_default
            if hasattr(det_mod, "_DEFAULT_DETECTOR"):
                det_mod._DEFAULT_DETECTOR = orig_det_singleton
            det_mod.clear_session_cache()
        if ocr_mod is not None:
            for attr, orig_val in orig_ocr_attrs.items():
                setattr(ocr_mod, attr, orig_val)
            if hasattr(ocr_mod, "set_electronics_ocr_weights_override"):
                ocr_mod.set_electronics_ocr_weights_override(orig_ocr_override)
            if hasattr(ocr_mod, "clear_electronics_ocr_cache"):
                ocr_mod.clear_electronics_ocr_cache()
        if ytext_mod is not None:
            if hasattr(ytext_mod, "set_yolo_text_weights_override"):
                ytext_mod.set_yolo_text_weights_override(orig_ytext_override)
            if hasattr(ytext_mod, "clear_yolo_text_cache"):
                ytext_mod.clear_yolo_text_cache()


def _load_tile_ground_truth(tile: Dict[str, Any]) -> Tuple[List[_GTElement], List[List[str]]]:
    """
    Parse either `oracle_hires` or `multi_brand_val` ground-truth annotation into a unified
    `(gt_elements, gt_connection_member_lists)` pair.
    """
    fmt = tile.get("annotation_format")
    ann_rel = tile.get("annotation_path")
    if fmt == "hard_negative" or not ann_rel:
        return [], []

    ann_p = _resolve_repo_path(ann_rel)
    raw = json.loads(ann_p.read_text(encoding="utf-8"))
    gt_elements: List[_GTElement] = []
    gt_connections: List[List[str]] = []

    if fmt == "oracle_hires":
        for el in raw.get("elements", []):
            raw_t = str(el.get("type") or "").strip().lower()
            if el.get("is_partial_on_border") or raw_t in IGNORED_GT_TYPES:
                continue
            refdes = el.get("refdes")
            eff_t = _canonical_comp_type(raw_t, refdes)
            gt_elements.append(
                _GTElement(
                    id=str(el["id"]),
                    raw_type=raw_t,
                    effective_type=eff_t,
                    family=TYPE_FAMILY.get(eff_t, eff_t),
                    refdes=str(refdes).strip() if refdes else None,
                    value=str(el["value"]).strip() if el.get("value") else None,
                    part_number=str(el["part_number"]).strip() if el.get("part_number") else None,
                    cx_norm=float(el.get("cx_norm", 0.5)),
                    cy_norm=float(el.get("cy_norm", 0.5)),
                    bbox_norm=None,
                    is_partial_on_border=False,
                )
            )
        for conn in raw.get("connections", []):
            members = [str(m) for m in (conn.get("members") or [])]
            if len(members) >= 2:
                gt_connections.append(members)
    elif fmt == "multi_brand_val":
        for idx, obj in enumerate(raw.get("objects", [])):
            raw_t = str(obj.get("cls") or obj.get("type") or "").strip().lower()
            if raw_t in IGNORED_GT_TYPES:
                continue
            x1 = float(obj.get("xmin", 0.0)) / 1000.0
            y1 = float(obj.get("ymin", 0.0)) / 1000.0
            x2 = float(obj.get("xmax", 0.0)) / 1000.0
            y2 = float(obj.get("ymax", 0.0)) / 1000.0
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            refdes = obj.get("refdes")
            eff_t = _canonical_comp_type(raw_t, refdes)
            gt_elements.append(
                _GTElement(
                    id=f"O{idx + 1}",
                    raw_type=raw_t,
                    effective_type=eff_t,
                    family=TYPE_FAMILY.get(eff_t, eff_t),
                    refdes=str(refdes).strip() if refdes else None,
                    value=str(obj["value"]).strip() if obj.get("value") else None,
                    part_number=str(obj["part_number"]).strip() if obj.get("part_number") else None,
                    cx_norm=cx,
                    cy_norm=cy,
                    bbox_norm=(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                    is_partial_on_border=False,
                )
            )
    return gt_elements, gt_connections


def _norm_comp_geometry(comp: Any, img_w: int, img_h: int) -> Tuple[float, float, Optional[Tuple[float, float, float, float]]]:
    if comp.source_bbox and len(comp.source_bbox) == 4:
        bx, by, bw, bh = [float(v) for v in comp.source_bbox]
        w = max(1.0, float(img_w))
        h = max(1.0, float(img_h))
        return (
            (bx + bw / 2.0) / w,
            (by + bh / 2.0) / h,
            (bx / w, by / h, (bx + bw) / w, (by + bh) / h),
        )
    return 0.5, 0.5, None


def _is_touching_tile_border(comp: Any, img_w: int, img_h: int, margin_frac: float = 0.025) -> bool:
    if not comp.source_bbox or len(comp.source_bbox) != 4:
        return False
    bx, by, bw, bh = [float(v) for v in comp.source_bbox]
    mx = max(2.0, img_w * margin_frac)
    my = max(2.0, img_h * margin_frac)
    return bx <= mx or by <= my or (bx + bw) >= (img_w - mx) or (by + bh) >= (img_h - my)


def _extract_stage3_items(rec: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extract Stage 3 `(plus_marks, junctions, crossings)` in image coordinates from `RecognitionResult`."""
    meta = rec.meta if hasattr(rec, "meta") else (rec.get("meta") or {})
    layers_meta = (meta or {}).get("layers") or {}
    catalog = layers_meta.get("catalog")
    stages = catalog.get("stages", []) if isinstance(catalog, dict) else (catalog or [])
    for st in stages:
        if isinstance(st, dict) and st.get("id") == "layer_components":
            items = st.get("items") or {}
            return (
                list(items.get("plus_marks") or []),
                list(items.get("junctions") or []),
                list(items.get("crossings") or []),
            )
    return [], [], []


def compute_composite_score(metrics: Dict[str, Any]) -> float:
    """
    Weighted composite quality score balancing all core extraction dimensions:
      0.25 * component_f1
    + 0.25 * connection_f1
    + 0.20 * refdes_exact_match
    + 0.15 * value_accuracy
    + 0.15 * rare_class_f1
    - hard_negative_fp_penalty (0.008 per FP, capped at 0.25)
    - false_junction_on_plus_penalty (0.10 * rate)
    - auto_number_penalty (0.25 if any auto-number violation occurred)
    """
    comp_f1 = float(metrics.get("component_f1", 0.0))
    conn_f1 = float(metrics.get("connection_f1", 0.0))
    refdes_em = float(metrics.get("refdes_exact_match", 0.0))
    val_acc = float(metrics.get("value_accuracy", 0.0))
    rare_f1 = float(metrics.get("rare_class_f1", 0.0))
    hn_fps = int(metrics.get("hard_negative_fps", 0))
    plus_junc_rate = float(metrics.get("false_junction_on_plus_rate", 0.0))
    auto_viols = int(metrics.get("auto_number_violations", 0))

    hn_pen = min(0.25, 0.008 * max(0, hn_fps))
    plus_pen = 0.10 * max(0.0, plus_junc_rate)
    auto_pen = 0.25 if auto_viols > 0 else 0.0

    score = (
        0.25 * comp_f1
        + 0.25 * conn_f1
        + 0.20 * refdes_em
        + 0.15 * val_acc
        + 0.15 * rare_f1
        - hn_pen
        - plus_pen
        - auto_pen
    )
    return round(max(0.0, score), 4)


def _match_gt_to_extracted(
    gt_els: List[_GTElement],
    ext_comps: List[Any],
    ext_geom: List[Tuple[float, float, Optional[Tuple[float, float, float, float]]]],
) -> List[Tuple[int, int]]:
    """Run bipartite Hungarian matching between GT elements and extracted schematic components."""
    if not gt_els or not ext_comps:
        return []
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n_o, n_e = len(gt_els), len(ext_comps)
    cost = np.full((n_o, n_e), 1e6, dtype=np.float64)
    for i, gt in enumerate(gt_els):
        for j, ec in enumerate(ext_comps):
            ex, ey, eb = ext_geom[j]
            dist = math.hypot(gt.cx_norm - ex, gt.cy_norm - ey)
            iou = _bbox_iou_norm(gt.bbox_norm, eb) if (gt.bbox_norm and eb) else 0.0
            if dist > 0.24 and iou < 0.15:
                continue
            ec_t = _canonical_comp_type(ec.type)
            ec_fam = TYPE_FAMILY.get(ec_t, ec_t)
            type_pen = 0.0 if ec_t == gt.effective_type else (0.04 if ec_fam == gt.family else 0.14)
            ref_bonus = 0.0
            if gt.refdes and ec.refdes and _norm_refdes(gt.refdes) == _norm_refdes(ec.refdes):
                ref_bonus = -0.08
            if gt.part_number and ec.part_number and gt.part_number.strip().upper() == ec.part_number.strip().upper():
                ref_bonus -= 0.08
            cost[i, j] = max(0.0, dist + type_pen + ref_bonus - 0.08 * iou)

    row_ind, col_ind = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(row_ind, col_ind) if cost[r, c] < 0.26]


def _score_matched_components(
    gt_els: List[_GTElement],
    ext_comps: List[Any],
    matches: List[Tuple[int, int]],
    interior_ext_idxs: Set[int],
) -> Dict[str, Any]:
    """Compute element, rare-class, RefDes, and value match tallies for a single tile."""
    matched_gt_idxs = {r for r, _ in matches}
    matched_ext_idxs = {c for _, c in matches}
    family_matched = 0
    exact_type_matched = 0
    gt_id_to_ext: Dict[str, Any] = {}

    rare_tp: Dict[str, int] = {rc: 0 for rc in RARE_CLASSES}
    rare_fp: Dict[str, int] = {rc: 0 for rc in RARE_CLASSES}
    rare_fn: Dict[str, int] = {rc: 0 for rc in RARE_CLASSES}

    refdes_matched_gt = 0
    refdes_exact_hits = 0
    refdes_prefix_hits = 0
    value_hits = 0

    for r, c in matches:
        gt = gt_els[r]
        ec = ext_comps[c]
        gt_id_to_ext[gt.id] = ec
        ec_t = _canonical_comp_type(ec.type)
        ec_fam = TYPE_FAMILY.get(ec_t, ec_t)
        if ec_t == gt.effective_type:
            exact_type_matched += 1
            family_matched += 1
        elif ec_fam == gt.family:
            family_matched += 1

        gt_is_rare = gt.effective_type in _RARE_CLASS_SET
        ec_is_rare = ec_t in _RARE_CLASS_SET
        if gt_is_rare and ec_t == gt.effective_type:
            rare_tp[gt.effective_type] += 1
        else:
            if gt_is_rare:
                rare_fn[gt.effective_type] += 1
            if ec_is_rare:
                rare_fp[ec_t] += 1

        if gt.refdes:
            refdes_matched_gt += 1
            g_ref = _norm_refdes(gt.refdes)
            p_ref = _norm_refdes(ec.refdes)
            if p_ref:
                if p_ref == g_ref:
                    refdes_exact_hits += 1
                    refdes_prefix_hits += 1
                elif _refdes_prefix(p_ref) and _refdes_prefix(p_ref) == _refdes_prefix(g_ref):
                    refdes_prefix_hits += 1

        if gt.value and _values_match(gt.value, ec.value, gt.family):
            value_hits += 1

    for i, gt in enumerate(gt_els):
        if i not in matched_gt_idxs and gt.effective_type in _RARE_CLASS_SET:
            rare_fn[gt.effective_type] += 1
    for j in interior_ext_idxs:
        if j not in matched_ext_idxs:
            ec_t = _canonical_comp_type(ext_comps[j].type)
            if ec_t in _RARE_CLASS_SET:
                rare_fp[ec_t] += 1

    return {
        "gt_id_to_ext": gt_id_to_ext,
        "family_matched": family_matched,
        "exact_type_matched": exact_type_matched,
        "rare_tp": rare_tp,
        "rare_fp": rare_fp,
        "rare_fn": rare_fn,
        "refdes_gt_total": sum(1 for g in gt_els if g.refdes),
        "refdes_matched_gt": refdes_matched_gt,
        "refdes_exact_hits": refdes_exact_hits,
        "refdes_prefix_hits": refdes_prefix_hits,
        "value_gt_total": sum(1 for g in gt_els if g.value),
        "value_hits": value_hits,
    }


def _score_tile_connections(
    gt_conns: List[List[str]],
    gt_id_to_ext: Dict[str, Any],
    topo: Any,
    has_conn: bool,
) -> Tuple[int, int, int, Optional[float]]:
    """Compute pairwise net connectivity F1 matching `tests/tile_benchmark/validator.py`."""
    if not has_conn:
        return 0, 0, 0, None
    oracle_pairs: Set[Tuple[str, str]] = set()
    for members in gt_conns:
        valid_m = sorted({m for m in members if m in gt_id_to_ext})
        for a_i in range(len(valid_m)):
            for b_i in range(a_i + 1, len(valid_m)):
                oracle_pairs.add((valid_m[a_i], valid_m[b_i]))

    comp_nets = {
        oid: set(topo.component_pin_nets.get(ec.id, {}).values())
        for oid, ec in gt_id_to_ext.items()
    }
    ext_pairs: Set[Tuple[str, str]] = set()
    matched_oids = sorted(gt_id_to_ext.keys())
    for a_i in range(len(matched_oids)):
        for b_i in range(a_i + 1, len(matched_oids)):
            a, b = matched_oids[a_i], matched_oids[b_i]
            if comp_nets[a] & comp_nets[b]:
                ext_pairs.add((a, b))

    matched_pairs = oracle_pairs & ext_pairs
    n_o, n_e, n_m = len(oracle_pairs), len(ext_pairs), len(matched_pairs)
    cp = n_m / n_e if n_e else (1.0 if not n_o else 0.0)
    cr = n_m / n_o if n_o else 1.0
    conn_f1 = (2.0 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
    return n_o, n_e, n_m, conn_f1


def _count_false_junctions_on_plus(rec: Any) -> Tuple[int, int]:
    """Return `(cap_plus_detected, false_junction_on_plus_count)` from Stage 3 items."""
    plus_marks, junctions, crossings = _extract_stage3_items(rec)
    junc_and_cross = junctions + crossings
    false_hits = 0
    for pm in plus_marks:
        px, py = float(pm.get("x", 0.0)), float(pm.get("y", 0.0))
        if any(math.hypot(px - float(jc.get("x", 0.0)), py - float(jc.get("y", 0.0))) <= 14.0 for jc in junc_and_cross):
            false_hits += 1
    return len(plus_marks), false_hits


def _count_auto_number_violations(all_sch_comps: Sequence[Any]) -> int:
    return sum(
        1
        for c in all_sch_comps
        if (str((c.annotations or {}).get("refdes_source") or "").strip().lower() == "auto")
        or (str((c.annotations or {}).get("refdes_source") or "").strip().lower() == "none" and bool((c.refdes or "").strip()))
    )


def _evaluate_single_tile(tile: Dict[str, Any]) -> Dict[str, Any]:
    from backend.models import CVOptions
    from backend.netlist import extract_topology
    from backend.recognition.pipeline import recognize

    tid = tile["tile_id"]
    img_p = _resolve_repo_path(tile["image_path"])
    t0 = time.perf_counter()
    rec = recognize(img_p.read_bytes(), filename=img_p.name, options=CVOptions())
    latency_ms = (time.perf_counter() - t0) * 1000.0

    sch = rec.schematic
    img_w, img_h = int(rec.meta["orig_width"]), int(rec.meta["orig_height"])
    all_sch_comps = list(sch.components)
    ext_comps = [c for c in all_sch_comps if c.type != "ext_port"]
    auto_number_violations = _count_auto_number_violations(all_sch_comps)

    if tile.get("hard_negative"):
        return {
            "tile_id": tid, "brand": tile["brand"], "hard_negative": True,
            "has_connection_gt": False, "latency_ms": round(latency_ms, 2),
            "hard_negative_fps": len(ext_comps), "auto_number_violations": auto_number_violations,
            "extracted_types": [c.type for c in ext_comps],
        }

    gt_els, gt_conns = _load_tile_ground_truth(tile)
    ext_geom = [_norm_comp_geometry(c, img_w, img_h) for c in ext_comps]
    matches = _match_gt_to_extracted(gt_els, ext_comps, ext_geom)
    matched_ext_idxs = {c for _, c in matches}
    interior_ext_idxs = {
        j for j, c in enumerate(ext_comps)
        if (j in matched_ext_idxs) or (not _is_touching_tile_border(c, img_w, img_h))
    }
    scored = _score_matched_components(gt_els, ext_comps, matches, interior_ext_idxs)

    n_gt, n_ext, n_matched = len(gt_els), len(interior_ext_idxs), scored["family_matched"]
    el_prec = n_matched / n_ext if n_ext else (1.0 if n_gt == 0 else 0.0)
    el_rec = n_matched / n_gt if n_gt else 1.0
    el_f1 = (2.0 * el_prec * el_rec / (el_prec + el_rec)) if (el_prec + el_rec) > 0 else 0.0

    topo = extract_topology(sch)
    routing_quality = audit_schematic_routing_quality(sch, topo)
    has_conn = bool(tile.get("has_connection_gt")) and bool(gt_conns)
    conn_oracle_pairs, conn_ext_pairs, conn_matched_pairs, conn_f1 = _score_tile_connections(
        gt_conns, scored["gt_id_to_ext"], topo, has_conn
    )
    cap_plus_detected, false_junc_on_plus = _count_false_junctions_on_plus(rec)

    return {
        "tile_id": tid, "brand": tile["brand"], "hard_negative": False,
        "has_connection_gt": has_conn, "latency_ms": round(latency_ms, 2),
        "auto_number_violations": auto_number_violations,
        "gt_elements": n_gt, "ext_interior_elements": n_ext,
        "matched_elements": len(matches),
        "family_matched_elements": scored["family_matched"],
        "exact_type_matched_elements": scored["exact_type_matched"],
        "component_precision": round(el_prec, 4), "component_recall": round(el_rec, 4),
        "component_f1": round(el_f1, 4),
        "connection_oracle_pairs": conn_oracle_pairs, "connection_ext_pairs": conn_ext_pairs,
        "connection_matched_pairs": conn_matched_pairs,
        "connection_f1": round(conn_f1, 4) if conn_f1 is not None else None,
        "refdes_gt_total": scored["refdes_gt_total"], "refdes_matched_gt": scored["refdes_matched_gt"],
        "refdes_exact_hits": scored["refdes_exact_hits"], "refdes_prefix_hits": scored["refdes_prefix_hits"],
        "value_gt_total": scored["value_gt_total"], "value_hits": scored["value_hits"],
        "rare_tp": scored["rare_tp"], "rare_fp": scored["rare_fp"], "rare_fn": scored["rare_fn"],
        "cap_plus_detected": cap_plus_detected, "false_junction_on_plus_count": false_junc_on_plus,
        "routing_quality": routing_quality,
        "vision_model_name": (rec.meta or {}).get("vision_model_name"),
    }


def _select_eval_tiles(
    manifest: Dict[str, Any],
    tile_ids: Optional[Sequence[str]],
    max_tiles: Optional[int],
) -> List[Dict[str, Any]]:
    tiles = list(manifest.get("tiles", []))
    if tile_ids is not None:
        wanted = set(tile_ids)
        tiles = [t for t in tiles if t["tile_id"] in wanted]
    if max_tiles is not None and 0 < max_tiles < len(tiles):
        circuit = [t for t in tiles if not t.get("hard_negative")]
        hns = [t for t in tiles if t.get("hard_negative")]
        tiles = (circuit[: max_tiles - 1] + hns[:1]) if (max_tiles >= 3 and hns) else tiles[:max_tiles]
    return tiles


def _aggregate_rare_class_metrics(
    circuit_reps: List[Dict[str, Any]],
) -> Tuple[float, Dict[str, Dict[str, Any]]]:
    rare_breakdown: Dict[str, Dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0
    for rc in RARE_CLASSES:
        tp = sum(r["rare_tp"][rc] for r in circuit_reps)
        fp = sum(r["rare_fp"][rc] for r in circuit_reps)
        fn = sum(r["rare_fn"][rc] for r in circuit_reps)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        rp = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
        rr = tp / (tp + fn) if (tp + fn) else 1.0
        rf1 = (2.0 * rp * rr / (rp + rr)) if (rp + rr) > 0 else 0.0
        rare_breakdown[rc] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(rf1, 4)}
    r_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    r_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    rare_f1 = (2.0 * r_prec * r_rec / (r_prec + r_rec)) if (r_prec + r_rec) > 0 else 0.0
    return rare_f1, rare_breakdown


def _aggregate_connection_metrics(conn_reps: List[Dict[str, Any]]) -> Tuple[float, float]:
    if not conn_reps:
        return 1.0, 1.0
    conn_f1_macro = sum(float(r["connection_f1"]) for r in conn_reps) / len(conn_reps)
    tot_cm = sum(r["connection_matched_pairs"] for r in conn_reps)
    tot_co = sum(r["connection_oracle_pairs"] for r in conn_reps)
    tot_ce = sum(r["connection_ext_pairs"] for r in conn_reps)
    mcp = tot_cm / tot_ce if tot_ce else 0.0
    mcr = tot_cm / tot_co if tot_co else 0.0
    conn_f1_micro = (2.0 * mcp * mcr / (mcp + mcr)) if (mcp + mcr) > 0 else 0.0
    return conn_f1_macro, conn_f1_micro


def _aggregate_brand_metrics(
    tile_reports: List[Dict[str, Any]],
    circuit_reps: List[Dict[str, Any]],
    hn_reps: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    brand_order: List[str] = []
    for r in tile_reports:
        br = str(r.get("brand") or "").strip()
        if br and br not in brand_order:
            brand_order.append(br)
    by_brand: Dict[str, Dict[str, Any]] = {}
    for brand in brand_order:
        b_circ = [r for r in circuit_reps if r["brand"] == brand]
        b_hn = [r for r in hn_reps if r["brand"] == brand]
        if not b_circ and not b_hn:
            continue
        b_gt = sum(r["gt_elements"] for r in b_circ)
        b_ext = sum(r["ext_interior_elements"] for r in b_circ)
        b_m = sum(r["family_matched_elements"] for r in b_circ)
        bp = b_m / b_ext if b_ext else 0.0
        br_rec = b_m / b_gt if b_gt else 0.0
        bf1 = (2.0 * bp * br_rec / (bp + br_rec)) if (bp + br_rec) > 0 else 0.0
        b_rgt = sum(r["refdes_gt_total"] for r in b_circ)
        b_rem = sum(r["refdes_exact_hits"] for r in b_circ)
        by_brand[brand] = {
            "circuit_tiles": len(b_circ),
            "hard_negative_tiles": len(b_hn),
            "component_f1": round(bf1, 4),
            "refdes_exact_match": round(b_rem / b_rgt, 4) if b_rgt else 1.0,
            "hard_negative_fps": sum(r["hard_negative_fps"] for r in b_hn),
        }
    return by_brand


def evaluate_pipeline_on_golden_set(
    *,
    yolo_weights: Optional[Path] = None,
    ocr_weights: Optional[Path] = None,
    yolo_text_weights: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    max_tiles: Optional[int] = None,
    tile_ids: Optional[Sequence[str]] = None,
    verify_checksums: bool = False,
) -> Dict[str, Any]:
    """
    Run the full RetroSchem CV extraction pipeline across the Frozen Golden Eval Set
    and return exact, reproducible aggregate + per-tile metrics.
    """
    manifest = load_golden_manifest(manifest_path, verify_checksums=verify_checksums)
    tiles = _select_eval_tiles(manifest, tile_ids, max_tiles)

    t_start = time.perf_counter()
    tile_reports: List[Dict[str, Any]] = []
    with temporary_model_weights(
        yolo_weights=yolo_weights,
        ocr_weights=ocr_weights,
        yolo_text_weights=yolo_text_weights,
    ) as mount_info:
        for tile in tiles:
            tile_reports.append(_evaluate_single_tile(tile))
    total_wall_ms = (time.perf_counter() - t_start) * 1000.0

    circuit_reps = [r for r in tile_reports if not r["hard_negative"]]
    hn_reps = [r for r in tile_reports if r["hard_negative"]]
    conn_reps = [r for r in circuit_reps if r.get("has_connection_gt") and r.get("connection_f1") is not None]

    tot_gt = sum(r["gt_elements"] for r in circuit_reps)
    tot_ext = sum(r["ext_interior_elements"] for r in circuit_reps)
    tot_fam_m = sum(r["family_matched_elements"] for r in circuit_reps)
    comp_prec = tot_fam_m / tot_ext if tot_ext else (1.0 if tot_gt == 0 else 0.0)
    comp_rec = tot_fam_m / tot_gt if tot_gt else 1.0
    comp_f1 = (2.0 * comp_prec * comp_rec / (comp_prec + comp_rec)) if (comp_prec + comp_rec) > 0 else 0.0

    rare_class_f1, rare_breakdown = _aggregate_rare_class_metrics(circuit_reps)
    conn_f1_macro, conn_f1_micro = _aggregate_connection_metrics(conn_reps)

    tot_ref_gt = sum(r["refdes_gt_total"] for r in circuit_reps)
    tot_ref_exact = sum(r["refdes_exact_hits"] for r in circuit_reps)
    tot_ref_prefix = sum(r["refdes_prefix_hits"] for r in circuit_reps)
    refdes_recall = tot_ref_prefix / tot_ref_gt if tot_ref_gt else 1.0
    refdes_exact_match = tot_ref_exact / tot_ref_gt if tot_ref_gt else 1.0

    tot_val_gt = sum(r["value_gt_total"] for r in circuit_reps)
    tot_val_hits = sum(r["value_hits"] for r in circuit_reps)
    value_accuracy = tot_val_hits / tot_val_gt if tot_val_gt else 1.0

    cap_plus_detected = sum(r["cap_plus_detected"] for r in circuit_reps)
    false_junc_on_plus_cnt = sum(r["false_junction_on_plus_count"] for r in circuit_reps)
    false_junc_on_plus_rate = false_junc_on_plus_cnt / cap_plus_detected if cap_plus_detected > 0 else 0.0

    hard_negative_fps = sum(r["hard_negative_fps"] for r in hn_reps)
    auto_number_violations = sum(r["auto_number_violations"] for r in tile_reports)
    mean_latency_ms = sum(r["latency_ms"] for r in tile_reports) / len(tile_reports) if tile_reports else 0.0

    metrics: Dict[str, Any] = {
        "component_f1": round(comp_f1, 4), "component_precision": round(comp_prec, 4),
        "component_recall": round(comp_rec, 4), "rare_class_f1": round(rare_class_f1, 4),
        "connection_f1": round(conn_f1_macro, 4), "connection_f1_micro": round(conn_f1_micro, 4),
        "refdes_recall": round(refdes_recall, 4), "refdes_exact_match": round(refdes_exact_match, 4),
        "value_accuracy": round(value_accuracy, 4),
        "cap_plus_detected": int(cap_plus_detected),
        "false_junction_on_plus_count": int(false_junc_on_plus_cnt),
        "false_junction_on_plus_rate": round(false_junc_on_plus_rate, 4),
        "hard_negative_fps": int(hard_negative_fps),
        "auto_number_violations": int(auto_number_violations),
        "mean_latency_ms": round(mean_latency_ms, 2), "total_wall_ms": round(total_wall_ms, 2),
        "tiles_evaluated": len(tile_reports), "circuit_tiles_evaluated": len(circuit_reps),
        "hard_negative_tiles_evaluated": len(hn_reps), "connection_tiles_evaluated": len(conn_reps),
        "rare_class_breakdown": rare_breakdown,
        "routing_quality": aggregate_routing_quality(circuit_reps),
        "by_brand": _aggregate_brand_metrics(tile_reports, circuit_reps, hn_reps),
        "weights": mount_info, "manifest_version": manifest.get("version"), "per_tile": tile_reports,
    }
    metrics["composite_score"] = compute_composite_score(metrics)
    return metrics


def _detect_tile_ocr_boxes(engine: Any, bgr: Any, iw: int, ih: int) -> List[Dict[str, Any]]:
    """Run native ONNX `SchematicOCREngine` once per tile to locate printed label boxes."""
    try:
        raw_out, _ = engine(bgr)
    except Exception:
        return []
    if not raw_out:
        return []
    boxes: List[Dict[str, Any]] = []
    for item in raw_out:
        if not item or len(item) < 2:
            continue
        pts = item[0]
        txt = str(item[1] or "").strip()
        xs = [float(pt[0]) for pt in pts]
        ys = [float(pt[1]) for pt in pts]
        x1 = max(0, int(math.floor(min(xs))) - 2)
        y1 = max(0, int(math.floor(min(ys))) - 2)
        x2 = min(iw, int(math.ceil(max(xs))) + 2)
        y2 = min(ih, int(math.ceil(max(ys))) + 2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6 or bw > 260 or bh > 120:
            continue
        boxes.append(
            {
                "bbox": (x1, y1, x2, y2),
                "cx": 0.5 * (x1 + x2),
                "cy": 0.5 * (y1 + y2),
                "det_text": _norm_ocr_text(txt),
                "used": False,
            }
        )
    return boxes


def _match_gt_labels_to_ocr_boxes(
    tile: Dict[str, Any],
    gt_els: List[_GTElement],
    boxes: List[Dict[str, Any]],
    gray: Any,
    iw: int,
    ih: int,
) -> List[Dict[str, Any]]:
    """Pair each GT refdes/value on one tile with its tightest verified spatial OCR box."""
    import cv2

    crops: List[Dict[str, Any]] = []
    for gt in gt_els:
        gx, gy = gt.cx_norm * iw, gt.cy_norm * ih
        for kind, label_raw in (("refdes", gt.refdes), ("value", gt.value)):
            if not label_raw:
                continue
            gt_clean = _norm_ocr_text(label_raw)
            if kind == "value":
                gt_clean = re.sub(r"\([^)]*\)", "", gt_clean)
            if not gt_clean or len(gt_clean) > 12:
                continue

            best_idx: Optional[int] = None
            best_score = 1e9
            for bi, box in enumerate(boxes):
                if box["used"]:
                    continue
                dist = math.hypot(box["cx"] - gx, box["cy"] - gy)
                rt = box["det_text"]
                if dist > 110.0 or not rt:
                    continue
                if kind == "refdes":
                    ed = _levenshtein(rt, gt_clean)
                    if rt == gt_clean or (_refdes_prefix(rt) == _refdes_prefix(gt_clean) and ed <= 2 and dist <= 85.0):
                        sc = dist + ed * 25.0
                        if sc < best_score:
                            best_score, best_idx = sc, bi
                elif _values_match(label_raw, rt, gt.family) or (_levenshtein(rt, gt_clean) <= 1 and dist <= 85.0):
                    sc = dist + _levenshtein(rt, gt_clean) * 20.0
                    if sc < best_score:
                        best_score, best_idx = sc, bi

            if best_idx is not None:
                box = boxes[best_idx]
                box["used"] = True
                x1, y1, x2, y2 = box["bbox"]
                crop_gray = gray[y1:y2, x1:x2].copy()
                if crop_gray.shape[0] > crop_gray.shape[1] * 1.15:
                    crop_gray = cv2.rotate(crop_gray, cv2.ROTATE_90_CLOCKWISE)
                crops.append(
                    {
                        "tile_id": tile["tile_id"],
                        "brand": tile["brand"],
                        "kind": kind,
                        "family": gt.family,
                        "gt_text": gt_clean,
                        "gt_raw": label_raw,
                        "det_text": box["det_text"],
                        "crop_gray": crop_gray,
                    }
                )
    return crops


def _harvest_golden_ocr_crops(manifest_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Deterministically extract held-out RefDes & value grayscale crops from frozen golden tiles."""
    p = (Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH).resolve()
    cache_key = str(p)
    if cache_key in _GOLDEN_OCR_CROPS_CACHE:
        return _GOLDEN_OCR_CROPS_CACHE[cache_key]

    import cv2
    from backend.ocr.engine import _get_ocr_engine

    manifest = load_golden_manifest(p)
    engine = _get_ocr_engine()
    crops: List[Dict[str, Any]] = []
    for tile in manifest.get("tiles", []):
        if tile.get("hard_negative"):
            continue
        gt_els, _ = _load_tile_ground_truth(tile)
        if not gt_els:
            continue
        bgr = cv2.imread(str(_resolve_repo_path(tile["image_path"])), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        ih, iw = gray.shape[:2]
        boxes = _detect_tile_ocr_boxes(engine, bgr, iw, ih)
        if boxes:
            crops.extend(_match_gt_labels_to_ocr_boxes(tile, gt_els, boxes, gray, iw, ih))

    _GOLDEN_OCR_CROPS_CACHE[cache_key] = crops
    return crops


def _score_ocr_crop_predictions(
    crops: Sequence[Dict[str, Any]],
    preds: Sequence[Tuple[str, float]],
) -> Dict[str, Any]:
    """Tally exact-match, RefDes/value, char accuracy, and per-brand OCR crop metrics."""
    exact_hits = ref_total = ref_hits = val_total = val_hits = 0
    total_chars = total_edits = 0
    conf_sum = 0.0
    by_brand: Dict[str, Dict[str, int]] = {}
    sample_errors: List[Dict[str, Any]] = []

    for item, (pred_text, conf) in zip(crops, preds):
        gt_norm = _norm_ocr_text(item["gt_text"])
        pred_norm = _norm_ocr_text(pred_text)
        kind = item.get("kind", "refdes")
        brand = item.get("brand", "unknown")
        conf_f = float(conf)
        conf_sum += conf_f

        is_hit = pred_norm == gt_norm
        if not is_hit and kind == "value":
            is_hit = _values_match(item.get("gt_raw") or gt_norm, pred_norm, item.get("family", "res"))

        if is_hit:
            exact_hits += 1
        elif len(sample_errors) < 15:
            sample_errors.append(
                {
                    "tile_id": item.get("tile_id"),
                    "brand": brand,
                    "kind": kind,
                    "gt": gt_norm,
                    "pred": pred_norm,
                    "conf": round(conf_f, 3),
                }
            )

        if kind == "refdes":
            ref_total += 1
            ref_hits += int(is_hit)
        else:
            val_total += 1
            val_hits += int(is_hit)

        total_edits += _levenshtein(gt_norm, pred_norm)
        total_chars += max(len(gt_norm), len(pred_norm), 1)
        b_stat = by_brand.setdefault(brand, {"total": 0, "exact": 0})
        b_stat["total"] += 1
        b_stat["exact"] += int(is_hit)

    n = len(crops)
    by_brand_out = {
        b: {
            "total": st["total"],
            "exact": st["exact"],
            "exact_match_accuracy": round(st["exact"] / st["total"], 4) if st["total"] else 0.0,
        }
        for b, st in by_brand.items()
    }
    return {
        "total_crops": n,
        "refdes_crops": ref_total,
        "value_crops": val_total,
        "exact_match_accuracy": round(exact_hits / n, 4),
        "refdes_exact_match": round(ref_hits / ref_total, 4) if ref_total else 0.0,
        "value_exact_match": round(val_hits / val_total, 4) if val_total else 0.0,
        "char_accuracy": round(max(0.0, 1.0 - (total_edits / max(1, total_chars))), 4),
        "mean_confidence": round(conf_sum / n, 4),
        "by_brand": by_brand_out,
        "sample_errors": sample_errors,
    }


def evaluate_ocr_model_on_golden_crops(
    ocr_weights: Path,
    *,
    manifest_path: Optional[Path] = None,
    max_crops: Optional[int] = None,
    crops_override: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Fast standalone benchmark for an Electronics OCR ONNX candidate on real held-out
    Pioneer / Yamaha / Toshiba RefDes & value crops extracted from the Frozen Golden Set.
    """
    weights_p = Path(ocr_weights).resolve()
    if not weights_p.is_file():
        return {
            "available": False,
            "error": f"OCR weights file not found: {weights_p}",
            "weights_path": str(weights_p),
            "exact_match_accuracy": 0.0,
            "total_crops": 0,
        }
    try:
        from backend.ocr import electronics_ocr as eocr
    except ImportError as exc:
        return {
            "available": False,
            "error": f"backend.ocr.electronics_ocr not installed: {exc}",
            "weights_path": str(weights_p),
            "exact_match_accuracy": 0.0,
            "total_crops": 0,
        }

    crops = list(crops_override) if crops_override is not None else _harvest_golden_ocr_crops(manifest_path)
    if max_crops is not None and max_crops > 0:
        crops = crops[:max_crops]

    if not crops:
        return {
            "available": True,
            "weights_path": str(weights_p),
            "total_crops": 0,
            "refdes_crops": 0,
            "value_crops": 0,
            "exact_match_accuracy": 0.0,
            "refdes_exact_match": 0.0,
            "value_exact_match": 0.0,
            "char_accuracy": 0.0,
            "mean_confidence": 0.0,
            "latency_ms": 0.0,
            "by_brand": {},
            "sample_errors": [],
        }

    t0 = time.perf_counter()
    preds = eocr.recognize_electronics_crops([c["crop_gray"] for c in crops], weights_path=weights_p)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if hasattr(eocr, "clear_electronics_ocr_cache"):
        eocr.clear_electronics_ocr_cache()

    return {
        "available": True,
        "weights_path": str(weights_p),
        "latency_ms": round(latency_ms, 2),
        **_score_ocr_crop_predictions(crops, preds),
    }
