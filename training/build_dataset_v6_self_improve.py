#!/usr/bin/env python3
"""
Build the 23-class YOLOv11n-pose self-improvement dataset at `training/dataset_v6/`.

Classes (IDs 0..19 preserved identically; 20..22 appended):
  0..19 : res .. crossing (unchanged)
  20    : varres   (pins: p0, p1, W)
  21    : varcap   (pins: p0, p1)
  22    : cap_plus (pin:  center)

Data sources (NEVER modifies original `training/multi_brand_tiles`, `training/yamaha_tiles`,
or `training/dataset` files!):
  1. Leak-free real training tiles from `training/multi_brand_tiles/` (and any unique
     train tiles in `training/yamaha_tiles/`), STRICTLY EXCLUDING all held-out `val` tiles
     AND every tile ID, image SHA-256, and overlapping parent-sheet rect listed in
     `training/golden_eval/manifest.json`.
     Automatically enriched with pixel-verified 23-class upgrades via:
       - `backend.vector_decomp.cap_polarity_detector.detect_capacitor_plus_marks`
         (adds class 22 `cap_plus`, promotes `cap -> polcap`, and removes any false
          class 18 `junction` / class 19 `crossing` overlapping verified `+` marks!)
       - `backend.vector_decomp.variable_passive_detector.detect_variable_passives`
         (upgrades `res -> varres` with 3rd keypoint `W` and `cap -> varcap`).
  2. Consensus-accepted pseudo-labeled tiles from `training/self_improve_staging/accepted/`
     when present (checked against the frozen golden eval exclusion list!).
  3. Balanced replay of base synthetic + Gemini IC tiles from `training/dataset/`, also
     enriched with pixel-verified 23-class upgrades so zero unlabeled `varres`/`varcap`/`+`
     conflicts leak as false negatives.
  4. ~300 domain-matched native 23-class rare-class synthetic vintage tiles
     (`varres`, `varcap`, `polcap`+`cap_plus`, `zener`, `opamp`, `ic`, `diode`, `transformer`)
     with realistic vintage scan degradation (halftone stipple, blur, red voltage highlights,
     dotted borders, color rails, JPEG grain).

Usage:
    ./.venv/bin/python training/build_dataset_v6_self_improve.py --clean
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.cap_polarity_detector import detect_capacitor_plus_marks
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.variable_passive_detector import detect_variable_passives
from backend.vision_model.detector import infer_rotation_from_keypoints
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    VisionKeypoint,
    infer_port_side,
)
from training.build_dataset_v4 import (
    _augment_color_and_scan,
    _format_objs_yolo,
    _load_yamaha_manifest,
    _parse_label_file,
    _rotate_90_k,
)
from training.synth_dataset import (
    Annotation,
    LocalDraw,
    PlacedSymbol,
    WireSeg,
    apply_scan_augmentations,
    draw_dashed_line,
    draw_dotted_line,
    draw_halftone_stipple_bands,
    draw_pcb_border_and_distractors,
    draw_text_pil_or_cv,
    format_yolo_pose_lines,
    generate_scene,
    render_bjt,
    render_cap,
    render_diode_or_zener,
    render_gnd,
    render_ic,
    render_ind,
    render_opamp,
    render_res,
    render_transformer,
    render_voltage,
    resolve_intersections,
)

# Object tuple format matching `training/build_dataset_v4.py`:
# (class_id, cx_px, cy_px, bw_px, bh_px, [(kx, ky, vis), ... * 4])
YoloObj = Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]

VARRES_CLASS_ID: int = CLASS_TO_ID["varres"]      # 20
VARCAP_CLASS_ID: int = CLASS_TO_ID["varcap"]      # 21


# ---------------------------------------------------------------------------
# Golden Eval Strict Zero-Leakage Guard
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rects_intersect(a: Sequence[float], b: Sequence[float]) -> bool:
    ax, ay, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return (ax < bx + bw) and (ax + aw > bx) and (ay < by + bh) and (ay + ah > by)


def load_golden_exclusions(manifest_path: Path) -> Dict[str, Any]:
    """Load frozen golden eval exclusions (IDs, SHA-256 hashes, spatial rects)."""
    if not manifest_path.is_file():
        return {
            "manifest_loaded": False,
            "excluded_ids": set(),
            "excluded_sha256s": set(),
            "rects_by_brand": {},
            "rects_by_schematic": {},
        }
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    excl = data.get("exclusions") or {}
    excluded_ids: Set[str] = set(str(t) for t in (excl.get("all_excluded_tile_ids") or ()))
    for tile in data.get("tiles") or ():
        if isinstance(tile, dict) and tile.get("tile_id"):
            excluded_ids.add(str(tile["tile_id"]))

    excluded_sha256s: Set[str] = set()
    raw_hashes = excl.get("excluded_image_sha256s") or {}
    if isinstance(raw_hashes, dict):
        excluded_sha256s.update(str(k).lower() for k in raw_hashes.keys())
    elif isinstance(raw_hashes, list):
        excluded_sha256s.update(str(k).lower() for k in raw_hashes)
    for tile in data.get("tiles") or ():
        if isinstance(tile, dict) and tile.get("image_sha256"):
            excluded_sha256s.add(str(tile["image_sha256"]).lower())

    rects_by_brand: Dict[str, List[Tuple[str, List[float]]]] = {}
    for brand, items in (excl.get("exclusion_rects_by_brand") or {}).items():
        rects_by_brand[str(brand).lower()] = [
            (str(it.get("tile_id", "")), list(it["pixel_bbox"]))
            for it in (items or ())
            if isinstance(it, dict) and len(it.get("pixel_bbox") or ()) == 4
        ]

    rects_by_schematic: Dict[str, List[Tuple[str, List[float]]]] = {}
    for sch, items in (excl.get("exclusion_rects_by_schematic") or {}).items():
        rects_by_schematic[str(sch)] = [
            (str(it.get("tile_id", "")), list(it["pixel_bbox"]))
            for it in (items or ())
            if isinstance(it, dict) and len(it.get("pixel_bbox") or ()) == 4
        ]

    return {
        "manifest_loaded": True,
        "manifest_path": str(manifest_path),
        "excluded_ids": excluded_ids,
        "excluded_sha256s": excluded_sha256s,
        "rects_by_brand": rects_by_brand,
        "rects_by_schematic": rects_by_schematic,
    }


def check_golden_exclusion(
    *,
    tile_id: str,
    image_path: Path,
    brand: Optional[str],
    source_schematic: Optional[str],
    pixel_bbox: Optional[Sequence[float]],
    exclusions: Dict[str, Any],
    safety_margin_px: float = 0.0,
) -> Optional[str]:
    """Return exclusion reason string if tile must be excluded, else None."""
    excl_ids: Set[str] = exclusions["excluded_ids"]
    if tile_id in excl_ids or image_path.stem in excl_ids:
        return f"tile_id:{tile_id}"
    # Also check unprefixed yamaha tile_id
    if tile_id.startswith("yamaha_") and tile_id[len("yamaha_"):] in excl_ids:
        return f"tile_id_unprefixed:{tile_id}"

    if image_path.is_file():
        img_hash = _sha256_file(image_path).lower()
        if img_hash in exclusions["excluded_sha256s"]:
            return f"sha256:{img_hash[:12]}"

    if pixel_bbox is not None and len(pixel_bbox) == 4:
        m = max(0.0, float(safety_margin_px))
        chk_bbox = (
            [
                float(pixel_bbox[0]) - m,
                float(pixel_bbox[1]) - m,
                float(pixel_bbox[2]) + 2.0 * m,
                float(pixel_bbox[3]) + 2.0 * m,
            ]
            if m > 0.0
            else pixel_bbox
        )
        if brand:
            for ex_tid, ex_rect in exclusions["rects_by_brand"].get(brand.lower(), ()):
                if _rects_intersect(chk_bbox, ex_rect):
                    return f"brand_rect_overlap:{ex_tid}"
        if source_schematic:
            for ex_tid, ex_rect in exclusions["rects_by_schematic"].get(source_schematic, ()):
                if _rects_intersect(chk_bbox, ex_rect):
                    return f"schematic_rect_overlap:{ex_tid}"

    return None


def audit_dataset_zero_leakage(
    dataset_dir: Path,
    exclusions: Dict[str, Any],
) -> Dict[str, Any]:
    """Post-build strict zero-leakage verification across every train image."""
    excl_ids: Set[str] = exclusions.get("excluded_ids") or set()
    excl_hashes: Set[str] = exclusions.get("excluded_sha256s") or set()
    train_imgs = sorted((dataset_dir / "images" / "train").glob("*.png"))
    sha_leaks: List[str] = []
    id_leaks: List[str] = []
    for p in train_imgs:
        if p.stem in excl_ids:
            id_leaks.append(p.stem)
        h = _sha256_file(p).lower()
        if h in excl_hashes:
            sha_leaks.append(f"{p.stem}:{h[:12]}")
    return {
        "passed": (len(sha_leaks) == 0 and len(id_leaks) == 0 and bool(exclusions.get("manifest_loaded"))),
        "checked_train_images": len(train_imgs),
        "sha256_leaks": len(sha_leaks),
        "id_leaks": len(id_leaks),
        "leak_samples": (id_leaks + sha_leaks)[:10],
    }


# ---------------------------------------------------------------------------
# Pixel-Verified 23-Class Label Enricher
# ---------------------------------------------------------------------------

def _binarize_for_pixel_verifiers(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Produce clean ink binary mask (255 = ink, 0 = background) and uint8 grayscale."""
    if bgr.ndim == 2:
        gray = bgr
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray, 82)) if gray.size else 255.0
    thr = int(round(max(135.0, min(215.0, bg - 28.0))))
    binary = ((gray < thr).astype(np.uint8) * 255)
    return binary, gray


def _load_annotation_refdes_hints(
    ann_path: Path,
    img_w: int,
    img_h: int,
) -> List[Tuple[float, float, str, str]]:
    """Extract `(cx_px, cy_px, refdes_upper, cls_lower)` hints from a multi_brand annotation JSON."""
    if not ann_path.is_file():
        return []
    try:
        data = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    objs = data.get("objects") or data.get("elements") or data.get("components") or []
    hints: List[Tuple[float, float, str, str]] = []
    for a in objs:
        if not isinstance(a, dict):
            continue
        rd = str(a.get("refdes") or "").strip().upper()
        cls_s = str(a.get("cls") or a.get("type") or "").strip().lower()
        if not rd:
            continue
        if isinstance(a.get("bbox"), (list, tuple)) and len(a["bbox"]) == 4:
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        elif all(k in a for k in ("xmin", "ymin", "xmax", "ymax")):
            cx = 0.5 * (float(a["xmin"]) + float(a["xmax"])) * float(img_w) / 1000.0
            cy = 0.5 * (float(a["ymin"]) + float(a["ymax"])) * float(img_h) / 1000.0
        else:
            continue
        hints.append((cx, cy, rd, cls_s))
    return hints


def _extract_ocr_refdes_hints(bgr: np.ndarray) -> List[Tuple[float, float, str, str]]:
    """Use high-recall OCR v2 (`extract_ocr_tokens`) to obtain nearby RefDes hints on real tiles."""
    try:
        from backend.vector_decomp.ocr_annotator import extract_ocr_tokens
    except Exception:
        return []
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        tokens, _ = extract_ocr_tokens(gray, bgr=bgr)
    except Exception:
        return []
    hints: List[Tuple[float, float, str, str]] = []
    for tok in tokens or ():
        txt = str(getattr(tok, "text", "") or "").strip().upper()
        bbox = getattr(tok, "bbox", None)
        if not txt or not bbox or len(bbox) != 4:
            continue
        # Only keep clean RefDes-like tokens relevant to passive disambiguation
        if txt.startswith(("VR", "RV", "VC", "TC", "R", "C")) and any(ch.isdigit() for ch in txt):
            bx, by, bw, bh = [float(v) for v in bbox]
            hints.append((bx + 0.5 * bw, by + 0.5 * bh, txt, "ocr"))
    return hints


def _match_refdes_hint(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    hints: Sequence[Tuple[float, float, str, str]],
) -> Optional[str]:
    """Match a component center to the closest annotation or OCR RefDes hint."""
    if not hints:
        return None
    best_rd: Optional[str] = None
    best_d = 1e9
    max_ann_d = max(36.0, 0.75 * max(bw, bh))
    max_ocr_d = max(90.0, 1.35 * max(bw, bh))
    for hx, hy, rd, src in hints:
        d = math.hypot(cx - hx, cy - hy)
        lim = max_ocr_d if src == "ocr" else max_ann_d
        if d <= lim and d < best_d:
            best_d = d
            best_rd = rd
    return best_rd


def _is_border_clipped(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    min_edge_px: float = 8.0,
) -> bool:
    """Return True if a component bbox touches/clips the tile edge within `min_edge_px`."""
    x0 = cx - 0.5 * bw
    y0 = cy - 0.5 * bh
    x1 = cx + 0.5 * bw
    y1 = cy + 0.5 * bh
    return (
        x0 < min_edge_px
        or y0 < min_edge_px
        or x1 > (float(img_w) - min_edge_px)
        or y1 > (float(img_h) - min_edge_px)
    )


def enrich_tile_labels_23cls(
    bgr: np.ndarray,
    raw_objs: Sequence[YoloObj],
    *,
    annotation_hints: Optional[Sequence[Tuple[float, float, str, str]]] = None,
    use_ocr_refdes: bool = False,
    allow_variable_upgrade: bool = True,
    strict_real_var_gate: bool = False,
) -> Tuple[List[YoloObj], Dict[str, int]]:
    """
    Upgrade a tile's YOLO-pose annotations using pixel-verified detectors + RefDes corroboration:
      1. `detect_capacitor_plus_marks`:
         - Finds verified `+` marks flanking `cap` / `polcap` boxes.
         - Promotes `cap -> polcap` with ordered `[pos, neg]` keypoints.
         - Adds class 22 (`cap_plus`) boxes + center keypoint.
         - REMOVES any false class 18 (`junction`) or class 19 (`crossing`)
           overlapping a verified `+` mark!
      2. `detect_variable_passives` + RefDes corroboration (annotation JSON & optional OCR v2):
         - Rejects border-clipped passives (`edge < 8px`) to avoid edge-artifact FPs.
         - Upgrades `res -> varres` (class 20) with 3rd keypoint `W` for 3-pin
           potentiometers or diagonal-arrow variable resistors; also promotes
           verified `VR*`/`RV*` pots missed by pixel rays (e.g., Pioneer bar-sliders,
           compact Yamaha diagonal pots), while gating plain `R*` boxes strictly
           against false promotions!
         - Upgrades `cap -> varcap` (class 21) for verified `VC*`/`TC*` or strong
           bilateral diagonal-arrow tuning capacitors.
    """
    stats = {
        "varres_upgraded": 0,
        "varres_refdes_promoted": 0,
        "varres_fp_blocked": 0,
        "varcap_upgraded": 0,
        "varcap_refdes_promoted": 0,
        "varcap_fp_blocked": 0,
        "cap_plus_added": 0,
        "polcap_promoted": 0,
        "false_jc_removed": 0,
    }
    if not raw_objs:
        return [], stats

    h, w = bgr.shape[:2]
    binary, gray = _binarize_for_pixel_verifiers(bgr)

    hints: List[Tuple[float, float, str, str]] = list(annotation_hints or ())
    if use_ocr_refdes and not hints:
        hints = _extract_ocr_refdes_hints(bgr)

    # Convert component labels (res, cap, polcap, etc.) into DetectedElements
    comp_elements: List[DetectedElement] = []
    elem_id_to_obj_idx: Dict[str, int] = {}
    objs: List[YoloObj] = [
        (cid, float(cx), float(cy), float(bw), float(bh), list(kps))
        for cid, cx, cy, bw, bh, kps in raw_objs
    ]

    for idx, (cid, cx, cy, bw, bh, kps) in enumerate(objs):
        if cid in (JUNCTION_CLASS_ID, CROSSING_CLASS_ID, CAP_PLUS_CLASS_ID):
            continue
        cname = CLASS_NAMES[cid]
        bx = max(0, int(round(cx - 0.5 * bw)))
        by = max(0, int(round(cy - 0.5 * bh)))
        bwi = max(2, min(w - bx, int(round(bw))))
        bhi = max(2, min(h - by, int(round(bh))))
        bbox = (bx, by, bwi, bhi)

        pin_names = CLASS_PIN_NAMES.get(cname, ())
        vkps: List[VisionKeypoint] = []
        ports: List[Dict[str, Any]] = []
        for p_i in range(min(len(pin_names), len(kps))):
            kx, ky, kv = kps[p_i]
            if kv > 0:
                vkps.append(VisionKeypoint(pin_names[p_i], float(kx), float(ky), 1.0))
                ports.append({
                    "name": pin_names[p_i],
                    "x": float(kx),
                    "y": float(ky),
                    "side": infer_port_side(float(kx), float(ky), bbox),
                    "source": "label",
                })
        rot = infer_rotation_from_keypoints(cname, vkps, bbox)
        eid = f"obj_{idx}"
        el = DetectedElement(
            id=eid,
            comp_type=cname,
            bbox=bbox,
            cx=cx,
            cy=cy,
            rotation=rot,
            confidence=1.0,
            ports=ports,
        )
        comp_elements.append(el)
        elem_id_to_obj_idx[eid] = idx

    if not comp_elements:
        return objs, stats

    # Step 1: Pixel-verified capacitor '+' polarity detection FIRST
    # (so electrolytic caps with '+' are never mis-promoted to varcap)
    cp_res = detect_capacitor_plus_marks(binary, comp_elements, gray=gray, bgr=bgr)
    plus_marks = cp_res.get("plus_marks") or []

    # Step 2: Pixel-verified variable resistor (varres) & variable capacitor (varcap)
    if allow_variable_upgrade:
        detect_variable_passives(binary, comp_elements, gray=gray, bgr=bgr)

    # Apply element mutations back onto `objs`
    for el in comp_elements:
        obj_idx = elem_id_to_obj_idx[el.id]
        orig_cid, ocx, ocy, obw, obh, okps = objs[obj_idx]
        orig_name = CLASS_NAMES[orig_cid]

        ref_hint = _match_refdes_hint(ocx, ocy, obw, obh, hints) if hints else None
        is_vr_ref = bool(ref_hint and (ref_hint.startswith("VR") or ref_hint.startswith("RV")))
        is_vc_ref = bool(ref_hint and (ref_hint.startswith("VC") or ref_hint.startswith("TC")))
        is_plain_r_ref = bool(ref_hint and ref_hint.startswith("R") and not ref_hint.startswith("RV"))
        is_plain_c_ref = bool(ref_hint and ref_hint.startswith("C"))
        clipped = _is_border_clipped(ocx, ocy, obw, obh, w, h, min_edge_px=8.0)

        # Case A: Variable resistor promotion (pixel-verified OR verified VR*/RV* RefDes!)
        if allow_variable_upgrade and orig_name == "res" and (el.comp_type == "varres" or is_vr_ref):
            if clipped:
                stats["varres_fp_blocked"] += 1
                continue

            var_info = el.annotations.get("variable_symbol") or {}
            allow_vr = True
            if strict_real_var_gate and not is_vr_ref:
                # Without VR*/RV* RefDes (e.g. plain R* or unlabeled), require strong wiper_pot
                # with confirmed arrowhead (accepts Toshiba R438/R441/R442 pots & Yamaha unlabeled
                # pots while strictly rejecting plain R17/R907/border-wire FPs!)
                kind = str(var_info.get("kind", ""))
                conf = float(var_info.get("confidence", 0.0) or 0.0)
                has_arr = bool(var_info.get("has_arrowhead", False))
                if not (kind == "wiper_pot" and has_arr and conf >= 0.92):
                    allow_vr = False

            if not allow_vr:
                stats["varres_fp_blocked"] += 1
                continue

            new_kps = list(okps)
            x0 = ocx - 0.5 * obw
            y0 = ocy - 0.5 * obh
            x1 = ocx + 0.5 * obw
            y1 = ocy + 0.5 * obh
            if var_info.get("kind") == "wiper_pot" and "wiper_x" in var_info and "wiper_y" in var_info:
                wx = float(np.clip(float(var_info["wiper_x"]), 1.0, float(w - 2)))
                wy = float(np.clip(float(var_info["wiper_y"]), 1.0, float(h - 2)))
                new_kps[2] = (wx, wy, 2)
                x0 = max(0.0, min(x0, wx - 4.0))
                y0 = max(0.0, min(y0, wy - 4.0))
                x1 = min(float(w), max(x1, wx + 4.0))
                y1 = min(float(h), max(y1, wy + 4.0))
            else:
                pad_var = 5.0
                x0 = max(0.0, x0 - pad_var)
                y0 = max(0.0, y0 - pad_var)
                x1 = min(float(w), x1 + pad_var)
                y1 = min(float(h), y1 + pad_var)
            objs[obj_idx] = (
                VARRES_CLASS_ID,
                0.5 * (x0 + x1),
                0.5 * (y0 + y1),
                max(6.0, x1 - x0),
                max(6.0, y1 - y0),
                new_kps,
            )
            stats["varres_upgraded"] += 1
            if is_vr_ref and el.comp_type != "varres":
                stats["varres_refdes_promoted"] += 1

        # Case B: Variable capacitor promotion (pixel-verified OR verified VC*/TC* RefDes!)
        elif allow_variable_upgrade and orig_name in ("cap", "polcap") and (el.comp_type == "varcap" or is_vc_ref):
            if clipped or (orig_name == "polcap" and not is_vc_ref):
                stats["varcap_fp_blocked"] += 1
                continue

            var_info = el.annotations.get("variable_symbol") or {}
            allow_vc = True
            if strict_real_var_gate and not is_vc_ref:
                conf = float(var_info.get("confidence", 0.0) or 0.0)
                span = float(var_info.get("total_span_px", 0.0) or 0.0)
                p_pos = float(var_info.get("protrude_pos_px", 0.0) or 0.0)
                p_neg = float(var_info.get("protrude_neg_px", 0.0) or 0.0)
                # Accepts genuine Toshiba C001/C005 main tuning gang varcaps (span>=150px,
                # bilateral protrusion>=22px) while rejecting noisy plain C* caps!
                min_prot = 18.0 if is_plain_c_ref else 15.0
                if not (conf >= 0.88 and span >= 60.0 and min(p_pos, p_neg) >= min_prot):
                    allow_vc = False

            if not allow_vc:
                stats["varcap_fp_blocked"] += 1
                continue

            x0 = max(0.0, ocx - 0.5 * obw - 4.5)
            y0 = max(0.0, ocy - 0.5 * obh - 4.5)
            x1 = min(float(w), ocx + 0.5 * obw + 4.5)
            y1 = min(float(h), ocy + 0.5 * obh + 4.5)
            objs[obj_idx] = (
                VARCAP_CLASS_ID,
                0.5 * (x0 + x1),
                0.5 * (y0 + y1),
                max(6.0, x1 - x0),
                max(6.0, y1 - y0),
                okps,
            )
            stats["varcap_upgraded"] += 1
            if is_vc_ref and el.comp_type != "varcap":
                stats["varcap_refdes_promoted"] += 1

        elif el.comp_type == "polcap" and el.annotations.get("plus_mark"):
            new_kps = list(okps)
            if len(el.ports) >= 2:
                p_pos, p_neg = el.ports[0], el.ports[1]
                new_kps[0] = (float(p_pos["x"]), float(p_pos["y"]), 2)
                new_kps[1] = (float(p_neg["x"]), float(p_neg["y"]), 2)
            if orig_name == "cap":
                stats["polcap_promoted"] += 1
            objs[obj_idx] = (CLASS_TO_ID["polcap"], ocx, ocy, obw, obh, new_kps)

    # Step 3: Remove any class 18 (junction) / class 19 (crossing) overlapping verified `+` marks
    # and append verified class 22 (`cap_plus`) boxes (deduplicated against existing class 22)
    plus_zones: List[Tuple[float, float, float]] = []
    existing_cp_pts: List[Tuple[float, float]] = [
        (ocx, ocy) for cid, ocx, ocy, _, _, _ in objs if cid == CAP_PLUS_CLASS_ID
    ]
    new_cp_objs: List[YoloObj] = []

    for pm in plus_marks:
        px = float(pm["x"])
        py = float(pm["y"])
        pbx, pby, pbw, pbh = [float(v) for v in pm["bbox"]]
        eff_r = max(16.0, 0.85 * max(pbw, pbh))
        plus_zones.append((px, py, eff_r * eff_r))

        if any((px - ex) ** 2 + (py - ey) ** 2 <= 14.0 * 14.0 for ex, ey in existing_cp_pts):
            continue
        existing_cp_pts.append((px, py))

        # Tight box around the '+' mark with subtle 2px margin, min 14x14px
        box_w = max(14.0, pbw + 4.0)
        box_h = max(14.0, pbh + 4.0)
        cx_cp = float(np.clip(px, 1.0, float(w - 2)))
        cy_cp = float(np.clip(py, 1.0, float(h - 2)))
        kps_cp: List[Tuple[float, float, int]] = [
            (cx_cp, cy_cp, 2),
            (0.0, 0.0, 0),
            (0.0, 0.0, 0),
            (0.0, 0.0, 0),
        ]
        new_cp_objs.append((CAP_PLUS_CLASS_ID, cx_cp, cy_cp, box_w, box_h, kps_cp))
        stats["cap_plus_added"] += 1

    # Also protect zones around any pre-existing class 22 `cap_plus` boxes
    for cid, ocx, ocy, obw, obh, _ in objs:
        if cid == CAP_PLUS_CLASS_ID:
            eff_r = max(16.0, 0.85 * max(obw, obh))
            plus_zones.append((ocx, ocy, eff_r * eff_r))

    filtered_objs: List[YoloObj] = []
    for obj in objs:
        cid, ocx, ocy = obj[0], obj[1], obj[2]
        if cid in (JUNCTION_CLASS_ID, CROSSING_CLASS_ID) and plus_zones:
            if any((ocx - px) ** 2 + (ocy - py) ** 2 <= r2 for px, py, r2 in plus_zones):
                stats["false_jc_removed"] += 1
                continue
        filtered_objs.append(obj)

    filtered_objs.extend(new_cp_objs)
    return filtered_objs, stats


# ---------------------------------------------------------------------------
# Native 23-Class Rare-Class Vintage Synthetic Tile Generator
# ---------------------------------------------------------------------------

def _render_varres_23cls(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> PlacedSymbol:
    """
    Render an authentic vintage variable resistor / potentiometer (`varres`, class 20):
      - `wiper_pot`        (42%): zigzag resistor + perpendicular wiper arrow pointing to center (`W`).
      - `toshiba_bold_pot` (16%): zigzag + bold solid triangular wiper head (`R437/R441` style, `W`).
      - `pioneer_bar_pot`  (16%): half solid-bar slider + zigzag + perpendicular wiper (`VR2A` style, `W`).
      - `diag_arrow`       (26%): zigzag crossed diagonally by arrow or trimmer T-bar (`VR1`/`VR701` style).
    """
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    variant = rng.choices(
        ["wiper_pot", "toshiba_bold_pot", "pioneer_bar_pot", "diag_arrow"],
        weights=[0.42, 0.16, 0.16, 0.26],
    )[0]
    n_peaks = rng.choice([5, 6, 6, 7])
    L = rng.uniform(46.0, 74.0)
    amp = rng.uniform(8.5, 13.0)
    t = max(2, stroke + rng.choice([0, 1]))
    hl = L * 0.5
    stub = 4.5

    if variant == "pioneer_bar_pot":
        # Pioneer loudness/tone pot: solid filled bar on one half + zigzag on the other
        bar_len = L * rng.uniform(0.36, 0.48)
        bar_h = amp * rng.uniform(0.62, 0.82)
        ld.line(-hl - stub, 0.0, -hl, 0.0, thickness=t)
        ld.rect(-hl, -bar_h, -hl + bar_len, bar_h, thickness=0, fill=ink)
        zig_start = -hl + bar_len
        zig_len = L - bar_len
        n_z = rng.choice([3, 4])
        pts = [(zig_start, 0.0)]
        step_z = zig_len / (n_z * 2.0)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        for i in range(n_z):
            pts.append((zig_start + step_z * (2 * i + 1), sign * amp))
            sign = -sign
        pts.extend([(hl, 0.0), (hl + stub, 0.0)])
        ld.polyline(pts, thickness=t)
    else:
        pts = [(-hl - stub, 0.0), (-hl, 0.0)]
        step = L / (n_peaks * 2.0)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        for i in range(n_peaks):
            px = -hl + step * (2 * i + 1)
            pts.append((px, sign * amp))
            sign = -sign
        pts.append((hl, 0.0))
        pts.append((hl + stub, 0.0))
        ld.polyline(pts, thickness=t)

    p0 = ld.pt(-hl - stub, 0.0)
    p1 = ld.pt(hl + stub, 0.0)
    d0 = ld.vec(-1.0, 0.0)
    d1 = ld.vec(1.0, 0.0)

    if variant in ("wiper_pot", "toshiba_bold_pot", "pioneer_bar_pot"):
        side = rng.choice([-1.0, 1.0])
        wx_loc = (-hl + L * 0.42) if variant == "pioneer_bar_pot" else 0.0
        wy_tip = side * (amp + 1.2)
        wy_out = side * (amp + rng.uniform(17.0, 28.0))
        ld.line(wx_loc, wy_out, wx_loc, wy_tip, thickness=max(2, stroke))
        if variant == "toshiba_bold_pot":
            # Bold solid Toshiba-style triangular wiper arrowhead touching the tooth
            ld.arrow_head(wx_loc, wy_tip, wx_loc, wy_out, length=15.0, width=11.0)
        else:
            ld.arrow_head(wx_loc, wy_tip, wx_loc, wy_out, length=9.5, width=7.5)
        by_lo = min(-amp - 4.0, wy_out - 3.0)
        by_hi = max(amp + 4.0, wy_out + 3.0)
        bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2.0, by_lo, hl + stub + 2.0, by_hi)
        p_w = ld.pt(wx_loc, wy_out)
        d_w = ld.vec(0.0, side)
        # Keypoints order matches CLASS_PIN_NAMES["varres"] = ("p0", "p1", "W")
        return PlacedSymbol("varres", bx1, by1, bx2, by2, [p0, p1, p_w], [d0, d1, d_w], label_hint="pot", orient=orient)
    else:
        s = rng.choice([-1.0, 1.0])
        ax1, ay1 = -hl * 0.65, s * (amp + rng.uniform(11.0, 16.0))
        ax2, ay2 = hl * 0.65, -s * (amp + rng.uniform(12.0, 17.0))
        ld.line(ax1, ay1, ax2, ay2, thickness=max(2, stroke))
        if rng.random() < 0.76:
            ld.arrow_head(ax2, ay2, ax1, ay1, length=9.5, width=7.5)
        else:
            dx, dy = ax2 - ax1, ay2 - ay1
            d = math.hypot(dx, dy) or 1.0
            px, py = -dy / d * 6.5, dx / d * 6.5
            ld.line(ax2 - px, ay2 - py, ax2 + px, ay2 + py, thickness=max(2, stroke))
        by_ext = max(abs(ay1), abs(ay2)) + 3.0
        bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 3.0, -by_ext, hl + stub + 3.0, by_ext)
        return PlacedSymbol("varres", bx1, by1, bx2, by2, [p0, p1], [d0, d1], label_hint="varres", orient=orient)


def _render_plain_res_contrast(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> PlacedSymbol:
    """Strictly plain zigzag/IEC resistor (ZERO wiper/arrow) for sharp `res` vs `varres` contrast."""
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    L = rng.uniform(44.0, 68.0)
    hl = L * 0.5
    stub = 4.5
    t = max(2, stroke)
    if rng.random() < 0.18:
        hh = rng.uniform(7.0, 10.0)
        ld.rect(-hl, -hh, hl, hh, thickness=t, fill=(255, 255, 255))
        ld.line(-hl - stub, 0.0, -hl, 0.0, thickness=t)
        ld.line(hl, 0.0, hl + stub, 0.0, thickness=t)
        amp = hh
    else:
        n_peaks = rng.choice([5, 6, 6, 7])
        amp = rng.uniform(8.0, 12.5)
        pts = [(-hl - stub, 0.0), (-hl, 0.0)]
        step = L / (n_peaks * 2.0)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        for i in range(n_peaks):
            pts.append((-hl + step * (2 * i + 1), sign * amp))
            sign = -sign
        pts.extend([(hl, 0.0), (hl + stub, 0.0)])
        ld.polyline(pts, thickness=t)
    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2.0, -amp - 3.5, hl + stub + 2.0, amp + 3.5)
    p0, p1 = ld.pt(-hl - stub, 0.0), ld.pt(hl + stub, 0.0)
    d0, d1 = ld.vec(-1.0, 0.0), ld.vec(1.0, 0.0)
    return PlacedSymbol("res", bx1, by1, bx2, by2, [p0, p1], [d0, d1], orient=orient)


def _render_plain_cap_contrast(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> PlacedSymbol:
    """Strictly plain non-variable parallel-plate cap (ZERO arrow) for sharp `cap` vs `varcap` contrast."""
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    plate_h = rng.uniform(22.0, 35.0)
    hh = plate_h * 0.5
    gap = rng.uniform(6.5, 11.5)
    hg = gap * 0.5
    bar_w = rng.uniform(2.5, 6.5)
    stub = 5.0
    ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
    ld.rect(hg, -hh, hg + bar_w, hh, thickness=0, fill=ink)
    ld.line(-hg - bar_w - stub, 0.0, -hg - bar_w, 0.0, thickness=stroke)
    ld.line(hg + bar_w, 0.0, hg + bar_w + stub, 0.0, thickness=stroke)
    bx1, by1, bx2, by2 = ld.box_from_local(-hg - bar_w - stub - 2.0, -hh - 4.0, hg + bar_w + stub + 2.0, hh + 4.0)
    p0, p1 = ld.pt(-hg - bar_w - stub, 0.0), ld.pt(hg + bar_w + stub, 0.0)
    d0, d1 = ld.vec(-1.0, 0.0), ld.vec(1.0, 0.0)
    return PlacedSymbol("cap", bx1, by1, bx2, by2, [p0, p1], [d0, d1], orient=orient)


def _render_varcap_23cls(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> PlacedSymbol:
    """
    Render an authentic vintage variable or trimmer capacitor (`varcap`, class 21):
      - `var_arrow` (55%): diagonal tuning arrow crossing both parallel plates & gap (`VC1`).
      - `var_tbar`  (45%): diagonal shaft with flat perpendicular T-bar trimmer tip (`TC1`).
    """
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    variant = "var_arrow" if rng.random() < 0.55 else "var_tbar"

    plate_h = rng.uniform(22.0, 36.0)
    hh = plate_h * 0.5
    gap = rng.uniform(7.5, 13.0)
    hg = gap * 0.5
    bar_w = rng.uniform(4.2, 8.0) if rng.random() < 0.72 else rng.uniform(2.2, 3.8)
    stub = 5.0

    ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
    ld.rect(hg, -hh, hg + bar_w, hh, thickness=0, fill=ink)
    ld.line(-hg - bar_w - stub, 0.0, -hg - bar_w, 0.0, thickness=stroke)
    ld.line(hg + bar_w, 0.0, hg + bar_w + stub, 0.0, thickness=stroke)

    s = rng.choice([-1.0, 1.0])
    ax1, ay1 = -hg - bar_w - rng.uniform(7.5, 11.5), s * (hh + rng.uniform(7.5, 11.5))
    ax2, ay2 = hg + bar_w + rng.uniform(9.0, 13.0), -s * (hh + rng.uniform(9.0, 13.0))
    ld.line(ax1, ay1, ax2, ay2, thickness=max(2, stroke))
    if variant == "var_arrow":
        ld.arrow_head(ax2, ay2, ax1, ay1, length=10.0, width=7.5)
    else:
        dx, dy = ax2 - ax1, ay2 - ay1
        d = math.hypot(dx, dy) or 1.0
        px, py = -dy / d * 6.5, dx / d * 6.5
        ld.line(ax2 - px, ay2 - py, ax2 + px, ay2 + py, thickness=max(2, stroke))

    bx1, by1, bx2, by2 = ld.box_from_local(
        -hg - bar_w - stub - 6.0,
        -hh - 14.0,
        hg + bar_w + stub + 6.0,
        hh + 14.0,
    )
    p0 = ld.pt(-hg - bar_w - stub, 0.0)
    p1 = ld.pt(hg + bar_w + stub, 0.0)
    d0 = ld.vec(-1.0, 0.0)
    d1 = ld.vec(1.0, 0.0)
    return PlacedSymbol("varcap", bx1, by1, bx2, by2, [p0, p1], [d0, d1], label_hint=variant, orient=orient)


def _render_polcap_with_cap_plus(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> Tuple[PlacedSymbol, Optional[Annotation], Optional[Tuple[float, float, float]]]:
    """
    Render a polarized electrolytic capacitor (`polcap`, class 2) WITH a crisp
    flanking `+` polarity mark explicitly annotated as class 22 (`cap_plus`)!
    Returns `(polcap_sym, cap_plus_annotation, exclusion_disc_for_plus)`.
    """
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    variant = rng.choices(
        ["pioneer_compact", "pioneer_hatch", "hollow_solid", "curved"],
        weights=[0.44, 0.24, 0.16, 0.16],
    )[0]
    stub = 5.5

    if variant == "pioneer_compact":
        plate_h = rng.uniform(22.0, 34.0)
        hh = plate_h * 0.5
        gap = rng.uniform(3.2, 6.0)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.5)
        neg_w = rng.uniform(4.8, 7.2)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 3])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1.0, ty - 3.5, -hg - 1.0, ty + 3.5, thickness=max(2, stroke))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0.0, -hg - pos_w, 0.0, thickness=stroke)
        ld.line(hg + neg_w, 0.0, hg + neg_w + stub, 0.0, thickness=stroke)
        pos_outer = -hg - pos_w
        neg_outer = hg + neg_w
    elif variant == "pioneer_hatch":
        plate_h = rng.uniform(24.0, 36.0)
        hh = plate_h * 0.5
        gap = rng.uniform(6.0, 10.5)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.5)
        neg_w = rng.uniform(5.0, 7.5)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 4])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1.0, ty - 3.5, -hg - 1.0, ty + 3.5, thickness=max(2, stroke - 1))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0.0, -hg - pos_w, 0.0, thickness=stroke)
        ld.line(hg + neg_w, 0.0, hg + neg_w + stub, 0.0, thickness=stroke)
        pos_outer = -hg - pos_w
        neg_outer = hg + neg_w
    elif variant == "hollow_solid":
        plate_h = rng.uniform(24.0, 36.0)
        hh = plate_h * 0.5
        gap = rng.uniform(6.5, 11.0)
        hg = gap * 0.5
        pos_w = rng.uniform(5.5, 8.5)
        neg_w = rng.uniform(5.0, 8.0)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0.0, -hg - pos_w, 0.0, thickness=stroke)
        ld.line(hg + neg_w, 0.0, hg + neg_w + stub, 0.0, thickness=stroke)
        pos_outer = -hg - pos_w
        neg_outer = hg + neg_w
    else:
        plate_h = rng.uniform(24.0, 36.0)
        hh = plate_h * 0.5
        gap = rng.uniform(7.0, 11.0)
        hg = gap * 0.5
        bar_w = rng.uniform(2.5, 5.0)
        ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
        arc_pts = [
            (hg + 5.5 * (u * u), u * hh)
            for u in (-1.0 + 2.0 * k / 12.0 for k in range(13))
        ]
        ld.polyline(arc_pts, thickness=max(2, stroke + 1))
        ld.line(-hg - bar_w - stub, 0.0, -hg - bar_w, 0.0, thickness=stroke)
        ld.line(hg, 0.0, hg + 5.5 + stub, 0.0, thickness=stroke)
        pos_outer = -hg - bar_w
        neg_outer = hg + 5.5

    p_pos = ld.pt(pos_outer - stub, 0.0)
    p_neg = ld.pt(neg_outer + stub, 0.0)
    d_pos = ld.vec(-1.0, 0.0)
    d_neg = ld.vec(1.0, 0.0)
    bx1, by1, bx2, by2 = ld.box_from_local(pos_outer - stub - 3.0, -hh - 5.0, neg_outer + stub + 3.0, hh + 5.0)
    sym = PlacedSymbol("polcap", bx1, by1, bx2, by2, [p_pos, p_neg], [d_pos, d_neg], orient=orient)

    # Always draw crisp '+' mark flanking positive plate (94% prob) and emit exact class 22 Annotation!
    cp_ann: Optional[Annotation] = None
    cp_excl: Optional[Tuple[float, float, float]] = None
    if rng.random() < 0.94:
        plus_side = rng.choice([-1.0, 1.0])
        arm = rng.uniform(4.2, 6.2)
        p_lx = pos_outer - rng.uniform(5.8, 10.5)
        p_ly = plus_side * (hh * rng.uniform(0.58, 0.92))
        ld.plus_sign(p_lx, p_ly, arm=arm, thickness=max(2, stroke))
        gx, gy = ld.pt(p_lx, p_ly)
        hs = max(7.0, arm + 2.5)
        cp_ann = Annotation(
            class_id=CAP_PLUS_CLASS_ID,
            x1=gx - hs,
            y1=gy - hs,
            x2=gx + hs,
            y2=gy + hs,
            keypoints=[(gx, gy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        )
        cp_excl = (gx, gy, hs + 6.0)

    return sym, cp_ann, cp_excl


def generate_rare_vintage_23cls_scene(seed: int) -> Tuple[np.ndarray, List[Annotation]]:
    """
    Generate a single realistic vintage schematic tile rich in rare & new 23-class
    symbols (`varres`, `varcap`, `polcap`+`cap_plus`, `zener`, `opamp`, `ic`, `diode`,
    `transformer`) with authentic Pioneer/Yamaha/Toshiba scan degradations:
      - Halftone stipple bands
      - Dotted/dash-dot PCB enclosure borders & terminal posts
      - Red DC voltage callouts (`[30V]`, `[-1.25V]`) & translucent colored rails
      - Orthogonal wire routing with true junctions & non-connecting crossings
      - Scan blur, stroke erosion/dilation, paper noise, JPEG compression
    """
    rng = random.Random(seed)
    archetype = rng.choices(
        ["pioneer", "yamaha", "partial_board", "classic_gif"],
        weights=[0.38, 0.24, 0.24, 0.14],
    )[0]

    W = rng.choice([768, 832, 896, 960])
    H = rng.choice([640, 704, 768, 832])
    if archetype == "pioneer":
        bg_val = rng.randint(240, 255)
        bg = (bg_val, bg_val, bg_val)
        ink_v = rng.randint(10, 42)
        ink = (ink_v, ink_v, ink_v)
        base_stroke = rng.choice([2, 2, 3])
    elif archetype == "yamaha":
        bg = (rng.randint(236, 250), rng.randint(240, 252), rng.randint(242, 255))
        ink_v = rng.randint(15, 45)
        ink = (ink_v, ink_v, ink_v)
        base_stroke = rng.choice([2, 2, 3])
    elif archetype == "partial_board":
        bg = (rng.randint(244, 255), rng.randint(244, 255), rng.randint(240, 255))
        ink_v = rng.randint(12, 38)
        ink = (ink_v, ink_v, ink_v)
        base_stroke = rng.choice([2, 3])
    else:
        bg = (255, 255, 255)
        ink = (15, 15, 15)
        base_stroke = 2

    img = np.full((H, W, 3), bg, dtype=np.uint8)

    # Layer 0: Pioneer halftone stipple bands underneath symbols
    if archetype in ("pioneer", "partial_board") and rng.random() < 0.65:
        draw_halftone_stipple_bands(img, rng)

    symbols: List[PlacedSymbol] = []
    extra_anns: List[Annotation] = []
    exclusion_discs: List[Tuple[float, float, float]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _is_free(x0: float, y0: float, x1: float, y1: float, pad: float = 16.0) -> bool:
        if x0 < 28 or y0 < 28 or x1 > W - 28 or y1 > H - 28:
            return False
        for ox0, oy0, ox1, oy1 in occupied:
            if not (x1 + pad < ox0 or x0 - pad > ox1 or y1 + pad < oy0 or y0 - pad > oy1):
                return False
        return True

    def _register_sym(sym: PlacedSymbol, pad_occ: float = 10.0) -> None:
        symbols.append(sym)
        occupied.append((sym.x1 - pad_occ, sym.y1 - pad_occ, sym.x2 + pad_occ, sym.y2 + pad_occ))

    # Build a balanced target mix: crisp rare & new-23 symbols alongside abundant plain res/cap
    # contrast negatives (prevents varres/varcap prior inflation that caused FPs in v6.2!)
    target_plan: List[str] = []
    target_plan.extend(["varres"] * rng.choices([1, 2], weights=[0.55, 0.45])[0])
    target_plan.extend(["varcap"] * rng.choices([1, 2], weights=[0.65, 0.35])[0])
    target_plan.extend(["polcap_plus"] * rng.randint(3, 4))
    # Guarantee strong pnp, transformer, diode, zener, opamp, ic representation
    target_plan.append("pnp")
    if rng.random() < 0.65:
        target_plan.append("transformer")
    rare_pick = rng.sample(["zener", "opamp", "ic", "diode", "transformer", "pnp"], k=rng.randint(2, 3))
    target_plan.extend(rare_pick)
    # Abundant guaranteed-plain res & cap right alongside varres/varcap for sharp decision boundary
    target_plan.extend(["plain_res"] * rng.randint(3, 5))
    target_plan.extend(["plain_cap"] * rng.randint(2, 4))
    context_pool = ["plain_res", "plain_cap", "npn", "pnp", "gnd", "gnd", "diode", "ind"]
    target_plan.extend(rng.choices(context_pool, k=rng.randint(3, 4)))
    rng.shuffle(target_plan)

    # Place larger symbols (ic, transformer, opamp) first so they get clean open space
    large_first = [c for c in target_plan if c in ("ic", "transformer", "opamp")]
    rest = [c for c in target_plan if c not in ("ic", "transformer", "opamp")]
    ordered_plan = large_first + rest

    for ctype in ordered_plan:
        est_w, est_h = (150, 110) if ctype == "ic" else ((105, 95) if ctype in ("transformer", "opamp") else (76, 76))
        placed_pt: Optional[Tuple[float, float]] = None
        for _ in range(36):
            cx = rng.uniform(55.0 + est_w * 0.5, W - 55.0 - est_w * 0.5)
            cy = rng.uniform(55.0 + est_h * 0.5, H - 55.0 - est_h * 0.5)
            if _is_free(cx - est_w * 0.5, cy - est_h * 0.5, cx + est_w * 0.5, cy + est_h * 0.5, pad=14.0):
                placed_pt = (cx, cy)
                break
        if placed_pt is None:
            continue
        cx, cy = placed_pt
        orient = rng.choice(["V", "H"])

        if ctype == "varres":
            sym = _render_varres_23cls(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym, pad_occ=8.0)
        elif ctype == "varcap":
            sym = _render_varcap_23cls(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym, pad_occ=8.0)
        elif ctype == "polcap_plus":
            sym, cp_ann, cp_excl = _render_polcap_with_cap_plus(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym, pad_occ=10.0)
            if cp_ann is not None:
                extra_anns.append(cp_ann)
                occupied.append((cp_ann.x1 - 3, cp_ann.y1 - 3, cp_ann.x2 + 3, cp_ann.y2 + 3))
            if cp_excl is not None:
                exclusion_discs.append(cp_excl)
        elif ctype == "plain_res":
            sym = _render_plain_res_contrast(img, cx, cy, orient, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "plain_cap":
            sym = _render_plain_cap_contrast(img, cx, cy, orient, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "res":
            sym = render_res(img, cx, cy, orient, "classic_gif", base_stroke, ink, rng)
            if sym.extra_pins:
                sym.comp_type = "varres"
                sym.pins = list(sym.pins) + [(ep[0], ep[1]) for ep in sym.extra_pins[:1]]
                sym.pin_dirs = list(sym.pin_dirs) + [ep[2] for ep in sym.extra_pins[:1]]
            _register_sym(sym)
        elif ctype == "cap":
            sym = render_cap(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            if sym.label_hint == "varcap":
                sym.comp_type = "varcap"
            _register_sym(sym)
        elif ctype == "diode":
            sym = render_diode_or_zener(img, cx, cy, orient, False, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "zener":
            sym = render_diode_or_zener(img, cx, cy, orient, True, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "opamp":
            sym = render_opamp(img, cx, cy, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "ic":
            sym = render_ic(img, cx, cy, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "transformer":
            sym = render_transformer(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "ind":
            sym = render_ind(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype in ("npn", "pnp"):
            sym = render_bjt(img, cx, cy, ctype == "pnp", archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "gnd":
            sym = render_gnd(img, cx, cy, archetype, base_stroke, ink, rng)
            _register_sym(sym)
        elif ctype == "voltage":
            sym = render_voltage(img, cx, cy, orient, archetype, base_stroke, ink, rng)
            _register_sym(sym)

    # Route realistic orthogonal supply rails + symbol-to-symbol wires
    wires: List[WireSeg] = []
    rail_y_top = rng.randint(24, 48)
    rail_y_bot = H - rng.randint(24, 48)
    if rng.random() < 0.85:
        wires.append(WireSeg(28.0, float(rail_y_top), float(W - 28), float(rail_y_top), base_stroke, ink))
    if rng.random() < 0.85:
        wires.append(WireSeg(28.0, float(rail_y_bot), float(W - 28), float(rail_y_bot), base_stroke, ink))

    # Connect pins between nearby symbols using orthogonal L/Z routing
    all_pins: List[Tuple[float, float, Tuple[float, float], int]] = []
    for s_idx, sym in enumerate(symbols):
        for p, d in zip(sym.pins, sym.pin_dirs):
            all_pins.append((p[0], p[1], d, s_idx))

    # Helper to prevent orthogonal L-wires from piercing through another symbol's body
    # (avoids making a plain resistor look like it has a center wiper/cross wire!)
    def _seg_hits_other_sym(x1: float, y1: float, x2: float, y2: float, ignore_idxs: Set[int]) -> bool:
        lo_x, hi_x = min(x1, x2), max(x1, x2)
        lo_y, hi_y = min(y1, y2), max(y1, y2)
        for s_i, sym in enumerate(symbols):
            if s_i in ignore_idxs:
                continue
            if not (hi_x < sym.x1 + 3.0 or lo_x > sym.x2 - 3.0 or hi_y < sym.y1 + 3.0 or lo_y > sym.y2 - 3.0):
                return True
        return False

    if len(all_pins) >= 2:
        rng.shuffle(all_pins)
        used = set()
        for i, (px1, py1, d1, si1) in enumerate(all_pins):
            if i in used:
                continue
            # Find closest pin on a different symbol
            best_j = -1
            best_d = 380.0
            for j, (px2, py2, d2, si2) in enumerate(all_pins):
                if j == i or j in used or si2 == si1:
                    continue
                dist = math.hypot(px2 - px1, py2 - py1)
                if 24.0 <= dist < best_d:
                    best_d = dist
                    best_j = j
            if best_j >= 0:
                px2, py2, d2, si2 = all_pins[best_j]
                st = 12.0
                sx1, sy1 = px1 + d1[0] * st, py1 + d1[1] * st
                sx2, sy2 = px2 + d2[0] * st, py2 + d2[1] * st
                ign = {si1, si2}
                opt_a_ok = not (_seg_hits_other_sym(sx1, sy1, sx2, sy1, ign) or _seg_hits_other_sym(sx2, sy1, sx2, sy2, ign))
                opt_b_ok = not (_seg_hits_other_sym(sx1, sy1, sx1, sy2, ign) or _seg_hits_other_sym(sx1, sy2, sx2, sy2, ign))
                if opt_a_ok or opt_b_ok:
                    wires.append(WireSeg(px1, py1, sx1, sy1, base_stroke, ink))
                    wires.append(WireSeg(px2, py2, sx2, sy2, base_stroke, ink))
                    use_a = opt_a_ok if (opt_a_ok != opt_b_ok) else (rng.random() < 0.5)
                    if use_a:
                        wires.append(WireSeg(sx1, sy1, sx2, sy1, base_stroke, ink))
                        wires.append(WireSeg(sx2, sy1, sx2, sy2, base_stroke, ink))
                    else:
                        wires.append(WireSeg(sx1, sy1, sx1, sy2, base_stroke, ink))
                        wires.append(WireSeg(sx1, sy2, sx2, sy2, base_stroke, ink))
                    used.add(i)
                    used.add(best_j)
                else:
                    stub_l = rng.uniform(14.0, 28.0)
                    ex = float(np.clip(px1 + d1[0] * stub_l, 16.0, float(W - 16)))
                    ey = float(np.clip(py1 + d1[1] * stub_l, 16.0, float(H - 16)))
                    wires.append(WireSeg(px1, py1, ex, ey, base_stroke, ink))
            else:
                stub_l = rng.uniform(14.0, 34.0)
                ex = float(np.clip(px1 + d1[0] * stub_l, 16.0, float(W - 16)))
                ey = float(np.clip(py1 + d1[1] * stub_l, 16.0, float(H - 16)))
                wires.append(WireSeg(px1, py1, ex, ey, base_stroke, ink))

    # Draw wires (plus occasional Yamaha translucent colored signal-rail highlight)
    for wseg in wires:
        cv2.line(
            img,
            (int(round(wseg.x1)), int(round(wseg.y1))),
            (int(round(wseg.x2)), int(round(wseg.y2))),
            wseg.color,
            wseg.thickness,
            cv2.LINE_AA,
        )
    if archetype == "yamaha" and wires and rng.random() < 0.70:
        overlay = img.copy()
        rail_col = rng.choice([(185, 235, 185), (235, 200, 170), (175, 225, 245)])
        for wseg in rng.sample(wires, k=min(len(wires), rng.randint(2, 5))):
            cv2.line(
                overlay,
                (int(round(wseg.x1)), int(round(wseg.y1))),
                (int(round(wseg.x2)), int(round(wseg.y2))),
                rail_col,
                max(6, wseg.thickness + 5),
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, dst=img)

    # Layer 3: Dotted/dash-dot PCB borders, Toshiba red voltage boxes, hard-negative distractors!
    # Call BEFORE resolve_intersections so hollow border terminal circles are excluded from junctions.
    border_excl = draw_pcb_border_and_distractors(img, wires, occupied, archetype, ink, rng)
    exclusion_discs.extend(border_excl)

    # Resolve wire junctions & crossings (strictly avoiding cap_plus & border terminal exclusion discs!)
    jc_anns = resolve_intersections(
        img,
        wires,
        symbols,
        exclusion_discs,
        archetype,
        ink,
        rng,
        forced_crossing_prob=0.58,
    )

    # Add realistic domain RefDes + values next to components
    for sym in symbols:
        if sym.comp_type == "varres":
            lbl = f"{rng.choice(['VR', 'RV'])}{rng.randint(1, 709)} {rng.choice(['10K', '47K', '100K', '4.7K', '2.2K'])}"
        elif sym.comp_type == "varcap":
            lbl = f"{rng.choice(['VC', 'TC'])}{rng.randint(1, 25)} {rng.choice(['20P', '30P', '50P'])}"
        elif sym.comp_type == "polcap":
            lbl = f"C{rng.randint(1, 299)} {rng.choice(['47/25', '10/16', '100/35', '4.7/50', '1/25'])}"
        elif sym.comp_type == "zener":
            lbl = rng.choice(["WZ-140", "ZD1", "02Z15A", "D12", "RD6.2E"])
        elif sym.comp_type == "opamp":
            lbl = rng.choice(["TA7136P", "RC4558", "IC1", "uPC4558"])
        elif sym.comp_type == "ic":
            lbl = rng.choice(["HA1137", "HA1138", "HA11211", "LA1235", "IC102"])
        elif sym.comp_type == "transformer":
            lbl = rng.choice(["T1", "T2", "T104", "T302"])
        elif sym.comp_type == "diode":
            lbl = rng.choice(["1S2473", "D902", "D1", "1N4148"])
        elif sym.comp_type == "res":
            lbl = f"R{rng.randint(1, 799)} {rng.choice(['4.7K', '10K', '22K', '390', '100K'])}"
        elif sym.comp_type == "cap":
            lbl = f"C{rng.randint(1, 799)} {rng.choice(['0.01', '47P', '100P', '0.047'])}"
        else:
            lbl = ""
        if lbl and rng.random() < 0.72:
            tx = int(sym.x2 + 6) if sym.x2 + 55 < W else int(max(12, sym.x1 - 48))
            ty = int(0.5 * (sym.y1 + sym.y2))
            draw_text_pil_or_cv(img, lbl, tx, ty, size=rng.randint(12, 16), bold=False, ink=ink, rng=rng, center=False)

    # Extra explicit Toshiba-style red voltage callouts on non-partial_board scenes too
    if rng.random() < 0.45:
        red_ink = (40, 40, 225)
        for _ in range(rng.randint(1, 3)):
            vx = rng.randint(55, W - 55)
            vy = rng.randint(40, H - 40)
            if _is_free(vx - 26, vy - 13, vx + 26, vy + 13, pad=4.0):
                vtxt = rng.choice(["+13.5V", "29.5V", "-30V", "0.6V", "5.2V", "+24V"])
                cv2.rectangle(img, (vx - 24, vy - 10), (vx + 24, vy + 10), (255, 255, 255), -1)
                cv2.rectangle(img, (vx - 24, vy - 10), (vx + 24, vy + 10), red_ink, 2, cv2.LINE_AA)
                draw_text_pil_or_cv(img, vtxt, vx, vy, size=12, bold=True, ink=red_ink, rng=rng, center=True)
                occupied.append((vx - 26, vy - 12, vx + 26, vy + 12))

    # Build final 23-class YOLO-pose annotations before scan/geometric augmentations
    sym_anns: List[Annotation] = []
    for sym in symbols:
        cid = CLASS_TO_ID[sym.comp_type]
        kps: List[Tuple[float, float, int]] = []
        for idx_k in range(NUM_KEYPOINTS):
            if idx_k < len(sym.pins):
                px_k, py_k = sym.pins[idx_k]
                kps.append((float(px_k), float(py_k), 2))
            else:
                kps.append((0.0, 0.0, 0))
        sym_anns.append(Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps))

    all_anns: List[Annotation] = sym_anns + extra_anns + jc_anns

    # Realistic scan degradation & exact geometric transforms (blur, halftone noise, skew, JPEG)
    img, all_anns = apply_scan_augmentations(img, all_anns, archetype, rng)
    return img, all_anns


def _worker_rare_synth(task: Tuple[int, str, str]) -> List[int]:
    seed, img_path, lbl_path = task
    img, anns = generate_rare_vintage_23cls_scene(seed)
    h, w = img.shape[:2]
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    lines = format_yolo_pose_lines(anns, w, h)
    Path(lbl_path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return [a.class_id for a in anns]


def _worker_extra_archetype_23cls(task: Tuple[int, str, str, str]) -> Tuple[List[int], Dict[str, int]]:
    """Generate a v5-style multi-archetype replay tile (partial_board/yamaha/pioneer/classic_gif) enriched to 23-class."""
    seed, img_path, lbl_path, archetype = task
    img, anns = generate_scene(seed, archetype=archetype)
    h, w = img.shape[:2]
    raw_objs: List[YoloObj] = [
        (
            int(a.class_id),
            0.5 * (float(a.x1) + float(a.x2)),
            0.5 * (float(a.y1) + float(a.y2)),
            max(2.0, float(a.x2) - float(a.x1)),
            max(2.0, float(a.y2) - float(a.y1)),
            list(a.keypoints),
        )
        for a in anns
    ]
    enriched, stats = enrich_tile_labels_23cls(img, raw_objs, allow_variable_upgrade=True)
    cnt: Counter[int] = Counter()
    lines = _format_objs_yolo(enriched, 0.0, 0.0, w, h, cnt)
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    cids: List[int] = []
    for k, v in cnt.items():
        cids.extend([k] * v)
    return cids, stats


def _worker_enrich_base_tile(task: Tuple[str, str, str, str]) -> Tuple[List[int], Dict[str, int]]:
    src_img_s, src_lbl_s, dst_img_s, dst_lbl_s = task
    bgr = cv2.imread(src_img_s, cv2.IMREAD_COLOR)
    if bgr is None:
        return [], {}
    bh, bw = bgr.shape[:2]
    raw_objs = _parse_label_file(Path(src_lbl_s), bw, bh)
    # Gemini DIP IC synthetic tiles have zero pots/varcaps; skipping variable promotion avoids
    # false `varres` labels on T-junction resistors & inline signal arrows!
    is_gem_ic = "gem_ic" in Path(src_img_s).stem
    enriched, stats = enrich_tile_labels_23cls(
        bgr,
        raw_objs,
        allow_variable_upgrade=(not is_gem_ic),
    )
    cnt: Counter[int] = Counter()
    lines = _format_objs_yolo(enriched, 0.0, 0.0, bw, bh, cnt)
    dst_img = Path(dst_img_s)
    if dst_img.exists():
        dst_img.unlink()
    try:
        os.link(src_img_s, dst_img_s)
    except OSError:
        shutil.copy2(src_img_s, dst_img_s)
    Path(dst_lbl_s).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    cids: List[int] = []
    for k, v in cnt.items():
        cids.extend([k] * v)
    return cids, stats


# ---------------------------------------------------------------------------
# Vintage Hard-Negative Synthetic Generator (Empty-Label Background Tiles)
# ---------------------------------------------------------------------------

def _draw_3d_to92_package(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Draw a 3D vintage TO-92 / TO-126 / TO-220 transistor package outline with 3 parallel legs."""
    r = int(round(26 * scale))
    h_body = int(round(34 * scale))
    t = max(2, int(round(2.2 * scale)))
    kind = rng.choice(["to92", "to220", "to92_flat"])
    if kind == "to220":
        bw = int(round(44 * scale))
        bh = int(round(36 * scale))
        tab_h = int(round(22 * scale))
        cv2.rectangle(img, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), ink, t, cv2.LINE_AA)
        cv2.rectangle(img, (cx - bw // 2, cy - bh // 2 - tab_h), (cx + bw // 2, cy - bh // 2), ink, t, cv2.LINE_AA)
        cv2.circle(img, (cx, cy - bh // 2 - tab_h // 2), max(4, int(round(7 * scale))), ink, t, cv2.LINE_AA)
        leg_y0 = cy + bh // 2
    else:
        # 3D semi-cylinder TO-92 outline
        cv2.ellipse(img, (cx, cy - h_body // 2), (r, max(6, r // 2)), 0, 180, 360, ink, t, cv2.LINE_AA)
        cv2.line(img, (cx - r, cy - h_body // 2), (cx - r, cy + h_body // 2), ink, t, cv2.LINE_AA)
        cv2.line(img, (cx + r, cy - h_body // 2), (cx + r, cy + h_body // 2), ink, t, cv2.LINE_AA)
        cv2.line(img, (cx - r, cy + h_body // 2), (cx + r, cy + h_body // 2), ink, t, cv2.LINE_AA)
        if kind == "to92":
            cv2.line(img, (cx - r, cy - h_body // 2), (cx + r, cy - h_body // 2), ink, max(1, t - 1), cv2.LINE_AA)
        leg_y0 = cy + h_body // 2
    leg_len = int(round(44 * scale))
    dx = int(round(13 * scale))
    pin_lbls = rng.choice([("E", "C", "B"), ("B", "C", "E"), ("G", "D", "S")])
    for idx_l, off in enumerate((-dx, 0, dx)):
        cv2.line(img, (cx + off, leg_y0), (cx + off, leg_y0 + leg_len), ink, t, cv2.LINE_AA)
        draw_text_pil_or_cv(img, pin_lbls[idx_l], cx + off, leg_y0 + leg_len + int(12 * scale), size=max(11, int(13 * scale)), bold=False, ink=ink, rng=rng, center=True)
    part = rng.choice(["2SC1815", "2SA1015", "2SC941", "2SC1923", "2SD734", "2SB649", "2SA667", "2SK30A"])
    draw_text_pil_or_cv(img, part, cx + r + int(24 * scale), cy, size=max(12, int(15 * scale)), bold=False, ink=ink, rng=rng, center=False)


def _draw_3d_dip_package(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Draw a 3D isometric DIP-8/14/16/18 IC package drawing with pin numbers (Toshiba/Yamaha style)."""
    t = max(2, int(round(2.2 * scale)))
    n_side = rng.choice([4, 7, 8, 9])
    ux, uy = int(round(16 * scale)), int(round(7 * scale))
    vx, vy = int(round(-44 * scale)), int(round(18 * scale))
    th = int(round(18 * scale))
    x0 = cx - (n_side * ux + vx) // 2
    y0 = cy - (n_side * uy + vy) // 2
    p_tl = (x0, y0)
    p_tr = (x0 + n_side * ux, y0 + n_side * uy)
    p_br = (p_tr[0] + vx, p_tr[1] + vy)
    p_bl = (p_tl[0] + vx, p_tl[1] + vy)
    top_poly = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.int32)
    cv2.fillPoly(img, [top_poly], (255, 255, 255))
    cv2.polylines(img, [top_poly], True, ink, t, cv2.LINE_AA)
    # Front and right vertical faces
    p_bl_b = (p_bl[0], p_bl[1] + th)
    p_br_b = (p_br[0], p_br[1] + th)
    p_tr_b = (p_tr[0], p_tr[1] + th)
    cv2.line(img, p_bl, p_bl_b, ink, t, cv2.LINE_AA)
    cv2.line(img, p_br, p_br_b, ink, t, cv2.LINE_AA)
    cv2.line(img, p_tr, p_tr_b, ink, t, cv2.LINE_AA)
    cv2.line(img, p_bl_b, p_br_b, ink, t, cv2.LINE_AA)
    cv2.line(img, p_br_b, p_tr_b, ink, t, cv2.LINE_AA)
    # Pin 1 notch dot
    dot_x = int(round(p_bl[0] + 0.25 * (p_tl[0] - p_bl[0]) + 0.14 * (p_br[0] - p_bl[0])))
    dot_y = int(round(p_bl[1] + 0.25 * (p_tl[1] - p_bl[1]) + 0.14 * (p_br[1] - p_bl[1])))
    cv2.circle(img, (dot_x, dot_y), max(3, int(4 * scale)), ink, t, cv2.LINE_AA)
    # Slanted pins along bottom-front edge
    pin_len = int(round(18 * scale))
    for i in range(n_side):
        frac = (i + 0.5) / float(n_side)
        px = int(round(p_bl_b[0] + frac * (p_br_b[0] - p_bl_b[0])))
        py = int(round(p_bl_b[1] + frac * (p_br_b[1] - p_bl_b[1])))
        cv2.line(img, (px, py - 3), (px, py + pin_len), ink, max(2, t), cv2.LINE_AA)
        if i in (0, 1, n_side - 1):
            draw_text_pil_or_cv(img, str(i + 1), px, py + pin_len + int(10 * scale), size=max(10, int(12 * scale)), bold=False, ink=ink, rng=rng, center=True)
    part = rng.choice(["RC4558P", "HA11211", "uPC1161", "STK-463", "HA1137", "LA1240"])
    draw_text_pil_or_cv(img, part, p_tr[0] + int(12 * scale), p_tr[1], size=max(12, int(15 * scale)), bold=False, ink=ink, rng=rng, center=False)


def _draw_3d_diode_package(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Draw a 3D axial DO-41 cylindrical diode/zener package with cathode band."""
    t = max(2, int(round(2.0 * scale)))
    bw, bh = int(round(46 * scale)), int(round(16 * scale))
    lead = int(round(24 * scale))
    cv2.rectangle(img, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), ink, t, cv2.LINE_AA)
    # Cathode band stripe
    band_x = cx - bw // 2 + int(round(8 * scale))
    cv2.rectangle(img, (band_x, cy - bh // 2), (band_x + int(round(7 * scale)), cy + bh // 2), ink, -1)
    cv2.line(img, (cx - bw // 2 - lead, cy), (cx - bw // 2, cy), ink, t, cv2.LINE_AA)
    cv2.line(img, (cx + bw // 2, cy), (cx + bw // 2 + lead, cy), ink, t, cv2.LINE_AA)
    part = rng.choice(["1S1555", "1S2473", "WZ-140", "HZ6B", "W06C", "02Z15A"])
    draw_text_pil_or_cv(img, part, cx, cy - bh // 2 - int(12 * scale), size=max(11, int(14 * scale)), bold=False, ink=ink, rng=rng, center=True)


def generate_hard_negative_vintage_tile(seed: int) -> np.ndarray:
    """
    Generate a realistic vintage service-manual hard-negative (empty-label) tile:
      - `switch_table`       (30%): ruled/dashed switch legend tables (`S1..S8`, leader dashes, boxes)
      - `pkg_3d_column`      (35%): 3D TO-92/TO-220/DIP/DO-41 semiconductor pinout drawings
      - `notes_legend_table` (20%): resistor/capacitor notes, wire color triangles, red voltage boxes, SP terminals
      - `title_border_frame` (15%): schematic title banners, double border frames, halftone margin bands
    """
    rng = random.Random(seed)
    mode = rng.choices(
        ["switch_table", "pkg_3d_column", "notes_legend_table", "title_border_frame"],
        weights=[0.30, 0.35, 0.20, 0.15],
    )[0]
    W = rng.choice([768, 832, 896, 960])
    H = rng.choice([704, 768, 832, 896])
    bg_val = rng.randint(238, 255)
    img = np.full((H, W, 3), (bg_val, bg_val, min(255, bg_val + rng.randint(0, 4))), dtype=np.uint8)
    ink_v = rng.randint(12, 46)
    ink = (ink_v, ink_v, ink_v)
    t = rng.choice([2, 2, 3])

    if rng.random() < 0.35:
        draw_halftone_stipple_bands(img, rng)

    if mode == "switch_table":
        # Outer ruled border & header
        pad = rng.randint(24, 48)
        cv2.rectangle(img, (pad, pad), (W - pad, H - pad), ink, t, cv2.LINE_AA)
        hdr_h = rng.randint(44, 62)
        cv2.line(img, (pad, pad + hdr_h), (W - pad, pad + hdr_h), ink, t, cv2.LINE_AA)
        hdr_txt = rng.choice(["SWITCHES", "SWITCH POSITION TABLE", "FUNCTION SWITCHES", "CONTROLS & SWITCHES"])
        draw_text_pil_or_cv(img, hdr_txt, W // 2, pad + hdr_h // 2, size=rng.randint(18, 24), bold=True, ink=ink, rng=rng, center=True)

        rows = [
            ("S1", "POWER SWITCH", "OFF / ON"),
            ("S2", "SPEAKERS", "OFF / A / B / A+B"),
            ("S3", "FUNCTION SELECTOR", "AM / FM / PHONO / AUX"),
            ("S4", "TAPE MONITOR", "SOURCE / TAPE 1 / TAPE 2"),
            ("S5", "FM MUTING / MODE", "STEREO / MONO"),
            ("S6", "LOUDNESS CONTOUR", "OFF / ON"),
            ("S7", "HIGH FILTER", "OFF / 8kHz"),
            ("S8", "LOW FILTER", "OFF / 30Hz"),
            ("S101", "DE-EMPHASIS", "75us / 50us"),
            ("S401", "BALANCE / TONE", "DEFEAT / NORMAL"),
        ]
        rng.shuffle(rows)
        n_rows = rng.randint(6, 9)
        y_cur = pad + hdr_h + 26
        row_step = max(48, (H - 2 * pad - hdr_h - 32) // max(1, n_rows))
        col_x1 = pad + 20
        col_x2 = pad + int((W - 2 * pad) * 0.56)
        if rng.random() < 0.65:
            cv2.line(img, (col_x2 - 14, pad + hdr_h), (col_x2 - 14, H - pad), ink, max(1, t - 1), cv2.LINE_AA)
        for sw_id, desc, pos in rows[:n_rows]:
            if y_cur > H - pad - 24:
                break
            draw_text_pil_or_cv(img, f"{sw_id} : {desc}", col_x1, y_cur, size=rng.randint(14, 17), bold=False, ink=ink, rng=rng, center=False)
            if rng.random() < 0.55:
                draw_dashed_line(img, col_x2 - 90, y_cur, col_x2 - 18, y_cur, max(1, t - 1), ink, dash_len=8.0, gap_len=6.0)
            draw_text_pil_or_cv(img, pos, col_x2, y_cur, size=rng.randint(13, 16), bold=False, ink=ink, rng=rng, center=False)
            if rng.random() < 0.60:
                cv2.line(img, (pad, y_cur + row_step // 2), (W - pad, y_cur + row_step // 2), ink, 1, cv2.LINE_AA)
            y_cur += row_step

    elif mode == "pkg_3d_column":
        # Framed 3D package outline legend (Toshiba left column / Yamaha right column style)
        if rng.random() < 0.70:
            cv2.rectangle(img, (18, 18), (W - 18, H - 18), ink, t, cv2.LINE_AA)
        draw_text_pil_or_cv(
            img,
            rng.choice(["TRANSISTOR / IC CONNECTION", "SEMICONDUCTOR LEAD VIEW", "BOTTOM VIEW"]),
            W // 2,
            46,
            size=rng.randint(16, 21),
            bold=True,
            ink=ink,
            rng=rng,
            center=True,
        )
        grid_pts = [
            (int(W * 0.27), int(H * 0.24)),
            (int(W * 0.70), int(H * 0.24)),
            (int(W * 0.27), int(H * 0.54)),
            (int(W * 0.70), int(H * 0.54)),
            (int(W * 0.27), int(H * 0.80)),
            (int(W * 0.70), int(H * 0.80)),
        ]
        rng.shuffle(grid_pts)
        for gx, gy in grid_pts[: rng.randint(4, 6)]:
            sc = rng.uniform(0.85, 1.30)
            pk = rng.choices(["to92", "dip", "diode"], weights=[0.48, 0.32, 0.20])[0]
            if pk == "to92":
                _draw_3d_to92_package(img, gx, gy, sc, ink, rng)
            elif pk == "dip":
                _draw_3d_dip_package(img, gx, gy, sc, ink, rng)
            else:
                _draw_3d_diode_package(img, gx, gy, sc, ink, rng)

    elif mode == "notes_legend_table":
        # Notes block + wire color abbreviations (black triangles) + speaker screw terminals + red voltage boxes
        y = 44
        draw_text_pil_or_cv(img, "NOTES:", 36, y, size=20, bold=True, ink=ink, rng=rng, center=False)
        y += 38
        notes = [
            "1. ALL RESISTORS ARE 1/4W +/-5% UNLESS OTHERWISE SPECIFIED.",
            "2. ALL CAPACITORS ARE IN uF (P = pF) 50WV UNLESS NOTED.",
            "3. DC VOLTAGES MEASURED WITH VTVM NO SIGNAL INPUT.",
            "4. INDICATES SAFETY CRITICAL COMPONENT. REPLACE EXACTLY.",
            "5. WIRE COLOR ABBREVIATIONS:",
        ]
        for ln in notes:
            draw_text_pil_or_cv(img, ln, 36, y, size=14, bold=False, ink=ink, rng=rng, center=False)
            y += 34

        # Wire color abbreviation solid black triangles (Yamaha hard-negative!)
        colors = ["BLK", "BRN", "RED", "ORG", "YEL", "GRN", "BLU", "VIO", "GRY", "WHT"]
        for idx_c, col_name in enumerate(colors[: rng.randint(6, 10)]):
            cx_c = 60 + (idx_c % 5) * ((W - 120) // 5)
            cy_c = y + 20 + (idx_c // 5) * 44
            tri = np.array([(cx_c, cy_c - 8), (cx_c, cy_c + 8), (cx_c + 16, cy_c)], dtype=np.int32)
            cv2.fillPoly(img, [tri], ink)
            draw_text_pil_or_cv(img, col_name, cx_c + 24, cy_c, size=13, bold=False, ink=ink, rng=rng, center=False)

        # Speaker screw terminal strip with circled '+' / '-' (Toshiba SP TERMINAL hard negative!)
        ty = H - 210
        cv2.rectangle(img, (48, ty), (W - 48, ty + 110), ink, t, cv2.LINE_AA)
        n_posts = rng.choice([4, 6, 8])
        step_x = (W - 96) // n_posts
        for k in range(n_posts):
            px = 48 + step_x * k + step_x // 2
            if k > 0:
                cv2.line(img, (48 + step_x * k, ty), (48 + step_x * k, ty + 110), ink, max(1, t - 1), cv2.LINE_AA)
            cv2.circle(img, (px, ty + 66), 14, ink, t, cv2.LINE_AA)
            sign_s = "+" if k % 2 == 0 else "-"
            draw_text_pil_or_cv(img, sign_s, px, ty + 66, size=15, bold=True, ink=ink, rng=rng, center=True)
            draw_text_pil_or_cv(img, "L" if k < n_posts // 2 else "R", px, ty + 26, size=15, bold=False, ink=ink, rng=rng, center=True)
        draw_text_pil_or_cv(img, "SP TERMINAL 'A' / 'B'", W // 2, ty + 140, size=17, bold=False, ink=ink, rng=rng, center=True)

        # Red boxed voltage legend callouts
        red_ink = (40, 40, 225)
        for k, vtxt in enumerate(["+30V", "-30V", "+14.5V", "0V"]):
            vx = 110 + k * 140
            vy = y + 125
            if vx + 40 < W and vy + 20 < ty - 16:
                cv2.rectangle(img, (vx - 30, vy - 12), (vx + 30, vy + 12), red_ink, 2, cv2.LINE_AA)
                draw_text_pil_or_cv(img, vtxt, vx, vy, size=13, bold=True, ink=red_ink, rng=rng, center=True)

    else:
        # Sheet title block, border frames & coordinate labels
        cv2.rectangle(img, (20, 20), (W - 20, H - 20), ink, t + 1, cv2.LINE_AA)
        cv2.rectangle(img, (32, 32), (W - 32, H - 32), ink, max(1, t - 1), cv2.LINE_AA)
        for i, ch in enumerate(["A", "B", "C", "D", "E"]):
            gx = 32 + int((i + 0.5) * (W - 64) / 5)
            draw_text_pil_or_cv(img, ch, gx, 26, size=12, bold=True, ink=ink, rng=rng, center=True)
            draw_text_pil_or_cv(img, ch, gx, H - 26, size=12, bold=True, ink=ink, rng=rng, center=True)
        draw_text_pil_or_cv(img, rng.choice(["2. SX-550 HG MODEL", "9. SCHEMATIC DIAGRAM", "CR-620 STEREO RECEIVER"]), W // 2, H // 3, size=rng.randint(24, 34), bold=True, ink=ink, rng=rng, center=True)
        draw_text_pil_or_cv(img, rng.choice(["2.1 SCHEMATIC DIAGRAM", "FIGURE 16. COMPLETE CIRCUIT", "AUDIO SECTION"]), W // 2, H // 2, size=rng.randint(18, 24), bold=False, ink=ink, rng=rng, center=True)
        draw_dotted_line(img, 60, int(H * 0.68), W - 60, int(H * 0.68), 2, ink, step=12.0)
        draw_text_pil_or_cv(img, "SPECIFICATIONS SUBJECT TO CHANGE WITHOUT NOTICE", W // 2, int(H * 0.78), size=13, bold=False, ink=ink, rng=rng, center=True)

    img, _ = apply_scan_augmentations(img, [], rng.choice(["pioneer", "yamaha", "partial_board"]), rng)
    return img


def _worker_hard_neg_synth(task: Tuple[int, str, str]) -> int:
    seed, img_path, lbl_path = task
    img = generate_hard_negative_vintage_tile(seed)
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_path).write_text("", encoding="utf-8")
    return 1


# Verified non-golden, circuit-free tiler-scale (~950..1300px) real margin/table/3D-package regions
# across Toshiba SA-725, Pioneer SX-550, and Yamaha CR-620 (EVERY rect strictly re-checked via
# `check_golden_exclusion(..., safety_margin_px=16.0)` before cropping!)
NONGOLDEN_MARGIN_HN_SPECS: Dict[str, List[Tuple[str, List[int]]]] = {
    "toshiba": [
        # Left 3D semiconductor/IC package column (strictly y <= 6780, 40px+ above golden y=6820!)
        ("toshiba_m_pkg_top1", [480, 3360, 1220, 1180]),
        ("toshiba_m_pkg_top2", [480, 4050, 1220, 1180]),
        ("toshiba_m_pkg_mid1", [480, 4720, 1220, 1180]),
        ("toshiba_m_pkg_mid2", [480, 5580, 1280, 1200]),
        # Top title banner split at tiler scale
        ("toshiba_m_title_l", [4900, 180, 1300, 920]),
        ("toshiba_m_title_c", [5900, 180, 1300, 920]),
        ("toshiba_m_title_r", [7000, 180, 1300, 920]),
        # Bottom switch table (y>=8380 trims clipped circuit ground stubs cleanly!)
        ("toshiba_m_sw_l", [7600, 8380, 1080, 880]),
        ("toshiba_m_sw_r", [8350, 8380, 1080, 880]),
        # Bottom SP terminal blocks (y>=8180)
        ("toshiba_m_sp_a", [9450, 8180, 1280, 940]),
        ("toshiba_m_sp_b", [10750, 8180, 1280, 940]),
        # Bottom footer
        ("toshiba_m_footer_l", [4700, 8950, 1280, 900]),
        ("toshiba_m_footer_r", [5900, 8950, 1280, 900]),
    ],
    "pioneer": [
        # Top-left title banner at tiler scale
        ("pioneer_m_title_l", [260, 240, 1150, 920]),
        ("pioneer_m_title_r", [1250, 240, 1150, 920]),
        # RESISTORS/CAPACITORS/SIGNAL VOLTAGE notes block (x>=4480, 60px right of golden x=4420!)
        ("pioneer_m_notes_l", [4480, 1020, 980, 980]),
        ("pioneer_m_notes_r", [4980, 1020, 980, 980]),
        # Top-right & bottom borders
        ("pioneer_m_topr_l", [7320, 350, 1050, 1050]),
        ("pioneer_m_topr_r", [7950, 350, 1050, 1050]),
        ("pioneer_m_botl_1", [260, 5880, 1120, 820]),
        ("pioneer_m_botl_2", [1300, 5880, 1120, 820]),
        ("pioneer_m_botr_1", [6800, 5820, 1120, 860]),
        ("pioneer_m_botr_2", [7850, 5820, 1120, 860]),
    ],
    "yamaha": [
        # Right 3D semiconductor/diode connection column ABOVE golden [10980, 3680, 1280, 1200]
        ("yamaha_m_pkg_1", [10980, 1080, 1220, 1160]),
        ("yamaha_m_pkg_2", [10980, 1750, 1220, 1160]),
        ("yamaha_m_pkg_3", [10980, 2440, 1220, 1160]),
        # Right 3D package + wire color abbreviations BELOW golden (y>=4960, 80px below golden!)
        ("yamaha_m_pkg_4", [10980, 4960, 1220, 1160]),
        ("yamaha_m_pkg_5", [10980, 5650, 1220, 1160]),
        ("yamaha_m_pkg_6", [10980, 6320, 1220, 1160]),
        ("yamaha_m_wirecol", [11060, 7360, 1160, 1060]),
        # Bottom-left FUSE/CAP & RESISTOR legend tables (y>=6860, strictly below golden val_04!)
        ("yamaha_m_tbl_res", [660, 6860, 1080, 1120]),
        ("yamaha_m_tbl_fuse", [2010, 6860, 1180, 1140]),
    ],
}


def _tiler_scale_neg_crop(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Produce a near-square tiler-matched hard-negative crop so 3D packages/tables match inference scale."""
    h, w = bgr.shape[:2]
    # If wide/tall banner or column, crop a near-square window matching tiler.py's 700..1300px aspect
    if max(w, h) > int(1.35 * min(w, h)):
        side = max(420, min(max(w, h), int(min(w, h) * rng.uniform(0.92, 1.25))))
        cw = min(w, int(side * rng.uniform(0.90, 1.15)))
        ch = min(h, int(side * rng.uniform(0.90, 1.15)))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        return bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
    if rng.random() < 0.72:
        cw = max(320, int(w * rng.uniform(0.68, 0.96)))
        ch = max(320, int(h * rng.uniform(0.68, 0.96)))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        return bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
    pl, pr = rng.randint(0, int(w * 0.10)), rng.randint(0, int(w * 0.10))
    pt, pb = rng.randint(0, int(h * 0.10)), rng.randint(0, int(h * 0.10))
    return cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _load_staged_manifest_map(root_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load optional `manifest.json` or `manifest.jsonl` provenance indexed by tile_id / image stem."""
    out: Dict[str, Dict[str, Any]] = {}
    m_json = root_dir / "manifest.json"
    if m_json.is_file():
        try:
            raw = json.loads(m_json.read_text(encoding="utf-8"))
            items = raw.get("tiles", raw.get("items", [])) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for it in items:
                if not isinstance(it, dict):
                    continue
                for key_f in ("tile_id", "stem", "id"):
                    if it.get(key_f):
                        out[str(it[key_f])] = it
                if it.get("image_path"):
                    out[Path(str(it["image_path"])).stem] = it
        except Exception:
            pass
    m_jsonl = root_dir / "manifest.jsonl"
    if m_jsonl.is_file():
        try:
            for ln in m_jsonl.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                it = json.loads(ln)
                if not isinstance(it, dict):
                    continue
                for key_f in ("tile_id", "stem", "id"):
                    if it.get(key_f):
                        out[str(it[key_f])] = it
                if it.get("image_path"):
                    out[Path(str(it["image_path"])).stem] = it
        except Exception:
            pass
    return out


def _extract_meta_pixel_bbox(meta: Dict[str, Any]) -> Optional[List[float]]:
    for key in ("pixel_bbox", "sheet_bbox", "source_bbox", "crop_bbox", "bbox"):
        val = meta.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 4:
            return [float(v) for v in val]
    if all(k in meta for k in ("x", "y", "w", "h")):
        return [float(meta["x"]), float(meta["y"]), float(meta["w"]), float(meta["h"])]
    return None


def _discover_staged_tiles(root_dir: Path, require_label: bool) -> List[Tuple[Path, Optional[Path], Optional[Path]]]:
    """
    Discover staged tiles supporting BOTH subdirectory (`images/*.png`, `labels/*.txt`, `meta/*.json`)
    AND flat (`*.png`, `*.txt`, `*.json`) layouts.
    """
    if not root_dir.is_dir():
        return []
    found: List[Tuple[Path, Optional[Path], Optional[Path]]] = []
    seen_stems: Set[str] = set()

    img_sub = root_dir / "images"
    lbl_sub = root_dir / "labels"
    meta_sub = root_dir / "meta"
    search_dirs: List[Tuple[Path, Path, Path]] = []
    if img_sub.is_dir():
        search_dirs.append((img_sub, lbl_sub if lbl_sub.is_dir() else root_dir, meta_sub if meta_sub.is_dir() else root_dir))
    search_dirs.append((root_dir, root_dir, root_dir))

    for idir, ldir, mdir in search_dirs:
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            for img_p in sorted(idir.glob(ext)):
                if img_p.stem in seen_stems:
                    continue
                lbl_p = ldir / f"{img_p.stem}.txt"
                if require_label and not lbl_p.is_file():
                    continue
                meta_p = mdir / f"{img_p.stem}.json"
                seen_stems.add(img_p.stem)
                found.append((img_p, lbl_p if lbl_p.is_file() else None, meta_p if meta_p.is_file() else None))
    return found


def write_data_yaml_23cls(out_dir: Path) -> None:
    """Write explicit 23-class YOLOv11-pose data.yaml (`nc: 23`, `kpt_shape: [4, 3]`)."""
    names_23 = CLASS_NAMES[:23]
    lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(names_23)}",
        f"kpt_shape: [{NUM_KEYPOINTS}, 3]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for idx, name in enumerate(names_23):
        lines.append(f"  {idx}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Dataset Builder
# ---------------------------------------------------------------------------

def build_dataset_v6(
    *,
    out_dir: Path,
    base_dataset: Path,
    multi_dir: Path,
    golden_manifest: Path,
    accepted_dir: Path,
    hard_negatives_dir: Path = REPO_ROOT / "training" / "self_improve_staging" / "hard_negatives",
    rare_synth_train: int = 220,
    rare_synth_val: int = 40,
    extra_replay_train: int = 180,
    synth_hard_neg_train: int = 90,
    synth_hard_neg_val: int = 20,
    base_train_limit: int = 1550,
    base_val_limit: int = 120,
    circuit_copies: int = 4,
    rare_copies: int = 6,
    pnp_copies: int = 12,
    neg_copies: int = 4,
    margin_hn_copies: int = 2,
    staged_hn_copies: int = 3,
    accepted_copies: int = 4,
    extract_margin_hns: bool = True,
    discrete_pad_px: float = 3.5,
    workers: int = 6,
    seed: int = 6066,
    clean: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    exclusions = load_golden_exclusions(golden_manifest)
    print(
        f"[Golden Guard] Loaded manifest={exclusions['manifest_loaded']} | "
        f"excluded_ids={len(exclusions['excluded_ids'])} | "
        f"excluded_sha256s={len(exclusions['excluded_sha256s'])}"
    )

    train_cls_counts: Counter[int] = Counter()
    val_cls_counts: Counter[int] = Counter()
    enrich_totals: Counter[str] = Counter()
    source_stats: Dict[str, Any] = {}
    excluded_log: List[Dict[str, str]] = []
    rng = random.Random(seed)
    total_hn_train_written = 0

    # -----------------------------------------------------------------------
    # 1. Leak-free real multi-brand training tiles + clean RefDes-verified 23-class upgrades
    # -----------------------------------------------------------------------
    real_train, _real_val_unused = _load_yamaha_manifest(multi_dir)
    mb_raw = json.loads((multi_dir / "manifest.json").read_text(encoding="utf-8"))
    brands_cfg = mb_raw.get("brands") or {}
    brand_to_schematic = {
        k.lower(): str(v.get("source_schematic", ""))
        for k, v in brands_cfg.items()
        if isinstance(v, dict)
    }

    pad_discrete_cids = {0, 1, 2, 6, 7, 17}
    dpad = float(discrete_pad_px)
    brand_train_copies: Counter[str] = Counter()
    real_ingested = 0
    real_skipped_golden = 0

    for item in real_train:
        tid = str(item["tile_id"])
        meta = item.get("meta") or {}
        brand = str(meta.get("brand", "unknown")).lower()
        src_sch = brand_to_schematic.get(brand, "")
        pixel_bbox = None
        if all(k in meta for k in ("x", "y", "w", "h")):
            pixel_bbox = [meta["x"], meta["y"], meta["w"], meta["h"]]

        excl_reason = check_golden_exclusion(
            tile_id=tid,
            image_path=item["image_path"],
            brand=brand,
            source_schematic=src_sch,
            pixel_bbox=pixel_bbox,
            exclusions=exclusions,
        )
        if excl_reason is not None:
            real_skipped_golden += 1
            excluded_log.append({"source": "multi_brand_tiles", "tile_id": tid, "reason": excl_reason})
            continue

        # Skip pioneer_tr_hn06_sp_jacks_r as a blank HN since it contains real 150(2W) resistors
        if tid == "pioneer_tr_hn06_sp_jacks_r":
            continue

        base_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if base_bgr is None:
            continue

        # Trim top 55px clipped circuit ground stubs from toshiba_tr_hn04_switch_table
        if tid == "toshiba_tr_hn04_switch_table" and base_bgr.shape[0] > 120:
            base_bgr = base_bgr[55:, :].copy()

        bh, bw = base_bgr.shape[:2]
        raw_objs = _parse_label_file(item["label_path"], bw, bh)

        # Clean known Yamaha coil annotation + subtle discrete lead-stub padding
        cleaned_objs: List[YoloObj] = []
        for cid, ocx, ocy, obw, obh, kps in raw_objs:
            if tid == "yamaha_tr_07_am_coils_t302_t303" and cid == 4 and ocx < 160.0 and ocy > 800.0:
                cid = 3
                kps = [kps[0], kps[1], (0.0, 0.0, 0), (0.0, 0.0, 0)]
            if dpad > 0.0 and cid in pad_discrete_cids:
                p_eff = dpad * (1.5 if brand == "toshiba" else 1.0)
                obw = min(float(bw), obw + 2.0 * p_eff)
                obh = min(float(bh), obh + 2.0 * p_eff)
            cleaned_objs.append((cid, ocx, ocy, obw, obh, kps))

        is_neg = bool(item["is_hard_negative"]) or (len(cleaned_objs) == 0)
        if not is_neg:
            ann_path = multi_dir / "annotations" / f"{tid}.json"
            ann_hints = _load_annotation_refdes_hints(ann_path, bw, bh)
            enriched_objs, e_st = enrich_tile_labels_23cls(
                base_bgr,
                cleaned_objs,
                annotation_hints=ann_hints,
                use_ocr_refdes=False,
                allow_variable_upgrade=True,
                strict_real_var_gate=True,
            )
            enrich_totals.update(e_st)
        else:
            enriched_objs = []

        present_names = {CLASS_NAMES[o[0]] for o in enriched_objs}
        has_pnp = "pnp" in present_names
        has_new23 = bool(present_names & {"varres", "varcap", "cap_plus"})
        has_rare = bool(present_names & {"pnp", "ic", "opamp", "zener", "nmos", "njf", "transformer"})
        if is_neg:
            n_copies = neg_copies
        elif has_pnp:
            # Match v5_final's winning PNP oversampling (keeps Yamaha PNP recall 100% sharp!)
            n_copies = max(circuit_copies, rare_copies, pnp_copies)
        elif has_new23:
            n_copies = max(circuit_copies, rare_copies)
        elif has_rare:
            n_copies = max(circuit_copies, rare_copies - 1)
        else:
            n_copies = circuit_copies

        real_ingested += 1
        for copy_idx in range(n_copies):
            cur_bgr = base_bgr
            cur_objs = enriched_objs
            if (
                (not is_neg)
                and (has_new23 or "pnp" in present_names or "nmos" in present_names)
                and ("ic" not in present_names)
                and copy_idx > 0
                and rng.random() < 0.45
            ):
                cur_bgr, cur_objs = _rotate_90_k(base_bgr, enriched_objs, rng.choice([1, 2, 3]))
            ch_cur, cw_cur = cur_bgr.shape[:2]

            if copy_idx == 0:
                aug_img = cur_bgr.copy()
                ox, oy = 0.0, 0.0
            elif is_neg:
                aug_img = _augment_color_and_scan(_tiler_scale_neg_crop(cur_bgr, rng), rng)
                ox, oy = 0.0, 0.0
            else:
                pl, pr = rng.randint(0, int(cw_cur * 0.10)), rng.randint(0, int(cw_cur * 0.10))
                pt, pb = rng.randint(0, int(ch_cur * 0.10)), rng.randint(0, int(ch_cur * 0.10))
                padded = cv2.copyMakeBorder(cur_bgr, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                ph, pw = padded.shape[:2]
                cx0, cy0 = rng.randint(0, int(pw * 0.07)), rng.randint(0, int(ph * 0.07))
                cx1, cy1 = pw - rng.randint(0, int(pw * 0.07)), ph - rng.randint(0, int(ph * 0.07))
                # Never crop into any IC (15) or op-amp (14)
                ic_pad = 18
                for cid_o, ocx_o, ocy_o, obw_o, obh_o, _ in cur_objs:
                    if cid_o in (14, 15):
                        ix0 = int(math.floor(ocx_o - 0.5 * obw_o + pl))
                        iy0 = int(math.floor(ocy_o - 0.5 * obh_o + pt))
                        ix1 = int(math.ceil(ocx_o + 0.5 * obw_o + pl))
                        iy1 = int(math.ceil(ocy_o + 0.5 * obh_o + pt))
                        cx0 = min(cx0, max(0, ix0 - ic_pad))
                        cy0 = min(cy0, max(0, iy0 - ic_pad))
                        cx1 = max(cx1, min(pw, ix1 + ic_pad))
                        cy1 = max(cy1, min(ph, iy1 + ic_pad))
                aug_img = _augment_color_and_scan(padded[cy0:cy1, cx0:cx1].copy(), rng)
                ox, oy = float(pl - cx0), float(pt - cy0)

            nh, nw = aug_img.shape[:2]
            if is_neg:
                out_lines: List[str] = []
                total_hn_train_written += 1
            else:
                out_lines = _format_objs_yolo(cur_objs, ox, oy, nw, nh, train_cls_counts)
                if not out_lines:
                    continue
            brand_train_copies[f"{brand}_{'neg' if is_neg else 'circ'}"] += 1
            stem = f"mb_v6_{tid}_{copy_idx:02d}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug_img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""),
                encoding="utf-8",
            )

    source_stats["real_tiles_ingested"] = real_ingested
    source_stats["real_tiles_excluded_golden"] = real_skipped_golden
    source_stats["real_train_copies"] = dict(brand_train_copies)
    print(
        f"[1/6] Real tiles: ingested={real_ingested} (excluded_golden={real_skipped_golden}) | "
        f"copies={sum(brand_train_copies.values())} | upgrades={dict(enrich_totals)} ({time.perf_counter()-t0:.1f}s)"
    )

    # -----------------------------------------------------------------------
    # 2. Consensus-accepted pseudo-labeled tiles (`training/self_improve_staging/accepted/`)
    # -----------------------------------------------------------------------
    acc_ingested = 0
    acc_copies_written = 0
    acc_skipped_golden = 0
    acc_manifest_map = _load_staged_manifest_map(accepted_dir)
    for img_p, lbl_p, meta_p in _discover_staged_tiles(accepted_dir, require_label=True):
        assert lbl_p is not None
        meta_acc: Dict[str, Any] = dict(acc_manifest_map.get(img_p.stem, {}))
        if meta_p is not None and meta_p.is_file():
            try:
                meta_acc.update(json.loads(meta_p.read_text(encoding="utf-8")))
            except Exception:
                pass

        brand_acc = meta_acc.get("brand")
        brand_acc_l = str(brand_acc).lower() if brand_acc else None
        excl_reason = check_golden_exclusion(
            tile_id=str(meta_acc.get("tile_id") or img_p.stem),
            image_path=img_p,
            brand=brand_acc_l,
            source_schematic=meta_acc.get("source_schematic") or (brand_to_schematic.get(brand_acc_l) if brand_acc_l else None),
            pixel_bbox=_extract_meta_pixel_bbox(meta_acc),
            exclusions=exclusions,
        )
        if excl_reason is not None:
            acc_skipped_golden += 1
            excluded_log.append({"source": "accepted", "tile_id": img_p.stem, "reason": excl_reason})
            continue

        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        bh, bw = bgr.shape[:2]
        raw_objs = _parse_label_file(lbl_p, bw, bh)
        if raw_objs:
            enriched_objs, e_st = enrich_tile_labels_23cls(
                bgr,
                raw_objs,
                use_ocr_refdes=True,
                allow_variable_upgrade=True,
                strict_real_var_gate=True,
            )
            enrich_totals.update(e_st)
        else:
            enriched_objs = []
        acc_ingested += 1
        for ci in range(max(1, accepted_copies)):
            aug = bgr.copy() if ci == 0 else _augment_color_and_scan(bgr, rng)
            nh, nw = aug.shape[:2]
            out_lines = _format_objs_yolo(enriched_objs, 0.0, 0.0, nw, nh, train_cls_counts) if enriched_objs else []
            if not out_lines and raw_objs:
                continue
            if not out_lines:
                total_hn_train_written += 1
            stem = f"acc_v6_{img_p.stem}_{ci:02d}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""),
                encoding="utf-8",
            )
            acc_copies_written += 1

    source_stats["accepted_tiles_ingested"] = acc_ingested
    source_stats["accepted_copies_written"] = acc_copies_written
    source_stats["accepted_excluded_golden"] = acc_skipped_golden
    print(
        f"[2/6] Accepted staging tiles: ingested={acc_ingested} copies={acc_copies_written} "
        f"(excluded_golden={acc_skipped_golden}) ({time.perf_counter()-t0:.1f}s)"
    )

    # -----------------------------------------------------------------------
    # 3. Staged Hard Negatives (`training/self_improve_staging/hard_negatives/`)
    #    + Automatic Leak-Free Tiler-Scale Non-Golden Margin Crops
    # -----------------------------------------------------------------------
    staged_hn_ingested = 0
    staged_hn_copies_written = 0
    staged_hn_skipped_golden = 0
    staged_hn_by_brand: Counter[str] = Counter()
    staged_hn_manifest_map = _load_staged_manifest_map(hard_negatives_dir)
    staged_hn_items = _discover_staged_tiles(hard_negatives_dir, require_label=False)
    # Keep staged HN copies balanced (~2 when 40+ tiles, ~3 when fewer) so train HN fraction stays 8-13%
    eff_staged_hn_copies = min(max(1, staged_hn_copies), 2) if len(staged_hn_items) >= 40 else max(1, staged_hn_copies)

    for img_p, _lbl_p, meta_p in staged_hn_items:
        meta_hn: Dict[str, Any] = dict(staged_hn_manifest_map.get(img_p.stem, {}))
        if meta_p is not None and meta_p.is_file():
            try:
                meta_hn.update(json.loads(meta_p.read_text(encoding="utf-8")))
            except Exception:
                pass

        brand_hn = str(meta_hn.get("brand") or "unknown").lower()
        pbox_hn = _extract_meta_pixel_bbox(meta_hn)

        excl_reason = check_golden_exclusion(
            tile_id=str(meta_hn.get("tile_id") or img_p.stem),
            image_path=img_p,
            brand=brand_hn if brand_hn != "unknown" else None,
            source_schematic=meta_hn.get("source_schematic") or brand_to_schematic.get(brand_hn),
            pixel_bbox=pbox_hn,
            exclusions=exclusions,
            safety_margin_px=8.0,
        )
        if excl_reason is not None:
            staged_hn_skipped_golden += 1
            excluded_log.append({"source": "staged_hard_negatives", "tile_id": img_p.stem, "reason": excl_reason})
            continue

        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        staged_hn_ingested += 1
        staged_hn_by_brand[brand_hn] += 1
        for ci in range(eff_staged_hn_copies):
            aug = bgr.copy() if ci == 0 else _augment_color_and_scan(_tiler_scale_neg_crop(bgr, rng), rng)
            stem = f"shn_v6_{img_p.stem}_{ci:02d}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
            staged_hn_copies_written += 1
            total_hn_train_written += 1

    margin_hn_extracted = 0
    margin_hn_copies_written = 0
    margin_hn_skipped_golden = 0
    if extract_margin_hns and margin_hn_copies > 0:
        for brand_key, spec_list in NONGOLDEN_MARGIN_HN_SPECS.items():
            binfo = brands_cfg.get(brand_key)
            if not isinstance(binfo, dict):
                continue
            sch_rel = str(binfo.get("source_schematic", ""))
            sch_path = REPO_ROOT / sch_rel
            if not sch_path.is_file():
                continue
            full_img = cv2.imread(str(sch_path), cv2.IMREAD_COLOR)
            if full_img is None:
                continue
            if int(binfo.get("rotate_ccw", 0) or 0) == 90:
                full_img = cv2.rotate(full_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            fh, fw = full_img.shape[:2]

            for crop_id, rect in spec_list:
                x, y, rw, rh = [int(v) for v in rect]
                if x < 0 or y < 0 or x + rw > fw or y + rh > fh:
                    continue
                excl_reason = check_golden_exclusion(
                    tile_id=crop_id,
                    image_path=Path(f"__margin__/{crop_id}.png"),
                    brand=brand_key,
                    source_schematic=sch_rel,
                    pixel_bbox=[x, y, rw, rh],
                    exclusions=exclusions,
                    safety_margin_px=16.0,
                )
                if excl_reason is not None:
                    margin_hn_skipped_golden += 1
                    excluded_log.append({"source": "margin_hn", "tile_id": crop_id, "reason": excl_reason})
                    continue

                crop = full_img[y : y + rh, x : x + rw].copy()
                margin_hn_extracted += 1
                for ci in range(margin_hn_copies):
                    aug = crop.copy() if ci == 0 else _augment_color_and_scan(_tiler_scale_neg_crop(crop, rng), rng)
                    stem = f"mhn_v6_{crop_id}_{ci:02d}"
                    cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
                    (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
                    margin_hn_copies_written += 1
                    total_hn_train_written += 1

    source_stats["staged_hard_negatives_ingested"] = staged_hn_ingested
    source_stats["staged_hard_negatives_copies"] = staged_hn_copies_written
    source_stats["staged_hard_negatives_excluded_golden"] = staged_hn_skipped_golden
    source_stats["staged_hard_negatives_by_brand"] = dict(staged_hn_by_brand)
    source_stats["margin_hard_negatives_extracted"] = margin_hn_extracted
    source_stats["margin_hard_negatives_copies"] = margin_hn_copies_written
    source_stats["margin_hard_negatives_excluded_golden"] = margin_hn_skipped_golden
    print(
        f"[3/6] Hard negatives: staged={staged_hn_ingested} (copies={staged_hn_copies_written}, excl={staged_hn_skipped_golden}) | "
        f"margin_crops={margin_hn_extracted} (copies={margin_hn_copies_written}, excl={margin_hn_skipped_golden}) ({time.perf_counter()-t0:.1f}s)"
    )

    # -----------------------------------------------------------------------
    # 4. Balanced enriched replay of base synthetic + Gemini IC tiles (`training/dataset/`)
    # -----------------------------------------------------------------------
    def _has_edge_clipped_ic(lbl_path: Path, margin_norm: float = 0.015) -> bool:
        try:
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                if int(parts[0]) in (14, 15):
                    cx_n, cy_n, w_n, h_n = map(float, parts[1:5])
                    if min(cx_n - 0.5 * w_n, cy_n - 0.5 * h_n, 1.0 - (cx_n + 0.5 * w_n), 1.0 - (cy_n + 0.5 * h_n)) < margin_norm:
                        return True
        except Exception:
            pass
        return False

    base_tasks_tr: List[Tuple[str, str, str, str]] = []
    base_tasks_va: List[Tuple[str, str, str, str]] = []
    for split, limit, bucket in (
        ("train", base_train_limit, base_tasks_tr),
        ("val", base_val_limit, base_tasks_va),
    ):
        src_img_dir = base_dataset / "images" / split
        src_lbl_dir = base_dataset / "labels" / split
        if not src_img_dir.is_dir():
            continue
        all_imgs = sorted(src_img_dir.glob("*.png"))
        clean_imgs = [
            p for p in all_imgs
            if (src_lbl_dir / f"{p.stem}.txt").is_file()
            and not _has_edge_clipped_ic(src_lbl_dir / f"{p.stem}.txt")
        ]
        gem_imgs = [p for p in clean_imgs if "gem_ic" in p.stem]
        other_imgs = [p for p in clean_imgs if "gem_ic" not in p.stem]
        rng.shuffle(other_imgs)
        chosen = gem_imgs + other_imgs[: max(0, limit - len(gem_imgs))]
        for img_p in chosen:
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            bucket.append((
                str(img_p),
                str(lbl_p),
                str(out_dir / "images" / split / img_p.name),
                str(out_dir / "labels" / split / lbl_p.name),
            ))

    base_enrich_totals: Counter[str] = Counter()
    if base_tasks_tr or base_tasks_va:
        with mp.Pool(processes=workers) as pool:
            for cids, st in pool.imap_unordered(_worker_enrich_base_tile, base_tasks_tr, chunksize=12):
                train_cls_counts.update(cids)
                base_enrich_totals.update(st)
            for cids, st in pool.imap_unordered(_worker_enrich_base_tile, base_tasks_va, chunksize=12):
                val_cls_counts.update(cids)
                base_enrich_totals.update(st)

    source_stats["base_enriched_train"] = len(base_tasks_tr)
    source_stats["base_enriched_val"] = len(base_tasks_va)
    source_stats["base_enrich_upgrades"] = dict(base_enrich_totals)
    print(
        f"[4/6] Enriched base synth replay: train={len(base_tasks_tr)} val={len(base_tasks_va)} | "
        f"upgrades={dict(base_enrich_totals)} ({time.perf_counter()-t0:.1f}s)"
    )

    # -----------------------------------------------------------------------
    # 5. Extra v5-style multi-archetype replay (partial_board / yamaha / pioneer / classic_gif)
    #    enriched to 23-class (preserves low-res opamp, iron-core inductors, dashed borders!)
    # -----------------------------------------------------------------------
    extra_archetypes = ["partial_board", "yamaha", "pioneer", "classic_gif"]
    extra_tasks: List[Tuple[int, str, str, str]] = [
        (
            seed + 700_000 + i * 53,
            str(out_dir / "images" / "train" / f"arch23_tr_{i:04d}.png"),
            str(out_dir / "labels" / "train" / f"arch23_tr_{i:04d}.txt"),
            extra_archetypes[i % len(extra_archetypes)],
        )
        for i in range(max(0, extra_replay_train))
    ]
    if extra_tasks:
        with mp.Pool(processes=workers) as pool:
            for cids, st in pool.imap_unordered(_worker_extra_archetype_23cls, extra_tasks, chunksize=8):
                train_cls_counts.update(cids)
                base_enrich_totals.update(st)
    source_stats["extra_archetype_replay_train"] = len(extra_tasks)
    print(f"[5/6] Extra multi-archetype 23-class replay: train={len(extra_tasks)} ({time.perf_counter()-t0:.1f}s)")

    # -----------------------------------------------------------------------
    # 6. Native 23-class rare-class vintage synth + Synthetic vintage hard-negative tables/3D-pkgs
    # -----------------------------------------------------------------------
    rare_tr_tasks = [
        (
            seed + 100_000 + i * 37,
            str(out_dir / "images" / "train" / f"rare23_synth_tr_{i:04d}.png"),
            str(out_dir / "labels" / "train" / f"rare23_synth_tr_{i:04d}.txt"),
        )
        for i in range(rare_synth_train)
    ]
    rare_va_tasks = [
        (
            seed + 500_000 + i * 41,
            str(out_dir / "images" / "val" / f"rare23_synth_val_{i:04d}.png"),
            str(out_dir / "labels" / "val" / f"rare23_synth_val_{i:04d}.txt"),
        )
        for i in range(rare_synth_val)
    ]
    shn_tr_tasks = [
        (
            seed + 900_000 + i * 67,
            str(out_dir / "images" / "train" / f"hn23_synth_tr_{i:04d}.png"),
            str(out_dir / "labels" / "train" / f"hn23_synth_tr_{i:04d}.txt"),
        )
        for i in range(max(0, synth_hard_neg_train))
    ]
    shn_va_tasks = [
        (
            seed + 1_200_000 + i * 71,
            str(out_dir / "images" / "val" / f"hn23_synth_val_{i:04d}.png"),
            str(out_dir / "labels" / "val" / f"hn23_synth_val_{i:04d}.txt"),
        )
        for i in range(max(0, synth_hard_neg_val))
    ]
    if rare_tr_tasks or rare_va_tasks or shn_tr_tasks or shn_va_tasks:
        with mp.Pool(processes=workers) as pool:
            for cids in pool.imap_unordered(_worker_rare_synth, rare_tr_tasks, chunksize=8):
                train_cls_counts.update(cids)
            for cids in pool.imap_unordered(_worker_rare_synth, rare_va_tasks, chunksize=8):
                val_cls_counts.update(cids)
            for n_done in pool.imap_unordered(_worker_hard_neg_synth, shn_tr_tasks, chunksize=8):
                total_hn_train_written += n_done
            for _ in pool.imap_unordered(_worker_hard_neg_synth, shn_va_tasks, chunksize=8):
                pass

    source_stats["rare_synth_train"] = len(rare_tr_tasks)
    source_stats["rare_synth_val"] = len(rare_va_tasks)
    source_stats["synth_hard_neg_train"] = len(shn_tr_tasks)
    source_stats["synth_hard_neg_val"] = len(shn_va_tasks)

    write_data_yaml_23cls(out_dir)

    n_tr = len(list((out_dir / "images" / "train").glob("*.png")))
    n_va = len(list((out_dir / "images" / "val").glob("*.png")))
    hn_pct = round(100.0 * float(total_hn_train_written) / float(max(1, n_tr)), 2)
    vr_ratio = round(float(train_cls_counts[VARRES_CLASS_ID]) / float(max(1, train_cls_counts[0])), 4)
    vc_ratio = round(float(train_cls_counts[VARCAP_CLASS_ID]) / float(max(1, train_cls_counts[1])), 4)

    # Mandatory post-build strict zero-leakage verification across every train image!
    leak_audit = audit_dataset_zero_leakage(out_dir, exclusions)
    if not leak_audit["passed"]:
        raise RuntimeError(f"GOLDEN LEAKAGE DETECTED in dataset_v6: {leak_audit}")

    names_23 = CLASS_NAMES[:23]
    summary = {
        "nc": len(names_23),
        "class_names": list(names_23),
        "train_images": n_tr,
        "val_images": n_va,
        "hard_negative_train_images": int(total_hn_train_written),
        "hard_negative_train_pct": hn_pct,
        "varres_to_res_ratio": vr_ratio,
        "varcap_to_cap_ratio": vc_ratio,
        "build_seconds": round(time.perf_counter() - t0, 2),
        "golden_exclusions_verified": bool(exclusions["manifest_loaded"]),
        "zero_leakage_post_audit": leak_audit,
        "excluded_tiles": excluded_log,
        "source_stats": source_stats,
        "real_enrich_upgrades": dict(enrich_totals),
        "train_class_counts": {names_23[i]: int(train_cls_counts[i]) for i in range(len(names_23))},
        "val_class_counts": {names_23[i]: int(val_cls_counts[i]) for i in range(len(names_23))},
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[6/6] Built 23-class dataset_v6 in {time.perf_counter()-t0:.1f}s | "
        f"train={n_tr} (HN={total_hn_train_written} / {hn_pct:.1f}%) val={n_va} | "
        f"varres/res={vr_ratio:.3f} varcap/cap={vc_ratio:.3f} | zero_leakage={leak_audit['passed']}"
    )
    print("  Train class counts (20..22):", {CLASS_NAMES[i]: train_cls_counts[i] for i in (20, 21, 22)})
    print("  Val class counts   (20..22):", {CLASS_NAMES[i]: val_cls_counts[i] for i in (20, 21, 22)})
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leak-free 23-class YOLOv11n-pose self-improvement dataset at training/dataset_v6/."
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "training" / "dataset_v6")
    parser.add_argument("--base-dataset", type=Path, default=REPO_ROOT / "training" / "dataset")
    parser.add_argument("--multi-dir", type=Path, default=REPO_ROOT / "training" / "multi_brand_tiles")
    parser.add_argument(
        "--golden-manifest",
        type=Path,
        default=REPO_ROOT / "training" / "golden_eval" / "manifest.json",
    )
    parser.add_argument(
        "--accepted-dir",
        type=Path,
        default=REPO_ROOT / "training" / "self_improve_staging" / "accepted",
    )
    parser.add_argument(
        "--hard-negatives-dir",
        type=Path,
        default=REPO_ROOT / "training" / "self_improve_staging" / "hard_negatives",
    )
    parser.add_argument("--rare-synth-train", type=int, default=220)
    parser.add_argument("--rare-synth-val", type=int, default=40)
    parser.add_argument("--extra-replay-train", type=int, default=180)
    parser.add_argument("--synth-hard-neg-train", type=int, default=90)
    parser.add_argument("--synth-hard-neg-val", type=int, default=20)
    parser.add_argument("--base-train-limit", type=int, default=1550)
    parser.add_argument("--base-val-limit", type=int, default=120)
    parser.add_argument("--circuit-copies", type=int, default=4)
    parser.add_argument("--rare-copies", type=int, default=6)
    parser.add_argument("--pnp-copies", type=int, default=12)
    parser.add_argument("--neg-copies", type=int, default=4)
    parser.add_argument("--margin-hn-copies", type=int, default=2)
    parser.add_argument("--staged-hn-copies", type=int, default=3)
    parser.add_argument("--accepted-copies", type=int, default=4)
    parser.add_argument("--no-margin-hns", action="store_true")
    parser.add_argument("--discrete-pad-px", type=float, default=3.5)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--seed", type=int, default=6066)
    parser.add_argument("--clean", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset_v6(
        out_dir=args.out,
        base_dataset=args.base_dataset,
        multi_dir=args.multi_dir,
        golden_manifest=args.golden_manifest,
        accepted_dir=args.accepted_dir,
        hard_negatives_dir=args.hard_negatives_dir,
        rare_synth_train=args.rare_synth_train,
        rare_synth_val=args.rare_synth_val,
        extra_replay_train=args.extra_replay_train,
        synth_hard_neg_train=args.synth_hard_neg_train,
        synth_hard_neg_val=args.synth_hard_neg_val,
        base_train_limit=args.base_train_limit,
        base_val_limit=args.base_val_limit,
        circuit_copies=args.circuit_copies,
        rare_copies=args.rare_copies,
        pnp_copies=args.pnp_copies,
        neg_copies=args.neg_copies,
        margin_hn_copies=args.margin_hn_copies,
        staged_hn_copies=args.staged_hn_copies,
        accepted_copies=args.accepted_copies,
        extract_margin_hns=(not args.no_margin_hns),
        discrete_pad_px=args.discrete_pad_px,
        workers=args.workers,
        seed=args.seed,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
