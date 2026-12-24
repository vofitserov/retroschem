#!/usr/bin/env python3
"""
Stage 3 Zero-Leakage Dataset Builder for `wire_field.onnx`.

Builds a compact, fast-loading dataset under `training/scratch/wire_masks/` (or `--out-dir`)
combining:
  1. Pixel-exact synthetic tiles (`synth_train`, `synth_val`):
       - 40% `generate_scene(..., return_wire_masks=True)`
       - 20% `generate_coil_specialist_sample(..., return_wire_masks=True)`
       - 40% `generate_wire_specialist_sample(seed)`
  2. Real vintage schematic tiles distilled via GT-constrained `trace_pin_connectivity`
     (`real_train` from `tiles_1000_gt` `split == "train"`, `real_val` from `split == "val"`):
       - Strict zero-leakage verification excluding ALL `golden_eval`, `eval20`, `val80`,
         `coil_bench`, `port_bench`, `transistor_bench`, and `shift` (`pioneer_tr_h01..03`,
         `pioneer_tr_ov_01`) tiles/images/parent-sheet rects from training!
       - Anti-noise `ignore_mask` masking unverified traced nets & unexplained wire ink while
         keeping paper background, dotted outlines, colored ink, non-wire text, and component
         bodies as confident negatives.
       - Visual QA mosaic `<out_dir>/distill_qa_mosaic.png` (4 real distilled tiles:
         `RGB | wire_H+V+diag | junc+cross | ignore_mask`).

Disk storage format (compact < 500 MB for 4,500 tiles, ~1 ms load time):
  - `<split>/<sample_id>.jpg`: high-quality (q=95) BGR/RGB image
  - `<split>/<sample_id>_labels.png`: lossless 1-channel bit-packed uint8 PNG encoding all 8
    binary masks (`bit 0=wire_H, 1=wire_V, 2=wire_diag, 3=junction, 4=crossing, 5=comp_body,
    6=ignore, 7=non_wire_outline`).

Runs cleanly under runtime `.venv` (no PyTorch required).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as _dt
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.recognition.wires.profiles import (
    NEURAL_BODY_EXCLUDED_TYPES as COMP_BODY_EXCLUDED_TYPES,
)
from backend.vision_model.wire_field_infer import (
    NUM_WIRE_FIELD_CHANNELS,
    WIRE_FIELD_CHANNELS,
)
from training.pipeline.config import load_all_exclusions
from training.pipeline.utils import sha256_file as _sha256_file

SHIFT_TILE_FILES: Tuple[str, ...] = (
    "pioneer_tr_h01_ha1137_left.png",
    "pioneer_tr_h02_ha1137_center.png",
    "pioneer_tr_h03_ha1137_right.png",
    "pioneer_tr_ov_01.png",
)

# Canonical type mapping from tiles_1000_gt labels -> Element.comp_type
_GT_TYPE_MAP: Dict[str, str] = {
    "res": "res",
    "resistor": "res",
    "varres": "varres",
    "pot": "varres",
    "potentiometer": "varres",
    "cap": "cap",
    "capacitor": "cap",
    "varcap": "varcap",
    "polcap": "polcap",
    "elcap": "polcap",
    "ind": "ind",
    "inductor": "ind",
    "coil": "ind",
    "ind_tapped": "ind_tapped",
    "transformer": "ind",
    "diode": "diode",
    "zener": "zener",
    "led": "diode",
    "npn": "npn",
    "pnp": "pnp",
    "njf": "njf",
    "pjf": "pjf",
    "nmos": "nmos",
    "pmos": "pmos",
    "opamp": "opamp",
    "opamp2": "opamp2",
    "ic": "ic",
    "crystal": "crystal",
    "gnd": "gnd",
    "ground": "gnd",
    "ext_port": "ext_port",
    "port": "ext_port",
    "voltage": "voltage",
    "current": "current",
    "antenna": "antenna",
    "speaker": "speaker",
    "lamp": "lamp",
    "fuse": "fuse",
    "switch": "switch",
    "other": "other",
}


# ---------------------------------------------------------------------------
# Bit-Packed 8-Plane Binary Mask Codec (Lossless & Ultra-Compact, 6ch + 5ch Compat)
# ---------------------------------------------------------------------------

def pack_label_bits(
    masks: np.ndarray,
    comp_body_mask: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bit-pack `(5|6, H, W)` masks + `comp_body_mask` + `ignore_mask` into one `(H, W)` uint8.

    Bit layout (matching `training/train_wire_field.py`):
      - bit 0 = `wire_H`
      - bit 1 = `wire_V`
      - bit 2 = `wire_diag`
      - bit 3 = `junction`
      - bit 4 = `crossing`
      - bit 5 = `comp_body_mask`
      - bit 6 = `ignore_mask`
      - bit 7 = `non_wire_outline` (`masks[5]` when 6-ch; 0 for backward-compat 5-ch inputs)
    """
    if masks.ndim != 3 or masks.shape[0] not in (5, NUM_WIRE_FIELD_CHANNELS):
        raise ValueError(f"Expected masks shape (5|{NUM_WIRE_FIELD_CHANNELS}, H, W), got {masks.shape}")
    h, w = masks.shape[1:]
    if comp_body_mask.shape[:2] != (h, w):
        raise ValueError(f"comp_body_mask shape {comp_body_mask.shape} != {(h, w)}")
    packed = np.zeros((h, w), dtype=np.uint8)
    for b in range(5):
        packed |= ((masks[b] > 127).astype(np.uint8) << b)
    packed |= ((comp_body_mask > 127).astype(np.uint8) << 5)
    if ignore_mask is not None:
        if ignore_mask.shape[:2] != (h, w):
            raise ValueError(f"ignore_mask shape {ignore_mask.shape} != {(h, w)}")
        packed |= ((ignore_mask > 127).astype(np.uint8) << 6)
    if masks.shape[0] == NUM_WIRE_FIELD_CHANNELS:
        packed |= ((masks[5] > 127).astype(np.uint8) << 7)
    return packed


def unpack_label_bits(packed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode bit-packed `(H, W)` uint8 PNG -> `(masks_6ch, comp_body_mask, ignore_mask)` in `{0, 255}`.

    Decodes bit 7 into `masks_6ch[5]` (`non_wire_outline`), matching `train_wire_field.py`.
    Legacy 5-channel PNGs (bit 7 == 0) decode cleanly with `masks_6ch[5]` all zeros.
    """
    if packed.ndim != 2:
        raise ValueError(f"Expected 2D packed label array, got {packed.shape}")
    h, w = packed.shape
    masks_6ch = np.empty((NUM_WIRE_FIELD_CHANNELS, h, w), dtype=np.uint8)
    for b in range(5):
        masks_6ch[b] = np.where((packed & (1 << b)) != 0, 255, 0).astype(np.uint8)
    masks_6ch[5] = np.where((packed & (1 << 7)) != 0, 255, 0).astype(np.uint8)
    comp_body_mask = np.where((packed & (1 << 5)) != 0, 255, 0).astype(np.uint8)
    ignore_mask = np.where((packed & (1 << 6)) != 0, 255, 0).astype(np.uint8)
    return masks_6ch, comp_body_mask, ignore_mask


# ---------------------------------------------------------------------------
# Path Resolution & Zero-Leakage Exclusions
# ---------------------------------------------------------------------------

def get_data_roots() -> List[Path]:
    """Ordered candidate repository/data roots (worktree, RETROSCHEM_DATA_ROOT)."""
    roots: List[Path] = [REPO_ROOT]
    env_root = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        if all(p.resolve() != r.resolve() for r in roots):
            roots.append(p)
    return roots


def resolve_repo_path(rel: str | Path, *, data_root: Optional[Path] = None) -> Path:
    """Resolve a repository-relative path across explicit `data_root`, worktree, env, and main checkout."""
    p = Path(rel)
    if p.is_absolute():
        return p
    roots = ([Path(data_root)] if data_root is not None else []) + get_data_roots()
    for root in roots:
        cand = root / p
        if cand.exists():
            return cand
    return roots[0] / p


def _infer_schematic_id_from_str(s: str) -> str:
    low = Path(str(s).replace("\\", "/")).name.lower()
    if "360edf" in low or "pioneer_sx550" in low or "pioneer_tr_" in low:
        return "pioneer_sx550"
    for cand in (
        "pioneer_sx626", "pioneer_sx727", "pioneer_sx750", "pioneer_sx780", "pioneer_sx3700",
        "yamaha_cr600", "yamaha_cr620", "yamaha_cr800", "yamaha_cr1020",
        "toshiba_sa304", "toshiba_sa400", "toshiba_sa500", "toshiba_sa725",
    ):
        if cand in low:
            return cand
    return ""


def _xyxy_overlaps_xywh(xyxy: Sequence[int], xywh: Sequence[int]) -> bool:
    ax0, ay0, ax1, ay1 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
    bx0, by0, bw, bh = int(xywh[0]), int(xywh[1]), int(xywh[2]), int(xywh[3])
    bx1, by1 = bx0 + max(1, bw), by0 + max(1, bh)
    return not (ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1)


def load_wire_field_exclusions(data_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load complete zero-leakage exclusion sets across EVERY held-out benchmark."""
    from training.pipeline.exclusions import load_wire_field_exclusions as _load_wire_field_exclusions

    return _load_wire_field_exclusions(data_root=data_root)


def is_tile_excluded_for_train(
    tile_meta: Dict[str, Any],
    exclusions: Dict[str, Any],
) -> Optional[str]:
    """Return exclusion reason string if `tile_meta` overlaps any held-out benchmark, else `None`."""
    tid = str(tile_meta.get("tile_id") or "").strip()
    if tid and tid in exclusions["excluded_tile_ids"]:
        return f"excluded_tile_id:{tid}"
    sha = str(tile_meta.get("image_sha256") or "").strip()
    if sha and sha in exclusions["excluded_sha256s"]:
        return f"excluded_sha256:{sha[:12]}"
    sid = str(tile_meta.get("schematic_id") or "").strip()
    xyxy = tile_meta.get("native_xyxy")
    if sid and isinstance(xyxy, (list, tuple)) and len(xyxy) == 4:
        for rect in exclusions["exclusion_rects_by_schematic"].get(sid, ()):
            if _xyxy_overlaps_xywh(xyxy, rect):
                return f"excluded_spatial_rect:{sid}:{list(rect)}"
    return None


def assert_zero_leakage(
    train_records: Sequence[Dict[str, Any]],
    exclusions: Dict[str, Any],
) -> None:
    """Strictly assert ZERO overlap between emitted train samples and ALL excluded tiles/images/rects."""
    violations: List[str] = []
    for rec in train_records:
        reason = is_tile_excluded_for_train(rec, exclusions)
        if reason is not None:
            violations.append(f"{rec.get('sample_id', rec.get('tile_id', '?'))} -> {reason}")
    if violations:
        preview = "; ".join(violations[:5])
        raise RuntimeError(
            f"Zero-leakage check FAILED ({len(violations)} train sample(s) overlap held-out benchmarks): {preview}"
        )


# ---------------------------------------------------------------------------
# Synthetic Tile Generation Worker
# ---------------------------------------------------------------------------

def _generate_one_synth_task(args: Tuple[int, str, int, str]) -> Dict[str, Any]:
    """Worker generating one synthetic tile (40% scene, 20% coil, 40% hard-wire specialist)."""
    idx, split_name, seed, out_split_dir = args
    from training.datagen.synth.synth_circuits import (
        generate_coil_specialist_sample,
        generate_scene,
        generate_wire_specialist_sample,
    )

    # Deterministic 40% / 20% / 40% schedule via idx % 10
    bucket = idx % 10
    if bucket < 4:
        kind = "scene"
        img, _anns, wm = generate_scene(seed, return_wire_masks=True)
    elif bucket < 6:
        kind = "coil_specialist"
        img, _anns, wm = generate_coil_specialist_sample(seed, return_wire_masks=True)
    else:
        kind = "wire_specialist"
        img, _anns, wm = generate_wire_specialist_sample(seed)

    h, w = img.shape[:2]
    masks_raw = wm["masks"]
    if masks_raw.shape[0] == NUM_WIRE_FIELD_CHANNELS:
        masks_6ch = masks_raw
    elif masks_raw.shape[0] == 5:
        out_ch = wm.get("non_wire_outline")
        if out_ch is None or out_ch.shape[:2] != (h, w):
            out_ch = np.zeros((h, w), dtype=np.uint8)
        masks_6ch = np.concatenate([masks_raw, out_ch[None, :, :]], axis=0)
    else:
        raise ValueError(f"Unexpected synthetic masks shape: {masks_raw.shape}")
    comp_body = wm["comp_body_mask"]
    ignore = np.zeros((h, w), dtype=np.uint8)
    packed = pack_label_bits(masks_6ch, comp_body, ignore)

    sample_id = f"{split_name}_{idx:05d}_{kind}"
    split_dir = Path(out_split_dir)
    img_p = split_dir / f"{sample_id}.jpg"
    lbl_p = split_dir / f"{sample_id}_labels.png"
    cv2.imwrite(str(img_p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(lbl_p), packed, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    pos_px = [int(np.count_nonzero(masks_6ch[c] > 127)) for c in range(NUM_WIRE_FIELD_CHANNELS)]
    return {
        "sample_id": sample_id,
        "split": split_name,
        "origin": "synthetic",
        "generator": kind,
        "seed": int(seed),
        "width": int(w),
        "height": int(h),
        "image_rel": f"{split_name}/{img_p.name}",
        "label_rel": f"{split_name}/{lbl_p.name}",
        "pos_pixels": pos_px,
        "ignore_fraction": 0.0,
    }


# ---------------------------------------------------------------------------
# Real GT-Constrained Schematic Distillation Worker
# ---------------------------------------------------------------------------

def _binarize_neutral_tile(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Clean neutral-ink binarization matching `cv_pipeline` (strips red/pink/blue callouts)."""
    from backend.common.color import non_neutral_ink_mask

    h, w = gray.shape[:2]
    blk = max(21, min(61, (min(h, w) // 16) | 1))
    adap = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blk,
        14,
    )
    # Also include clearly dark ink that adaptive window might miss on thick bus bars
    bg_lum = float(np.clip(np.percentile(gray[::4, ::4], 85), 180.0, 255.0))
    dark_thr = max(40, int(round(bg_lum - 58.0)))
    binary = cv2.bitwise_or(adap, np.where(gray <= dark_thr, 255, 0).astype(np.uint8))

    colored = non_neutral_ink_mask(bgr, sensitivity="default", gray=gray)
    if np.any(colored):
        binary[colored] = 0
    return binary


def _infer_pin_side(px: float, py: float, bx: float, by: float, bw: float, bh: float) -> str:
    """Infer nearest box face (`L`/`R`/`T`/`B`) for a GT pin."""
    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    dx = (px - cx) / max(1.0, 0.5 * bw)
    dy = (py - cy) / max(1.0, 0.5 * bh)
    if abs(dx) >= abs(dy):
        return "L" if dx < 0 else "R"
    return "T" if dy < 0 else "B"


def _parse_gt_components(gt_data: Dict[str, Any], h: int, w: int) -> Tuple[List[Any], Dict[str, Dict[str, Any]]]:
    """Parse GT component dicts into Stage 1 `Element` objects and pin metadata."""
    from backend.recognition.core.types import Element, Pin

    elements: List[Element] = []
    comp_meta: Dict[str, Dict[str, Any]] = {}
    for c in gt_data.get("components") or ():
        cid = str(c.get("id") or "").strip()
        raw_t = str(c.get("type") or "other").strip().lower()
        ctype = _GT_TYPE_MAP.get(raw_t, raw_t)
        bn = c.get("bbox_norm")
        if not cid or not isinstance(bn, list) or len(bn) != 4:
            continue
        x1, y1 = float(min(bn[0], bn[2])) * w, float(min(bn[1], bn[3])) * h
        x2, y2 = float(max(bn[0], bn[2])) * w, float(max(bn[1], bn[3])) * h
        bx, by = max(0, int(round(x1))), max(0, int(round(y1)))
        bw, bh = max(2, int(round(x2 - x1))), max(2, int(round(y2 - y1)))
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        pins: List[Pin] = []
        gt_pins_xy: Dict[str, Tuple[float, float]] = {}
        for p in c.get("pins") or ():
            if p.get("x_norm") is None or p.get("y_norm") is None:
                continue
            pname = str(p.get("name") or "").strip() or f"p{len(pins)}"
            px, py = float(p["x_norm"]) * w, float(p["y_norm"]) * h
            side = "C" if ctype == "ext_port" else _infer_pin_side(px, py, x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))
            pins.append(Pin(name=pname, x=px, y=py, side=side, source="vision"))
            gt_pins_xy[pname] = (px, py)

        elements.append(
            Element(
                id=cid,
                comp_type=ctype,
                bbox=(bx, by, bw, bh),
                cx=cx,
                cy=cy,
                rotation="R90" if bw >= bh else "R0",
                confidence=0.95,
                pins=pins,
                extras={"source": "gt_distill"},
            )
        )
        comp_meta[cid] = {"comp_type": ctype, "pins": gt_pins_xy, "cx": cx, "cy": cy}
    return elements, comp_meta


def _parse_gt_text_tokens(gt_data: Dict[str, Any], h: int, w: int) -> List[Any]:
    """Parse GT text annotations into `AnnotatedTextToken` instances."""
    from backend.recognition.core.vector_graph import AnnotatedTextToken

    cat_to_role = {
        "refdes": "refdes",
        "value": "value",
        "part_number": "part_number",
        "net-label": "net",
        "net_label": "net",
        "voltage": "net",
    }
    ocr_tokens: List[AnnotatedTextToken] = []
    for t in gt_data.get("texts") or ():
        bn = t.get("bbox_norm")
        txt = str(t.get("text") or "").strip()
        if not txt or not isinstance(bn, list) or len(bn) != 4:
            continue
        tx1 = max(0, int(round(float(min(bn[0], bn[2])) * w)))
        ty1 = max(0, int(round(float(min(bn[1], bn[3])) * h)))
        tx2 = min(w, int(round(float(max(bn[0], bn[2])) * w)))
        ty2 = min(h, int(round(float(max(bn[1], bn[3])) * h)))
        if tx2 <= tx1 + 2 or ty2 <= ty1 + 2:
            continue
        role = cat_to_role.get(str(t.get("category") or "other").strip().lower(), "other")
        ocr_tokens.append(
            AnnotatedTextToken(
                text=txt,
                raw_text=txt,
                cx=0.5 * (tx1 + tx2),
                cy=0.5 * (ty1 + ty2),
                bbox=(tx1, ty1, tx2 - tx1, ty2 - ty1),
                score=0.95,
                role=role,
            )
        )
    return ocr_tokens


def _parse_gt_point_list(items: Sequence[Dict[str, Any]], w: int, h: int) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    for item in items:
        if item.get("x_norm") is None or item.get("y_norm") is None:
            continue
        conf = 0.95 if str(item.get("agreed_by") or "").lower() == "both" else 0.55
        out.append((float(item["x_norm"]) * w, float(item["y_norm"]) * h, conf))
    return out


def _gt_json_to_elements_and_tokens(
    gt_data: Dict[str, Any],
    h: int,
    w: int,
) -> Tuple[
    List[Any],
    List[Any],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    Dict[str, Dict[str, Any]],
]:
    """Convert a `tiles_1000_gt/labels/*.json` payload into Stage 1 inputs."""
    elements, comp_meta = _parse_gt_components(gt_data, h, w)
    ocr_tokens = _parse_gt_text_tokens(gt_data, h, w)
    gt_juncs = _parse_gt_point_list(gt_data.get("junctions") or (), w, h)
    gt_cross = _parse_gt_point_list(gt_data.get("crossings") or (), w, h)
    return elements, ocr_tokens, gt_juncs, gt_cross, comp_meta


def _erase_gt_text_safely(
    clean_binary: np.ndarray,
    ocr_tokens: Sequence[Any],
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask GT text boxes from `clean_binary` while healing crossing straight wires."""
    from backend.recognition.stages.s2_ocr import heal_wire_intersections_across_mask

    h, w = clean_binary.shape[:2]
    text_box_mask = np.zeros((h, w), dtype=np.uint8)
    for tok in ocr_tokens:
        tx, ty, tw, th = (int(v) for v in tok.bbox)
        if tw < 4 or th < 4 or min(tw, th) > 180 or max(tw, th) > 800:
            continue
        x0 = max(0, tx)
        y0 = max(0, ty)
        x1 = min(w, tx + tw)
        y1 = min(h, ty + th)
        if x1 > x0 and y1 > y0:
            text_box_mask[y0:y1, x0:x1] = 255

    # Do not erase component interior glyphs
    erase_mask = np.where((text_box_mask > 0) & (comp_body_mask == 0), 255, 0).astype(np.uint8)
    no_text = clean_binary.copy()
    no_text[erase_mask > 0] = 0
    if np.any(erase_mask > 0):
        no_text, _ = heal_wire_intersections_across_mask(
            clean_binary,
            erase_mask,
            no_text,
            stroke_w=stroke_w,
            max_bridge_gap=max(24, int(round(stroke_w * 9.0))),
        )
    return no_text, text_box_mask


def _call_build_component_body_masks(
    h: int,
    w: int,
    comp_elements: List[Any],
    valid_gnds: List[Any],
    vg: Any,
    solid_bin: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, Any, Any]:
    """Invoke `_build_component_body_masks` compatibly before and after `vg` removal."""
    from backend.recognition.wires.body_masks import _build_component_body_masks

    if "vg" in inspect.signature(_build_component_body_masks).parameters:
        return _build_component_body_masks(h, w, comp_elements, valid_gnds, vg, solid_bin, stroke_w)
    return _build_component_body_masks(h, w, comp_elements, valid_gnds, solid_bin, stroke_w)


def _build_gt_ground_mask(gt_grounds: Sequence[Any], h: int, w: int, stroke_w: float) -> np.ndarray:
    """Build boolean mask covering GT ground symbols so they remain confident non-outline negatives."""
    gt_gnd_mask = np.zeros((h, w), dtype=np.uint8)
    gnd_pad = max(2, int(round(stroke_w * 0.65)))
    for g in gt_grounds:
        gx, gy, gw, gh = g.bbox
        y0 = max(0, gy + max(1, int(round(gh * 0.15))))
        y1 = min(h, gy + gh + gnd_pad)
        x0 = max(0, gx - gnd_pad)
        x1 = min(w, gx + gw + gnd_pad)
        if x1 > x0 and y1 > y0:
            gt_gnd_mask[y0:y1, x0:x1] = 255
    return gt_gnd_mask > 0


def _collect_gt_and_traced_nets(
    gt_data: Dict[str, Any],
    trace_res: Any,
    comp_meta: Dict[str, Dict[str, Any]],
    stroke_w: float,
) -> Tuple[List[Set[str]], Dict[str, Set[str]], Set[str]]:
    """Build canonical pin-level GT net sets and Stage-1 traced net member sets."""
    gnd_comp_ids = {cid for cid, m in comp_meta.items() if m["comp_type"] == "gnd"}

    def _canon(mem: str) -> str:
        return "__GND__" if mem.split(".", 1)[0] in gnd_comp_ids else mem

    gt_net_members: List[Set[str]] = []
    for n in gt_data.get("nets") or ():
        mems = {_canon(str(m)) for m in (n.get("members") or ()) if str(m).strip()}
        if len(mems) >= 2:
            gt_net_members.append(mems)

    traced_net_members: Dict[str, Set[str]] = defaultdict(set)
    for comp_id, pin_map in trace_res.element_pin_nets.items():
        for pname, net_nm in pin_map.items():
            traced_net_members[net_nm].add(_canon(f"{comp_id}.{pname}"))
    for c_idx, touches in trace_res.comp_touches.items():
        if c_idx < 0 or c_idx >= len(trace_res.comp_elements):
            continue
        el = trace_res.comp_elements[c_idx]
        if el.id in gnd_comp_ids:
            continue
        pins_xy = (comp_meta.get(el.id) or {}).get("pins") or {}
        for pt in touches:
            if pt.port_name:
                traced_net_members[pt.net_name].add(_canon(f"{el.id}.{pt.port_name}"))
            elif pins_xy:
                best_pn = min(pins_xy.keys(), key=lambda pn: math.hypot(pt.x - pins_xy[pn][0], pt.y - pins_xy[pn][1]))
                if math.hypot(pt.x - pins_xy[best_pn][0], pt.y - pins_xy[best_pn][1]) <= max(20.0, stroke_w * 7.0):
                    traced_net_members[pt.net_name].add(_canon(f"{el.id}.{best_pn}"))
    if any(s.net_name == "0" for s in trace_res.traced_segments) or "0" in traced_net_members:
        traced_net_members["0"].add("__GND__")

    all_traced_net_names = {s.net_name for s in trace_res.traced_segments if s.net_name}
    return gt_net_members, traced_net_members, all_traced_net_names


def _verify_traced_nets_against_gt(
    all_traced_net_names: Set[str],
    traced_net_members: Dict[str, Set[str]],
    gt_net_members: List[Set[str]],
) -> Tuple[Set[str], Set[str]]:
    """Partition traced nets into `(verified_nets, unverified_nets)` rejecting any cross-net short."""
    verified_nets: Set[str] = set()
    unverified_nets: Set[str] = set()
    for net_nm in all_traced_net_names:
        t_mems = traced_net_members.get(net_nm, set())
        if len(t_mems) < 2:
            unverified_nets.add(net_nm)
            continue

        matching_gt_idxs: List[Tuple[int, int]] = []
        distinct_gt_hits: Set[int] = set()
        for g_idx, g_mems in enumerate(gt_net_members):
            inter = len(t_mems & g_mems)
            if inter >= 2:
                matching_gt_idxs.append((g_idx, inter))
            if inter >= 1 and len((t_mems & g_mems) - {"__GND__"}) >= 1:
                distinct_gt_hits.add(g_idx)

        non_gnd_gt_hits = [gi for gi in distinct_gt_hits if "__GND__" not in gt_net_members[gi]]
        if matching_gt_idxs and len(non_gnd_gt_hits) <= 1:
            best_g = max(matching_gt_idxs, key=lambda kv: kv[1])[0]
            allowed_mems = set(gt_net_members[best_g])
            if "__GND__" in allowed_mems:
                for gm in gt_net_members:
                    if "__GND__" in gm:
                        allowed_mems |= gm
            shorted_other = any(
                m not in allowed_mems and any(m in gm for gm in gt_net_members)
                for m in t_mems
            )
            if not shorted_other:
                verified_nets.add(net_nm)
                continue
        unverified_nets.add(net_nm)
    return verified_nets, unverified_nets


def _rasterize_verified_wire_segments(
    trace_res: Any,
    verified_nets: Set[str],
    masks_6ch: np.ndarray,
    ignore_mask: np.ndarray,
    cb_bool: np.ndarray,
    stroke_w: float,
    wire_t: int,
    unver_t: int,
) -> np.ndarray:
    """Rasterize verified wire segments into ch 0..2 and unverified segments into `ignore_mask`."""
    for seg in trace_res.traced_segments:
        if math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1) < 1.5:
            continue
        p1 = (int(round(seg.x1)), int(round(seg.y1)))
        p2 = (int(round(seg.x2)), int(round(seg.y2)))
        if seg.net_name in verified_nets:
            dx, dy = abs(seg.x2 - seg.x1), abs(seg.y2 - seg.y1)
            if seg.orient == "H" or (dx > 0.0 and dy / dx < 0.176327):
                ch = 0
            elif seg.orient == "V" or (dy > 0.0 and dx / dy < 0.176327):
                ch = 1
            else:
                ch = 2
            seg_t = max(wire_t, int(round(max(1.0, float(getattr(seg, "hw", 0.5 * stroke_w))) * 2.0)))
            seg_t = min(seg_t, max(4, int(round(stroke_w * 2.2))))
            cv2.line(masks_6ch[ch], p1, p2, 255, seg_t, cv2.LINE_8)
        else:
            cv2.line(ignore_mask, p1, p2, 255, unver_t, cv2.LINE_8)

    for c in range(3):
        masks_6ch[c][cb_bool] = 0
    return np.bitwise_or(np.bitwise_or(masks_6ch[0], masks_6ch[1]), masks_6ch[2])


def _stamp_junc_cross_channels(
    trace_res: Any,
    verified_nets: Set[str],
    gt_juncs: Sequence[Tuple[float, float, float]],
    gt_cross: Sequence[Tuple[float, float, float]],
    masks_6ch: np.ndarray,
    ignore_mask: np.ndarray,
    cb_bool: np.ndarray,
    verified_wire_union: np.ndarray,
    disc_r: int,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Collect and stamp strictly disjoint verified junction (ch 3) & crossing (ch 4) discs."""
    h, w = cb_bool.shape
    k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * disc_r + 1, 2 * disc_r + 1))
    near_verified_wire = cv2.dilate(verified_wire_union, k_near) > 0

    ver_juncs: List[Tuple[float, float]] = []
    ver_cross: List[Tuple[float, float]] = []
    for tj in trace_res.traced_junctions:
        if tj.net_name in verified_nets:
            ver_juncs.append((float(tj.x), float(tj.y)))
        else:
            cv2.circle(ignore_mask, (int(round(tj.x)), int(round(tj.y))), disc_r + 2, 255, -1, cv2.LINE_8)

    for tc in trace_res.traced_crossings:
        if tc.h_net in verified_nets and tc.v_net in verified_nets and tc.h_net != tc.v_net:
            ver_cross.append((float(tc.x), float(tc.y)))
        elif (tc.h_net in verified_nets or tc.v_net in verified_nets) and any(
            math.hypot(tc.x - gx, tc.y - gy) <= disc_r * 1.8 and gc >= 0.85 for gx, gy, gc in gt_cross
        ):
            ver_cross.append((float(tc.x), float(tc.y)))
        else:
            cv2.circle(ignore_mask, (int(round(tc.x)), int(round(tc.y))), disc_r + 2, 255, -1, cv2.LINE_8)

    for gt_pts, dst_list in ((gt_juncs, ver_juncs), (gt_cross, ver_cross)):
        for gx, gy, gconf in gt_pts:
            ix, iy = max(0, min(w - 1, int(round(gx)))), max(0, min(h - 1, int(round(gy))))
            if cb_bool[iy, ix]:
                continue
            if gconf >= 0.85 and near_verified_wire[iy, ix]:
                if not any(math.hypot(gx - vx, gy - vy) <= disc_r for vx, vy in dst_list):
                    dst_list.append((gx, gy))
            elif not any(math.hypot(gx - vx, gy - vy) <= disc_r for vx, vy in dst_list):
                cv2.circle(ignore_mask, (ix, iy), disc_r + 2, 255, -1, cv2.LINE_8)

    for src_pts, opp_pts, ch in ((ver_juncs, ver_cross, 3), (ver_cross, ver_juncs, 4)):
        for px, py in src_pts:
            d_opp = min((math.hypot(px - ox, py - oy) for ox, oy in opp_pts), default=1e9)
            r_eff = disc_r if d_opp > (2.0 * disc_r + 1.5) else max(2, min(disc_r, int(math.floor(0.5 * d_opp)) - 1))
            cv2.circle(masks_6ch[ch], (int(round(px)), int(round(py))), r_eff, 255, -1, cv2.LINE_8)

    jc_ov = (masks_6ch[3] > 0) & (masks_6ch[4] > 0)
    if np.any(jc_ov):
        masks_6ch[3][jc_ov] = 0
        masks_6ch[4][jc_ov] = 0
        ignore_mask[jc_ov] = 255
    return ver_juncs, ver_cross


def _finalize_outline_and_ignore_masks(
    orig_bin: np.ndarray,
    no_text_bin: np.ndarray,
    text_box_mask: np.ndarray,
    refined_dotted_mask: np.ndarray,
    masks_6ch: np.ndarray,
    ignore_mask: np.ndarray,
    verified_wire_union: np.ndarray,
    cb_bool: np.ndarray,
    gt_gnd_bool: np.ndarray,
    wire_t: int,
) -> int:
    """Populate Channel 5 (`non_wire_outline`) and finalize anti-noise `ignore_mask`."""
    outline_pos = (
        (refined_dotted_mask > 0)
        & (verified_wire_union == 0)
        & (~cb_bool)
        & (~gt_gnd_bool)
    )
    masks_6ch[5][outline_pos] = 255
    for c in range(3):
        masks_6ch[c][outline_pos] = 0

    k_ver_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wire_t + 3, 2 * wire_t + 3))
    ver_any_dil = cv2.dilate(
        np.bitwise_or(verified_wire_union, np.bitwise_or(masks_6ch[3], masks_6ch[4])),
        k_ver_dil,
    ) > 0
    text_b = text_box_mask > 0
    unexplained_ink = (
        (no_text_bin > 0) & (~cb_bool) & (~gt_gnd_bool) & (~outline_pos) & (~text_b) & (~ver_any_dil)
    )
    if np.any(unexplained_ink):
        k_ign = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wire_t + 3, 2 * wire_t + 3))
        ign_unexp = (cv2.dilate(unexplained_ink.astype(np.uint8) * 255, k_ign) > 0) & (~cb_bool) & (~gt_gnd_bool) & (~outline_pos)
        ignore_mask[ign_unexp] = 255

    verified_pos = (verified_wire_union > 0) | (masks_6ch[3] > 0) | (masks_6ch[4] > 0)
    ignore_mask[verified_pos] = 0
    ignore_mask[outline_pos] = 0
    ignore_mask[cb_bool] = 0
    ignore_mask[gt_gnd_bool & (~verified_pos)] = 0
    ocr_glyphs = (orig_bin > 0) & text_b & (no_text_bin == 0) & (~verified_pos) & (~outline_pos)
    ignore_mask[ocr_glyphs] = 0
    return int(np.count_nonzero(outline_pos))


def _prepare_tile_stage1_inputs(
    bgr: np.ndarray,
    gt_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Binarize tile, run post-component outline refinement, and build body/GND/no-text masks."""
    from backend.recognition.core.vector_graph import VectorGraph
    from backend.recognition.stages.s4_outlines import refine_dotted_outlines_post_components
    from backend.recognition.wires.body_masks import _is_valid_gnd_element
    from backend.recognition.wires.repair import estimate_wire_stroke_width
    from training.datagen.synth.outline_teacher import detect_dotted_dashed_outlines

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    orig_bin = _binarize_neutral_tile(bgr, gray)
    stroke_w = max(1.2, float(estimate_wire_stroke_width(orig_bin) or 1.8))

    elements, ocr_tokens, gt_juncs, gt_cross, comp_meta = _gt_json_to_elements_and_tokens(gt_data, h, w)
    vg = VectorGraph(width=w, height=h, avg_stroke_width=stroke_w)
    gt_elements = [el for el in elements if el.comp_type != "gnd"]
    gt_grounds = [el for el in elements if el.comp_type == "gnd"]

    refined_dd, refined_clean_bin, _ = refine_dotted_outlines_post_components(
        orig_bin,
        elements=gt_elements,
        grounds=gt_grounds,
        ocr_tokens=ocr_tokens,
        stroke_w=stroke_w,
        protect_crossing_wires=True,
        detect_fn=detect_dotted_dashed_outlines,
    )
    refined_dotted_mask = (
        refined_dd.mask
        if refined_dd.mask is not None and refined_dd.mask.shape[:2] == (h, w)
        else np.zeros((h, w), dtype=np.uint8)
    )
    comp_elements = [el for el in elements if el.comp_type not in COMP_BODY_EXCLUDED_TYPES]
    valid_gnds = [g for g in gt_grounds if _is_valid_gnd_element(g, refined_clean_bin, gt_elements)]
    comp_body_mask, _, _ = _call_build_component_body_masks(
        h, w, comp_elements, valid_gnds, vg, refined_clean_bin, stroke_w
    )
    comp_body_mask = np.where(comp_body_mask > 0, 255, 0).astype(np.uint8)
    gt_gnd_bool = _build_gt_ground_mask(gt_grounds, h, w, stroke_w)
    no_text_bin, text_box_mask = _erase_gt_text_safely(refined_clean_bin, ocr_tokens, comp_body_mask, stroke_w)
    return {
        "gray": gray,
        "orig_bin": orig_bin,
        "stroke_w": stroke_w,
        "elements": elements,
        "ocr_tokens": ocr_tokens,
        "gt_juncs": gt_juncs,
        "gt_cross": gt_cross,
        "comp_meta": comp_meta,
        "vg": vg,
        "refined_dotted_mask": refined_dotted_mask,
        "refined_dotted_tracks": list(refined_dd.tracks or ()),
        "comp_body_mask": comp_body_mask,
        "gt_gnd_bool": gt_gnd_bool,
        "no_text_bin": no_text_bin,
        "text_box_mask": text_box_mask,
    }


def _distill_one_real_tile_core(
    bgr: np.ndarray,
    gt_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Run GT-constrained Stage 1 teacher distillation on one real schematic tile."""
    from backend.recognition.wires.tracer import trace_pin_connectivity

    h, w = bgr.shape[:2]
    prep = _prepare_tile_stage1_inputs(bgr, gt_data)
    stroke_w = prep["stroke_w"]
    comp_body_mask = prep["comp_body_mask"]

    trace_res = trace_pin_connectivity(
        prep["no_text_bin"],
        prep["vg"],
        prep["elements"],
        yolo_junctions=prep["gt_juncs"],
        yolo_crossings=prep["gt_cross"],
        ocr_tokens=prep["ocr_tokens"],
        gray=prep["gray"],
        bgr=bgr,
        dotted_mask=prep["refined_dotted_mask"],
        dotted_tracks=prep["refined_dotted_tracks"],
        promote_boundary_ports=True,
        prune_unanchored_segments=False,
    )

    gt_net_members, traced_net_members, all_traced_net_names = _collect_gt_and_traced_nets(
        gt_data, trace_res, prep["comp_meta"], stroke_w
    )
    verified_nets, unverified_nets = _verify_traced_nets_against_gt(
        all_traced_net_names, traced_net_members, gt_net_members
    )

    masks_6ch = np.zeros((NUM_WIRE_FIELD_CHANNELS, h, w), dtype=np.uint8)
    ignore_mask = np.zeros((h, w), dtype=np.uint8)
    wire_t = max(2, int(round(stroke_w)))
    unver_t = max(5, int(round(stroke_w * 2.4)))
    disc_r = max(4, int(round(2.5 * stroke_w)))
    cb_bool = comp_body_mask > 0

    verified_wire_union = _rasterize_verified_wire_segments(
        trace_res, verified_nets, masks_6ch, ignore_mask, cb_bool, stroke_w, wire_t, unver_t
    )
    ver_juncs, ver_cross = _stamp_junc_cross_channels(
        trace_res, verified_nets, prep["gt_juncs"], prep["gt_cross"],
        masks_6ch, ignore_mask, cb_bool, verified_wire_union, disc_r,
    )
    n_outline_px = _finalize_outline_and_ignore_masks(
        prep["orig_bin"], prep["no_text_bin"], prep["text_box_mask"], prep["refined_dotted_mask"],
        masks_6ch, ignore_mask, verified_wire_union, cb_bool, prep["gt_gnd_bool"], wire_t,
    )

    return {
        "masks_6ch": masks_6ch,
        "comp_body_mask": comp_body_mask,
        "ignore_mask": ignore_mask,
        "stats": {
            "stroke_w": round(stroke_w, 2),
            "n_gt_nets": len(gt_net_members),
            "n_traced_nets": len(all_traced_net_names),
            "n_verified_nets": len(verified_nets),
            "n_unverified_nets": len(unverified_nets),
            "n_verified_juncs": len(ver_juncs),
            "n_verified_cross": len(ver_cross),
            "n_outline_pixels": n_outline_px,
            "n_outline_tracks": len(prep["refined_dotted_tracks"]),
            "ignore_fraction": round(float(np.mean(ignore_mask > 127)), 4),
        },
    }


def _distill_one_real_task(args: Tuple[Dict[str, Any], str, str, str, str]) -> Dict[str, Any]:
    """Worker distilling one real `tiles_1000_gt` tile and writing PNG + bit-packed labels."""
    tile_meta, split_name, img_path_str, label_path_str, out_split_dir = args
    img_p = Path(img_path_str)
    lbl_p = Path(label_path_str)

    bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read tile image: {img_p}")
    gt_data = json.loads(lbl_p.read_text(encoding="utf-8"))

    res = _distill_one_real_tile_core(bgr, gt_data)
    masks_6ch = res["masks_6ch"]
    comp_body = res["comp_body_mask"]
    ignore = res["ignore_mask"]
    packed = pack_label_bits(masks_6ch, comp_body, ignore)

    tid = str(tile_meta["tile_id"])
    sample_id = f"{split_name}_{tid}"
    split_dir = Path(out_split_dir)
    out_img_p = split_dir / f"{sample_id}.jpg"
    out_lbl_p = split_dir / f"{sample_id}_labels.png"
    cv2.imwrite(str(out_img_p), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_lbl_p), packed, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    h, w = bgr.shape[:2]
    pos_px = [int(np.count_nonzero(masks_6ch[c] > 127)) for c in range(NUM_WIRE_FIELD_CHANNELS)]
    return {
        "sample_id": sample_id,
        "tile_id": tid,
        "split": split_name,
        "origin": "real",
        "brand": tile_meta.get("brand"),
        "schematic_id": tile_meta.get("schematic_id"),
        "native_xyxy": tile_meta.get("native_xyxy"),
        "image_sha256": tile_meta.get("image_sha256") or _sha256_file(img_p),
        "width": int(w),
        "height": int(h),
        "image_rel": f"{split_name}/{out_img_p.name}",
        "label_rel": f"{split_name}/{out_lbl_p.name}",
        "pos_pixels": pos_px,
        "ignore_fraction": res["stats"]["ignore_fraction"],
        "distill_stats": res["stats"],
    }


# ---------------------------------------------------------------------------
# Visual QA Mosaic (4 Real Distilled Tiles: RGB | wires | junc+cross | outline | ignore)
# ---------------------------------------------------------------------------

def render_distill_qa_mosaic(
    out_dir: Path,
    real_records: Sequence[Dict[str, Any]],
    *,
    max_rows: int = 4,
    panel_size: Tuple[int, int] = (320, 320),
) -> Optional[Path]:
    """Save `<out_dir>/distill_qa_mosaic.png` showing 4 real distilled tiles side-by-side:
    `RGB | wire_H+V+diag | junc+cross | non_wire_outline(magenta) | ignore_mask(amber)`.
    """
    if not real_records:
        return None
    # Prefer tiles with BOTH verified wires and refined non_wire_outline positives
    def _rank_rec(r: Dict[str, Any]) -> Tuple[int, int, int]:
        pp = r.get("pos_pixels") or []
        has_wire = int(sum(pp[:3]) > 0)
        out_px = int(pp[5]) if len(pp) >= 6 else 0
        has_out = int(out_px > 0)
        jc_px = int(sum(pp[3:5]))
        return (has_out and has_wire, has_wire, out_px + jc_px)

    sorted_recs = sorted(real_records, key=_rank_rec, reverse=True)
    chosen = sorted_recs[:max_rows]
    pw, ph = int(panel_size[0]), int(panel_size[1])
    pad = 8
    header_h = 32
    row_h = ph + 24

    canvas_w = 5 * pw + 6 * pad
    canvas_h = header_h + len(chosen) * (row_h + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    cv2.putText(
        canvas,
        "Real 6-Ch GT-Distilled QA  |  Col1: RGB  |  Col2: wire_H(B) V(M) diag(O)  |  Col3: junc(G) cross(R)  |  Col4: non_wire_outline(Mag)  |  Col5: ignore(Amb)+body(Teal)",
        (pad, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    def _fit_panel(img_bgr: np.ndarray) -> np.ndarray:
        ih, iw = img_bgr.shape[:2]
        scale = min(pw / float(max(1, iw)), ph / float(max(1, ih)))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST)
        out = np.full((ph, pw, 3), 40, dtype=np.uint8)
        ox, oy = (pw - nw) // 2, (ph - nh) // 2
        out[oy : oy + nh, ox : ox + nw] = resized
        return out

    for r_idx, rec in enumerate(chosen):
        img = cv2.imread(str(out_dir / rec["image_rel"]), cv2.IMREAD_COLOR)
        packed = cv2.imread(str(out_dir / rec["label_rel"]), cv2.IMREAD_GRAYSCALE)
        if img is None or packed is None:
            continue
        m6, cb, ign = unpack_label_bits(packed)
        dim_bg = (img.astype(np.float32) * 0.45 + 130.0).clip(0, 255).astype(np.uint8)

        # Panel 2: wire_H (blue), wire_V (magenta), wire_diag (orange) + faint comp_body (slate)
        p_wires = dim_bg.copy()
        p_wires[cb > 127] = (p_wires[cb > 127].astype(np.float32) * 0.65 + np.array([150, 90, 45]) * 0.35).astype(np.uint8)
        p_wires[m6[0] > 127] = (230, 90, 20)     # BGR blue
        p_wires[m6[1] > 127] = (210, 40, 220)    # BGR magenta
        p_wires[m6[2] > 127] = (20, 145, 255)    # BGR orange

        # Panel 3: junction (green) + crossing (red)
        p_jc = dim_bg.copy()
        p_jc[m6[3] > 127] = (40, 220, 60)        # BGR green
        p_jc[m6[4] > 127] = (40, 50, 245)        # BGR red

        # Panel 4: non_wire_outline (bright magenta) + faint verified wires (teal) for visual disjointness QA
        p_out = dim_bg.copy()
        w_any = (m6[0] > 127) | (m6[1] > 127) | (m6[2] > 127)
        p_out[w_any] = (180, 150, 40)            # BGR teal (verified wires)
        p_out[m6[5] > 127] = (235, 30, 245)      # BGR bright magenta (non_wire_outline)

        # Panel 5: ignore_mask (amber) + comp_body (teal)
        p_ign = dim_bg.copy()
        p_ign[cb > 127] = (170, 140, 50)
        p_ign[ign > 127] = (30, 185, 245)

        y_top = header_h + r_idx * (row_h + pad) + pad
        ds = rec.get("distill_stats") or {}
        out_px = int(np.count_nonzero(m6[5] > 127))
        caption = (
            f"{rec.get('tile_id', rec['sample_id'])} | "
            f"ver_nets={ds.get('n_verified_nets', '?')}/{ds.get('n_traced_nets', '?')} "
            f"(gt={ds.get('n_gt_nets', '?')}) | outline={out_px}px | ign={rec.get('ignore_fraction', 0.0):.1%}"
        )
        cv2.putText(canvas, caption, (pad, y_top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 230, 245), 1, cv2.LINE_AA)

        for col_idx, panel in enumerate((img, p_wires, p_jc, p_out, p_ign)):
            x_left = pad + col_idx * (pw + pad)
            canvas[y_top + 22 : y_top + 22 + ph, x_left : x_left + pw] = _fit_panel(panel)

    mosaic_path = out_dir / "distill_qa_mosaic.png"
    cv2.imwrite(str(mosaic_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return mosaic_path


# ---------------------------------------------------------------------------
# Dataset Builder Orchestrator
# ---------------------------------------------------------------------------

def _run_parallel_tasks(fn: Callable[[Any], Dict[str, Any]], tasks: Sequence[Any], n_workers: int) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    if n_workers == 1 or len(tasks) <= 2:
        return [fn(t) for t in tasks]
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["sample_id"])
    return results


def _collect_real_distill_tasks(
    out_p: Path,
    exclusions: Dict[str, Any],
    data_root: Optional[Path],
    max_real_train: Optional[int],
    max_real_val: Optional[int],
) -> Tuple[
    List[Tuple[Dict[str, Any], str, str, str, str]],
    List[Tuple[Dict[str, Any], str, str, str, str]],
    List[Dict[str, str]],
    List[Dict[str, str]],
]:
    """Select leak-free `tiles_1000_gt` train and val tasks for real distillation."""
    gt_man_p = resolve_repo_path("training/sources/tile_labels/manifest.json", data_root=data_root)
    real_train_tasks: List[Tuple[Dict[str, Any], str, str, str, str]] = []
    real_val_tasks: List[Tuple[Dict[str, Any], str, str, str, str]] = []
    excluded_train_log: List[Dict[str, str]] = []
    excluded_val_log: List[Dict[str, str]] = []
    if not gt_man_p.is_file():
        return real_train_tasks, real_val_tasks, excluded_train_log, excluded_val_log

    gt_man = json.loads(gt_man_p.read_text(encoding="utf-8"))
    for t in sorted(gt_man.get("tiles") or (), key=lambda item: str(item.get("tile_id") or "")):
        if not t.get("has_connection_gt") or not t.get("label_path"):
            continue
        sp = str(t.get("split") or "").strip().lower()
        img_p = resolve_repo_path(t["image_path"], data_root=data_root)
        lbl_p = resolve_repo_path(t["label_path"], data_root=data_root)
        if not img_p.is_file() or not lbl_p.is_file():
            continue

        if sp == "train":
            reason = is_tile_excluded_for_train(t, exclusions)
            if reason is not None:
                excluded_train_log.append({"tile_id": str(t["tile_id"]), "reason": reason})
                continue
            if max_real_train is None or len(real_train_tasks) < int(max_real_train):
                real_train_tasks.append((t, "real_train", str(img_p), str(lbl_p), str(out_p / "real_train")))
        elif sp == "val":
            tid = str(t.get("tile_id") or "")
            sha = str(t.get("image_sha256") or "")
            if tid in exclusions["val_blocked_tile_ids"] or sha in exclusions["val_blocked_sha256s"]:
                excluded_val_log.append({"tile_id": tid, "reason": "blocked_in_val"})
                continue
            if max_real_val is None or len(real_val_tasks) < int(max_real_val):
                real_val_tasks.append((t, "real_val", str(img_p), str(lbl_p), str(out_p / "real_val")))
    return real_train_tasks, real_val_tasks, excluded_train_log, excluded_val_log


def _compute_distill_summary(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {"count": 0}
    ver_nets = sum(int((r.get("distill_stats") or {}).get("n_verified_nets", 0)) for r in recs)
    tr_nets = sum(int((r.get("distill_stats") or {}).get("n_traced_nets", 0)) for r in recs)
    gt_nets = sum(int((r.get("distill_stats") or {}).get("n_gt_nets", 0)) for r in recs)
    out_px = sum(int((r.get("distill_stats") or {}).get("n_outline_pixels", 0)) for r in recs)
    out_tiles = sum(1 for r in recs if int((r.get("distill_stats") or {}).get("n_outline_pixels", 0)) > 0)
    mean_ign = float(np.mean([float(r.get("ignore_fraction", 0.0)) for r in recs]))
    return {
        "count": len(recs),
        "total_gt_nets": gt_nets,
        "total_traced_nets": tr_nets,
        "total_verified_nets": ver_nets,
        "verified_vs_traced_ratio": round(ver_nets / float(max(1, tr_nets)), 4),
        "outline_positive_tiles": out_tiles,
        "total_outline_pixels": out_px,
        "mean_ignore_fraction": round(mean_ign, 4),
    }


def _compute_channel_stats(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tot_px = [0] * NUM_WIRE_FIELD_CHANNELS
    pos_tiles = [0] * NUM_WIRE_FIELD_CHANNELS
    total_area = 0
    for r in recs:
        total_area += int(r.get("width", 0)) * int(r.get("height", 0))
        pp = r.get("pos_pixels") or []
        for c in range(min(NUM_WIRE_FIELD_CHANNELS, len(pp))):
            v = int(pp[c])
            tot_px[c] += v
            if v > 0:
                pos_tiles[c] += 1
    return {
        "num_tiles": len(recs),
        "total_pixels": total_area,
        "per_channel": {
            WIRE_FIELD_CHANNELS[c]: {
                "pos_pixels": tot_px[c],
                "pos_tiles": pos_tiles[c],
                "pos_tile_fraction": round(pos_tiles[c] / float(max(1, len(recs))), 4),
                "pos_pixel_percent": round(100.0 * tot_px[c] / float(max(1, total_area)), 4),
            }
            for c in range(NUM_WIRE_FIELD_CHANNELS)
        },
    }


def _build_wire_field_manifest(
    *,
    exclusions: Dict[str, Any],
    excluded_train_count: int,
    excluded_val_count: int,
    mosaic_p: Optional[Path],
    elapsed_s: float,
    synth_train_recs: List[Dict[str, Any]],
    synth_val_recs: List[Dict[str, Any]],
    real_train_recs: List[Dict[str, Any]],
    real_val_recs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": 2,
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "channels": list(WIRE_FIELD_CHANNELS),
        "label_encoding": {
            "format": "bitpacked_uint8_png",
            "bits": {
                "0": "wire_H",
                "1": "wire_V",
                "2": "wire_diag",
                "3": "junction",
                "4": "crossing",
                "5": "comp_body_mask",
                "6": "ignore_mask",
                "7": "non_wire_outline",
            },
        },
        "zero_leakage_verified": True,
        "exclusions_summary": exclusions["counts"],
        "excluded_train_candidates_count": excluded_train_count,
        "excluded_val_candidates_count": excluded_val_count,
        "qa_mosaic": mosaic_p.name if mosaic_p is not None else None,
        "elapsed_sec": elapsed_s,
        "counts": {
            "synth_train": len(synth_train_recs),
            "synth_val": len(synth_val_recs),
            "real_train": len(real_train_recs),
            "real_val": len(real_val_recs),
        },
        "channel_stats": {
            "synth_train": _compute_channel_stats(synth_train_recs),
            "synth_val": _compute_channel_stats(synth_val_recs),
            "real_train": _compute_channel_stats(real_train_recs),
            "real_val": _compute_channel_stats(real_val_recs),
        },
        "distillation_summary": {
            "real_train": _compute_distill_summary(real_train_recs),
            "real_val": _compute_distill_summary(real_val_recs),
        },
        "splits": {
            "synth_train": synth_train_recs,
            "synth_val": synth_val_recs,
            "real_train": real_train_recs,
            "real_val": real_val_recs,
        },
    }


def build_wire_field_dataset(
    out_dir: str | Path,
    *,
    n_synth: int = 3500,
    synth_val: int = 200,
    max_real_train: Optional[int] = None,
    max_real_val: Optional[int] = None,
    workers: int = 4,
    seed: int = 20260301,
    data_root: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Build complete zero-leakage synthetic + real GT-distilled wire-field dataset."""
    t_start = time.perf_counter()
    out_p = Path(out_dir)
    for sp in ("synth_train", "synth_val", "real_train", "real_val"):
        (out_p / sp).mkdir(parents=True, exist_ok=True)

    exclusions = load_wire_field_exclusions(data_root=data_root)
    if verbose:
        c = exclusions["counts"]
        print(
            f"[wire-field-dataset] Loaded zero-leakage exclusions: "
            f"tile_ids={c['total_excluded_tile_ids']}, sha256s={c['total_excluded_sha256s']}, "
            f"rects={c['total_excluded_rects']} "
            f"(golden={c['golden_eval_tiles']}, eval20={c['eval20_tiles']}, val80={c['val80_tiles']}, "
            f"coil={c['coil_bench_tiles']}, port={c['port_bench_examples']}, "
            f"transistor={c['transistor_bench_tiles']}, shift={c['shift_tiles']})"
        )

    n_workers = max(1, int(workers))
    synth_train_tasks = [(i, "synth_train", seed + i, str(out_p / "synth_train")) for i in range(max(0, int(n_synth)))]
    synth_val_tasks = [(i, "synth_val", seed + 1_000_000 + i, str(out_p / "synth_val")) for i in range(max(0, int(synth_val)))]
    if verbose:
        print(
            f"[wire-field-dataset] Generating {len(synth_train_tasks)} synth_train + "
            f"{len(synth_val_tasks)} synth_val tiles (workers={n_workers})..."
        )
    synth_train_recs = _run_parallel_tasks(_generate_one_synth_task, synth_train_tasks, n_workers)
    synth_val_recs = _run_parallel_tasks(_generate_one_synth_task, synth_val_tasks, n_workers)

    real_train_tasks, real_val_tasks, excluded_train_log, excluded_val_log = _collect_real_distill_tasks(
        out_p, exclusions, data_root, max_real_train, max_real_val
    )
    if verbose:
        print(
            f"[wire-field-dataset] Real tiles selected: real_train={len(real_train_tasks)} "
            f"(filtered_out={len(excluded_train_log)}), real_val={len(real_val_tasks)} "
            f"(filtered_out={len(excluded_val_log)}). Running GT-constrained distillation..."
        )
    real_train_recs = _run_parallel_tasks(_distill_one_real_task, real_train_tasks, n_workers)
    real_val_recs = _run_parallel_tasks(_distill_one_real_task, real_val_tasks, n_workers)

    assert_zero_leakage(real_train_recs, exclusions)
    mosaic_p = render_distill_qa_mosaic(out_p, real_train_recs + real_val_recs, max_rows=4)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    manifest = _build_wire_field_manifest(
        exclusions=exclusions,
        excluded_train_count=len(excluded_train_log),
        excluded_val_count=len(excluded_val_log),
        mosaic_p=mosaic_p,
        elapsed_s=elapsed_s,
        synth_train_recs=synth_train_recs,
        synth_val_recs=synth_val_recs,
        real_train_recs=real_train_recs,
        real_val_recs=real_val_recs,
    )
    man_path = out_p / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(
            f"[wire-field-dataset] Done in {elapsed_s:.1f}s -> {man_path} "
            f"(counts={manifest['counts']}, real_train_distill={manifest['distillation_summary']['real_train']})"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Stage 3 zero-leakage synthetic + real GT-distilled wire-field dataset."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "training" / "scratch" / "wire_masks",
        help="Output dataset directory.",
    )
    parser.add_argument(
        "--n-synth",
        "--synth-train",
        dest="n_synth",
        type=int,
        default=3500,
        help="Number of synthetic train tiles.",
    )
    parser.add_argument("--synth-val", type=int, default=200, help="Number of synthetic val tiles.")
    parser.add_argument(
        "--max-real-train",
        type=int,
        default=None,
        help="Optional cap on real GT-distilled train tiles (default: all zero-leakage train tiles).",
    )
    parser.add_argument(
        "--max-real-val",
        type=int,
        default=None,
        help="Optional cap on real GT-distilled val tiles (default: all clean val tiles).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--seed", type=int, default=20260301, help="Base RNG seed.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke build (--n-synth 12 --synth-val 4 --max-real-train 4 --max-real-val 2).",
    )
    args = parser.parse_args()

    n_synth = 12 if args.smoke else args.n_synth
    synth_val = 4 if args.smoke else args.synth_val
    max_real_train = 4 if args.smoke else args.max_real_train
    max_real_val = 2 if args.smoke else args.max_real_val

    build_wire_field_dataset(
        out_dir=args.out_dir,
        n_synth=n_synth,
        synth_val=synth_val,
        max_real_train=max_real_train,
        max_real_val=max_real_val,
        workers=args.workers,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()
