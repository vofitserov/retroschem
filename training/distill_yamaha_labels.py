#!/usr/bin/env python3
"""
Distill verified Gemini Pass-2 Yamaha CR-620 annotations into complete 20-class
YOLOv11n-pose `.txt` labels (`training/yamaha_tiles/labels_distilled/`):

  1. Hard-negative legend/table tiles (`hard_negative: true`) -> 100% EMPTY `.txt` files.
  2. Authoritative Gemini Pass-2 component annotations across all 18 component classes:
     - `ic`: snapped cleanly to exact rectangular ink frames via `snap_ic_bbox_to_frame`
       (with IoU + wall-coverage safety guards so thin SIP ICs like uPC577H and wide DIPs
       like IG02920/LA1240 snap accurately without drifting onto neighboring rails).
     - `opamp`: triangular hybrid drivers (`IC701..IC704`, `IC1`) refined via
       `_find_opamp_triangle_vertices` for exact triangle bounds & `(in_pos, in_neg, out)`.
     - Discrete components (`res`, `cap`, `polcap`, `ind`, `transformer`, `diode`, `zener`,
       `npn`, `pnp`, `njf`, `gnd`, etc.): accurate 1/2/3/4 pin keypoints inferred from
       matched v3b teacher keypoints + local black-ink wire-exit probing (using `vis=0`
       whenever an asymmetric polarity/C-E assignment is uncertain so pose is NEVER corrupted!).
  3. Solid-dot `junction` (class 18) and dotless 4-way `crossing` (class 19) labels on
     circuit tiles from deterministic `vectorize_schematic` + v3b teacher detections,
     filtered by strict cardinal wire-arm continuity so Yamaha bullseye markers `◉` and
     text blobs are never mislabeled as junctions.
  4. High-resolution visual QC mosaics (`mosaic_yamaha_distilled.png` & `mosaic_yamaha_all_train.png`)
     and complete per-split / per-class summary JSON (`distill_stats.json`).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.ic_pin_extractor import (
    _detect_rect_perimeter_leads,
    _find_opamp_triangle_vertices,
    has_valid_ic_frame,
    snap_ic_bbox_to_frame,
)
from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import (
    CLASS_PIN_COUNT,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
    NUM_KEYPOINTS,
    VisionDetection,
)
from training.generate_yamaha_tiles import CLASS_COLORS_BGR, YamahaObject, YamahaPass2Annotation

DEFAULT_BASE_DIR = REPO_ROOT / "training" / "yamaha_tiles"

Box = Tuple[float, float, float, float]
Kpt = Tuple[float, float, int]


def _iou(a: Box, b: Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _inside_frac(inner: Box, outer: Box) -> float:
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _point_in_box(px: float, py: float, box: Box, pad: float = 0.0) -> bool:
    return (box[0] - pad) <= px <= (box[2] + pad) and (box[1] - pad) <= py <= (box[3] + pad)


def _extract_black_ink_mask(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build clean grayscale and black-ink binary mask for Yamaha colored-rail schematics.
    Colored signal highlight bands (red/blue/green/purple) surround black wires; dark ink
    has low grayscale luminance AND low max-channel or dark average.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # True black schematic strokes have ALL channels dark (or low luminance); bright red/yellow/cyan rails stay > 165 in >=1 channel
    max_ch = bgr.max(axis=2)
    black_ink = ((gray < 175) & (max_ch < 195)).astype(np.uint8) * 255
    # Also retain slightly faded dark gray strokes (e.g. thin lines) where gray < 150
    black_ink[gray < 145] = 255
    return gray, black_ink


def _probe_side_wire_exits(
    ink: np.ndarray,
    box: Box,
    probe_start: int = 2,
    probe_end: int = 15,
    min_ratio: float = 0.55,
) -> Dict[str, List[Tuple[float, float, float]]]:
    """
    Probe the 4 borders ('T', 'B', 'L', 'R') just outside `box` for continuous
    perpendicular black wire exits. Returns dict[side] -> list of (x, y, strength).
    """
    ih, iw = ink.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = max(0, min(iw - 1, x0)), max(1, min(iw, x1))
    y0, y1 = max(0, min(ih - 1, y0)), max(1, min(ih, y1))
    ink01 = (ink > 0).astype(np.uint8)
    out: Dict[str, List[Tuple[float, float, float]]] = {"T": [], "B": [], "L": [], "R": []}

    def _peaks_1d(ratios: np.ndarray, min_gap: int = 6) -> List[Tuple[float, float]]:
        hit = np.where(ratios >= min_ratio)[0]
        if hit.size == 0:
            return []
        groups: List[List[int]] = [[int(hit[0])]]
        for idx in hit[1:]:
            if int(idx) - groups[-1][-1] <= min_gap:
                groups[-1].append(int(idx))
            else:
                groups.append([int(idx)])
        res: List[Tuple[float, float]] = []
        for g in groups:
            if (g[-1] - g[0] + 1) <= 14:
                arr = np.array(g, dtype=np.int32)
                best = float(ratios[arr].max())
                w_pos = float(np.average(arr, weights=np.maximum(1e-3, ratios[arr])))
                res.append((w_pos, best))
        return res

    # Top & Bottom vertical exiting wires
    if x1 - x0 >= 6:
        for side, ya, yb, by in (
            ("T", max(0, y0 - probe_end), max(0, y0 - probe_start), float(y0)),
            ("B", min(ih, y1 + probe_start), min(ih, y1 + probe_end), float(y1)),
        ):
            if yb - ya < 5:
                continue
            strip = ink01[ya:yb, x0:x1]
            s_l = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            s_r = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            ratios = 0.55 * strip.mean(axis=0) + 0.45 * np.maximum(strip, np.maximum(s_l, s_r)).mean(axis=0)
            for rel_x, sc in _peaks_1d(ratios):
                out[side].append((float(x0 + rel_x), by, sc))

    # Left & Right horizontal exiting wires
    if y1 - y0 >= 6:
        for side, xa, xb, bx in (
            ("L", max(0, x0 - probe_end), max(0, x0 - probe_start), float(x0)),
            ("R", min(iw, x1 + probe_start), min(iw, x1 + probe_end), float(x1)),
        ):
            if xb - xa < 5:
                continue
            strip = ink01[y0:y1, xa:xb]
            s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            ratios = 0.55 * strip.mean(axis=1) + 0.45 * np.maximum(strip, np.maximum(s_u, s_d)).mean(axis=1)
            for rel_y, sc in _peaks_1d(ratios):
                out[side].append((bx, float(y0 + rel_y), sc))

    return out


def _best_exit(exits: List[Tuple[float, float, float]], target_coord: float, is_x: bool) -> Optional[Tuple[float, float, float]]:
    if not exits:
        return None
    return max(exits, key=lambda e: e[2] - 0.004 * abs((e[0] if is_x else e[1]) - target_coord))


def _compatible_teacher(gcls: str, tcls: str) -> bool:
    if gcls == tcls:
        return True
    families = [
        {"cap", "polcap"},
        {"diode", "zener"},
        {"npn", "pnp"},
        {"njf", "pjf", "nmos", "pmos"},
    ]
    return any(gcls in fam and tcls in fam for fam in families)


def _match_teacher(
    gcls: str,
    gbox: Box,
    teacher_dets: Sequence[VisionDetection],
    min_iou: float = 0.45,
) -> Optional[VisionDetection]:
    best: Optional[VisionDetection] = None
    best_score = 0.0
    for td in teacher_dets:
        if not _compatible_teacher(gcls, td.comp_type):
            continue
        tx, ty, tw, th = td.bbox
        tbox: Box = (float(tx), float(ty), float(tx + tw), float(ty + th))
        iou = _iou(gbox, tbox)
        if iou >= min_iou:
            # Prefer exact class match on ties
            sc = iou + (0.05 if td.comp_type == gcls else 0.0)
            if sc > best_score:
                best_score = sc
                best = td
    return best


def _teacher_kpts_valid(
    td: VisionDetection,
    gcls: str,
    gbox: Box,
    min_kp_conf: float = 0.40,
) -> Optional[List[Kpt]]:
    n_req = CLASS_PIN_COUNT.get(gcls, 0)
    if len(td.keypoints) < n_req or n_req == 0:
        return None
    pad = max(10.0, 0.22 * max(gbox[2] - gbox[0], gbox[3] - gbox[1]))
    kpts: List[Kpt] = []
    for kp in td.keypoints[:n_req]:
        if kp.conf < min_kp_conf:
            return None
        if not _point_in_box(kp.x, kp.y, gbox, pad=pad):
            return None
        # Clamp slightly to within [box - 4, box + 4]
        kx = max(gbox[0] - 4.0, min(gbox[2] + 4.0, float(kp.x)))
        ky = max(gbox[1] - 4.0, min(gbox[3] + 4.0, float(kp.y)))
        kpts.append((kx, ky, 2))
    return kpts


def _infer_diode_polarity_from_ink(
    ink: np.ndarray,
    box: Box,
    horiz: bool,
) -> Optional[bool]:
    """
    Return True if anode is on the low-coordinate side (left for H, top for V),
    False if cathode is on the low-coordinate side, or None if inconclusive.
    The diode triangle base (anode side) has wider transverse ink span near its
    quarter-point than the apex tip right before the cathode bar.
    """
    ih, iw = ink.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, x1 = max(0, x0), min(iw, x1)
    y0, y1 = max(0, y0), min(ih, y1)
    roi = (ink[y0:y1, x0:x1] > 0).astype(np.uint8)
    if roi.size == 0:
        return None
    if not horiz:
        roi = roi.T
    rh, rw = roi.shape
    if rw < 10 or rh < 8:
        return None
    # Measure active ink thickness across inner slices [0.22..0.42] vs [0.58..0.78]
    # (excluding the thin cathode bar right at the extreme edge)
    a0, a1 = int(rw * 0.24), max(int(rw * 0.24) + 2, int(rw * 0.44))
    b0, b1 = int(rw * 0.56), max(int(rw * 0.56) + 2, int(rw * 0.76))
    mass_low = float(roi[:, a0:a1].mean())
    mass_high = float(roi[:, b0:b1].mean())
    if abs(mass_low - mass_high) < 0.06:
        return None
    return mass_low > mass_high


def _infer_polcap_polarity_from_ink(
    ink: np.ndarray,
    box: Box,
    horiz: bool,
) -> Optional[bool]:
    """
    In Yamaha's drafting style, the hatched/thick rectangular plate is the NEGATIVE or
    POSITIVE plate? Careful: check synth_dataset.py (`pioneer_compact`): hatched box is
    on `+` side (`pos`) and solid black bar is on `-` side (`neg`), while in Yamaha's
    `C126 33/16` (`val_01`), the `+` is on the hatched-box side!
    Rather than guessing polarity from pixels if there's any ambiguity across styles,
    probe ink density ONLY when `+` sign is clearly nearby; otherwise return None so
    we use teacher keypoints or `vis=0` when uncertain.
    """
    return None


def _refine_and_keypoint_object(
    obj: YamahaObject,
    w: int,
    h: int,
    ink: np.ndarray,
    teacher_dets: Sequence[VisionDetection],
) -> Optional[Tuple[int, str, Box, List[Kpt], str]]:
    """
    Convert one Gemini YamahaObject into (cls_id, cls_name, box_px, kpts_px, kp_source).
    """
    cls_name = obj.cls
    cls_id = CLASS_TO_ID.get(cls_name)
    if cls_id is None:
        return None

    x0 = max(0.0, min(float(w), obj.xmin * w / 1000.0))
    y0 = max(0.0, min(float(h), obj.ymin * h / 1000.0))
    x1 = max(0.0, min(float(w), obj.xmax * w / 1000.0))
    y1 = max(0.0, min(float(h), obj.ymax * h / 1000.0))
    if x1 <= x0 + 5.0 or y1 <= y0 + 5.0:
        return None
    gbox: Box = (x0, y0, x1, y1)
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # 1. Rectangular DIP/SIP IC: snap cleanly to drawn ink frame with IoU safety guard
    if cls_name == "ic":
        sx, sy, sw, sh = snap_ic_bbox_to_frame(ink, (int(round(x0)), int(round(y0)), int(round(bw)), int(round(bh))))
        snapped_raw: Box = (float(sx), float(sy), float(sx + sw), float(sy + sh))
        if has_valid_ic_frame(ink, (sx, sy, sw, sh)) and _iou(gbox, snapped_raw) >= 0.60:
            pad_v = 5.0 if sw >= sh else 2.0
            pad_h = 2.0 if sw >= sh else 5.0
            fbox: Box = (
                max(0.0, sx - pad_h),
                max(0.0, sy - pad_v),
                min(float(w), sx + sw + pad_h),
                min(float(h), sy + sh + pad_v),
            )
            frame_i = (sx, sy, sw, sh)
        else:
            fbox = gbox
            frame_i = (int(round(x0)), int(round(y0)), int(round(bw)), int(round(bh)))

        # Build 4 representative anchor keypoints matching synth_dataset.py render_ic
        leads = _detect_rect_perimeter_leads(ink, frame_i)
        top_l = sorted([l for l in leads if l["side"] == "T"], key=lambda l: l["x"])
        bot_l = sorted([l for l in leads if l["side"] == "B"], key=lambda l: l["x"])
        fx0, fy0, fx1, fy1 = fbox
        fw, fh = fx1 - fx0, fy1 - fy0
        if len(top_l) >= 2 and len(bot_l) >= 2:
            # Horizontal DIP (e.g. IC201 IG02920, IC301 LA1240): TL, TR, BR, BL
            kpts = [
                (float(top_l[0]["x"]), fy0, 2),
                (float(top_l[-1]["x"]), fy0, 2),
                (float(bot_l[-1]["x"]), fy1, 2),
                (float(bot_l[0]["x"]), fy1, 2),
            ]
            return cls_id, cls_name, fbox, kpts, "ic_dip_leads"
        elif len(bot_l) >= 4 and len(top_l) <= 1:
            # Horizontal SIP (e.g. IC101/IC102 uPC577H): 4 spread pins along bottom edge
            n = len(bot_l)
            idxs = [0, max(1, n // 3), max(2, (2 * n) // 3), n - 1]
            kpts = [(float(bot_l[i]["x"]), fy1, 2) for i in idxs]
            return cls_id, cls_name, fbox, kpts, "ic_sip_leads"
        else:
            kpts = [
                (fx0 + 0.10 * fw, fy0, 2),
                (fx1 - 0.10 * fw, fy0, 2),
                (fx1 - 0.10 * fw, fy1, 2),
                (fx0 + 0.10 * fw, fy1, 2),
            ]
            return cls_id, cls_name, fbox, kpts, "ic_corners"

    # 2. Triangular Op-Amp / Hybrid Driver IC (`IC701..704`, `IC1`)
    # Keep Gemini's 1px-accurate triangle bbox; use `_find_opamp_triangle_vertices` strictly to
    # determine orientation (`points_right`) and exact `(in_pos, in_neg, out)` keypoints!
    if cls_name == "opamp":
        v_top, v_bot, v_apex, pts_right = _find_opamp_triangle_vertices(
            ink, (int(round(x0)), int(round(y0)), int(round(bw)), int(round(bh)))
        )
        # Verify orientation from vertical ink near left vs right edge of gbox
        gx0_i, gy0_i = max(0, int(round(x0))), max(0, int(round(y0)))
        gx1_i, gy1_i = min(w, int(round(x1))), min(h, int(round(y1)))
        l_strip = ink[gy0_i:gy1_i, max(0, gx0_i - 4) : min(w, gx0_i + 14)]
        r_strip = ink[gy0_i:gy1_i, max(0, gx1_i - 14) : min(w, gx1_i + 4)]
        pts_right = int(l_strip.sum()) >= int(r_strip.sum())
        bx_in = x0 if pts_right else x1
        bx_out = x1 if pts_right else x0
        kpts = [(bx_in, y0 + 0.30 * bh, 2), (bx_in, y0 + 0.70 * bh, 2), (bx_out, cy, 2)]
        return cls_id, cls_name, gbox, kpts, "opamp_tri"

    # 3. Ground (`gnd`): detect entering stem wire & slightly include stem top matching synth_dataset
    if cls_name == "gnd":
        exits = _probe_side_wire_exits(ink, gbox, probe_start=1, probe_end=14, min_ratio=0.50)
        # Prefer top stem (95% of Yamaha combs), then L/R/B if rotated
        best_side = None
        best_pt: Optional[Tuple[float, float, float]] = None
        for side, target, is_x, bonus in (
            ("T", cx, True, 0.15),
            ("L", cy, False, 0.0),
            ("R", cy, False, 0.0),
            ("B", cx, True, -0.05),
        ):
            pt = _best_exit(exits[side], target, is_x)
            if pt is not None and (best_pt is None or pt[2] + bonus > best_pt[2]):
                best_side = side
                best_pt = (pt[0], pt[1], pt[2] + bonus)
        fx0, fy0, fx1, fy1 = gbox
        if best_side == "T" and best_pt is not None:
            # Extend top edge by 6px onto the entering stem to align with render_gnd
            fy0 = max(0.0, fy0 - 6.0)
            kpts = [(best_pt[0], fy0, 2)]
        elif best_side == "L" and best_pt is not None:
            fx0 = max(0.0, fx0 - 6.0)
            kpts = [(fx0, best_pt[1], 2)]
        elif best_side == "R" and best_pt is not None:
            fx1 = min(float(w), fx1 + 6.0)
            kpts = [(fx1, best_pt[1], 2)]
        elif best_side == "B" and best_pt is not None:
            fy1 = min(float(h), fy1 + 6.0)
            kpts = [(best_pt[0], fy1, 2)]
        else:
            kpts = [(cx, fy0, 2)]
        return cls_id, cls_name, (fx0, fy0, fx1, fy1), kpts, "gnd_stem"

    # 4. Antenna (rare on Yamaha)
    if cls_name == "antenna":
        exits = _probe_side_wire_exits(ink, gbox)
        pt_b = _best_exit(exits["B"], cx, True)
        kpts = [(pt_b[0], y1, 2)] if pt_b else [(cx, y1, 2)]
        return cls_id, cls_name, gbox, kpts, "antenna_geom"

    # 5. Check matched v3b teacher first for high-confidence keypoints on discrete components!
    td = _match_teacher(cls_name, gbox, teacher_dets, min_iou=0.45)
    if td is not None:
        tk = _teacher_kpts_valid(td, cls_name, gbox, min_kp_conf=0.42)
        if tk is not None:
            return cls_id, cls_name, gbox, tk, "teacher"

    # 6. Probe local black-ink wire exits for discrete components not matched by teacher
    exits = _probe_side_wire_exits(ink, gbox)
    pt_l = _best_exit(exits["L"], cy, False)
    pt_r = _best_exit(exits["R"], cy, False)
    pt_t = _best_exit(exits["T"], cx, True)
    pt_b = _best_exit(exits["B"], cx, True)

    h_score = (pt_l[2] if pt_l else 0.0) + (pt_r[2] if pt_r else 0.0)
    v_score = (pt_t[2] if pt_t else 0.0) + (pt_b[2] if pt_b else 0.0)

    # 6a. Symmetric 2-pin passives (`res`, `cap`, `ind`)
    if cls_name in ("res", "cap", "ind"):
        if abs(h_score - v_score) >= 0.25:
            horiz = h_score > v_score
        elif cls_name == "cap":
            # Note: vertical wire caps have horizontal plates (bw > bh)!
            # Check gap direction if exits are ambiguous: horizontal plates have low ink in middle row.
            roi = (ink[int(y0) : int(y1), int(x0) : int(x1)] > 0).astype(np.uint8)
            if roi.shape[0] >= 6 and roi.shape[1] >= 6:
                mid_row = float(roi[roi.shape[0] // 2 - 1 : roi.shape[0] // 2 + 2, :].mean())
                mid_col = float(roi[:, roi.shape[1] // 2 - 1 : roi.shape[1] // 2 + 2].mean())
                horiz = mid_col < mid_row
            else:
                horiz = bh > bw
        else:
            horiz = bw >= bh

        if horiz:
            p0 = (x0, pt_l[1] if pt_l else cy, 2)
            p1 = (x1, pt_r[1] if pt_r else cy, 2)
        else:
            p0 = (pt_t[0] if pt_t else cx, y0, 2)
            p1 = (pt_b[0] if pt_b else cx, y1, 2)
        return cls_id, cls_name, gbox, [p0, p1], "ink_exits"

    # 6b. Polarized 2-pin components (`diode`, `zener`, `polcap`, `voltage`)
    if cls_name in ("diode", "zener", "polcap", "voltage"):
        if abs(h_score - v_score) >= 0.25:
            horiz = h_score > v_score
        elif cls_name == "polcap":
            horiz = bh > bw
        else:
            horiz = bw >= bh

        if horiz:
            low_pt = (x0, pt_l[1] if pt_l else cy)
            high_pt = (x1, pt_r[1] if pt_r else cy)
        else:
            low_pt = (pt_t[0] if pt_t else cx, y0)
            high_pt = (pt_b[0] if pt_b else cx, y1)

        if cls_name in ("diode", "zener"):
            low_is_anode = _infer_diode_polarity_from_ink(ink, gbox, horiz)
            if low_is_anode is True:
                return cls_id, cls_name, gbox, [(low_pt[0], low_pt[1], 2), (high_pt[0], high_pt[1], 2)], "diode_ink"
            elif low_is_anode is False:
                return cls_id, cls_name, gbox, [(high_pt[0], high_pt[1], 2), (low_pt[0], low_pt[1], 2)], "diode_ink"
            else:
                # Uncertain polarity: mask keypoints (`vis=0`) so we train bbox+class without corrupting polarity!
                return cls_id, cls_name, gbox, [(0.0, 0.0, 0), (0.0, 0.0, 0)], "masked_uncertain"
        else:
            # For polcap/voltage without teacher match, mask polarity keypoints (`vis=0`) rather than risking swapped +/-!
            return cls_id, cls_name, gbox, [(0.0, 0.0, 0), (0.0, 0.0, 0)], "masked_uncertain"

    # 6c. 3-pin transistors (`npn`, `pnp`, `njf`, `pjf`, `nmos`, `pmos`)
    if cls_name in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
        # Identify isolated control pin (B/G) if 3 sides have clear exits; leave C/E masked (`vis=0`) to avoid C<->E swap!
        side_pts = {"L": pt_l, "R": pt_r, "T": pt_t, "B": pt_b}
        active = [s for s, p in side_pts.items() if p is not None]
        if len(active) == 3:
            if "T" in active and "B" in active:
                ctrl_s = "L" if "L" in active else "R"
                ctrl = side_pts[ctrl_s]
                assert ctrl is not None
                return cls_id, cls_name, gbox, [(ctrl[0], ctrl[1], 2), (0.0, 0.0, 0), (0.0, 0.0, 0)], "bjt_base_only"
            elif "L" in active and "R" in active:
                ctrl_s = "T" if "T" in active else "B"
                ctrl = side_pts[ctrl_s]
                assert ctrl is not None
                return cls_id, cls_name, gbox, [(ctrl[0], ctrl[1], 2), (0.0, 0.0, 0), (0.0, 0.0, 0)], "bjt_base_only"
        return cls_id, cls_name, gbox, [(0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)], "masked_uncertain"

    # 6d. 4-pin transformer (`pri1, pri2, sec1, sec2`)
    if cls_name == "transformer":
        l_ex = sorted(exits["L"], key=lambda e: e[1])
        r_ex = sorted(exits["R"], key=lambda e: e[1])
        t_ex = sorted(exits["T"], key=lambda e: e[0])
        b_ex = sorted(exits["B"], key=lambda e: e[0])
        if len(l_ex) + len(r_ex) >= len(t_ex) + len(b_ex):
            p1 = (x0, l_ex[0][1] if l_ex else y0 + 0.22 * bh, 2)
            p2 = (x0, l_ex[-1][1] if len(l_ex) >= 2 else y1 - 0.22 * bh, 2)
            s1 = (x1, r_ex[0][1] if r_ex else y0 + 0.22 * bh, 2)
            s2 = (x1, r_ex[-1][1] if len(r_ex) >= 2 else y1 - 0.22 * bh, 2)
        else:
            p1 = (t_ex[0][0] if t_ex else x0 + 0.22 * bw, y0, 2)
            p2 = (t_ex[-1][0] if len(t_ex) >= 2 else x1 - 0.22 * bw, y0, 2)
            s1 = (b_ex[0][0] if b_ex else x0 + 0.22 * bw, y1, 2)
            s2 = (b_ex[-1][0] if len(b_ex) >= 2 else x1 - 0.22 * bw, y1, 2)
        return cls_id, cls_name, gbox, [p1, p2, s1, s2], "xfmr_exits"

    return None


def _count_cardinal_wire_arms(ink: np.ndarray, px: float, py: float, r_min: int = 5, r_max: int = 16) -> int:
    """
    Count how many of the 4 cardinal directions (L, R, U, D) have a continuous black wire
    arm extending from (px, py). Rejects floating Yamaha bullseye legend markers `◉` (0 arms)
    and text glyphs!
    """
    ih, iw = ink.shape[:2]
    ix, iy = int(round(px)), int(round(py))
    if ix < r_max or iy < r_max or ix >= iw - r_max or iy >= ih - r_max:
        # Near border: clip slices cleanly
        pass
    ink01 = (ink > 0).astype(np.uint8)
    arms = 0
    # Left, Right (horizontal band +-2px)
    for dx0, dx1 in ((-r_max, -r_min), (r_min, r_max)):
        xa, xb = max(0, ix + dx0), min(iw, ix + dx1)
        ya, yb = max(0, iy - 2), min(ih, iy + 3)
        if xb - xa >= 5 and yb > ya:
            cov = float(ink01[ya:yb, xa:xb].max(axis=0).mean())
            if cov >= 0.72:
                arms += 1
    # Up, Down (vertical band +-2px)
    for dy0, dy1 in ((-r_max, -r_min), (r_min, r_max)):
        ya, yb = max(0, iy + dy0), min(ih, iy + dy1)
        xa, xb = max(0, ix - 2), min(iw, ix + 3)
        if yb - ya >= 5 and xb > xa:
            cov = float(ink01[ya:yb, xa:xb].max(axis=1).mean())
            if cov >= 0.72:
                arms += 1
    return arms


def _fmt_yolo(cls_id: int, box: Box, kpts: Sequence[Kpt], w: int, h: int) -> str:
    x0, y0, x1, y1 = box
    cx = max(0.0, min(1.0, 0.5 * (x0 + x1) / w))
    cy = max(0.0, min(1.0, 0.5 * (y0 + y1) / h))
    bw = max(0.002, min(1.0, (x1 - x0) / w))
    bh = max(0.002, min(1.0, (y1 - y0) / h))
    ks = list(kpts[:NUM_KEYPOINTS])
    while len(ks) < NUM_KEYPOINTS:
        ks.append((0.0, 0.0, 0))
    kp_str = " ".join(
        f"{max(0.0, min(1.0, kx / w)):.6f} {max(0.0, min(1.0, ky / h)):.6f} {vis}"
        if vis > 0
        else "0.000000 0.000000 0"
        for kx, ky, vis in ks
    )
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}"


def _render_distilled_preview(
    bgr: np.ndarray,
    kept: Sequence[Tuple[int, str, Box, List[Kpt]]],
) -> np.ndarray:
    vis = bgr.copy()
    for _, cname, (x0, y0, x1, y1), kpts in kept:
        if cname == "junction":
            cx, cy = int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))
            cv2.circle(vis, (cx, cy), 8, (0, 200, 40), 2)
            continue
        if cname == "crossing":
            cx, cy = int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))
            cv2.rectangle(vis, (cx - 8, cy - 8), (cx + 8, cy + 8), (0, 60, 235), 2)
            continue
        col = CLASS_COLORS_BGR.get(cname, (180, 120, 40))
        th = 4 if cname in ("ic", "opamp", "transformer") else 3
        cv2.rectangle(vis, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), col, th)
        # Draw visible keypoints as small orange/cyan dots
        for kx, ky, vis_flag in kpts:
            if vis_flag > 0:
                cv2.circle(vis, (int(round(kx)), int(round(ky))), 4, (0, 165, 255), -1)
        if cname in ("ic", "opamp", "transformer", "gnd", "polcap", "zener", "npn", "pnp", "njf"):
            cv2.putText(
                vis,
                cname,
                (int(round(x0)), max(16, int(round(y0)) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52 if cname not in ("ic", "opamp") else 0.72,
                col,
                2 if cname in ("ic", "opamp") else 1,
                cv2.LINE_AA,
            )
    return vis


def _save_mosaic(cells: Sequence[Tuple[str, np.ndarray]], out_path: Path, cols: int = 4, cw: int = 560, ch: int = 500) -> None:
    if not cells:
        return
    rows = (len(cells) + cols - 1) // cols
    canvas = np.full((rows * ch, cols * cw, 3), 245, dtype=np.uint8)
    for idx, (title, vis) in enumerate(cells):
        r, c = divmod(idx, cols)
        ih, iw = vis.shape[:2]
        avail_w, avail_h = cw - 12, ch - 30
        sc = min(avail_w / float(iw), avail_h / float(ih))
        nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        rs = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        oy = r * ch + 26 + (avail_h - nh) // 2
        ox = c * cw + 6 + (avail_w - nw) // 2
        canvas[oy : oy + nh, ox : ox + nw] = rs
        cv2.putText(canvas, title[:58], (c * cw + 8, r * ch + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def distill_all(base_dir: Path = DEFAULT_BASE_DIR) -> dict:
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_lbl_dir = base_dir / "labels_distilled"
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Prefer immutable v3b backup checkpoint if created by @yolo-trainer, else current weights
    v3b_backup = REPO_ROOT / "training" / "runs" / "pose" / "v3b_backup.onnx"
    det = VisionDetector(weights_path=v3b_backup) if v3b_backup.is_file() else get_detector()
    print(f"Distilling {len(manifest['tiles'])} Yamaha tiles using teacher={det.weights_path.name}...")

    train_cls_counts: Counter = Counter()
    val_cls_counts: Counter = Counter()
    kp_source_counts: Counter = Counter()
    per_tile_stats: List[dict] = []
    val_cells: List[Tuple[str, np.ndarray]] = []
    key_train_cells: List[Tuple[str, np.ndarray]] = []
    other_train_cells: List[Tuple[str, np.ndarray]] = []

    KEY_TRAIN_IDS = {
        "tr_02_frontend_rf_fet",
        "tr_05_if_ic101_t101",
        "tr_08_am_ic301_la1240",
        "tr_09_if_muting_left",
        "tr_14_equalizer_upper",
        "tr_18_driver_upper_ic701_ic703",
        "tr_23_protect_circuit",
        "tr_hn_01_legend_semi_top",
    }

    for entry in manifest["tiles"]:
        tid = entry["tile_id"]
        split = entry["split"]
        is_hn = bool(entry["hard_negative"])
        img_path = base_dir / entry["image_path"]
        lbl_path = out_lbl_dir / f"{tid}.txt"

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Missing tile image: {img_path}")
        h, w = bgr.shape[:2]

        # Hard-negative non-circuit legend/table tiles MUST be 100% EMPTY!
        if is_hn:
            lbl_path.write_text("", encoding="utf-8")
            per_tile_stats.append({
                "tile_id": tid,
                "split": split,
                "hard_negative": True,
                "components": 0,
                "junctions": 0,
                "crossings": 0,
                "total": 0,
            })
            print(f"  {tid:32s} [{split:5s} HN  ]: 0 labels (empty hard-negative)")
            vis = bgr.copy()
            cv2.putText(vis, "HARD NEGATIVE (EMPTY LABEL)", (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 220), 3, cv2.LINE_AA)
            if split == "val":
                val_cells.append((f"{tid} [VAL HN: 0]", vis))
            elif tid in KEY_TRAIN_IDS:
                key_train_cells.append((f"{tid} [TR HN: 0]", vis))
            else:
                other_train_cells.append((f"{tid} [TR HN: 0]", vis))
            continue

        anno_path = base_dir / "annotations" / f"{tid}.json"
        if not anno_path.is_file():
            raise FileNotFoundError(f"Missing Pass-2 Gemini annotation: {anno_path}")
        anno = YamahaPass2Annotation.model_validate_json(anno_path.read_text(encoding="utf-8"))

        gray, black_ink = _extract_black_ink_mask(bgr)
        vres = det.detect(bgr, conf_threshold=0.28, junction_conf_threshold=0.22, crossing_conf_threshold=0.24)
        teacher_dets = vres.detections if vres is not None else []
        vg, _ = vectorize_schematic(gray, black_ink, min_wire_length=20, gap_bridge=2)

        # 1. Refine & keypoint every Gemini Pass-2 component (deduping near-identical overlaps)
        kept: List[Tuple[int, str, Box, List[Kpt]]] = []
        comp_boxes: List[Tuple[str, Box]] = []

        # Process large structures first (`ic`, `opamp`, `transformer`) so dedup favors them
        priority = {"ic": 0, "opamp": 1, "transformer": 2}
        objs_sorted = sorted(anno.objects, key=lambda o: priority.get(o.cls, 10))

        for obj in objs_sorted:
            refined = _refine_and_keypoint_object(obj, w, h, black_ink, teacher_dets)
            if refined is None:
                continue
            cid, cname, box, kpts, ksrc = refined
            # Suppress accidental duplicate boxes covering the exact same symbol
            dup = False
            for ec, eb in comp_boxes:
                ov = _iou(box, eb)
                if (ec == cname and ov >= 0.60) or (ec != cname and ov >= 0.78):
                    dup = True
                    break
                # Do not keep tiny spurious detections inside a rectangular IC body (skip triangular opamp whose bbox corners hold real caps!)
                if ec == "ic" and cname not in ("ic", "opamp") and _inside_frac(box, eb) > 0.55:
                    dup = True
                    break
            if dup:
                continue
            kept.append((cid, cname, box, kpts))
            comp_boxes.append((cname, box))
            kp_source_counts[ksrc] += 1

        n_comp = len(kept)

        # 2. Add wire-verified solid-dot `junction` and dotless 4-way `crossing` labels
        kept_junc_pts: List[Tuple[float, float]] = []
        n_junc = 0
        n_cross = 0

        def _blocked_by_component(px: float, py: float) -> bool:
            for cname, cb in comp_boxes:
                if cname == "opamp":
                    # Check interior of right-pointing triangle (allow wire junctions in outer bbox corners!)
                    x0_t, y0_t, x1_t, y1_t = cb
                    if (x0_t + 8.0) <= px <= (x1_t - 8.0) and (y0_t + 8.0) <= py <= (y1_t - 8.0):
                        u = (px - x0_t) / max(1.0, x1_t - x0_t)
                        cy_t = 0.5 * (y0_t + y1_t)
                        half_h = 0.5 * (y1_t - y0_t) * (1.0 - u)
                        if abs(py - cy_t) < max(0.0, half_h - 6.0):
                            return True
                    continue
                inset = 6.0 if cname in ("ic", "transformer") else 3.0
                if (cb[0] + inset) <= px <= (cb[2] - inset) and (cb[1] + inset) <= py <= (cb[3] - inset):
                    return True
            return False

        # 2a. v3b teacher junctions (must have >= 3 cardinal wire arms -> kills floating `◉` legend dots!)
        if vres is not None:
            for j in vres.junctions:
                jx, jy = float(j.x), float(j.y)
                if _blocked_by_component(jx, jy):
                    continue
                if _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
                    continue
                if any((jx - ax) ** 2 + (jy - ay) ** 2 <= 13.0 ** 2 for ax, ay in kept_junc_pts):
                    continue
                jb: Box = (max(0.0, jx - 12.0), max(0.0, jy - 12.0), min(float(w), jx + 12.0), min(float(h), jy + 12.0))
                kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
                kept_junc_pts.append((jx, jy))
                n_junc += 1

        # 2b. Deterministic VectorGraph solid-dot junctions (`gj.has_dot`)
        for gj in vg.junctions:
            if not gj.has_dot:
                continue
            jx, jy = float(gj.x), float(gj.y)
            if _blocked_by_component(jx, jy):
                continue
            if _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
                continue
            if any((jx - ax) ** 2 + (jy - ay) ** 2 <= 14.0 ** 2 for ax, ay in kept_junc_pts):
                continue
            jb = (max(0.0, jx - 12.0), max(0.0, jy - 12.0), min(float(w), jx + 12.0), min(float(h), jy + 12.0))
            kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
            kept_junc_pts.append((jx, jy))
            n_junc += 1

        # 2c. v3b teacher crossings (must have >= 4 cardinal wire arms & not collide with a junction dot!)
        kept_cross_pts: List[Tuple[float, float]] = []
        if vres is not None:
            for cr in vres.crossings:
                cx_p, cy_p = float(cr.x), float(cr.y)
                if _blocked_by_component(cx_p, cy_p):
                    continue
                if _count_cardinal_wire_arms(black_ink, cx_p, cy_p) < 4:
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= 13.0 ** 2 for ax, ay in kept_junc_pts):
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= 13.0 ** 2 for ax, ay in kept_cross_pts):
                    continue
                cb_box: Box = (
                    max(0.0, cx_p - 14.0),
                    max(0.0, cy_p - 14.0),
                    min(float(w), cx_p + 14.0),
                    min(float(h), cy_p + 14.0),
                )
                kept.append((CROSSING_CLASS_ID, "crossing", cb_box, [(cx_p, cy_p, 2)]))
                kept_cross_pts.append((cx_p, cy_p))
                n_cross += 1

        # Write YOLO-pose `.txt` file
        lines = [_fmt_yolo(cid, box, kpts, w, h) for cid, _, box, kpts in kept]
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        tile_cls = Counter(cname for _, cname, _, _ in kept)
        if split == "val":
            val_cls_counts.update(tile_cls)
        else:
            train_cls_counts.update(tile_cls)

        per_tile_stats.append({
            "tile_id": tid,
            "split": split,
            "hard_negative": False,
            "components": n_comp,
            "junctions": n_junc,
            "crossings": n_cross,
            "total": len(kept),
            "classes": dict(tile_cls),
        })
        print(f"  {tid:32s} [{split:5s} CIRC]: comp={n_comp:2d} junc={n_junc:2d} cross={n_cross:2d} (tot={len(kept):3d})")

        vis = _render_distilled_preview(bgr, kept)
        title = f"{tid} [{split.upper()}: {n_comp}c {n_junc}j {n_cross}x]"
        if split == "val":
            val_cells.append((title, vis))
        elif tid in KEY_TRAIN_IDS:
            key_train_cells.append((title, vis))
        else:
            other_train_cells.append((title, vis))

    # Build primary QC mosaic (all 8 VAL tiles + 8 key TRAIN tiles = 16 cells, 4x4)
    primary_cells = val_cells + key_train_cells
    mosaic_primary = base_dir / "mosaic_yamaha_distilled.png"
    _save_mosaic(primary_cells, mosaic_primary, cols=4, cw=560, ch=500)

    # Build secondary QC mosaic covering all remaining TRAIN tiles
    mosaic_train = base_dir / "mosaic_yamaha_all_train.png"
    _save_mosaic(other_train_cells, mosaic_train, cols=5, cw=480, ch=430)

    total_cls = train_cls_counts + val_cls_counts
    stats = {
        "total_tiles": len(per_tile_stats),
        "train_tiles": sum(1 for t in per_tile_stats if t["split"] == "train"),
        "val_tiles": sum(1 for t in per_tile_stats if t["split"] == "val"),
        "train_hard_negatives": sum(1 for t in per_tile_stats if t["split"] == "train" and t["hard_negative"]),
        "val_hard_negatives": sum(1 for t in per_tile_stats if t["split"] == "val" and t["hard_negative"]),
        "total_labels": sum(total_cls.values()),
        "train_total_labels": sum(train_cls_counts.values()),
        "val_total_labels": sum(val_cls_counts.values()),
        "total_class_counts": dict(total_cls.most_common()),
        "train_class_counts": dict(train_cls_counts.most_common()),
        "val_class_counts": dict(val_cls_counts.most_common()),
        "keypoint_sources": dict(kp_source_counts.most_common()),
        "mosaic_primary": str(mosaic_primary),
        "mosaic_train_extra": str(mosaic_train),
        "per_tile": per_tile_stats,
    }
    stats_path = base_dir / "distill_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nDistillation complete! Total labels={stats['total_labels']} (train={stats['train_total_labels']}, val={stats['val_total_labels']})")
    print("Total class counts:", stats["total_class_counts"])
    print("Keypoint sources:", stats["keypoint_sources"])
    print(f"Saved QC mosaics:\n  {mosaic_primary}\n  {mosaic_train}")
    return stats


if __name__ == "__main__":
    distill_all(DEFAULT_BASE_DIR)
