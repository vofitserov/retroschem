#!/usr/bin/env python3
"""
Build the leak-free 26-class YOLOv11n-Pose v8 dataset (`training/self_improve_staging/dataset_v8/`)
from the audited 1,000-tile Gemini ground truth (`training/tiles_1000_gt/`, 900 train / 80 val;
20 held-out eval + 15 frozen golden_eval strictly excluded with ZERO overlap!).

Key v8 Upgrades over v7:
  1. 100% Complete 26-Class Supervision (ZERO unlabeled-class false-negative poisoning):
       - Replaces v7's noisy auto-labels & unlabeled legacy v6 circuit tiles with all 900
         2-pass Gemini-audited + zoom-verified `tiles_1000_gt/train` tiles (22,338 comps,
         1,395 real `cap_plus` marks, 2,751 real `ext_port`s, 841 `ic_pin`s, 31 crystals,
         80 diagonal 45-deg bridge diodes, 12,132 junctions, 5,034 crossings).
       - Fixes `nmos` dual-gate pin `G1 -> G`, computes perpendicular outward wall normals
         for rectangular `ic_pin` `(pin, exit)` keypoints, filters extreme 1-pin border slivers,
         and skips unresolved `confidence="low"` BJT polarity outliers.
  2. Dual-View Real Supervision (Raw Text-Ful + Runtime-Matched `no_text_gray`):
       - View A: Raw scans with printed text, stipple bands, and red callouts intact (so
         crystals like `Z101 10.7MM` detect cleanly even if OCR misses text!).
       - View B: Fast GT-box text-erased grayscale matching `layers.py`'s `text_layer.no_text_gray`
         (preserving crossing wires & `cap_plus` marks while naturally generating real erased-badge
         hollow-circle hard negatives on ICs!).
  3. Targeted Real Oversampling & Multi-Scale Zoom Crops (from `train` ONLY):
       - Real crystals (4x full-tile + 3x multi-scale jittered crops around each crystal).
       - Real 45-deg diagonal bridge rectifier diodes (2x full-tile + zoom + 90/180/270 deg crops).
       - Rare classes (`njf`, `nmos`, `zener`, `ic`, `opamp`, `varcap`, `varres`, `transformer`, `pnp`).
       - Dense `ic_pin` and `ext_port` zoomed multi-scale crops.
  4. Pure Hard Negatives + 100%-Labeled 26-Class Specialist Synthetic Tiles:
       - Non-leaking real/synth non-schematic hard negatives (3D packages, switch tables, legends,
         sheet margins, rotary wafer switches, erased-badge hollow circles -> 0 HN FPs!).
       - Specialist stipple-band + text-ful `3pin_z101`, `2pin_t103`, `3pin_twin_cf`, `3pin_vnotch_f1`,
         `3pin_plain_box` crystal tiles paired with real contrast `cap`/`polcap`/`res`/`gnd`/`opamp`.
       - Specialist 45-deg diamond diode-bridge + zener + polcap + `cap_plus` tiles.
       - Specialist multi-brand `ext_port` (hollow posts, square lugs, board-edge strips) + `varres`/`varcap`.
       - Patched `synth_dataset` scenes covering rare classes absent from `tiles_1000_gt`
         (`pjf`, `pmos`, `voltage`, `antenna`) with `cap_plus` auto-captured and zero unlabeled pads.

Usage:
    ./.venv/bin/python training/build_dataset_v8_tiles1000.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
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
MAIN_CHECKOUT = Path("/Users/vofitserov/CircutConverter")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.self_improve.golden_eval import load_golden_exclusions
from training.pipeline.config import load_all_exclusions
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)


def _resolve_data_path(rel: str) -> Path:
    for root in (REPO_ROOT, Path(os.environ.get("RETROSCHEM_DATA_ROOT", "")), MAIN_CHECKOUT):
        if str(root) and (root / rel).exists():
            return root / rel
    return REPO_ROOT / rel


DEFAULT_OUT_DIR = REPO_ROOT / "training" / "self_improve_staging" / "dataset_v8"


# ---------------------------------------------------------------------------
# Basic geometry, hashing & YOLO formatting helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _box_overlap_min_frac(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ab)


def _format_yolo_line(
    cls_id: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    kpts: Sequence[Tuple[float, float, int]] = (),
) -> str:
    wf = float(max(1, img_w))
    hf = float(max(1, img_h))
    nx = _clamp01(cx / wf)
    ny = _clamp01(cy / hf)
    nw = max(1e-4, min(1.0, bw / wf))
    nh = max(1e-4, min(1.0, bh / hf))
    parts = [f"{int(cls_id)}", f"{nx:.6f}", f"{ny:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for i in range(NUM_KEYPOINTS):
        if i < len(kpts):
            kx, ky, kv = kpts[i]
            if kv > 0:
                parts.append(f"{_clamp01(kx / wf):.6f}")
                parts.append(f"{_clamp01(ky / hf):.6f}")
                parts.append(str(int(kv)))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])
    return " ".join(parts)


def _objs_to_yolo_lines(objs: Sequence[Dict[str, Any]], W: int, H: int) -> List[str]:
    lines: List[str] = []
    for o in objs:
        x0, y0, x1, y1 = o["xyxy"]
        x0, y0 = max(0.0, min(float(W - 1), x0)), max(0.0, min(float(H - 1), y0))
        x1, y1 = max(x0 + 1.0, min(float(W), x1)), max(y0 + 1.0, min(float(H), y1))
        bw, bh = x1 - x0, y1 - y0
        if bw < 2.0 or bh < 2.0:
            continue
        lines.append(_format_yolo_line(o["cid"], 0.5 * (x0 + x1), 0.5 * (y0 + y1), bw, bh, W, H, o["kpts"]))
    return lines


def _rot90_point(x: float, y: float, W: int, H: int, k: int) -> Tuple[float, float]:
    """Rotate pixel coordinate (x, y) by k*90 deg clockwise matching cv2.rotate."""
    k = k % 4
    if k == 0:
        return x, y
    if k == 1:  # 90 CW: new_W = H, new_H = W
        return float(H) - y, x
    if k == 2:  # 180
        return float(W) - x, float(H) - y
    # 270 CW (90 CCW): new_W = H, new_H = W
    return y, float(W) - x


def _rotate_image_and_objs(img: np.ndarray, objs: Sequence[Dict[str, Any]], k: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    k = k % 4
    if k == 0:
        return img, list(objs)
    H, W = img.shape[:2]
    rot_code = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}[k]
    out_img = cv2.rotate(img, rot_code)
    nH, nW = out_img.shape[:2]
    out_objs: List[Dict[str, Any]] = []
    for o in objs:
        x0, y0, x1, y1 = o["xyxy"]
        corners = [_rot90_point(px, py, W, H, k) for px in (x0, x1) for py in (y0, y1)]
        nx0 = max(0.0, min(p[0] for p in corners))
        ny0 = max(0.0, min(p[1] for p in corners))
        nx1 = min(float(nW), max(p[0] for p in corners))
        ny1 = min(float(nH), max(p[1] for p in corners))
        nkpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in o["kpts"]:
            if kv > 0:
                rkx, rky = _rot90_point(kx, ky, W, H, k)
                nkpts.append((max(0.0, min(float(nW), rkx)), max(0.0, min(float(nH), rky)), kv))
            else:
                nkpts.append((0.0, 0.0, 0))
        out_objs.append({"cid": o["cid"], "xyxy": (nx0, ny0, nx1, ny1), "kpts": nkpts})
    return out_img, out_objs


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Guards (golden_eval + eval20 + val80 + port_bench)
# ---------------------------------------------------------------------------

def load_strict_leakage_guards() -> Dict[str, Any]:
    golden_excl = load_golden_exclusions()
    blocked_shas: Set[str] = set(golden_excl.get("excluded_image_sha256s") or ())
    blocked_tile_ids: Set[str] = set(golden_excl.get("all_excluded_tile_ids") or ())
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}

    for schem_path, bboxes in (golden_excl.get("exclusion_rects_by_schematic") or {}).items():
        sc = Path(schem_path).stem
        for bx, by, bw, bh in bboxes:
            blocked_rects.setdefault(sc, []).append((int(bx), int(by), int(bx + bw), int(by + bh)))

    gm_path = _resolve_data_path("training/golden_eval/manifest.json")
    if gm_path.is_file():
        gm_data = json.loads(gm_path.read_text(encoding="utf-8"))
        for entry in gm_data.get("tiles", []):
            if entry.get("tile_id"):
                blocked_tile_ids.add(str(entry["tile_id"]))
            if entry.get("image_sha256"):
                blocked_shas.add(str(entry["image_sha256"]))
            ip = entry.get("image_path")
            if ip:
                rp = _resolve_data_path(ip)
                if rp.is_file():
                    blocked_shas.add(_sha256_file(rp))

    # Block all port_bench images by SHA
    ep_man_p = _resolve_data_path("training/external_port_examples/manifest.json")
    if ep_man_p.is_file():
        ep_man = json.loads(ep_man_p.read_text(encoding="utf-8"))
        for ex in ep_man.get("examples", []):
            ep_img = ep_man_p.parent / ex["image"]
            if ep_img.is_file():
                blocked_shas.add(_sha256_file(ep_img))

    # Block ALL eval (20) and val (80) tiles from tiles_1000_gt
    gt_man_p = _resolve_data_path("training/tiles_1000_gt/manifest.json")
    gt_man = json.loads(gt_man_p.read_text(encoding="utf-8"))
    eval_shas: Set[str] = set()
    val_shas: Set[str] = set()
    eval_tile_ids: Set[str] = set()
    val_tile_ids: Set[str] = set()
    for t in gt_man.get("tiles", []):
        sp = t.get("split")
        if sp in ("eval", "val"):
            tid = str(t["tile_id"])
            sha = str(t.get("image_sha256") or "")
            blocked_tile_ids.add(tid)
            if sha:
                blocked_shas.add(sha)
            if sp == "eval":
                eval_tile_ids.add(tid)
                if sha:
                    eval_shas.add(sha)
            else:
                val_tile_ids.add(tid)
                if sha:
                    val_shas.add(sha)
            xyxy = t.get("native_xyxy")
            sc = t.get("schematic_id", "")
            if xyxy and len(xyxy) == 4 and sc:
                blocked_rects.setdefault(sc, []).append(tuple(int(v) for v in xyxy))

    # Consume unified zero-leakage exclusions (golden_eval + eval20 + ocr_val + frozen coil_bench!)
    all_excl = load_all_exclusions(training_root=REPO_ROOT / "training")
    blocked_tile_ids.update(all_excl.get("excluded_tile_ids") or ())
    blocked_shas.update(all_excl.get("excluded_sha256s") or ())
    for sid, rects in (all_excl.get("exclusion_rects_by_schematic") or {}).items():
        for bx, by, bw, bh in rects or ():
            blocked_rects.setdefault(str(sid), []).append((int(bx), int(by), int(bx + bw), int(by + bh)))

    # Track frozen coil_bench exclusions separately so we ALSO exclude coil_bench from `val`
    # (preventing YOLO `best.pt` checkpoint selection from touching ANY coil_bench tile!).
    coil_bench_tile_ids: Set[str] = set()
    coil_bench_shas: Set[str] = set()
    coil_bench_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    cb_man_p = _resolve_data_path("training/coil_bench/manifest.json")
    if cb_man_p.is_file():
        cb_man = json.loads(cb_man_p.read_text(encoding="utf-8"))
        cb_excl = cb_man.get("exclusions") or {}
        for tid in cb_excl.get("all_excluded_tile_ids") or ():
            if tid:
                coil_bench_tile_ids.add(str(tid))
                blocked_tile_ids.add(str(tid))
        cb_excl_shas = cb_excl.get("excluded_image_sha256s") or {}
        if isinstance(cb_excl_shas, dict):
            for sha in cb_excl_shas.keys():
                if sha:
                    coil_bench_shas.add(str(sha))
                    blocked_shas.add(str(sha))
        elif isinstance(cb_excl_shas, list):
            for sha in cb_excl_shas:
                if sha:
                    coil_bench_shas.add(str(sha))
                    blocked_shas.add(str(sha))
        for sid, rects in (cb_excl.get("exclusion_rects_by_schematic") or {}).items():
            for bx, by, bw, bh in rects or ():
                r_xyxy = (int(bx), int(by), int(bx + bw), int(by + bh))
                coil_bench_rects.setdefault(str(sid), []).append(r_xyxy)
                blocked_rects.setdefault(str(sid), []).append(r_xyxy)
        for t in cb_man.get("tiles") or ():
            for k in ("tile_id", "source_tile_id"):
                tid = str(t.get(k) or "").strip()
                if tid:
                    coil_bench_tile_ids.add(tid)
                    blocked_tile_ids.add(tid)
            if t.get("image_sha256"):
                coil_bench_shas.add(str(t["image_sha256"]))
                blocked_shas.add(str(t["image_sha256"]))
            ip = t.get("image_path")
            if ip:
                rp = _resolve_data_path(ip)
                if rp.is_file():
                    h_cb = _sha256_file(rp)
                    coil_bench_shas.add(h_cb)
                    blocked_shas.add(h_cb)
            xyxy = t.get("native_xyxy")
            sid = str(t.get("schematic_id") or "").strip()
            if sid and isinstance(xyxy, list) and len(xyxy) == 4:
                r_xyxy = tuple(int(v) for v in xyxy)
                coil_bench_rects.setdefault(sid, []).append(r_xyxy)
                blocked_rects.setdefault(sid, []).append(r_xyxy)

    return {
        "blocked_shas": blocked_shas,
        "blocked_tile_ids": blocked_tile_ids,
        "blocked_rects": blocked_rects,
        "eval_shas": eval_shas,
        "val_shas": val_shas,
        "eval_tile_ids": eval_tile_ids,
        "val_tile_ids": val_tile_ids,
        "coil_bench_tile_ids": coil_bench_tile_ids,
        "coil_bench_shas": coil_bench_shas,
        "coil_bench_rects": coil_bench_rects,
        "gt_manifest": gt_man,
    }


def _is_rect_blocked(sc: str, xyxy: Sequence[float], blocked_rects: Dict[str, List[Tuple[int, int, int, int]]]) -> bool:
    for br in blocked_rects.get(sc, ()):
        if _box_overlap_min_frac(xyxy, br) > 0.0:
            return True
    return False


# ---------------------------------------------------------------------------
# Clean Label Conversion + Runtime-Matched Text-Erased View for tiles_1000_gt
# ---------------------------------------------------------------------------

def _should_keep_partial(comp: Dict[str, Any], W: int, H: int) -> bool:
    if not comp.get("is_partial_on_border"):
        return True
    t = str(comp.get("type") or "")
    b = comp.get("bbox_norm") or [0, 0, 0, 0]
    bw, bh = (b[2] - b[0]) * W, (b[3] - b[1]) * H
    n_pins = len(comp.get("pins") or [])
    if t in ("gnd", "ext_port", "antenna"):
        return n_pins >= 1 and min(bw, bh) >= 10.0
    if t in ("ic", "opamp"):
        return n_pins >= 3 and min(bw, bh) >= 36.0
    if t in ("res", "cap", "polcap", "ind", "diode", "zener", "varcap", "crystal"):
        return n_pins >= 2 and min(bw, bh) >= 12.0
    if t in ("npn", "pnp", "njf", "nmos", "varres"):
        return n_pins >= 2 and min(bw, bh) >= 18.0
    if t == "transformer":
        return n_pins >= 2 and min(bw, bh) >= 24.0
    return False


def _ic_pin_outward_exit(
    comp_type: str,
    px: float,
    py: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    W: int,
    H: int,
    dist_px: float = 14.0,
) -> Tuple[float, float]:
    """Compute clean outward wall-normal exit keypoint for an IC/opamp perimeter pin."""
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    if comp_type == "ic":
        # Snap to nearest rectangular wall normal (L/R/T/B)
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        d_t, d_b = abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            dx, dy = -1.0, 0.0
        elif m == d_r:
            dx, dy = 1.0, 0.0
        elif m == d_t:
            dx, dy = 0.0, -1.0
        else:
            dx, dy = 0.0, 1.0
    else:
        # Triangular opamp: pins near flat vertical base exit horizontally; sloped walls exit radially/vertically
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        if min(d_l, d_r) <= 0.10 * bw and abs(py - 0.5 * (by0 + by1)) <= 0.42 * bh:
            dx, dy = (-1.0, 0.0) if d_l <= d_r else (1.0, 0.0)
        else:
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            vx, vy = px - cx, py - cy
            dn = max(1.0, math.hypot(vx, vy))
            dx, dy = vx / dn, vy / dn
    ex = max(0.0, min(float(W - 1), px + dist_px * dx))
    ey = max(0.0, min(float(H - 1), py + dist_px * dy))
    return ex, ey


def _snap_circled_badge_inward(
    gray: np.ndarray,
    px: float,
    py: float,
    comp_type: str,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> Optional[Tuple[float, float, float]]:
    """
    Detect if a large circled pin badge (e.g. Toshiba SA-725 Q401/Q301/Q103/Q201/Q501) sits
    immediately inward from the outer-rim pin `(px, py)` stored in `tiles_1000_gt`.
    Returns `(circle_cx, circle_cy, radius)` or `None` for ordinary non-circled pins.
    """
    H, W = gray.shape[:2]
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    icx, icy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    if comp_type == "ic":
        d_l, d_r, d_t, d_b = abs(px - bx0), abs(bx1 - px), abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            ix, iy = 1.0, 0.0
        elif m == d_r:
            ix, iy = -1.0, 0.0
        elif m == d_t:
            ix, iy = 0.0, 1.0
        else:
            ix, iy = 0.0, -1.0
    else:
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        if min(d_l, d_r) <= 0.12 * bw and abs(py - icy) <= 0.42 * bh:
            ix, iy = (1.0, 0.0) if d_l <= d_r else (-1.0, 0.0)
        else:
            ix, iy = 0.0, (1.0 if py < icy else -1.0)

    r_min = max(16, int(round(0.032 * max(bw, bh))))
    r_max = min(64, max(r_min + 8, int(round(0.115 * max(bw, bh)))))
    if r_min >= r_max:
        return None
    r_mid = 0.5 * (r_min + r_max)
    scx = px + ix * r_mid
    scy = py + iy * r_mid
    pad = int(r_max * 1.8 + 16)
    x0 = max(0, int(round(scx - pad)))
    y0 = max(0, int(round(scy - pad)))
    x1 = min(W, int(round(scx + pad)))
    y1 = min(H, int(round(scy + pad)))
    patch = gray[y0:y1, x0:x1]
    if patch.shape[0] < 24 or patch.shape[1] < 24:
        return None

    ink = (patch < 125).astype(np.uint8) * 255
    ink = cv2.GaussianBlur(ink, (3, 3), 0.8)
    circles = cv2.HoughCircles(
        ink,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, r_min),
        param1=120,
        param2=18,
        minRadius=r_min,
        maxRadius=r_max,
    )
    if circles is None:
        return None

    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    best: Optional[Tuple[float, float, float, float]] = None
    for cx_l, cy_l, r_f in circles[0]:
        r = float(r_f)
        cx, cy = x0 + float(cx_l), y0 + float(cy_l)
        d_rim = math.hypot(px - cx, py - cy)
        if not (0.65 * r <= d_rim <= 1.45 * r):
            continue
        if (cx - px) * ix + (cy - py) * iy < 0.45 * r:
            continue
        ring_hits = 0
        for ca, sa in zip(cos_a, sin_a):
            for dr in (-2, -1, 0, 1, 2):
                rx = int(round(cx + (r + dr) * ca))
                ry = int(round(cy + (r + dr) * sa))
                if 0 <= rx < W and 0 <= ry < H and gray[ry, rx] < 135:
                    ring_hits += 1
                    break
        cov = ring_hits / 24.0
        iy0, iy1 = max(0, int(cy - 0.65 * r)), min(H, int(cy + 0.65 * r) + 1)
        ix0, ix1 = max(0, int(cx - 0.65 * r)), min(W, int(cx + 0.65 * r) + 1)
        sub = gray[iy0:iy1, ix0:ix1]
        paper_frac = float((sub > 170).mean()) if sub.size else 0.0
        if cov >= 0.72 and paper_frac >= 0.45:
            score = cov - 0.3 * abs(d_rim - r) / max(1.0, r)
            if best is None or score > best[0]:
                best = (score, cx, cy, r)
    return None if best is None else (best[1], best[2], best[3])


def _inward_unit_vec(comp_type: str, px: float, py: float, bx0: float, by0: float, bx1: float, by1: float) -> Tuple[float, float]:
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    icy = 0.5 * (by0 + by1)
    if comp_type == "ic":
        d_l, d_r, d_t, d_b = abs(px - bx0), abs(bx1 - px), abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            return (1.0, 0.0)
        if m == d_r:
            return (-1.0, 0.0)
        if m == d_t:
            return (0.0, 1.0)
        return (0.0, -1.0)
    d_l, d_r = abs(px - bx0), abs(bx1 - px)
    if min(d_l, d_r) <= 0.12 * bw and abs(py - icy) <= 0.42 * bh:
        return (1.0, 0.0) if d_l <= d_r else (-1.0, 0.0)
    return (0.0, 1.0 if py < icy else -1.0)


# NOTE: `ind` is intentionally EXCLUDED from padding so tightly spaced adjacent
# 2W/3W/4W transformer windings (gaps down to 3-7px) never bleed into each other!
_PAD_PASSIVE_SEMI_TYPES: Set[str] = {
    "res", "cap", "diode", "zener", "varres", "varcap",
}


def convert_gt_label_to_objects(
    label: Dict[str, Any],
    *,
    drop_low_conf_bjt: bool = True,
    gray: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Convert one `tiles_1000_gt/labels/*.json` into clean pixel-space 26-class objects."""
    W, H = int(label["image_w"]), int(label["image_h"])
    objs: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "crystals": [],
        "diag_diodes": [],
        "ic_boxes": [],
        "ext_ports": [],
        "bjts": [],
        "inds": [],
        "ind_tapped": [],
        "ind_4pin": [],
        "classes": set(),
    }

    for c in label.get("components", []):
        t = str(c.get("type") or "").strip().lower()
        # Retire class 4 (`transformer`): every coil wire is labeled independently as `ind` (ID 3)
        if t in ("other", "transformer") or t not in CLASS_TO_ID:
            continue
        if not _should_keep_partial(c, W, H):
            continue
        if drop_low_conf_bjt and t in ("npn", "pnp") and c.get("confidence") == "low":
            continue

        bn = c.get("bbox_norm")
        if not bn or len(bn) != 4:
            continue
        x0, y0, x1, y1 = bn[0] * W, bn[1] * H, bn[2] * W, bn[3] * H
        if x1 - x0 < 3.0 or y1 - y0 < 3.0:
            continue

        pins_px: Dict[str, Tuple[float, float]] = {}
        for p in c.get("pins") or []:
            if p.get("x_norm") is None or p.get("y_norm") is None:
                continue
            pname = str(p.get("name") or "")
            pins_px.setdefault(pname, (float(p["x_norm"]) * W, float(p["y_norm"]) * H))

        # Fix dual-gate MOSFET naming (`G1`/`G2` -> `G` for slot 0)
        if t == "nmos" and "G" not in pins_px:
            for cand in ("G1", "g1", "G2", "g"):
                if cand in pins_px:
                    pins_px["G"] = pins_px[cand]
                    break

        kpts: List[Tuple[float, float, int]] = []
        if t == "ic":
            bw = x1 - x0
            kpts = [
                (x0 + 0.12 * bw, y0, KPT_VIS_VISIBLE),
                (x1 - 0.12 * bw, y0, KPT_VIS_VISIBLE),
                (x1 - 0.12 * bw, y1, KPT_VIS_VISIBLE),
                (x0 + 0.12 * bw, y1, KPT_VIS_VISIBLE),
            ]
        elif t == "opamp":
            roles = {str(p.get("role") or p.get("name") or ""): (float(p["x_norm"]) * W, float(p["y_norm"]) * H)
                     for p in (c.get("pins") or []) if p.get("x_norm") is not None and p.get("y_norm") is not None}
            for nm in CLASS_PIN_NAMES["opamp"]:
                pt = roles.get(nm)
                kpts.append((pt[0], pt[1], KPT_VIS_VISIBLE) if pt is not None else (0.0, 0.0, KPT_VIS_UNUSED))
        elif t == "ext_port":
            # Keep `pin` keypoint at the hollow post CENTER `(cx, cy)` to match `external_ports.py`'s
            # `_is_solid_dot_not_hollow_post(vpx, vpy)` check (placing it on the dark circle rim fails the hollow check!).
            kpts = [(0.5 * (x0 + x1), 0.5 * (y0 + y1), KPT_VIS_VISIBLE)]
        else:
            for nm in CLASS_PIN_NAMES.get(t, ()):
                pt = pins_px.get(nm)
                kpts.append((pt[0], pt[1], KPT_VIS_VISIBLE) if pt is not None else (0.0, 0.0, KPT_VIS_UNUSED))

        while len(kpts) < NUM_KEYPOINTS:
            kpts.append((0.0, 0.0, KPT_VIS_UNUSED))

        # Pad crystal bboxes outward by ~11% (min 9px) + nudge flush box-wall pins 6px outward along lead axis
        # so `graph_tracer._paint_crystal_body` (which insets 3-pin crystal boxes by 5px) completely erases
        # the outer black crystal outline and NEVER shorts p0/p1/gnd through the rectangle frame!
        if t == "crystal":
            bw_c, bh_c = max(1.0, x1 - x0), max(1.0, y1 - y0)
            cx_c, cy_c = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            pad_x = max(9.0, 0.11 * bw_c)
            pad_y = max(9.0, 0.11 * bh_c)
            new_kpts: List[Tuple[float, float, int]] = []
            for kx, ky, kv in kpts:
                if kv > 0:
                    dx, dy = kx - cx_c, ky - cy_c
                    if abs(dx) >= abs(dy):
                        kx = max(0.0, min(float(W - 1), kx + (6.0 if dx >= 0 else -6.0)))
                    else:
                        ky = max(0.0, min(float(H - 1), ky + (6.0 if dy >= 0 else -6.0)))
                    new_kpts.append((kx, ky, kv))
                else:
                    new_kpts.append((0.0, 0.0, 0))
            kpts = new_kpts
            x0 = max(0.0, x0 - pad_x)
            y0 = max(0.0, y0 - pad_y)
            x1 = min(float(W), x1 + pad_x)
            y1 = min(float(H), y1 + pad_y)

        # Pad tight passive/semiconductor bboxes outward by ~8% per side (min 3.5px, max 9px)
        # while keeping pin keypoints at their EXACT pixels — aligns with runtime OCR proximity
        # thresholds (e.g. D907 02Z15A & C905 on Toshiba PSU) and scale_norm symbol size estimates!
        if t in _PAD_PASSIVE_SEMI_TYPES:
            bw_p, bh_p = max(1.0, x1 - x0), max(1.0, y1 - y0)
            px_pad = max(3.0, min(7.5, 0.065 * bw_p))
            py_pad = max(3.0, min(7.5, 0.065 * bh_p))
            x0 = max(0.0, x0 - px_pad)
            y0 = max(0.0, y0 - py_pad)
            x1 = min(float(W), x1 + px_pad)
            y1 = min(float(H), y1 + py_pad)

        # Ensure bbox encloses visible keypoints cleanly
        for kx, ky, kv in kpts:
            if kv > 0:
                x0, y0 = min(x0, kx), min(y0, ky)
                x1, y1 = max(x1, kx), max(y1, ky)

        cid = CLASS_TO_ID[t]
        objs.append({"cid": cid, "xyxy": (x0, y0, x1, y1), "kpts": kpts[:NUM_KEYPOINTS]})
        meta["classes"].add(cid)

        if t == "crystal" and not c.get("is_partial_on_border"):
            meta["crystals"].append((x0, y0, x1, y1))
        elif t == "ind" and not c.get("is_partial_on_border"):
            meta["inds"].append((x0, y0, x1, y1))
            n_vis_ind = sum(1 for _, _, kv in kpts[:NUM_KEYPOINTS] if kv > 0)
            if n_vis_ind >= 3:
                meta["ind_tapped"].append((x0, y0, x1, y1))
            if n_vis_ind >= 4:
                meta["ind_4pin"].append((x0, y0, x1, y1))
        elif t in ("npn", "pnp") and not c.get("is_partial_on_border"):
            meta["bjts"].append((x0, y0, x1, y1))
        elif t == "ext_port":
            meta["ext_ports"].append((x0, y0, x1, y1))
        elif t in ("ic", "opamp"):
            meta["ic_boxes"].append((x0, y0, x1, y1))
            raw_pins = [
                (float(p["x_norm"]) * W, float(p["y_norm"]) * H)
                for p in (c.get("pins") or [])
                if p.get("x_norm") is not None and p.get("y_norm") is not None
            ]
            # Check whether this IC/opamp uses large Toshiba-style circled pin badges
            # where `tiles_1000_gt` placed `(px, py)` on the outer circle rim (wire exit).
            snapped_badges: List[Optional[Tuple[float, float, float]]] = []
            if gray is not None and len(raw_pins) >= 2 and max(x1 - x0, y1 - y0) >= 260.0:
                for px, py in raw_pins:
                    snapped_badges.append(_snap_circled_badge_inward(gray, px, py, t, x0, y0, x1, y1))
            found_rs = [sb[2] for sb in snapped_badges if sb is not None]
            is_circled_ic = len(found_rs) >= 2
            r_med = float(np.median(found_rs)) if is_circled_ic else 0.0

            half = max(13.0, min(22.0, 0.055 * max(x1 - x0, y1 - y0)))
            for pidx, (px, py) in enumerate(raw_pins):
                if is_circled_ic:
                    sb = snapped_badges[pidx] if pidx < len(snapped_badges) else None
                    if sb is not None:
                        bcx, bcy, br = sb
                    else:
                        ix, iy = _inward_unit_vec(t, px, py, x0, y0, x1, y1)
                        bcx = max(0.0, min(float(W - 1), px + ix * r_med))
                        bcy = max(0.0, min(float(H - 1), py + iy * r_med))
                        br = r_med
                    # `pin` keypoint at circled badge center, `exit` at outer rim wire exit,
                    # bbox enclosing the full circular badge + wire exit (matches `_detect_nn_pin_circular_badge`!)
                    rad_pad = max(br * 1.15, br + 6.0)
                    pbx0 = max(0.0, min(bcx - rad_pad, px - 4.0))
                    pby0 = max(0.0, min(bcy - rad_pad, py - 4.0))
                    pbx1 = min(float(W), max(bcx + rad_pad, px + 4.0))
                    pby1 = min(float(H), max(bcy + rad_pad, py + 4.0))
                    objs.append({
                        "cid": IC_PIN_CLASS_ID,
                        "xyxy": (pbx0, pby0, pbx1, pby1),
                        "kpts": [(bcx, bcy, 2), (px, py, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
                    })
                else:
                    ex, ey = _ic_pin_outward_exit(t, px, py, x0, y0, x1, y1, W, H, dist_px=14.0)
                    pbx0 = max(0.0, min(px, ex) - half)
                    pby0 = max(0.0, min(py, ey) - half)
                    pbx1 = min(float(W), max(px, ex) + half)
                    pby1 = min(float(H), max(py, ey) + half)
                    objs.append({
                        "cid": IC_PIN_CLASS_ID,
                        "xyxy": (pbx0, pby0, pbx1, pby1),
                        "kpts": [(px, py, 2), (ex, ey, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
                    })
                meta["classes"].add(IC_PIN_CLASS_ID)

        if t in ("diode", "zener") and "anode" in pins_px and "cathode" in pins_px:
            dx = abs(pins_px["cathode"][0] - pins_px["anode"][0])
            dy = abs(pins_px["cathode"][1] - pins_px["anode"][1])
            if dx > 5.0 and dy > 5.0:
                ang = math.degrees(math.atan2(dy, dx))
                if 20.0 <= ang <= 70.0:
                    meta["diag_diodes"].append((x0, y0, x1, y1))

        if t == "polcap" and c.get("plus_mark"):
            pm = c["plus_mark"]
            px, py = float(pm["x_norm"]) * W, float(pm["y_norm"]) * H
            objs.append({
                "cid": CAP_PLUS_CLASS_ID,
                "xyxy": (px - 8.0, py - 8.0, px + 8.0, py + 8.0),
                "kpts": [(px, py, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
            })
            meta["classes"].add(CAP_PLUS_CLASS_ID)

    for j in label.get("junctions") or []:
        jx, jy = float(j["x_norm"]) * W, float(j["y_norm"]) * H
        objs.append({
            "cid": JUNCTION_CLASS_ID,
            "xyxy": (jx - 8.0, jy - 8.0, jx + 8.0, jy + 8.0),
            "kpts": [(jx, jy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(JUNCTION_CLASS_ID)

    for j in label.get("crossings") or []:
        jx, jy = float(j["x_norm"]) * W, float(j["y_norm"]) * H
        objs.append({
            "cid": CROSSING_CLASS_ID,
            "xyxy": (jx - 9.0, jy - 9.0, jx + 9.0, jy + 9.0),
            "kpts": [(jx, jy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(CROSSING_CLASS_ID)

    return objs, meta


def make_runtime_no_text_gray(bgr: np.ndarray, label: Dict[str, Any], objs: Sequence[Dict[str, Any]]) -> np.ndarray:
    """
    Fast deterministic simulation of Layer 1 (`extract_background_layer` dash-dot/dotted
    border removal) + Layer 2 (`text_layer.no_text_gray` text erasure):
      - Runs real Layer 1 `extract_background_layer` (`symbol_clean_gray`) so dash-dot PCB
        borders running through `ext_port` circles are erased identically to runtime!
      - Erases GT text regions (`texts[]`) while preserving long horizontal/vertical wire
        lines AND never erasing `cap_plus` marks or non-IC component bodies.
      - Naturally erases digits inside IC pin badges -> real erased-badge hard negatives!
    """
    from backend.vector_decomp import layers as L

    orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    H, W = orig_gray.shape[:2]
    try:
        binary = cv2.adaptiveThreshold(
            orig_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
        )
        bg = L.extract_background_layer(orig_gray, binary, bgr=bgr if bgr.ndim == 3 else None)
        gray = bg.symbol_clean_gray if bg.symbol_clean_gray is not None else bg.clean_gray
    except Exception:
        gray = orig_gray
    paper = int(np.clip(np.percentile(gray, 90), 235, 255))

    # Build a dark-ink mask and identify long H/V wires to protect during text erasure
    ink = (gray < max(140, paper - 55)).astype(np.uint8)
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31))
    wire_protect = cv2.bitwise_or(cv2.morphologyEx(ink, cv2.MORPH_OPEN, k_h), cv2.morphologyEx(ink, cv2.MORPH_OPEN, k_v))
    wire_protect = cv2.dilate(wire_protect, np.ones((3, 3), np.uint8), iterations=1)

    cap_plus_pts = [(0.5 * (o["xyxy"][0] + o["xyxy"][2]), 0.5 * (o["xyxy"][1] + o["xyxy"][3]))
                    for o in objs if o["cid"] == CAP_PLUS_CLASS_ID]
    comp_boxes = [o["xyxy"] for o in objs if o["cid"] not in (14, 15, 18, 19, 22, 24)]

    out = gray.copy()
    for tx in label.get("texts") or []:
        bn = tx.get("bbox_norm")
        if not bn or len(bn) != 4:
            continue
        x0 = max(0, int(math.floor(bn[0] * W)) - 1)
        y0 = max(0, int(math.floor(bn[1] * H)) - 1)
        x1 = min(W, int(math.ceil(bn[2] * W)) + 1)
        y1 = min(H, int(math.ceil(bn[3] * H)) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        tb = (float(x0), float(y0), float(x1), float(y1))
        # Never erase a box covering a cap_plus mark
        if any(x0 - 4 <= px <= x1 + 4 and y0 - 4 <= py <= y1 + 4 for px, py in cap_plus_pts):
            continue
        # Never erase a box that substantially overlaps a non-IC component body
        if any(_box_overlap_min_frac(tb, cb) > 0.35 for cb in comp_boxes):
            continue
        roi = out[y0:y1, x0:x1]
        prot = wire_protect[y0:y1, x0:x1]
        dark = roi < max(155, paper - 40)
        erase_mask = dark & (prot == 0)
        if np.any(erase_mask):
            roi[erase_mask] = paper
            out[y0:y1, x0:x1] = roi

    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def extract_zoom_crop(
    img: np.ndarray,
    objs: Sequence[Dict[str, Any]],
    focus_xyxy: Tuple[float, float, float, float],
    crop_size: int,
    rng: random.Random,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
    """Crop a square `crop_size x crop_size` window around `focus_xyxy`, preserving all GT objects inside."""
    H, W = img.shape[:2]
    cs = min(crop_size, min(W, H))
    if cs < 256:
        return None
    fcx = 0.5 * (focus_xyxy[0] + focus_xyxy[2])
    fcy = 0.5 * (focus_xyxy[1] + focus_xyxy[3])
    fw = max(1.0, focus_xyxy[2] - focus_xyxy[0])
    fh = max(1.0, focus_xyxy[3] - focus_xyxy[1])
    j_lim_x = max(0.0, min(max(20.0, cs * 0.22), 0.5 * cs - 0.5 * fw - 12.0))
    j_lim_y = max(0.0, min(max(20.0, cs * 0.22), 0.5 * cs - 0.5 * fh - 12.0))
    cx = fcx + (rng.uniform(-j_lim_x, j_lim_x) if j_lim_x > 1.0 else 0.0)
    cy = fcy + (rng.uniform(-j_lim_y, j_lim_y) if j_lim_y > 1.0 else 0.0)
    x0 = int(round(max(0.0, min(float(W - cs), cx - 0.5 * cs))))
    y0 = int(round(max(0.0, min(float(H - cs), cy - 0.5 * cs))))
    x1, y1 = x0 + cs, y0 + cs
    crop = img[y0:y1, x0:x1].copy()

    crop_objs: List[Dict[str, Any]] = []
    for o in objs:
        ox0, oy0, ox1, oy1 = o["xyxy"]
        ix0, iy0 = max(ox0, float(x0)), max(oy0, float(y0))
        ix1, iy1 = min(ox1, float(x1)), min(oy1, float(y1))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        orig_area = max(1.0, (ox1 - ox0) * (oy1 - oy0))
        vis_frac = ((ix1 - ix0) * (iy1 - iy0)) / orig_area
        if vis_frac < 0.62:
            continue
        nx0, ny0, nx1, ny1 = ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0
        nkpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in o["kpts"]:
            if kv > 0 and (x0 - 4) <= kx <= (x1 + 4) and (y0 - 4) <= ky <= (y1 + 4):
                nkpts.append((max(0.0, min(float(cs), kx - x0)), max(0.0, min(float(cs), ky - y0)), kv))
            else:
                nkpts.append((0.0, 0.0, 0))
        crop_objs.append({"cid": o["cid"], "xyxy": (nx0, ny0, nx1, ny1), "kpts": nkpts})

    if not crop_objs:
        return None
    return crop, crop_objs


# ---------------------------------------------------------------------------
# Specialist 100%-Labeled 26-Class Synthetic Generators
# ---------------------------------------------------------------------------

def _draw_halftone_strip(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
    *,
    tint: str = "gray",
) -> None:
    ih, iw = img.shape[:2]
    rx0, ry0 = max(0, min(x0, x1)), max(0, min(y0, y1))
    rx1, ry1 = min(iw - 1, max(x0, x1)), min(ih - 1, max(y0, y1))
    if rx1 - rx0 < 8 or ry1 - ry0 < 6:
        return
    step = rng.randint(5, 8)
    dot_r = rng.choice([1, 1, 2])
    if tint == "pink":
        col = (120, 95, 225)
    elif tint == "red":
        col = (65, 50, 205)
    else:
        v = rng.randint(40, 115)
        col = (v, v, v)
    row_i = 0
    for yy in range(ry0 + 2, ry1 - 1, step):
        xo = (step // 2) if (row_i % 2 == 1) else 0
        for xx in range(rx0 + 2 + xo, rx1 - 1, step):
            cv2.circle(img, (xx, yy), dot_r, col, -1, cv2.LINE_AA)
        row_i += 1


def _rot_pt(cx: float, cy: float, lx: float, ly: float, rot_deg: float) -> Tuple[float, float]:
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)


def _draw_dashed_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int], t: int, dash: int = 16, gap: int = 10) -> None:
    for (ax, ay), (bx, by) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dist = math.hypot(bx - ax, by - ay)
        if dist < 4:
            continue
        ux, uy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            e = min(dist, pos + dash)
            cv2.line(img, (int(round(ax + ux * pos)), int(round(ay + uy * pos))),
                     (int(round(ax + ux * e)), int(round(ay + uy * e))), col, t)
            pos = e + gap


def _draw_specialist_crystal_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic vintage crystal tiles (BOTH raw text-ful + stipple-band AND grayscale clean)
    covering ALL 5 vintage crystal/filter styles paired with labeled `res`, `cap`, `polcap`+`cap_plus`,
    `gnd`, `junction`, and `opamp`+`ic_pin` so crystal NEVER confuses with vertical `cap` plates!
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024, 1152])
    h = rng.choice([768, 896, 1024, 1152])
    is_gray_view = rng.random() < 0.35
    paper = rng.randint(242, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 32)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([2, 2, 3, 3, 4])

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 28.0) -> bool:
        for ox0, oy0, ox1, oy1 in occupied:
            if max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1):
                return True
        return False

    def _line_r(cx: float, cy: float, rot: float, x0: float, y0: float, x1: float, y1: float, t: int) -> None:
        p0 = _rot_pt(cx, cy, x0, y0, rot)
        p1 = _rot_pt(cx, cy, x1, y1, rot)
        cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)

    def _rect_r(cx: float, cy: float, rot: float, x0: float, y0: float, x1: float, y1: float, t: int, fill=None) -> None:
        pts = np.array([
            _rot_pt(cx, cy, x0, y0, rot), _rot_pt(cx, cy, x1, y0, rot),
            _rot_pt(cx, cy, x1, y1, rot), _rot_pt(cx, cy, x0, y1, rot),
        ], dtype=np.int32)
        if fill is not None:
            cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, ink, t)

    def _draw_gnd_at(gx: float, gy: float, sc: float) -> None:
        if gy + 45 * sc >= h - 10 or gx - 35 * sc <= 10 or gx + 35 * sc >= w - 10:
            return
        bar_w = rng.uniform(22.0, 34.0) * sc
        stem = rng.uniform(14.0, 24.0) * sc
        by = gy + stem
        cv2.line(img, (int(round(gx)), int(round(gy))), (int(round(gx)), int(round(by))), ink, sw)
        cv2.line(img, (int(round(gx - bar_w * 0.5)), int(round(by))), (int(round(gx + bar_w * 0.5)), int(round(by))), ink, max(2, sw))
        # Rake teeth (Toshiba/Yamaha style) or 3-bar (Pioneer style)
        if rng.random() < 0.65:
            for k in (-0.42, -0.14, 0.14, 0.42):
                tx = gx + k * bar_w
                cv2.line(img, (int(round(tx)), int(round(by))), (int(round(tx - 6 * sc)), int(round(by + 12 * sc))), ink, max(1, sw - 1))
            y2 = by + 13 * sc
        else:
            cv2.line(img, (int(round(gx - bar_w * 0.34)), int(round(by + 6 * sc))), (int(round(gx + bar_w * 0.34)), int(round(by + 6 * sc))), ink, sw)
            cv2.line(img, (int(round(gx - bar_w * 0.16)), int(round(by + 12 * sc))), (int(round(gx + bar_w * 0.16)), int(round(by + 12 * sc))), ink, sw)
            y2 = by + 14 * sc
        objs.append({
            "cid": CLASS_TO_ID["gnd"],
            "xyxy": (gx - bar_w * 0.55, gy, gx + bar_w * 0.55, y2),
            "kpts": [(gx, gy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        occupied.append((gx - bar_w * 0.6, gy - 4, gx + bar_w * 0.6, y2 + 6))

    n_crystals = rng.randint(2, 4)
    styles = ["3pin_z101", "2pin_t103", "3pin_yamaha_sq", "3pin_twin_cf", "3pin_vnotch_f1", "3pin_plain_box"]
    weights = [0.34, 0.24, 0.16, 0.09, 0.10, 0.07]
    n_placed = 0
    # 30% of crystal tiles include a zoomed-in large-scale crystal (18-32% of image size -> fixes Z101 zoomed-crop collapse!)
    force_zoom_first = rng.random() < 0.32

    for _ in range(n_crystals * 5):
        if n_placed >= n_crystals:
            break
        st = rng.choices(styles, weights=weights, k=1)[0]
        cx = rng.uniform(155, w - 155)
        cy = rng.uniform(155, h - 185)
        if force_zoom_first and n_placed == 0:
            sc = rng.uniform(1.85, 2.80)
        else:
            sc = rng.uniform(0.62, 1.62)
        rot = rng.choice([0, 0, 0, 90, 180, 270]) if st in ("3pin_z101", "3pin_yamaha_sq") else rng.choice([0, 90, 180, 270])

        if st == "3pin_z101" or st == "3pin_twin_cf":
            slab_w = rng.uniform(56.0, 92.0) * sc
            slab_h = rng.uniform(16.0, 28.0) * sc
            gap = rng.uniform(6.0, 12.0) * sc
            stub_t = rng.uniform(12.0, 24.0) * sc
            stub_b = rng.uniform(14.0, 28.0) * sc
            y_bt = -(slab_h * 0.5 + gap)
            y_bb = +(slab_h * 0.5 + gap)
            y_pt = y_bt - stub_t
            y_pb = y_bb + stub_b
            x_p0, x_p1 = -slab_w * 0.34, +slab_w * 0.34

            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 0.64, slab_w * 0.64) for ly in (y_pt - 8, y_pb + 8)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=45):
                continue

            # Authentic Toshiba SA-725 stipple band running straight along top horizontal signal bus!
            if rng.random() < 0.78:
                tint = "gray" if is_gray_view else rng.choice(["pink", "red", "gray"])
                if rng.random() < 0.70:
                    # Continuous stipple band across top wire (exact Z101 look in user screenshot!)
                    hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 1.4, slab_w * 1.4) for ly in (y_pt - 10 * sc, y_pt + 10 * sc)]
                    _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)),
                                         int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, tint=tint)
                else:
                    for side_s in (-1.0, 1.0):
                        hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (side_s * slab_w * 0.25, side_s * (slab_w * 0.5 + 65 * sc)) for ly in (y_pt - 12 * sc, y_pt + 8 * sc)]
                        _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)),
                                             int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, tint=tint)

            # Outward wires: elbows left/right + bottom ground wire
            _line_r(cx, cy, rot, x_p0, y_pt, x_p0, y_bt, sw)
            _line_r(cx, cy, rot, x_p1, y_pt, x_p1, y_bt, sw)
            _line_r(cx, cy, rot, x_p0 - 75 * sc, y_pt, x_p0, y_pt, sw)
            _line_r(cx, cy, rot, x_p1, y_pt, x_p1 + 75 * sc, y_pt, sw)
            _line_r(cx, cy, rot, 0, y_bb, 0, y_pb + 24 * sc, sw)

            # Split top electrode bars + center bottom electrode bar
            _line_r(cx, cy, rot, -slab_w * 0.55, y_bt, -slab_w * 0.13, y_bt, max(sw + 1, 3))
            _line_r(cx, cy, rot, +slab_w * 0.13, y_bt, +slab_w * 0.55, y_bt, max(sw + 1, 3))
            bot_half = slab_w * (0.48 if st == "3pin_twin_cf" else 0.30)
            _line_r(cx, cy, rot, -bot_half, y_bb, +bot_half, y_bb, max(sw + 1, 3))

            if st == "3pin_z101":
                _rect_r(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
            else:
                mg = slab_w * 0.08
                _rect_r(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, -mg, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
                _rect_r(cx, cy, rot, +mg, -slab_h * 0.5, +slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))

            p0 = _rot_pt(cx, cy, x_p0, y_pt, rot)
            p1 = _rot_pt(cx, cy, x_p1, y_pt, rot)
            pg = _rot_pt(cx, cy, 0, y_pb, rot)
            objs.append({
                "cid": CRYSTAL_CLASS_ID,
                "xyxy": (bx0, by0, bx1, by1),
                "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
            })
            occupied.append((bx0 - 15, by0 - 48, bx1 + 15, by1 + 25))

            # Optional ground symbol directly below bottom stem when rot == 0 (authentic Z101!)
            if rot == 0 and rng.random() < 0.70:
                _draw_gnd_at(pg[0], pg[1] + 20 * sc, sc)

            # Optional un-erased stacked text (`Z101` + `10.7MM`) right above top stipple wire!
            if not is_gray_view or rng.random() < 0.45:
                ref = rng.choice(["Z101", "Z102", "CF01", "CF02", "CF03", "CF1", "X101"])
                freq = rng.choice(["10.7MM", "10.7MHz", "10.7M", "455K", "455kHz"])
                cv2.putText(img, ref, (int(bx0 + 6), max(28, int(by0 - 30 * sc))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.65, 1.05) * min(1.2, sc), ink, max(1, sw - 1), cv2.LINE_AA)
                if rng.random() < 0.80:
                    cv2.putText(img, freq, (int(max(8, bx0 - 10)), max(48, int(by0 - 6 * sc))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.58, 0.92) * min(1.2, sc), ink, max(1, sw - 1), cv2.LINE_AA)
            n_placed += 1

        elif st == "2pin_t103":
            # Mix both standard `T103` and compact `—|[ ]|—` quartz crystals (no dashed box) vs polcap confusion!
            compact_q = rng.random() < 0.45
            slab_w = (rng.uniform(11.0, 20.0) if compact_q else rng.uniform(18.0, 32.0)) * sc
            slab_h = (rng.uniform(22.0, 36.0) if compact_q else rng.uniform(34.0, 52.0)) * sc
            gap = (rng.uniform(3.5, 7.0) if compact_q else rng.uniform(5.5, 10.5)) * sc
            bar_h = slab_h * rng.uniform(0.95, 1.15)
            stub = rng.uniform(11.0, 22.0) * sc
            x_bar = slab_w * 0.5 + gap
            x_pin = x_bar + stub
            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 8, x_pin + 8) for ly in (-bar_h * 0.5 - 8, bar_h * 0.5 + 8)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=34):
                continue
            if not compact_q and rng.random() < 0.72:
                tint = "gray" if is_gray_view else rng.choice(["pink", "red", "gray"])
                hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 45, x_pin + 45) for ly in (-slab_h * 0.35, slab_h * 0.55)]
                _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)),
                                     int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, tint=tint)
            if not compact_q and rng.random() < 0.42:
                _draw_dashed_rect(img, int(bx0 - 18), int(by0 - 20), int(bx1 + 18), int(by1 + 20), ink, max(2, sw - 1))
            _line_r(cx, cy, rot, -x_bar - 55 * sc, 0, -x_bar, 0, sw)
            _line_r(cx, cy, rot, x_bar, 0, x_bar + 55 * sc, 0, sw)
            _line_r(cx, cy, rot, -x_bar, -bar_h * 0.5, -x_bar, bar_h * 0.5, max(sw + 1, 3))
            _line_r(cx, cy, rot, x_bar, -bar_h * 0.5, x_bar, bar_h * 0.5, max(sw + 1, 3))
            _rect_r(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper) if rng.random() < 0.55 else None)
            p0 = _rot_pt(cx, cy, -x_pin, 0, rot)
            p1 = _rot_pt(cx, cy, x_pin, 0, rot)
            objs.append({
                "cid": CRYSTAL_CLASS_ID,
                "xyxy": (bx0, by0, bx1, by1),
                "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
            })
            if not is_gray_view or rng.random() < 0.45:
                cv2.putText(img, rng.choice(["T103", "X1", "X201", "Y1", "XTAL", "CF1"]), (int(bx0), max(26, int(by0 - 12))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.58, 0.92), ink, max(1, sw - 1), cv2.LINE_AA)
            occupied.append((bx0 - 14, by0 - 30, bx1 + 14, by1 + 14))
            n_placed += 1

        elif st == "3pin_yamaha_sq":
            # Yamaha CR-620/600/800 hollow-square 3-pin ceramic filter (`CF101`..`CF104`, ~60x60 empty square,
            # L/R leads + bottom ground lead + red/pink signal highlight + optional small bypass cap across top!)
            side = rng.uniform(46.0, 74.0) * sc
            stub = rng.uniform(11.0, 18.0) * sc
            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-side * 0.5 - stub, side * 0.5 + stub) for ly in (-side * 0.5 - 9, side * 0.5 + stub)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=40):
                continue
            # Optional Yamaha red/pink signal highlight along the L/R signal line
            if not is_gray_view and rng.random() < 0.72:
                h_col = rng.choice([(105, 95, 235), (145, 130, 240), (95, 85, 220)])
                pL = _rot_pt(cx, cy, -side * 0.5 - 55 * sc, 0, rot)
                pR = _rot_pt(cx, cy, +side * 0.5 + 55 * sc, 0, rot)
                ov = img.copy()
                cv2.line(ov, (int(round(pL[0])), int(round(pL[1]))), (int(round(pR[0])), int(round(pR[1]))), h_col, max(8, int(round(11 * sc))), cv2.LINE_AA)
                cv2.addWeighted(ov, 0.42, img, 0.58, 0.0, dst=img)
            _line_r(cx, cy, rot, -side * 0.5 - 55 * sc, 0, -side * 0.5, 0, sw)
            _line_r(cx, cy, rot, +side * 0.5, 0, +side * 0.5 + 55 * sc, 0, sw)
            _line_r(cx, cy, rot, 0, +side * 0.5, 0, +side * 0.5 + 48 * sc, sw)
            _rect_r(cx, cy, rot, -side * 0.5, -side * 0.5, +side * 0.5, +side * 0.5, max(sw, 2), fill=(paper, paper, paper))
            p0 = _rot_pt(cx, cy, -side * 0.5 - stub * 0.5, 0, rot)
            p1 = _rot_pt(cx, cy, +side * 0.5 + stub * 0.5, 0, rot)
            pg = _rot_pt(cx, cy, 0, +side * 0.5 + stub * 0.5, rot)
            objs.append({
                "cid": CRYSTAL_CLASS_ID,
                "xyxy": (bx0, by0, bx1, by1),
                "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
            })
            # Optional small bridging capacitor (`1p`) across the top of CF101..CF104 (properly labeled as `cap`!)
            if rot == 0 and rng.random() < 0.55 and by0 - 44 * sc > 24:
                cy_cap = by0 - 22 * sc
                lx_c, rx_c = cx - side * 0.5 - 22 * sc, cx + side * 0.5 + 22 * sc
                cv2.line(img, (int(lx_c), int(cy)), (int(lx_c), int(cy_cap)), ink, sw)
                cv2.line(img, (int(rx_c), int(cy)), (int(rx_c), int(cy_cap)), ink, sw)
                cv2.line(img, (int(lx_c), int(cy_cap)), (int(cx - 4 * sc), int(cy_cap)), ink, sw)
                cv2.line(img, (int(cx + 4 * sc), int(cy_cap)), (int(rx_c), int(cy_cap)), ink, sw)
                cv2.line(img, (int(cx - 4 * sc), int(cy_cap - 11 * sc)), (int(cx - 4 * sc), int(cy_cap + 11 * sc)), ink, max(2, sw))
                cv2.line(img, (int(cx + 4 * sc), int(cy_cap - 11 * sc)), (int(cx + 4 * sc), int(cy_cap + 11 * sc)), ink, max(2, sw))
                objs.append({
                    "cid": 1,
                    "xyxy": (cx - 16 * sc, cy_cap - 14 * sc, cx + 16 * sc, cy_cap + 14 * sc),
                    "kpts": [(cx - 14 * sc, cy_cap, 2), (cx + 14 * sc, cy_cap, 2), (0, 0, 0), (0, 0, 0)],
                })
                occupied.append((lx_c - 8, cy_cap - 18 * sc, rx_c + 8, by1 + 18))
            else:
                occupied.append((bx0 - 15, by0 - 34, bx1 + 15, by1 + 22))
            if rot == 0 and rng.random() < 0.65:
                _draw_gnd_at(pg[0], pg[1] + 22 * sc, sc)
            if not is_gray_view or rng.random() < 0.45:
                lbl = rng.choice(["CF101", "CF102", "CF103", "CF104", "T201"])
                cv2.putText(img, lbl, (int(bx0 + 4), min(h - 10, int(by1 + 20))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.55, 0.85), ink, max(1, sw - 1), cv2.LINE_AA)
            n_placed += 1

        else:
            is_vnotch = st == "3pin_vnotch_f1"
            bw_b = (rng.uniform(46.0, 74.0) if is_vnotch else rng.uniform(48.0, 72.0)) * sc
            bh_b = (rng.uniform(60.0, 94.0) if is_vnotch else rng.uniform(28.0, 44.0)) * sc
            stub = rng.uniform(11.0, 18.0) * sc
            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-bw_b * 0.5 - stub, bw_b * 0.5 + stub) for ly in (-bh_b * 0.5 - 9, bh_b * 0.5 + stub)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=36):
                continue
            y_io = -bh_b * 0.20 if is_vnotch else 0.0
            _line_r(cx, cy, rot, -bw_b * 0.5 - 45 * sc, y_io, -bw_b * 0.5, y_io, sw)
            _line_r(cx, cy, rot, bw_b * 0.5, y_io, bw_b * 0.5 + 45 * sc, y_io, sw)
            _line_r(cx, cy, rot, 0, bh_b * 0.5, 0, bh_b * 0.5 + 45 * sc, sw)
            _rect_r(cx, cy, rot, -bw_b * 0.5, -bh_b * 0.5, bw_b * 0.5, bh_b * 0.5, max(sw, 2), fill=(paper, paper, paper))
            if is_vnotch:
                _line_r(cx, cy, rot, -bw_b * 0.48, -bh_b * 0.48, -bw_b * 0.12, bh_b * 0.48, max(2, sw - 1))
                _line_r(cx, cy, rot, +bw_b * 0.48, -bh_b * 0.48, +bw_b * 0.12, bh_b * 0.48, max(2, sw - 1))
            p0 = _rot_pt(cx, cy, -bw_b * 0.5 - stub * 0.6, y_io, rot)
            p1 = _rot_pt(cx, cy, +bw_b * 0.5 + stub * 0.6, y_io, rot)
            pg = _rot_pt(cx, cy, 0, bh_b * 0.5 + stub * 0.6, rot)
            objs.append({
                "cid": CRYSTAL_CLASS_ID,
                "xyxy": (bx0, by0, bx1, by1),
                "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
            })
            if not is_gray_view or rng.random() < 0.45:
                lbl = rng.choice(["F1", "F2", "F3", "CF02"]) if is_vnotch else rng.choice(["CF101", "CF102", "T201"])
                cv2.putText(img, lbl, (int(bx0 + 6), max(24, int(by0 - 8))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.60, 0.90), ink, max(1, sw - 1), cv2.LINE_AA)
            occupied.append((bx0 - 12, by0 - 34, bx1 + 12, by1 + 16))
            n_placed += 1

    # Add labeled contrast plain caps (`cap`), `polcap`+`cap_plus`, and resistors (`res`) in same scene
    for _ in range(rng.randint(2, 4)):
        for _ in range(6):
            pcx, pcy = rng.uniform(90, w - 90), rng.uniform(90, h - 90)
            if _hit(pcx - 40, pcy - 40, pcx + 40, pcy + 40, pad=18):
                continue
            kind = rng.choice(["cap", "polcap", "res"])
            horiz = rng.random() < 0.5
            if kind == "cap":
                gap_c = rng.uniform(6.0, 10.0)
                ph = rng.uniform(22.0, 34.0)
                if horiz:
                    cv2.line(img, (int(pcx - 30), int(pcy)), (int(pcx - gap_c / 2), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + gap_c / 2), int(pcy)), (int(pcx + 30), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx - gap_c / 2), int(pcy - ph / 2)), (int(pcx - gap_c / 2), int(pcy + ph / 2)), ink, sw + 1)
                    cv2.line(img, (int(pcx + gap_c / 2), int(pcy - ph / 2)), (int(pcx + gap_c / 2), int(pcy + ph / 2)), ink, sw + 1)
                    objs.append({"cid": 1, "xyxy": (pcx - 20, pcy - ph / 2 - 4, pcx + 20, pcy + ph / 2 + 4),
                                 "kpts": [(pcx - 18, pcy, 2), (pcx + 18, pcy, 2), (0, 0, 0), (0, 0, 0)]})
                else:
                    cv2.line(img, (int(pcx), int(pcy - 30)), (int(pcx), int(pcy - gap_c / 2)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + gap_c / 2)), (int(pcx), int(pcy + 30)), ink, sw)
                    cv2.line(img, (int(pcx - ph / 2), int(pcy - gap_c / 2)), (int(pcx + ph / 2), int(pcy - gap_c / 2)), ink, sw + 1)
                    cv2.line(img, (int(pcx - ph / 2), int(pcy + gap_c / 2)), (int(pcx + ph / 2), int(pcy + gap_c / 2)), ink, sw + 1)
                    objs.append({"cid": 1, "xyxy": (pcx - ph / 2 - 4, pcy - 20, pcx + ph / 2 + 4, pcy + 20),
                                 "kpts": [(pcx, pcy - 18, 2), (pcx, pcy + 18, 2), (0, 0, 0), (0, 0, 0)]})
            elif kind == "polcap":
                flip = rng.choice([-1, 1])
                if horiz:
                    cv2.line(img, (int(pcx - 32), int(pcy)), (int(pcx - 6), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + 6), int(pcy)), (int(pcx + 32), int(pcy)), ink, sw)
                    p_x, n_x = (pcx - 6, pcx + 6) if flip > 0 else (pcx + 6, pcx - 6)
                    cv2.rectangle(img, (int(min(p_x, p_x - flip * 7)), int(pcy - 14)), (int(max(p_x, p_x - flip * 7)), int(pcy + 14)), ink, max(2, sw))
                    cv2.rectangle(img, (int(min(n_x, n_x + flip * 6)), int(pcy - 14)), (int(max(n_x, n_x + flip * 6)), int(pcy + 14)), ink, -1)
                    px_p, py_p = pcx - flip * 16, pcy - 16
                    cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                    cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                    objs.append({"cid": 2, "xyxy": (pcx - 22, pcy - 18, pcx + 22, pcy + 18),
                                 "kpts": [(pcx - flip * 20, pcy, 2), (pcx + flip * 20, pcy, 2), (0, 0, 0), (0, 0, 0)]})
                    objs.append({"cid": CAP_PLUS_CLASS_ID, "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                                 "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
                else:
                    cv2.line(img, (int(pcx), int(pcy - 32)), (int(pcx), int(pcy - 6)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + 6)), (int(pcx), int(pcy + 32)), ink, sw)
                    p_y, n_y = (pcy - 6, pcy + 6) if flip > 0 else (pcy + 6, pcy - 6)
                    cv2.rectangle(img, (int(pcx - 14), int(min(p_y, p_y - flip * 7))), (int(pcx + 14), int(max(p_y, p_y - flip * 7))), ink, max(2, sw))
                    cv2.rectangle(img, (int(pcx - 14), int(min(n_y, n_y + flip * 6))), (int(pcx + 14), int(max(n_y, n_y + flip * 6))), ink, -1)
                    px_p, py_p = pcx + 16, pcy - flip * 16
                    cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                    cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                    objs.append({"cid": 2, "xyxy": (pcx - 18, pcy - 22, pcx + 18, pcy + 22),
                                 "kpts": [(pcx, pcy - flip * 20, 2), (pcx, pcy + flip * 20, 2), (0, 0, 0), (0, 0, 0)]})
                    objs.append({"cid": CAP_PLUS_CLASS_ID, "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                                 "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            else:
                # Zigzag resistor
                pts_r = []
                n_z = 6
                if horiz:
                    cv2.line(img, (int(pcx - 42), int(pcy)), (int(pcx - 24), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + 24), int(pcy)), (int(pcx + 42), int(pcy)), ink, sw)
                    pts_r.append((pcx - 24, pcy))
                    for k in range(n_z):
                        pts_r.append((pcx - 24 + (k + 0.5) * 48 / n_z, pcy + (9 if k % 2 == 0 else -9)))
                    pts_r.append((pcx + 24, pcy))
                    cv2.polylines(img, [np.array(pts_r, dtype=np.int32)], False, ink, sw)
                    objs.append({"cid": 0, "xyxy": (pcx - 28, pcy - 13, pcx + 28, pcy + 13),
                                 "kpts": [(pcx - 26, pcy, 2), (pcx + 26, pcy, 2), (0, 0, 0), (0, 0, 0)]})
                else:
                    cv2.line(img, (int(pcx), int(pcy - 42)), (int(pcx), int(pcy - 24)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + 24)), (int(pcx), int(pcy + 42)), ink, sw)
                    pts_r.append((pcx, pcy - 24))
                    for k in range(n_z):
                        pts_r.append((pcx + (9 if k % 2 == 0 else -9), pcy - 24 + (k + 0.5) * 48 / n_z))
                    pts_r.append((pcx, pcy + 24))
                    cv2.polylines(img, [np.array(pts_r, dtype=np.int32)], False, ink, sw)
                    objs.append({"cid": 0, "xyxy": (pcx - 13, pcy - 28, pcx + 13, pcy + 28),
                                 "kpts": [(pcx, pcy - 26, 2), (pcx, pcy + 26, 2), (0, 0, 0), (0, 0, 0)]})
            occupied.append((pcx - 42, pcy - 42, pcx + 42, pcy + 42))
            break

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if is_gray_view:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


def _draw_specialist_bridge_polar_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled scenes with:
      - 45-deg diamond bridge rectifiers (4 diagonal diodes + exact anode/cathode kpts + 4 corner junctions!)
      - Zener diodes (with bent cathode wings, all 4 rotations)
      - Polcaps with crisp `+` marks (`22: cap_plus`) in all 4 polarity rotations
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024])
    h = rng.choice([768, 896, 1024])
    paper = rng.randint(243, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 28),) * 3
    sw = rng.choice([2, 2, 3, 3])
    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 24.0) -> bool:
        return any(max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1) for ox0, oy0, ox1, oy1 in occupied)

    def _draw_diode_seg(ax: float, ay: float, kx: float, ky: float, is_zener: bool = False) -> None:
        mx, my = 0.5 * (ax + kx), 0.5 * (ay + ky)
        dx, dy = kx - ax, ky - ay
        L = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux
        # Wire leads
        cv2.line(img, (int(round(ax)), int(round(ay))), (int(round(kx)), int(round(ky))), ink, sw)
        half_len = min(14.0, L * 0.22)
        half_w = half_len * rng.uniform(0.80, 1.05)
        # Triangle pointing from anode -> cathode
        p_tip = (mx + ux * half_len, my + uy * half_len)
        p_b1 = (mx - ux * half_len + nx * half_w, my - uy * half_len + ny * half_w)
        p_b2 = (mx - ux * half_len - nx * half_w, my - uy * half_len - ny * half_w)
        tri = np.array([p_tip, p_b1, p_b2], dtype=np.int32)
        if rng.random() < 0.55:
            cv2.fillPoly(img, [tri], ink)
        else:
            cv2.fillPoly(img, [tri], (paper, paper, paper))
            cv2.polylines(img, [tri], True, ink, max(2, sw))
        # Cathode bar
        c1 = (p_tip[0] + nx * half_w, p_tip[1] + ny * half_w)
        c2 = (p_tip[0] - nx * half_w, p_tip[1] - ny * half_w)
        cv2.line(img, (int(round(c1[0])), int(round(c1[1]))), (int(round(c2[0])), int(round(c2[1]))), ink, max(2, sw + 1))
        if is_zener:
            wing = half_w * 0.45
            w1 = (c1[0] + ux * wing, c1[1] + uy * wing)
            w2 = (c2[0] - ux * wing, c2[1] - uy * wing)
            cv2.line(img, (int(round(c1[0])), int(round(c1[1]))), (int(round(w1[0])), int(round(w1[1]))), ink, max(2, sw))
            cv2.line(img, (int(round(c2[0])), int(round(c2[1]))), (int(round(w2[0])), int(round(w2[1]))), ink, max(2, sw))

        # Tight bbox around diode symbol + short pin stubs
        pin_a = (mx - ux * (half_len + 8.0), my - uy * (half_len + 8.0))
        pin_k = (mx + ux * (half_len + 8.0), my + uy * (half_len + 8.0))
        xs = [pin_a[0], pin_k[0], p_b1[0], p_b2[0], c1[0], c2[0]]
        ys = [pin_a[1], pin_k[1], p_b1[1], p_b2[1], c1[1], c2[1]]
        objs.append({
            "cid": CLASS_TO_ID["zener" if is_zener else "diode"],
            "xyxy": (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4),
            "kpts": [(pin_a[0], pin_a[1], 2), (pin_k[0], pin_k[1], 2), (0, 0, 0), (0, 0, 0)],
        })

    # Place 1-2 diamond bridge rectifiers
    for _ in range(rng.randint(1, 2)):
        for _ in range(8):
            bcx, bcy = rng.uniform(190, w - 190), rng.uniform(190, h - 190)
            rad = rng.uniform(75.0, 125.0)
            if _hit(bcx - rad - 30, bcy - rad - 30, bcx + rad + 30, bcy + rad + 30, pad=16):
                continue
            top = (bcx, bcy - rad)
            bot = (bcx, bcy + rad)
            left = (bcx - rad, bcy)
            right = (bcx + rad, bcy)
            # Outgoing AC/DC leads
            cv2.line(img, (int(left[0] - 55), int(left[1])), (int(left[0]), int(left[1])), ink, sw)
            cv2.line(img, (int(right[0]), int(right[1])), (int(right[0] + 55), int(right[1])), ink, sw)
            cv2.line(img, (int(top[0]), int(top[1] - 55)), (int(top[0]), int(top[1])), ink, sw)
            cv2.line(img, (int(bot[0]), int(bot[1])), (int(bot[0]), int(bot[1] + 55)), ink, sw)
            # Bridge polarity orientation (4 variants)
            mode = rng.choice([0, 1, 2, 3])
            if mode == 0:  # + right, - left
                segs = [(left, top), (left, bot), (top, right), (bot, right)]
            elif mode == 1:  # + left, - right
                segs = [(right, top), (right, bot), (top, left), (bot, left)]
            elif mode == 2:  # + top, - bot
                segs = [(bot, left), (bot, right), (left, top), (right, top)]
            else:  # + bot, - top
                segs = [(top, left), (top, right), (left, bot), (right, bot)]
            for pa, pk in segs:
                _draw_diode_seg(pa[0], pa[1], pk[0], pk[1], is_zener=False)
            for jx, jy in (top, bot, left, right):
                cv2.circle(img, (int(round(jx)), int(round(jy))), rng.randint(4, 6), ink, -1)
                objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (jx - 8, jy - 8, jx + 8, jy + 8),
                             "kpts": [(jx, jy, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            occupied.append((bcx - rad - 35, bcy - rad - 35, bcx + rad + 35, bcy + rad + 35))
            break

    # Add 3-5 zeners + 3-5 polcaps with crisp `+` marks
    for _ in range(rng.randint(3, 5)):
        for _ in range(8):
            zcx, zcy = rng.uniform(80, w - 80), rng.uniform(80, h - 80)
            if _hit(zcx - 45, zcy - 45, zcx + 45, zcy + 45, pad=14):
                continue
            ang = rng.choice([0, 90, 180, 270])
            pa = _rot_pt(zcx, zcy, -32, 0, ang)
            pk = _rot_pt(zcx, zcy, +32, 0, ang)
            _draw_diode_seg(pa[0], pa[1], pk[0], pk[1], is_zener=True)
            occupied.append((zcx - 42, zcy - 42, zcx + 42, zcy + 42))
            break

    for _ in range(rng.randint(3, 5)):
        for _ in range(8):
            pcx, pcy = rng.uniform(80, w - 80), rng.uniform(80, h - 80)
            if _hit(pcx - 42, pcy - 42, pcx + 42, pcy + 42, pad=14):
                continue
            horiz = rng.random() < 0.5
            flip = rng.choice([-1, 1])
            if horiz:
                cv2.line(img, (int(pcx - 34), int(pcy)), (int(pcx - 5), int(pcy)), ink, sw)
                cv2.line(img, (int(pcx + 5), int(pcy)), (int(pcx + 34), int(pcy)), ink, sw)
                p_x, n_x = (pcx - 5, pcx + 5) if flip > 0 else (pcx + 5, pcx - 5)
                cv2.rectangle(img, (int(min(p_x, p_x - flip * 8)), int(pcy - 14)), (int(max(p_x, p_x - flip * 8)), int(pcy + 14)), ink, max(2, sw))
                cv2.rectangle(img, (int(min(n_x, n_x + flip * 6)), int(pcy - 14)), (int(max(n_x, n_x + flip * 6)), int(pcy + 14)), ink, -1)
                px_p, py_p = pcx - flip * 16, pcy + rng.choice([-16, 16])
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(2, sw))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(2, sw))
                objs.append({"cid": 2, "xyxy": (pcx - 20, pcy - 18, pcx + 20, pcy + 18),
                             "kpts": [(pcx - flip * 19, pcy, 2), (pcx + flip * 19, pcy, 2), (0, 0, 0), (0, 0, 0)]})
                objs.append({"cid": CAP_PLUS_CLASS_ID, "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                             "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            else:
                cv2.line(img, (int(pcx), int(pcy - 34)), (int(pcx), int(pcy - 5)), ink, sw)
                cv2.line(img, (int(pcx), int(pcy + 5)), (int(pcx), int(pcy + 34)), ink, sw)
                p_y, n_y = (pcy - 5, pcy + 5) if flip > 0 else (pcy + 5, pcy - 5)
                cv2.rectangle(img, (int(pcx - 14), int(min(p_y, p_y - flip * 8))), (int(pcx + 14), int(max(p_y, p_y - flip * 8))), ink, max(2, sw))
                cv2.rectangle(img, (int(pcx - 14), int(min(n_y, n_y + flip * 6))), (int(pcx + 14), int(max(n_y, n_y + flip * 6))), ink, -1)
                px_p, py_p = pcx + rng.choice([-16, 16]), pcy - flip * 16
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(2, sw))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(2, sw))
                objs.append({"cid": 2, "xyxy": (pcx - 18, pcy - 20, pcx + 18, pcy + 20),
                             "kpts": [(pcx, pcy - flip * 19, 2), (pcx, pcy + flip * 19, 2), (0, 0, 0), (0, 0, 0)]})
                objs.append({"cid": CAP_PLUS_CLASS_ID, "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                             "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            occupied.append((pcx - 40, pcy - 40, pcx + 40, pcy + 40))
            break

    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


def _draw_specialist_extport_var_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled scenes covering ALL vintage `ext_port` styles (Pioneer numbered hollow
    circle board posts, Toshiba large antenna/PSU terminal rings & double-ring lugs, Yamaha square
    & round edge strip posts) + `varres` (potentiometers/trimmers with wiper `W`) + `varcap`!
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024])
    h = rng.choice([768, 896, 1024])
    paper = rng.randint(243, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 28),) * 3
    sw = rng.choice([2, 2, 3, 3])
    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 20.0) -> bool:
        return any(max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1) for ox0, oy0, ox1, oy1 in occupied)

    # 1. Draw 1-2 board-edge terminal strips with 4-7 `ext_port` posts
    #    65% border-free (matching Layer 1 `symbol_clean_gray` after dash-dot border erasure!) + 35% with border!
    edge_side = rng.choice(["L", "R", "T", "B"])
    style = rng.choices(["pioneer_strip", "toshiba_lug", "yamaha_edge", "square_pad"], weights=[0.35, 0.30, 0.22, 0.13])[0]
    draw_border = rng.random() < 0.35
    n_ports = rng.randint(4, 7)
    labels_pool = ["1", "2", "3", "4", "8", "14", "15", "19", "20", "25", "26", "35", "38", "300", "75", "G", "AL", "AR", "+B", "IN", "OUT"]

    if edge_side in ("L", "R"):
        bx = rng.randint(70, 220) if edge_side == "L" else w - rng.randint(70, 220)
        dir_in = 1 if edge_side == "L" else -1
        if draw_border:
            for yy in range(30, h - 30, 24):
                cv2.line(img, (bx, yy), (bx, min(h - 30, yy + 14)), ink, max(2, sw))
        ys = np.linspace(110, h - 110, n_ports)
        for idx, py in enumerate(ys):
            r = rng.randint(14, 26) if style == "toshiba_lug" else rng.randint(8, 15)
            wire_len = rng.randint(85, 190)
            wx1 = max(12, min(w - 12, int(bx + dir_in * wire_len)))
            cv2.line(img, (bx, int(py)), (wx1, int(py)), ink, sw)
            if style == "square_pad":
                cv2.rectangle(img, (bx - r, int(py) - r), (bx + r, int(py) + r), (paper, paper, paper), -1)
                cv2.rectangle(img, (bx - r, int(py) - r), (bx + r, int(py) + r), ink, max(2, sw))
            else:
                cv2.circle(img, (bx, int(py)), r, (paper, paper, paper), -1, cv2.LINE_AA)
                cv2.circle(img, (bx, int(py)), r, ink, max(2, sw), cv2.LINE_AA)
                if style == "toshiba_lug" and rng.random() < 0.65:
                    cv2.circle(img, (bx, int(py)), max(4, r // 2), ink, max(1, sw - 1), cv2.LINE_AA)
            if rng.random() < 0.65:
                lbl = labels_pool[(seed + idx) % len(labels_pool)]
                tx = bx - dir_in * (r + 34) if dir_in > 0 else bx + r + 10
                cv2.putText(img, lbl, (max(6, min(w - 50, int(tx))), int(py + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
            # Pin keypoint at hollow center `(bx, py)` matching `external_ports.py`!
            objs.append({
                "cid": EXT_PORT_CLASS_ID,
                "xyxy": (bx - r - 3, py - r - 3, bx + r + 3, py + r + 3),
                "kpts": [(float(bx), float(py), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((min(bx, wx1) - r - 10, py - r - 10, max(bx, wx1) + r + 10, py + r + 10))
    else:
        by = rng.randint(70, 200) if edge_side == "T" else h - rng.randint(70, 200)
        dir_in = 1 if edge_side == "T" else -1
        if draw_border:
            for xx in range(30, w - 30, 24):
                cv2.line(img, (xx, by), (min(w - 30, xx + 14), by), ink, max(2, sw))
        xs = np.linspace(110, w - 110, n_ports)
        for idx, px in enumerate(xs):
            r = rng.randint(14, 24) if style == "toshiba_lug" else rng.randint(8, 16)
            wire_len = rng.randint(80, 170)
            wy1 = max(12, min(h - 12, int(by + dir_in * wire_len)))
            cv2.line(img, (int(px), by), (int(px), wy1), ink, sw)
            cv2.circle(img, (int(px), by), r, (paper, paper, paper), -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), by), r, ink, max(2, sw), cv2.LINE_AA)
            objs.append({
                "cid": EXT_PORT_CLASS_ID,
                "xyxy": (px - r - 3, by - r - 3, px + r + 3, by + r + 3),
                "kpts": [(float(px), float(by), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((px - r - 10, min(by, wy1) - r - 10, px + r + 10, max(by, wy1) + r + 10))

    # 2. Add 2-3 `varres` (potentiometers with wiper arrow) and 1-2 `varcap` (trimmer caps)
    for _ in range(rng.randint(2, 3)):
        for _ in range(10):
            vcx, vcy = rng.uniform(120, w - 120), rng.uniform(120, h - 120)
            if _hit(vcx - 55, vcy - 55, vcx + 55, vcy + 55, pad=16):
                continue
            vert = rng.random() < 0.65
            if vert:
                cv2.line(img, (int(vcx), int(vcy - 48)), (int(vcx), int(vcy - 28)), ink, sw)
                cv2.line(img, (int(vcx), int(vcy + 28)), (int(vcx), int(vcy + 48)), ink, sw)
                pts = [(vcx, vcy - 28)] + [(vcx + (10 if k % 2 == 0 else -10), vcy - 28 + (k + 0.5) * 56 / 6) for k in range(6)] + [(vcx, vcy + 28)]
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, sw)
                wside = rng.choice([-1, 1])
                cv2.arrowedLine(img, (int(vcx + wside * 38), int(vcy)), (int(vcx + wside * 11), int(vcy)), ink, sw, tipLength=0.35)
                objs.append({
                    "cid": CLASS_TO_ID["varres"],
                    "xyxy": (vcx - 36 if wside < 0 else vcx - 14, vcy - 34, vcx + 14 if wside < 0 else vcx + 36, vcy + 34),
                    "kpts": [(vcx, vcy - 32, 2), (vcx, vcy + 32, 2), (vcx + wside * 34, vcy, 2), (0, 0, 0)],
                })
            else:
                cv2.line(img, (int(vcx - 48), int(vcy)), (int(vcx - 28), int(vcy)), ink, sw)
                cv2.line(img, (int(vcx + 28), int(vcy)), (int(vcx + 48), int(vcy)), ink, sw)
                pts = [(vcx - 28, vcy)] + [(vcx - 28 + (k + 0.5) * 56 / 6, vcy + (10 if k % 2 == 0 else -10)) for k in range(6)] + [(vcx + 28, vcy)]
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, sw)
                wside = rng.choice([-1, 1])
                cv2.arrowedLine(img, (int(vcx), int(vcy + wside * 38)), (int(vcx), int(vcy + wside * 11)), ink, sw, tipLength=0.35)
                objs.append({
                    "cid": CLASS_TO_ID["varres"],
                    "xyxy": (vcx - 34, vcy - 36 if wside < 0 else vcy - 14, vcx + 34, vcy + 14 if wside < 0 else vcy + 36),
                    "kpts": [(vcx - 32, vcy, 2), (vcx + 32, vcy, 2), (vcx, vcy + wside * 34, 2), (0, 0, 0)],
                })
            occupied.append((vcx - 50, vcy - 50, vcx + 50, vcy + 50))
            break

    for _ in range(rng.randint(1, 2)):
        for _ in range(10):
            vcx, vcy = rng.uniform(100, w - 100), rng.uniform(100, h - 100)
            if _hit(vcx - 42, vcy - 42, vcx + 42, vcy + 42, pad=16):
                continue
            cv2.line(img, (int(vcx - 32), int(vcy)), (int(vcx - 5), int(vcy)), ink, sw)
            cv2.line(img, (int(vcx + 5), int(vcy)), (int(vcx + 32), int(vcy)), ink, sw)
            cv2.line(img, (int(vcx - 5), int(vcy - 16)), (int(vcx - 5), int(vcy + 16)), ink, sw + 1)
            cv2.line(img, (int(vcx + 5), int(vcy - 16)), (int(vcx + 5), int(vcy + 16)), ink, sw + 1)
            cv2.arrowedLine(img, (int(vcx - 20), int(vcy + 20)), (int(vcx + 22), int(vcy - 22)), ink, max(2, sw), tipLength=0.25)
            objs.append({
                "cid": CLASS_TO_ID["varcap"],
                "xyxy": (vcx - 24, vcy - 24, vcx + 24, vcy + 24),
                "kpts": [(vcx - 22, vcy, 2), (vcx + 22, vcy, 2), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((vcx - 40, vcy - 40, vcx + 40, vcy + 40))
            break

    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


def _draw_erased_badge_and_hard_neg_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic hard-negative tiles (ZERO false component labels!):
      - Erased circular pin badges (hollow circles with residual dust/erased-digit artifacts on wires -> MUST NOT fire npn/pnp/voltage!)
      - Rotary wafer switches (`S1 3/6-R`) with circular ring of numbered terminals
      - Enclosed pilot lamps (`PL1..PL4`) & dashed mechanical coupling frames
      - Wire crossing grids (ONLY labeled with exact `junction` / `crossing`)
    """
    rng = random.Random(seed)
    w, h = 768, 768
    paper = rng.randint(244, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 28),) * 3
    sw = rng.choice([2, 3])
    objs: List[Dict[str, Any]] = []

    mode = rng.choices(
        ["erased_badges", "rotary_switch", "rect_switch_contacts", "pilot_lamps", "ac_outlet", "pkg_3d", "dot_grid"],
        weights=[0.20, 0.12, 0.14, 0.10, 0.16, 0.20, 0.08],
    )[0]
    if mode == "ac_outlet":
        # AC convenience outlet (J901) OR 2-prong AC 120V 60Hz power plug (MUST NOT fire crystal FP!)
        if rng.random() < 0.45:
            cx = rng.randint(240, w - 240)
            cy = rng.randint(260, h - 220)
            pw, ph = rng.randint(150, 240), rng.randint(110, 175)
            x0, y0, x1, y1 = cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2
            chamfer = rng.randint(16, 28)
            poly = np.array([
                [x0 + chamfer, y0], [x1 - chamfer, y0], [x1, y0 + chamfer],
                [x1, y1], [x0, y1], [x0, y0 + chamfer],
            ], dtype=np.int32)
            # Two parallel vertical cord wires entering top + two short prongs exiting bottom
            wx_l, wx_r = cx - pw // 4, cx + pw // 4
            cv2.line(img, (wx_l, 20), (wx_l, y0), ink, sw + 1)
            cv2.line(img, (wx_r, 20), (wx_r, y0), ink, sw + 1)
            cv2.line(img, (wx_l, y1), (wx_l, min(h - 40, y1 + rng.randint(55, 90))), ink, sw + 1)
            cv2.line(img, (wx_r, y1), (wx_r, min(h - 40, y1 + rng.randint(55, 90))), ink, sw + 1)
            cv2.fillPoly(img, [poly], (paper, paper, paper))
            cv2.polylines(img, [poly], True, ink, max(3, sw + 1))
            cv2.putText(img, rng.choice(["AC 120V", "AC120V", "120V 60Hz", "60Hz"]), (x0 - 15, min(h - 20, y1 + 115)), cv2.FONT_HERSHEY_SIMPLEX, 0.95, ink, sw, cv2.LINE_AA)
        else:
            for _ in range(rng.randint(1, 2)):
                cx = rng.randint(220, w - 220)
                cy = rng.randint(180, h - 180)
                bw_o = rng.randint(190, 340)
                bh_o = rng.randint(110, 195)
                x0, y0, x1, y1 = cx - bw_o // 2, cy - bh_o // 2, cx + bw_o // 2, cy + bh_o // 2
                lx, rx = max(35, x0 - rng.randint(55, 110)), min(w - 35, x1 + rng.randint(55, 110))
                cv2.line(img, (lx, 20), (lx, h - 20), ink, sw)
                cv2.line(img, (rx, 20), (rx, h - 20), ink, sw)
                cv2.circle(img, (lx, cy), rng.randint(5, 8), ink, -1)
                cv2.circle(img, (rx, cy), rng.randint(5, 8), ink, -1)
                objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (lx - 9, cy - 9, lx + 9, cy + 9), "kpts": [(float(lx), float(cy), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
                objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (rx - 9, cy - 9, rx + 9, cy + 9), "kpts": [(float(rx), float(cy), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
                cv2.rectangle(img, (x0, y0), (x1, y1), (paper, paper, paper), -1)
                cv2.rectangle(img, (x0, y0), (x1, y1), ink, max(3, sw + 1))
                slot_w = rng.randint(18, 32)
                slot_h = int(bh_o * rng.uniform(0.50, 0.66))
                sx_l = x0 + int(bw_o * rng.uniform(0.18, 0.28))
                sx_r = x1 - int(bw_o * rng.uniform(0.18, 0.28))
                cv2.rectangle(img, (sx_l - slot_w // 2, cy - slot_h // 2), (sx_l + slot_w // 2, cy + slot_h // 2), ink, max(2, sw))
                cv2.rectangle(img, (sx_r - slot_w // 2, cy - slot_h // 2), (sx_r + slot_w // 2, cy + slot_h // 2), ink, max(2, sw))
                cv2.line(img, (lx, cy), (sx_l - slot_w // 2, cy), ink, sw)
                cv2.line(img, (sx_r + slot_w // 2, cy), (rx, cy), ink, sw)
                cv2.putText(img, rng.choice(["J901", "J902", "AC OUTLET", "UNSWITCHED", "SWITCHED"]), (cx - 60, max(35, y0 - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, sw, cv2.LINE_AA)
    elif mode == "pkg_3d":
        # Left-column 3D IC/transistor package mechanical drawings (MUST NOT fire opamp/ic/npn FPs!)
        for row in range(2):
            px0 = rng.randint(90, 210)
            py0 = 90 + row * 330
            pw, ph = rng.randint(260, 420), rng.randint(110, 175)
            # Isometric 3D DIP / SIP / TO-220 mechanical package silhouette
            dx3, dy3 = rng.randint(25, 45), rng.randint(18, 32)
            cv2.rectangle(img, (px0, py0 + dy3), (px0 + pw, py0 + dy3 + ph), ink, max(2, sw))
            top_pts = np.array([[px0, py0 + dy3], [px0 + dx3, py0], [px0 + pw + dx3, py0], [px0 + pw, py0 + dy3]], dtype=np.int32)
            side_pts = np.array([[px0 + pw, py0 + dy3], [px0 + pw + dx3, py0], [px0 + pw + dx3, py0 + ph], [px0 + pw, py0 + dy3 + ph]], dtype=np.int32)
            cv2.polylines(img, [top_pts], True, ink, max(2, sw))
            cv2.polylines(img, [side_pts], True, ink, max(2, sw))
            n_legs = rng.randint(6, 10)
            for lk in range(n_legs):
                lx = px0 + int((lk + 0.5) * pw / n_legs)
                cv2.rectangle(img, (lx - 4, py0 + dy3 + ph), (lx + 4, py0 + dy3 + ph + rng.randint(35, 65)), ink, max(1, sw - 1))
            cv2.putText(img, rng.choice(["RC4558P", "HA11211", "uPC1161C", "STK-463", "2SC535"]), (px0 + 30, py0 + dy3 + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, sw, cv2.LINE_AA)
    elif mode == "rect_switch_contacts":
        # Yamaha CR-620 style rectangular rotary/slide switch contact decks (MUST NOT fire crystal/ic FPs!)
        for row in range(rng.randint(2, 4)):
            ry = 110 + row * 165
            x_start = rng.randint(80, 150)
            n_cols = rng.randint(4, 7)
            step_x = rng.randint(72, 96)
            _draw_dashed_rect(img, x_start - 35, ry - 48, x_start + n_cols * step_x, ry + 48, ink, max(2, sw - 1))
            for k in range(n_cols):
                cx = x_start + k * step_x
                bw_c, bh_c = rng.randint(26, 46), rng.randint(18, 32)
                cv2.rectangle(img, (cx - bw_c // 2, ry - bh_c // 2), (cx + bw_c // 2, ry + bh_c // 2), ink, max(2, sw))
                cv2.line(img, (cx, ry - bh_c // 2 - 22), (cx, ry - bh_c // 2), ink, sw)
                cv2.line(img, (cx, ry + bh_c // 2), (cx, ry + bh_c // 2 + 22), ink, sw)
                if k % 2 == 0:
                    cv2.circle(img, (cx, ry - bh_c // 2 - 22), 4, ink, sw)
            cv2.putText(img, rng.choice(["S1-1", "S2a", "S3-2", "SELECTOR", "REC OUT"]), (x_start - 25, ry - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)
    elif mode == "erased_badges":
        # Empty / partially erased circles sitting on horizontal/vertical wire grids (retires _is_empty_or_erased_bjt_fp!)
        for _ in range(rng.randint(6, 12)):
            cx = rng.randint(90, w - 90)
            cy = rng.randint(90, h - 90)
            r = rng.randint(16, 28)
            # 1-3 wires touching circle (like erased pin badge or empty transistor-sized callout circle!)
            for ang in rng.sample([0, 90, 180, 270], k=rng.randint(1, 3)):
                ex, ey = _rot_pt(cx, cy, r + rng.randint(35, 95), 0, ang)
                cv2.line(img, (cx, cy), (int(max(5, min(w - 5, ex))), int(max(5, min(h - 5, ey)))), ink, sw)
            cv2.circle(img, (cx, cy), r, (paper, paper, paper), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, ink, max(2, sw), cv2.LINE_AA)
            # Residual text-erasure speckle inside circle (mimics Layer 2 erasing pin number or letter!)
            if rng.random() < 0.65:
                for _ in range(rng.randint(1, 4)):
                    sx = cx + rng.randint(-r // 2, r // 2)
                    sy = cy + rng.randint(-r // 2, r // 2)
                    cv2.circle(img, (sx, sy), rng.randint(1, 2), ink, -1)
    elif mode == "rotary_switch":
        cx, cy = rng.randint(260, w - 260), rng.randint(260, h - 260)
        R = rng.randint(105, 155)
        n_pos = rng.choice([8, 10, 12])
        br = rng.randint(13, 20)
        for k in range(n_pos):
            ang = 2.0 * math.pi * k / n_pos
            px, py = int(round(cx + R * math.cos(ang))), int(round(cy + R * math.sin(ang)))
            cv2.circle(img, (px, py), br, ink, sw)
            cv2.putText(img, str(k + 1), (px - 7, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, max(1, sw - 1), cv2.LINE_AA)
        cv2.circle(img, (cx, cy), R // 3, ink, sw + 1)
        cv2.putText(img, rng.choice(["S1 3/6-R", "S2 FUNCTION", "S4 MODE"]), (cx - 60, cy - R - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, ink, sw, cv2.LINE_AA)
    elif mode == "pilot_lamps":
        for k in range(rng.randint(3, 5)):
            lx, ly = 130 + k * 140, rng.randint(240, 520)
            r = rng.randint(22, 30)
            cv2.circle(img, (lx, ly), r, ink, sw)
            cv2.line(img, (lx - r, ly), (lx + r, ly), ink, sw)
            cv2.ellipse(img, (lx, ly), (r // 2, r // 2), 0, 180, 360, ink, sw)
            cv2.line(img, (lx, ly - r - 60), (lx, ly - r), ink, sw)
            cv2.line(img, (lx, ly + r), (lx, ly + r + 60), ink, sw)
            cv2.putText(img, f"PL{k + 1}", (lx - 18, ly - r - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)
        _draw_dashed_rect(img, 70, 160, w - 70, h - 160, ink, max(2, sw - 1))
    else:
        xs = [120 + i * 110 for i in range(5)]
        ys = [120 + i * 110 for i in range(5)]
        for x in xs:
            cv2.line(img, (x, 50), (x, h - 50), ink, sw)
        for y in ys:
            cv2.line(img, (50, y), (w - 50, y), ink, sw)
        for x in xs:
            for y in ys:
                if rng.random() < 0.50:
                    cv2.circle(img, (x, y), rng.randint(4, 7), ink, -1)
                    objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (x - 8, y - 8, x + 8, y + 8), "kpts": [(float(x), float(y), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
                else:
                    objs.append({"cid": CROSSING_CLASS_ID, "xyxy": (x - 9, y - 9, x + 9, y + 9), "kpts": [(float(x), float(y), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})

    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


def _draw_specialist_circled_ic_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled 26-class vintage Toshiba/Pioneer/Yamaha scenes with:
      - 55% Pink-halftone OR gray-cleaned Rectangular DIP `ic`s (`Q103 HA11211`, `Q201 uPC1161`,
        `LA1201`, `TA7136`) with 10-18 circled-badge `ic_pin`s on 2-4 sides!
      - 45% Pink-halftone OR gray-cleaned Triangular `opamp`s (`RC4558P-L`, `STK-463`, `TH-9014P`)
        pointing Right/Left with 5-10 circled-badge `ic_pin`s on base + sloped diagonals + apex!
      - Exact circled-badge `ic_pin` geometry: `pin` at hollow circle center, `exit` at outer rim wire,
        `bbox` enclosing the full circular badge + exit wire (matches `ic_pin_extractor._detect_nn_pin_circular_badge`).
      - Red DC voltage callout boxes (`[1.9V]`, `[5.6V]`, `[12V]`) + arrows + surrounding labeled
        `ind` (RF/IF coils!), `cap`, `polcap`+`cap_plus`, `res`, `diode`, `gnd`, `junction`.
    """
    rng = random.Random(seed)
    w = rng.choice([1024, 1152, 1280])
    h = rng.choice([960, 1024, 1152])
    is_gray_view = rng.random() < 0.38
    paper = rng.randint(242, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 28)
    ink = (ink_v, ink_v, ink_v)
    red_col = (ink_v + 60, ink_v + 60, ink_v + 60) if is_gray_view else (45, 35, 215)
    sw = rng.choice([2, 3, 3, 4])

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 22.0) -> bool:
        for ox0, oy0, ox1, oy1 in occupied:
            if max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1):
                return True
        return False

    def _draw_red_callout(tx: float, ty: float, dx_out: float, dy_out: float) -> None:
        if rng.random() > 0.55:
            return
        vstr = rng.choice(["1.9V", "5.6V", "12V", "3V", "0.6V", "14.5V", "-14V", "0.03V"])
        bx = int(max(12, min(w - 92, tx + dx_out * rng.uniform(55, 95) - 36)))
        by = int(max(12, min(h - 46, ty + dy_out * rng.uniform(55, 95) - 18)))
        cv2.rectangle(img, (bx, by), (bx + 76, by + 34), (paper, paper, paper), -1)
        cv2.rectangle(img, (bx, by), (bx + 76, by + 34), red_col, max(1, sw - 1))
        cv2.putText(img, vstr, (bx + 6, by + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, red_col, max(1, sw - 1), cv2.LINE_AA)
        cv2.arrowedLine(img, (bx + 38, by + 17), (int(tx), int(ty)), red_col, max(1, sw - 1), tipLength=0.18)

    def _draw_circled_badge(bcx: float, bcy: float, br: float, ex_dx: float, ex_dy: float, pin_num: int) -> None:
        ex = max(2.0, min(float(w - 2), bcx + ex_dx * (br + 2.0)))
        ey = max(2.0, min(float(h - 2), bcy + ex_dy * (br + 2.0)))
        wlen = rng.uniform(48.0, 115.0)
        wx = max(8.0, min(float(w - 8), ex + ex_dx * wlen))
        wy = max(8.0, min(float(h - 8), ey + ex_dy * wlen))
        # Optional stipple signal bus along exiting wire
        if rng.random() < 0.25:
            _draw_halftone_strip(
                img,
                int(min(ex, wx) - 7),
                int(min(ey, wy) - 7),
                int(max(ex, wx) + 7),
                int(max(ey, wy) + 7),
                rng,
                tint="gray" if is_gray_view else "pink",
            )
        cv2.line(img, (int(round(bcx)), int(round(bcy))), (int(round(wx)), int(round(wy))), ink, sw)
        cv2.circle(img, (int(round(bcx)), int(round(bcy))), int(round(br)), (paper, paper, paper), -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(bcx)), int(round(bcy))), int(round(br)), ink, max(2, sw), cv2.LINE_AA)
        # In raw view draw pin digit inside badge; in gray/no_text view leave ~65% erased!
        if (not is_gray_view) or rng.random() < 0.35:
            pstr = str(pin_num)
            fscale = max(0.45, br / 38.0)
            (tw, th), _ = cv2.getTextSize(pstr, cv2.FONT_HERSHEY_SIMPLEX, fscale, max(1, sw - 1))
            cv2.putText(
                img,
                pstr,
                (int(round(bcx - tw * 0.5)), int(round(bcy + th * 0.5))),
                cv2.FONT_HERSHEY_SIMPLEX,
                fscale,
                ink,
                max(1, sw - 1),
                cv2.LINE_AA,
            )
        _draw_red_callout(ex + ex_dx * 22.0, ey + ex_dy * 22.0, ex_dx, ex_dy)
        rad_pad = max(br * 1.15, br + 6.0)
        objs.append({
            "cid": IC_PIN_CLASS_ID,
            "xyxy": (
                max(0.0, min(bcx - rad_pad, ex - 4.0)),
                max(0.0, min(bcy - rad_pad, ey - 4.0)),
                min(float(w), max(bcx + rad_pad, ex + 4.0)),
                min(float(h), max(bcy + rad_pad, ey + 4.0)),
            ),
            "kpts": [(bcx, bcy, 2), (ex, ey, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })

    is_rect_ic = rng.random() < 0.58
    if is_rect_ic:
        # Include wide full-span DIPs (60-82% of tile width, matching Toshiba Q103 1244px & Q201 1034px in 1360px tiles!)
        if rng.random() < 0.55:
            bw = rng.randint(int(0.62 * w), int(0.82 * w))
            bh = rng.randint(int(0.36 * h), int(0.52 * h))
        else:
            bw = rng.randint(440, min(780, w - 260))
            bh = rng.randint(250, min(460, h - 260))
        mx = max(75, (w - bw) // 2)
        my = max(90, (h - bh) // 2)
        x0 = rng.randint(max(60, mx - 60), max(65, w - bw - 60))
        y0 = rng.randint(max(70, my - 60), max(75, h - bh - 70))
        x1, y1 = x0 + bw, y0 + bh
        br = rng.uniform(max(18.0, 0.036 * bw), min(44.0, 0.062 * bw))
        # Pink or gray halftone interior fill (exact Toshiba HA11211 / uPC1161 aesthetic!)
        if rng.random() < 0.82:
            _draw_halftone_strip(img, x0 + 3, y0 + 3, x1 - 3, y1 - 3, rng, tint="gray" if is_gray_view else "pink")
        cv2.rectangle(img, (x0, y0), (x1, y1), ink, max(3, sw + 1))

        # Place circled badges along top, bottom, and optionally left & right sides (10-18 pins!)
        n_top = rng.randint(4, 7)
        n_bot = rng.randint(4, 7)
        pin_idx = 1
        for px in np.linspace(x0 + br * 1.6, x1 - br * 1.6, n_top):
            _draw_circled_badge(float(px), float(y0), br, 0.0, -1.0, pin_idx)
            pin_idx += 1
        for px in np.linspace(x0 + br * 1.6, x1 - br * 1.6, n_bot):
            _draw_circled_badge(float(px), float(y1), br, 0.0, 1.0, pin_idx)
            pin_idx += 1
        if rng.random() < 0.75:
            n_side = rng.randint(2, 3)
            for py in np.linspace(y0 + br * 2.9, y1 - br * 2.9, n_side):
                _draw_circled_badge(float(x0), float(py), br, -1.0, 0.0, pin_idx)
                pin_idx += 1
                _draw_circled_badge(float(x1), float(py), br, 1.0, 0.0, pin_idx)
                pin_idx += 1

        if (not is_gray_view) or rng.random() < 0.30:
            lbl = rng.choice(["Q103  HA11211", "Q201  uPC1161", "IC101  LA1201", "Q302  TA7136", "IC201  HA1137"])
            cv2.putText(img, lbl, (x0 + bw // 5, y0 + bh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.95, 1.35), ink, max(2, sw), cv2.LINE_AA)

        ix0, iy0 = max(0.0, x0 - br), max(0.0, y0 - br)
        ix1, iy1 = min(float(w), x1 + br), min(float(h), y1 + br)
        ibw = ix1 - ix0
        objs.append({
            "cid": CLASS_TO_ID["ic"],
            "xyxy": (ix0, iy0, ix1, iy1),
            "kpts": [
                (ix0 + 0.12 * ibw, iy0, 2),
                (ix1 - 0.12 * ibw, iy0, 2),
                (ix1 - 0.12 * ibw, iy1, 2),
                (ix0 + 0.12 * ibw, iy1, 2),
            ],
        })
        occupied.append((ix0 - 80, iy0 - 80, ix1 + 80, iy1 + 80))
    else:
        # Giant Toshiba/Pioneer triangular op-amp with circled badges on base + sloped edges + apex!
        bw = rng.randint(380, min(620, w - 280))
        bh = rng.randint(280, min(430, h - 280))
        x0 = rng.randint(130, max(135, w - bw - 130))
        y0 = rng.randint(130, max(135, h - bh - 130))
        x1, y1 = x0 + bw, y0 + bh
        ymid = 0.5 * (y0 + y1)
        point_right = rng.random() < 0.72
        if point_right:
            va, vb, vapex = (float(x0), float(y0)), (float(x0), float(y1)), (float(x1), float(ymid))
            base_dir = (-1.0, 0.0)
        else:
            va, vb, vapex = (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(ymid))
            base_dir = (1.0, 0.0)
        br = rng.uniform(max(18.0, 0.048 * bw), min(46.0, 0.082 * bw))
        tri_pts = np.array([va, vb, vapex], dtype=np.int32)
        if rng.random() < 0.85:
            # Fill halftone strictly inside triangle mask!
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [tri_pts], 255)
            tmp = img.copy()
            _draw_halftone_strip(tmp, x0, y0, x1, y1, rng, tint="gray" if is_gray_view else "pink")
            img[mask > 0] = tmp[mask > 0]
        cv2.polylines(img, [tri_pts], True, ink, max(3, sw + 1))

        # Base 2 inputs (exact in_pos, in_neg!)
        p_in1 = (va[0], y0 + 0.25 * bh)
        p_in2 = (va[0], y0 + 0.75 * bh)
        _draw_circled_badge(p_in1[0], p_in1[1], br, base_dir[0], 0.0, 5)
        _draw_circled_badge(p_in2[0], p_in2[1], br, base_dir[0], 0.0, 3)

        # Sloped top & bottom edges (2-3 circled badges each, sitting ON the hypotenuse!)
        n_slope = rng.choice([2, 3, 3])
        pin_nums_t = [8, 6, 7]
        pin_nums_b = [4, 2, 1]
        for k in range(n_slope):
            frac = (k + 0.5) / (n_slope + 0.35)
            tx = va[0] + frac * (vapex[0] - va[0])
            ty = va[1] + frac * (vapex[1] - va[1])
            _draw_circled_badge(tx, ty, br, 0.0, -1.0, pin_nums_t[k % 3])
            bx_p = vb[0] + frac * (vapex[0] - vb[0])
            by_p = vb[1] + frac * (vapex[1] - vb[1])
            _draw_circled_badge(bx_p, by_p, br, 0.0, 1.0, pin_nums_b[k % 3])

        # Optional apex output badge (e.g. STK-463 / 7-pin opamp)
        if rng.random() < 0.40:
            _draw_circled_badge(vapex[0], vapex[1], br, -base_dir[0], 0.0, 9)

        if (not is_gray_view) or rng.random() < 0.30:
            lbl = rng.choice(["Q401", "Q301", "RC4558P-L", "Q501-1", "STK-463", "TA7136P"])
            cx_t = int(x0 + (0.22 if point_right else 0.38) * bw)
            cv2.putText(img, lbl, (cx_t, int(ymid + 10)), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.85, 1.20), ink, max(2, sw), cv2.LINE_AA)

        ox0 = max(0.0, x0 - (br if point_right else 4.0))
        ox1 = min(float(w), x1 + (4.0 if point_right else br))
        oy0 = max(0.0, y0 - 0.35 * br)
        oy1 = min(float(h), y1 + 0.35 * br)
        objs.append({
            "cid": CLASS_TO_ID["opamp"],
            "xyxy": (ox0, oy0, ox1, oy1),
            "kpts": [
                (p_in1[0] + base_dir[0] * br, p_in1[1], 2),
                (p_in2[0] + base_dir[0] * br, p_in2[1], 2),
                (vapex[0], vapex[1], 2),
                (0.0, 0.0, 0),
            ],
        })
        occupied.append((ox0 - 75, oy0 - 75, ox1 + 75, oy1 + 75))

    # Add 1-3 realistic RF/IF inductors (`ind`, class 3) + 2-4 contrast passives (`res`, `cap`, `polcap`+`cap_plus`) in margins!
    for _ in range(rng.randint(2, 3)):
        for _ in range(14):
            vert = rng.random() < 0.55
            n_loops = rng.choice([3, 4, 5])
            loop_d = rng.uniform(16.0, 26.0)
            span = n_loops * loop_d
            bw_i = (loop_d * 1.1) if vert else span
            bh_i = span if vert else (loop_d * 1.1)
            icx = rng.uniform(70, w - 70)
            icy = rng.uniform(70, h - 70)
            if _hit(icx - bw_i * 0.7 - 20, icy - bh_i * 0.7 - 20, icx + bw_i * 0.7 + 20, icy + bh_i * 0.7 + 20, pad=14):
                continue
            if vert:
                y_start = icy - 0.5 * span
                cv2.line(img, (int(icx), int(max(4, y_start - 28))), (int(icx), int(y_start)), ink, sw)
                cv2.line(img, (int(icx), int(y_start + span)), (int(icx), int(min(h - 4, y_start + span + 28))), ink, sw)
                side = rng.choice([-1, 1])
                for k in range(n_loops):
                    ly = y_start + (k + 0.5) * loop_d
                    if side > 0:
                        cv2.ellipse(img, (int(icx), int(ly)), (int(loop_d * 0.62), int(loop_d * 0.52)), 0, -90, 90, ink, sw)
                    else:
                        cv2.ellipse(img, (int(icx), int(ly)), (int(loop_d * 0.62), int(loop_d * 0.52)), 0, 90, 270, ink, sw)
                if rng.random() < 0.45:
                    # Optional ferrite core line
                    cx_bar = int(icx - side * (loop_d * 0.35 + 4))
                    cv2.line(img, (cx_bar, int(y_start)), (cx_bar, int(y_start + span)), ink, max(2, sw))
                ix0, iy0 = icx - loop_d * 0.75, y_start - 6
                ix1, iy1 = icx + loop_d * 0.75, y_start + span + 6
                # Enforce canonical right-hand rule `b = (d_y, -d_x)`:
                #   side > 0 -> bulge RIGHT (+x) -> R0:   p0 top,    p1 bottom
                #   side < 0 -> bulge LEFT  (-x) -> R180: p0 bottom, p1 top
                if side > 0:
                    kpts_i = [(icx, y_start - 4, 2), (icx, y_start + span + 4, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
                else:
                    kpts_i = [(icx, y_start + span + 4, 2), (icx, y_start - 4, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
            else:
                x_start = icx - 0.5 * span
                cv2.line(img, (int(max(4, x_start - 28)), int(icy)), (int(x_start), int(icy)), ink, sw)
                cv2.line(img, (int(x_start + span), int(icy)), (int(min(w - 4, x_start + span + 28)), int(icy)), ink, sw)
                side = rng.choice([-1, 1])
                for k in range(n_loops):
                    lx = x_start + (k + 0.5) * loop_d
                    if side < 0:
                        cv2.ellipse(img, (int(lx), int(icy)), (int(loop_d * 0.52), int(loop_d * 0.62)), 0, 180, 360, ink, sw)
                    else:
                        cv2.ellipse(img, (int(lx), int(icy)), (int(loop_d * 0.52), int(loop_d * 0.62)), 0, 0, 180, ink, sw)
                if rng.random() < 0.45:
                    cy_bar = int(icy - side * (loop_d * 0.35 + 4))
                    cv2.line(img, (int(x_start), cy_bar), (int(x_start + span), cy_bar), ink, max(2, sw))
                ix0, iy0 = x_start - 6, icy - loop_d * 0.75
                ix1, iy1 = x_start + span + 6, icy + loop_d * 0.75
                # Enforce canonical right-hand rule `b = (d_y, -d_x)`:
                #   side < 0 -> bulge UP   (-y) -> R270: p0 left,  p1 right
                #   side > 0 -> bulge DOWN (+y) -> R90:  p0 right, p1 left
                if side < 0:
                    kpts_i = [(x_start - 4, icy, 2), (x_start + span + 4, icy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
                else:
                    kpts_i = [(x_start + span + 4, icy, 2), (x_start - 4, icy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
            objs.append({"cid": CLASS_TO_ID["ind"], "xyxy": (ix0, iy0, ix1, iy1), "kpts": kpts_i})
            occupied.append((ix0 - 16, iy0 - 16, ix1 + 16, iy1 + 16))
            break

    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.0), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


def _worker_specialist(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, kind, img_out, lbl_out = task
    if kind == "crystal":
        img, lines, cids = _draw_specialist_crystal_scene(seed)
    elif kind == "bridge_polar":
        img, lines, cids = _draw_specialist_bridge_polar_scene(seed)
    elif kind == "extport_var":
        img, lines, cids = _draw_specialist_extport_var_scene(seed)
    elif kind == "circled_ic":
        img, lines, cids = _draw_specialist_circled_ic_scene(seed)
    else:
        img, lines, cids = _draw_erased_badge_and_hard_neg_scene(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _worker_patched_synth(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    """
    Generate a clean 26-class `synth_dataset.py` scene with ZERO unlabeled-class poisoning:
      - Intercepts `LocalDraw.plus_sign` so EVERY drawn `+` sign emits an exact `22: cap_plus`!
      - Disables unlabeled border terminal pads in `draw_pcb_border_and_distractors`!
    """
    seed, img_out, lbl_out, archetype = task
    import training.synth_dataset as sd

    captured_plus: List[Tuple[float, float]] = []
    orig_plus = sd.LocalDraw.plus_sign
    orig_border = sd.draw_pcb_border_and_distractors

    def _wrapped_plus(self, lx: float, ly: float, arm: float = 4.5, thickness: int = 2):
        px, py = self.pt(lx, ly)
        captured_plus.append((px, py))
        return orig_plus(self, lx, ly, arm=arm, thickness=thickness)

    def _noop_border(*args, **kwargs):
        return []

    sd.LocalDraw.plus_sign = _wrapped_plus
    sd.draw_pcb_border_and_distractors = _noop_border
    try:
        img, anns = sd.generate_scene(seed, archetype=archetype)
    finally:
        sd.LocalDraw.plus_sign = orig_plus
        sd.draw_pcb_border_and_distractors = orig_border

    H, W = img.shape[:2]
    anns = [a for a in anns if a.class_id != 4]
    lines = sd.format_yolo_pose_lines(anns, W, H)
    cids = [a.class_id for a in anns]
    for px, py in captured_plus:
        if 4.0 <= px <= W - 4.0 and 4.0 <= py <= H - 4.0:
            lines.append(_format_yolo_line(CAP_PLUS_CLASS_ID, px, py, 16.0, 16.0, W, H, [(px, py, 2)]))
            cids.append(CAP_PLUS_CLASS_ID)

    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _worker_coil_specialist(task: Tuple[int, str, str, Optional[str]]) -> Tuple[str, List[int]]:
    """Generate one coil-specialist synthetic scene (2/3/4-pin windings, all 4 rotations,
    2W/3W iron/ferrite/slug/air transformers, ZERO class 4 `transformer`)."""
    seed, img_out, lbl_out, archetype = task
    import training.synth_dataset as sd

    img, anns = sd.generate_coil_specialist_sample(seed, archetype=archetype, apply_augmentations=True)
    anns = [a for a in anns if a.class_id != 4]
    H, W = img.shape[:2]
    lines = sd.format_yolo_pose_lines(anns, W, H)
    cids = [a.class_id for a in anns]
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _draw_specialist_long_tapped_coil_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic 1024x1024 vintage Pioneer/Yamaha/Toshiba long multi-tap power & IF
    transformer scenes matching real 140-440px winding lengths (`26-48px` width, 6-14 loops,
    all 4 canonical right-hand-rule rotations R0/R90/R180/R270):
      - Teaches crisp `tap1`/`tap2` visibility separation on tall/wide 3-pin (1 tap, tap2=0)
        and 4-pin (2 well-separated taps) power/IF transformer windings.
      - Includes realistic iron double-bar, ferrite dashed, and air cores, perpendicular
        spine-exit tap wires, nearby text/wire distractors, and labeled contrast passives.
      - Strictly ZERO class 4 (`transformer`) boxes and ZERO unlabeled `cap_plus` marks.
    """
    import training.synth_dataset as sd

    rng = random.Random(seed)
    W = rng.choice([960, 1024, 1120])
    H = rng.choice([960, 1024, 1120])
    is_gray = rng.random() < 0.45
    paper = rng.randint(243, 255)
    if (not is_gray) and rng.random() < 0.35:
        img = np.full((H, W, 3), (paper - rng.randint(4, 10), paper - rng.randint(1, 4), paper), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 28)
    ink = (ink_v, ink_v, ink_v)
    # 45% crisp thin-stroke 1px manuals (matching Yamaha CR-600 / fine vintage prints), 35% 2px, 20% 3px
    sw = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20])[0]
    is_thin_scan = (sw == 1)

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 20.0) -> bool:
        return any(max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1) for ox0, oy0, ox1, oy1 in occupied)

    def _render_custom_long_winding(
        cx: float,
        cy: float,
        rot_deg: int,
        L: float,
        n_loops: int,
        amp: float,
        n_taps: int,
        coil_style: str,
        lead_style: str,
        *,
        end_clustered_4p: bool = False,
    ) -> Optional[Tuple[float, float, float, float]]:
        ld = sd.LocalDraw(img, cx, cy, rot_deg=rot_deg, ink=ink)
        if n_taps == 1:
            tsides = [-1.0 if rng.random() < 0.85 else 1.0]
        elif n_taps == 2:
            tsides = [-1.0, -1.0] if rng.random() < 0.90 else [-1.0, 1.0]
        else:
            tsides = []
        side_stub = rng.uniform(7.0, 13.0) if not is_thin_scan else rng.uniform(6.0, 10.0)

        # Support BOTH wide-spaced 4-pin taps AND end-clustered multi-voltage primary taps (e.g. t=0.62, 0.82)
        if n_taps == 2 and end_clustered_4p and n_loops >= 6:
            orig_choose = sd._choose_tap_cusps
            def _clustered_choose(nl: int, nt: int, r_: random.Random, *, prefer_center: bool = True):
                if nt == 2 and nl >= 6:
                    if r_.random() < 0.5:
                        # Clustered toward p1 end (like 100V/110V/120V/220V primary taps)
                        k2 = r_.randint(max(3, int(round(0.74 * nl))), nl - 1)
                        k1 = max(2, k2 - r_.choice([1, 2]))
                    else:
                        # Clustered toward p0 end
                        k1 = r_.randint(1, max(2, int(round(0.26 * nl))))
                        k2 = min(nl - 1, k1 + r_.choice([1, 2]))
                    return [k1, k2] if k1 < k2 else [1, nl - 1]
                return orig_choose(nl, nt, r_, prefer_center=prefer_center)
            sd._choose_tap_cusps = _clustered_choose
            try:
                sym = sd._render_single_winding_on_ld(
                    ld, x_spine=0.0, y_center=0.0, L=L, n_loops=n_loops, amp=amp,
                    coil_style=coil_style, lead_style=lead_style, n_taps=n_taps,
                    tap_sides=tsides, stroke=sw, rng=rng, stub=rng.uniform(5.0, 9.0), side_stub=side_stub,
                )
            finally:
                sd._choose_tap_cusps = orig_choose
        else:
            sym = sd._render_single_winding_on_ld(
                ld, x_spine=0.0, y_center=0.0, L=L, n_loops=n_loops, amp=amp,
                coil_style=coil_style, lead_style=lead_style, n_taps=n_taps,
                tap_sides=tsides, stroke=sw, rng=rng, stub=rng.uniform(5.0, 9.0), side_stub=side_stub,
            )

        # Extend clean external lead wires from every pin so taps look identical to real schematic connections!
        for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
            wlen = rng.uniform(50.0, 145.0)
            ex = max(8.0, min(float(W - 8), px + dx * wlen))
            ey = max(8.0, min(float(H - 8), py + dy * wlen))
            cv2.line(img, (int(round(px)), int(round(py))), (int(round(ex)), int(round(ey))), ink, sw, cv2.LINE_AA)
            if rng.random() < 0.45:
                lbl = rng.choice(["1", "2", "3", "4", "5", "6", "7", "8", "12V", "24V", "35V", "CT", "0V", "AC", "B+"])
                tx = int(max(8, min(W - 44, ex + (8 if dx >= 0 else -34))))
                ty = int(max(18, min(H - 8, ey + (14 if dy >= 0 else -6))))
                cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.45, 0.65), ink, max(1, sw - 1), cv2.LINE_AA)

        kpts: List[Tuple[float, float, int]] = []
        for k in range(NUM_KEYPOINTS):
            if k < len(sym.pins):
                kpts.append((float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE))
            else:
                kpts.append((0.0, 0.0, KPT_VIS_UNUSED))
        objs.append({"cid": CLASS_TO_ID["ind"], "xyxy": (sym.x1, sym.y1, sym.x2, sym.y2), "kpts": kpts})
        return (sym.x1, sym.y1, sym.x2, sym.y2)

    _add_winding = _render_custom_long_winding

    # 1. Place ONE realistic large multi-winding power/IF transformer (vertical R0<->R180 OR horizontal R90<->R270!)
    #    50% long power transformer (180-440px, 2W/3W, wide & end-clustered 4-pin taps!)
    #    50% tightly-packed slender 3-winding IF/discriminator transformer (100-200px, amp 10-17px, tight gap -> kills false taps from neighboring windings!)
    base_rot = rng.choice([0, 90, 180, 270])
    is_vert = base_rot in (0, 180)
    c_style = rng.choices(["semicircular", "cursive", "tight_scalloped", "elongated_if"], weights=[0.36, 0.28, 0.20, 0.16])[0]
    tight_3w_if = rng.random() < 0.45
    if tight_3w_if:
        amp = rng.uniform(10.5, 17.5)
        core_style = rng.choices(["ferrite_dashed", "tuning_slug", "iron_double", "air"], weights=[0.35, 0.25, 0.25, 0.15])[0]
        core_gap = rng.uniform(11.0, 22.0)
        L_pri = rng.uniform(115.0, 210.0)
        n_pri = max(5, min(11, int(round(L_pri / rng.uniform(15.0, 24.0)))))
        t_pri = rng.choices([0, 1, 2], weights=[0.20, 0.62, 0.18])[0]
        n_sec = 2
    else:
        amp = rng.uniform(15.0, 27.0) if not is_thin_scan else rng.uniform(12.0, 22.0)
        core_style = rng.choices(["iron_double", "ferrite_dashed", "tuning_slug", "air"], weights=[0.52, 0.22, 0.14, 0.12])[0]
        core_gap = rng.uniform(20.0, 36.0) if core_style != "air" else rng.uniform(14.0, 24.0)
        L_pri = rng.uniform(195.0, 440.0)
        n_pri = max(6, min(16, int(round(L_pri / rng.uniform(20.0, 32.0)))))
        t_pri = rng.choices([0, 1, 2], weights=[0.12, 0.40, 0.48])[0]
        n_sec = rng.choices([1, 2], weights=[0.55, 0.45])[0]
    half_gap = 0.5 * core_gap
    if n_pri < 4:
        t_pri = min(t_pri, 1)

    tx_cx = rng.uniform(0.32 * W, 0.68 * W) if is_vert else rng.uniform(0.46 * W, 0.54 * W)
    tx_cy = rng.uniform(0.46 * H, 0.54 * H) if is_vert else rng.uniform(0.32 * H, 0.68 * H)

    ld_asm = sd.LocalDraw(img, tx_cx, tx_cy, rot_deg=base_rot, ink=ink)
    # Left side: 1 long primary winding (bulges +lx toward core -> rot = base_rot)
    px_l, py_l = ld_asm.pt(-(half_gap + amp), 0.0)
    b_pri = _add_winding(px_l, py_l, base_rot, L_pri, n_pri, amp, t_pri, c_style, "side_exit", end_clustered_4p=(rng.random() < 0.48))
    asm_boxes = [b_pri] if b_pri else []

    # Right side: either 1 long secondary OR 2 stacked secondaries (3-winding transformer!)
    sec_rot = (base_rot + 180) % 360
    if n_sec == 1:
        L_sec = L_pri * rng.uniform(0.68, 1.02)
        n_s = max(4, min(15, int(round(L_sec / rng.uniform(20.0, 32.0)))))
        t_sec = rng.choices([0, 1, 2], weights=[0.18, 0.46, 0.36])[0]
        if n_s < 4:
            t_sec = min(t_sec, 1)
        px_r, py_r = ld_asm.pt(+(half_gap + amp), rng.uniform(-0.12 * L_pri, 0.12 * L_pri))
        b_s = _add_winding(px_r, py_r, sec_rot, L_sec, n_s, amp, t_sec, c_style, "side_exit", end_clustered_4p=(rng.random() < 0.45))
        if b_s:
            asm_boxes.append(b_s)
    else:
        gap_s = rng.uniform(16.0, 34.0) if tight_3w_if else rng.uniform(26.0, 44.0)
        # Include asymmetric stacked secondaries (1 longer 3-pin + 1 short 45-70px 2-pin auxiliary winding!)
        if tight_3w_if and rng.random() < 0.65:
            L_s1 = max(90.0, L_pri * rng.uniform(0.60, 0.78))
            L_s2 = max(42.0, L_pri * rng.uniform(0.24, 0.38))
            n_s1 = max(4, min(9, int(round(L_s1 / rng.uniform(16.0, 24.0)))))
            n_s2 = max(3, min(5, int(round(L_s2 / rng.uniform(13.0, 18.0)))))
            t_s1 = rng.choices([0, 1], weights=[0.25, 0.75])[0]
            t_s2 = 0  # clean 2-pin auxiliary winding directly beside 3-pin winding!
        else:
            L_s1 = max(68.0, 0.5 * (L_pri - gap_s) * rng.uniform(0.82, 1.05))
            L_s2 = max(68.0, 0.5 * (L_pri - gap_s) * rng.uniform(0.82, 1.05))
            n_s1 = max(3, min(8, int(round(L_s1 / rng.uniform(18.0, 28.0)))))
            n_s2 = max(3, min(8, int(round(L_s2 / rng.uniform(18.0, 28.0)))))
            t_s1 = rng.choices([0, 1, 2], weights=[0.32, 0.54, 0.14])[0] if n_s1 >= 4 else rng.choices([0, 1], weights=[0.55, 0.45])[0]
            t_s2 = rng.choices([0, 1, 2], weights=[0.32, 0.54, 0.14])[0] if n_s2 >= 4 else rng.choices([0, 1], weights=[0.55, 0.45])[0]
        y_s1 = -0.5 * (L_s2 + gap_s)
        y_s2 = +0.5 * (L_s1 + gap_s)
        for ys, Ls, ns, ts in ((y_s1, L_s1, n_s1, t_s1), (y_s2, L_s2, n_s2, t_s2)):
            px_r, py_r = ld_asm.pt(+(half_gap + amp), ys)
            b_s = _add_winding(px_r, py_r, sec_rot, Ls, ns, amp, ts, c_style, "side_exit", end_clustered_4p=(rng.random() < 0.40))
            if b_s:
                asm_boxes.append(b_s)

    # Draw core bars cleanly inside core gap
    core_lo, core_hi = -0.5 * L_pri - 4.0, +0.5 * L_pri + 4.0
    if core_style == "iron_double":
        sep = max(3.5, min(7.0, 0.22 * core_gap))
        ld_asm.line(-sep, core_lo, -sep, core_hi, thickness=max(2, sw))
        ld_asm.line(+sep, core_lo, +sep, core_hi, thickness=max(2, sw))
    elif core_style == "ferrite_dashed":
        pos = core_lo
        while pos < core_hi:
            e = min(core_hi, pos + 14.0)
            ld_asm.line(0.0, pos, 0.0, e, thickness=max(2, sw))
            pos = e + 9.0
    elif core_style == "tuning_slug":
        ld_asm.line(0.0, core_lo, 0.0, core_hi, thickness=max(2, sw))
        ld_asm.line(-6.0, core_lo + 14.0, +6.0, core_lo + 2.0, thickness=max(1, sw))

    if asm_boxes:
        ax0 = min(b[0] for b in asm_boxes) - 85.0
        ay0 = min(b[1] for b in asm_boxes) - 85.0
        ax1 = max(b[2] for b in asm_boxes) + 85.0
        ay1 = max(b[3] for b in asm_boxes) + 85.0
        occupied.append((ax0, ay0, ax1, ay1))

    # 2. Add 2-3 medium/long standalone coils (95-240px, strongly emphasizing 3-pin with tap2=0 + 2-pin!)
    rots_standalone = [0, 90, 180, 270]
    rng.shuffle(rots_standalone)
    placed_s = 0
    for rot_s in rots_standalone:
        if placed_s >= 3:
            break
        L_s = rng.uniform(95.0, 230.0)
        amp_s = rng.uniform(14.0, 23.0)
        n_ls = max(4, min(10, int(round(L_s / rng.uniform(20.0, 28.0)))))
        t_s = rng.choices([0, 1, 2], weights=[0.30, 0.56, 0.14])[0]
        is_vs = rot_s in (0, 180)
        fw = (amp_s + 26.0) if is_vs else (0.5 * L_s + 24.0)
        fh = (0.5 * L_s + 24.0) if is_vs else (amp_s + 26.0)
        for _ in range(18):
            scx = rng.uniform(fw + 50, W - fw - 50)
            scy = rng.uniform(fh + 50, H - fh - 50)
            if _hit(scx - fw, scy - fh, scx + fw, scy + fh, pad=36.0):
                continue
            b_st = _add_winding(
                scx, scy, rot_s, L_s, n_ls, amp_s, t_s,
                rng.choice(["semicircular", "cursive", "tight_scalloped", "elongated_if"]),
                rng.choice(["axial", "side_exit"]),
            )
            if b_st:
                occupied.append((b_st[0] - 42, b_st[1] - 42, b_st[2] + 42, b_st[3] + 42))
                placed_s += 1
            break

    # 3. Add 2-4 contrast passives (res/cap/diode) in remaining empty space
    for _ in range(rng.randint(2, 4)):
        for _ in range(10):
            pcx, pcy = rng.uniform(90, W - 90), rng.uniform(90, H - 90)
            if _hit(pcx - 44, pcy - 44, pcx + 44, pcy + 44, pad=18.0):
                continue
            kind = rng.choice(["res", "cap", "diode"])
            ori = rng.choice(["H", "V"])
            if kind == "res":
                sym = sd.render_res(img, pcx, pcy, ori, "pioneer", sw, ink, rng)
            elif kind == "cap":
                sym = sd.render_cap(img, pcx, pcy, ori, "pioneer", sw, ink, rng)
            else:
                sym = sd.render_diode_or_zener(img, pcx, pcy, ori, False, "pioneer", sw, ink, rng)
            kpts_c = [(float(sym.pins[k][0]), float(sym.pins[k][1]), 2) if k < len(sym.pins) else (0.0, 0.0, 0) for k in range(NUM_KEYPOINTS)]
            objs.append({"cid": CLASS_TO_ID[sym.comp_type], "xyxy": (sym.x1, sym.y1, sym.x2, sym.y2), "kpts": kpts_c})
            occupied.append((sym.x1 - 18, sym.y1 - 18, sym.x2 + 18, sym.y2 + 18))
            break

    if (not is_thin_scan) and rng.random() < 0.40:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(1.5, 4.5) if not is_thin_scan else rng.uniform(0.8, 2.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if is_gray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img, _objs_to_yolo_lines(objs, W, H), [o["cid"] for o in objs]


def _worker_long_coil_specialist(task: Tuple[int, str, str]) -> Tuple[str, List[int]]:
    seed, img_out, lbl_out = task
    img, lines, cids = _draw_specialist_long_tapped_coil_scene(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


# ---------------------------------------------------------------------------
# Worker for parallel View B (`no_text_gray`) + Zoom Crops on real tiles_1000_gt
# ---------------------------------------------------------------------------

def _worker_real_tile(task: Tuple[Dict[str, Any], str, str, str, bool, int]) -> Dict[str, Any]:
    tile_meta, gt_labels_dir, tiles_img_dir, out_dir_s, is_train, seed = task
    rng = random.Random(seed)
    out_dir = Path(out_dir_s)
    split_sub = "train" if is_train else "val"
    tid = tile_meta["tile_id"]
    lp = Path(gt_labels_dir) / f"{tid}.json"
    ip = Path(tiles_img_dir) / f"{tid}.png"
    if not lp.is_file() or not ip.is_file():
        return {"tid": tid, "written": 0, "cids": []}

    label = json.loads(lp.read_text(encoding="utf-8"))
    bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"tid": tid, "written": 0, "cids": []}
    H, W = bgr.shape[:2]
    gray_for_gt = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    objs, meta = convert_gt_label_to_objects(label, drop_low_conf_bjt=is_train, gray=gray_for_gt)
    yolo_lines = _objs_to_yolo_lines(objs, W, H)
    base_cids = [o["cid"] for o in objs]
    lbl_text = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")

    img_dir_out = out_dir / "images" / split_sub
    lbl_dir_out = out_dir / "labels" / split_sub

    written = 0
    all_cids: List[int] = []
    sources: Counter = Counter()

    def _emit_link(stem: str, src_path: Path, text: str, cids_list: List[int], src_tag: str) -> None:
        nonlocal written
        dst_i = img_dir_out / f"{stem}.png"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src_path.resolve(), dst_i)
        (lbl_dir_out / f"{stem}.txt").write_text(text, encoding="utf-8")
        written += 1
        all_cids.extend(cids_list)
        sources[src_tag] += 1

    def _emit_img(stem: str, im: np.ndarray, text: str, cids_list: List[int], src_tag: str) -> Path:
        nonlocal written
        dst_i = img_dir_out / f"{stem}.png"
        cv2.imwrite(str(dst_i), im, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        (lbl_dir_out / f"{stem}.txt").write_text(text, encoding="utf-8")
        written += 1
        all_cids.extend(cids_list)
        sources[src_tag] += 1
        return dst_i

    # 1. View A: RAW text-ful scan
    _emit_link(f"gt_raw_{tid}", ip, lbl_text, base_cids, "gt_raw")

    # 2. View B: Runtime-matched text-erased `no_text_gray`
    no_txt = make_runtime_no_text_gray(bgr, label, objs)
    no_txt_path = _emit_img(f"gt_notxt_{tid}", no_txt, lbl_text, base_cids, "gt_notxt")

    if not is_train:
        return {"tid": tid, "written": written, "cids": all_cids, "sources": dict(sources)}

    # 3. Targeted rare-class full-tile oversampling (strictly on train!)
    cls_set: Set[int] = meta["classes"]
    extra_copies = 0
    if CRYSTAL_CLASS_ID in cls_set:
        extra_copies = max(extra_copies, 4)
    if 10 in cls_set or 12 in cls_set or 15 in cls_set:  # njf, nmos, ic (keeps slim Yamaha SIP ICs sharp!)
        extra_copies = max(extra_copies, 3)
    if 7 in cls_set or 14 in cls_set or len(meta["diag_diodes"]) >= 2:  # zener, opamp, bridge
        extra_copies = max(extra_copies, 2)
    if 21 in cls_set or 20 in cls_set or 9 in cls_set:  # varcap, varres, pnp
        extra_copies = max(extra_copies, 1)

    for k in range(extra_copies):
        use_notxt = (k % 2 == 1)
        src_p = no_txt_path if use_notxt else ip
        _emit_link(f"gt_ov{k}_{tid}", src_p, lbl_text, base_cids, "gt_rare_ov")

    # 3b. Rigid 90/180/270-deg rotated full-tile copies of EVERY real coil-bearing train tile!
    # Rigid rotation (det=+1) preserves screen-space right-hand-rule handedness `b = (d_y, -d_x)`
    # across all 4 orientations (balancing rare R90, 3-pin, and 4-pin real coils to 25/25/25/25%).
    if meta.get("inds"):
        for rot_k in (1, 2, 3):
            src_im = bgr if (rot_k == 2) else no_txt
            r_im, r_objs = _rotate_image_and_objs(src_im, objs, rot_k)
            rH, rW = r_im.shape[:2]
            r_lines = _objs_to_yolo_lines(r_objs, rW, rH)
            _emit_img(
                f"gt_rotcoil_{tid}_r{rot_k}",
                r_im,
                "\n".join(r_lines) + ("\n" if r_lines else ""),
                [o["cid"] for o in r_objs],
                "gt_rot_coil",
            )

    # 4. Multi-scale jittered zoom crops around every real train crystal (normal 540..760 AND tight 384..460 -> 20-30% rel size!)
    for ci, cbox in enumerate(meta["crystals"]):
        for zi, cs in enumerate((384, 540, 672, 768)):
            src_im = bgr if (zi % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, cbox, cs, rng)
            if res is None:
                continue
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zxtal_{tid}_{ci}_{zi}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_crystal")

    # 5. Zoomed + 90/180/270-deg rotated crops around real 45-deg diagonal bridge rectifier clusters
    if len(meta["diag_diodes"]) >= 2:
        dx0 = min(b[0] for b in meta["diag_diodes"])
        dy0 = min(b[1] for b in meta["diag_diodes"])
        dx1 = max(b[2] for b in meta["diag_diodes"])
        dy1 = max(b[3] for b in meta["diag_diodes"])
        for ri, rot_k in enumerate((0, 1, 2, 3)):
            cs = rng.choice([576, 672, 768])
            src_im = bgr if (ri % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, (dx0, dy0, dx1, dy1), cs, rng)
            if res is None:
                continue
            c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zbridge_{tid}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_bridge")

    # 6. Zoomed dense `ic_pin` crops (1-2 per IC/opamp tile)
    for ii, ibox in enumerate(meta["ic_boxes"][:2]):
        cs = rng.choice([640, 768])
        src_im = no_txt if rng.random() < 0.55 else bgr
        res = extract_zoom_crop(src_im, objs, ibox, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zic_{tid}_{ii}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ic")

    # 7. Zoomed dense `ext_port` crops (tiles with >= 3 ext_ports, sampled ~55% -> ~180 crisp border-erased + raw port crops!)
    if len(meta["ext_ports"]) >= 3 and rng.random() < 0.55:
        focus = rng.choice(meta["ext_ports"])
        cs = rng.choice([512, 640])
        src_im = no_txt if rng.random() < 0.70 else bgr
        res = extract_zoom_crop(src_im, objs, focus, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zport_{tid}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_port")

    # 8. Large-scale zoomed BJT crops (~40% of BJT tiles -> teaches large ~220px transistors like Toshiba Q901!)
    if meta["bjts"] and rng.random() < 0.40:
        focus = rng.choice(meta["bjts"])
        cs = rng.choice([320, 420])
        src_im = no_txt if rng.random() < 0.65 else bgr
        res = extract_zoom_crop(src_im, objs, focus, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zbjt_{tid}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_bjt")

    # 9. Zoomed inductor (`ind`) crops:
    #    - 9a. Rare 4-pin real coils: emit ALL 4 rigid rotations (0/90/180/270) of zoomed crops
    #          (plus subtle stroke-thinning on thick scans so 1px crisp manuals generalize cleanly!)
    def _maybe_thin_thick_scan(im: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        ink_m = (g < 140).astype(np.uint8)
        n_ink = int(ink_m.sum())
        if n_ink < 50:
            return im
        eroded = cv2.erode(ink_m, np.ones((2, 2), np.uint8))
        # Only thin genuine thick-stroke scans (>=42% ink survives 2x2 erosion) so 1px lines stay crisp!
        if float(eroded.sum()) / float(n_ink) >= 0.42:
            return cv2.dilate(im, np.ones((2, 2), np.uint8))
        return im

    for f4i, f4box in enumerate(meta.get("ind_4pin", [])):
        span_4p = max(f4box[2] - f4box[0], f4box[3] - f4box[1])
        for rot_k in (0, 1, 2, 3):
            cs = max(rng.choice([480, 576, 640]), int(math.ceil(span_4p * 1.25)))
            src_im = bgr if (rot_k % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, f4box, cs, rng)
            if res is None:
                continue
            c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
            if rot_k in (1, 3):
                c_im = _maybe_thin_thick_scan(c_im)
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zind4p_{tid}_{f4i}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind_4pin")

    #    - 9b. 3-pin tapped real coils (up to 3 per tile, 2 distinct rigid rotations each -> sharp tap1=2, tap2=0!)
    tapped_3p = [b for b in meta.get("ind_tapped", []) if b not in meta.get("ind_4pin", [])]
    for t3i, t3box in enumerate(tapped_3p[:3]):
        span_3p = max(t3box[2] - t3box[0], t3box[3] - t3box[1])
        rots_3p = rng.sample([0, 1, 2, 3], k=2)
        for ri_3, rot_k in enumerate(rots_3p):
            cs = max(rng.choice([480, 608]), int(math.ceil(span_3p * 1.25)))
            src_im = no_txt if (ri_3 % 2 == 0) else bgr
            res = extract_zoom_crop(src_im, objs, t3box, cs, rng)
            if res is not None:
                c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
                if ri_3 == 1 and rng.random() < 0.50:
                    c_im = _maybe_thin_thick_scan(c_im)
                cH, cW = c_im.shape[:2]
                c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
                _emit_img(f"gt_zind3p_{tid}_{t3i}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind_3pin")

    #    - 9c. General real `ind` crops (up to 2 per tile with real coils)
    for idi, ibox in enumerate(meta.get("inds", [])[:2]):
        span_i = max(ibox[2] - ibox[0], ibox[3] - ibox[1])
        cs = max(rng.choice([480, 608]), int(math.ceil(span_i * 1.25)))
        src_im = no_txt if rng.random() < 0.55 else bgr
        res = extract_zoom_crop(src_im, objs, ibox, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            _emit_img(f"gt_zind_{tid}_{idi}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind")

    return {"tid": tid, "written": written, "cids": all_cids, "sources": dict(sources)}


# ---------------------------------------------------------------------------
# Hard-Negative Ingestion (Strict Zero-Leakage Check)
# ---------------------------------------------------------------------------

def ingest_hard_negatives(
    out_dir: Path,
    guards: Dict[str, Any],
    *,
    max_train_hn: int = 240,
    max_val_hn: int = 20,
) -> Dict[str, int]:
    blocked_shas = guards["blocked_shas"]
    blocked_rects = guards["blocked_rects"]
    seen_shas: Set[str] = set()
    kept_train: List[Path] = []
    kept_val: List[Path] = []
    skipped_leak = 0

    def _check_and_collect(img_p: Path, meta_p: Optional[Path], target: List[Path], limit: int) -> None:
        nonlocal skipped_leak
        if len(target) >= limit or not img_p.is_file():
            return
        sha = _sha256_file(img_p)
        if sha in blocked_shas:
            skipped_leak += 1
            return
        if sha in seen_shas:
            return
        if meta_p is not None and meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                sc = Path(str(m.get("source_schematic") or m.get("schematic_id") or "")).stem
                bb = m.get("source_crop_bbox") or m.get("bbox")
                if sc and bb and len(bb) == 4:
                    xyxy = (float(bb[0]), float(bb[1]), float(bb[0] + bb[2]), float(bb[1] + bb[3]))
                    if _is_rect_blocked(sc, xyxy, blocked_rects):
                        skipped_leak += 1
                        return
            except Exception:
                pass
        seen_shas.add(sha)
        target.append(img_p)

    # 1. Staged real hard negatives (`self_improve_staging/hard_negatives/`)
    staged_hn = _resolve_data_path("training/self_improve_staging/hard_negatives")
    if staged_hn.is_dir():
        for p in sorted(staged_hn.glob("*.png")):
            _check_and_collect(p, p.with_suffix(".json"), kept_train, max_train_hn)

    # 2. Pure empty hard negatives from `dataset_v6` (`shn_*`, `mhn_*`, `hn23_*`)
    v6_tr_i = _resolve_data_path("training/dataset_v6/images/train")
    v6_tr_l = _resolve_data_path("training/dataset_v6/labels/train")
    if v6_tr_i.is_dir() and v6_tr_l.is_dir():
        for p in sorted(v6_tr_i.glob("*")):
            if not p.stem.startswith(("shn_", "mhn_", "hn23_")):
                continue
            lp = v6_tr_l / f"{p.stem}.txt"
            if lp.is_file() and lp.read_text(encoding="utf-8").strip():
                continue  # only ingest strictly 0-object hard negatives
            _check_and_collect(p, None, kept_train, max_train_hn)

    v6_va_i = _resolve_data_path("training/dataset_v6/images/val")
    v6_va_l = _resolve_data_path("training/dataset_v6/labels/val")
    if v6_va_i.is_dir() and v6_va_l.is_dir():
        for p in sorted(v6_va_i.glob("*")):
            if not p.stem.startswith(("shn_", "mhn_", "hn23_")):
                continue
            lp = v6_va_l / f"{p.stem}.txt"
            if lp.is_file() and lp.read_text(encoding="utf-8").strip():
                continue
            _check_and_collect(p, None, kept_val, max_val_hn)

    # 2b. Zero-leakage real multi-brand hard-negative tiles (3D packages, switch tables, terminal legends)
    #     Strictly verified against blocked_shas, blocked_tile_ids, AND blocked_rects!
    mb_man_p = _resolve_data_path("training/multi_brand_tiles/manifest.json")
    mb_img_dir = _resolve_data_path("training/multi_brand_tiles/images")
    mb_hn_extra: List[Path] = []
    if mb_man_p.is_file() and mb_img_dir.is_dir():
        mb_man = json.loads(mb_man_p.read_text(encoding="utf-8"))
        for entry in mb_man.get("tiles", []):
            if not entry.get("hard_negative") or entry.get("split") != "train":
                continue
            tid = str(entry.get("tile_id") or "")
            if tid in guards["blocked_tile_ids"]:
                continue
            br_sc = {"toshiba": "toshiba_sa725", "pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620"}.get(str(entry.get("brand") or ""), "")
            if br_sc and all(k in entry for k in ("x", "y", "w", "h")):
                xyxy = (float(entry["x"]), float(entry["y"]), float(entry["x"] + entry["w"]), float(entry["y"] + entry["h"]))
                if _is_rect_blocked(br_sc, xyxy, blocked_rects):
                    skipped_leak += 1
                    continue
            ip = mb_img_dir / f"{tid}.png"
            if not ip.is_file():
                continue
            sha = _sha256_file(ip)
            if sha in blocked_shas:
                skipped_leak += 1
                continue
            mb_hn_extra.append(ip)

    for idx, src in enumerate(kept_train):
        dst_i = out_dir / "images" / "train" / f"hn_v8_tr_{idx:04d}{src.suffix}"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src.resolve(), dst_i)
        (out_dir / "labels" / "train" / f"hn_v8_tr_{idx:04d}.txt").write_text("", encoding="utf-8")

    # Emit 4x oversampled real non-overlapping multi-brand HN tiles + multi-scale crops (kills 3D-package IC/opamp FPs!)
    mb_rng = random.Random(9091)
    mb_emitted = 0
    for idx, src in enumerate(mb_hn_extra):
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if im is None:
            continue
        mh, mw = im.shape[:2]
        for rep in range(3):
            stem = f"hn_mb_full_{idx:02d}_{rep}"
            dst_i = out_dir / "images" / "train" / f"{stem}{src.suffix}"
            if dst_i.exists() or dst_i.is_symlink():
                dst_i.unlink()
            os.symlink(src.resolve(), dst_i)
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
            mb_emitted += 1
        # 4 random 640-960px crops matching runtime tiled inference scale on left 3D packages!
        for ci in range(4):
            cs = min(mb_rng.choice([640, 768, 896]), min(mw, mh))
            if cs < 256:
                continue
            cx0 = mb_rng.randint(0, max(0, mw - cs))
            cy0 = mb_rng.randint(0, max(0, mh - cs))
            crop = im[cy0 : cy0 + cs, cx0 : cx0 + cs]
            stem = f"hn_mb_crop_{idx:02d}_{ci}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), crop, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
            mb_emitted += 1

    for idx, src in enumerate(kept_val):
        dst_i = out_dir / "images" / "val" / f"hn_v8_va_{idx:04d}{src.suffix}"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src.resolve(), dst_i)
        (out_dir / "labels" / "val" / f"hn_v8_va_{idx:04d}.txt").write_text("", encoding="utf-8")

    return {"train_hn": len(kept_train) + mb_emitted, "mb_hn_tiles": len(mb_hn_extra), "val_hn": len(kept_val), "skipped_leak": skipped_leak}


# ---------------------------------------------------------------------------
# Post-Build Zero-Leakage & Format Verification
# ---------------------------------------------------------------------------

def verify_dataset_v8(out_dir: Path, guards: Dict[str, Any]) -> Dict[str, Any]:
    blocked_shas = guards["blocked_shas"]
    eval_shas = guards["eval_shas"]
    coil_bench_shas = guards.get("coil_bench_shas") or set()
    val_blocked_shas = eval_shas | coil_bench_shas

    errors: List[str] = []
    train_leak_hits = 0
    val_eval_leak_hits = 0
    bad_lines = 0
    cls_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    ind_pin_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    ind_rot_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    img_counts: Dict[str, int] = {"train": 0, "val": 0}
    empty_counts: Dict[str, int] = {"train": 0, "val": 0}

    for sp in ("train", "val"):
        img_dir = out_dir / "images" / sp
        lbl_dir = out_dir / "labels" / sp
        imgs = sorted(img_dir.glob("*"))
        img_counts[sp] = len(imgs)
        for ip in imgs:
            if not ip.exists():
                errors.append(f"Broken image symlink: {ip}")
                continue
            sha = _sha256_file(ip)
            if sp == "train" and sha in blocked_shas:
                train_leak_hits += 1
                errors.append(f"LEAKAGE in train: {ip.name}")
            if sp == "val" and sha in val_blocked_shas:
                val_eval_leak_hits += 1
                errors.append(f"EVAL/COIL_BENCH LEAKAGE in val: {ip.name}")
            lp = lbl_dir / f"{ip.stem}.txt"
            if not lp.is_file():
                errors.append(f"Missing label file: {lp}")
                continue
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_counts[sp] += 1
                continue
            for ln in lines:
                toks = ln.split()
                if len(toks) != 5 + NUM_KEYPOINTS * KPT_DIMS:
                    bad_lines += 1
                    continue
                cid = int(toks[0])
                if not (0 <= cid < NUM_CLASSES):
                    bad_lines += 1
                    continue
                vals = [float(x) for x in toks[1:]]
                if any(math.isnan(v) or math.isinf(v) for v in vals):
                    bad_lines += 1
                    continue
                cls_counts[sp][cid] += 1
                if cid == 3:
                    # Audit ind pin-count (2/3/4) & 4-way orientation distribution
                    vis = [int(round(vals[4 + 3 * k + 2])) for k in range(NUM_KEYPOINTS)]
                    n_vis = sum(1 for v in vis if v > 0)
                    ind_pin_counts[sp][n_vis] += 1
                    if vis[0] > 0 and vis[1] > 0:
                        dx = vals[4 + 3] - vals[4 + 0]
                        dy = vals[4 + 4] - vals[4 + 1]
                        if abs(dx) >= abs(dy):
                            rot = "R270" if dx >= 0.0 else "R90"
                        else:
                            rot = "R0" if dy >= 0.0 else "R180"
                        ind_rot_counts[sp][rot] += 1

    if cls_counts["train"][4] != 0 or cls_counts["val"][4] != 0:
        errors.append(
            f"Retired class 4 (transformer) MUST have 0 lines, got train={cls_counts['train'][4]} val={cls_counts['val'][4]}"
        )

    passed = (
        train_leak_hits == 0
        and val_eval_leak_hits == 0
        and bad_lines == 0
        and cls_counts["train"][4] == 0
        and cls_counts["val"][4] == 0
        and len(errors) == 0
    )
    return {
        "passed": passed,
        "train_images": img_counts["train"],
        "val_images": img_counts["val"],
        "train_empty_images": empty_counts["train"],
        "val_empty_images": empty_counts["val"],
        "train_leak_hits": train_leak_hits,
        "val_eval_leak_hits": val_eval_leak_hits,
        "bad_label_lines": bad_lines,
        "errors": errors[:20],
        "class_counts_train": {str(i): int(cls_counts["train"][i]) for i in range(NUM_CLASSES)},
        "class_counts_val": {str(i): int(cls_counts["val"][i]) for i in range(NUM_CLASSES)},
        "ind_pin_counts_train": {str(k): int(v) for k, v in sorted(ind_pin_counts["train"].items())},
        "ind_pin_counts_val": {str(k): int(v) for k, v in sorted(ind_pin_counts["val"].items())},
        "ind_rot_counts_train": dict(sorted(ind_rot_counts["train"].items())),
        "ind_rot_counts_val": dict(sorted(ind_rot_counts["val"].items())),
    }


def write_data_yaml(out_dir: Path) -> Path:
    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for i, nm in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {i}: {nm}")
    out_p = out_dir / "data.yaml"
    out_p.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return out_p


def build_dataset_v8(
    out_dir: Path,
    *,
    n_spec_crystal: int = 280,
    n_spec_bridge: int = 80,
    n_spec_extport: int = 120,
    n_spec_circled_ic: int = 160,
    n_spec_hn: int = 110,
    n_spec_coil: int = 200,
    n_spec_coil_val: int = 16,
    n_spec_long_coil: int = 240,
    n_spec_long_coil_val: int = 20,
    n_synth_rare: int = 240,
    n_synth_val: int = 44,
    workers: int = 8,
    seed: int = 8080,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    guards = load_strict_leakage_guards()
    gt_man = guards["gt_manifest"]
    gt_labels_dir = str(_resolve_data_path("training/tiles_1000_gt/labels"))
    tiles_img_dir = str(_resolve_data_path("training/tiles_1000/images"))

    raw_train_tiles = [t for t in gt_man["tiles"] if t.get("split") == "train"]
    raw_val_tiles = [t for t in gt_man["tiles"] if t.get("split") == "val"]
    eval_tiles = [t for t in gt_man["tiles"] if t.get("split") == "eval"]

    # Strict zero-leakage filtering (excludes golden_eval, eval20, val80, port_bench, AND frozen coil_bench!)
    train_tiles: List[Dict[str, Any]] = []
    excluded_train_ids: List[str] = []
    for t in raw_train_tiles:
        tid = str(t["tile_id"])
        sha = str(t.get("image_sha256") or "")
        sc = str(t.get("schematic_id") or "")
        xyxy = t.get("native_xyxy")
        if (
            tid in guards["blocked_tile_ids"]
            or (sha and sha in guards["blocked_shas"])
            or (sc and xyxy and len(xyxy) == 4 and _is_rect_blocked(sc, xyxy, guards["blocked_rects"]))
        ):
            excluded_train_ids.append(tid)
            continue
        train_tiles.append(t)

    # Also filter val tiles overlapping frozen coil_bench so checkpoint selection stays 100% blind to coil_bench!
    val_tiles: List[Dict[str, Any]] = []
    excluded_val_cb_ids: List[str] = []
    cb_ids = guards["coil_bench_tile_ids"]
    cb_shas = guards["coil_bench_shas"]
    cb_rects = guards["coil_bench_rects"]
    for t in raw_val_tiles:
        tid = str(t["tile_id"])
        sha = str(t.get("image_sha256") or "")
        sc = str(t.get("schematic_id") or "")
        xyxy = t.get("native_xyxy")
        if (
            tid in cb_ids
            or (sha and sha in cb_shas)
            or (sc and xyxy and len(xyxy) == 4 and _is_rect_blocked(sc, xyxy, cb_rects))
        ):
            excluded_val_cb_ids.append(tid)
            continue
        val_tiles.append(t)

    print(
        f"[Build v8] tiles_1000_gt splits: train={len(train_tiles)}/{len(raw_train_tiles)} "
        f"(excluded={len(excluded_train_ids)}: {excluded_train_ids}), "
        f"val={len(val_tiles)}/{len(raw_val_tiles)} (coil_bench_excluded={len(excluded_val_cb_ids)}), "
        f"eval(HELD-OUT)={len(eval_tiles)}"
    )

    # Belt-and-suspenders check before even writing
    for t in train_tiles:
        assert t["tile_id"] not in guards["blocked_tile_ids"], f"Leakage bug: {t['tile_id']}"
        assert t.get("image_sha256") not in guards["blocked_shas"], f"SHA leakage bug: {t['tile_id']}"

    source_counts: Counter = Counter()

    # 1. Real audited tiles_1000_gt (train + val) -> View A (raw) + View B (no_text_gray) + rotated coils + zoom crops
    print(f"[Build v8] Step 1/5: Converting {len(train_tiles)} train + {len(val_tiles)} val tiles_1000_gt (raw + no_text_gray + rotated coils + zoom crops)...")
    real_tasks = [
        (t, gt_labels_dir, tiles_img_dir, str(out_dir), True, seed + i)
        for i, t in enumerate(train_tiles)
    ] + [
        (t, gt_labels_dir, tiles_img_dir, str(out_dir), False, seed + 5000 + i)
        for i, t in enumerate(val_tiles)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_worker_real_tile, real_tasks, chunksize=8):
            for k, v in res.get("sources", {}).items():
                source_counts[k] += v

    # 2. Pure Hard Negatives (strictly leak-checked against golden_eval, eval20, val80, port_bench)
    print("[Build v8] Step 2/4: Ingesting non-leaking real & synth hard negatives...")
    hn_stats = ingest_hard_negatives(out_dir, guards, max_train_hn=240, max_val_hn=20)
    source_counts["ingested_hn_train"] = hn_stats["train_hn"]
    source_counts["ingested_hn_val"] = hn_stats["val_hn"]

    # 3. Specialist 100%-labeled 26-class scenes (crystals+stipple, 45-deg bridges, ext_ports+var, circled pink ICs/opamps+ind, erased badges/AC-outlets/3D-pkgs)
    print("[Build v8] Step 3/4: Generating 100%-labeled specialist scenes...")
    spec_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_spec_crystal):
        spec_tasks.append((seed + 10000 + i, "crystal", str(out_dir / "images/train" / f"spec_xtal_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_xtal_{i:04d}.txt")))
    for i in range(n_spec_bridge):
        spec_tasks.append((seed + 20000 + i, "bridge_polar", str(out_dir / "images/train" / f"spec_bridge_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_bridge_{i:04d}.txt")))
    for i in range(n_spec_extport):
        spec_tasks.append((seed + 30000 + i, "extport_var", str(out_dir / "images/train" / f"spec_extvar_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_extvar_{i:04d}.txt")))
    for i in range(n_spec_circled_ic):
        spec_tasks.append((seed + 35000 + i, "circled_ic", str(out_dir / "images/train" / f"spec_cic_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_cic_{i:04d}.txt")))
    for i in range(n_spec_hn):
        spec_tasks.append((seed + 40000 + i, "hard_neg", str(out_dir / "images/train" / f"spec_hn_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_hn_{i:04d}.txt")))
    # Small specialist val slice (Z101 stipple crystals + bridges + ext_ports + circled pink ICs + hard negs)
    for i in range(n_synth_val // 2):
        kind = ["crystal", "bridge_polar", "extport_var", "circled_ic", "hard_neg"][i % 5]
        spec_tasks.append((seed + 50000 + i, kind, str(out_dir / "images/val" / f"spec_val_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_val_{i:04d}.txt")))

    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_specialist, spec_tasks, chunksize=8):
            pass
    source_counts["spec_crystal"] = n_spec_crystal
    source_counts["spec_bridge_polar"] = n_spec_bridge
    source_counts["spec_extport_var"] = n_spec_extport
    source_counts["spec_circled_ic"] = n_spec_circled_ic
    source_counts["spec_erased_badge_hn"] = n_spec_hn

    # 4. Patched `synth_dataset` scenes for rare classes absent in tiles_1000_gt (`pjf`, `pmos`, `voltage`, `antenna`)
    print("[Build v8] Step 4/5: Generating patched 26-class rare-class synth scenes...")
    archs = ["pioneer", "yamaha", "mixed_dense", "classic_gif"]
    synth_tasks: List[Tuple[int, str, str, str]] = [
        (seed + 60000 + i, str(out_dir / "images/train" / f"syn8_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"syn8_tr_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_synth_rare)
    ] + [
        (seed + 70000 + i, str(out_dir / "images/val" / f"syn8_va_{i:04d}.png"), str(out_dir / "labels/val" / f"syn8_va_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_synth_val - n_synth_val // 2)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_patched_synth, synth_tasks, chunksize=6):
            pass
    source_counts["synth_rare26_train"] = n_synth_rare

    # 5. Coil-specialist synthetic scenes (compact + realistic long 140-440px multi-tap power/IF transformers!)
    print(f"[Build v8] Step 5/5: Generating {n_spec_coil}+{n_spec_long_coil} train and {n_spec_coil_val}+{n_spec_long_coil_val} val coil-specialist scenes...")
    coil_spec_tasks: List[Tuple[int, str, str, Optional[str]]] = [
        (seed + 80000 + i, str(out_dir / "images/train" / f"spec_coil_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_coil_tr_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_spec_coil)
    ] + [
        (seed + 90000 + i, str(out_dir / "images/val" / f"spec_coil_va_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_coil_va_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_spec_coil_val)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_coil_specialist, coil_spec_tasks, chunksize=6):
            pass
    long_coil_tasks: List[Tuple[int, str, str]] = [
        (seed + 95000 + i, str(out_dir / "images/train" / f"spec_longcoil_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_longcoil_tr_{i:04d}.txt"))
        for i in range(n_spec_long_coil)
    ] + [
        (seed + 99000 + i, str(out_dir / "images/val" / f"spec_longcoil_va_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_longcoil_va_{i:04d}.txt"))
        for i in range(n_spec_long_coil_val)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_long_coil_specialist, long_coil_tasks, chunksize=6):
            pass
    source_counts["spec_coil_train"] = n_spec_coil
    source_counts["spec_coil_val"] = n_spec_coil_val
    source_counts["spec_long_coil_train"] = n_spec_long_coil
    source_counts["spec_long_coil_val"] = n_spec_long_coil_val

    write_data_yaml(out_dir)

    print("[Build v8] Running strict post-build zero-leakage & integrity audit...")
    audit = verify_dataset_v8(out_dir, guards)
    audit["source_counts"] = dict(source_counts)
    audit["hn_stats"] = hn_stats
    audit["excluded_train_tile_ids"] = excluded_train_ids
    audit["excluded_val_coil_bench_tile_ids"] = excluded_val_cb_ids
    audit["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "dataset_summary.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print(f"\n[Build v8 Done] passed={audit['passed']} train={audit['train_images']} val={audit['val_images']} "
          f"train_empty={audit['train_empty_images']} leak_hits={audit['train_leak_hits']} val_leak={audit['val_eval_leak_hits']} "
          f"bad_lines={audit['bad_label_lines']} ({audit['elapsed_s']}s)")
    print(f"Ind pin counts: train={audit['ind_pin_counts_train']}  val={audit['ind_pin_counts_val']}")
    print(f"Ind rotations : train={audit['ind_rot_counts_train']}  val={audit['ind_rot_counts_val']}")
    print("Per-class train / val counts:")
    for i, nm in enumerate(CLASS_NAMES):
        print(f"  {i:2d} {nm:12s}: train={audit['class_counts_train'][str(i)]:6d}  val={audit['class_counts_val'][str(i)]:5d}")
    if not audit["passed"]:
        raise RuntimeError(f"Dataset v8 audit FAILED: {audit['errors']}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free 26-class YOLOv11n-Pose v8 dataset from tiles_1000_gt.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--spec-crystal", type=int, default=280)
    ap.add_argument("--spec-bridge", type=int, default=80)
    ap.add_argument("--spec-extport", type=int, default=120)
    ap.add_argument("--spec-circled-ic", type=int, default=160)
    ap.add_argument("--spec-hn", type=int, default=110)
    ap.add_argument("--spec-coil", type=int, default=200)
    ap.add_argument("--spec-coil-val", type=int, default=16)
    ap.add_argument("--spec-long-coil", type=int, default=240)
    ap.add_argument("--spec-long-coil-val", type=int, default=20)
    ap.add_argument("--synth-rare", type=int, default=240)
    ap.add_argument("--synth-val", type=int, default=44)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=8080)
    args = ap.parse_args()
    build_dataset_v8(
        args.out,
        n_spec_crystal=args.spec_crystal,
        n_spec_bridge=args.spec_bridge,
        n_spec_extport=args.spec_extport,
        n_spec_circled_ic=args.spec_circled_ic,
        n_spec_hn=args.spec_hn,
        n_spec_coil=args.spec_coil,
        n_spec_coil_val=args.spec_coil_val,
        n_spec_long_coil=args.spec_long_coil,
        n_spec_long_coil_val=args.spec_long_coil_val,
        n_synth_rare=args.synth_rare,
        n_synth_val=args.synth_val,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
