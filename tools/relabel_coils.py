#!/usr/bin/env python3
"""
Targeted Real-Tile Coil & Transformer Relabeling (`tools/relabel_coils.py`).

Identifies ALL tiles containing `ind` (class 3) or `transformer` (class 4) across:
  1. `training/tiles_1000_gt`    (`labels/*.json`, `oracle/*.json`, `yolo/{train,val,eval}/labels/*.txt`, `manifest.json`)
  2. `training/new_brand_tiles`  (`annotations/*.json`, `labels/{train,val}/*.txt`)
  3. `training/multi_brand_tiles` (`annotations/*.json`, `labels_distilled/*.txt`)
  4. `training/yamaha_tiles`     (`annotations/*.json`, `labels_distilled/*.txt`)
  5. `training/check_set_v1`     (`annotations/*.json`, `manifest.json`, `resampled/manifest_*.json`)

NEVER modifies `training/golden_eval/` (frozen with SHA-256 checksums).

Strategy:
  - Preserves ALL non-coil components, texts, junctions, crossings, and non-coil YOLO lines
    byte-for-byte untouched.
  - Clusters nearby prior `ind`/`transformer` boxes per tile into high-resolution zoomed crops
    (upscaled to >= 768px for crisp loop & middle-tap visibility).
  - Queries Gemini via shared `training.pipeline.gemini_client.call_gemini_structured` using the
    registered `coil_winding_relabel` prompt to decompose every coil / transformer / IF can into
    independent per-winding `ind` boxes with `(p0, p1)`, explicit `loop_bulge_side` (`L`/`R`/`T`/`B`),
    and middle taps `(tap1, tap2)`.
  - Content-addressed disk cache under `training/coil_audit/relabel_cache/` makes reruns instant
    and deduplicates identical images shared between `yamaha_tiles` and `multi_brand_tiles`.
  - Canonicalizes `(p0, p1)` + `(tap1, tap2)` against `loop_bulge_side` (followed by automated
    pixel bulge-side verification via `tools/verify_coil_orientation.py --fix`).

Usage:
  ./.venv/bin/python tools/relabel_coils.py --dry-run
  ./.venv/bin/python tools/relabel_coils.py --limit 8 --workers 6
  ./.venv/bin/python tools/relabel_coils.py --workers 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**32))

import cv2
import numpy as np
from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.label_tiles import to_oracle, yolo_lines  # noqa: E402
from tools.verify_coil_orientation import (  # noqa: E402
    IND_CLASS_ID,
    TRANSFORMER_CLASS_ID,
    _format_ind_yolo_line,
    bulge_side_from_p0_p1,
    canonicalize_from_bulge_side,
    order_taps_along_coil,
    resolve_image_path,
    rotation_from_p0_p1,
)
from training.pipeline.config import DEFAULT_GEMINI_MODEL, infer_brand_and_model  # noqa: E402
from training.pipeline.gemini_client import build_gemini_client, call_gemini_structured  # noqa: E402
from training.pipeline.prompts import render_prompt  # noqa: E402

CACHE_DIR = REPO / "training/coil_audit/relabel_cache"
PROMPT_CACHE_TAG = "coil_winding_relabel_v1"
GOLDEN_DIR = (REPO / "training/golden_eval").resolve()


def _frozen_golden_annotation_paths() -> set[Path]:
    """Return all resolved annotation file paths checksummed by frozen `training/golden_eval/manifest.json`."""
    mp = GOLDEN_DIR / "manifest.json"
    out: set[Path] = set()
    if not mp.is_file():
        return out
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        for t in data.get("tiles", []):
            ap = t.get("annotation_path")
            if ap:
                out.add((REPO / ap).resolve())
    except Exception:
        pass
    return out


FROZEN_GOLDEN_ANNS = _frozen_golden_annotation_paths()


# ---------------------------------------------------------------------------
# Structured Gemini Output Schema
# ---------------------------------------------------------------------------

class CoilTapOut(BaseModel):
    yx: List[int] = Field(description="[y, x] in 0..1000 crop coordinates where this middle tap exits the coil body.")
    exit_side: Literal["L", "R", "T", "B"] = Field(description="Side toward which this middle tap exits ('L', 'R', 'T', or 'B').")


class CoilWindingOut(BaseModel):
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] in 0..1000 crop coords: tight box around THIS single coil wire only.")
    axis: Literal["V", "H"] = Field(description="Main axis of this coil winding: 'V' (vertical) or 'H' (horizontal).")
    loop_bulge_side: Literal["L", "R", "T", "B"] = Field(description="Direction the semicircular coil loops bulge outward ('L'/'R' for V, 'T'/'B' for H).")
    p0_yx: List[int] = Field(description="[y, x] in 0..1000 crop coords of end lead p0 (ordered by right-hand rule matching loop_bulge_side).")
    p1_yx: List[int] = Field(description="[y, x] in 0..1000 crop coords of end lead p1 (ordered by right-hand rule matching loop_bulge_side).")
    taps: List[CoilTapOut] = Field(default_factory=list, description="Middle tap leads along the winding between p0 and p1 (0 for 2-pin, 1 for 3-pin, 2 for 4-pin).")
    refdes: Optional[str] = Field(default=None, description="Printed reference designator (e.g. 'L101', 'T102', 'IFT1'). Null if not printed.")
    value: Optional[str] = Field(default=None, description="Printed inductance/rating value if shown, else null.")
    part_number: Optional[str] = Field(default=None, description="Printed part number if shown, else null.")
    is_partial_on_border: bool = Field(default=False, description="True only if this winding is cut off by the tile/crop boundary.")
    replaces_hint_id: Optional[str] = Field(default=None, description="Hint ID ('H1', 'H2', ...) from EXISTING_MAGNETICS that this winding came from, or null.")
    confidence: Literal["high", "medium", "low"] = "high"
    notes: Optional[str] = Field(default=None, description="Short observation (e.g. 'left primary of T102, 4 loops bulging R, center tap L').")


class RejectedHintOut(BaseModel):
    hint_id: str = Field(description="Hint ID ('H1', ...) that is NOT a real coil/winding.")
    reason: str = Field(description="Why it is not a coil (e.g. 'pilot lamp', 'ceramic filter', 'capacitor', 'resistor').")


class CoilClusterRelabelResult(BaseModel):
    windings: List[CoilWindingOut] = Field(default_factory=list)
    rejected_hints: List[RejectedHintOut] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry & Clustering Helpers
# ---------------------------------------------------------------------------

def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _pad_box_px(b: Sequence[float], W: int, H: int) -> Tuple[float, float, float, float]:
    bw = max(1.0, b[2] - b[0])
    bh = max(1.0, b[3] - b[1])
    pad = min(220.0, max(110.0, 0.85 * max(bw, bh)))
    return (max(0.0, b[0] - pad), max(0.0, b[1] - pad), min(float(W), b[2] + pad), min(float(H), b[3] + pad))


@dataclass
class MagneticHint:
    hint_id: str
    prior_type: str
    bbox_norm: List[float]  # [x0, y0, x1, y1]
    refdes: Optional[str] = None
    value: Optional[str] = None
    part_number: Optional[str] = None
    orig_id: Optional[str] = None


@dataclass
class MagneticCluster:
    cluster_idx: int
    crop_xyxy_px: Tuple[int, int, int, int]
    core_xyxy_norm: Tuple[float, float, float, float]
    hints: List[MagneticHint]


def build_magnetic_clusters(hints: Sequence[MagneticHint], W: int, H: int) -> List[MagneticCluster]:
    """Group nearby magnetic hints into generously padded zoomed crops."""
    if not hints:
        return []
    n = len(hints)
    padded = [
        _pad_box_px([h.bbox_norm[0] * W, h.bbox_norm[1] * H, h.bbox_norm[2] * W, h.bbox_norm[3] * H], W, H)
        for h in hints
    ]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_overlap(padded[i], padded[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    clusters: List[MagneticCluster] = []
    for k, idxs in enumerate(sorted(groups.values(), key=lambda g: (hints[g[0]].bbox_norm[1], hints[g[0]].bbox_norm[0]))):
        sub_hints = [hints[i] for i in idxs]
        ux0 = min(h.bbox_norm[0] * W for h in sub_hints)
        uy0 = min(h.bbox_norm[1] * H for h in sub_hints)
        ux1 = max(h.bbox_norm[2] * W for h in sub_hints)
        uy1 = max(h.bbox_norm[3] * H for h in sub_hints)
        uw, uh = max(1.0, ux1 - ux0), max(1.0, uy1 - uy0)
        pad = min(240.0, max(120.0, 0.75 * max(uw, uh)))
        cx0 = max(0, int(math.floor(ux0 - pad)))
        cy0 = max(0, int(math.floor(uy0 - pad)))
        cx1 = min(W, int(math.ceil(ux1 + pad)))
        cy1 = min(H, int(math.ceil(uy1 + pad)))

        # Ensure minimum crop dimension >= 340px (bounded by image dims) for full context
        min_side = 340
        if cx1 - cx0 < min(min_side, W):
            need = min(min_side, W) - (cx1 - cx0)
            cx0 = max(0, cx0 - need // 2)
            cx1 = min(W, cx0 + min(min_side, W))
            cx0 = max(0, cx1 - min(min_side, W))
        if cy1 - cy0 < min(min_side, H):
            need = min(min_side, H) - (cy1 - cy0)
            cy0 = max(0, cy0 - need // 2)
            cy1 = min(H, cy0 + min(min_side, H))
            cy0 = max(0, cy1 - min(min_side, H))

        # If crop already covers >= 70% of a moderate-sized tile, use full tile
        crop_area = (cx1 - cx0) * (cy1 - cy0)
        if crop_area >= 0.70 * W * H and max(W, H) <= 1300:
            cx0, cy0, cx1, cy1 = 0, 0, W, H

        clusters.append(
            MagneticCluster(
                cluster_idx=k,
                crop_xyxy_px=(cx0, cy0, cx1, cy1),
                core_xyxy_norm=(ux0 / W, uy0 / H, ux1 / W, uy1 / H),
                hints=sub_hints,
            )
        )

    # If multiple clusters collapsed to the full tile, merge them cleanly into one cluster
    if len(clusters) > 1 and any(c.crop_xyxy_px == (0, 0, W, H) for c in clusters):
        all_h = list(hints)
        ux0 = min(h.bbox_norm[0] for h in all_h)
        uy0 = min(h.bbox_norm[1] for h in all_h)
        ux1 = max(h.bbox_norm[2] for h in all_h)
        uy1 = max(h.bbox_norm[3] for h in all_h)
        return [MagneticCluster(0, (0, 0, W, H), (ux0, uy0, ux1, uy1), all_h)]

    return clusters


# ---------------------------------------------------------------------------
# Gemini Cluster Call + Caching
# ---------------------------------------------------------------------------

_API_SEM = threading.Semaphore(12)
_STATS = Counter()
_STATS_LOCK = threading.Lock()


def _stat(k: str, n: int = 1) -> None:
    with _STATS_LOCK:
        _STATS[k] += n


def _encode_cluster_crop(img: np.ndarray, crop_xyxy: Tuple[int, int, int, int], target_min: int = 768, target_max: int = 1400) -> Tuple[bytes, int, int]:
    cx0, cy0, cx1, cy1 = crop_xyxy
    crop = img[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]
    longest = max(cw, ch)
    if longest < target_min:
        scale = target_min / float(max(1, longest))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif longest > target_max:
        scale = target_max / float(longest)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    eh, ew = crop.shape[:2]
    ok, enc = cv2.imencode(".png", crop)
    if not ok:
        raise RuntimeError("Failed to PNG-encode coil cluster crop")
    return enc.tobytes(), ew, eh


def _relabel_cluster(
    img: np.ndarray,
    img_sha: str,
    model_name: str,
    cluster: MagneticCluster,
    *,
    force: bool = False,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> CoilClusterRelabelResult:
    H, W = img.shape[:2]
    cx0, cy0, cx1, cy1 = cluster.crop_xyxy_px
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)

    hints_payload = []
    for idx, h in enumerate(cluster.hints, start=1):
        # Convert tile-normalized box to 0..1000 crop coordinates [ymin, xmin, ymax, xmax]
        bx0 = _clamp01((h.bbox_norm[0] * W - cx0) / cw)
        by0 = _clamp01((h.bbox_norm[1] * H - cy0) / ch)
        bx1 = _clamp01((h.bbox_norm[2] * W - cx0) / cw)
        by1 = _clamp01((h.bbox_norm[3] * H - cy0) / ch)
        entry: Dict[str, Any] = {
            "hint_id": f"H{idx}",
            "prior_type": h.prior_type,
            "box_2d": [round(by0 * 1000), round(bx0 * 1000), round(by1 * 1000), round(bx1 * 1000)],
        }
        if h.refdes:
            entry["refdes"] = h.refdes
        if h.value:
            entry["value"] = h.value
        if h.part_number:
            entry["part_number"] = h.part_number
        hints_payload.append(entry)

    hints_json = json.dumps(hints_payload, separators=(",", ":"), ensure_ascii=False)
    cache_key_raw = f"{PROMPT_CACHE_TAG}|{gemini_model}|{img_sha}|{cx0},{cy0},{cx1},{cy1}|{hints_json}"
    cache_hash = hashlib.sha1(cache_key_raw.encode("utf-8")).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{cache_hash}.json"

    if cache_path.is_file() and not force:
        try:
            _stat("cache_hit")
            return CoilClusterRelabelResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    png_bytes, ew, eh = _encode_cluster_crop(img, cluster.crop_xyxy_px)
    prompt = render_prompt(
        "coil_winding_relabel",
        w=ew,
        h=eh,
        model=model_name,
        existing_magnetics=hints_json,
    )

    client = build_gemini_client(timeout_ms=120_000)
    with _API_SEM:
        res = call_gemini_structured(
            prompt,
            png_bytes,
            CoilClusterRelabelResult,
            model=gemini_model,
            thinking="medium",
            resolution="ultra_high",
            client=client,
        )
    _stat("api_call")

    # Guard against empty collapse (0 windings AND 0 rejections when hints were given): retry once at high thinking
    if not res.windings and not res.rejected_hints and cluster.hints:
        _stat("empty_retry")
        with _API_SEM:
            res = call_gemini_structured(
                prompt,
                png_bytes,
                CoilClusterRelabelResult,
                model=gemini_model,
                thinking="high",
                resolution="ultra_high",
                client=client,
            )
        _stat("api_call")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(res.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(cache_path)
    return res


def _clean_str(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s2 = str(s).strip()
    if not s2 or s2.lower() == "null":
        return None
    return s2


def _parse_cluster_windings(
    res: CoilClusterRelabelResult,
    cluster: MagneticCluster,
    W: int,
    H: int,
) -> List[Dict[str, Any]]:
    """Map Gemini crop-space windings back to tile-normalized canonical `ind` dicts."""
    cx0, cy0, cx1, cy1 = cluster.crop_xyxy_px
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    hint_by_local = {f"H{idx}": h for idx, h in enumerate(cluster.hints, start=1)}

    def _pt_from_crop(yx: Sequence[int]) -> Optional[Tuple[float, float]]:
        if not yx or len(yx) != 2:
            return None
        gx = _clamp01(float(yx[1]) / 1000.0)
        gy = _clamp01(float(yx[0]) / 1000.0)
        tx = _clamp01((gx * cw + cx0) / float(W))
        ty = _clamp01((gy * ch + cy0) / float(H))
        return (tx, ty)

    out: List[Dict[str, Any]] = []
    for w_out in res.windings:
        if not w_out.box_2d or len(w_out.box_2d) != 4:
            continue
        gy0, gx0, gy1, gx1 = [_clamp01(float(v) / 1000.0) for v in w_out.box_2d]
        gx0, gx1 = sorted((gx0, gx1))
        gy0, gy1 = sorted((gy0, gy1))
        bx0 = _clamp01((gx0 * cw + cx0) / float(W))
        by0 = _clamp01((gy0 * ch + cy0) / float(H))
        bx1 = _clamp01((gx1 * cw + cx0) / float(W))
        by1 = _clamp01((gy1 * ch + cy0) / float(H))
        if (bx1 - bx0) * W < 5.0 or (by1 - by0) * H < 5.0:
            continue

        p0 = _pt_from_crop(w_out.p0_yx)
        p1 = _pt_from_crop(w_out.p1_yx)
        if p0 is None or p1 is None or math.hypot((p1[0] - p0[0]) * W, (p1[1] - p0[1]) * H) < 4.0:
            # Synthesize fallback end leads along the declared axis/spine
            if w_out.axis == "V":
                sx = bx0 if w_out.loop_bulge_side == "R" else bx1
                p0, p1 = (sx, by0), (sx, by1)
            else:
                sy = by0 if w_out.loop_bulge_side == "B" else by1
                p0, p1 = (bx0, sy), (bx1, sy)

        # Parse and sanitize middle taps (must lie strictly between p0 and p1, not on the ends!)
        raw_taps: List[Tuple[float, float]] = []
        vx, vy = (p1[0] - p0[0]) * W, (p1[1] - p0[1]) * H
        chord_px = max(1.0, math.hypot(vx, vy))
        for tap in w_out.taps:
            tpt = _pt_from_crop(tap.yx)
            if tpt is None:
                continue
            proj = ((tpt[0] - p0[0]) * W * vx + (tpt[1] - p0[1]) * H * vy) / (chord_px * chord_px)
            d_p0 = math.hypot((tpt[0] - p0[0]) * W, (tpt[1] - p0[1]) * H)
            d_p1 = math.hypot((tpt[0] - p1[0]) * W, (tpt[1] - p1[1]) * H)
            # Filter out bogus taps sitting right on top of p0 or p1
            if proj < 0.08 or proj > 0.92 or d_p0 < max(4.0, 0.10 * chord_px) or d_p1 < max(4.0, 0.10 * chord_px):
                continue
            # Deduplicate near-identical taps
            if any(math.hypot((tpt[0] - ot[0]) * W, (tpt[1] - ot[1]) * H) < max(4.0, 0.08 * chord_px) for ot in raw_taps):
                continue
            raw_taps.append(tpt)

        # Enforce right-hand rule from explicit loop_bulge_side and sort taps along p0 -> p1
        bulge_side = w_out.loop_bulge_side
        # Sanity check bulge_side matches axis (V -> L/R, H -> T/B)
        is_vert = abs((p1[1] - p0[1]) * H) >= abs((p1[0] - p0[0]) * W)
        if is_vert and bulge_side not in ("L", "R"):
            bulge_side = bulge_side_from_p0_p1(p0, p1)
        elif not is_vert and bulge_side not in ("T", "B"):
            bulge_side = bulge_side_from_p0_p1(p0, p1)

        p0, p1, sorted_taps, _ = canonicalize_from_bulge_side(p0, p1, bulge_side, raw_taps)
        extra_taps = max(0, len(sorted_taps) - 2)
        if extra_taps > 0:
            _stat("windings_5plus_pins")
        kept_taps = sorted_taps[:2]

        # Ensure bbox contains p0, p1, and visible taps (required by YOLO-Pose)
        b = [bx0, by0, bx1, by1]
        for pt in [p0, p1, *kept_taps]:
            b = [min(b[0], pt[0]), min(b[1], pt[1]), max(b[2], pt[0]), max(b[3], pt[1])]

        src_hint = hint_by_local.get(w_out.replaces_hint_id or "")
        if src_hint is None and cluster.hints:
            # Geometrically match to the parent hint box containing this winding (handles split transformers!)
            w_area = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
            wcx_tmp, wcy_tmp = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            best_score = 0.0
            for cand_h in cluster.hints:
                hb = cand_h.bbox_norm
                ix = max(0.0, min(b[2], hb[2]) - max(b[0], hb[0]))
                iy = max(0.0, min(b[3], hb[3]) - max(b[1], hb[1]))
                cov = (ix * iy) / w_area
                ov = _box_iou(b, hb)
                sc = max(cov, ov)
                if sc > best_score:
                    best_score = sc
                    src_hint = cand_h
            if best_score < 0.25:
                # Fall back to nearest hint center within tight radius (0.06 norm)
                near_h = min(
                    cluster.hints,
                    key=lambda ch: math.hypot(0.5 * (ch.bbox_norm[0] + ch.bbox_norm[2]) - wcx_tmp, 0.5 * (ch.bbox_norm[1] + ch.bbox_norm[3]) - wcy_tmp),
                )
                nd = math.hypot(0.5 * (near_h.bbox_norm[0] + near_h.bbox_norm[2]) - wcx_tmp, 0.5 * (near_h.bbox_norm[1] + near_h.bbox_norm[3]) - wcy_tmp)
                src_hint = near_h if nd <= 0.06 else None
        rot = rotation_from_p0_p1(p0, p1)
        final_side = bulge_side_from_p0_p1(p0, p1)

        # Distance from winding center to cluster core (used for cross-cluster tie-breaking)
        wcx, wcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        c0, c1, c2, c3 = cluster.core_xyxy_norm
        dx_core = max(0.0, c0 - wcx, wcx - c2)
        dy_core = max(0.0, c1 - wcy, wcy - c3)
        core_dist = math.hypot(dx_core, dy_core)

        # Prefer already-audited prior refdes/value/part_number when present, else use Gemini's reading
        # (For split transformers, if Gemini read a distinct per-winding refdes like L1 vs L2, keep it!)
        g_ref = _clean_str(w_out.refdes)
        g_val = _clean_str(w_out.value)
        g_pn = _clean_str(w_out.part_number)
        refdes = (src_hint.refdes if src_hint and src_hint.refdes else None) or g_ref
        if g_ref and src_hint and src_hint.prior_type == "transformer" and g_ref != src_hint.refdes:
            refdes = g_ref
        value = (src_hint.value if src_hint and src_hint.value else None) or g_val
        part_number = (src_hint.part_number if src_hint and src_hint.part_number else None) or g_pn

        out.append(
            {
                "bbox_norm": [round(v, 4) for v in b],
                "p0_norm": (round(p0[0], 4), round(p0[1], 4)),
                "p1_norm": (round(p1[0], 4), round(p1[1], 4)),
                "taps_norm": [(round(tx, 4), round(ty, 4)) for tx, ty in kept_taps],
                "extra_tap_count": extra_taps,
                "loop_bulge_side": final_side,
                "rotation": rot,
                "refdes": refdes,
                "value": value,
                "part_number": part_number,
                "is_partial_on_border": bool(w_out.is_partial_on_border),
                "replaces_orig_id": src_hint.orig_id if src_hint else None,
                "confidence": w_out.confidence,
                "notes": w_out.notes,
                "core_dist": core_dist,
            }
        )
    return out


def _dedupe_windings(
    windings: List[Dict[str, Any]],
    non_coil_boxes: Sequence[Sequence[float]],
) -> List[Dict[str, Any]]:
    """Deduplicate cross-cluster overlapping windings and drop windings sitting on existing non-coil parts."""
    # Prefer windings closest to their originating cluster core, then higher confidence
    conf_rank = {"high": 0, "medium": 1, "low": 2}
    ordered = sorted(windings, key=lambda w: (w["core_dist"], conf_rank.get(w["confidence"], 1)))
    kept: List[Dict[str, Any]] = []
    for w in ordered:
        b = w["bbox_norm"]
        # Drop if heavily overlapping an already-kept non-coil component (e.g. cap inside IF can)
        if any(_box_iou(b, nb) >= 0.55 for nb in non_coil_boxes):
            _stat("dropped_non_coil_overlap")
            continue
        # Drop cross-cluster duplicate winding
        dup = False
        for o in kept:
            if _box_iou(b, o["bbox_norm"]) >= 0.42:
                dup = True
                break
        if dup:
            _stat("dropped_cluster_dup")
            continue
        kept.append(w)
    # Stable reading order (top-to-bottom, left-to-right)
    kept.sort(key=lambda w: (round(0.5 * (w["bbox_norm"][1] + w["bbox_norm"][3]) * 20), 0.5 * (w["bbox_norm"][0] + w["bbox_norm"][2])))
    return kept


def relabel_tile_windings(
    img_path: Path,
    model_name: str,
    hints: Sequence[MagneticHint],
    non_coil_boxes: Sequence[Sequence[float]],
    *,
    force: bool = False,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run clustered Gemini coil decomposition on one tile image and return `(windings, rejected_hints)`."""
    raw_bytes = img_path.read_bytes()
    img_sha = hashlib.sha256(raw_bytes).hexdigest()[:20]
    img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {img_path}")
    H, W = img.shape[:2]

    clusters = build_magnetic_clusters(hints, W, H)
    all_windings: List[Dict[str, Any]] = []
    all_rejected: List[Dict[str, Any]] = []

    for cl in clusters:
        res = _relabel_cluster(img, img_sha, model_name, cl, force=force, gemini_model=gemini_model)
        all_windings.extend(_parse_cluster_windings(res, cl, W, H))
        for rej in res.rejected_hints:
            all_rejected.append({"cluster": cl.cluster_idx, "hint_id": rej.hint_id, "reason": rej.reason})

    final_windings = _dedupe_windings(all_windings, non_coil_boxes)
    return final_windings, all_rejected


# ---------------------------------------------------------------------------
# Dataset Writers (Strict Preservation of Non-Coil Labels!)
# ---------------------------------------------------------------------------

def _apply_tiles1000_tile(
    label_path: Path,
    windings: List[Dict[str, Any]],
    rejected: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Update one `tiles_1000_gt/labels/<tid>.json` + `oracle/<tid>.json` + `yolo/<split>/labels/<tid>.txt`."""
    assert not label_path.resolve().is_relative_to(GOLDEN_DIR), "Refusing to touch golden_eval!"
    data = json.loads(label_path.read_text(encoding="utf-8"))
    tid = data["tile_id"]
    old_comps = data.get("components", [])

    preserved = [c for c in old_comps if c.get("type") not in ("ind", "transformer")]
    old_mags = [c for c in old_comps if c.get("type") in ("ind", "transformer")]
    old_mag_ids = {c["id"] for c in old_mags}

    # Build pin position lookup for all removed magnetic components (for geometric net remapping)
    old_pin_pos: Dict[str, Tuple[float, float, float]] = {}  # "E3.pri1" -> (x, y, diag)
    for c in old_mags:
        b = c["bbox_norm"]
        diag = max(0.03, math.hypot(b[2] - b[0], b[3] - b[1]))
        for p in c.get("pins", []):
            old_pin_pos[f"{c['id']}.{p['name']}"] = (float(p["x_norm"]), float(p["y_norm"]), diag)

    # Allocate IDs: keep ALL preserved non-coil IDs intact; reuse old magnetic IDs first, then fresh E{n}
    used_ids = {c["id"] for c in preserved}
    max_num = max((int(cid[1:]) for cid in (c["id"] for c in old_comps) if cid.startswith("E") and cid[1:].isdigit()), default=0)

    new_ind_comps: List[Dict[str, Any]] = []
    for w in windings:
        cand_id = w.get("replaces_orig_id")
        if cand_id and cand_id not in used_ids:
            cid = cand_id
        else:
            max_num += 1
            cid = f"E{max_num}"
        used_ids.add(cid)

        pins = [
            {"name": "p0", "x_norm": w["p0_norm"][0], "y_norm": w["p0_norm"][1]},
            {"name": "p1", "x_norm": w["p1_norm"][0], "y_norm": w["p1_norm"][1]},
        ]
        for idx, tpt in enumerate(w["taps_norm"][:2]):
            pins.append({"name": f"tap{idx + 1}", "x_norm": tpt[0], "y_norm": tpt[1]})

        new_ind_comps.append(
            {
                "id": cid,
                "type": "ind",
                "bbox_norm": w["bbox_norm"],
                "pins": pins,
                "refdes": w.get("refdes"),
                "value": w.get("value"),
                "part_number": w.get("part_number"),
                "label": None,
                "is_partial_on_border": bool(w.get("is_partial_on_border")),
                "plus_mark": None,
                "loop_bulge_side": w["loop_bulge_side"],
                "confidence": w.get("confidence", "high"),
                "agreed_by": "coil_relabel_v1",
                "verify": {"result": "coil_winding_relabel", "notes": (w.get("notes") or "")[:160]},
            }
        )

    # Remap nets touching old magnetic pins onto nearest new `ind` pins (leave all other net members untouched)
    new_pin_list: List[Tuple[str, float, float]] = [
        (f"{c['id']}.{p['name']}", float(p["x_norm"]), float(p["y_norm"]))
        for c in new_ind_comps
        for p in c["pins"]
    ]
    new_nets: List[Dict[str, Any]] = []
    for net in data.get("nets", []):
        mapped: List[str] = []
        for m in net.get("members", []):
            cid_m = m.split(".", 1)[0]
            if cid_m not in old_mag_ids:
                mapped.append(m)
                continue
            info = old_pin_pos.get(m)
            if info is not None and new_pin_list:
                ox, oy, diag = info
                best_ref, best_d = min(
                    ((ref, math.hypot(px - ox, py - oy)) for ref, px, py in new_pin_list),
                    key=lambda x: x[1],
                )
                if best_d <= max(0.055, 0.55 * diag):
                    mapped.append(best_ref)
        dedup_m = sorted(set(mapped))
        if len(dedup_m) >= 2:
            new_nets.append({"net_id": f"N{len(new_nets) + 1}", "members": dedup_m})

    # Re-link only texts whose owner_component_id pointed to a removed magnetic component
    for t in data.get("texts", []):
        if t.get("owner_component_id") in old_mag_ids:
            tb = t["bbox_norm"]
            tx, ty = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
            best_c = None
            best_d = 0.35
            for c in new_ind_comps:
                cb = c["bbox_norm"]
                d = math.hypot(0.5 * (cb[0] + cb[2]) - tx, 0.5 * (cb[1] + cb[3]) - ty)
                if d < best_d:
                    best_d = d
                    best_c = c
            t["owner_component_id"] = best_c["id"] if best_c else None

    data["components"] = preserved + new_ind_comps
    data["nets"] = new_nets
    data.setdefault("audit", {})["coil_relabel"] = {
        "prev_ind": sum(1 for c in old_mags if c["type"] == "ind"),
        "prev_transformer": sum(1 for c in old_mags if c["type"] == "transformer"),
        "new_ind": len(new_ind_comps),
        "rejected_hints": len(rejected),
    }

    label_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    # Regenerate YOLO .txt and oracle .json
    gt_root = label_path.parents[1]
    split = data.get("split", "train")
    yolo_p = gt_root / "yolo" / split / "labels" / f"{tid}.txt"
    yolo_p.parent.mkdir(parents=True, exist_ok=True)
    yolo_p.write_text("\n".join(yolo_lines(data)) + "\n", encoding="utf-8")

    oracle_p = gt_root / "oracle" / f"{tid}.json"
    oracle_p.parent.mkdir(parents=True, exist_ok=True)
    oracle_p.write_text(json.dumps(to_oracle(data), indent=1, ensure_ascii=False), encoding="utf-8")
    oracle_sha = hashlib.sha256(oracle_p.read_bytes()).hexdigest()

    return {
        "tile_id": tid,
        "n_components": len(data["components"]),
        "n_nets": len(new_nets),
        "annotation_sha256": oracle_sha,
        "prev_ind": sum(1 for c in old_mags if c["type"] == "ind"),
        "prev_transformer": sum(1 for c in old_mags if c["type"] == "transformer"),
        "new_ind": len(new_ind_comps),
    }


def _apply_distilled_tile(
    ann_path: Path,
    yolo_path: Path,
    windings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Update one distilled tile's `annotations/<tid>.json` and YOLO `.txt`, preserving all non-coil labels.
    Never modifies any annotation JSON checksummed by frozen `training/golden_eval/manifest.json`.
    """
    assert not ann_path.resolve().is_relative_to(GOLDEN_DIR), "Refusing to touch golden_eval!"
    is_frozen_golden = ann_path.resolve() in FROZEN_GOLDEN_ANNS
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    old_objs = ann.get("objects", [])
    prev_ind = sum(1 for o in old_objs if o.get("cls") == "ind")
    prev_xfmr = sum(1 for o in old_objs if o.get("cls") == "transformer")

    preserved_objs = [o for o in old_objs if o.get("cls") not in ("ind", "transformer")]
    new_ind_objs: List[Dict[str, Any]] = []
    for w in windings:
        b = w["bbox_norm"]
        taps = w["taps_norm"][:2]
        new_ind_objs.append(
            {
                "cls": "ind",
                "ymin": round(b[1] * 1000),
                "xmin": round(b[0] * 1000),
                "ymax": round(b[3] * 1000),
                "xmax": round(b[2] * 1000),
                "refdes": w.get("refdes"),
                "value": w.get("value"),
                "part_number": w.get("part_number"),
                "coil_has_middle_tap": len(taps) > 0,
                "coil_pin_count": 2 + len(taps),
                "loop_bulge_side": w["loop_bulge_side"],
                "rotation": w["rotation"],
                "p0": [w["p0_norm"][0], w["p0_norm"][1]],
                "p1": [w["p1_norm"][0], w["p1_norm"][1]],
                "taps": [[tx, ty] for tx, ty in taps],
            }
        )
    if not is_frozen_golden:
        ann["objects"] = preserved_objs + new_ind_objs
        ann_path.write_text(json.dumps(ann, indent=2, ensure_ascii=False), encoding="utf-8")

    # Preserve all non-coil YOLO lines verbatim; replace class 3 & class 4 lines with 4-kpt ind lines
    old_lines = [ln.strip() for ln in yolo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    kept_lines = [ln for ln in old_lines if int(ln.split()[0]) not in (IND_CLASS_ID, TRANSFORMER_CLASS_ID)]
    for w in windings:
        kept_lines.append(_format_ind_yolo_line(w["bbox_norm"], w["p0_norm"], w["p1_norm"], w["taps_norm"]))
    yolo_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    return {
        "tile_id": ann_path.stem,
        "prev_ind": prev_ind,
        "prev_transformer": prev_xfmr,
        "new_ind": len(new_ind_objs),
    }


def sync_check_set_v1() -> Dict[str, Any]:
    """
    Upgrade `training/check_set_v1` so zero monolithic `transformer` elements remain,
    mapping each monolithic `transformer` onto its decomposed `ind` windings from
    `training/tiles_1000_gt/labels/<tid>.json` and updating `annotation_sha256` in
    `manifest.json` and `resampled/manifest_*.json`.
    """
    cs_root = REPO / "training/check_set_v1"
    man_p = cs_root / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    t1k_labels = REPO / "training/tiles_1000_gt/labels"

    prev_ind = prev_xfmr = new_ind_added = 0
    sha_by_tid: Dict[str, str] = {}
    tiles_updated = 0

    for entry in man.get("tiles", []):
        tid = entry["tile_id"]
        ann_p = REPO / entry["annotation_path"]
        data = json.loads(ann_p.read_text(encoding="utf-8"))
        elems = data.get("elements", [])
        xfmrs = [e for e in elems if e.get("type") == "transformer"]
        prev_ind += sum(1 for e in elems if e.get("type") == "ind")
        prev_xfmr += len(xfmrs)
        if not xfmrs:
            sha_by_tid[tid] = hashlib.sha256(ann_p.read_bytes()).hexdigest()
            continue

        # Load relabeled tiles_1000_gt label for the exact same tile
        t1k_p = t1k_labels / f"{tid}.json"
        t1k = json.loads(t1k_p.read_text(encoding="utf-8"))
        t1k_inds = [c for c in t1k.get("components", []) if c.get("type") == "ind"]

        max_num = max((int(e["id"][1:]) for e in elems if e["id"].startswith("E") and e["id"][1:].isdigit()), default=0)
        used_t1k_idx: set[int] = set()
        new_elems: List[Dict[str, Any]] = []
        # old_xfmr_id -> list of (new_elem_id, cx, cy, is_left_or_top_first)
        xfmr_splits: Dict[str, List[Tuple[str, float, float]]] = {}

        # Match existing non-transformer ind elements in check_set_v1 to t1k_inds so we don't steal them
        for e in elems:
            if e.get("type") == "ind":
                ex, ey = float(e["cx_norm"]), float(e["cy_norm"])
                best_i, best_d = None, 0.08
                for i, c in enumerate(t1k_inds):
                    if i in used_t1k_idx:
                        continue
                    cb = c["bbox_norm"]
                    d = math.hypot(0.5 * (cb[0] + cb[2]) - ex, 0.5 * (cb[1] + cb[3]) - ey)
                    if d < best_d:
                        best_d, best_i = d, i
                if best_i is not None:
                    used_t1k_idx.add(best_i)

        for e in elems:
            if e.get("type") != "transformer":
                new_elems.append(e)
                continue
            ex, ey = float(e["cx_norm"]), float(e["cy_norm"])
            want_k = int(e.get("winding_count") or 2)
            # Find all unmatched t1k_inds clustered around (ex, ey)
            cands = []
            for i, c in enumerate(t1k_inds):
                if i in used_t1k_idx:
                    continue
                cb = c["bbox_norm"]
                cx, cy = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
                d = math.hypot(cx - ex, cy - ey)
                if d <= 0.14:
                    cands.append((d, i, c, cx, cy))
            cands.sort(key=lambda x: x[0])
            # Take up to max(want_k, len within 0.09)
            picked = [c for c in cands if c[0] <= 0.095] or cands[: max(1, want_k)]
            # Order windings left-to-right (primary first), then top-to-bottom
            picked.sort(key=lambda x: (round(x[3], 2), x[4]))

            if not picked:
                # Fallback: convert in-place to ind
                e_copy = dict(e)
                e_copy["type"] = "ind"
                e_copy["winding_count"] = None
                new_elems.append(e_copy)
                xfmr_splits[e["id"]] = [(e["id"], ex, ey)]
                new_ind_added += 1
                continue

            split_list: List[Tuple[str, float, float]] = []
            for wi, (_, idx_c, c, cx, cy) in enumerate(picked):
                used_t1k_idx.add(idx_c)
                if wi == 0:
                    nid = e["id"]
                else:
                    max_num += 1
                    nid = f"E{max_num}"
                new_elems.append(
                    {
                        "id": nid,
                        "type": "ind",
                        "refdes": c.get("refdes") or e.get("refdes"),
                        "value": c.get("value") or e.get("value"),
                        "part_number": c.get("part_number") or e.get("part_number"),
                        "cx_norm": round(cx, 4),
                        "cy_norm": round(cy, 4),
                        "bbox_norm": c["bbox_norm"],
                        "is_partial_on_border": bool(c.get("is_partial_on_border") or e.get("is_partial_on_border")),
                        "winding_count": None,
                        "confidence": c.get("confidence") or e.get("confidence", "high"),
                    }
                )
                split_list.append((nid, cx, cy))
                new_ind_added += 1
            xfmr_splits[e["id"]] = split_list

        # Update connections referencing split transformer IDs using pri/sec pin_details
        new_conns: List[Dict[str, Any]] = []
        for conn in data.get("connections", []):
            members = list(conn.get("members", []))
            pin_details = list(conn.get("pin_details", []))
            updated_members: List[str] = []
            updated_details: List[str] = []

            # Map pin_details first when present
            remapped_xids: Dict[str, List[str]] = {}
            for pd in pin_details:
                cid_pd, _, pname = pd.partition(".")
                if cid_pd not in xfmr_splits:
                    updated_details.append(pd)
                    continue
                splits = xfmr_splits[cid_pd]
                pl = pname.lower()
                if len(splits) >= 2 and (pl.startswith("sec") or pl.startswith("s")):
                    target_id = splits[1][0]
                elif len(splits) >= 3 and (pl.startswith("ter") or pl.startswith("t3")):
                    target_id = splits[2][0]
                else:
                    target_id = splits[0][0]
                updated_details.append(f"{target_id}.{pname}" if pname else target_id)
                remapped_xids.setdefault(cid_pd, []).append(target_id)

            for m in members:
                if m not in xfmr_splits:
                    updated_members.append(m)
                else:
                    targets = remapped_xids.get(m) or [xfmr_splits[m][0][0]]
                    updated_members.extend(targets)

            new_conns.append(
                {
                    "net_id": conn["net_id"],
                    "members": sorted(set(updated_members)),
                    "pin_details": updated_details,
                }
            )

        data["elements"] = new_elems
        data["connections"] = new_conns
        ann_p.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        sha_by_tid[tid] = hashlib.sha256(ann_p.read_bytes()).hexdigest()
        tiles_updated += 1

    # Sync annotation_sha256 in check_set_v1/manifest.json + resampled manifests
    for mp in [man_p, *sorted((cs_root / "resampled").glob("manifest_*.json"))]:
        m = json.loads(mp.read_text(encoding="utf-8"))
        for t in m.get("tiles", []):
            if t["tile_id"] in sha_by_tid:
                t["annotation_sha256"] = sha_by_tid[t["tile_id"]]
        mp.write_text(json.dumps(m, indent=1), encoding="utf-8")

    return {
        "tiles_updated": tiles_updated,
        "prev_ind": prev_ind,
        "prev_transformer": prev_xfmr,
        "new_ind_from_transformers": new_ind_added,
    }


# ---------------------------------------------------------------------------
# Job Collector across All 4 Active Datasets
# ---------------------------------------------------------------------------

@dataclass
class TileJob:
    dataset: str
    tile_id: str
    img_path: Path
    model_name: str
    hints: List[MagneticHint]
    non_coil_boxes: List[List[float]]
    label_path: Path
    yolo_path: Optional[Path] = None


def collect_jobs(datasets: Sequence[str]) -> List[TileJob]:
    jobs: List[TileJob] = []

    if "tiles_1000_gt" in datasets:
        gt_root = REPO / "training/tiles_1000_gt"
        for lp in sorted((gt_root / "labels").glob("*.json")):
            data = json.loads(lp.read_text(encoding="utf-8"))
            comps = data.get("components", [])
            mags = [c for c in comps if c.get("type") in ("ind", "transformer")]
            if not mags:
                continue
            img_p = resolve_image_path(data["image_path"])
            if img_p is None:
                raise FileNotFoundError(f"Missing tiles_1000_gt image: {data['image_path']}")
            hints = [
                MagneticHint(
                    hint_id=f"H{i + 1}",
                    prior_type=c["type"],
                    bbox_norm=list(c["bbox_norm"]),
                    refdes=c.get("refdes"),
                    value=c.get("value"),
                    part_number=c.get("part_number"),
                    orig_id=c["id"],
                )
                for i, c in enumerate(mags)
            ]
            non_coil = [list(c["bbox_norm"]) for c in comps if c.get("type") not in ("ind", "transformer")]
            jobs.append(
                TileJob(
                    dataset="tiles_1000_gt",
                    tile_id=data["tile_id"],
                    img_path=img_p,
                    model_name=data.get("model_name") or "vintage",
                    hints=hints,
                    non_coil_boxes=non_coil,
                    label_path=lp,
                )
            )

    distilled_specs = [
        ("new_brand_tiles", ["labels/train", "labels/val"]),
        ("multi_brand_tiles", ["labels_distilled"]),
        ("yamaha_tiles", ["labels_distilled"]),
    ]
    for ds_name, yolo_subs in distilled_specs:
        if ds_name not in datasets:
            continue
        ds_root = REPO / "training" / ds_name
        man = json.loads((ds_root / "manifest.json").read_text(encoding="utf-8"))
        by_id = {t["tile_id"]: t for t in man.get("tiles", [])}
        for ap in sorted((ds_root / "annotations").glob("*.json")):
            tid = ap.stem
            ann = json.loads(ap.read_text(encoding="utf-8"))
            objs = ann.get("objects", [])
            mags = [o for o in objs if o.get("cls") in ("ind", "transformer")]
            if not mags:
                continue
            # Locate corresponding YOLO .txt
            yolo_p = None
            for sub in yolo_subs:
                cand = ds_root / sub / f"{tid}.txt"
                if cand.is_file():
                    yolo_p = cand
                    break
            if yolo_p is None:
                raise FileNotFoundError(f"Missing YOLO txt for {ds_name}/{tid}")
            tinfo = by_id.get(tid, {})
            ip = tinfo.get("image_path")
            img_p = resolve_image_path(ip, f"training/{ds_name}") if ip else None
            if img_p is None:
                for cand in (f"images/{tid}.png", f"images/train/{tid}.png", f"images/val/{tid}.png"):
                    img_p = resolve_image_path(cand, f"training/{ds_name}")
                    if img_p is not None:
                        break
            if img_p is None:
                raise FileNotFoundError(f"Missing image for {ds_name}/{tid}")

            _, _, _, inferred_model = infer_brand_and_model(
                schematic_id=tinfo.get("schematic_id"),
                source_schematic=tinfo.get("source_schematic") or man.get("source_schematic"),
                tile_id=tid,
                model_name=tinfo.get("model_name"),
            )
            hints = [
                MagneticHint(
                    hint_id=f"H{i + 1}",
                    prior_type=o["cls"],
                    bbox_norm=[
                        _clamp01(float(o["xmin"]) / 1000.0),
                        _clamp01(float(o["ymin"]) / 1000.0),
                        _clamp01(float(o["xmax"]) / 1000.0),
                        _clamp01(float(o["ymax"]) / 1000.0),
                    ],
                    refdes=o.get("refdes"),
                    value=o.get("value"),
                    part_number=o.get("part_number"),
                )
                for i, o in enumerate(mags)
            ]
            non_coil = [
                [
                    _clamp01(float(o["xmin"]) / 1000.0),
                    _clamp01(float(o["ymin"]) / 1000.0),
                    _clamp01(float(o["xmax"]) / 1000.0),
                    _clamp01(float(o["ymax"]) / 1000.0),
                ]
                for o in objs
                if o.get("cls") not in ("ind", "transformer")
            ]
            jobs.append(
                TileJob(
                    dataset=ds_name,
                    tile_id=tid,
                    img_path=img_p,
                    model_name=inferred_model or "vintage",
                    hints=hints,
                    non_coil_boxes=non_coil,
                    label_path=ap,
                    yolo_path=yolo_p,
                )
            )
    return jobs


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Targeted Gemini coil-winding relabeling across real datasets.")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["tiles_1000_gt", "new_brand_tiles", "multi_brand_tiles", "yamaha_tiles"],
        choices=["tiles_1000_gt", "new_brand_tiles", "multi_brand_tiles", "yamaha_tiles"],
    )
    ap.add_argument("--only", nargs="*", default=None, help="Restrict to specific tile_ids.")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N tiles (for pilot checks).")
    ap.add_argument("--workers", type=int, default=10, help="Parallel tiles in flight.")
    ap.add_argument("--api-concurrency", type=int, default=12, help="Max concurrent Gemini API requests.")
    ap.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    ap.add_argument("--force", action="store_true", help="Bypass cache and re-query Gemini.")
    ap.add_argument("--dry-run", action="store_true", help="Count tiles/hints/clusters without calling Gemini or writing.")
    ap.add_argument("--skip-check-set", action="store_true", help="Skip syncing check_set_v1 after tiles_1000_gt.")
    args = ap.parse_args()

    global _API_SEM
    _API_SEM = threading.Semaphore(max(1, args.api_concurrency))

    jobs = collect_jobs(args.datasets)
    if args.only:
        want = set(args.only)
        jobs = [j for j in jobs if j.tile_id in want]
    if args.limit > 0:
        jobs = jobs[: args.limit]

    if args.dry_run:
        by_ds = Counter(j.dataset for j in jobs)
        total_ind = sum(sum(1 for h in j.hints if h.prior_type == "ind") for j in jobs)
        total_xfmr = sum(sum(1 for h in j.hints if h.prior_type == "transformer") for j in jobs)
        total_clusters = 0
        unique_shas = set()
        for j in jobs:
            raw = j.img_path.read_bytes()
            unique_shas.add(hashlib.sha256(raw).hexdigest()[:16])
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            H, W = img.shape[:2]
            total_clusters += len(build_magnetic_clusters(j.hints, W, H))
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "total_jobs": len(jobs),
                    "unique_images": len(unique_shas),
                    "by_dataset": dict(by_ds),
                    "prior_ind": total_ind,
                    "prior_transformer": total_xfmr,
                    "total_clusters": total_clusters,
                },
                indent=2,
            )
        )
        return 0

    t0 = time.time()
    results_by_ds: Dict[str, List[Dict[str, Any]]] = {ds: [] for ds in args.datasets}
    t1k_manifest_updates: Dict[str, Dict[str, Any]] = {}
    failures: Dict[str, str] = {}

    def _run_one(job: TileJob) -> Dict[str, Any]:
        windings, rejected = relabel_tile_windings(
            job.img_path,
            job.model_name,
            job.hints,
            job.non_coil_boxes,
            force=args.force,
            gemini_model=args.model,
        )
        if job.dataset == "tiles_1000_gt":
            rec = _apply_tiles1000_tile(job.label_path, windings, rejected)
        else:
            assert job.yolo_path is not None
            rec = _apply_distilled_tile(job.label_path, job.yolo_path, windings)
        rec["dataset"] = job.dataset
        rec["rejected"] = len(rejected)
        rec["pin_counts"] = dict(Counter(2 + len(w["taps_norm"][:2]) for w in windings))
        return rec

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_run_one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            done += 1
            try:
                rec = f.result()
                results_by_ds[j.dataset].append(rec)
                if j.dataset == "tiles_1000_gt":
                    t1k_manifest_updates[j.tile_id] = rec
                if done % 15 == 0 or done == len(jobs):
                    el = time.time() - t0
                    eta = el / done * (len(jobs) - done) if done else 0.0
                    print(
                        f"[{done}/{len(jobs)}] fail={len(failures)} el={el:.1f}s eta={eta:.0f}s "
                        f"last={j.dataset}:{j.tile_id} ({rec['prev_ind']}i+{rec['prev_transformer']}t -> {rec['new_ind']}i)",
                        flush=True,
                    )
            except Exception as exc:
                failures[f"{j.dataset}:{j.tile_id}"] = f"{type(exc).__name__}: {str(exc)[:260]}"
                print(f"[FAIL {done}/{len(jobs)}] {j.dataset}:{j.tile_id}: {failures[f'{j.dataset}:{j.tile_id}']}", flush=True)
                traceback.print_exc(limit=3)

    # Update tiles_1000_gt/manifest.json with updated counts & oracle SHA-256s
    if t1k_manifest_updates:
        man_p = REPO / "training/tiles_1000_gt/manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        for t in man.get("tiles", []):
            upd = t1k_manifest_updates.get(t["tile_id"])
            if upd:
                t["n_components"] = upd["n_components"]
                t["n_nets"] = upd["n_nets"]
                t["annotation_sha256"] = upd["annotation_sha256"]
        man_p.write_text(json.dumps(man, indent=1), encoding="utf-8")

    cs_summary = None
    if not args.skip_check_set and "tiles_1000_gt" in args.datasets and not args.only and args.limit == 0:
        cs_summary = sync_check_set_v1()

    summary: Dict[str, Any] = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_jobs": len(jobs),
        "succeeded": sum(len(v) for v in results_by_ds.values()),
        "failed": len(failures),
        "failures": failures,
        "stats": dict(_STATS),
        "by_dataset": {},
        "check_set_v1": cs_summary,
    }
    for ds, recs in results_by_ds.items():
        if not recs:
            continue
        p_cnt: Counter = Counter()
        for r in recs:
            for k, v in r.get("pin_counts", {}).items():
                p_cnt[str(k)] += int(v)
        summary["by_dataset"][ds] = {
            "tiles": len(recs),
            "prev_ind": sum(r["prev_ind"] for r in recs),
            "prev_transformer": sum(r["prev_transformer"] for r in recs),
            "new_ind": sum(r["new_ind"] for r in recs),
            "rejected_hints": sum(r["rejected"] for r in recs),
            "pin_counts": dict(sorted(p_cnt.items())),
        }

    out_summary = REPO / "training/coil_audit/relabel_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
