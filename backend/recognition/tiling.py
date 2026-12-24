"""Unified 1-tile / N-tile planning, per-tile perception, and sheet stitching.

Provides the three core tiling primitives used by `backend.recognition.pipeline`:
  - `plan_tiles(ctx, img_shape, *, bgr=None, detector=None, force_tiled=False) -> TilePlan`
  - `perceive_tile(ctx, tile_spec, tile_bgr, ...) -> TileResult`
  - `perceive_tiles(ctx, plan, bgr, ...) -> List[TileResult]`
  - `stitch_tiles(ctx, tile_results, *, plan=None, bgr=None, img_meta=None) -> SheetState`

For normal/small/medium sheets (`max(h, w) <= config.large_sheet_min_px`), `plan_tiles`
returns a 1-tile plan and `stitch_tiles` performs a zero-cost passthrough into `SheetState`.
For large sheets (`> config.large_sheet_min_px`), `plan_tiles` builds the adaptive IC-aware
overlapping tile plan and `stitch_tiles` assembles the full-sheet working canvas,
deduplicating cross-seam elements, grounds, external ports, junctions, crossings, and tokens.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import logging
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.geometry import iou_cover_xywh
from backend.common.scale import (
    context_stroke_width,
    median_symbol_span,
    median_text_height,
    param as _sp,
    update_scale,
    use_scale,
)
from backend.ocr.engine import _get_ocr_worker_engines, use_ocr_engine
from backend.ocr.parts import _KNOWN_PART_HINTS
from backend.recognition.core import (
    CoordFrames,
    Element,
    Junction,
    Pin,
    SheetState,
    StageContext,
    TileFrame,
    TileMasks,
    TileResult,
    TileSpec,
)
from backend.recognition.ports import ExternalPort
from backend.recognition.stages import s1_scan, s2_ocr, s3_components, s4_outlines, s5_wires
from backend.vector_decomp.schema import AnnotatedTextToken, VectorGraph
from backend.vector_decomp.wire_repair import estimate_wire_stroke_width
from backend.vintage_library import GRID_SIZE
from backend.vision_model import tiler as _tiler_mod
from backend.vision_model.scale_norm import detector_input_rescale

_log = logging.getLogger(__name__)


def _snap(v: float, grid_step: int = GRID_SIZE) -> int:
    return int(round(v / grid_step) * grid_step)


@dataclass
class TilePlan:
    """Output of `plan_tiles`, covering both 1-tile and adaptive multi-tile plans."""

    native_w: int
    native_h: int
    tiles: List[TileSpec] = field(default_factory=list)
    is_tiled: bool = False
    resize_scale: float = 1.0
    grid_scale: float = 1.0
    estimated_symbol_px: float = 80.0
    dense_tile_frac: float = 0.0
    tile_size: int = 0
    overlap: float = 0.0
    rows: int = 1
    cols: int = 1
    total_tiles: int = 1
    active_tiles: int = 1
    skipped_tiles: int = 0
    skipped_ncb_tiles: int = 0
    ic_cores_px: List[Tuple[int, int, int, int]] = field(default_factory=list)
    coarse_ncb: List[Tuple[int, int, int, int]] = field(default_factory=list)
    raw_tiler_plan: Optional[Any] = None
    plan_time_s: float = 0.0

    @property
    def work_w(self) -> int:
        return self.native_w if self.resize_scale == 1.0 else max(1, int(round(self.native_w * self.resize_scale)))

    @property
    def work_h(self) -> int:
        return self.native_h if self.resize_scale == 1.0 else max(1, int(round(self.native_h * self.resize_scale)))


# ---------------------------------------------------------------------------
# Tile Planning Helpers
# ---------------------------------------------------------------------------


def _partition(starts: Sequence[int], size: int, total: int) -> List[Tuple[int, int]]:
    """Exact core partition [c0, c1) per start: cuts at the middle of each overlap band."""
    out: List[Tuple[int, int]] = []
    for i, s in enumerate(starts):
        c0 = 0 if i == 0 else (min(total, starts[i - 1] + size) + s) // 2
        c1 = total if i == len(starts) - 1 else (min(total, s + size) + starts[i + 1]) // 2
        out.append((c0, c1))
    return out


def _sheet_resize(bgr: np.ndarray, windows: Sequence[Any], tile: int, est_sym_px: float) -> Tuple[float, float]:
    """Sheet-level working resize: keep native R=1.0 whenever symbols are already >=34px."""
    if est_sym_px >= 34.0 or tile >= 1500:
        return 1.0, 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = (cv2.Canny(gray, 60, 160) > 0).astype(np.uint8)
    ii = cv2.integral(edges)
    dens: List[float] = []
    for win in windows:
        a = (win.x1 - win.x0) * (win.y1 - win.y0)
        s = ii[win.y1, win.x1] - ii[win.y0, win.x1] - ii[win.y1, win.x0] + ii[win.y0, win.x0]
        dens.append(float(s) / max(1, a))
    frac = float(np.mean([d > 0.105 for d in dens])) if dens else 0.0
    R = min(1.85, 1850.0 / tile) if (frac > 0.5 and tile < 1500) else 1.0
    return R, frac


def _merge_disjoint_rects(
    rects: Sequence[Tuple[int, int, int, int]],
    pad_merge: int = 24,
) -> List[Tuple[int, int, int, int]]:
    """Iteratively merge overlapping or nearly touching (<= pad_merge) rects until pairwise disjoint."""
    cur = list(rects)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        nxt: List[Tuple[int, int, int, int]] = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            x0, y0, x1, y1 = cur[i]
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                ox0, oy0, ox1, oy1 = cur[j]
                if x0 - pad_merge <= ox1 and ox0 - pad_merge <= x1 and y0 - pad_merge <= oy1 and oy0 - pad_merge <= y1:
                    x0, y0 = min(x0, ox0), min(y0, oy0)
                    x1, y1 = max(x1, ox1), max(y1, oy1)
                    used[j] = True
                    changed = True
            nxt.append((x0, y0, x1, y1))
        cur = nxt
    return cur


def _plan_dedicated_ic_cores(
    coarse_vr: Any,
    coarse_ncb: Sequence[Tuple[int, int, int, int]],
    inner_bx_px: Sequence[int],
    inner_by_px: Sequence[int],
    tile_size: int,
    est_sym: float,
    W: int,
    H: int,
) -> List[Tuple[int, int, int, int]]:
    """Find merged IC/op-amp detections crossing a core seam or oversized (>= 45% tile_size)."""
    if coarse_vr is None:
        return []
    raw_ics = [
        d
        for d in (getattr(coarse_vr, "detections", None) or ())
        if d.comp_type in ("ic", "opamp")
        and float(d.confidence) >= 0.55
        and not any(x0 <= d.cx <= x1 and y0 <= d.cy <= y1 for x0, y0, x1, y1 in coarse_ncb)
    ]
    if not raw_ics:
        return []

    merged = _tiler_mod.merge_collinear_ic_detections(raw_ics, 0, 0)
    other_pts = [
        (float(d.cx), float(d.cy))
        for d in (getattr(coarse_vr, "detections", None) or ())
        if d.comp_type not in ("ic", "opamp", "ext_port")
        and float(d.confidence) >= 0.35
        and not any(x0 <= d.cx <= x1 and y0 <= d.cy <= y1 for x0, y0, x1, y1 in coarse_ncb)
    ]

    cpad = max(56, int(round(0.75 * max(40.0, est_sym))))
    seam_guard = max(48, int(round(0.65 * max(40.0, est_sym))))
    raw_cores: List[Tuple[int, int, int, int]] = []
    for d in merged:
        bx, by, bw, bh = d.bbox
        ix0, iy0, ix1, iy1 = bx, by, bx + bw, by + bh
        if other_pts:
            near_r = max(480.0, 4.5 * max(bw, bh, est_sym))
            if not any(abs(ox - d.cx) <= near_r and abs(oy - d.cy) <= near_r for ox, oy in other_pts):
                continue
        crosses_x = any(ix0 - seam_guard < b < ix1 + seam_guard for b in inner_bx_px)
        crosses_y = any(iy0 - seam_guard < b < iy1 + seam_guard for b in inner_by_px)
        is_large = max(bw, bh) >= int(round(0.45 * tile_size))
        if crosses_x or crosses_y or is_large:
            raw_cores.append((max(0, ix0 - cpad), max(0, iy0 - cpad), min(W, ix1 + cpad), min(H, iy1 + cpad)))

    if not raw_cores:
        return []
    return _merge_disjoint_rects(raw_cores, pad_merge=max(32, int(round(0.5 * est_sym))))


def plan_tiles(
    ctx: StageContext,
    img_shape: Sequence[int],
    *,
    bgr: Optional[np.ndarray] = None,
    detector: Optional[Any] = None,
    force_tiled: bool = False,
) -> TilePlan:
    """Plan tile windows for an image of shape `(H, W[, C])`.

    - When `max(H, W) <= ctx.config.large_sheet_min_px` (and `not force_tiled`): returns a
      1-tile plan covering the full image with zero overlap.
    - When `max(H, W) > ctx.config.large_sheet_min_px` (or `force_tiled`): builds the
      adaptive IC-aware overlapping tile plan (or a pure geometric grid plan when `bgr` is
      omitted, e.g. in unit tests).
    """
    t0 = time.perf_counter()
    H, W = int(img_shape[0]), int(img_shape[1])
    cfg = ctx.config

    if not force_tiled and max(H, W) <= cfg.large_sheet_min_px:
        tf = TileFrame(tile_id="tile_r00_c00", x0=0, y0=0, w=W, h=H, resize_scale=1.0)
        spec = TileSpec(
            idx=0,
            tile_id="tile_r00_c00",
            frame=tf,
            core_px=(0, 0, W, H),
            is_ic_tile=False,
            seam_edges=(False, False, False, False),
            row=0,
            col=0,
            active=True,
        )
        ctx.frames = CoordFrames.from_config(
            W,
            H,
            cfg,
            resize_scale=1.0,
            grid_scale=cfg.grid_scale,
            page_rotation_deg=ctx.frames.page_rotation_deg if ctx.frames is not None else 0,
        )
        return TilePlan(
            native_w=W,
            native_h=H,
            tiles=[spec],
            is_tiled=False,
            resize_scale=1.0,
            grid_scale=cfg.grid_scale,
            estimated_symbol_px=cfg.ref_sym_px,
            tile_size=max(H, W),
            overlap=0.0,
            rows=1,
            cols=1,
            total_tiles=1,
            active_tiles=1,
            plan_time_s=time.perf_counter() - t0,
        )

    # Multi-tile path
    if bgr is None:
        # Pure geometric planning mode (no pixels supplied — e.g. fast unit tests)
        ts = min(max(H, W), int(cfg.tile_max_px))
        rows, cols, windows = _tiler_mod.compute_tile_windows(
            W, H, tile_size=ts, overlap=float(cfg.tile_overlap), id_prefix="tile"
        )
        xs = sorted({w.x0 for w in windows})
        ys = sorted({w.y0 for w in windows})
        core_x = dict(zip(xs, _partition(xs, min(ts, W), W)))
        core_y = dict(zip(ys, _partition(ys, min(ts, H), H)))
        specs: List[TileSpec] = []
        for win in windows:
            cx0, cx1 = core_x[win.x0]
            cy0, cy1 = core_y[win.y0]
            tf = TileFrame(
                tile_id=win.tile_id,
                x0=win.x0,
                y0=win.y0,
                w=win.x1 - win.x0,
                h=win.y1 - win.y0,
                resize_scale=1.0,
            )
            specs.append(
                TileSpec(
                    idx=len(specs),
                    tile_id=win.tile_id,
                    frame=tf,
                    core_px=(cx0, cy0, cx1, cy1),
                    is_ic_tile=False,
                    seam_edges=(win.x0 > 0, win.y0 > 0, win.x1 < W, win.y1 < H),
                    row=win.row,
                    col=win.col,
                    active=True,
                )
            )
        S = float(np.clip(80.0 / max(24.0, cfg.ref_sym_px), 0.75, 2.2))
        ctx.frames = CoordFrames.from_config(
            W,
            H,
            cfg,
            resize_scale=1.0,
            grid_scale=S,
            page_rotation_deg=ctx.frames.page_rotation_deg if ctx.frames is not None else 0,
        )
        return TilePlan(
            native_w=W,
            native_h=H,
            tiles=specs,
            is_tiled=True,
            resize_scale=1.0,
            grid_scale=S,
            estimated_symbol_px=cfg.ref_sym_px,
            tile_size=ts,
            overlap=float(cfg.tile_overlap),
            rows=rows,
            cols=cols,
            total_tiles=len(windows),
            active_tiles=len(specs),
            plan_time_s=time.perf_counter() - t0,
        )

    plan = _tiler_mod.estimate_symbol_scale_and_plan_tiles(
        bgr,
        detector,
        overlap=float(cfg.tile_overlap),
        min_tile_px=int(cfg.tile_min_px),
        max_tile_px=int(cfg.tile_max_px),
    )
    xs = sorted({w.x0 for w in plan.windows})
    ys = sorted({w.y0 for w in plan.windows})
    tw = min(plan.tile_size, W)
    th = min(plan.tile_size, H)
    core_x = dict(zip(xs, _partition(xs, tw, W)))
    core_y = dict(zip(ys, _partition(ys, th, H)))
    inner_bx_px = sorted(
        {c0 for c0, _ in core_x.values() if 0 < c0 < W} | {c1 for _, c1 in core_x.values() if 0 < c1 < W}
    )
    inner_by_px = sorted(
        {c0 for c0, _ in core_y.values() if 0 < c0 < H} | {c1 for _, c1 in core_y.values() if 0 < c1 < H}
    )

    active = [w for w in plan.windows if w.active]
    est_sym = float(plan.estimated_symbol_px or 80.0)
    R, dense_frac = _sheet_resize(bgr, active, plan.tile_size, est_sym)
    R_eff = R if abs(R - 1.0) > 0.02 else 1.0
    W_work = W if R_eff == 1.0 else max(1, int(round(W * R_eff)))
    H_work = H if R_eff == 1.0 else max(1, int(round(H * R_eff)))
    est_work = est_sym * R_eff
    S = float(np.clip(80.0 / max(24.0, est_work), 0.75, 2.2))

    # Fast coarse YOLO pre-scan: identifies non-circuit blocks AND seam-spanning / huge ICs
    coarse_vr = None
    coarse_ncb: List[Tuple[int, int, int, int]] = []
    ic_cores_px: List[Tuple[int, int, int, int]] = []
    if detector is not None and len(active) > 1:
        try:
            coarse_vr, plan = _tiler_mod.detect_large_schematic_tiled(bgr, detector, plan=plan)
            coarse_ncb = _tiler_mod.detect_non_circuit_blocks(plan, coarse_vr)
            ic_cores_px = _plan_dedicated_ic_cores(
                coarse_vr, coarse_ncb, inner_bx_px, inner_by_px, plan.tile_size, est_sym, W, H
            )
        except Exception as exc:
            ctx.degrade("plan_tiles", "coarse tiled vision pre-scan failed", exc=exc)
            coarse_vr = None
            coarse_ncb = []
            ic_cores_px = []

    tile_specs: List[TileSpec] = []
    skipped_ncb = 0
    for w in active:
        cx0, cx1 = core_x[w.x0]
        cy0, cy1 = core_y[w.y0]
        if coarse_ncb and any(
            bx0 <= w.x0 and by0 <= w.y0 and w.x1 <= bx1 and w.y1 <= by1 for bx0, by0, bx1, by1 in coarse_ncb
        ):
            skipped_ncb += 1
            continue
        if any(ix0 <= cx0 and iy0 <= cy0 and cx1 <= ix1 and cy1 <= iy1 for ix0, iy0, ix1, iy1 in ic_cores_px):
            continue
        tf = TileFrame(
            tile_id=w.tile_id,
            x0=w.x0,
            y0=w.y0,
            w=w.x1 - w.x0,
            h=w.y1 - w.y0,
            resize_scale=R_eff,
        )
        tile_specs.append(
            TileSpec(
                idx=len(tile_specs),
                tile_id=w.tile_id,
                frame=tf,
                core_px=(cx0, cy0, cx1, cy1),
                is_ic_tile=False,
                seam_edges=(w.x0 > 0, w.y0 > 0, w.x1 < W, w.y1 < H),
                row=w.row,
                col=w.col,
                ink_density=float(w.ink_density),
                edge_density=float(w.edge_density),
                active=True,
            )
        )

    ic_pad = max(240, int(round(3.2 * est_sym)))
    for k, (cx0, cy0, cx1, cy1) in enumerate(ic_cores_px):
        pad_x = min(ic_pad, max(160, (2120 - (cx1 - cx0)) // 2)) if (cx1 - cx0) < 2120 else 120
        pad_y = min(ic_pad, max(160, (2120 - (cy1 - cy0)) // 2)) if (cy1 - cy0) < 2120 else 120
        wx0, wy0 = max(0, cx0 - pad_x), max(0, cy0 - pad_y)
        wx1, wy1 = min(W, cx1 + pad_x), min(H, cy1 + pad_y)
        tid = f"ic_tile_{k:02d}"
        tf = TileFrame(
            tile_id=tid,
            x0=wx0,
            y0=wy0,
            w=wx1 - wx0,
            h=wy1 - wy0,
            resize_scale=R_eff,
        )
        tile_specs.append(
            TileSpec(
                idx=len(tile_specs),
                tile_id=tid,
                frame=tf,
                core_px=(cx0, cy0, cx1, cy1),
                is_ic_tile=True,
                seam_edges=(wx0 > 0, wy0 > 0, wx1 < W, wy1 < H),
                active=True,
            )
        )

    ctx.frames = CoordFrames.from_config(
        W,
        H,
        cfg,
        resize_scale=R_eff,
        grid_scale=S,
        work_w=W_work,
        work_h=H_work,
        page_rotation_deg=ctx.frames.page_rotation_deg if ctx.frames is not None else 0,
    )

    return TilePlan(
        native_w=W,
        native_h=H,
        tiles=tile_specs,
        is_tiled=True,
        resize_scale=R_eff,
        grid_scale=S,
        estimated_symbol_px=est_sym,
        dense_tile_frac=dense_frac,
        tile_size=int(plan.tile_size),
        overlap=float(plan.overlap),
        rows=int(plan.rows),
        cols=int(plan.cols),
        total_tiles=int(plan.total_tiles),
        active_tiles=len(active),
        skipped_tiles=int(plan.skipped_count),
        skipped_ncb_tiles=int(skipped_ncb),
        ic_cores_px=ic_cores_px,
        coarse_ncb=coarse_ncb,
        raw_tiler_plan=plan,
        plan_time_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Per-Tile Perception (`s1..s3` + tile `s4_outlines` probs)
# ---------------------------------------------------------------------------


def _crop_core_mask(
    mask: Optional[np.ndarray],
    ly0: int,
    lx0: int,
    ch: int,
    cw: int,
) -> Optional[np.ndarray]:
    """Slice a tile mask to its exact core region; return None if empty."""
    if mask is None or ch <= 0 or cw <= 0:
        return None
    sub = mask[ly0 : ly0 + ch, lx0 : lx0 + cw]
    if sub.size == 0 or not np.any(sub):
        return None
    return np.ascontiguousarray(sub)


def perceive_tile(
    ctx: StageContext,
    tile_spec: TileSpec,
    tile_bgr: np.ndarray,
    *,
    is_tiled: bool = False,
    R_eff: float = 1.0,
    W_work: Optional[int] = None,
    H_work: Optional[int] = None,
    ocr_engine: Any = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> TileResult:
    """Execute perception stages `s1..s3` (+ tile `s4_outlines` 6-ch probs) on one tile.

    Returns a typed `TileResult`. For single-tile runs (`is_tiled=False`), attaches the
    zero-copy single-tile layer bundle on `_single_tile_bundle` for zero-cost passthrough
    in `stitch_tiles`.
    """
    t0 = time.perf_counter()

    if not is_tiled:
        cfg = ctx.config
        with ctx.stage("s1_scan"):
            sym_norm = s1_scan.compute_symbol_normalization(
                tile_bgr, cfg, get_detector_fn=get_detector_fn, ctx=ctx
            )
            pre_info: Dict[str, Any] = {}
            gray, binary, resize_scale, skew_deg, is_dense_sheet = s1_scan.preprocess_vintage_image(
                tile_bgr,
                cfg,
                scale_override=(sym_norm["factor"] if (sym_norm and sym_norm["applied"]) else None),
                info_out=pre_info,
            )
            nn_rescale = 1.0
            if sym_norm and sym_norm["applied"] and bool(_sp("symbol_norm_nn_native")):
                nn_rescale = float(pre_info.get("policy_scale", 1.0)) / max(1e-6, float(resize_scale))
                sym_norm["nn_rescale"] = round(nn_rescale, 4)
            h, w = binary.shape
            bgr_work = s1_scan.align_bgr_work(tile_bgr, (h, w), resize_scale, skew_deg)
            update_scale(stroke_w=context_stroke_width(binary))

        with detector_input_rescale(nn_rescale):
            with ctx.stage("s2_ocr"):
                bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
                sw = estimate_wire_stroke_width(bin_u8)
                text_layer = s2_ocr.extract_text_layer(
                    gray,
                    bin_u8,
                    bgr=bgr_work,
                    stroke_w=sw,
                    enable_ocr=bool(cfg.enable_ocr),
                    is_dense_sheet=is_dense_sheet,
                    min_wire_length=cfg.min_wire_length,
                    ctx=ctx,
                )
                update_scale(text_h=median_text_height(text_layer.tokens))

            with ctx.stage("s3_components"):
                bg_layer = s4_outlines.BackgroundLayer(
                    orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr_work, stroke_width=sw
                )
                comp_layer = s3_components.extract_components_layer(
                    bg_layer,
                    text_layer,
                    is_dense_sheet=is_dense_sheet,
                    use_vision_model=bool(cfg.use_vision_model),
                    enable_local_ocr=bool(cfg.enable_ocr),
                    is_tiled_crop=False,
                    seam_edges=None,
                    ctx=ctx,
                    get_detector_fn=get_detector_fn,
                )
                # Component-anchored OCR rescues + lightweight pre-wire type reconciliation
                # (full OCR value/RefDes association runs ONCE globally in Stage 7 `s7_values`).
                pre_annotated_counts: Optional[Tuple[int, int]] = None
                if cfg.enable_ocr and comp_layer.elements:
                    ordered_for_ocr = sorted(
                        [el for el in comp_layer.elements if el.comp_type != "ext_port"],
                        key=lambda e: (int(e.cy // 40), int(e.cx)),
                    )
                    pre_annotated_counts = s3_components.reconcile_pre_wire_ocr_types(
                        bg_layer,
                        text_layer,
                        comp_layer,
                        ordered_for_ocr,
                        is_dense_sheet=is_dense_sheet,
                        ctx=ctx,
                    )

        vres = comp_layer.vision_res
        res = TileResult(
            idx=tile_spec.idx,
            tile_id=tile_spec.tile_id,
            is_ic_tile=False,
            elements=list(comp_layer.elements),
            grounds=list(comp_layer.grounds),
            external_ports=list(comp_layer.external_ports),
            junctions=[
                Junction(x=j.x, y=j.y, kind=j.kind, confidence=j.confidence, source=j.source)
                for j in (list(comp_layer.dot_junctions) + list(comp_layer.t_junctions))
            ],
            crossings=[
                Junction(x=c.x, y=c.y, kind="crossing", confidence=c.confidence, source=c.source)
                for c in comp_layer.plain_crossings
            ],
            tokens=list(text_layer.tokens),
            masks=TileMasks(
                core_paste_xywh=(0, 0, w, h),
                no_text_core=text_layer.no_text_binary,
                dotted_core=bg_layer.dotted_mask,
                probs_core=bg_layer.neural_probs_u8,
            ),
            neural_outlines_used=bool(bg_layer.neural_outlines_used),
            resize_scale=float(resize_scale),
            dense=bool(is_dense_sheet),
            vision_detections=len(getattr(vres, "detections", []) or []) if vres is not None else 0,
            vision_junctions=len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
            vision_crossings=len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
            plus_marks=[dict(pm) for pm in (comp_layer.plus_marks or ())],
            plus_junctions_suppressed=int((comp_layer.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
            dotted_pixels_masked=int(np.count_nonzero(bg_layer.dotted_mask)),
            dotted_tracks=list(bg_layer.dotted_tracks or ()),
            dotted_counts=dict(bg_layer.counts_by_kind or {}),
            bg_healed=int(bg_layer.healed_intersections),
            text_pixels_masked=int(np.count_nonzero(text_layer.text_mask)),
            text_healed=int(text_layer.healed_intersections),
            stroke_width=float(bg_layer.stroke_width),
            vg_stroke_width=float(comp_layer.vector_graph.avg_stroke_width),
            runtime_s=round(time.perf_counter() - t0, 2),
        )
        # Non-field zero-copy passthrough bundle for single-tile stitch_tiles
        res._single_tile_bundle = {  # type: ignore[attr-defined]
            "bg_layer": bg_layer,
            "text_layer": text_layer,
            "comp_layer": comp_layer,
            "pre_annotated_counts": pre_annotated_counts,
            "skew_deg": skew_deg,
            "sym_norm": sym_norm,
            "orig_gray": gray,
            "orig_binary": binary,
            "bgr_work": bgr_work,
        }
        return res

    # Multi-tile worker perception (Layers 1-3 ONLY — zero per-tile wire tracing / routing)
    child_ctx = ctx if ctx.tile_spec is tile_spec else ctx.for_tile(tile_spec)
    tile_cfg = child_ctx.config
    W_w = int(W_work) if W_work is not None else max(1, int(round(tile_spec.x1 * R_eff)))
    H_w = int(H_work) if H_work is not None else max(1, int(round(tile_spec.y1 * R_eff)))

    with use_scale(), use_ocr_engine(ocr_engine):
        with child_ctx.stage("s1_scan"):
            gray, binary, rs, skew, dense = s1_scan.preprocess_vintage_image(
                tile_bgr, tile_cfg, scale_override=R_eff
            )
            h, w = binary.shape
            bgr_work = s1_scan.align_bgr_work(tile_bgr, (h, w), rs, skew)
            update_scale(stroke_w=context_stroke_width(binary))

        with child_ctx.stage("s2_ocr"):
            bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
            sw = estimate_wire_stroke_width(bin_u8)
            text = s2_ocr.extract_text_layer(
                gray,
                bin_u8,
                bgr=bgr_work,
                stroke_w=sw,
                enable_ocr=bool(tile_cfg.enable_ocr),
                is_dense_sheet=dense,
                min_wire_length=tile_cfg.min_wire_length,
                ctx=child_ctx,
            )
            update_scale(text_h=median_text_height(text.tokens))

        with child_ctx.stage("s3_components"):
            bg = s4_outlines.BackgroundLayer(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr_work, stroke_width=sw)
            comp = s3_components.extract_components_layer(
                bg,
                text,
                is_dense_sheet=dense,
                use_vision_model=bool(tile_cfg.use_vision_model),
                enable_local_ocr=bool(tile_cfg.enable_ocr),
                is_tiled_crop=True,
                seam_edges=tile_spec.seam_edges,
                ctx=child_ctx,
                get_detector_fn=get_detector_fn,
            )

            # Exact global & tile-local working core slice coordinates
            cx0, cy0, cx1, cy1 = tile_spec.core_px
            gx0 = max(0, min(W_w, int(round(cx0 * R_eff))))
            gy0 = max(0, min(H_w, int(round(cy0 * R_eff))))
            gx1 = max(gx0, min(W_w, int(round(cx1 * R_eff))))
            gy1 = max(gy0, min(H_w, int(round(cy1 * R_eff))))
            x0_w = int(round(tile_spec.x0 * R_eff))
            y0_w = int(round(tile_spec.y0 * R_eff))
            lx0 = max(0, min(w, gx0 - x0_w))
            ly0 = max(0, min(h, gy0 - y0_w))
            cw = max(0, min(gx1 - gx0, w - lx0))
            ch = max(0, min(gy1 - gy0, h - ly0))

            # Tile-local component-anchored OCR rescues + lightweight pre-wire type check
            # (full global RefDes/value association runs ONCE on the stitched sheet in s7_values).
            if tile_cfg.enable_ocr and comp.elements:
                circuit_els = [el for el in comp.elements if el.comp_type != "ext_port"]
                s3_components.reconcile_pre_wire_ocr_types(
                    bg,
                    text,
                    comp,
                    circuit_els,
                    is_dense_sheet=dense,
                    core_bbox_px=(lx0, ly0, lx0 + cw, ly0 + ch),
                    ctx=child_ctx,
                )

        # Strip single-hue colored annotations (magnetic grouping runs ONCE globally in s5_wires)
        wire_no_text_bin = s5_wires.strip_red_annotation_ink(text.no_text_binary, bg.orig_bgr, bg.stroke_width)

    vres = comp.vision_res
    plus_marks_global: List[Dict[str, Any]] = []
    for pm in comp.plus_marks or ():
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            gp = dict(pm)
            gp["x"] = round(tile_spec.x0 + float(pm["x"]) / rs, 1)
            gp["y"] = round(tile_spec.y0 + float(pm["y"]) / rs, 1)
            plus_marks_global.append(gp)

    dotted_tracks_global: List[Tuple[str, float, float, float]] = []
    for orient, coord, s0, s1 in bg.dotted_tracks or ():
        if orient == "H":
            dotted_tracks_global.append(
                ("H", tile_spec.y0 + float(coord) / rs, tile_spec.x0 + float(s0) / rs, tile_spec.x0 + float(s1) / rs)
            )
        else:
            dotted_tracks_global.append(
                ("V", tile_spec.x0 + float(coord) / rs, tile_spec.y0 + float(s0) / rs, tile_spec.y0 + float(s1) / rs)
            )

    no_text_core = (
        np.ascontiguousarray(wire_no_text_bin[ly0 : ly0 + ch, lx0 : lx0 + cw])
        if (ch > 0 and cw > 0)
        else None
    )
    dotted_core = _crop_core_mask(bg.dotted_mask, ly0, lx0, ch, cw)
    core_bar_core: Optional[np.ndarray] = None

    probs_core: Optional[np.ndarray] = None
    if bg.neural_probs_u8 is not None and ch > 0 and cw > 0 and h > 0 and w > 0:
        _, ph_t, pw_t = bg.neural_probs_u8.shape
        py0_c = max(0, min(ph_t - 1, int(round(ly0 * (float(ph_t) / float(h))))))
        py1_c = max(py0_c + 1, min(ph_t, int(round((ly0 + ch) * (float(ph_t) / float(h))))))
        px0_c = max(0, min(pw_t - 1, int(round(lx0 * (float(pw_t) / float(w))))))
        px1_c = max(px0_c + 1, min(pw_t, int(round((lx0 + cw) * (float(pw_t) / float(w))))))
        probs_core = np.ascontiguousarray(bg.neural_probs_u8[:, py0_c:py1_c, px0_c:px1_c])
    bg.neural_probs_u8 = None

    tile_res = TileResult(
        idx=tile_spec.idx,
        tile_id=tile_spec.tile_id,
        is_ic_tile=tile_spec.is_ic_tile,
        elements=list(comp.elements),
        grounds=list(comp.grounds),
        external_ports=list(comp.external_ports),
        junctions=[Junction.from_tuple(jt, kind="dot", source="fused") for jt in comp.junction_tuples],
        crossings=[Junction.from_tuple(ct, kind="crossing", source="fused") for ct in comp.crossing_tuples],
        tokens=list(text.tokens),
        masks=TileMasks(
            core_paste_xywh=(gx0, gy0, cw, ch),
            no_text_core=no_text_core,
            dotted_core=dotted_core,
            core_bar_core=core_bar_core,
            probs_core=probs_core,
        ),
        neural_outlines_used=bool(bg.neural_outlines_used),
        resize_scale=float(rs),
        dense=bool(dense),
        vision_detections=len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        vision_junctions=len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        vision_crossings=len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        plus_marks=plus_marks_global,
        plus_junctions_suppressed=int((comp.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
        dotted_pixels_masked=int(np.count_nonzero(bg.dotted_mask)),
        dotted_tracks=dotted_tracks_global,
        dotted_counts=dict(bg.counts_by_kind or {}),
        bg_healed=int(bg.healed_intersections),
        text_pixels_masked=int(np.count_nonzero(text.text_mask)),
        text_healed=int(text.healed_intersections),
        stroke_width=float(bg.stroke_width),
        vg_stroke_width=float(comp.vector_graph.avg_stroke_width),
        runtime_s=round(time.perf_counter() - t0, 2),
    )
    tile_res._child_ctx = child_ctx  # type: ignore[attr-defined]
    return tile_res


def perceive_tiles(
    ctx: StageContext,
    plan: TilePlan,
    bgr: np.ndarray,
    *,
    max_workers: Optional[int] = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> Tuple[List[TileResult], int, float]:
    """Execute perception across all planned tiles (single-tile direct or multi-tile parallel).

    Returns `(tile_results, n_workers_used, wall_time_s)`.
    """
    t0 = time.perf_counter()
    if not plan.is_tiled:
        assert len(plan.tiles) == 1
        res = perceive_tile(
            ctx,
            plan.tiles[0],
            bgr,
            is_tiled=False,
            get_detector_fn=get_detector_fn,
        )
        return [res], 1, time.perf_counter() - t0

    cfg = ctx.config
    n_workers = (
        max_workers
        or int(cfg.tiled_workers or 0)
        or min(6, max(1, (os.cpu_count() or 2) // 2))
    )
    ocr_workers = _get_ocr_worker_engines(min(3, max(1, n_workers))) if cfg.enable_ocr else [None]

    R_eff = plan.resize_scale
    W_work = plan.work_w
    H_work = plan.work_h
    tile_crops: List[Optional[np.ndarray]] = [
        np.ascontiguousarray(bgr[ts.y0 : ts.y1, ts.x0 : ts.x1]) for ts in plan.tiles
    ]

    def _run_job(idx: int) -> TileResult:
        ts = plan.tiles[idx]
        crop = tile_crops[idx]
        tile_crops[idx] = None  # Free crop ref immediately once handed to worker
        assert crop is not None
        return perceive_tile(
            ctx,
            ts,
            crop,
            is_tiled=True,
            R_eff=R_eff,
            W_work=W_work,
            H_work=H_work,
            ocr_engine=ocr_workers[ts.idx % len(ocr_workers)],
            get_detector_fn=get_detector_fn,
        )

    prev_cv_threads = cv2.getNumThreads()
    try:
        if n_workers > 1 and len(plan.tiles) > 1:
            cv2.setNumThreads(1)
            with ThreadPoolExecutor(max_workers=min(n_workers, len(plan.tiles))) as ex:
                results = list(ex.map(_run_job, range(len(plan.tiles))))
        else:
            results = [_run_job(i) for i in range(len(plan.tiles))]
    finally:
        cv2.setNumThreads(prev_cv_threads)

    for tr in results:
        child_ctx = getattr(tr, "_child_ctx", None)
        if child_ctx is not None and child_ctx is not ctx:
            ctx.merge_child(child_ctx)
            tr._child_ctx = None  # type: ignore[attr-defined]

    return results, int(n_workers), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Sheet Assembly & Cross-Seam Deduplication Helpers
# ---------------------------------------------------------------------------


def _in_half_open(v: float, lo: float, hi: float, last: bool) -> bool:
    return lo <= v < hi or (last and v == hi)


def _pt_in_rect(x: float, y: float, r: Tuple[int, int, int, int], max_x: int, max_y: int) -> bool:
    return _in_half_open(x, r[0], r[2], r[2] >= max_x) and _in_half_open(y, r[1], r[3], r[3] >= max_y)


def _shift_port_dict(p: Dict[str, Any], dx: float, dy: float, sc: float) -> Dict[str, Any]:
    gp = dict(p)
    for kx in ("x", "port_x", "badge_x"):
        if kx in gp and gp[kx] is not None:
            gp[kx] = round(dx + float(gp[kx]) * sc, 2)
    for ky in ("y", "port_y", "badge_y"):
        if ky in gp and gp[ky] is not None:
            gp[ky] = round(dy + float(gp[ky]) * sc, 2)
    return gp


def _shift_pin(p: Pin, dx: float, dy: float, sc: float) -> Pin:
    gp = copy.deepcopy(p)
    if gp.x is not None:
        gp.x = round(dx + float(gp.x) * sc, 2)
    if gp.y is not None:
        gp.y = round(dy + float(gp.y) * sc, 2)
    if gp.port_x is not None:
        gp.port_x = round(dx + float(gp.port_x) * sc, 2)
    if gp.port_y is not None:
        gp.port_y = round(dy + float(gp.port_y) * sc, 2)
    if gp.extras:
        for kx in ("x", "port_x", "badge_x"):
            if kx in gp.extras and gp.extras[kx] is not None:
                gp.extras[kx] = round(dx + float(gp.extras[kx]) * sc, 2)
        for ky in ("y", "port_y", "badge_y"):
            if ky in gp.extras and gp.extras[ky] is not None:
                gp.extras[ky] = round(dy + float(gp.extras[ky]) * sc, 2)
    return gp


def _shift_element_to_global_work(
    el: Element,
    tile_idx: int,
    dx_w: float,
    dy_w: float,
    sc_w: float,
    W_work: int,
    H_work: int,
) -> Element:
    """Copy `el` and shift ALL pixel coordinates cleanly into global working coordinates."""
    bx, by, bw, bh = el.bbox
    gbbox = (
        int(round(dx_w + bx * sc_w)),
        int(round(dy_w + by * sc_w)),
        max(1, int(round(bw * sc_w))),
        max(1, int(round(bh * sc_w))),
    )
    gcx = dx_w + float(el.cx) * sc_w
    gcy = dy_w + float(el.cy) * sc_w
    gpins = [_shift_pin(p, dx_w, dy_w, sc_w) for p in (el.pins or ())]

    ic = copy.deepcopy(el.ic) if el.ic is not None else None
    if ic is not None:
        if ic.ic_pins:
            ic.ic_pins = [
                _shift_pin(ip, dx_w, dy_w, sc_w) if isinstance(ip, Pin) else _shift_pin(Pin.from_dict(ip), dx_w, dy_w, sc_w)
                for ip in ic.ic_pins
            ]
        if ic.tri_vertices:
            ic.tri_vertices = [
                [round(dx_w + float(v[0]) * sc_w, 1), round(dy_w + float(v[1]) * sc_w, 1)]
                for v in ic.tri_vertices
                if isinstance(v, (list, tuple)) and len(v) >= 2
            ]

    coil = copy.deepcopy(el.coil) if el.coil is not None else None
    if coil is not None:
        if coil.coil_taps:
            coil.coil_taps = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in coil.coil_taps]
        if coil.magnetic_group_id:
            coil.magnetic_group_id = f"T{tile_idx}_{coil.magnetic_group_id}"

    polarity = copy.deepcopy(el.polarity) if el.polarity is not None else None
    if polarity is not None:
        if polarity.body_ring and len(polarity.body_ring) >= 3:
            br = polarity.body_ring
            shifted_br = [
                round(dx_w + float(br[0]) * sc_w, 1),
                round(dy_w + float(br[1]) * sc_w, 1),
                round(float(br[2]) * sc_w, 1),
            ]
            if len(br) > 3:
                shifted_br.extend(br[3:])
            polarity.body_ring = shifted_br
        if isinstance(polarity.plus_mark, dict) and "x" in polarity.plus_mark and "y" in polarity.plus_mark:
            pm = dict(polarity.plus_mark)
            pm["x"] = round(dx_w + float(pm["x"]) * sc_w, 1)
            pm["y"] = round(dy_w + float(pm["y"]) * sc_w, 1)
            polarity.plus_mark = pm
        if isinstance(polarity.arrow_anchors, list) and len(polarity.arrow_anchors) >= 3:
            aa = polarity.arrow_anchors
            new_aa = list(aa)
            if isinstance(aa[0], (list, tuple)) and len(aa[0]) == 4:
                new_aa[0] = [
                    int(round(dx_w + float(aa[0][0]) * sc_w)),
                    int(round(dy_w + float(aa[0][1]) * sc_w)),
                    max(1, int(round(float(aa[0][2]) * sc_w))),
                    max(1, int(round(float(aa[0][3]) * sc_w))),
                ]
            for k_pt in (1, 2):
                if isinstance(aa[k_pt], (list, tuple)) and len(aa[k_pt]) >= 2:
                    new_aa[k_pt] = [
                        round(dx_w + float(aa[k_pt][0]) * sc_w, 2),
                        round(dy_w + float(aa[k_pt][1]) * sc_w, 2),
                    ]
            if len(new_aa) >= 4:
                new_aa[3] = [int(W_work), int(H_work)]
            polarity.arrow_anchors = new_aa

    labels = copy.deepcopy(el.labels) if el.labels is not None else None
    extras = copy.deepcopy(el.extras) if el.extras else {}
    if extras.get("ports"):
        extras["ports"] = [
            _shift_port_dict(pt, dx_w, dy_w, sc_w) if isinstance(pt, dict) else _shift_pin(pt, dx_w, dy_w, sc_w)
            for pt in extras["ports"]
        ]

    ev = copy.deepcopy(el.vector_evidence) if el.vector_evidence else {}
    if ev.get("coil_taps"):
        ev["coil_taps"] = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in ev["coil_taps"]]
    if ev.get("magnetic_group_id"):
        ev["magnetic_group_id"] = f"T{tile_idx}_{ev['magnetic_group_id']}"

    return Element(
        id=f"t{tile_idx}_{el.id}",
        comp_type=el.comp_type,
        bbox=gbbox,
        cx=gcx,
        cy=gcy,
        rotation=el.rotation,
        confidence=float(el.confidence),
        pins=gpins,
        vector_evidence=ev,
        refdes=el.refdes,
        value=el.value,
        part_number=el.part_number,
        crystal_terminals=el.crystal_terminals,
        vision_type=el.vision_type,
        vision_conf=el.vision_conf,
        vision_alt_class=el.vision_alt_class,
        vision_alt_conf=el.vision_alt_conf,
        variable_symbol=el.variable_symbol,
        ic=ic,
        coil=coil,
        polarity=polarity,
        labels=labels,
        extras=extras,
    )


def _dedupe_cross_seam_elements(
    elements: List[Element],
    owner_tile: List[int],
    is_ic_tile: List[bool],
) -> List[Element]:
    """Drop duplicate `Element`s emitted by adjacent tiles across a core boundary."""
    if len(elements) < 2:
        return elements
    from backend.vision_model.fusion import TYPE_FAMILY

    order = sorted(
        range(len(elements)),
        key=lambda i: (
            1 if is_ic_tile[i] else 0,
            len((elements[i].ic.ic_pins if elements[i].ic is not None else None) or ()),
            len(elements[i].pins or ()),
            float(elements[i].confidence or 0.0),
        ),
        reverse=True,
    )
    cell = 128
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        el = elements[i]
        bx, by, bw, bh = el.bbox
        area_i = float(max(1, bw * bh))
        fam_i = TYPE_FAMILY.get(el.comp_type, el.comp_type)
        ti = owner_tile[i]
        dup = False
        for gy in range(by // cell - 1, (by + bh) // cell + 2):
            for gx in range(bx // cell - 1, (bx + bw) // cell + 2):
                for j in grid.get((gx, gy), ()):
                    if owner_tile[j] == ti:
                        continue
                    oe = elements[j]
                    ox, oy, ow, oh = oe.bbox
                    ix0, iy0 = max(bx, ox), max(by, oy)
                    ix1, iy1 = min(bx + bw, ox + ow), min(by + bh, oy + oh)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    area_j = float(max(1, ow * oh))
                    iou = inter / max(1.0, area_i + area_j - inter)
                    cov = inter / max(1.0, min(area_i, area_j))
                    fam_j = TYPE_FAMILY.get(oe.comp_type, oe.comp_type)
                    if fam_i == fam_j and (iou >= 0.42 or cov >= 0.68):
                        dup = True
                        break
                    if fam_i != fam_j and iou >= 0.65:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            for gy in range(by // cell, (by + bh) // cell + 1):
                for gx in range(bx // cell, (bx + bw) // cell + 1):
                    grid[(gx, gy)].append(i)
    kept_indices.sort()
    return [elements[i] for i in kept_indices]


def _dedupe_cross_seam_grounds(
    grounds: List[Element],
    owner_tile: List[int],
    is_ic_tile: List[bool],
    min_dist: float = 24.0,
) -> List[Element]:
    """Deduplicate ground symbols shifted slightly across a tile seam."""
    if len(grounds) < 2:
        return grounds
    order = sorted(
        range(len(grounds)),
        key=lambda i: (1 if is_ic_tile[i] else 0, float(grounds[i].confidence or 0.0)),
        reverse=True,
    )
    cell = 64
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        g = grounds[i]
        gx0, gy0 = int(g.cx) // cell, int(g.cy) // cell
        ti = owner_tile[i]
        dup = False
        for ny in range(gy0 - 1, gy0 + 2):
            for nx in range(gx0 - 1, gx0 + 2):
                for j in grid.get((nx, ny), ()):
                    if owner_tile[j] == ti:
                        continue
                    og = grounds[j]
                    if math.hypot(g.cx - og.cx, g.cy - og.cy) <= min_dist:
                        dup = True
                        break
                    iou, cov_a, cov_b = iou_cover_xywh(g.bbox, og.bbox)
                    if iou >= 0.35 or max(cov_a, cov_b) >= 0.60:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            grid[(gx0, gy0)].append(i)
    kept_indices.sort()
    return [grounds[i] for i in kept_indices]


def _dedupe_external_ports(
    ports: List[Any],
    owner_tile: List[int],
    is_ic_tile: List[bool],
    min_dist: float = 24.0,
) -> List[Any]:
    """Deduplicate ExternalPorts across adjacent tiles, preferring IC-tile / labeled / higher conf."""
    if len(ports) < 2:
        return ports
    order = sorted(
        range(len(ports)),
        key=lambda i: (
            1 if is_ic_tile[i] else 0,
            1 if (ports[i].pin_number or (ports[i].raw_text or "").strip()) else 0,
            float(ports[i].confidence or 0.0),
        ),
        reverse=True,
    )
    cell = max(32, int(math.ceil(min_dist * 2.0)))
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        p = ports[i]
        gx, gy = int(p.x) // cell, int(p.y) // cell
        ti = owner_tile[i]
        dup = False
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for j in grid.get((nx, ny), ()):
                    if owner_tile[j] == ti:
                        continue
                    op = ports[j]
                    if math.hypot(float(p.x) - float(op.x), float(p.y) - float(op.y)) <= min_dist:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            grid[(gx, gy)].append(i)
    kept_indices.sort()
    return [ports[i] for i in kept_indices]


def _dedupe_xyc_points(
    pts: Sequence[Tuple[float, float, float]],
    radius: float,
) -> List[Tuple[float, float, float]]:
    """Spatially deduplicate `(x, y, conf)` junction/crossing priors, keeping highest confidence."""
    if len(pts) < 2:
        return list(pts)
    ordered = sorted(pts, key=lambda t: float(t[2]), reverse=True)
    cell = max(16, int(math.ceil(radius)))
    r2 = float(radius) * float(radius)
    grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    kept: List[Tuple[float, float, float]] = []
    for x, y, c in ordered:
        gx, gy = int(x) // cell, int(y) // cell
        dup = False
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for ox, oy in grid.get((nx, ny), ()):
                    dx, dy = x - ox, y - oy
                    if dx * dx + dy * dy <= r2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept.append((round(float(x), 2), round(float(y), 2), round(float(c), 4)))
            grid[(gx, gy)].append((x, y))
    return kept


def _scale_tokens_to_work(
    sheet_tokens: Sequence[AnnotatedTextToken],
    R_eff: float,
) -> List[AnnotatedTextToken]:
    """Project native-coordinate `sheet_tokens` into working coordinates `(W_work, H_work)`."""
    out: List[AnnotatedTextToken] = []
    for tk in sheet_tokens:
        bx, by, bw, bh = tk.bbox
        if R_eff == 1.0:
            wbbox = (int(bx), int(by), int(bw), int(bh))
            wcx, wcy = float(tk.cx), float(tk.cy)
        else:
            wbbox = (
                int(round(bx * R_eff)),
                int(round(by * R_eff)),
                max(1, int(round(bw * R_eff))),
                max(1, int(round(bh * R_eff))),
            )
            wcx, wcy = float(tk.cx) * R_eff, float(tk.cy) * R_eff
        out.append(
            AnnotatedTextToken(
                text=tk.text,
                raw_text=tk.raw_text,
                cx=wcx,
                cy=wcy,
                bbox=wbbox,
                score=float(tk.score),
                role=tk.role,
                comp_hint=tk.comp_hint,
                parsed_value=tk.parsed_value,
                refdes_list=list(tk.refdes_list or []),
                assigned_element_id=None,
                direction=tk.direction,
                angle_deg=float(tk.angle_deg),
                category=tk.category,
            )
        )
    return out


def _detect_sheet_non_circuit_blocks(
    raw_tiler_plan: Any,
    elements_or_comps: Sequence[Any],
    R_eff: float = 1.0,
) -> List[Tuple[int, int, int, int]]:
    if raw_tiler_plan is None:
        return []
    from backend.vision_model.schema import VisionDetection, VisionResult

    inv_r = 1.0 / max(1e-6, R_eff)
    dets = []
    for item in elements_or_comps:
        if isinstance(item, Element):
            ctype = item.comp_type
            if ctype == "ext_port" or not item.bbox or len(item.bbox) != 4:
                continue
            bx, by, bw, bh = (
                int(round(item.bbox[0] * inv_r)),
                int(round(item.bbox[1] * inv_r)),
                max(1, int(round(item.bbox[2] * inv_r))),
                max(1, int(round(item.bbox[3] * inv_r))),
            )
            conf = float(item.confidence or 0.8)
            rot = item.rotation
        else:
            ctype = item.type
            if ctype == "ext_port" or not item.source_bbox or len(item.source_bbox) != 4:
                continue
            bx, by, bw, bh = (int(v) for v in item.source_bbox)
            conf = float(item.confidence or 0.8)
            rot = item.rotation
        dets.append(
            VisionDetection(
                class_id=0,
                comp_type=ctype,
                confidence=conf,
                bbox=(bx, by, bw, bh),
                cx=bx + 0.5 * bw,
                cy=by + 0.5 * bh,
                rotation=rot,
            )
        )
    return _tiler_mod.detect_non_circuit_blocks(raw_tiler_plan, VisionResult(detections=dets))


def _dedupe_sheet_tokens(
    tile_results: Sequence[TileResult],
    tile_specs: Sequence[TileSpec],
    W: int,
    H: int,
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    extra_tokens: Sequence[Any] = (),
) -> List[AnnotatedTextToken]:
    """Merge OCR tokens from all tiles in sheet native coords, preferring untruncated semantic tokens."""
    cands: List[Tuple[Tuple[int, int, int, int, float, float], AnnotatedTextToken]] = []

    def _add_tok(tok: AnnotatedTextToken, edge_margin: float) -> None:
        ncb_inset = 120.0 if tok.role in ("part_number", "multi_refdes") else 0.0
        if any(
            (x0 + ncb_inset) <= tok.cx <= (x1 - ncb_inset)
            and (y0 + ncb_inset) <= tok.cy <= (y1 - ncb_inset)
            for x0, y0, x1, y1 in non_circuit_blocks
        ):
            return
        not_clipped = 1 if edge_margin >= 14.0 else 0
        role = str(tok.role or "other")
        is_sem = 1 if role != "other" else 0
        txt = str(tok.text or "")
        is_known_pn = 1 if (role == "part_number" and txt.strip().upper() in _KNOWN_PART_HINTS) else 0
        sc = float(tok.score or 0.0)
        prio = (not_clipped, is_sem, is_known_pn, len(txt), sc, min(edge_margin, 200.0))
        cands.append((prio, tok))

    for tok in extra_tokens:
        _add_tok(tok, 200.0)

    for tr in tile_results:
        spec = tile_specs[tr.idx]
        rs = float(tr.resize_scale or 1.0)
        for tk in tr.tokens:
            bx0, by0, bw0, bh0 = tk.bbox
            gx0 = spec.x0 + bx0 / rs
            gy0 = spec.y0 + by0 / rs
            gw = max(1.0, bw0 / rs)
            gh = max(1.0, bh0 / rs)
            gcx = spec.x0 + float(tk.cx) / rs
            gcy = spec.y0 + float(tk.cy) / rs
            d_edges: List[float] = []
            if spec.x0 > 0:
                d_edges.append(gx0 - spec.x0)
            if spec.x1 < W:
                d_edges.append(spec.x1 - (gx0 + gw))
            if spec.y0 > 0:
                d_edges.append(gy0 - spec.y0)
            if spec.y1 < H:
                d_edges.append(spec.y1 - (gy0 + gh))
            edge_margin = min(d_edges) if d_edges else 999.0
            tok = AnnotatedTextToken(
                text=str(tk.text or ""),
                raw_text=str(tk.raw_text or tk.text or ""),
                cx=round(gcx, 2),
                cy=round(gcy, 2),
                bbox=(int(round(gx0)), int(round(gy0)), max(1, int(round(gw))), max(1, int(round(gh)))),
                score=float(tk.score or 0.0),
                role=str(tk.role or "other"),
                comp_hint=tk.comp_hint,
                parsed_value=tk.parsed_value,
                refdes_list=list(tk.refdes_list or []),
                assigned_element_id=None,
                direction=str(tk.direction or "H"),
                angle_deg=float(tk.angle_deg or 0.0),
                category=str(tk.category or ""),
            )
            tk_extra = getattr(tk, "extra", None)
            if tk_extra:
                tok.extra = dict(tk_extra)  # type: ignore[attr-defined]
            _add_tok(tok, edge_margin)

    cands.sort(key=lambda it: it[0], reverse=True)
    cell = 64
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept: List[AnnotatedTextToken] = []
    for _, tok in cands:
        x0, y0, bw, bh = tok.bbox
        x1, y1 = x0 + bw, y0 + bh
        gx0, gx1 = x0 // cell - 1, x1 // cell + 1
        gy0, gy1 = y0 // cell - 1, y1 // cell + 1
        dup = False
        t_up = tok.text.strip().upper()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                for ki in grid.get((gx, gy), ()):
                    ot = kept[ki]
                    iou, cov_a, cov_b = iou_cover_xywh(tok.bbox, ot.bbox)
                    if iou >= 0.38 or max(cov_a, cov_b) >= 0.62:
                        dup = True
                        break
                    if math.hypot(tok.cx - ot.cx, tok.cy - ot.cy) <= 18.0:
                        o_up = ot.text.strip().upper()
                        if t_up == o_up or (t_up and o_up and (t_up in o_up or o_up in t_up)):
                            dup = True
                            break
                if dup:
                    break
            if dup:
                break
        if not dup:
            ki = len(kept)
            kept.append(tok)
            for gy in range(y0 // cell, y1 // cell + 1):
                for gx in range(x0 // cell, x1 // cell + 1):
                    grid[(gx, gy)].append(ki)
    return kept


def stitch_tiles(
    ctx: StageContext,
    tile_results: Sequence[TileResult],
    *,
    plan: Optional[TilePlan] = None,
    bgr: Optional[np.ndarray] = None,
    img_meta: Optional[Dict[str, Any]] = None,
) -> SheetState:
    """Stitch perceived tiles into a unified `SheetState`.

    - For 1-tile runs (`len(tile_results) == 1` and `not plan.is_tiled`): zero-cost passthrough!
    - For multi-tile runs (`plan.is_tiled` or `len(tile_results) > 1`): stitches core rasters,
      shifts & deduplicates elements/grounds/ports/junctions/crossings/tokens, and populates
      global `SheetState` ready for `s4_outlines`, `s5_wires`, `s6_layout`, and `s7_values`.
    """
    meta_dict = dict(img_meta or {})
    is_tiled = bool(plan.is_tiled) if plan is not None else (len(tile_results) > 1)

    if not is_tiled and len(tile_results) == 1:
        tr = tile_results[0]
        bundle = getattr(tr, "_single_tile_bundle", None)
        if bundle is not None:
            bg_layer = bundle["bg_layer"]
            text_layer = bundle["text_layer"]
            comp_layer = bundle["comp_layer"]
            h_w, w_w = text_layer.no_text_binary.shape[:2]
            nat_w = plan.native_w if plan is not None else int(meta_dict.get("orig_width", w_w))
            nat_h = plan.native_h if plan is not None else int(meta_dict.get("orig_height", h_w))
            frames = CoordFrames.from_config(
                nat_w,
                nat_h,
                ctx.config,
                resize_scale=float(tr.resize_scale),
                grid_scale=ctx.config.grid_scale,
                work_w=w_w,
                work_h=h_w,
                page_rotation_deg=int(meta_dict.get("page_rotation_deg", 0)),
            )
            ctx.frames = frames
            state = SheetState(
                frames=frames,
                elements=tr.elements,
                grounds=tr.grounds,
                external_ports=tr.external_ports,
                junctions=tr.junctions,
                crossings=tr.crossings,
                tokens=text_layer.tokens,
                tokens_work=text_layer.tokens,
                plus_marks=tr.plus_marks,
                dotted_tracks=list(bg_layer.dotted_tracks),
                dotted_counts=dict(bg_layer.counts_by_kind),
                vector_graph=comp_layer.vector_graph,
                no_text_bin=text_layer.no_text_binary,
                dotted_mask=bg_layer.dotted_mask,
                work_bgr=bundle["bgr_work"],
                work_gray=bundle["orig_gray"],
                stroke_width=float(tr.stroke_width),
                vg_stroke_width=float(tr.vg_stroke_width),
                is_dense_sheet=bool(tr.dense),
                is_tiled=False,
                tile_specs=list(plan.tiles) if plan is not None else [],
                tile_results=[tr],
                img_meta=meta_dict,
            )
            state._single_tile_bundle = bundle  # type: ignore[attr-defined]
            return state

        # Synthetic 1-tile passthrough (e.g. unit test calling stitch_tiles with a bare TileResult)
        w_w = tr.masks.core_paste_xywh[2] if tr.masks.core_paste_xywh[2] > 0 else (plan.native_w if plan else 0)
        h_w = tr.masks.core_paste_xywh[3] if tr.masks.core_paste_xywh[3] > 0 else (plan.native_h if plan else 0)
        frames = (
            ctx.frames
            if ctx.frames is not None
            else CoordFrames.from_config(
                w_w,
                h_w,
                ctx.config,
                resize_scale=float(tr.resize_scale),
                work_w=w_w,
                work_h=h_w,
            )
        )
        return SheetState(
            frames=frames,
            elements=list(tr.elements),
            grounds=list(tr.grounds),
            external_ports=list(tr.external_ports),
            junctions=list(tr.junctions),
            crossings=list(tr.crossings),
            tokens=list(tr.tokens),
            tokens_work=list(tr.tokens),
            plus_marks=list(tr.plus_marks),
            dotted_tracks=list(tr.dotted_tracks),
            dotted_counts=dict(tr.dotted_counts),
            no_text_bin=tr.masks.no_text_core,
            dotted_mask=tr.masks.dotted_core,
            core_bar_mask=tr.masks.core_bar_core,
            stroke_width=float(tr.stroke_width),
            vg_stroke_width=float(tr.vg_stroke_width),
            is_dense_sheet=bool(tr.dense),
            is_tiled=False,
            tile_specs=list(plan.tiles) if plan is not None else [],
            tile_results=[tr],
            img_meta=meta_dict,
        )

    # Multi-tile global assembly
    assert plan is not None, "stitch_tiles requires `plan` for multi-tile stitching"
    W = plan.native_w
    H = plan.native_h
    R_eff = plan.resize_scale
    W_work = plan.work_w
    H_work = plan.work_h
    S = plan.grid_scale
    RS = R_eff * S
    tile_specs = plan.tiles
    ic_cores_px = plan.ic_cores_px

    raw_elements: List[Element] = []
    el_owner_tile: List[int] = []
    el_is_ic_tile: List[bool] = []

    raw_grounds: List[Element] = []
    gnd_owner_tile: List[int] = []
    gnd_is_ic_tile: List[bool] = []

    raw_ext_ports: List[ExternalPort] = []
    ep_owner_tile: List[int] = []
    ep_is_ic_tile: List[bool] = []

    raw_yolo_junctions: List[Tuple[float, float, float]] = []
    raw_yolo_crossings: List[Tuple[float, float, float]] = []

    global_no_text_bin = np.zeros((H_work, W_work), dtype=np.uint8)
    global_dotted_mask = np.zeros((H_work, W_work), dtype=np.uint8)
    has_dotted_mask = False
    global_dotted_counts: Dict[str, int] = defaultdict(int)
    tile_stats: List[Dict[str, Any]] = []

    paste_order = [tr for tr in tile_results if not tr.is_ic_tile] + [tr for tr in tile_results if tr.is_ic_tile]
    for tr in paste_order:
        gx0, gy0, cw, ch = tr.masks.core_paste_xywh
        if cw > 0 and ch > 0:
            nt_c = tr.masks.no_text_core
            if nt_c is not None:
                global_no_text_bin[gy0 : gy0 + ch, gx0 : gx0 + cw] = nt_c
            dt_c = tr.masks.dotted_core
            if dt_c is not None:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = dt_c
                has_dotted_mask = True
            elif tr.is_ic_tile:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = 0
        # Drop per-tile raster refs immediately (keep `probs_core` for s4_outlines.stitch_sheet_outlines)
        tr.masks.no_text_core = None
        tr.masks.dotted_core = None
        tr.masks.core_bar_core = None

    for tr in tile_results:
        spec = tile_specs[tr.idx]
        cx0, cy0, cx1, cy1 = spec.core_px
        last_x, last_y = cx1 >= W, cy1 >= H
        excl_px = () if spec.is_ic_tile else ic_cores_px
        rs = float(tr.resize_scale or R_eff)
        sc_w = R_eff / max(1e-6, rs)
        dx_w = float(spec.x0) * R_eff
        dy_w = float(spec.y0) * R_eff
        Tx, Ty = _snap(spec.x0 * RS), _snap(spec.y0 * RS)

        for k_dc, v_dc in (tr.dotted_counts or {}).items():
            global_dotted_counts[str(k_dc)] += int(v_dc)

        raw_tile_els: Sequence[Element] = tr.elements
        raw_tile_gnds: Sequence[Element] = tr.grounds

        n_kept = 0
        for el in raw_tile_els:
            gx_nat = spec.x0 + float(el.cx) / rs
            gy_nat = spec.y0 + float(el.cy) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            shifted_el = _shift_element_to_global_work(el, tr.idx, dx_w, dy_w, sc_w, W_work, H_work)
            raw_elements.append(shifted_el)
            el_owner_tile.append(tr.idx)
            el_is_ic_tile.append(spec.is_ic_tile)
            n_kept += 1

        for gnd in raw_tile_gnds:
            gx_nat = spec.x0 + float(gnd.cx) / rs
            gy_nat = spec.y0 + float(gnd.cy) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            raw_grounds.append(_shift_element_to_global_work(gnd, tr.idx, dx_w, dy_w, sc_w, W_work, H_work))
            gnd_owner_tile.append(tr.idx)
            gnd_is_ic_tile.append(spec.is_ic_tile)

        for ep in tr.external_ports:
            gx_nat = spec.x0 + float(ep.x) / rs
            gy_nat = spec.y0 + float(ep.y) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            raw_ext_ports.append(
                ExternalPort(
                    x=dx_w + float(ep.x) * sc_w,
                    y=dy_w + float(ep.y) * sc_w,
                    pin_number=ep.pin_number,
                    label_name=ep.label_name,
                    edge_side=ep.edge_side,
                    wire_dir=ep.wire_dir,
                    confidence=float(ep.confidence),
                    kind=ep.kind,
                    raw_text=ep.raw_text,
                    center_x=(dx_w + float(ep.center_x) * sc_w) if ep.center_x > 0.0 else 0.0,
                    center_y=(dy_w + float(ep.center_y) * sc_w) if ep.center_y > 0.0 else 0.0,
                    radius=float(ep.radius) * sc_w,
                    source=ep.source,
                    base_label=ep.base_label,
                )
            )
            ep_owner_tile.append(tr.idx)
            ep_is_ic_tile.append(spec.is_ic_tile)

        for jx, jy, jc in tr.junction_tuples:
            gx_nat = spec.x0 + float(jx) / rs
            gy_nat = spec.y0 + float(jy) / rs
            if _in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y):
                if not (excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px)):
                    raw_yolo_junctions.append((dx_w + float(jx) * sc_w, dy_w + float(jy) * sc_w, float(jc)))

        for kx, ky, kc in tr.crossing_tuples:
            gx_nat = spec.x0 + float(kx) / rs
            gy_nat = spec.y0 + float(ky) / rs
            if _in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y):
                if not (excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px)):
                    raw_yolo_crossings.append((dx_w + float(kx) * sc_w, dy_w + float(ky) * sc_w, float(kc)))

        tile_stats.append(
            {
                "tile": spec.tile_id,
                "idx": tr.idx,
                "is_ic_tile": spec.is_ic_tile,
                "x0": spec.x0,
                "y0": spec.y0,
                "Tx": Tx,
                "Ty": Ty,
                "runtime_s": tr.runtime_s,
                "components": len(raw_tile_els),
                "kept": n_kept,
                "wires": 0,
                "grid_scale": round(S, 4),
                "dense": tr.dense,
            }
        )

    sws = [float(tr.stroke_width or 2.0) for tr in tile_results if tr.stroke_width]
    median_stroke_w = round(float(np.median(sws)), 2) if sws else 2.2
    comp_vg_sws = [
        (float(tr.vg_stroke_width), int(ts_row["kept"]))
        for tr, ts_row in zip(tile_results, tile_stats)
        if tr.vg_stroke_width and int(ts_row["kept"]) > 0
    ]
    if comp_vg_sws:
        tot_wt = sum(wt for _, wt in comp_vg_sws)
        median_vg_stroke_w = round(sum(v * wt for v, wt in comp_vg_sws) / float(tot_wt), 2)
    else:
        vg_sws = [float(tr.vg_stroke_width or 0.0) for tr in tile_results if tr.vg_stroke_width]
        median_vg_stroke_w = round(float(np.median(vg_sws)), 2) if vg_sws else median_stroke_w

    global_elements = _dedupe_cross_seam_elements(raw_elements, el_owner_tile, el_is_ic_tile)
    global_grounds = _dedupe_cross_seam_grounds(raw_grounds, gnd_owner_tile, gnd_is_ic_tile, min_dist=24.0 * R_eff)
    global_external_ports = _dedupe_external_ports(raw_ext_ports, ep_owner_tile, ep_is_ic_tile, min_dist=24.0 * R_eff)
    dedup_pt_r = max(8.0, median_vg_stroke_w * 3.0)
    global_yolo_junctions = _dedupe_xyc_points(raw_yolo_junctions, radius=dedup_pt_r)
    global_yolo_crossings = _dedupe_xyc_points(raw_yolo_crossings, radius=dedup_pt_r)

    non_circuit_blocks = _detect_sheet_non_circuit_blocks(plan.raw_tiler_plan, global_elements, R_eff=R_eff)
    if plan.coarse_ncb:
        inv_r = 1.0 / max(1e-6, R_eff)
        comp_pts = [(el.cx * inv_r, el.cy * inv_r) for el in global_elements if el.comp_type != "ext_port"]
        for blk in plan.coarse_ncb:
            bx0, by0, bx1, by1 = blk
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in comp_pts):
                if blk not in non_circuit_blocks:
                    non_circuit_blocks.append(blk)

    sheet_tokens = _dedupe_sheet_tokens(tile_results, tile_specs, W, H, non_circuit_blocks)

    work_bgr: Optional[np.ndarray] = None
    work_gray: Optional[np.ndarray] = None
    if bgr is not None:
        if W_work == W and H_work == H:
            work_bgr = bgr
        else:
            interp_w = cv2.INTER_CUBIC if R_eff > 1.0 else cv2.INTER_AREA
            work_bgr = cv2.resize(bgr, (W_work, H_work), interpolation=interp_w)
        work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        if float(np.median(work_gray[:: max(1, H_work // 256), :: max(1, W_work // 256)])) < 115.0:
            work_gray = 255 - work_gray

        if ctx.config.enable_ocr:
            inv_r = 1.0 / max(1e-6, R_eff)
            big_ic_boxes = [
                (
                    int(round(el.bbox[0] * inv_r)),
                    int(round(el.bbox[1] * inv_r)),
                    max(1, int(round(el.bbox[2] * inv_r))),
                    max(1, int(round(el.bbox[3] * inv_r))),
                )
                for el in global_elements
                if el.comp_type in ("ic", "opamp", "opamp2")
                and max(el.bbox[2] * inv_r, el.bbox[3] * inv_r) >= 350.0
            ]
            if big_ic_boxes:
                try:
                    gray_native = work_gray if (W_work == W and H_work == H) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    extra_ic_toks = s3_components.ocr_oversized_ic_tokens(
                        gray_native, bgr, big_ic_boxes, sheet_tokens, ctx=ctx
                    )
                    if extra_ic_toks:
                        sheet_tokens = _dedupe_sheet_tokens(
                            tile_results, tile_specs, W, H, non_circuit_blocks, extra_tokens=extra_ic_toks
                        )
                except Exception as exc:
                    ctx.degrade("stitch_tiles", "global oversized IC OCR failed", exc=exc)

    global_tokens_work = _scale_tokens_to_work(sheet_tokens, R_eff)
    global_net_flags = s5_wires.build_rail_and_port_flags(global_tokens_work, global_external_ports)

    global_vg = VectorGraph(
        width=W_work,
        height=H_work,
        avg_stroke_width=median_vg_stroke_w,
        is_dense_sheet=bool(plan.dense_tile_frac > 0.5),
    )

    update_scale(
        stroke_w=median_vg_stroke_w,
        symbol_px=median_symbol_span(global_elements) or (plan.estimated_symbol_px * R_eff),
        text_h=median_text_height(global_tokens_work),
    )

    frames = CoordFrames.from_config(
        W,
        H,
        ctx.config,
        resize_scale=R_eff,
        grid_scale=S,
        work_w=W_work,
        work_h=H_work,
        page_rotation_deg=int(meta_dict.get("page_rotation_deg", 0)),
    )
    ctx.frames = frames

    plus_marks_all: List[Dict[str, Any]] = []
    for tr in tile_results:
        plus_marks_all.extend(tr.plus_marks or ())

    state = SheetState(
        frames=frames,
        elements=list(global_elements),
        grounds=list(global_grounds),
        external_ports=list(global_external_ports),
        junctions=[Junction.from_tuple(pt, kind="dot", source="fused") for pt in global_yolo_junctions],
        crossings=[Junction.from_tuple(pt, kind="crossing", source="fused") for pt in global_yolo_crossings],
        tokens=sheet_tokens,
        tokens_work=global_tokens_work,
        net_flags=global_net_flags,
        plus_marks=plus_marks_all,
        dotted_counts=dict(global_dotted_counts),
        non_circuit_blocks=non_circuit_blocks,
        vector_graph=global_vg,
        no_text_bin=global_no_text_bin,
        dotted_mask=global_dotted_mask,
        core_bar_mask=None,
        work_bgr=work_bgr,
        work_gray=work_gray,
        stroke_width=float(median_stroke_w),
        vg_stroke_width=float(median_vg_stroke_w),
        is_dense_sheet=bool(plan.dense_tile_frac > 0.5),
        is_tiled=True,
        tile_specs=list(tile_specs),
        tile_results=list(tile_results),
        img_meta=meta_dict,
    )
    state._multi_tile_bundle = {  # type: ignore[attr-defined]
        "global_elements": global_elements,
        "global_grounds": global_grounds,
        "global_yolo_junctions": global_yolo_junctions,
        "global_yolo_crossings": global_yolo_crossings,
        "paste_order": paste_order,
        "has_dotted_mask": has_dotted_mask,
        "tile_stats": tile_stats,
        "plan": plan,
    }
    return state


__all__ = [
    "TilePlan",
    "_crop_core_mask",
    "_dedupe_cross_seam_elements",
    "_dedupe_cross_seam_grounds",
    "_dedupe_external_ports",
    "_dedupe_sheet_tokens",
    "_dedupe_xyc_points",
    "_detect_sheet_non_circuit_blocks",
    "_in_half_open",
    "_merge_disjoint_rects",
    "_partition",
    "_plan_dedicated_ic_cores",
    "_pt_in_rect",
    "_scale_tokens_to_work",
    "_sheet_resize",
    "_shift_element_to_global_work",
    "_shift_pin",
    "_shift_port_dict",
    "perceive_tile",
    "perceive_tiles",
    "plan_tiles",
    "stitch_tiles",
]
