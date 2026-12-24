"""Tile planning for 1-tile passthrough and adaptive IC-aware multi-tile sheets.

Layer 0 of ``backend/recognition/tiling/`` (zero intra-package imports):
  - ``TilePlan``
  - ``plan_tiles``
  - ``_plan_dedicated_ic_cores``, ``_sheet_resize``, ``_partition``, ``_merge_disjoint_rects``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core import CoordFrames, StageContext, TileFrame, TileSpec
from backend.vision_model import tiler as _tiler_mod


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


def _plan_single_tile(ctx: StageContext, W: int, H: int, t0: float) -> TilePlan:
    """Build a zero-overlap 1-tile plan for sheets within `large_sheet_min_px`."""
    cfg = ctx.config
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


def _plan_geometric_grid(ctx: StageContext, W: int, H: int, t0: float) -> TilePlan:
    """Build a pure geometric multi-tile grid plan when no `bgr` pixels are supplied."""
    cfg = ctx.config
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


def _run_coarse_prescan(
    ctx: StageContext,
    bgr: np.ndarray,
    detector: Optional[Any],
    plan: Any,
    active: Sequence[Any],
    inner_bx_px: Sequence[int],
    inner_by_px: Sequence[int],
    est_sym: float,
    W: int,
    H: int,
) -> Tuple[Any, List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """Run coarse tiled YOLO pre-scan to detect non-circuit blocks and dedicated IC cores."""
    if detector is None or len(active) <= 1:
        return plan, [], []
    try:
        coarse_vr, plan = _tiler_mod.detect_large_schematic_tiled(bgr, detector, plan=plan)
        coarse_ncb = _tiler_mod.detect_non_circuit_blocks(plan, coarse_vr)
        ic_cores_px = _plan_dedicated_ic_cores(
            coarse_vr, coarse_ncb, inner_bx_px, inner_by_px, plan.tile_size, est_sym, W, H
        )
        return plan, coarse_ncb, ic_cores_px
    except Exception as exc:
        ctx.degrade("plan_tiles", "coarse tiled vision pre-scan failed", exc=exc)
        return plan, [], []


def _build_adaptive_tile_specs(
    active: Sequence[Any],
    core_x: Dict[int, Tuple[int, int]],
    core_y: Dict[int, Tuple[int, int]],
    coarse_ncb: Sequence[Tuple[int, int, int, int]],
    ic_cores_px: Sequence[Tuple[int, int, int, int]],
    est_sym: float,
    R_eff: float,
    W: int,
    H: int,
) -> Tuple[List[TileSpec], int]:
    """Construct regular active `TileSpec`s (pruning NCB/covered cores) plus dedicated IC tiles."""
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
    return tile_specs, skipped_ncb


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
        return _plan_single_tile(ctx, W, H, t0)
    if bgr is None:
        return _plan_geometric_grid(ctx, W, H, t0)

    plan = _tiler_mod.estimate_symbol_scale_and_plan_tiles(
        bgr,
        detector,
        overlap=float(cfg.tile_overlap),
        min_tile_px=int(cfg.tile_min_px),
        max_tile_px=int(cfg.tile_max_px),
    )
    xs = sorted({w.x0 for w in plan.windows})
    ys = sorted({w.y0 for w in plan.windows})
    core_x = dict(zip(xs, _partition(xs, min(plan.tile_size, W), W)))
    core_y = dict(zip(ys, _partition(ys, min(plan.tile_size, H), H)))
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
    S = float(np.clip(80.0 / max(24.0, est_sym * R_eff), 0.75, 2.2))

    plan, coarse_ncb, ic_cores_px = _run_coarse_prescan(
        ctx, bgr, detector, plan, active, inner_bx_px, inner_by_px, est_sym, W, H
    )
    tile_specs, skipped_ncb = _build_adaptive_tile_specs(
        active, core_x, core_y, coarse_ncb, ic_cores_px, est_sym, R_eff, W, H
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


__all__ = [
    "TilePlan",
    "_merge_disjoint_rects",
    "_partition",
    "_plan_dedicated_ic_cores",
    "_sheet_resize",
    "plan_tiles",
]
