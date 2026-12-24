"""Unified coordinate frame transformations for native, working, tile, and schematic grid spaces.

Coordinate spaces:
  - ``native`` : original/sheet image pixels before working rescale.
                 When a sheet was ROI-cropped from a larger scan at ``(crop_x0, crop_y0)``,
                 native coordinates include that origin offset so
                 ``work = (native - crop_origin) * resize_scale``.
  - ``work``   : working-resolution canvas pixels used by perception, wire tracing,
                 and global tiled assembly (scale ``resize_scale`` / ``R_eff``).
  - ``tile``   : per-tile preprocessed working pixels for a given ``TileFrame``
                 (tile native origin ``(orig_x0 + x0, orig_y0 + y0)``, tile scale ``rs``).
  - ``grid``   : continuous LTspice schematic coordinate units
                 (``work * grid_scale + grid_offset``).
  - ``sch``    : grid-snapped integer schematic coordinates (multiples of ``grid_step=16``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple

from backend.vintage_library import GRID_SIZE, snap_to_grid

from .config import DEFAULT_GRID_OFFSET, PipelineConfig


@dataclass(frozen=True)
class TileFrame:
    """Coordinate specification for one tile window on a schematic sheet.

    Attributes:
        tile_id: Stable identifier (e.g. ``"r0_c1"`` or ``"ic_tile_00"``).
        x0, y0: Top-left corner of the tile in sheet-native pixels.
        w, h: Width and height of the tile in sheet-native pixels.
        resize_scale: Preprocessing scale factor ``rs`` mapping tile-native pixels
            into tile-local working pixels.
        orig_x0, orig_y0: Optional crop origin offset of the sheet in an uncropped
            original image (defaults to ``(0, 0)``).
    """

    tile_id: str
    x0: int
    y0: int
    w: int
    h: int
    resize_scale: float = 1.0
    orig_x0: int = 0
    orig_y0: int = 0

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(f"TileFrame dimensions must be non-negative, got ({self.w}, {self.h})")
        if self.resize_scale <= 0.0:
            raise ValueError(f"TileFrame resize_scale must be positive, got {self.resize_scale}")

    @property
    def x1(self) -> int:
        return self.x0 + self.w

    @property
    def y1(self) -> int:
        return self.y0 + self.h

    @property
    def native_origin_x(self) -> int:
        return self.orig_x0 + self.x0

    @property
    def native_origin_y(self) -> int:
        return self.orig_y0 + self.y0

    @property
    def work_w(self) -> int:
        return max(1, int(round(self.w * self.resize_scale))) if self.w > 0 else 0

    @property
    def work_h(self) -> int:
        return max(1, int(round(self.h * self.resize_scale))) if self.h > 0 else 0

    def tile_to_native(self, tx: float, ty: float) -> Tuple[float, float]:
        """Convert tile-local working coordinates ``(tx, ty)`` to native pixels."""
        inv_rs = 1.0 / self.resize_scale
        return (
            self.native_origin_x + float(tx) * inv_rs,
            self.native_origin_y + float(ty) * inv_rs,
        )

    def native_to_tile(self, nx: float, ny: float) -> Tuple[float, float]:
        """Convert native pixels ``(nx, ny)`` to tile-local working coordinates."""
        return (
            (float(nx) - self.native_origin_x) * self.resize_scale,
            (float(ny) - self.native_origin_y) * self.resize_scale,
        )


@dataclass(frozen=True)
class CoordFrames:
    """Single source of truth for ``native <-> work <-> tile <-> grid`` coordinate transforms."""

    native_w: int
    native_h: int
    resize_scale: float = 1.0
    grid_scale: float = 1.0
    grid_offset_x: float = float(DEFAULT_GRID_OFFSET)
    grid_offset_y: float = float(DEFAULT_GRID_OFFSET)
    grid_step: int = GRID_SIZE
    crop_x0: int = 0
    crop_y0: int = 0
    work_w: Optional[int] = None
    work_h: Optional[int] = None
    page_rotation_deg: int = 0

    def __post_init__(self) -> None:
        if self.native_w < 0 or self.native_h < 0:
            raise ValueError(
                f"CoordFrames native dimensions must be non-negative, got ({self.native_w}, {self.native_h})"
            )
        if self.resize_scale <= 0.0:
            raise ValueError(f"CoordFrames resize_scale must be positive, got {self.resize_scale}")
        if self.grid_scale <= 0.0:
            raise ValueError(f"CoordFrames grid_scale must be positive, got {self.grid_scale}")
        if self.grid_step <= 0:
            raise ValueError(f"CoordFrames grid_step must be positive, got {self.grid_step}")
        if self.work_w is None:
            computed_w = max(1, int(round(self.native_w * self.resize_scale))) if self.native_w > 0 else 0
            object.__setattr__(self, "work_w", computed_w)
        elif self.work_w < 0:
            raise ValueError(f"CoordFrames work_w must be non-negative, got {self.work_w}")
        if self.work_h is None:
            computed_h = max(1, int(round(self.native_h * self.resize_scale))) if self.native_h > 0 else 0
            object.__setattr__(self, "work_h", computed_h)
        elif self.work_h < 0:
            raise ValueError(f"CoordFrames work_h must be non-negative, got {self.work_h}")

    @classmethod
    def from_config(
        cls,
        native_w: int,
        native_h: int,
        config: PipelineConfig,
        *,
        resize_scale: float = 1.0,
        grid_scale: Optional[float] = None,
        crop_x0: int = 0,
        crop_y0: int = 0,
        work_w: Optional[int] = None,
        work_h: Optional[int] = None,
        page_rotation_deg: int = 0,
    ) -> "CoordFrames":
        """Construct `CoordFrames` using grid constants from a `PipelineConfig`."""
        return cls(
            native_w=native_w,
            native_h=native_h,
            resize_scale=resize_scale,
            grid_scale=config.grid_scale if grid_scale is None else float(grid_scale),
            grid_offset_x=float(config.grid_offset),
            grid_offset_y=float(config.grid_offset),
            grid_step=int(config.grid_step),
            crop_x0=crop_x0,
            crop_y0=crop_y0,
            work_w=work_w,
            work_h=work_h,
            page_rotation_deg=page_rotation_deg,
        )

    @property
    def native_to_grid_scale(self) -> float:
        """Combined scale factor ``RS = resize_scale * grid_scale`` mapping native px -> grid units."""
        return self.resize_scale * self.grid_scale

    def with_resize_scale(
        self,
        resize_scale: float,
        *,
        work_w: Optional[int] = None,
        work_h: Optional[int] = None,
    ) -> "CoordFrames":
        """Return a new `CoordFrames` with an updated `resize_scale` and working dimensions."""
        return replace(self, resize_scale=float(resize_scale), work_w=work_w, work_h=work_h)

    def with_grid_scale(
        self,
        grid_scale: float,
        *,
        offset_x: Optional[float] = None,
        offset_y: Optional[float] = None,
    ) -> "CoordFrames":
        """Return a new `CoordFrames` with an updated `grid_scale` and optional grid offsets."""
        return replace(
            self,
            grid_scale=float(grid_scale),
            grid_offset_x=self.grid_offset_x if offset_x is None else float(offset_x),
            grid_offset_y=self.grid_offset_y if offset_y is None else float(offset_y),
        )

    # ------------------------------------------------------------------ native <-> work
    def native_to_work(self, x: float, y: float) -> Tuple[float, float]:
        """Map native image pixel coordinates ``(x, y)`` into working canvas coordinates."""
        return (
            (float(x) - self.crop_x0) * self.resize_scale,
            (float(y) - self.crop_y0) * self.resize_scale,
        )

    def work_to_native(self, x: float, y: float) -> Tuple[float, float]:
        """Exact inverse of ``native_to_work``: map working pixels to native image pixels."""
        inv_r = 1.0 / self.resize_scale
        return (
            float(x) * inv_r + self.crop_x0,
            float(y) * inv_r + self.crop_y0,
        )

    def bbox_native_to_work(self, bbox: Sequence[float]) -> Tuple[int, int, int, int]:
        """Transform a ``(x, y, w, h)`` bounding box from native pixels into working pixels."""
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        wx, wy = self.native_to_work(bx, by)
        ww = int(round(bw * self.resize_scale))
        wh = int(round(bh * self.resize_scale))
        return (
            int(round(wx)),
            int(round(wy)),
            max(1, ww) if bw > 0 else 0,
            max(1, wh) if bh > 0 else 0,
        )

    def bbox_work_to_native(self, bbox: Sequence[float]) -> Tuple[int, int, int, int]:
        """Transform a ``(x, y, w, h)`` bounding box from working pixels into native pixels."""
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        nx, ny = self.work_to_native(bx, by)
        inv_r = 1.0 / self.resize_scale
        nw = int(round(bw * inv_r))
        nh = int(round(bh * inv_r))
        return (
            int(round(nx)),
            int(round(ny)),
            max(1, nw) if bw > 0 else 0,
            max(1, nh) if bh > 0 else 0,
        )

    # ------------------------------------------------------------------ tile <-> work
    def tile_scale_to_work(self, tile: TileFrame) -> float:
        """Relative scale factor ``sc_w = R_eff / rs`` from tile-local pixels to sheet working pixels."""
        return self.resize_scale / tile.resize_scale

    def tile_origin_in_work(self, tile: TileFrame) -> Tuple[float, float]:
        """Sheet working coordinates ``(dx_w, dy_w)`` corresponding to tile-local ``(0, 0)``."""
        return (
            (tile.native_origin_x - self.crop_x0) * self.resize_scale,
            (tile.native_origin_y - self.crop_y0) * self.resize_scale,
        )

    def tile_to_work(self, tx: float, ty: float, tile: TileFrame) -> Tuple[float, float]:
        """Map tile-local working coordinates ``(tx, ty)`` to global sheet working coordinates."""
        dx_w, dy_w = self.tile_origin_in_work(tile)
        sc_w = self.tile_scale_to_work(tile)
        return (dx_w + float(tx) * sc_w, dy_w + float(ty) * sc_w)

    def work_to_tile(self, wx: float, wy: float, tile: TileFrame) -> Tuple[float, float]:
        """Exact inverse of ``tile_to_work``: map global working coordinates to tile-local coords."""
        dx_w, dy_w = self.tile_origin_in_work(tile)
        inv_sc = tile.resize_scale / self.resize_scale
        return ((float(wx) - dx_w) * inv_sc, (float(wy) - dy_w) * inv_sc)

    def bbox_tile_to_work(
        self, bbox: Sequence[float], tile: TileFrame
    ) -> Tuple[int, int, int, int]:
        """Map a ``(x, y, w, h)`` bbox from tile-local working pixels to global working pixels."""
        dx_w, dy_w = self.tile_origin_in_work(tile)
        sc_w = self.tile_scale_to_work(tile)
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        ww = int(round(bw * sc_w))
        wh = int(round(bh * sc_w))
        return (
            int(round(dx_w + bx * sc_w)),
            int(round(dy_w + by * sc_w)),
            max(1, ww) if bw > 0 else 0,
            max(1, wh) if bh > 0 else 0,
        )

    def bbox_work_to_tile(
        self, bbox: Sequence[float], tile: TileFrame
    ) -> Tuple[int, int, int, int]:
        """Map a ``(x, y, w, h)`` bbox from global working pixels to tile-local working pixels."""
        dx_w, dy_w = self.tile_origin_in_work(tile)
        inv_sc = tile.resize_scale / self.resize_scale
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        tw = int(round(bw * inv_sc))
        th = int(round(bh * inv_sc))
        return (
            int(round((bx - dx_w) * inv_sc)),
            int(round((by - dy_w) * inv_sc)),
            max(1, tw) if bw > 0 else 0,
            max(1, th) if bh > 0 else 0,
        )

    # ------------------------------------------------------------------ work <-> grid / sch
    def snap(self, val: float) -> int:
        """Snap a scalar coordinate to the nearest multiple of ``self.grid_step``."""
        return snap_to_grid(val, self.grid_step)

    def work_to_grid(self, wx: float, wy: float) -> Tuple[float, float]:
        """Continuous transform from working pixels to schematic grid units (unsnapped)."""
        return (
            float(wx) * self.grid_scale + self.grid_offset_x,
            float(wy) * self.grid_scale + self.grid_offset_y,
        )

    def grid_to_work(self, gx: float, gy: float) -> Tuple[float, float]:
        """Exact inverse of ``work_to_grid``: map schematic grid units back to working pixels."""
        inv_s = 1.0 / self.grid_scale
        return (
            (float(gx) - self.grid_offset_x) * inv_s,
            (float(gy) - self.grid_offset_y) * inv_s,
        )

    def px_to_sch(self, px: float, py: float) -> Tuple[int, int]:
        """Snap working-pixel coordinates ``(px, py)`` onto the integer schematic grid."""
        gx, gy = self.work_to_grid(px, py)
        return (snap_to_grid(gx, self.grid_step), snap_to_grid(gy, self.grid_step))

    def native_to_grid(self, nx: float, ny: float) -> Tuple[float, float]:
        """Continuous transform from native image pixels directly to schematic grid units."""
        wx, wy = self.native_to_work(nx, ny)
        return self.work_to_grid(wx, wy)

    def native_to_sch(self, nx: float, ny: float) -> Tuple[int, int]:
        """Snap native image pixel coordinates directly onto the integer schematic grid."""
        wx, wy = self.native_to_work(nx, ny)
        return self.px_to_sch(wx, wy)

    def grid_to_native(self, gx: float, gy: float) -> Tuple[float, float]:
        """Exact inverse of ``native_to_grid``: map schematic grid units to native pixels."""
        wx, wy = self.grid_to_work(gx, gy)
        return self.work_to_native(wx, wy)

    def sheet_size(
        self,
        *,
        min_w: int = 880,
        min_h: int = 680,
        margin: int = 80,
    ) -> Tuple[int, int]:
        """Compute grid-snapped schematic sheet dimensions matching legacy ``layers``/``tiled_layered``."""
        assert self.work_w is not None and self.work_h is not None
        sheet_w = max(min_w, snap_to_grid(self.work_w * self.grid_scale + self.grid_offset_x * 2 + margin, self.grid_step))
        sheet_h = max(min_h, snap_to_grid(self.work_h * self.grid_scale + self.grid_offset_y * 2 + margin, self.grid_step))
        return (sheet_w, sheet_h)

    def to_image_transform_dict(self) -> Dict[str, float]:
        """Build the ``SchematicModel.image_transform`` metadata payload."""
        return {
            "scale": round(self.native_to_grid_scale, 4),
            "offset_x": float(self.grid_offset_x),
            "offset_y": float(self.grid_offset_y),
            "img_width": float(self.native_w),
            "img_height": float(self.native_h),
        }


__all__ = ["CoordFrames", "TileFrame"]
