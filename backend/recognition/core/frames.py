"""Unified coordinate frame transformations for native, working, tile, and schematic grid spaces.

Stage: Core Shared Types/Frames (Coordinate Spaces).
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
        """Validate non-negative tile dimensions and positive resize scale.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` in `native` pixel units.
        Outputs: None; raises `ValueError` if `w < 0`, `h < 0`, or `resize_scale <= 0`.
        """
        if self.w < 0 or self.h < 0:
            raise ValueError(f"TileFrame dimensions must be non-negative, got ({self.w}, {self.h})")
        if self.resize_scale <= 0.0:
            raise ValueError(f"TileFrame resize_scale must be positive, got {self.resize_scale}")

    @property
    def x1(self) -> int:
        """Return the exclusive right edge of the tile in sheet-native pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`x0`, `w`).
        Outputs: Integer `x0 + w` in sheet-native `orig_px`.
        """
        return self.x0 + self.w

    @property
    def y1(self) -> int:
        """Return the exclusive bottom edge of the tile in sheet-native pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`y0`, `h`).
        Outputs: Integer `y0 + h` in sheet-native `orig_px`.
        """
        return self.y0 + self.h

    @property
    def native_origin_x(self) -> int:
        """Return the uncropped native x-origin of this tile (`orig_x0 + x0`).

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`orig_x0`, `x0`).
        Outputs: Integer x-origin in uncropped `orig_px`.
        """
        return self.orig_x0 + self.x0

    @property
    def native_origin_y(self) -> int:
        """Return the uncropped native y-origin of this tile (`orig_y0 + y0`).

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`orig_y0`, `y0`).
        Outputs: Integer y-origin in uncropped `orig_px`.
        """
        return self.orig_y0 + self.y0

    @property
    def work_w(self) -> int:
        """Compute tile working-canvas width scaled by `resize_scale`.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`w`, `resize_scale`).
        Outputs: Rounded integer width in `tile_px` (`0` when `w == 0`).
        """
        return max(1, int(round(self.w * self.resize_scale))) if self.w > 0 else 0

    @property
    def work_h(self) -> int:
        """Compute tile working-canvas height scaled by `resize_scale`.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `TileFrame` (`h`, `resize_scale`).
        Outputs: Rounded integer height in `tile_px` (`0` when `h == 0`).
        """
        return max(1, int(round(self.h * self.resize_scale))) if self.h > 0 else 0

    def tile_to_native(self, tx: float, ty: float) -> Tuple[float, float]:
        """Convert tile-local working coordinates `(tx, ty)` to native pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `tx, ty` float coordinates in `tile_px`.
        Outputs: `(nx, ny)` float coordinates in uncropped `orig_px`.
        """
        inv_rs = 1.0 / self.resize_scale
        return (
            self.native_origin_x + float(tx) * inv_rs,
            self.native_origin_y + float(ty) * inv_rs,
        )

    def native_to_tile(self, nx: float, ny: float) -> Tuple[float, float]:
        """Convert native pixels `(nx, ny)` to tile-local working coordinates.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `nx, ny` float coordinates in uncropped `orig_px`.
        Outputs: `(tx, ty)` float coordinates in `tile_px`.
        """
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
        """Validate frame bounds/scales and derive default `work_w`/`work_h` if omitted.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` frozen `CoordFrames` instance.
        Outputs: None; populates `work_w`/`work_h` via `object.__setattr__` when `None`, or raises `ValueError`.
        """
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
        """Construct `CoordFrames` using grid constants from a `PipelineConfig`.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: Native `(native_w, native_h)`, `config` (`PipelineConfig`), plus optional scale, crop origin, working dims, and page rotation.
        Outputs: Frozen `CoordFrames` mapping between `orig_px`, `work_px`, `tile_px`, and `schematic_grid`.
        """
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
        """Return combined scale factor `resize_scale * grid_scale` from native px to grid units.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `self` `CoordFrames`.
        Outputs: Scalar float `RS` converting `orig_px` lengths into `schematic_grid` units.
        """
        return self.resize_scale * self.grid_scale

    def with_resize_scale(
        self,
        resize_scale: float,
        *,
        work_w: Optional[int] = None,
        work_h: Optional[int] = None,
    ) -> "CoordFrames":
        """Return a new `CoordFrames` with an updated `resize_scale` and working dimensions.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: New `resize_scale` float and optional explicit `(work_w, work_h)` in `work_px`.
        Outputs: Updated immutable `CoordFrames` copy.
        """
        return replace(self, resize_scale=float(resize_scale), work_w=work_w, work_h=work_h)

    def with_grid_scale(
        self,
        grid_scale: float,
        *,
        offset_x: Optional[float] = None,
        offset_y: Optional[float] = None,
    ) -> "CoordFrames":
        """Return a new `CoordFrames` with an updated `grid_scale` and optional grid offsets.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: New `grid_scale` float and optional `offset_x`/`offset_y` in `schematic_grid` units.
        Outputs: Updated immutable `CoordFrames` copy.
        """
        return replace(
            self,
            grid_scale=float(grid_scale),
            grid_offset_x=self.grid_offset_x if offset_x is None else float(offset_x),
            grid_offset_y=self.grid_offset_y if offset_y is None else float(offset_y),
        )

    # ------------------------------------------------------------------ native <-> work
    def native_to_work(self, x: float, y: float) -> Tuple[float, float]:
        """Map native image pixel coordinates `(x, y)` into working canvas coordinates.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(x, y)` float point in `orig_px`.
        Outputs: `(wx, wy)` float point in `work_px`.
        """
        return (
            (float(x) - self.crop_x0) * self.resize_scale,
            (float(y) - self.crop_y0) * self.resize_scale,
        )

    def work_to_native(self, x: float, y: float) -> Tuple[float, float]:
        """Map working-canvas coordinates `(x, y)` back to native image pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(x, y)` float point in `work_px`.
        Outputs: `(nx, ny)` float point in `orig_px` (exact inverse of `native_to_work`).
        """
        inv_r = 1.0 / self.resize_scale
        return (
            float(x) * inv_r + self.crop_x0,
            float(y) * inv_r + self.crop_y0,
        )

    def bbox_native_to_work(self, bbox: Sequence[float]) -> Tuple[int, int, int, int]:
        """Transform a `(x, y, w, h)` bounding box from native pixels into working pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `bbox` 4-sequence `(x, y, w, h)` in `orig_px`.
        Outputs: Rounded integer `(wx, wy, ww, wh)` bbox in `work_px`.
        """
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
        """Transform a `(x, y, w, h)` bounding box from working pixels into native pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `bbox` 4-sequence `(x, y, w, h)` in `work_px`.
        Outputs: Rounded integer `(nx, ny, nw, nh)` bbox in `orig_px`.
        """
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
        """Compute relative scale factor `resize_scale / tile.resize_scale` from tile to sheet work space.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `tile` `TileFrame` carrying per-tile `resize_scale`.
        Outputs: Float scale factor `sc_w` converting `tile_px` lengths into global `work_px`.
        """
        return self.resize_scale / tile.resize_scale

    def tile_origin_in_work(self, tile: TileFrame) -> Tuple[float, float]:
        """Compute sheet working coordinates `(dx_w, dy_w)` for tile-local `(0, 0)`.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `tile` `TileFrame`.
        Outputs: `(dx_w, dy_w)` float origin offset in global `work_px`.
        """
        return (
            (tile.native_origin_x - self.crop_x0) * self.resize_scale,
            (tile.native_origin_y - self.crop_y0) * self.resize_scale,
        )

    def tile_to_work(self, tx: float, ty: float, tile: TileFrame) -> Tuple[float, float]:
        """Map tile-local working coordinates `(tx, ty)` to global sheet working coordinates.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(tx, ty)` float point in `tile_px` and its `tile` `TileFrame`.
        Outputs: `(wx, wy)` float point in global `work_px`.
        """
        dx_w, dy_w = self.tile_origin_in_work(tile)
        sc_w = self.tile_scale_to_work(tile)
        return (dx_w + float(tx) * sc_w, dy_w + float(ty) * sc_w)

    def work_to_tile(self, wx: float, wy: float, tile: TileFrame) -> Tuple[float, float]:
        """Map global working coordinates `(wx, wy)` back to tile-local working coordinates.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(wx, wy)` float point in global `work_px` and target `tile` `TileFrame`.
        Outputs: `(tx, ty)` float point in `tile_px` (exact inverse of `tile_to_work`).
        """
        dx_w, dy_w = self.tile_origin_in_work(tile)
        inv_sc = tile.resize_scale / self.resize_scale
        return ((float(wx) - dx_w) * inv_sc, (float(wy) - dy_w) * inv_sc)

    def bbox_tile_to_work(
        self, bbox: Sequence[float], tile: TileFrame
    ) -> Tuple[int, int, int, int]:
        """Map a `(x, y, w, h)` bbox from tile-local working pixels to global working pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `bbox` 4-sequence `(x, y, w, h)` in `tile_px` and source `tile` `TileFrame`.
        Outputs: Rounded integer `(wx, wy, ww, wh)` bbox in global `work_px`.
        """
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
        """Map a `(x, y, w, h)` bbox from global working pixels to tile-local working pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `bbox` 4-sequence `(x, y, w, h)` in global `work_px` and target `tile` `TileFrame`.
        Outputs: Rounded integer `(tx, ty, tw, th)` bbox in `tile_px`.
        """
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
        """Snap a scalar coordinate to the nearest multiple of `self.grid_step`.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `val` continuous float coordinate in `schematic_grid` units.
        Outputs: Snapped integer coordinate on the `grid_step` lattice.
        """
        return snap_to_grid(val, self.grid_step)

    def work_to_grid(self, wx: float, wy: float) -> Tuple[float, float]:
        """Transform working pixels to continuous schematic grid units (unsnapped).

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(wx, wy)` float point in `work_px`.
        Outputs: `(gx, gy)` continuous float point in `schematic_grid` units.
        """
        return (
            float(wx) * self.grid_scale + self.grid_offset_x,
            float(wy) * self.grid_scale + self.grid_offset_y,
        )

    def grid_to_work(self, gx: float, gy: float) -> Tuple[float, float]:
        """Transform schematic grid units back to working pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(gx, gy)` float point in `schematic_grid` units.
        Outputs: `(wx, wy)` float point in `work_px` (exact inverse of `work_to_grid`).
        """
        inv_s = 1.0 / self.grid_scale
        return (
            (float(gx) - self.grid_offset_x) * inv_s,
            (float(gy) - self.grid_offset_y) * inv_s,
        )

    def px_to_sch(self, px: float, py: float) -> Tuple[int, int]:
        """Snap working-pixel coordinates `(px, py)` onto the integer schematic grid.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(px, py)` float point in `work_px`.
        Outputs: Grid-snapped `(sx, sy)` integer coordinates in `schematic_grid` (multiples of `grid_step`).
        """
        gx, gy = self.work_to_grid(px, py)
        return (snap_to_grid(gx, self.grid_step), snap_to_grid(gy, self.grid_step))

    def native_to_grid(self, nx: float, ny: float) -> Tuple[float, float]:
        """Transform native image pixels directly to continuous schematic grid units.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(nx, ny)` float point in `orig_px`.
        Outputs: `(gx, gy)` continuous float point in `schematic_grid` units.
        """
        wx, wy = self.native_to_work(nx, ny)
        return self.work_to_grid(wx, wy)

    def native_to_sch(self, nx: float, ny: float) -> Tuple[int, int]:
        """Snap native image pixel coordinates directly onto the integer schematic grid.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(nx, ny)` float point in `orig_px`.
        Outputs: Grid-snapped `(sx, sy)` integer coordinates in `schematic_grid`.
        """
        wx, wy = self.native_to_work(nx, ny)
        return self.px_to_sch(wx, wy)

    def grid_to_native(self, gx: float, gy: float) -> Tuple[float, float]:
        """Map schematic grid units directly back to native image pixels.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: `(gx, gy)` float point in `schematic_grid` units.
        Outputs: `(nx, ny)` float point in `orig_px` (exact inverse of `native_to_grid`).
        """
        wx, wy = self.grid_to_work(gx, gy)
        return self.work_to_native(wx, wy)

    def sheet_size(
        self,
        *,
        min_w: int = 880,
        min_h: int = 680,
        margin: int = 80,
    ) -> Tuple[int, int]:
        """Compute grid-snapped schematic sheet dimensions with minimum bounds and margin.

        Stage: Core Shared Types/Frames (Coordinate Spaces).
        Inputs: Minimum `(min_w, min_h)` and border `margin` in `schematic_grid` units.
        Outputs: `(sheet_w, sheet_h)` grid-snapped integer schematic canvas dimensions.
        """
        assert self.work_w is not None and self.work_h is not None
        sheet_w = max(min_w, snap_to_grid(self.work_w * self.grid_scale + self.grid_offset_x * 2 + margin, self.grid_step))
        sheet_h = max(min_h, snap_to_grid(self.work_h * self.grid_scale + self.grid_offset_y * 2 + margin, self.grid_step))
        return (sheet_w, sheet_h)

    def to_image_transform_dict(self) -> Dict[str, float]:
        """Build the `SchematicModel.image_transform` metadata payload.

        Stage: Stage 8 (Reporting — Coordinate Metadata).
        Inputs: `self` `CoordFrames`.
        Outputs: Dictionary with `scale`, `offset_x`, `offset_y`, `img_width`, and `img_height`.
        """
        return {
            "scale": round(self.native_to_grid_scale, 4),
            "offset_x": float(self.grid_offset_x),
            "offset_y": float(self.grid_offset_y),
            "img_width": float(self.native_w),
            "img_height": float(self.native_h),
        }


__all__ = ["CoordFrames", "TileFrame"]
