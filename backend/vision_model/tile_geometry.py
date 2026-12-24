"""
Pure geometry leaf for keypoint-based symbol rotation inference, overlapping
tile-window layout / Keep-Core geometry, and collinear IC fragment merging.

Dependencies: Python stdlib + backend.vision_model.schema ONLY (zero cv2,
onnxruntime, detector, or tiler imports) so both `detector.py` and `tiler.py`
share this leaf without any circular dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from backend.vision_model.schema import (
    CLASS_PIN_NAMES,
    VisionDetection,
    VisionKeypoint,
    VisionResult,
)


# ---------------------------------------------------------------------------
# Structural typing protocol for detectors passed into tiling helpers
# ---------------------------------------------------------------------------


class DetectorLike(Protocol):
    """Structural protocol satisfied by VisionDetector and mock test detectors."""

    def detect(self, image: Any, **kwargs: Any) -> Optional[VisionResult]: ...


# ---------------------------------------------------------------------------
# Keypoint-based LTspice rotation inference
# ---------------------------------------------------------------------------

_TWO_PIN_ROT_CLASSES = frozenset(
    {"res", "cap", "varcap", "polcap", "ind", "diode", "zener", "voltage"}
)
_TRANSISTOR_ROT_CLASSES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})


def _vector_to_rot_from_down(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (0, +1) (down).
    Matches backend.vintage_library.transform_point(0, 1, rot):
      R0 -> (0, +1), R90 -> (-1, 0), R180 -> (0, -1), R270 -> (+1, 0).
    """
    if abs(dx) >= abs(dy):
        return "R270" if dx >= 0.0 else "R90"
    return "R0" if dy >= 0.0 else "R180"


def _vector_to_rot_from_up(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (0, -1) (up).
    Matches backend.vintage_library.transform_point(0, -1, rot) (used by zener A -> K):
      R0 -> (0, -1), R90 -> (+1, 0), R180 -> (0, +1), R270 -> (-1, 0).
    """
    if abs(dx) >= abs(dy):
        return "R90" if dx >= 0.0 else "R270"
    return "R0" if dy <= 0.0 else "R180"


def _vector_to_rot_from_right(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (+1, 0) (right).
    Matches backend.vintage_library.transform_point(1, 0, rot) (used by B->C/E, in->out, pri->sec):
      R0 -> (+1, 0), R90 -> (0, +1), R180 -> (-1, 0), R270 -> (0, -1).
    """
    if abs(dx) >= abs(dy):
        return "R0" if dx >= 0.0 else "R180"
    return "R90" if dy >= 0.0 else "R270"


def _infer_two_pin_rotation(
    comp_type: str,
    kp_map: Dict[str, VisionKeypoint],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Infer rotation for 2-pin components and 2-to-4-pin `ind` windings from kp0 -> kp1."""
    _, _, w, h = bbox
    pin_names = CLASS_PIN_NAMES[comp_type]
    k0 = kp_map.get(pin_names[0])
    k1 = kp_map.get(pin_names[1])
    if k0 is not None and k1 is not None:
        dx = k1.x - k0.x
        dy = k1.y - k0.y
        if math.hypot(dx, dy) >= 2.0:
            if comp_type == "zener":
                return _vector_to_rot_from_up(dx, dy)
            return _vector_to_rot_from_down(dx, dy)
    return "R90" if w > h * 1.15 else "R0"


def _infer_varres_rotation(
    kp_map: Dict[str, VisionKeypoint],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Infer rotation for 3-pin `varres` (canonical R0 wiper W points right (+1, 0))."""
    x, y, w, h = bbox
    k0 = kp_map.get("p0")
    k1 = kp_map.get("p1")
    kw = kp_map.get("W")
    if kw is not None:
        if k0 is not None and k1 is not None:
            mx = 0.5 * (k0.x + k1.x)
            my = 0.5 * (k0.y + k1.y)
        else:
            mx = x + 0.5 * w
            my = y + 0.5 * h
        dx = kw.x - mx
        dy = kw.y - my
        if math.hypot(dx, dy) >= 2.0:
            return _vector_to_rot_from_right(dx, dy)
    if k0 is not None and k1 is not None:
        dx = k1.x - k0.x
        dy = k1.y - k0.y
        if math.hypot(dx, dy) >= 2.0:
            return _vector_to_rot_from_down(dx, dy)
    return "R90" if w > h * 1.15 else "R0"


def _infer_transistor_or_opamp_rotation(
    comp_type: str,
    kp_map: Dict[str, VisionKeypoint],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Infer rotation for BJT/FET (ctrl -> mid(p1, p2)) and op-amp (mid(in+, in-) -> out)."""
    x, y, w, h = bbox
    if comp_type == "opamp":
        k_ref = kp_map.get("out")
        k_a = kp_map.get("in_pos")
        k_b = kp_map.get("in_neg")
        sign = 1.0  # vec = k_ref - mid(k_a, k_b)
    else:
        ctrl_name, p1_name, p2_name = CLASS_PIN_NAMES[comp_type]
        k_ref = kp_map.get(ctrl_name)
        k_a = kp_map.get(p1_name)
        k_b = kp_map.get(p2_name)
        sign = -1.0  # vec = mid(k_a, k_b) - k_ref

    if k_ref is None:
        return "R0"

    if k_a is not None and k_b is not None:
        mx = 0.5 * (k_a.x + k_b.x)
        my = 0.5 * (k_a.y + k_b.y)
    elif k_a is not None or k_b is not None:
        other = k_a if k_a is not None else k_b
        assert other is not None
        mx, my = other.x, other.y
    else:
        mx = x + 0.5 * w
        my = y + 0.5 * h

    dx = sign * (k_ref.x - mx)
    dy = sign * (k_ref.y - my)
    if math.hypot(dx, dy) >= 2.0:
        return _vector_to_rot_from_right(dx, dy)
    return "R0"


def _infer_crystal_rotation(
    kp_map: Dict[str, VisionKeypoint],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Infer rotation for 2-pin quartz crystal (`p0`, `p1`) or 3-pin ceramic filter (`p0`, `p1`, `gnd`)."""
    x, y, w, h = bbox
    k0 = kp_map.get("p0")
    k1 = kp_map.get("p1")
    kg = kp_map.get("gnd")
    if kg is not None:
        if k0 is not None and k1 is not None:
            mx = 0.5 * (k0.x + k1.x)
            my = 0.5 * (k0.y + k1.y)
        elif k0 is not None or k1 is not None:
            other = k0 if k0 is not None else k1
            assert other is not None
            mx, my = other.x, other.y
        else:
            mx = x + 0.5 * w
            my = y + 0.5 * h
        dx = kg.x - mx
        dy = kg.y - my
        if math.hypot(dx, dy) >= 2.0:
            return _vector_to_rot_from_down(dx, dy)
    if k0 is not None and k1 is not None:
        dx = k1.x - k0.x
        dy = k1.y - k0.y
        if math.hypot(dx, dy) >= 2.0:
            return _vector_to_rot_from_down(dx, dy)
    return "R90" if w > h * 1.15 else "R0"


def infer_rotation_from_keypoints(
    comp_type: str,
    keypoints: Sequence[VisionKeypoint],
    bbox: Tuple[int, int, int, int],
    min_kp_conf: float = 0.25,
) -> str:
    """
    Infer LTspice component rotation ('R0', 'R90', 'R180', 'R270') directly from
    predicted keypoint geometry, falling back to bbox aspect ratio when keypoints
    are low-confidence.
    """
    x, y, w, h = bbox
    kp_map = {kp.name: kp for kp in keypoints if kp.conf >= min_kp_conf}

    if comp_type in _TWO_PIN_ROT_CLASSES:
        return _infer_two_pin_rotation(comp_type, kp_map, bbox)

    if comp_type == "varres":
        return _infer_varres_rotation(kp_map, bbox)

    if comp_type in _TRANSISTOR_ROT_CLASSES or comp_type == "opamp":
        return _infer_transistor_or_opamp_rotation(comp_type, kp_map, bbox)

    if comp_type == "gnd":
        k_gnd = kp_map.get("gnd")
        if k_gnd is not None:
            dx = (x + 0.5 * w) - k_gnd.x
            dy = (y + 0.5 * h) - k_gnd.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R0"

    if comp_type == "antenna":
        k_p0 = kp_map.get("p0")
        if k_p0 is not None:
            dx = k_p0.x - (x + 0.5 * w)
            dy = k_p0.y - (y + 0.5 * h)
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R0"

    if comp_type == "crystal":
        return _infer_crystal_rotation(kp_map, bbox)

    if comp_type == "ic_pin":
        k_pin = kp_map.get("pin")
        k_exit = kp_map.get("exit")
        if k_pin is not None and k_exit is not None:
            dx = k_exit.x - k_pin.x
            dy = k_exit.y - k_pin.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        return "R0"

    return "R0"


# ---------------------------------------------------------------------------
# Tile-window dataclasses & overlapping grid geometry
# ---------------------------------------------------------------------------


@dataclass
class TileWindow:
    """Single overlapping tile window with Keep-Core stitching bounds and activity metrics."""

    tile_id: str
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    ink_density: float
    edge_density: float
    active: bool

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """Full tile rectangle as (x0, y0, x1, y1)."""
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def core_rect(self) -> Tuple[int, int, int, int]:
        """Keep-Core interior rectangle as (core_x0, core_y0, core_x1, core_y1)."""
        return (self.core_x0, self.core_y0, self.core_x1, self.core_y1)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Full tile bounding box as (x, y, w, h)."""
        return (self.x0, self.y0, self.width, self.height)

    def contains_core(self, x: float, y: float) -> bool:
        """Return True if global point (x, y) lies inside this tile's Keep-Core region."""
        return (
            self.core_x0 <= x <= self.core_x1
            and self.core_y0 <= y <= self.core_y1
        )


@dataclass
class LargeSheetTilePlan:
    """Auto-calibrated overlapping tile layout and ink-gating summary for a large sheet."""

    img_width: int
    img_height: int
    estimated_symbol_px: float
    tile_size: int
    overlap: float
    rows: int
    cols: int
    windows: List[TileWindow]
    active_count: int
    skipped_count: int

    @property
    def total_tiles(self) -> int:
        return len(self.windows)

    @property
    def skip_ratio(self) -> float:
        total = len(self.windows)
        return (self.skipped_count / float(total)) if total > 0 else 0.0

    @property
    def active_windows(self) -> List[TileWindow]:
        return [w for w in self.windows if w.active]


def compute_tile_windows(
    img_w: int,
    img_h: int,
    tile_size: int,
    overlap: float,
    *,
    id_prefix: str = "tile",
    default_ink_density: float = 0.0,
    default_edge_density: float = 0.0,
    default_active: bool = True,
) -> Tuple[int, int, List[TileWindow]]:
    """Lay out an overlapping tile grid covering `(img_w, img_h)` with Keep-Core bounds.

    Returns `(rows, cols, windows)`. Single canonical window-grid generator shared by
    `detector._compute_tile_windows`, `estimate_symbol_scale_and_plan_tiles`, and
    `build_medium_tile_plan`.
    """
    tw = min(tile_size, img_w)
    th = min(tile_size, img_h)
    stride_x = max(64, int(round(tw * (1.0 - overlap))))
    stride_y = max(64, int(round(th * (1.0 - overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    rows, cols = len(ys), len(xs)
    inset_x = int(round(tw * overlap * 0.45))
    inset_y = int(round(th * overlap * 0.45))

    windows: List[TileWindow] = []
    for r, y0 in enumerate(ys):
        y1 = min(img_h, y0 + th)
        cy0 = 0 if r == 0 else min(y1 - 1, y0 + inset_y)
        cy1 = img_h if r == rows - 1 else max(cy0 + 1, y1 - inset_y)
        for c, x0 in enumerate(xs):
            x1 = min(img_w, x0 + tw)
            cx0 = 0 if c == 0 else min(x1 - 1, x0 + inset_x)
            cx1 = img_w if c == cols - 1 else max(cx0 + 1, x1 - inset_x)
            windows.append(
                TileWindow(
                    tile_id=f"{id_prefix}_r{r:02d}_c{c:02d}",
                    row=r,
                    col=c,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    core_x0=cx0,
                    core_y0=cy0,
                    core_x1=cx1,
                    core_y1=cy1,
                    ink_density=default_ink_density,
                    edge_density=default_edge_density,
                    active=default_active,
                )
            )
    return rows, cols, windows


def tile_centeredness(
    gx: float,
    gy: float,
    win: TileWindow,
    img_w: int,
    img_h: int,
) -> float:
    """
    Score in [0, 1] reflecting how safely interior (gx, gy) sits within ``win``.
    Outer image boundaries (x0==0, y0==0, x1==img_w, y1==img_h) are not penalized.
    """
    half_w = max(1.0, 0.5 * float(win.x1 - win.x0))
    half_h = max(1.0, 0.5 * float(win.y1 - win.y0))

    d_left = 1.0 if win.x0 <= 0 else (gx - win.x0) / half_w
    d_right = 1.0 if win.x1 >= img_w else (win.x1 - gx) / half_w
    d_top = 1.0 if win.y0 <= 0 else (gy - win.y0) / half_h
    d_bot = 1.0 if win.y1 >= img_h else (win.y1 - gy) / half_h
    return max(0.0, min(1.0, float(min(d_left, d_right, d_top, d_bot))))


def is_unclipped_in_tile(
    gx0: float,
    gy0: float,
    gx1: float,
    gy1: float,
    win: TileWindow,
    img_w: int,
    img_h: int,
    edge_clearance: float = 12.0,
) -> bool:
    """
    Return True if the full global bbox stays at least ``edge_clearance`` pixels
    inside every cut interior edge of ``win`` (outer sheet edges are not cut).
    """
    if win.x0 > 0 and gx0 < win.x0 + edge_clearance:
        return False
    if win.x1 < img_w and gx1 > win.x1 - edge_clearance:
        return False
    if win.y0 > 0 and gy0 < win.y0 + edge_clearance:
        return False
    if win.y1 < img_h and gy1 > win.y1 - edge_clearance:
        return False
    return True


# ---------------------------------------------------------------------------
# Collinear IC fragment merging & adjacent rectangle merging
# ---------------------------------------------------------------------------


def _has_component_in_gap(
    other_centers: Sequence[Tuple[float, float]],
    gx0: float,
    gy0: float,
    gx1: float,
    gy1: float,
) -> bool:
    if gx1 <= gx0 or gy1 <= gy0:
        return False
    for ocx, ocy in other_centers:
        if gx0 <= ocx <= gx1 and gy0 <= ocy <= gy1:
            return True
    return False


def _can_merge_collinear_ics(
    a: VisionDetection,
    b: VisionDetection,
    other_centers: Sequence[Tuple[float, float]],
    max_gap_px: float,
) -> bool:
    ax0, ay0, aw, ah = a.bbox
    bx0, by0, bw, bh = b.bbox
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh

    # Case 1: Horizontal co-linear DIP fragments (same top & bottom edges)
    y_ov = max(0, min(ay1, by1) - max(ay0, by0))
    min_h = max(1.0, float(min(ah, bh)))
    if (
        y_ov / min_h >= 0.58
        and abs(ay0 - by0) <= max(38.0, 0.35 * min_h)
        and abs(ay1 - by1) <= max(38.0, 0.35 * min_h)
    ):
        h_gap = max(ax0, bx0) - min(ax1, bx1)
        if h_gap <= max_gap_px:
            if h_gap > 4.0 and _has_component_in_gap(
                other_centers,
                float(min(ax1, bx1)),
                float(min(ay0, by0)),
                float(max(ax0, bx0)),
                float(max(ay1, by1)),
            ):
                return False
            return True

    # Case 2: Vertical co-linear DIP fragments (same left & right edges)
    x_ov = max(0, min(ax1, bx1) - max(ax0, bx0))
    min_w = max(1.0, float(min(aw, bw)))
    if (
        x_ov / min_w >= 0.58
        and abs(ax0 - bx0) <= max(38.0, 0.35 * min_w)
        and abs(ax1 - bx1) <= max(38.0, 0.35 * min_w)
    ):
        v_gap = max(ay0, by0) - min(ay1, by1)
        if v_gap <= max_gap_px:
            if v_gap > 4.0 and _has_component_in_gap(
                other_centers,
                float(min(ax0, bx0)),
                float(min(ay1, by1)),
                float(max(ax1, bx1)),
                float(max(ay0, by0)),
            ):
                return False
            return True

    return False


def _union_ic_detections(
    a: VisionDetection,
    b: VisionDetection,
    img_w: int,
    img_h: int,
) -> VisionDetection:
    ax0, ay0, aw, ah = a.bbox
    bx0, by0, bw, bh = b.bbox
    ux0 = max(0, min(ax0, bx0))
    uy0 = max(0, min(ay0, by0))
    ux1 = min(img_w, max(ax0 + aw, bx0 + bw)) if img_w > 0 else max(ax0 + aw, bx0 + bw)
    uy1 = min(img_h, max(ay0 + ah, by0 + bh)) if img_h > 0 else max(ay0 + ah, by0 + bh)
    uw, uh = max(1, ux1 - ux0), max(1, uy1 - uy0)
    best_conf = float(max(a.confidence, b.confidence))
    kpts = [
        VisionKeypoint(name="p0", x=float(ux0 + 0.1 * uw), y=float(uy0), conf=best_conf),
        VisionKeypoint(name="p1", x=float(ux1 - 0.1 * uw), y=float(uy0), conf=best_conf),
        VisionKeypoint(name="p2", x=float(ux1 - 0.1 * uw), y=float(uy1), conf=best_conf),
        VisionKeypoint(name="p3", x=float(ux0 + 0.1 * uw), y=float(uy1), conf=best_conf),
    ]
    return VisionDetection(
        class_id=a.class_id,
        comp_type="ic",
        bbox=(ux0, uy0, uw, uh),
        cx=0.5 * (ux0 + ux1),
        cy=0.5 * (uy0 + uy1),
        confidence=best_conf,
        rotation="R0" if uw >= uh else "R90",
        keypoints=kpts,
    )


def merge_collinear_ic_detections(
    detections: Sequence[VisionDetection],
    img_w: int,
    img_h: int,
    max_gap_px: float = 22.0,
) -> List[VisionDetection]:
    """
    Unify co-linear horizontal or vertical `ic` box fragments (e.g. a wide 750px DIP-16 IC
    that straddled a tile seam or was split across left/right halves) into ONE single `ic`
    detection without ever merging distinct adjacent ICs separated by wires/components.
    """
    ics = [d for d in detections if d.comp_type == "ic"]
    others = [d for d in detections if d.comp_type != "ic"]
    if len(ics) <= 1:
        return list(detections)

    # Precompute centers of non-IC components so two distinct ICs with a component between them never merge
    other_centers = [(o.cx, o.cy) for o in others if o.comp_type != "gnd"]

    merged = list(ics)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                if _can_merge_collinear_ics(merged[i], merged[j], other_centers, max_gap_px):
                    merged[i] = _union_ic_detections(merged[i], merged[j], img_w, img_h)
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break

    return others + merged


def merge_adjacent_rects(
    rects: Sequence[Tuple[int, int, int, int]],
    gap_px: int = 32,
) -> List[Tuple[int, int, int, int]]:
    """Merge touching/overlapping axis-aligned (x0, y0, x1, y1) rectangles cleanly."""
    if not rects:
        return []

    # Pass 1: Horizontal merge for same-band rows.
    # Sort by x0 before y1 and require symmetric interval adjacency (x0 <= px1+gap AND px0 <= x1+gap)
    # so a right-side trimmed tile (y1 slightly smaller) can NEVER merge across the full sheet with x0=0.
    cur = list(rects)
    changed = True
    while changed:
        changed = False
        cur.sort(key=lambda r: (r[1], r[0], r[3]))
        merged_h: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in cur:
            merged = False
            for i in range(len(merged_h) - 1, -1, -1):
                px0, py0, px1, py1 = merged_h[i]
                if y0 - py0 > 4:
                    break
                if (
                    abs(y0 - py0) <= 4
                    and abs(y1 - py1) <= 4
                    and x0 <= px1 + gap_px
                    and px0 <= x1 + gap_px
                ):
                    merged_h[i] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
                    merged = True
                    changed = True
                    break
            if not merged:
                merged_h.append((x0, y0, x1, y1))
        cur = merged_h

    # Pass 2: Vertical merge for aligned columns (same symmetric adjacency guard).
    changed = True
    while changed:
        changed = False
        cur.sort(key=lambda r: (r[0], r[1], r[2]))
        merged_v: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in cur:
            merged = False
            for i in range(len(merged_v) - 1, -1, -1):
                px0, py0, px1, py1 = merged_v[i]
                if x0 - px0 > 4:
                    break
                if (
                    abs(x0 - px0) <= 4
                    and abs(x1 - px1) <= 4
                    and y0 <= py1 + gap_px
                    and py0 <= y1 + gap_px
                ):
                    merged_v[i] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
                    merged = True
                    changed = True
                    break
            if not merged:
                merged_v.append((x0, y0, x1, y1))
        cur = merged_v

    cur.sort(key=lambda r: (r[1], r[0]))
    return cur


__all__ = [
    "DetectorLike",
    "LargeSheetTilePlan",
    "TileWindow",
    "compute_tile_windows",
    "infer_rotation_from_keypoints",
    "is_unclipped_in_tile",
    "merge_adjacent_rects",
    "merge_collinear_ic_detections",
    "tile_centeredness",
]
