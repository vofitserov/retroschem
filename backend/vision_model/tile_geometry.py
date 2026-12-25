"""
Pure geometry leaf for keypoint-based symbol rotation inference, overlapping
tile-window layout / Keep-Core geometry, and collinear IC fragment merging.

Stage: Stage 0/3 (Adaptive Tiling & Rotation Geometry).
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

    def detect(self, image: Any, **kwargs: Any) -> Optional[VisionResult]:
        """Run symbol detection on a schematic image or tile crop.

        Stage: Stage 0/3 (Adaptive Tiling — Detector Structural Interface).
        Inputs: ``image`` ndarray crop/sheet in ``tile_px``/``work_px`` and optional threshold ``kwargs``.
        Outputs: ``VisionResult`` in ``image`` coordinates, or ``None`` if unavailable.
        """
        ...


# ---------------------------------------------------------------------------
# Keypoint-based LTspice rotation inference
# ---------------------------------------------------------------------------

_TWO_PIN_ROT_CLASSES = frozenset(
    {"res", "cap", "varcap", "polcap", "ind", "diode", "zener", "voltage"}
)
_TRANSISTOR_ROT_CLASSES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})


def _vector_to_rot_from_down(dx: float, dy: float) -> str:
    """Map a 2D pin vector to LTspice rotation when canonical ``R0`` points down ``(0, +1)``.

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``dx, dy`` vector components in ``orig_px``/``work_px`` matching
        ``transform_point(0, 1, rot)`` (``R0->(0,+1), R90->(-1,0), R180->(0,-1), R270->(+1,0)``).
    Outputs: Nearest cardinal LTspice rotation string (``"R0"``, ``"R90"``, ``"R180"``, or ``"R270"``).
    """
    if abs(dx) >= abs(dy):
        return "R270" if dx >= 0.0 else "R90"
    return "R0" if dy >= 0.0 else "R180"


def _vector_to_rot_from_up(dx: float, dy: float) -> str:
    """Map a 2D pin vector to LTspice rotation when canonical ``R0`` points up ``(0, -1)``.

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``dx, dy`` vector components in ``orig_px``/``work_px`` matching
        ``transform_point(0, -1, rot)`` (used by zener anode -> cathode).
    Outputs: Nearest cardinal LTspice rotation string (``"R0"``, ``"R90"``, ``"R180"``, or ``"R270"``).
    """
    if abs(dx) >= abs(dy):
        return "R90" if dx >= 0.0 else "R270"
    return "R0" if dy <= 0.0 else "R180"


def _vector_to_rot_from_right(dx: float, dy: float) -> str:
    """Map a 2D pin vector to LTspice rotation when canonical ``R0`` points right ``(+1, 0)``.

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``dx, dy`` vector components in ``orig_px``/``work_px`` matching
        ``transform_point(1, 0, rot)`` (used by B->C/E, in->out, wiper, and ic_pin exit).
    Outputs: Nearest cardinal LTspice rotation string (``"R0"``, ``"R90"``, ``"R180"``, or ``"R270"``).
    """
    if abs(dx) >= abs(dy):
        return "R0" if dx >= 0.0 else "R180"
    return "R90" if dy >= 0.0 else "R270"


def _infer_two_pin_rotation(
    comp_type: str,
    kp_map: Dict[str, VisionKeypoint],
    bbox: Tuple[int, int, int, int],
) -> str:
    """Infer rotation for 2-pin symbols and 2-to-4-pin ``ind`` windings from ``kp0 -> kp1``.

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``comp_type`` class name in ``_TWO_PIN_ROT_CLASSES``, confident ``kp_map``
        mapping pin names to ``VisionKeypoint`` in image px, and ``bbox`` ``(x, y, w, h)``.
    Outputs: Cardinal LTspice rotation string (falls back to ``"R90"`` if ``w > 1.15 * h`` else ``"R0"``).
    """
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
    """Infer rotation for 3-pin ``varres`` using wiper ``W`` direction (canonical ``R0`` right).

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: Confident ``kp_map`` (``p0``, ``p1``, ``W``) in image px and ``bbox`` ``(x, y, w, h)``.
    Outputs: Cardinal LTspice rotation string, falling back from wiper vector to ``p0 -> p1``
        and then bbox aspect ratio.
    """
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
    """Infer rotation for BJT/FET (``ctrl -> mid(p1, p2)``) and ``opamp`` (``mid(in+, in-) -> out``).

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``comp_type`` transistor or ``"opamp"`` class name, confident ``kp_map`` in
        image px, and ``bbox`` ``(x, y, w, h)``.
    Outputs: Cardinal LTspice rotation string (defaults to ``"R0"`` if reference pin is missing
        or vector length is under 2 px).
    """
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
    """Infer rotation for 2-pin quartz crystals (``p0, p1``) or 3-pin ceramic filters (``p0, p1, gnd``).

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: Confident ``kp_map`` in image px and ``bbox`` ``(x, y, w, h)``.
    Outputs: Cardinal LTspice rotation string from ``mid(p0, p1) -> gnd``, falling back to
        ``p0 -> p1`` and then bbox aspect ratio.
    """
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
    """Infer LTspice symbol rotation from predicted keypoints with bbox aspect-ratio fallback.

    Stage: Stage 3 (Rotation Geometry — Keypoint Orientation).
    Inputs: ``comp_type`` schema class name, ``keypoints`` sequence of ``VisionKeypoint``
        in image px, ``bbox`` ``(x, y, w, h)``, and ``min_kp_conf`` visibility cutoff.
    Outputs: Cardinal LTspice rotation string (``"R0"``, ``"R90"``, ``"R180"``, or ``"R270"``).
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
        """Compute non-negative pixel width of the tile window.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self.x0``, ``self.x1`` in global sheet px.
        Outputs: Non-negative integer tile width ``max(0, x1 - x0)``.
        """
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        """Compute non-negative pixel height of the tile window.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self.y0``, ``self.y1`` in global sheet px.
        Outputs: Non-negative integer tile height ``max(0, y1 - y0)``.
        """
        return max(0, self.y1 - self.y0)

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """Return full tile bounds as an ``(x0, y0, x1, y1)`` xyxy tuple.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self`` tile window coordinates in global sheet px.
        Outputs: ``(x0, y0, x1, y1)`` integer rectangle in global sheet px.
        """
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def core_rect(self) -> Tuple[int, int, int, int]:
        """Return Keep-Core interior bounds as ``(core_x0, core_y0, core_x1, core_y1)``.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self`` Keep-Core bounds in global sheet px.
        Outputs: ``(core_x0, core_y0, core_x1, core_y1)`` integer rectangle in global sheet px.
        """
        return (self.core_x0, self.core_y0, self.core_x1, self.core_y1)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return full tile bounding box as ``(x, y, w, h)``.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self`` origin and dimensions in global sheet px.
        Outputs: ``(x0, y0, width, height)`` integer tuple in global sheet px.
        """
        return (self.x0, self.y0, self.width, self.height)

    def contains_core(self, x: float, y: float) -> bool:
        """Test whether global point ``(x, y)`` lies inclusively inside this tile's Keep-Core.

        Stage: Stage 0/3 (Adaptive Tiling — Keep-Core Membership).
        Inputs: Global sheet coordinates ``(x, y)`` in ``orig_px``/``work_px``.
        Outputs: ``True`` iff ``core_x0 <= x <= core_x1`` and ``core_y0 <= y <= core_y1``.
        """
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
        """Return total number of planned tile windows (active plus skipped).

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self.windows`` list of ``TileWindow``.
        Outputs: Integer count ``len(self.windows)``.
        """
        return len(self.windows)

    @property
    def skip_ratio(self) -> float:
        """Return the fraction of planned tiles deactivated by ink gating.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self.skipped_count`` and ``self.windows``.
        Outputs: Float skip fraction in ``[0.0, 1.0]`` (``0.0`` when plan has no windows).
        """
        total = len(self.windows)
        return (self.skipped_count / float(total)) if total > 0 else 0.0

    @property
    def active_windows(self) -> List[TileWindow]:
        """Return the subset of planned tile windows marked active for inference.

        Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
        Inputs: ``self.windows`` list of ``TileWindow``.
        Outputs: New list containing every ``TileWindow`` with ``active == True``.
        """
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
    """Lay out an overlapping tile grid covering ``(img_w, img_h)`` with Keep-Core bounds.

    Stage: Stage 0 (Adaptive Tiling — Tile Geometry).
    Inputs: Sheet dimensions ``(img_w, img_h)`` in native px, ``tile_size`` in px,
        ``overlap`` fraction, ``id_prefix``, and default density/active flags.
    Outputs: ``(rows, cols, windows)`` tuple of grid shape and ``TileWindow`` list with
        ``0.45 * overlap`` interior Keep-Core insets (shared by ``detector`` and ``tile_planner``).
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
    """Score how safely interior global point ``(gx, gy)`` sits inside ``win``.

    Stage: Stage 0/3 (Adaptive Tiling — Tile Geometry).
    Inputs: Global point ``(gx, gy)``, ``win`` (``TileWindow``), and full sheet size
        ``(img_w, img_h)`` in native px; outer sheet edges are not penalized.
    Outputs: Normalized centeredness score in ``[0.0, 1.0]`` used to weight cross-tile fusion.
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
    """Test whether a global bbox stays clear of every cut interior edge of ``win``.

    Stage: Stage 0/3 (Adaptive Tiling — Tile Geometry).
    Inputs: Global xyxy bounds ``(gx0, gy0, gx1, gy1)``, ``win`` (``TileWindow``), sheet
        size ``(img_w, img_h)``, and minimum interior ``edge_clearance`` in px.
    Outputs: ``True`` iff the box clears all non-outer tile boundaries by ``edge_clearance``.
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
    """Check whether any non-IC component center lies inside the gap rectangle between ICs.

    Stage: Stage 0/3 (Tile Stitching — Collinear IC Merging).
    Inputs: ``other_centers`` sequence of ``(cx, cy)`` centers and gap xyxy bounds
        ``(gx0, gy0, gx1, gy1)`` in global sheet px.
    Outputs: ``True`` if any center falls inclusively inside the non-empty gap, else ``False``.
    """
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
    """Test whether two ``ic`` detections are aligned collinear fragments of one split IC.

    Stage: Stage 0/3 (Tile Stitching — Collinear IC Merging).
    Inputs: Two ``ic`` ``VisionDetection`` boxes ``a``, ``b``, non-IC ``other_centers``
        for intervening-component guards, and ``max_gap_px`` separation limit in sheet px.
    Outputs: ``True`` if horizontally or vertically aligned within tolerances with no
        intervening component in the gap, else ``False``.
    """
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
    """Combine two collinear ``ic`` fragment detections into one unified ``VisionDetection``.

    Stage: Stage 0/3 (Tile Stitching — Collinear IC Merging).
    Inputs: Two ``ic`` ``VisionDetection`` objects ``a``, ``b`` and sheet bounds ``(img_w, img_h)``.
    Outputs: Unified ``ic`` ``VisionDetection`` with clamped union bbox, max confidence,
        aspect-based rotation, and four synthesized corner keypoints (``p0``..``p3``).
    """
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
    """Iteratively unify collinear horizontal or vertical ``ic`` fragments into single ICs.

    Stage: Stage 0/3 (Tile Stitching — Collinear IC Merging).
    Inputs: ``detections`` sequence in global sheet px, sheet bounds ``(img_w, img_h)``,
        and ``max_gap_px`` maximum gap between split fragments.
    Outputs: New list containing all non-IC detections unchanged plus merged ``ic`` detections
        (never merges across intervening non-``gnd`` component centers).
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


def _merge_rects_along_axis(
    rects: List[Tuple[int, int, int, int]],
    *,
    main_lo: int,
    main_hi: int,
    perp_lo: int,
    perp_hi: int,
    gap_px: int,
) -> List[Tuple[int, int, int, int]]:
    """Iteratively merge axis-aligned rects aligned on one axis and touching within ``gap_px``.

    Stage: Stage 0/2 (Adaptive Tiling — Rectangle Merging).
    Inputs: ``rects`` list of ``(x0, y0, x1, y1)`` boxes in sheet px, axis index selectors
        ``(main_lo, main_hi, perp_lo, perp_hi)``, and max merge gap ``gap_px`` (4 px perp tol).
    Outputs: New list of merged ``(x0, y0, x1, y1)`` rectangles along the selected axis.
    """
    cur = rects
    changed = True
    while changed:
        changed = False
        cur.sort(key=lambda r: (r[perp_lo], r[main_lo], r[perp_hi]))
        merged_list: List[Tuple[int, int, int, int]] = []
        for rect in cur:
            merged = False
            for i in range(len(merged_list) - 1, -1, -1):
                prev = merged_list[i]
                if rect[perp_lo] - prev[perp_lo] > 4:
                    break
                if (
                    abs(rect[perp_lo] - prev[perp_lo]) <= 4
                    and abs(rect[perp_hi] - prev[perp_hi]) <= 4
                    and rect[main_lo] <= prev[main_hi] + gap_px
                    and prev[main_lo] <= rect[main_hi] + gap_px
                ):
                    merged_list[i] = (
                        min(prev[0], rect[0]),
                        min(prev[1], rect[1]),
                        max(prev[2], rect[2]),
                        max(prev[3], rect[3]),
                    )
                    merged = True
                    changed = True
                    break
            if not merged:
                merged_list.append(rect)
        cur = merged_list
    return cur


def merge_adjacent_rects(
    rects: Sequence[Tuple[int, int, int, int]],
    gap_px: int = 32,
) -> List[Tuple[int, int, int, int]]:
    """Merge touching or overlapping axis-aligned rectangles via horizontal then vertical passes.

    Stage: Stage 0/2 (Adaptive Tiling — Rectangle Merging).
    Inputs: ``rects`` sequence of ``(x0, y0, x1, y1)`` boxes in sheet px and ``gap_px``
        adjacency tolerance.
    Outputs: Merged ``(x0, y0, x1, y1)`` rectangle list sorted by ``(y0, x0)``.
    """
    if not rects:
        return []
    cur = list(rects)
    # Pass 1: Horizontal merge across aligned rows; Pass 2: Vertical merge across aligned columns.
    for main_lo, main_hi, perp_lo, perp_hi in ((0, 2, 1, 3), (1, 3, 0, 2)):
        cur = _merge_rects_along_axis(
            cur, main_lo=main_lo, main_hi=main_hi, perp_lo=perp_lo, perp_hi=perp_hi, gap_px=gap_px
        )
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
