"""Inductor tap geometry projection and pixel exit-side probing.

Rank-0 leaf module in ``backend/recognition/coils/`` (zero runtime imports from
``backend.vision_model``, ``backend.ocr``, ``backend.recognition.stages``, or
sibling coil modules):
  - ``compute_ind_tap_geometry``: axial fraction & right-hand bulge-normal offset across R0/R90/R180/R270
  - ``build_ind_pins_and_taps``: convert NN ``ind`` keypoints into ``Pin`` objects and ``coil_taps`` metadata
  - ``refine_ind_tap_sides_pixel``: probe perpendicular wire ink on spine-aligned middle taps
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.recognition.core.types import Element, Pin
from backend.vintage_library import transform_point, transform_side

if TYPE_CHECKING:
    from backend.vision_model.schema import VisionDetection

_IND_TAP_MIN_CONF: float = 0.30


def _infer_port_side(px: float, py: float, bbox: Tuple[int, int, int, int]) -> str:
    """Return the nearest bounding-box side ('L', 'R', 'T', 'B') for a pin coordinate.

    Stage: Stage 3 (Coils — Inductor Tap Geometry).
    Inputs: Pin coordinates `(px, py)` and component `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: Single-character side string `'L'`, `'R'`, `'T'`, or `'B'`.
    """
    x, y, w, h = bbox
    cx = x + 0.5 * max(1, w)
    cy = y + 0.5 * max(1, h)
    dx = (px - cx) / max(1.0, 0.5 * w)
    dy = (py - cy) / max(1.0, 0.5 * h)
    if abs(dx) >= abs(dy):
        return "L" if dx < 0 else "R"
    return "T" if dy < 0 else "B"


def compute_ind_tap_geometry(
    rotation: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    tap_xy: Tuple[float, float],
) -> Dict[str, Any]:
    """Project an inductor middle-tap coordinate onto the coil axis and bulge normal.

    Stage: Stage 3 (Coils — Inductor Tap Geometry).
    Inputs: Rigid symbol `rotation` (`R0`/`R90`/`R180`/`R270`), coil end-lead coordinates
        `p0` and `p1`, and middle-tap point `tap_xy` in `work_px`.
    Outputs: Dict containing raw/clamped axial fraction (`t_raw`, `t`), signed lateral
        offset `lat_px`, local R0 exit side (`"L"` spine / `"R"` bulge), world exit side
        (`"L"|"R"|"T"|"B"`), axial `span`, unit axis `(ux, uy)`, and bulge normal `(bx, by)`.
    """
    rot = str(rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        rot = "R0"
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    span = math.hypot(dx, dy)
    if span >= 2.0:
        ux, uy = dx / span, dy / span
    else:
        tx_u, ty_u = transform_point(0, 1, rot)
        ux, uy = float(tx_u), float(ty_u)
        span = 1.0
    # Canonical bulge normal matches `transform_point(1, 0, rot)` for all 4 rotations:
    #   R0: (+1, 0), R90: (0, +1), R180: (-1, 0), R270: (0, -1).
    bx, by = uy, -ux
    rx = float(tap_xy[0]) - float(p0[0])
    ry = float(tap_xy[1]) - float(p0[1])
    t_raw = (rx * ux + ry * uy) / span
    lat_px = rx * bx + ry * by
    local_side = "R" if lat_px > 0.0 else "L"
    world_side = transform_side(local_side, rot)
    return {
        "t_raw": t_raw,
        "t": max(0.10, min(0.90, t_raw)),
        "lat_px": lat_px,
        "local_side": local_side,
        "world_side": world_side,
        "span": span,
        "ux": ux,
        "uy": uy,
        "bx": bx,
        "by": by,
    }


def build_ind_pins_and_taps(
    det: VisionDetection,
    *,
    end_min_conf: float = 0.20,
    tap_min_conf: float = _IND_TAP_MIN_CONF,
) -> Tuple[List[Pin], List[Dict[str, Any]], str]:
    """Convert an `ind` detection's `(p0, p1, tap1, tap2)` keypoints into pins and tap metadata.

    Stage: Stage 3 (Coils — Inductor Tap Geometry).
    Inputs: `det` (`VisionDetection` in `work_px`), `end_min_conf` threshold for `p0`/`p1`,
        and `tap_min_conf` threshold for `tap1`/`tap2`.
    Outputs: Tuple `(pins, coil_taps_meta, axis)` where `pins` are typed `Pin` objects,
        `coil_taps_meta` lists deduplicated axial tap dicts with local/world sides, and
        `axis` is `"V"` or `"H"`.
    """
    rot = str(det.rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        rot = "R90" if det.bbox[2] > det.bbox[3] * 1.15 else "R0"
    axis = "H" if rot in ("R90", "R270") else "V"

    kp_by_name = {kp.name: kp for kp in (det.keypoints or ())}
    kp0 = kp_by_name.get("p0")
    kp1 = kp_by_name.get("p1")

    pins: List[Pin] = []
    for pname, kp in (("p0", kp0), ("p1", kp1)):
        if kp is not None and float(kp.conf) >= end_min_conf:
            pins.append(
                Pin(
                    name=pname,
                    x=float(kp.x),
                    y=float(kp.y),
                    conf=float(kp.conf),
                    side=_infer_port_side(kp.x, kp.y, det.bbox),
                    source="vision",
                )
            )

    # Reference p0 -> p1 endpoints for tap axial fraction & bulge-normal side projection
    if (
        kp0 is not None
        and kp1 is not None
        and float(kp0.conf) >= end_min_conf
        and float(kp1.conf) >= end_min_conf
        and math.hypot(float(kp1.x) - float(kp0.x), float(kp1.y) - float(kp0.y)) >= 4.0
    ):
        ref_p0 = (float(kp0.x), float(kp0.y))
        ref_p1 = (float(kp1.x), float(kp1.y))
    else:
        bx, by, bw, bh = det.bbox
        ux_r, uy_r = transform_point(0, 1, rot)
        half_span = 0.5 * float(bh if axis == "V" else bw)
        ref_p0 = (det.cx - ux_r * half_span, det.cy - uy_r * half_span)
        ref_p1 = (det.cx + ux_r * half_span, det.cy + uy_r * half_span)

    raw_taps: List[Dict[str, Any]] = []
    for tk_name in ("tap1", "tap2"):
        tk = kp_by_name.get(tk_name)
        if tk is None or float(tk.conf) < tap_min_conf:
            continue
        geom = compute_ind_tap_geometry(rot, ref_p0, ref_p1, (float(tk.x), float(tk.y)))
        t_raw = float(geom["t_raw"])
        span = float(geom["span"])
        # Reject degenerate taps collapsed onto either end lead
        if not (0.08 <= t_raw <= 0.92):
            continue
        min_end_d = max(4.0, 0.08 * span)
        if (
            math.hypot(float(tk.x) - ref_p0[0], float(tk.y) - ref_p0[1]) < min_end_d
            or math.hypot(float(tk.x) - ref_p1[0], float(tk.y) - ref_p1[1]) < min_end_d
        ):
            continue
        raw_taps.append({
            "x": float(tk.x),
            "y": float(tk.y),
            "conf": float(tk.conf),
            "t_raw": t_raw,
            "t": float(geom["t"]),
            "side": str(geom["local_side"]),
            "world_side": str(geom["world_side"]),
            "lat_px": float(geom["lat_px"]),
        })

    # Order axially from p0 -> p1 and deduplicate near-identical same-side taps
    raw_taps.sort(key=lambda item: (item["t_raw"], -item["conf"]))
    dedup_taps: List[Dict[str, Any]] = []
    for cand in raw_taps:
        dup_idx: Optional[int] = None
        for idx_e, ex in enumerate(dedup_taps):
            if ex["side"] == cand["side"] and abs(ex["t_raw"] - cand["t_raw"]) < 0.06:
                dup_idx = idx_e
                break
        if dup_idx is not None:
            if cand["conf"] > dedup_taps[dup_idx]["conf"]:
                dedup_taps[dup_idx] = cand
        else:
            dedup_taps.append(cand)

    coil_taps_meta: List[Dict[str, Any]] = []
    for idx_t, tap in enumerate(dedup_taps):
        t_name = "tap" if len(dedup_taps) == 1 else f"tap{idx_t + 1}"
        pins.append(
            Pin(
                name=t_name,
                x=round(tap["x"], 1),
                y=round(tap["y"], 1),
                conf=round(tap["conf"], 4),
                side=tap["world_side"],
                lead_exit_dir=tap["world_side"],
                local_side=tap["side"],
                tap_fraction=round(tap["t"], 3),
                lat_px=round(tap["lat_px"], 2),
                is_middle_tap=True,
                source="vision",
            )
        )
        coil_taps_meta.append({
            "name": t_name,
            "t": round(tap["t"], 3),
            "side": tap["side"],
            "world_side": tap["world_side"],
            "x": round(tap["x"], 1),
            "y": round(tap["y"], 1),
            "conf": round(tap["conf"], 4),
            "lat_px": round(tap["lat_px"], 2),
        })

    return pins, coil_taps_meta, axis


def _probe_dir_ink(
    bin_u8: np.ndarray,
    px: float,
    py: float,
    dx_u: int,
    dy_u: int,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    half_band: int,
) -> float:
    """Measure strongest linear ink continuity in a corridor just outside a coil edge.

    Stage: Stage 3 (Coils — Inductor Tap Pixel Probing).
    Inputs: Binary uint8 ink mask `bin_u8` (`0`/`1`, `work_px`), tap anchor `(px, py)`,
        unit probe direction `(dx_u, dy_u)`, component bbox `(bx, by, bw, bh)`, and
        half-corridor width `half_band` in px.
    Outputs: Maximum single-row (horizontal) or single-column (vertical) mean ink density
        in `[0.0, 1.0]`.
    """
    h, w = bin_u8.shape[:2]
    reach = max(14, min(36, int(round(0.70 * min(bw, bh) + 12))))
    if dx_u != 0:
        x_edge = (bx + bw) if dx_u > 0 else bx
        x0 = x_edge + 1 if dx_u > 0 else max(0, x_edge - reach)
        x1 = min(w, x_edge + 1 + reach) if dx_u > 0 else x_edge
        y0, y1 = max(0, int(round(py)) - half_band), min(h, int(round(py)) + half_band + 1)
        if x1 - x0 < 5 or y1 <= y0:
            return 0.0
        strip = bin_u8[y0:y1, x0:x1]
        row_means = strip.mean(axis=1)
        return float(row_means.max()) if row_means.size else 0.0
    y_edge = (by + bh) if dy_u > 0 else by
    y0 = y_edge + 1 if dy_u > 0 else max(0, y_edge - reach)
    y1 = min(h, y_edge + 1 + reach) if dy_u > 0 else y_edge
    x0, x1 = max(0, int(round(px)) - half_band), min(w, int(round(px)) + half_band + 1)
    if y1 - y0 < 5 or x1 <= x0:
        return 0.0
    strip = bin_u8[y0:y1, x0:x1]
    col_means = strip.mean(axis=0)
    return float(col_means.max()) if col_means.size else 0.0


def refine_ind_tap_sides_pixel(
    binary: np.ndarray,
    elements: Sequence[Element],
    stroke_w: float,
) -> None:
    """Resolve exit side of spine-aligned `ind` middle taps by probing exiting wire ink.

    Stage: Stage 3 (Coils — Verifier Step `ind_tap_sides`).
    Inputs: Text-free binary foreground mask `binary` (`work_px`), `elements` sequence,
        and estimated wire `stroke_w` in px.
    Outputs: None (mutates `el.coil.coil_taps`, matching middle-tap `Pin` side/exit fields,
        and `el.vector_evidence["coil_taps"]` in place for borderline taps with `|lat_px| <= 3.5`).
    """
    if binary is None or binary.size == 0:
        return

    bin_u8 = (binary > 0).astype(np.uint8)
    sw = max(1.5, float(stroke_w))
    half_band = max(3, int(round(1.8 * sw)))

    for el in elements:
        if el.comp_type != "ind":
            continue
        taps = el.coil.coil_taps if el.coil is not None else None
        if not taps:
            continue
        rot = str(el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        bx, by, bw, bh = el.bbox
        rx_u, ry_u = transform_point(1, 0, rot)   # local "R" (bulge) world dir
        lx_u, ly_u = -rx_u, -ry_u                 # local "L" (spine) world dir

        for tap in taps:
            lat_px = abs(float(tap.get("lat_px", 99.0)))
            if lat_px > 3.5:
                continue
            tx = float(tap.get("x", el.cx))
            ty = float(tap.get("y", el.cy))
            sc_r = _probe_dir_ink(bin_u8, tx, ty, rx_u, ry_u, bx, by, bw, bh, half_band)
            sc_l = _probe_dir_ink(bin_u8, tx, ty, lx_u, ly_u, bx, by, bw, bh, half_band)
            new_local: Optional[str] = None
            if sc_r >= 0.42 and sc_r >= sc_l + 0.20:
                new_local = "R"
            elif sc_l >= 0.42 and sc_l >= sc_r + 0.20:
                new_local = "L"
            if new_local is not None and new_local != tap.get("side"):
                new_world = transform_side(new_local, rot)
                tap["side"] = new_local
                tap["world_side"] = new_world
                tname = str(tap.get("name", ""))
                for p in el.pins:
                    if p.is_middle_tap and str(p.name or "") == tname:
                        p.side = new_world
                        p.lead_exit_dir = new_world
                        p.local_side = new_local
        if el.vector_evidence is not None and el.coil is not None and el.coil.coil_taps is not None:
            el.vector_evidence["coil_taps"] = [dict(t) for t in el.coil.coil_taps]


_build_ind_pins_and_taps = build_ind_pins_and_taps
_refine_ind_tap_sides_pixel = refine_ind_tap_sides_pixel

__all__ = [
    "_IND_TAP_MIN_CONF",
    "_build_ind_pins_and_taps",
    "_refine_ind_tap_sides_pixel",
    "build_ind_pins_and_taps",
    "compute_ind_tap_geometry",
    "refine_ind_tap_sides_pixel",
]
