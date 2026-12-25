"""Stage 6 rare 5+-pin inductor perpendicular spine-wire tap fallback (`TAP3+`).

Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
Isolated companion leaf module to ``backend.recognition.coils.layout``: when a
4-pin NN ``ind`` (already carrying ``tap1`` & ``tap2``) has an additional traced
wire terminating perpendicularly on its interior spine between ``p0`` and ``p1``
away from existing taps, attaches it as ``TAP3+``, rebuilds ``custom_pins`` /
``custom_bbox``, and binds its ``PinTouch`` before schematic projection.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.wires.schema import PinTouch
from backend.vintage_library import (
    build_tapped_ind_custom_pins,
    transform_point,
    transform_side,
)


def _resolve_coil_spine_endpoints(
    el: Element,
    rot: str,
    coil_len: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float, float, float, float]]:
    """Resolve a coil's spine endpoints, span, unit spine axis, and local right normal.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `el` inductor `Element`, `rot` cardinal LTspice rotation, and `coil_len` fallback length in `work_px`.
    Outputs: `(p0, p1, span, ux, uy, bx_n, by_n)` in `work_px`, or `None` if `span < 12.0`.
    """
    p0_pin = next(
        (p for p in el.pins if str(p.name or "").lower() in ("p0", "1") and p.x is not None and p.y is not None),
        None,
    )
    p1_pin = next(
        (p for p in el.pins if str(p.name or "").lower() in ("p1", "2") and p.x is not None and p.y is not None),
        None,
    )
    if p0_pin is not None and p1_pin is not None:
        p0 = (float(p0_pin.x), float(p0_pin.y))
        p1 = (float(p1_pin.x), float(p1_pin.y))
    else:
        ux_r, uy_r = transform_point(0, 1, rot)
        p0 = (el.cx - 0.5 * coil_len * ux_r, el.cy - 0.5 * coil_len * uy_r)
        p1 = (el.cx + 0.5 * coil_len * ux_r, el.cy + 0.5 * coil_len * uy_r)

    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    span = math.hypot(dx, dy)
    if span < 12.0:
        return None
    ux, uy = dx / span, dy / span
    return p0, p1, span, ux, uy, uy, -ux


def _match_perpendicular_segment_to_coil_wall(
    seg: Any,
    perp_orient: str,
    bbox: Tuple[int, int, int, int],
    min_seg_len: float,
    wall_tol: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]]:
    """Match a perpendicular traced wire segment terminating on one side wall of a coil bbox.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `seg` traced segment (`work_px`), `perp_orient` (`'H'`/`'V'`), `bbox` `(x, y, w, h)` in `work_px`, `min_seg_len`, and `wall_tol` in px.
    Outputs: `(near_pt, far_pt, wall_gap, seg_len)` in `work_px`, or `None` if passing through or outside tolerances.
    """
    bx, by, bw, bh = bbox
    is_h = perp_orient == "H"
    seg_len = abs(seg.x2 - seg.x1) if is_h else abs(seg.y2 - seg.y1)
    if seg_len < min_seg_len:
        return None
    cross = 0.5 * ((seg.y1 + seg.y2) if is_h else (seg.x1 + seg.x2))
    c0, c1 = (by, by + bh) if is_h else (bx, bx + bw)
    if cross < c0 or cross > c1:
        return None
    p0, p1 = (seg.x1, seg.x2) if is_h else (seg.y1, seg.y2)
    lo, hi = (p0, p1) if p0 <= p1 else (p1, p0)
    w0, span_w = (bx, bw) if is_h else (by, bh)
    if lo < w0 - 4.0 and hi > w0 + span_w + 4.0:
        return None
    if lo < w0 - 4.0 and (w0 - wall_tol) <= hi <= (w0 + 0.70 * span_w):
        near_pt = (hi, cross) if is_h else (cross, hi)
        far_pt = (lo, cross) if is_h else (cross, lo)
        return near_pt, far_pt, max(0.0, w0 - hi), seg_len
    if hi > w0 + span_w + 4.0 and (w0 + 0.30 * span_w) <= lo <= (w0 + span_w + wall_tol):
        near_pt = (lo, cross) if is_h else (cross, lo)
        far_pt = (hi, cross) if is_h else (cross, hi)
        return near_pt, far_pt, max(0.0, lo - (w0 + span_w)), seg_len
    return None


def _collect_coil_spine_approaches(
    traced_segments: Sequence[Any],
    bbox: Tuple[int, int, int, int],
    rot: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    span: float,
    ux: float,
    uy: float,
    bx_n: float,
    by_n: float,
    coil_thick: float,
) -> List[Dict[str, Any]]:
    """Gather perpendicular traced wire segments terminating cleanly on an inductor's interior spine.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `traced_segments`, `bbox`, `rot`, spine geometry `(p0, p1, span, ux, uy, bx_n, by_n)`, and `coil_thick` in `work_px`.
    Outputs: List of candidate tap approach dicts with spine fraction `t`, `local_side`, `world_side`, `near_pt`, `wall_gap`, and `seg_len`.
    """
    perp_orient = "V" if rot in ("R90", "R270") else "H"
    wall_tol = max(12.0, 0.42 * coil_thick)
    min_seg_len = max(10.0, 0.30 * coil_thick)
    min_end_clear = max(8.0, 0.10 * span)

    approaches: List[Dict[str, Any]] = []
    for seg in traced_segments:
        if seg.orient != perp_orient or not seg.net_name:
            continue
        matched = _match_perpendicular_segment_to_coil_wall(seg, perp_orient, bbox, min_seg_len, wall_tol)
        if matched is None:
            continue
        near_pt, far_pt, wall_gap, seg_len = matched
        t_raw = ((near_pt[0] - p0[0]) * ux + (near_pt[1] - p0[1]) * uy) / span
        if not (0.12 <= t_raw <= 0.88):
            continue
        if (
            math.hypot(near_pt[0] - p0[0], near_pt[1] - p0[1]) < min_end_clear
            or math.hypot(near_pt[0] - p1[0], near_pt[1] - p1[1]) < min_end_clear
        ):
            continue
        out_x, out_y = far_pt[0] - near_pt[0], far_pt[1] - near_pt[1]
        local_side = "R" if (out_x * bx_n + out_y * by_n) > 0.0 else "L"
        approaches.append({
            "seg": seg,
            "net_name": seg.net_name,
            "near_pt": near_pt,
            "t_raw": t_raw,
            "t": max(0.10, min(0.90, t_raw)),
            "local_side": local_side,
            "world_side": transform_side(local_side, rot),
            "wall_gap": wall_gap,
            "seg_len": seg_len,
        })
    return approaches


def _select_valid_extra_spine_taps(
    approaches: Sequence[Dict[str, Any]],
    existing_taps: Sequence[Dict[str, Any]],
    claimed_nets: Set[str],
    ex_tap_info: List[Tuple[float, str, float, float]],
    min_end_clear: float,
) -> List[Dict[str, Any]]:
    """Filter spine approaches against pass-through crossings, claimed nets, and existing taps.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `approaches` dicts, `existing_taps`, `claimed_nets`, mutable `ex_tap_info` `(t, side, x, y)` list, and `min_end_clear` in `work_px`.
    Outputs: Accepted extra-tap approach dicts (capped at 4 total taps); appends accepted taps into `ex_tap_info` in place.
    """
    new_cands: List[Dict[str, Any]] = []
    seen_nets: Set[str] = set(claimed_nets)
    for cand in sorted(approaches, key=lambda a: (a["wall_gap"], -a["seg_len"])):
        net_nm = cand["net_name"]
        if net_nm in seen_nets:
            continue
        is_pass_through = any(
            other is not cand
            and other["net_name"] == net_nm
            and other["local_side"] != cand["local_side"]
            and abs(other["t_raw"] - cand["t_raw"]) <= 0.07
            for other in approaches
        )
        if is_pass_through:
            continue
        nx, ny = cand["near_pt"]
        too_close = False
        for et_t, et_side, et_x, et_y in ex_tap_info:
            if et_side == cand["local_side"] and abs(cand["t_raw"] - et_t) < 0.08:
                too_close = True
                break
            if math.hypot(nx - et_x, ny - et_y) < min_end_clear:
                too_close = True
                break
        if too_close:
            continue
        seen_nets.add(net_nm)
        ex_tap_info.append((cand["t_raw"], cand["local_side"], nx, ny))
        new_cands.append(cand)
        if len(existing_taps) + len(new_cands) >= 4:
            break
    return new_cands


def _merge_and_rename_coil_taps(
    existing_taps: Sequence[Dict[str, Any]],
    new_cands: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Merge existing and newly discovered spine taps monotonically along `p0 -> p1` and renumber them.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `existing_taps` metadata dicts and `new_cands` accepted approach dicts.
    Outputs: `(combined, final_taps, rename_map)` where `final_taps` are cleaned `tap1..tapN` dicts and `rename_map` maps old-to-new names.
    """
    combined: List[Dict[str, Any]] = []
    for idx_e, et in enumerate(existing_taps):
        entry = dict(et)
        entry["_orig_name"] = str(et.get("name") or f"tap{idx_e + 1}")
        entry["_is_new"] = False
        combined.append(entry)
    for cand in new_cands:
        nx, ny = cand["near_pt"]
        combined.append({
            "name": "",
            "t": round(float(cand["t"]), 3),
            "side": cand["local_side"],
            "world_side": cand["world_side"],
            "x": round(float(nx), 1),
            "y": round(float(ny), 1),
            "conf": 0.85,
            "source": "spine_wire_fallback",
            "_orig_name": None,
            "_is_new": True,
            "_net_name": cand["net_name"],
        })

    combined.sort(key=lambda item: float(item.get("t", 0.5)))

    rename_map: Dict[str, str] = {}
    final_taps: List[Dict[str, Any]] = []
    for idx_f, item in enumerate(combined):
        new_name = f"tap{idx_f + 1}"
        orig_nm = item.get("_orig_name")
        if orig_nm and orig_nm != new_name:
            rename_map[orig_nm] = new_name
        item["name"] = new_name
        final_taps.append({k: v for k, v in item.items() if not k.startswith("_")})
    return combined, final_taps, rename_map


def _commit_extra_spine_taps(
    trace: Any,
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    touches: List[Any],
    combined: Sequence[Dict[str, Any]],
    final_taps: Sequence[Dict[str, Any]],
    rename_map: Dict[str, str],
) -> None:
    """Commit merged 5+-pin coil taps onto element pins, trace touches, and schematic custom pins.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `trace`, `c_idx` component index, `el` `Element`, `comp` `ComponentModel`, `touches` list, `combined`, `final_taps`, and `rename_map`.
    Outputs: None; mutates `el.pins`, `el.coil`, `el.vector_evidence`, `comp.custom_pins`/`custom_bbox`/`annotations`, and `trace` in place.
    """
    new_pins: List[Pin] = []
    for p in el.pins:
        p_copy = copy.deepcopy(p)
        pn = str(p_copy.name or "")
        if pn in rename_map:
            p_copy.name = rename_map[pn]
        new_pins.append(p_copy)
    for item in combined:
        if item.get("_is_new"):
            new_pins.append(
                Pin(
                    name=item["name"],
                    x=float(item["x"]),
                    y=float(item["y"]),
                    conf=float(item["conf"]),
                    side=item["world_side"],
                    lead_exit_dir=item["world_side"],
                    local_side=item["side"],
                    tap_fraction=float(item["t"]),
                    is_middle_tap=True,
                    source="spine_wire_fallback",
                )
            )
    el.pins = new_pins

    if rename_map:
        for t_obj in touches:
            if t_obj.port_name in rename_map:
                t_obj.port_name = rename_map[t_obj.port_name]

    for item in combined:
        if item.get("_is_new"):
            net_nm = str(item["_net_name"])
            touches.append(
                PinTouch(
                    x=float(item["x"]),
                    y=float(item["y"]),
                    net_name=net_nm,
                    port_name=str(item["name"]),
                    side=str(item["world_side"]),
                    dist=0,
                    from_keypoint=True,
                )
            )
            trace.net_to_comp_indices.setdefault(net_nm, set()).add(c_idx)
    trace.comp_touches[c_idx] = touches

    cpins, cbbox = build_tapped_ind_custom_pins(final_taps)
    comp.custom_pins = cpins
    comp.custom_bbox = cbbox
    coil = el.ensure_coil()
    coil.is_tapped_coil = True
    coil.has_center_tap = True
    coil.coil_taps = [dict(t) for t in final_taps]
    if comp.annotations is None:
        comp.annotations = {}
    for tgt_ann in (comp.annotations, el.vector_evidence):
        if tgt_ann is not None:
            tgt_ann["is_tapped_coil"] = True
            tgt_ann["has_center_tap"] = True
            tgt_ann["coil_taps"] = [dict(t) for t in final_taps]


def _attach_extra_ind_spine_taps(
    trace: Any,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
) -> int:
    """Attach rare 5+-pin inductor perpendicular spine-wire taps (`TAP3+`) before schematic projection.

    Stage: Stage 6 (Coils — Extra Spine-Tap Fallback).
    Inputs: `trace` wire-trace result (`work_px`), `comp_elements` `Element` sequence, and paired `components` `ComponentModel` sequence.
    Outputs: Count of newly attached extra spine taps (`int`); updates `el`, `comp`, and `trace` in place.
    """
    if not trace.traced_segments or not comp_elements:
        return 0

    attached_total = 0
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if el.comp_type != "ind" or comp.type != "ind":
            continue
        existing_taps = list((el.coil.coil_taps if el.coil is not None else None) or [])
        if len(existing_taps) < 2:
            continue

        rot = str(comp.rotation or el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        is_horiz = rot in ("R90", "R270")
        _, _, bw, bh = el.bbox
        coil_thick = float(max(6, bh if is_horiz else bw))
        coil_len = float(max(12, bw if is_horiz else bh))

        spine_geom = _resolve_coil_spine_endpoints(el, rot, coil_len)
        if spine_geom is None:
            continue
        p0, p1, span, ux, uy, bx_n, by_n = spine_geom
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]

        touches = trace.comp_touches.get(c_idx, [])
        claimed_nets: Set[str] = {t.net_name for t in touches if t.from_keypoint and t.net_name}
        ex_tap_info: List[Tuple[float, str, float, float]] = [
            (
                float(et.get("t", et.get("tap_fraction", 0.5))),
                str(et.get("side", "R")).upper(),
                float(et.get("x", p0[0] + float(et.get("t", et.get("tap_fraction", 0.5))) * dx)),
                float(et.get("y", p0[1] + float(et.get("t", et.get("tap_fraction", 0.5))) * dy)),
            )
            for et in existing_taps
        ]

        approaches = _collect_coil_spine_approaches(
            trace.traced_segments, el.bbox, rot, p0, p1, span, ux, uy, bx_n, by_n, coil_thick
        )
        if not approaches:
            continue

        min_end_clear = max(8.0, 0.10 * span)
        new_cands = _select_valid_extra_spine_taps(
            approaches, existing_taps, claimed_nets, ex_tap_info, min_end_clear
        )
        if not new_cands:
            continue

        combined, final_taps, rename_map = _merge_and_rename_coil_taps(existing_taps, new_cands)
        _commit_extra_spine_taps(trace, c_idx, el, comp, touches, combined, final_taps, rename_map)
        attached_total += len(new_cands)

    return attached_total


attach_extra_ind_spine_taps = _attach_extra_ind_spine_taps

__all__ = [
    "_attach_extra_ind_spine_taps",
    "attach_extra_ind_spine_taps",
]
