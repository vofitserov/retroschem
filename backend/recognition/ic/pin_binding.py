"""IC perimeter wire-port synthesis and traced-net pin binding.

Stage: Stage 3 (IC Pins — Pin Binding).
Rank-0 leaf module in ``backend.recognition.ic`` (zero intra-package imports;
depends only on ``backend.common.geometry`` and ``backend.recognition.core.types``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.common.geometry import point_to_segment_dist as _point_to_segment_dist
from backend.recognition.core.types import Element, Pin


def _resolve_ic_port_xy(
    pin: Pin,
    side: str,
    out_off: float,
    iw_img: int,
    ih_img: int,
) -> Tuple[float, float]:
    """Compute image-clamped `(port_x, port_y)` for one connected IC pin.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: `pin` (`Pin` in `work_px`), `side` (`"L"|"R"|"T"|"B"`), `out_off` outward px offset, and image bounds `(iw_img, ih_img)`.
    Outputs: Clamped `(port_x, port_y)` tuple in `work_px`.
    """
    if pin.port_x is not None and pin.port_y is not None:
        px_p = float(pin.port_x)
        py_p = float(pin.port_y)
    else:
        px_p = float(pin.x if pin.x is not None else 0.0) + (
            -out_off if side == "L" else (out_off if side == "R" else 0.0)
        )
        py_p = float(pin.y if pin.y is not None else 0.0) + (
            -out_off if side == "T" else (out_off if side == "B" else 0.0)
        )
    return (
        max(0.0, min(float(iw_img - 1), px_p)),
        max(0.0, min(float(ih_img - 1), py_p)),
    )


def _build_ic_pin_ports(
    el: Element,
    pins: Sequence[Pin],
    image_shape: Tuple[int, ...],
) -> List[Pin]:
    """Build graph-tracer port `Pin` entries for every connected IC pin.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: `el` (`Element`), extracted `pins` sequence in `work_px`, and `image_shape` `(H, W, ...)`.
    Outputs: List of graph-tracer `Pin` ports (`name="pin<num>"`, outward-offset `x, y` in `work_px`, and provenance `source`).
    """
    ih_img, iw_img = image_shape[:2]
    out_off = 8.0 if el.comp_type == "ic" else 0.0
    ic_src = el.ic.ic_pin_source if el.ic is not None else None
    port_src = "nn_ic_pin" if ic_src == "nn" else "ic_pin_extractor"
    pin_ports: List[Pin] = []
    for p in pins:
        if p.connected is False:
            continue
        sd = str(p.side or "")
        px_p, py_p = _resolve_ic_port_xy(p, sd, out_off, iw_img, ih_img)
        pnum = "" if p.pin is None else str(p.pin)
        pin_ports.append(
            Pin(
                name=f"pin{pnum}",
                pin=pnum,
                side=sd,
                x=px_p,
                y=py_p,
                source=port_src,
            )
        )
    return pin_ports


def _apply_enriched_ic_pins_and_ports(
    el: Element,
    frame: Tuple[int, int, int, int],
    pins: List[Pin],
    image_shape: Tuple[int, ...],
) -> None:
    """Attach snapped frame, extracted IC pins, pin counts, and graph-tracer ports onto `el`.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: `el` (`Element`), snapped `frame` `(x, y, w, h)` in `work_px`, extracted `pins`, and `image_shape` `(H, W, ...)`.
    Outputs: Mutates `el` in-place (`bbox`, `cx`, `cy`, `ic.ic_pins`, `ic.pin_count`, `vector_evidence["pin_count"]`, and `el.pins`).
    """
    ic = el.ensure_ic()
    if (
        el.comp_type == "ic"
        or ic.has_circled_badges
        or ic.ic_pin_source == "nn"
    ):
        fx, fy, fw, fh = frame
        el.bbox = (fx, fy, fw, fh)
        el.cx = fx + 0.5 * fw
        el.cy = fy + 0.5 * fh

    ic.ic_pins = pins
    ic.pin_count = len(pins)
    el.vector_evidence["pin_count"] = len(pins)

    if el.comp_type == "ic" or len(pins) >= 4 or ic.ic_pin_source == "nn":
        pin_ports = _build_ic_pin_ports(el, pins, image_shape)
        if pin_ports:
            el.pins = pin_ports


def _match_pin_net_from_touches(
    px: float,
    py: float,
    touches: Sequence[Any],
    *,
    max_dist: float = 28.0,
) -> Optional[str]:
    """Return the net name of the nearest component touch within `max_dist` px.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: Pin port coordinates `(px, py)` in `work_px`, component `touches` sequence, and `max_dist` radius in `work_px`.
    Outputs: Nearest touch `net_name` string if distance `<= max_dist`, otherwise `None`.
    """
    if not touches:
        return None
    best_t = min(
        touches,
        key=lambda t: math.hypot(
            float(getattr(t, "x", 0.0)) - px,
            float(getattr(t, "y", 0.0)) - py,
        ),
    )
    dist = math.hypot(
        float(getattr(best_t, "x", 0.0)) - px,
        float(getattr(best_t, "y", 0.0)) - py,
    )
    if dist <= max_dist:
        return getattr(best_t, "net_name", None)
    return None


def _match_pin_net_from_segments(
    px: float,
    py: float,
    traced_segs: Sequence[Any],
    *,
    max_dist: float = 22.0,
) -> Optional[str]:
    """Return the net name of the closest traced wire segment strictly within `max_dist` px.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: Pin port coordinates `(px, py)` in `work_px`, `traced_segs` wire segments in `work_px`, and `max_dist` threshold in `work_px`.
    Outputs: Closest labeled segment `net_name` string if distance `< max_dist`, otherwise `None`.
    """
    if not traced_segs:
        return None
    best_s = None
    best_d = max_dist
    for seg in traced_segs:
        if not getattr(seg, "net_name", None):
            continue
        d = _point_to_segment_dist(
            px, py, float(seg.x1), float(seg.y1), float(seg.x2), float(seg.y2)
        )
        if d < best_d:
            best_d = d
            best_s = seg
    return best_s.net_name if best_s is not None else None


def _resolve_pin_traced_net(
    pin_obj: Dict[str, Any],
    net_map: Dict[str, Any],
    touches: Sequence[Any],
    traced_segs: Sequence[Any],
) -> Optional[str]:
    """Resolve the traced electrical net name for one connected IC pin annotation dict.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: `pin_obj` annotation dict (`work_px`), `net_map` from tracer element-pin map, component `touches`, and `traced_segs`.
    Outputs: Resolved net name string via direct pin lookup, touch proximity, or segment proximity, or `None` if unbound.
    """
    pnum = str(pin_obj.get("pin", ""))
    net = net_map.get(f"pin{pnum}") or net_map.get(pnum)
    if net:
        return str(net)
    px = float(pin_obj.get("port_x", pin_obj.get("x", 0.0)))
    py = float(pin_obj.get("port_y", pin_obj.get("y", 0.0)))
    net = _match_pin_net_from_touches(px, py, touches)
    if not net:
        net = _match_pin_net_from_segments(px, py, traced_segs)
    return str(net) if net else None


def _sync_element_ic_pin_nets(
    el: Element,
    ic_pins: Sequence[Dict[str, Any]],
) -> None:
    """Propagate bound `"net"` names from component annotations back onto `el.ic.ic_pins`.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: `el` (`Element`) and component annotation `ic_pins` sequence of pin dicts.
    Outputs: Mutates `el.ic.ic_pins` in-place (updating `.net` per pin or rebuilding via `Pin.from_dict` on length mismatch).
    """
    ic = el.ensure_ic()
    if ic.ic_pins is not None and len(ic.ic_pins) == len(ic_pins):
        for el_pin, pin_obj in zip(ic.ic_pins, ic_pins):
            if "net" in pin_obj:
                el_pin.net = pin_obj["net"]
    else:
        ic.ic_pins = [Pin.from_dict(p) for p in ic_pins]


def bind_traced_nets_to_ic_pins(
    elements: Sequence[Element],
    components: Sequence[Any],
    trace_result: Any,
) -> None:
    """Attach traced electrical net names (`"net"`) from `GraphTraceResult` onto IC pins.

    Stage: Stage 3 (IC Pins — Pin Binding).
    Inputs: Paired `elements` (`Element`), `components` (with `annotations["ic_pins"]`), and `trace_result` (`GraphTraceResult`, `work_px`).
    Outputs: Mutates `comp.annotations["ic_pins"]` and `el.ic.ic_pins` in-place, setting `"NC"` on disconnected pins and resolved net names on connected pins.
    """
    if trace_result is None:
        return
    elem_pin_nets = getattr(trace_result, "element_pin_nets", None) or {}
    comp_touches = getattr(trace_result, "comp_touches", None) or {}
    traced_segs = getattr(trace_result, "traced_segments", None) or []

    for comp_idx, (el, comp) in enumerate(zip(elements, components)):
        ic_pins = comp.annotations.get("ic_pins")
        if not ic_pins:
            continue
        net_map = elem_pin_nets.get(el.id) or {}
        touches = comp_touches.get(comp_idx) or []

        for pin_obj in ic_pins:
            if not pin_obj.get("connected", True):
                pin_obj["net"] = "NC"
                continue
            net = _resolve_pin_traced_net(pin_obj, net_map, touches, traced_segs)
            if net:
                pin_obj["net"] = net

        _sync_element_ic_pin_nets(el, ic_pins)


__all__ = [
    "_apply_enriched_ic_pins_and_ports",
    "_build_ic_pin_ports",
    "_match_pin_net_from_segments",
    "_match_pin_net_from_touches",
    "_resolve_ic_port_xy",
    "_resolve_pin_traced_net",
    "_sync_element_ic_pin_nets",
    "bind_traced_nets_to_ic_pins",
]
