"""Polarized capacitor (`+`) mark attachment and axial pin ordering verifier.

Leaf verifier module under ``backend/recognition/verifiers/`` (zero runtime
imports from ``backend.vision_model``, ``backend.ocr``, ``backend.recognition.wires``,
or ``backend.recognition.stages``):
  - ``PLUS_SIDE_TO_POLCAP_ROT``: canonical LTspice rotation table mapping `'T'|'R'|'B'|'L'` -> `'R0'|'R90'|'R180'|'R270'`
  - ``order_and_set_polcap_pins``: enforce ordered `[+, -]` axial pins with opposite-edge synthesis guard
  - ``attach_vision_cap_plus_marks``: attach confident YOLO `cap_plus` marks to adjacent `cap`/`polcap` elements
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.recognition.core.types import Element, Pin

if TYPE_CHECKING:
    from backend.vision_model.schema import VisionResult

_OPPOSITE_SIDE: Dict[str, str] = {"L": "R", "R": "L", "T": "B", "B": "T"}

# Canonical LTspice `polcap` rotation mapping (verified against `vintage_library.py`):
# `polcap` has PinDef("+", 16, 0, 1) and PinDef("-", 16, 64, 2).
#   R0:   +(16, 0),  -(16, 64)  => '+' at TOP    ("T")
#   R90:  +(0, 16),  -(-64, 16) => '+' at RIGHT  ("R")
#   R180: +(-16, 0), -(-16,-64) => '+' at BOTTOM ("B")
#   R270: +(0, -16), -(64, -16) => '+' at LEFT   ("L")
PLUS_SIDE_TO_POLCAP_ROT: Dict[str, str] = {
    "T": "R0",
    "R": "R90",
    "B": "R180",
    "L": "R270",
}


def _set_type_refined_from(el: Element, old_type: str) -> None:
    """Record the original pre-refinement component type on `el.labels` if unset.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: `el` (`Element`) and its prior `old_type` class string.
    Outputs: None (mutates `el.labels.type_refined_from` in place).
    """
    lbl = el.ensure_labels()
    if lbl.type_refined_from is None:
        lbl.type_refined_from = old_type


def _edge_point_on_bbox(
    bbox: Tuple[int, int, int, int],
    side: str,
    axis_coord: float,
) -> Tuple[float, float]:
    """Compute a clamped pin anchor point on one bounding-box edge along an axial line.

    Stage: Stage 3 (Verifiers — Polcap Pin Ordering).
    Inputs: Component `bbox` `(bx, by, bw, bh)` in `work_px`, target `side` (`'T'|'B'|'L'|'R'`),
        and perpendicular `axis_coord` (`x` for `'T'`/`'B'`, `y` for `'L'`/`'R'`).
    Outputs: Rounded `(x, y)` coordinate tuple lying on the requested bbox edge.
    """
    bx, by, bw, bh = bbox
    if side == "T":
        ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
        return round(ax, 1), round(float(by), 1)
    if side == "B":
        ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
        return round(ax, 1), round(float(by + bh), 1)
    if side == "L":
        ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
        return round(float(bx), 1), round(ay, 1)
    ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
    return round(float(bx + bw), 1), round(ay, 1)


def _axial_pin_sep(pa: Pin, pb: Pin, is_vert: bool) -> float:
    """Compute axial separation in pixels between two candidate capacitor pins.

    Stage: Stage 3 (Verifiers — Polcap Pin Ordering).
    Inputs: Two `Pin` objects `pa`, `pb` (`work_px`) and orientation flag `is_vert`.
    Outputs: Non-negative float distance along the vertical or horizontal capacitor axis.
    """
    return abs(float(pa.y) - float(pb.y)) if is_vert else abs(float(pa.x) - float(pb.x))


def order_and_set_polcap_pins(el: Element, plus_side: str) -> None:
    """Order `el.pins` as `[+, -]` along the capacitor axis, synthesizing missing opposite leads.

    Stage: Stage 3 (Verifiers — Polcap Pin Ordering).
    Inputs: `el` (`Element` in `work_px`) and positive-terminal side `plus_side` (`'T'|'B'|'L'|'R'`).
    Outputs: None (replaces `el.pins` in place with two `Pin` objects named `'+'` and `'-'`).
    """
    opp_side = _OPPOSITE_SIDE[plus_side]
    bx, by, bw, bh = el.bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    is_vert = plus_side in ("T", "B")
    axis_span = float(bh if is_vert else bw)
    min_sep = 0.35 * max(1.0, axis_span)

    existing = [copy.deepcopy(p) for p in el.pins if p.x is not None and p.y is not None]
    by_side: Dict[str, Pin] = {}
    for p in existing:
        sd = str(p.side or "").upper()
        if sd in ("T", "B", "L", "R") and sd not in by_side:
            by_side[sd] = p

    pos_pin: Optional[Pin] = None
    neg_pin: Optional[Pin] = None

    # 1. Both explicit axial sides present and cleanly separated along capacitor axis
    if plus_side in by_side and opp_side in by_side:
        cand_p = copy.deepcopy(by_side[plus_side])
        cand_n = copy.deepcopy(by_side[opp_side])
        if _axial_pin_sep(cand_p, cand_n, is_vert) >= min_sep:
            pos_pin = cand_p
            neg_pin = cand_n

    # 2. Only ONE explicit axial side present (keep it, synthesize opposite pin along its axial lead!)
    if pos_pin is None and neg_pin is None:
        if plus_side in by_side and opp_side not in by_side:
            pos_pin = copy.deepcopy(by_side[plus_side])
            axis_c = float(pos_pin.x) if is_vert else float(pos_pin.y)
            nx, ny = _edge_point_on_bbox(el.bbox, opp_side, axis_c)
            neg_pin = Pin(x=nx, y=ny, source="cap_polarity_detector")
        elif opp_side in by_side and plus_side not in by_side:
            neg_pin = copy.deepcopy(by_side[opp_side])
            axis_c = float(neg_pin.x) if is_vert else float(neg_pin.y)
            px, py = _edge_point_on_bbox(el.bbox, plus_side, axis_c)
            pos_pin = Pin(x=px, y=py, source="cap_polarity_detector")

    # 3. Unlabeled-side pins fallback: accept extreme pair ONLY if separated >= 0.35 * axis_span
    if (pos_pin is None or neg_pin is None) and len(existing) >= 2:
        if plus_side == "T":
            ordered = sorted(existing, key=lambda p: float(p.y))
        elif plus_side == "B":
            ordered = sorted(existing, key=lambda p: -float(p.y))
        elif plus_side == "L":
            ordered = sorted(existing, key=lambda p: float(p.x))
        else:
            ordered = sorted(existing, key=lambda p: -float(p.x))
        cand_p, cand_n = copy.deepcopy(ordered[0]), copy.deepcopy(ordered[-1])
        if _axial_pin_sep(cand_p, cand_n, is_vert) >= min_sep:
            pos_pin = cand_p
            neg_pin = cand_n

    # 4. Final fallback: synthesize both pins cleanly on opposite bbox edges
    if pos_pin is None or neg_pin is None:
        axis_c = cx if is_vert else cy
        px, py = _edge_point_on_bbox(el.bbox, plus_side, axis_c)
        nx, ny = _edge_point_on_bbox(el.bbox, opp_side, axis_c)
        pos_pin = Pin(x=px, y=py, source="cap_polarity_detector")
        neg_pin = Pin(x=nx, y=ny, source="cap_polarity_detector")

    pos_pin.name = "+"
    pos_pin.extras["polarity"] = "+"
    pos_pin.side = plus_side

    neg_pin.name = "-"
    neg_pin.extras["polarity"] = "-"
    neg_pin.side = opp_side

    el.pins = [pos_pin, neg_pin]


def _plus_mark_confidence(pm: Any) -> float:
    """Extract float detection confidence from a `VisionCapPlus`-like object.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: `pm` detection exposing `.confidence` or `.conf`.
    Outputs: Confidence score as a float (default `0.0`).
    """
    c = getattr(pm, "confidence", None)
    if c is None:
        c = getattr(pm, "conf", 0.0)
    return float(c)


def _is_inside_non_gnd_body(px: float, py: float, elements: Sequence[Element]) -> bool:
    """Check whether a candidate `+` mark lies strictly inside any non-ground component body.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: Mark center `(px, py)` and sequence of `Element` objects in `work_px`.
    Outputs: `True` if `(px, py)` falls at least 2 px inside any non-`gnd` bbox, else `False`.
    """
    for el in elements:
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        if (bx + 2) <= px <= (bx + bw - 2) and (by + 2) <= py <= (by + bh - 2):
            return True
    return False


def _has_plus_mark_ink_corroboration(
    binary: Optional[np.ndarray],
    pm_bbox: Tuple[int, int, int, int],
) -> bool:
    """Check whether the binary mask around a `cap_plus` bbox contains plausible `+` ink density.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: Optional binary foreground mask `binary` (`work_px`) and `pm_bbox` `(x, y, w, h)`.
    Outputs: `True` when 1px-padded fill fraction lies within `[0.08, 0.72]`, else `False`.
    """
    if binary is None or binary.size == 0 or len(pm_bbox) != 4 or pm_bbox[2] < 3 or pm_bbox[3] < 3:
        return False
    bh_img, bw_img = binary.shape[:2]
    x0 = max(0, pm_bbox[0] - 1)
    y0 = max(0, pm_bbox[1] - 1)
    x1 = min(bw_img, pm_bbox[0] + pm_bbox[2] + 1)
    y1 = min(bh_img, pm_bbox[1] + pm_bbox[3] + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    fill = float(np.mean(binary[y0:y1, x0:x1] > 0))
    return 0.08 <= fill <= 0.72


def _is_cap_vertical(el: Element) -> bool:
    """Determine whether a `cap`/`polcap` element is oriented vertically or horizontally.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: `el` (`Element`) with pin sides, `rotation`, and `bbox` in `work_px`.
    Outputs: `True` for vertical (`T`/`B` axis), `False` for horizontal (`L`/`R` axis).
    """
    tb = sum(1 for p in el.pins if str(p.side or "").upper() in ("T", "B"))
    lr = sum(1 for p in el.pins if str(p.side or "").upper() in ("L", "R"))
    if tb >= 2 and lr == 0:
        return True
    if lr >= 2 and tb == 0:
        return False
    rot = str(el.rotation or "R0").upper()
    if rot in ("R0", "R180", "M0", "M180"):
        return True
    if rot in ("R90", "R270", "M90", "M270"):
        return False
    _, _, bw, bh = el.bbox
    return bh >= bw


def _find_best_cap_for_plus_mark(
    px: float,
    py: float,
    cap_els: Sequence[Element],
    claimed_el_ids: Set[int],
) -> Tuple[Optional[Element], Optional[str]]:
    """Find the closest unclaimed `cap`/`polcap` and axial terminal side for a `+` mark.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: Mark center `(px, py)`, candidate `cap_els` sequence in `work_px`, and
        `claimed_el_ids` set of `id(el)` already carrying a `+` mark.
    Outputs: Tuple `(best_el, best_side)` where `best_side` is `'T'|'B'|'L'|'R'`, or
        `(None, None)` when no capacitor satisfies distance and axial-offset thresholds.
    """
    best_el: Optional[Element] = None
    best_side: Optional[str] = None
    best_dist = 1e9

    for el in cap_els:
        if id(el) in claimed_el_ids:
            continue
        bx, by, bw, bh = el.bbox
        cap_span = float(max(bw, bh, 20))
        dx_box = max(float(bx) - px, 0.0, px - float(bx + bw))
        dy_box = max(float(by) - py, 0.0, py - float(by + bh))
        edge_dist = math.hypot(dx_box, dy_box)
        max_edge = max(28.0, 0.72 * cap_span)
        if edge_dist > max_edge or edge_dist >= best_dist:
            continue

        is_vert = _is_cap_vertical(el)
        cap_cx = float(bx) + 0.5 * float(bw)
        cap_cy = float(by) + 0.5 * float(bh)
        if is_vert:
            axial_off = py - cap_cy
            if abs(axial_off) < max(4.0, 0.20 * float(bh)):
                continue
            side = "T" if axial_off < 0.0 else "B"
        else:
            axial_off = px - cap_cx
            if abs(axial_off) < max(4.0, 0.20 * float(bw)):
                continue
            side = "L" if axial_off < 0.0 else "R"

        best_dist = edge_dist
        best_el = el
        best_side = side

    return best_el, best_side


def _can_promote_cap_to_polcap(
    el: Element,
    pconf: float,
    *,
    has_ink_corrob: bool,
    binary_available: bool,
) -> bool:
    """Decide whether a plain `cap` has sufficient corroboration to promote to `polcap`.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: Target `el` (`Element`), `+` mark confidence `pconf`, ink-density flag
        `has_ink_corrob`, and whether a binary image was supplied (`binary_available`).
    Outputs: `True` if promotion criteria are met, else `False`.
    """
    best_lbl = el.labels
    return (
        pconf >= 0.50
        or el.vision_alt_class == "polcap"
        or bool(best_lbl and best_lbl.voltage_rating)
        or bool(best_lbl and best_lbl.recovered_micro_unit)
        or (has_ink_corrob and pconf >= 0.35)
        or ((not binary_available) and pconf >= 0.42)
    )


def _apply_plus_mark_to_cap(
    el: Element,
    *,
    px: float,
    py: float,
    pconf: float,
    pm_bbox: Tuple[int, int, int, int],
    plus_side: str,
) -> None:
    """Stamp canonical rotation, `[+, -]` pins, and polarity metadata onto a capacitor element.

    Stage: Stage 3 (Verifiers — Polcap Plus Attachment).
    Inputs: Target capacitor `el`, mark coordinates `(px, py)`, confidence `pconf`,
        `pm_bbox`, and resolved positive-terminal side `plus_side` (`'T'|'B'|'L'|'R'`).
    Outputs: None (mutates `el.rotation`, `el.pins`, `el.polarity`, and `el.vector_evidence`).
    """
    el.rotation = PLUS_SIDE_TO_POLCAP_ROT[plus_side]
    order_and_set_polcap_pins(el, plus_side)
    pol = el.ensure_polarity()
    pol.plus_mark = {
        "x": round(px, 1),
        "y": round(py, 1),
        "bbox": list(pm_bbox),
        "side": plus_side,
        "confidence": round(pconf, 4),
        "source": "vision_cap_plus",
    }
    pol.positive_terminal_side = plus_side
    el.vector_evidence["has_plus_mark"] = True
    el.vector_evidence["positive_terminal_side"] = plus_side


def attach_vision_cap_plus_marks(
    vision_res: Optional[VisionResult],
    elements: List[Element],
    *,
    binary: Optional[np.ndarray] = None,
    min_conf: float = 0.35,
) -> Dict[str, int]:
    """Attach confident YOLO `cap_plus` marks to adjacent capacitors and orient `[+, -]` pins.

    Stage: Stage 3 (Verifiers — Verifier Step `polcap_plus`).
    Inputs: `vision_res` carrying `cap_plus_marks`, mutable `elements` list in `work_px`,
        optional text-free `binary` mask, and minimum confidence `min_conf`.
    Outputs: Dict `{"attached": int, "promoted": int}`; mutates matched `cap`/`polcap`
        elements in place (promoting corroborated `cap -> polcap`, updating rotation/pins/polarity).
    """
    if vision_res is None or not elements:
        return {"attached": 0, "promoted": 0}
    raw_marks = getattr(vision_res, "cap_plus_marks", None) or ()
    if not raw_marks:
        return {"attached": 0, "promoted": 0}

    marks = sorted(
        (pm for pm in raw_marks if _plus_mark_confidence(pm) >= min_conf),
        key=_plus_mark_confidence,
        reverse=True,
    )
    if not marks:
        return {"attached": 0, "promoted": 0}

    cap_els = [el for el in elements if el.comp_type in ("cap", "polcap")]
    if not cap_els:
        return {"attached": 0, "promoted": 0}

    claimed_el_ids: Set[int] = {
        id(el) for el in cap_els if el.polarity is not None and el.polarity.plus_mark
    }
    attached = 0
    promoted = 0

    for pm in marks:
        px = float(pm.x)
        py = float(pm.y)
        pconf = _plus_mark_confidence(pm)
        pm_bbox = tuple(int(v) for v in getattr(pm, "bbox", (0, 0, 0, 0)))

        if _is_inside_non_gnd_body(px, py, elements):
            continue

        has_ink_corrob = _has_plus_mark_ink_corroboration(binary, pm_bbox)
        best_el, best_side = _find_best_cap_for_plus_mark(px, py, cap_els, claimed_el_ids)
        if best_el is None or best_side is None:
            continue

        if best_el.comp_type == "cap":
            if not _can_promote_cap_to_polcap(
                best_el,
                pconf,
                has_ink_corrob=has_ink_corrob,
                binary_available=(binary is not None),
            ):
                continue
            _set_type_refined_from(best_el, "cap")
            best_el.comp_type = "polcap"
            promoted += 1

        _apply_plus_mark_to_cap(
            best_el,
            px=px,
            py=py,
            pconf=pconf,
            pm_bbox=pm_bbox,
            plus_side=best_side,
        )
        claimed_el_ids.add(id(best_el))
        attached += 1

    return {"attached": attached, "promoted": promoted}


_order_and_set_polcap_pins = order_and_set_polcap_pins
_attach_vision_cap_plus_marks = attach_vision_cap_plus_marks

__all__ = [
    "PLUS_SIDE_TO_POLCAP_ROT",
    "_attach_vision_cap_plus_marks",
    "_order_and_set_polcap_pins",
    "attach_vision_cap_plus_marks",
    "order_and_set_polcap_pins",
]
