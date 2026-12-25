"""Stage 7 — Unified Global OCR Labeling, RefDes/Value Association & Pin-Preserving Type Refinement.

Provides ONE global OCR labeling pass (`label_sheet_components`) shared cleanly
by both single-tile (`label_circuit_from_layers`) and multi-tile (`associate_sheet_ocr`)
sheets using native `Element` instances (zero synthetic reconstruction from `ComponentModel`):
  - Runs component-anchored rescues once if not already run in Stage 3
  - Runs ONE global proximity OCR association pass (`annotate_elements_with_ocr` for
    single-tile, `annotate_large_sheet_elements` + borderline reconciliation for multi-tile)
  - Applies pin-preserving type/rotation updates, collision-free RefDes assignment,
    vintage value/SPICE model normalization, IC pin net binding, and unmatched notes
  - Routes recoverable OCR failures through `ctx.degrade("s7_values", ...)`
"""

from __future__ import annotations

from collections import Counter
import copy
import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel, NetLabelModel, TextNoteModel, WireModel
from backend.ocr import associate as _ocr_associate
from backend.ocr import classify as _ocr_classify
from backend.ocr import large_sheet as _ocr_large_sheet
from backend.recognition.core import Element, StageContext
from backend.recognition.ic import bind_traced_nets_to_ic_pins
from backend.recognition.stages.fusion import TYPE_FAMILY
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s3_components import (
    ComponentsLayer,
    reconcile_polcap_diode_spatial,
    rescue_component_anchored_tokens,
)
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import LineLayer, merge_element_annotations
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.recognition.verifiers.diode import sync_diode_zener_rotation
from backend.recognition.verifiers.polarity_tta import part_number_overrides_polarity
from backend.recognition.verifiers.transistor_pins import TRANSISTOR_TYPES, rotation_preserving_roles
from backend.vintage_library import (
    GRID_SIZE,
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    build_inline_transistor_custom_pins,
    get_world_pins,
    is_inline_transistor,
    normalize_vintage_value,
    snap_to_grid,
)

_log = logging.getLogger(__name__)

_DIODE_TYPES: Set[str] = {"diode", "zener"}
_MODEL_FROM_PART_TYPES = frozenset(
    {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"}
)
_DEFAULT_GRID_OFFSET = 48.0
_ROLE_ALIAS_MAP = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}


def _snap(v: float) -> int:
    """Snap a scalar schematic coordinate to the nearest `GRID_SIZE` multiple.

    Stage: Stage 7 (Semantic Labeling — Schematic Coordinate Projection).
    Inputs: Unsnapped float coordinate `v` in `schematic_grid` units.
    Outputs: Nearest integer multiple of `GRID_SIZE` (16u).
    """
    return int(round(v / GRID_SIZE) * GRID_SIZE)


def _family_of(comp_type: str) -> str:
    """Map a fine component class name to its canonical cross-class reconciliation family.

    Stage: Stage 7 (Semantic Labeling — Borderline OCR Class Reconciliation).
    Inputs: Component class string `comp_type`.
    Outputs: Family string from `TYPE_FAMILY`, or `comp_type` if unmapped.
    """
    return TYPE_FAMILY.get(comp_type, comp_type)


def _set_type_refined_from(el: Element, old_type: str) -> None:
    """Record the original component type on `el.labels.type_refined_from` if unset.

    Stage: Stage 7 (Semantic Labeling — Borderline OCR Class Reconciliation).
    Inputs: `el` (`Element`) and its prior `old_type` string.
    Outputs: None (mutates `el.labels.type_refined_from` in place).
    """
    lbl = el.ensure_labels()
    if lbl.type_refined_from is None:
        lbl.type_refined_from = old_type


def _reconcile_borderline_classes_with_ocr(elements: List[Element]) -> None:
    """Reconcile borderline visual classes using attached OCR part numbers, values, and RefDes hints.

    Stage: Stage 7 (Semantic Labeling — Post-OCR Borderline Class Reconciliation).
    Inputs: Mutable `elements` list already annotated with OCR `part_number`, `refdes`, and `labels`.
    Outputs: None (mutates `el.comp_type`, cathode-preserving diode/zener `rotation`, and
        `el.labels.type_refined_from` in place while protecting `+`-marked polcaps and BJT TTA votes).
    """
    for el in elements:
        if el.comp_type in ("gnd", "varres", "varcap", "crystal"):
            continue

        vis_conf = float(el.vision_conf if el.vision_conf is not None else el.confidence)
        alt_cls = el.vision_alt_class

        # 1. Explicit vintage part number reconciliation (unambiguous semiconductor/IC identity)
        if el.part_number:
            pn_info = _ocr_classify.classify_text_token(el.part_number)
            pn_hint = pn_info.get("comp_hint")
            if pn_hint and pn_hint != el.comp_type:
                same_fam = _family_of(pn_hint) == _family_of(el.comp_type)
                blocked = {pn_hint, el.comp_type} == {"npn", "pnp"} and not part_number_overrides_polarity(
                    el.polarity, el.comp_type, pn_hint
                )
                if not blocked and (same_fam or (alt_cls == pn_hint) or vis_conf < 0.62):
                    _set_type_refined_from(el, el.comp_type)
                    if el.comp_type in _DIODE_TYPES and pn_hint in _DIODE_TYPES:
                        sync_diode_zener_rotation(el, pn_hint)
                    else:
                        el.comp_type = pn_hint

        # 2. Capacitor <-> Electrolytic (polcap) reconciliation from OCR ratings/values
        lbl = el.labels
        pol = el.polarity
        has_elec_rating = bool(lbl and (lbl.voltage_rating or lbl.recovered_micro_unit))
        parsed_v = lbl.parsed_value if lbl is not None else None
        has_plus = bool(pol and pol.plus_mark) or bool((el.vector_evidence or {}).get("has_plus_mark"))

        if el.comp_type == "cap":
            if has_elec_rating:
                _set_type_refined_from(el, "cap")
                el.comp_type = "polcap"
            elif (
                isinstance(parsed_v, (int, float))
                and parsed_v >= 1e-6
                and (alt_cls == "polcap" or vis_conf < 0.72)
            ):
                _set_type_refined_from(el, "cap")
                el.comp_type = "polcap"
        elif el.comp_type == "polcap":
            # Non-polarized small values (pF / nF <= 220n) WITHOUT a Pioneer voltage rating (like 0.1/35)
            # and WITHOUT an explicit '+' mark are standard caps when visual class was borderline!
            # NEVER demote a polcap that carries a verified pixel '+' mark (`el.polarity.plus_mark`).
            if (
                not has_elec_rating
                and not has_plus
                and isinstance(parsed_v, (int, float))
                and 0.0 < parsed_v <= 2.2e-7
                and (alt_cls == "cap" or vis_conf < 0.78)
            ):
                _set_type_refined_from(el, "polcap")
                el.comp_type = "cap"

        # 3. Borderline cross-class tie-breaker via runner-up vision_alt_class + RefDes hint
        #    (Never flip an IC/op-amp to a discrete transistor just because vintage Japanese ICs use Q* RefDes,
        #     and never demote a pixel-verified `polcap` with `+` mark or `varres`/`varcap`!)
        if alt_cls and vis_conf < 0.62 and el.refdes:
            if el.comp_type == "polcap" and has_plus:
                continue
            if not (el.comp_type in ("ic", "opamp", "opamp2") and el.refdes.upper().startswith("Q")):
                ref_info = _ocr_classify.classify_text_token(el.refdes)
                ref_hint = ref_info.get("comp_hint")
                if ref_hint and _family_of(ref_hint) == _family_of(alt_cls) and _family_of(ref_hint) != _family_of(el.comp_type):
                    _set_type_refined_from(el, el.comp_type)
                    if el.comp_type in _DIODE_TYPES and alt_cls in _DIODE_TYPES:
                        sync_diode_zener_rotation(el, alt_cls)
                    else:
                        el.comp_type = alt_cls


def _point_touches_any_wire(pt: Tuple[int, int], wires: Sequence[WireModel]) -> bool:
    """Return whether a schematic grid point lies on any orthogonal wire segment.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: Point `pt` `(x, y)` and `wires` sequence in `schematic_grid` (16u) coordinates.
    Outputs: `True` if `pt` lies within 2 grid units of any segment in `wires`, else `False`.
    """
    px, py = pt
    for w in wires:
        if w.y1 == w.y2 and abs(py - w.y1) <= 2 and min(w.x1, w.x2) - 2 <= px <= max(w.x1, w.x2) + 2:
            return True
        if w.x1 == w.x2 and abs(px - w.x1) <= 2 and min(w.y1, w.y2) - 2 <= py <= max(w.y1, w.y2) + 2:
            return True
    return False


def _append_wire_bridges(
    wires: List[WireModel], segs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> None:
    """Append orthogonal or L-elbow bridge wire segments with collision-free wire IDs.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: Mutable `wires` list (`WireModel`) and endpoint pairs `segs` in `schematic_grid` coords.
    Outputs: None (appends newly created `WireModel` bridge legs to `wires` in place).
    """
    if not segs:
        return
    next_wid = len(wires) + 1
    existing_ids = {w.id for w in wires}
    for p_a, p_b in segs:
        if p_a == p_b:
            continue
        legs = (
            ((p_a, p_b),)
            if (p_a[0] == p_b[0] or p_a[1] == p_b[1])
            else ((p_a, (p_b[0], p_a[1])), ((p_b[0], p_a[1]), p_b))
        )
        for qa, qb in legs:
            while f"w{next_wid}" in existing_ids:
                next_wid += 1
            wid = f"w{next_wid}"
            existing_ids.add(wid)
            wires.append(WireModel(id=wid, x1=qa[0], y1=qa[1], x2=qb[0], y2=qb[1]))


def _trim_collinear_wire_tip(
    op: Tuple[int, int],
    np_pt: Tuple[int, int],
    wires: Sequence[WireModel],
    remove_wire_ids: Set[str],
) -> None:
    """Trim a dead-end collinear wire tip from old pin `op` back to shifted pin `np_pt`.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: Old pin `op`, new pin `np_pt`, `wires` sequence in `schematic_grid` coords, and
        mutable `remove_wire_ids` set for zero-length wires.
    Outputs: None (mutates the single touched wire endpoint and/or adds its ID to `remove_wire_ids`).
    """
    at_op = [w for w in wires if _point_touches_any_wire(op, (w,))]
    if len(at_op) != 1:
        return
    w_only = at_op[0]
    is_ep1, is_ep2 = (w_only.x1, w_only.y1) == op, (w_only.x2, w_only.y2) == op
    if not ((is_ep1 or is_ep2) and _point_touches_any_wire(np_pt, (w_only,))):
        return
    if op[0] != np_pt[0] and op[1] != np_pt[1]:
        return
    is_v = op[0] == np_pt[0]
    ax_c, op_p, np_p = (op[0], op[1], np_pt[1]) if is_v else (op[1], op[0], np_pt[0])
    for w2 in wires:
        if w2 is w_only:
            continue
        c_lo, c_hi = (min(w2.x1, w2.x2), max(w2.x1, w2.x2)) if is_v else (min(w2.y1, w2.y2), max(w2.y1, w2.y2))
        p_lo, p_hi = (min(w2.y1, w2.y2), max(w2.y1, w2.y2)) if is_v else (min(w2.x1, w2.x2), max(w2.x1, w2.x2))
        if c_lo - 2 <= ax_c <= c_hi + 2 and (
            (op_p < np_p and p_lo < np_p and p_hi >= op_p) or (op_p > np_p and p_hi > np_p and p_lo <= op_p)
        ):
            return
    if is_ep1:
        w_only.x1, w_only.y1 = np_pt
    else:
        w_only.x2, w_only.y2 = np_pt
    if (w_only.x1, w_only.y1) == (w_only.x2, w_only.y2):
        remove_wire_ids.add(w_only.id)


def _update_inline_transistor_preserving_pins(
    comp: ComponentModel,
    new_type: str,
    new_rotation: str,
    wires: Optional[List[WireModel]],
) -> None:
    """Update an inline-BJT/JFET component's type, rotation, and custom pins without breaking wires.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: Mutable `comp` (`ComponentModel`), target `new_type` and `new_rotation`, and
        optional mutable `wires` list in `schematic_grid` coordinates.
    Outputs: None (mutates `comp` geometry/type and appends bridge wires if needed).
    """
    ann = comp.annotations or {}
    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    new_cpins, new_cbbox = build_inline_transistor_custom_pins(
        new_type,
        inline_c=bool(ann.get("bjt_inline_c", False)),
        inline_e=bool(ann.get("bjt_inline_e", False)),
    )
    new_pins = get_world_pins(comp.type, comp.x, comp.y, new_rotation, custom_pins=new_cpins)
    old_by_r = {_ROLE_ALIAS_MAP.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in old_pins}
    new_by_r = {_ROLE_ALIAS_MAP.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in new_pins}
    dx_i = snap_to_grid(old_by_r["B"][0] - new_by_r["B"][0]) if ("B" in old_by_r and "B" in new_by_r) else 0
    dy_i = snap_to_grid(old_by_r["B"][1] - new_by_r["B"][1]) if ("B" in old_by_r and "B" in new_by_r) else 0
    comp.type, comp.rotation, comp.custom_pins, comp.custom_bbox = new_type, new_rotation, new_cpins, new_cbbox
    comp.x, comp.y = int(comp.x) + dx_i, int(comp.y) + dy_i
    if wires is not None:
        fin_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        fin_by_r = {_ROLE_ALIAS_MAP.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in fin_pins}
        _append_wire_bridges(
            wires,
            [
                (opt, fpt)
                for r_key, opt in old_by_r.items()
                if (fpt := fin_by_r.get(r_key)) is not None and fpt != opt and _point_touches_any_wire(opt, wires)
            ],
        )


def _compute_pin_shift_and_bridges(
    comp: ComponentModel,
    new_type: str,
    align_old: Sequence[Dict[str, Any]],
    align_new: Sequence[Dict[str, Any]],
    wires: Optional[List[WireModel]],
) -> Tuple[int, int, List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """Compute schematic grid shift `(dx, dy)` and bridge segments keeping wired pins connected.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: `comp` (`ComponentModel`), target `new_type`, world-pin lists `align_old` and
        `align_new`, and optional mutable `wires` list in `schematic_grid` coordinates.
    Outputs: Tuple `(dx, dy, bridge_segs)` plus optional in-place trimming of obsolete stub wires.
    """
    dx = snap_to_grid(
        0.5 * (min(p["x"] for p in align_old) + max(p["x"] for p in align_old))
        - 0.5 * (min(p["x"] for p in align_new) + max(p["x"] for p in align_new))
    )
    dy = snap_to_grid(
        0.5 * (min(p["y"] for p in align_old) + max(p["y"] for p in align_old))
        - 0.5 * (min(p["y"] for p in align_new) + max(p["y"] for p in align_new))
    )

    if len(align_old) == 3 and comp.type in TRANSISTOR_TYPES and new_type in TRANSISTOR_TYPES:
        old_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_old}
        new_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_new}
        o_c, o_a, o_b = ("B", "C", "E") if comp.type in ("npn", "pnp") else ("G", "D", "S")
        n_c, n_a, n_b = ("B", "C", "E") if new_type in ("npn", "pnp") else ("G", "D", "S")
        if {o_c, o_a, o_b} <= old_by_nm.keys() and {n_c, n_a, n_b} <= new_by_nm.keys():
            oa, ob, oc = old_by_nm[o_a], old_by_nm[o_b], old_by_nm[o_c]
            na, nb, nc = new_by_nm[n_a], new_by_nm[n_b], new_by_nm[n_c]
            if oa[0] == ob[0] and na[0] == nb[0]:
                dx, dy = snap_to_grid(oa[0] - na[0]), snap_to_grid(oc[1] - nc[1])
            elif oa[1] == ob[1] and na[1] == nb[1]:
                dx, dy = snap_to_grid(oc[0] - nc[0]), snap_to_grid(oa[1] - na[1])

    bridge_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    if wires is None or len(align_old) != len(align_new):
        return dx, dy, bridge_segs

    if len(align_old) == 2:
        old_pts = sorted((int(p["x"]), int(p["y"])) for p in align_old)
        new_raw_pts = sorted((int(p["x"]), int(p["y"])) for p in align_new)
        if set(old_pts) != {(p[0] + dx, p[1] + dy) for p in new_raw_pts}:
            w0, w1 = _point_touches_any_wire(old_pts[0], wires), _point_touches_any_wire(old_pts[1], wires)
            if w0 ^ w1:
                k_idx = 0 if w0 else 1
                dx, dy = old_pts[k_idx][0] - new_raw_pts[k_idx][0], old_pts[k_idx][1] - new_raw_pts[k_idx][1]
            elif w0 and w1:
                for op, nr in zip(old_pts, new_raw_pts):
                    np_pt = (nr[0] + dx, nr[1] + dy)
                    if op != np_pt and (op[0] == np_pt[0] or op[1] == np_pt[1]):
                        bridge_segs.append((op, np_pt))
    elif len(align_old) == 3:
        old_pts_3 = [(int(p["x"]), int(p["y"])) for p in align_old]
        new_pts_3 = [(int(p["x"]) + dx, int(p["y"]) + dy) for p in align_new]
        if set(old_pts_3) != set(new_pts_3):
            perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
            best_perm = min(
                perms,
                key=lambda pm: sum(
                    math.hypot(old_pts_3[i][0] - new_pts_3[pm[i]][0], old_pts_3[i][1] - new_pts_3[pm[i]][1])
                    for i in range(3)
                ),
            )
            remove_wire_ids: Set[str] = set()
            for i in range(3):
                op, np_pt = old_pts_3[i], new_pts_3[best_perm[i]]
                if op == np_pt or not _point_touches_any_wire(op, wires) or abs(op[0] - np_pt[0]) + abs(op[1] - np_pt[1]) > 48:
                    continue
                exact_stubs = [w for w in wires if {(w.x1, w.y1), (w.x2, w.y2)} == {op, np_pt}]
                if exact_stubs and not any(_point_touches_any_wire(op, (w,)) for w in wires if w not in exact_stubs):
                    remove_wire_ids.update(sw.id for sw in exact_stubs)
                elif any(_point_touches_any_wire(op, (w,)) and _point_touches_any_wire(np_pt, (w,)) for w in wires):
                    _trim_collinear_wire_tip(op, np_pt, wires, remove_wire_ids)
                else:
                    bridge_segs.append((op, np_pt))
            if remove_wire_ids:
                wires[:] = [w for w in wires if w.id not in remove_wire_ids]

    return dx, dy, bridge_segs


def update_component_type_preserving_pins(
    comp: ComponentModel,
    new_type: str,
    new_rotation: str,
    wires: Optional[List[WireModel]] = None,
) -> None:
    """Update a component's type and rotation while shifting `(x, y)` to keep routed pins attached.

    Stage: Stage 7 (Semantic Labeling — Pin-Preserving Type/Rotation Sync).
    Inputs: Mutable `comp` (`ComponentModel`), target `new_type` and `new_rotation`, and
        optional mutable `wires` list in `schematic_grid` coordinates.
    Outputs: None (mutates `comp` and appends/trims bridge segments in `wires` when required).
    """
    if comp.type == new_type and comp.rotation == new_rotation:
        return
    if comp.custom_pins:
        if is_inline_transistor(comp) and new_type in ("npn", "pnp", "njf", "pjf"):
            _update_inline_transistor_preserving_pins(comp, new_type, new_rotation, wires)
            return
        comp.type = new_type
        return

    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    new_sym = SYMBOL_LIBRARY.get(new_type)
    new_pins_raw = get_world_pins(new_type, comp.x, comp.y, new_rotation) if new_sym else []
    if not new_sym or not old_pins or not new_pins_raw:
        return

    if len(new_sym.pins) == len(old_pins):
        align_old, align_new = old_pins, new_pins_raw
    elif {comp.type, new_type} == {"res", "varres"} and len(old_pins) >= 2 and len(new_pins_raw) >= 2:
        align_old, align_new = old_pins[:2], new_pins_raw[:2]
    else:
        return

    dx, dy, bridge_segs = _compute_pin_shift_and_bridges(comp, new_type, align_old, align_new, wires)
    comp.type, comp.rotation, comp.x, comp.y = new_type, new_rotation, int(comp.x + dx), int(comp.y + dy)
    if wires is not None and bridge_segs:
        _append_wire_bridges(wires, bridge_segs)


_update_component_type_preserving_pins = update_component_type_preserving_pins


def _empty_labeling_stats(
    *,
    unlabeled_refdes: int,
    tokens_total: int,
    prior_types_refined: int = 0,
    rescued_vertical_count: int = 0,
) -> Dict[str, Any]:
    """Construct a zeroed Stage-7 labeling telemetry dictionary for skipped or empty OCR passes.

    Stage: Stage 7 (Semantic Labeling — Telemetry).
    Inputs: Counts `unlabeled_refdes`, `tokens_total`, `prior_types_refined`, and `rescued_vertical_count`.
    Outputs: Standardized labeling statistics dict.
    """
    return {
        "refdes_assigned": 0,
        "labeled_refdes": 0,
        "unlabeled_refdes": unlabeled_refdes,
        "values_assigned": 0,
        "part_numbers_assigned": 0,
        "types_refined": prior_types_refined,
        "vertical_tokens_rescued": rescued_vertical_count,
        "tokens_used": 0,
        "tokens_total": tokens_total,
        "notes_emitted": 0,
    }


def _apply_ext_port_labels(ext_port_pairs: Sequence[Tuple[ComponentModel, Element]]) -> None:
    """Copy OCR-backed RefDes, pin/port value, and annotations onto `ext_port` components.

    Stage: Stage 7 (Semantic Labeling — External Port Finalization).
    Inputs: Sequence of `(ComponentModel, Element)` pairs for `ext_port` components.
    Outputs: None (mutates each `ComponentModel`'s `refdes`, `value`, and `annotations` in place).
    """
    for comp, el in ext_port_pairs:
        ann_ep = merge_element_annotations(el)
        ref_ep = (el.refdes or "").strip()
        if ref_ep and ann_ep.get("refdes_source") == "ocr":
            comp.refdes = ref_ep
            ann_ep["refdes_source"] = "ocr"
        else:
            comp.refdes = ""
            ann_ep["refdes_source"] = "none"
        comp.value = (el.value or ann_ep.get("pin_number") or ann_ep.get("port_label") or "").strip()
        comp.annotations = ann_ep


def _sync_component_types_and_rotations(
    element_pairs: Sequence[Tuple[ComponentModel, Element]],
    wires: Optional[List[WireModel]],
    prior_types_refined: int,
) -> Tuple[List[Tuple[ComponentModel, Element, Any]], int]:
    """Sync OCR-refined types and role-preserving rotations onto `ComponentModel`s without breaking wires.

    Stage: Stage 7 (Semantic Labeling — Component Finalization).
    Inputs: Sequence of `(ComponentModel, Element)` pairs, optional mutable `wires` list, and
        `prior_types_refined` count from Stage 3.
    Outputs: Tuple `(valid_pairs_with_symbol_def, total_types_refined)`.
    """
    types_refined = int(prior_types_refined)
    valid_pairs: List[Tuple[ComponentModel, Element, Any]] = []
    for comp, el in element_pairs:
        prev_type = comp.type
        new_rot = el.rotation
        if (
            comp.type in TRANSISTOR_TYPES
            and el.comp_type in TRANSISTOR_TYPES
            and (not comp.custom_pins or is_inline_transistor(comp))
        ):
            new_rot = rotation_preserving_roles(comp.type, comp.rotation, el.comp_type)
            el.rotation = new_rot
        if el.comp_type != comp.type or new_rot != comp.rotation:
            update_component_type_preserving_pins(comp, el.comp_type, new_rot, wires=wires)
            el.comp_type = comp.type
            el.rotation = comp.rotation
            if comp.type != prev_type:
                types_refined += 1
        sym = SYMBOL_LIBRARY.get(comp.type)
        if sym is not None:
            valid_pairs.append((comp, el, sym))
    return valid_pairs, types_refined


def _apply_resolved_component_label(
    comp: ComponentModel,
    el: Element,
    resolved: Tuple[str, str, Optional[str]],
    *,
    preserve_existing_annotations: bool,
) -> Tuple[int, int, int]:
    """Write resolved RefDes, normalized value, SPICE model, part number, and annotations onto `comp`.

    Stage: Stage 7 (Semantic Labeling — Component Finalization).
    Inputs: Mutable `comp` (`ComponentModel`), source `el` (`Element`), `resolved` tuple
        `(refdes, refdes_source, dup_orig)`, and `preserve_existing_annotations` flag.
    Outputs: Increment tuple `(refdes_inc, val_inc, pn_inc)` for labeling statistics.
    """
    refdes, refdes_source, dup_orig = resolved
    refdes_inc = 0
    val_inc = 0
    pn_inc = 0

    if refdes_source == "ocr" and refdes and refdes.strip():
        comp.refdes = refdes.strip()
        final_source = "ocr"
        refdes_inc = 1
    else:
        comp.refdes = ""
        final_source = "none"
        dup_orig = None

    part_number = el.part_number.strip() if el.part_number else None
    el_ann = merge_element_annotations(el)
    if preserve_existing_annotations:
        existing_ann = dict(comp.annotations or {})
        ann = dict(existing_ann)
        # Preserve native-px rescaled pin/tap coordinates already written onto `comp.annotations`
        # during multi-tile layout finalization so work-space `el` coords never overwrite them.
        for preserved_key in ("ic_pins", "coil_taps"):
            if preserved_key in existing_ann:
                el_ann.pop(preserved_key, None)
        ann.update(el_ann)
    else:
        ann = el_ann
    ann["refdes_source"] = final_source
    if dup_orig:
        ann.setdefault("orig_refdes", dup_orig)

    model_name: Optional[str] = ann.get("spice_model")
    if not model_name and part_number:
        if part_number in VINTAGE_MODELS or comp.type in _MODEL_FROM_PART_TYPES:
            model_name = part_number

    if el.value:
        value = normalize_vintage_value(el.value, comp.type)
        if comp.type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", value):
            value = f"{value}u"
        val_inc = 1
        ann["value_source"] = "ocr"
    elif part_number:
        value = part_number
        ann["value_source"] = "ocr"
    else:
        value = ""
        ann["value_source"] = "none"

    if part_number:
        pn_inc = 1

    comp.value = value
    comp.model = model_name
    comp.part_number = part_number
    comp.annotations = ann
    return refdes_inc, val_inc, pn_inc


def _finalize_labeled_components(
    components: List[ComponentModel],
    element_pairs: Sequence[Tuple[ComponentModel, Element]],
    ext_port_pairs: Sequence[Tuple[ComponentModel, Element]],
    tokens: Sequence[AnnotatedTextToken],
    wires: Optional[List[WireModel]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    preserve_existing_annotations: bool = False,
    prior_types_refined: int = 0,
    rescued_vertical_count: int = 0,
    emit_notes: bool = True,
) -> Tuple[List[TextNoteModel], Dict[str, Any]]:
    """Finalize types, RefDes, normalized values, SPICE models, and unmatched notes for all components.

    Stage: Stage 7 (Semantic Labeling — Unified Finalizer).
    Inputs: `components`, `(ComponentModel, Element)` pairs for circuit and `ext_port` items,
        annotated `tokens`, optional mutable `wires`, coordinate mapper `px_to_sch`, and flags
        (`preserve_existing_annotations`, `prior_types_refined`, `rescued_vertical_count`, `emit_notes`).
    Outputs: Tuple `(unmatched_notes, labeling_stats)`; mutates `components` and `wires` in place.
    """
    valid_pairs, types_refined = _sync_component_types_and_rotations(
        element_pairs, wires, prior_types_refined
    )
    _apply_ext_port_labels(ext_port_pairs)

    refdes_assigned = 0
    values_assigned = 0
    part_numbers_assigned = 0
    for comp, el, _sym in valid_pairs:
        ocr_ref = (el.refdes or "").strip()
        resolved = (ocr_ref, "ocr", None) if ocr_ref else ("", "none", None)
        r_inc, v_inc, p_inc = _apply_resolved_component_label(
            comp, el, resolved, preserve_existing_annotations=preserve_existing_annotations
        )
        refdes_assigned += r_inc
        values_assigned += v_inc
        part_numbers_assigned += p_inc

    unmatched_notes: List[TextNoteModel] = []
    if emit_notes:
        note_id = 1
        for tok in tokens:
            if tok.assigned_element_id is not None:
                continue
            if tok.role in ("refdes", "value", "part_number", "multi_refdes"):
                lx, ly = px_to_sch(tok.cx, tok.cy)
                unmatched_notes.append(TextNoteModel(id=f"n{note_id}", text=tok.text, x=lx, y=ly, is_spice=False))
                note_id += 1

    labeling_stats = {
        "refdes_assigned": refdes_assigned,
        "labeled_refdes": refdes_assigned,
        "unlabeled_refdes": max(0, len(valid_pairs) - refdes_assigned),
        "values_assigned": values_assigned,
        "part_numbers_assigned": part_numbers_assigned,
        "types_refined": types_refined,
        "vertical_tokens_rescued": rescued_vertical_count,
        "tokens_used": sum(1 for t in tokens if t.assigned_element_id is not None),
        "tokens_total": len(tokens),
        "notes_emitted": len(unmatched_notes),
    }
    return unmatched_notes, labeling_stats


def _refresh_text_layer_token_counts(text_layer: TextLayer) -> None:
    """Recompute category and orientation counts on `text_layer` after Stage-7 association.

    Stage: Stage 7 (Semantic Labeling — Token Accounting).
    Inputs: `text_layer` (`TextLayer`) holding final Stage-7 `tokens`.
    Outputs: None (mutates `text_layer.counts_by_category`, `counts_by_direction`, and token categories).
    """
    cat_c: Counter[str] = Counter()
    dir_c: Counter[str] = Counter()
    for t in text_layer.tokens:
        if not t.category:
            t.category = _ocr_classify.classify_token_category(t)
        cat_c[t.category] += 1
        dir_c[t.direction] += 1
    text_layer.counts_by_category = dict(cat_c)
    text_layer.counts_by_direction = dict(dir_c)


def _copy_element_fields(dst: Element, src: Element) -> None:
    """Copy annotated OCR and geometry fields from a cloned `Element` back onto the original.

    Stage: Stage 7 (Semantic Labeling — Element Synchronization).
    Inputs: Destination `dst` (`Element`) and annotated source `src` (`Element`).
    Outputs: None (mutates `dst` fields in place).
    """
    dst.comp_type = src.comp_type
    dst.rotation = src.rotation
    dst.refdes = src.refdes
    dst.value = src.value
    dst.part_number = src.part_number
    dst.crystal_terminals = src.crystal_terminals
    dst.vision_type = src.vision_type
    dst.vision_conf = src.vision_conf
    dst.vision_alt_class = src.vision_alt_class
    dst.vision_alt_conf = src.vision_alt_conf
    dst.variable_symbol = src.variable_symbol
    dst.ic = copy.deepcopy(src.ic)
    dst.coil = copy.deepcopy(src.coil)
    dst.polarity = copy.deepcopy(src.polarity)
    dst.labels = copy.deepcopy(src.labels)
    dst.extras = dict(src.extras)
    dst.vector_evidence = dict(src.vector_evidence)
    dst.pins = list(src.pins)


def _prepare_native_sheet_elements(
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
) -> Tuple[List[Tuple[ComponentModel, Element, Element]], List[Element]]:
    """Create native-pixel shallow `Element` views aligned with stitched `sheet_tokens`.

    Stage: Stage 7 (Semantic Labeling — Multi-Tile Coordinate Alignment).
    Inputs: `components` (`ComponentModel` with native `source_bbox`) and `comp_elements`
        (`Element`s in `work_px`).
    Outputs: Tuple `(triples_of_comp_orig_view, native_elements_list)` preserving native
        polarity/IC/coil/vision metadata without synthetic reconstruction.
    """
    pairs: List[Tuple[ComponentModel, Element, Element]] = []
    elements_mt: List[Element] = []
    for comp, orig_el in zip(components, comp_elements):
        if comp.type == "ext_port" or not comp.source_bbox or len(comp.source_bbox) != 4:
            continue
        el_mt = copy.copy(orig_el)
        el_mt.comp_type = comp.type
        el_mt.rotation = comp.rotation
        el_mt.refdes = None
        el_mt.value = None
        el_mt.part_number = None
        bx, by, bw, bh = (int(v) for v in comp.source_bbox)
        if (bx, by, bw, bh) != tuple(int(v) for v in orig_el.bbox):
            el_mt.bbox = (bx, by, bw, bh)
            el_mt.cx = bx + 0.5 * bw
            el_mt.cy = by + 0.5 * bh
        if orig_el.labels is not None:
            lbl_copy = copy.deepcopy(orig_el.labels)
            lbl_copy.token_roles = None
            lbl_copy.shared_legend = None
            lbl_copy.ocr_confidence = None
            lbl_copy.orig_refdes = None
            el_mt.labels = lbl_copy
        pairs.append((comp, orig_el, el_mt))
        elements_mt.append(el_mt)
    return pairs, elements_mt


def _label_single_tile_components(
    *,
    components: List[ComponentModel],
    wires: List[WireModel],
    tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    comp_elements: List[Element],
    enable_ocr: bool,
    search_radius: float,
    prior_types_refined: int,
    rescued_vertical_count: int,
    ctx: Optional[StageContext],
) -> Tuple[List[AnnotatedTextToken], List[TextNoteModel], Dict[str, Any]]:
    """Run global proximity OCR association and finalization for a single-tile schematic.

    Stage: Stage 7 (Semantic Labeling — Single-Tile Path).
    Inputs: `components`, `wires`, `tokens` (`work_px`), `px_to_sch` mapper, `comp_elements`,
        `enable_ocr`, `search_radius`, prior counters, and optional `ctx` (`StageContext`).
    Outputs: Tuple `(annotated_tokens, unmatched_notes, labeling_stats)`.
    """
    circuit_elements = [el for el in comp_elements if el.comp_type != "ext_port"]
    tokens_out = list(tokens)
    if enable_ocr and circuit_elements:
        tokens_work = copy.deepcopy(tokens_out)
        try:
            annotated_elements, tokens_out, _ = _ocr_associate.annotate_elements_with_ocr(
                circuit_elements,
                tokens_work,
                search_radius=search_radius,
            )
            el_by_id = {e.id: e for e in annotated_elements}
            for i, el in enumerate(circuit_elements):
                src_el = (
                    el_by_id.get(el.id)
                    if el.id
                    else (annotated_elements[i] if i < len(annotated_elements) else None)
                )
                if src_el is not None and src_el is not el:
                    _copy_element_fields(el, src_el)
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s7_values", "OCR element association failed", exc=exc)
            else:
                _log.warning("s7_values.label_sheet_components: OCR association failed", exc_info=True)

    circuit_pairs = [(c, el) for c, el in zip(components, comp_elements) if c.type != "ext_port"]
    ext_port_pairs = [(c, el) for c, el in zip(components, comp_elements) if c.type == "ext_port"]
    notes, stats = _finalize_labeled_components(
        components,
        circuit_pairs,
        ext_port_pairs,
        tokens_out,
        wires,
        px_to_sch,
        preserve_existing_annotations=False,
        prior_types_refined=prior_types_refined,
        rescued_vertical_count=rescued_vertical_count,
    )
    return tokens_out, notes, stats


def _label_multi_tile_components(
    *,
    components: List[ComponentModel],
    wires: List[WireModel],
    tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    comp_elements: List[Element],
    enable_ocr: bool,
    prior_types_refined: int,
    rescued_vertical_count: int,
    ctx: Optional[StageContext],
) -> Tuple[List[AnnotatedTextToken], List[TextNoteModel], Dict[str, Any]]:
    """Run sheet-wide spatial reconciliation, large-sheet OCR association, and finalization.

    Stage: Stage 7 (Semantic Labeling — Multi-Tile Path).
    Inputs: `components`, `wires`, native-px `tokens`, `px_to_sch` mapper, `comp_elements`,
        `enable_ocr`, prior counters, and optional `ctx` (`StageContext`).
    Outputs: Tuple `(annotated_sheet_tokens, unmatched_notes, labeling_stats)`.
    """
    if not enable_ocr or not tokens:
        return tokens, [], _empty_labeling_stats(
            unlabeled_refdes=sum(1 for c in components if c.type != "ext_port"),
            tokens_total=len(tokens),
            prior_types_refined=prior_types_refined,
            rescued_vertical_count=rescued_vertical_count,
        )

    triples_mt, elements_mt = _prepare_native_sheet_elements(components, comp_elements)
    if not elements_mt:
        return tokens, [], _empty_labeling_stats(
            unlabeled_refdes=0,
            tokens_total=len(tokens),
            prior_types_refined=prior_types_refined,
            rescued_vertical_count=rescued_vertical_count,
        )

    sheet_tokens_out = list(tokens)
    try:
        reconcile_polcap_diode_spatial(elements_mt, sheet_tokens_out)
        elements_mt, sheet_tokens_out, _ = _ocr_large_sheet.annotate_large_sheet_elements(
            elements_mt, sheet_tokens_out
        )
        _reconcile_borderline_classes_with_ocr(elements_mt)
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s7_values", "global sheet OCR association failed", exc=exc)
        else:
            _log.warning("s7_values.label_sheet_components: global sheet OCR association failed", exc_info=True)
        return sheet_tokens_out, [], _empty_labeling_stats(
            unlabeled_refdes=len(elements_mt),
            tokens_total=len(sheet_tokens_out),
            prior_types_refined=prior_types_refined,
            rescued_vertical_count=rescued_vertical_count,
        )

    rebound_pairs = [(comp, el) for (comp, _, _), el in zip(triples_mt, elements_mt)]
    notes_mt, stats_mt = _finalize_labeled_components(
        components,
        rebound_pairs,
        [],
        sheet_tokens_out,
        wires,
        px_to_sch,
        preserve_existing_annotations=True,
        prior_types_refined=prior_types_refined,
        rescued_vertical_count=rescued_vertical_count,
    )
    for (_, orig_el, _), el in zip(triples_mt, elements_mt):
        orig_el.comp_type = el.comp_type
        orig_el.rotation = el.rotation
        orig_el.refdes = el.refdes
        orig_el.value = el.value
        orig_el.part_number = el.part_number
        orig_el.labels = copy.deepcopy(el.labels)
    return sheet_tokens_out, notes_mt, stats_mt


def label_sheet_components(
    *,
    components: List[ComponentModel],
    wires: List[WireModel],
    tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    comp_elements: List[Element],
    is_tiled: bool = False,
    enable_ocr: bool = True,
    search_radius: float = 95.0,
    prior_types_refined: int = 0,
    rescued_vertical_count: int = 0,
    ctx: Optional[StageContext] = None,
) -> Tuple[List[AnnotatedTextToken], List[TextNoteModel], Dict[str, Any]]:
    """Dispatch unified Stage-7 global OCR labeling for single-tile or multi-tile sheets.

    Stage: Stage 7 (Semantic Labeling — Unified Entry Point).
    Inputs: `components`, `wires`, `tokens` (`work_px` for 1-tile or `orig_px` for multi-tile),
        `px_to_sch`, native `comp_elements`, `is_tiled`, `enable_ocr`, `search_radius`,
        prior counters, and optional `ctx`.
    Outputs: Tuple `(annotated_tokens, unmatched_notes, labeling_stats)`.
    """
    if not is_tiled:
        return _label_single_tile_components(
            components=components,
            wires=wires,
            tokens=tokens,
            px_to_sch=px_to_sch,
            comp_elements=comp_elements,
            enable_ocr=enable_ocr,
            search_radius=search_radius,
            prior_types_refined=prior_types_refined,
            rescued_vertical_count=rescued_vertical_count,
            ctx=ctx,
        )
    return _label_multi_tile_components(
        components=components,
        wires=wires,
        tokens=tokens,
        px_to_sch=px_to_sch,
        comp_elements=comp_elements,
        enable_ocr=enable_ocr,
        prior_types_refined=prior_types_refined,
        rescued_vertical_count=rescued_vertical_count,
        ctx=ctx,
    )


def label_circuit_from_layers(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    line_layer: LineLayer,
    *,
    enable_ocr: bool = True,
    is_dense_sheet: bool = False,
    search_radius: float = 95.0,
    core_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    skip_global_assign: bool = False,
    _pre_annotated_counts: Optional[Tuple[int, int]] = None,
    ctx: Optional[StageContext] = None,
) -> Tuple[List[ComponentModel], List[NetLabelModel], List[TextNoteModel], Dict[str, Any]]:
    """Label a single-tile schematic from pipeline layers while preserving routed pin coordinates.

    Stage: Stage 7 (Semantic Labeling — Single-Tile Orchestrator).
    Inputs: `bg_layer`, `text_layer`, `comp_layer`, `line_layer`, OCR/sheet options
        (`enable_ocr`, `is_dense_sheet`, `search_radius`, `core_bbox_px`, `skip_global_assign`),
        optional `_pre_annotated_counts`, and optional `ctx`.
    Outputs: 4-tuple `(components, labels, unmatched_notes, labeling_stats)` with IC pin nets bound.
    """
    comp_elements = line_layer.comp_elements
    circuit_elements = [el for el in comp_elements if el.comp_type != "ext_port"]
    components = line_layer.components

    rescued_vertical_count = int(_pre_annotated_counts[0]) if _pre_annotated_counts is not None else 0
    prior_types_refined = int(_pre_annotated_counts[1]) if _pre_annotated_counts is not None else 0

    if enable_ocr and circuit_elements:
        if not getattr(text_layer, "_anchored_rescues_done", False):
            rescued_vertical_count += rescue_component_anchored_tokens(
                bg_layer,
                text_layer,
                comp_layer,
                circuit_elements,
                is_dense_sheet=is_dense_sheet,
                core_bbox_px=core_bbox_px,
                ctx=ctx,
            )
        if skip_global_assign:
            _apply_ext_port_labels([(c, el) for c, el in zip(components, comp_elements) if c.type == "ext_port"])
            bind_traced_nets_to_ic_pins(comp_elements, components, line_layer.trace_result)
            return components, list(line_layer.labels), [], _empty_labeling_stats(
                unlabeled_refdes=len(components),
                tokens_total=len(text_layer.tokens),
                prior_types_refined=prior_types_refined,
                rescued_vertical_count=rescued_vertical_count,
            )

    tokens_out, unmatched_notes, labeling_stats = label_sheet_components(
        components=components,
        wires=line_layer.wires,
        tokens=text_layer.tokens,
        px_to_sch=line_layer.px_to_sch,
        comp_elements=comp_elements,
        is_tiled=False,
        enable_ocr=enable_ocr,
        search_radius=search_radius,
        prior_types_refined=prior_types_refined,
        rescued_vertical_count=rescued_vertical_count,
        ctx=ctx,
    )
    if enable_ocr and circuit_elements:
        text_layer.tokens = tokens_out
        _refresh_text_layer_token_counts(text_layer)

    bind_traced_nets_to_ic_pins(comp_elements, components, line_layer.trace_result)
    return components, list(line_layer.labels), unmatched_notes, labeling_stats


def associate_sheet_ocr(
    components: List[ComponentModel],
    wire_models: List[WireModel],
    sheet_tokens: List[Any],
    RS: float,
    mode: str = "full",
    *,
    comp_elements: List[Element],
    offset: float = _DEFAULT_GRID_OFFSET,
    ctx: Optional[StageContext] = None,
) -> Tuple[List[Any], List[TextNoteModel]]:
    """Run global sheet OCR association for a stitched multi-tile schematic.

    Stage: Stage 7 (Semantic Labeling — Multi-Tile Orchestrator).
    Inputs: `components`, `wire_models`, native-px `sheet_tokens`, composite grid scale `RS`,
        `mode` (`"full"` or `"off"`), `comp_elements`, schematic `offset`, and optional `ctx`.
    Outputs: Tuple `(annotated_sheet_tokens, unmatched_notes)`.
    """
    if not sheet_tokens or mode == "off":
        return sheet_tokens, []

    def _px_to_sch(px: float, py: float) -> Tuple[int, int]:
        """Project a native-sheet pixel coordinate `(px, py)` onto the snapped schematic grid.

        Stage: Stage 7 (Semantic Labeling — Schematic Coordinate Projection).
        Inputs: Native sheet pixel coordinates `(px, py)`.
        Outputs: Snapped `(x, y)` tuple in `schematic_grid` (16u) units.
        """
        return _snap(px * RS + offset), _snap(py * RS + offset)

    tokens_out, notes, _ = label_sheet_components(
        components=components,
        wires=wire_models,
        tokens=sheet_tokens,
        px_to_sch=_px_to_sch,
        comp_elements=comp_elements,
        is_tiled=True,
        enable_ocr=True,
        ctx=ctx,
    )
    return tokens_out, notes


__all__ = [
    "_append_wire_bridges",
    "_point_touches_any_wire",
    "_reconcile_borderline_classes_with_ocr",
    "_trim_collinear_wire_tip",
    "_update_component_type_preserving_pins",
    "associate_sheet_ocr",
    "label_circuit_from_layers",
    "label_sheet_components",
    "update_component_type_preserving_pins",
]
