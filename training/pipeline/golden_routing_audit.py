"""Pin-binding and wire-routing cleanliness audit helpers for Golden Eval.

Extracted from `training/pipeline/golden_eval.py` so `audit_schematic_routing_quality`
and its per-net orthogonal graph & pin-elbow analyzers stay modular (<90 LOC each).
Re-exported from `training.pipeline.golden_eval` for 100% backward compatibility.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_TRANSISTOR_TYPES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})
_IC_TYPES = frozenset({"ic", "opamp", "opamp2"})
_PASSIVE_TYPES = frozenset(
    {
        "res",
        "varres",
        "cap",
        "varcap",
        "polcap",
        "ind",
        "ind_tapped",
        "crystal",
        "diode",
        "zener",
        "transformer",
    }
)
_ROUTING_FAMILIES: Tuple[str, ...] = ("transistor", "ic", "ext_port", "passive", "other")


def _routing_family(ctype: str) -> str:
    if ctype in _TRANSISTOR_TYPES:
        return "transistor"
    if ctype in _IC_TYPES:
        return "ic"
    if ctype == "ext_port":
        return "ext_port"
    if ctype in _PASSIVE_TYPES:
        return "passive"
    return "other"


def _merge_1d_intervals(ivals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not ivals:
        return []
    ivals.sort()
    out = [ivals[0]]
    for a, b in ivals[1:]:
        if a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _build_single_net_adjacency(
    h_by_y: Dict[int, List[Tuple[int, int]]],
    v_by_x: Dict[int, List[Tuple[int, int]]],
    special_by_y: Dict[int, List[int]],
    special_by_x: Dict[int, List[int]],
) -> Dict[Tuple[int, int], Set[Tuple[int, int]]]:
    """Build planar orthogonal grid adjacency for one electrical net."""
    mh = [(a, b, y) for y, ivs in h_by_y.items() for a, b in _merge_1d_intervals(ivs)]
    mv = [(x, a, b) for x, ivs in v_by_x.items() for a, b in _merge_1d_intervals(ivs)]
    h_sp = [{a, b} for a, b, _ in mh]
    v_sp = [{a, b} for _, a, b in mv]

    for hi, (x0, x1, y) in enumerate(mh):
        for px in special_by_y.get(y, ()):
            if x0 <= px <= x1:
                h_sp[hi].add(px)
        for vi, (vx, y0, y1) in enumerate(mv):
            if x0 <= vx <= x1 and y0 <= y <= y1:
                h_sp[hi].add(vx)
                v_sp[vi].add(y)
    for vi, (x, y0, y1) in enumerate(mv):
        for py in special_by_x.get(x, ()):
            if y0 <= py <= y1:
                v_sp[vi].add(py)

    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    for hi, (_, _, y) in enumerate(mh):
        xs = sorted(h_sp[hi])
        for xa, xb in zip(xs, xs[1:]):
            adj[(xa, y)].add((xb, y))
            adj[(xb, y)].add((xa, y))
    for vi, (x, _, _) in enumerate(mv):
        ys = sorted(v_sp[vi])
        for ya, yb in zip(ys, ys[1:]):
            adj[(x, ya)].add((x, yb))
            adj[(x, yb)].add((x, ya))
    return adj


def _build_per_net_adjacency(
    sch: Any,
    p2n: Dict[Tuple[int, int], str],
    all_pin_pts: Set[Tuple[int, int]],
    all_label_pts: Set[Tuple[int, int]],
    all_junc_pts: Set[Tuple[int, int]],
) -> Dict[str, Dict[Tuple[int, int], Set[Tuple[int, int]]]]:
    """Group orthogonal schematic wires by net so insulated crossings stay separate in adjacency."""
    h_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    v_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for w in (sch.wires or []):
        x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
        if x1 == x2 and y1 == y2:
            continue
        net_nm = p2n.get((x1, y1)) or p2n.get((x2, y2)) or "__UNNET__"
        if y1 == y2:
            h_by_net[net_nm][y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            v_by_net[net_nm][x1].append((min(y1, y2), max(y1, y2)))

    special_by_y: Dict[int, List[int]] = defaultdict(list)
    special_by_x: Dict[int, List[int]] = defaultdict(list)
    for pt in (all_pin_pts | all_label_pts | all_junc_pts):
        special_by_y[pt[1]].append(pt[0])
        special_by_x[pt[0]].append(pt[1])

    all_nets = set(h_by_net.keys()) | set(v_by_net.keys())
    return {
        net_nm: _build_single_net_adjacency(
            h_by_net.get(net_nm, {}),
            v_by_net.get(net_nm, {}),
            special_by_y,
            special_by_x,
        )
        for net_nm in all_nets
    }


def _classify_pin_elbow(
    pt: Tuple[int, int],
    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
    all_pin_pts: Set[Tuple[int, int]],
    all_label_pts: Set[Tuple[int, int]],
    *,
    outward_axis: Optional[str] = None,
    is_ext_port: bool = False,
) -> Tuple[bool, bool]:
    """Return `(has_micro_elbow, has_off_axis_elbow)` for a wired component pin."""
    nbrs = adj.get(pt)
    if not nbrs:
        return False, False
    has_micro = False
    has_off_axis = False
    for nb in nbrs:
        if nb in all_pin_pts:
            continue
        dx1, dy1 = nb[0] - pt[0], nb[1] - pt[1]
        len1 = abs(dx1) + abs(dy1)
        ax1 = "H" if dy1 == 0 else "V"

        if len1 <= 32 and nb not in all_label_pts:
            nb_nbrs = adj.get(nb, set())
            if len(nb_nbrs) == 2:
                other = next(o for o in nb_nbrs if o != pt)
                ax2 = "H" if other[1] == nb[1] else "V"
                len2 = abs(other[0] - nb[0]) + abs(other[1] - nb[1])
                if ax2 != ax1 and len2 >= 16:
                    has_micro = True
                    if is_ext_port or (outward_axis is not None and ax1 != outward_axis):
                        has_off_axis = True

        if outward_axis is not None and ax1 != outward_axis and len1 <= 32:
            has_micro = True
            has_off_axis = True

        if nb not in all_label_pts:
            nb_nbrs = adj.get(nb, set())
            if len(nb_nbrs) == 2:
                mid = next(o for o in nb_nbrs if o != pt)
                ax2 = "H" if mid[1] == nb[1] else "V"
                len2 = abs(mid[0] - nb[0]) + abs(mid[1] - nb[1])
                if ax2 != ax1 and len2 <= 32 and mid not in all_pin_pts and mid not in all_label_pts:
                    mid_nbrs = adj.get(mid, set())
                    if len(mid_nbrs) == 2:
                        far = next(o for o in mid_nbrs if o != nb)
                        ax3 = "H" if far[1] == mid[1] else "V"
                        if ax3 == ax1 and len1 <= 48:
                            has_micro = True
                            has_off_axis = True
    return has_micro, has_off_axis


def _expected_pin_outward_axes(
    comp: Any,
    wpins: List[Dict[str, Any]],
    fam: str,
) -> Dict[str, Optional[str]]:
    """Precompute expected outward wire axis per pin for passives, custom-pin ICs, and transistors."""
    pin_out_axis: Dict[str, Optional[str]] = {}
    if len(wpins) == 2 and fam == "passive":
        ax = "H" if int(wpins[0]["y"]) == int(wpins[1]["y"]) else "V"
        for wp in wpins:
            pin_out_axis[str(wp["name"])] = ax
    elif comp.custom_pins:
        for wp in wpins:
            sd = str(wp.get("side") or "").upper()
            pin_out_axis[str(wp["name"])] = "V" if sd in ("T", "B") else ("H" if sd in ("L", "R") else None)
    elif fam == "transistor" and len(wpins) == 3:
        wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
        ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
        pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
        if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
            if wmap[pair_nms[0]][0] == wmap[pair_nms[1]][0]:
                pin_out_axis[pair_nms[0]] = "V"
                pin_out_axis[pair_nms[1]] = "V"
                pin_out_axis[ctrl_nm] = "H"
            elif wmap[pair_nms[0]][1] == wmap[pair_nms[1]][1]:
                pin_out_axis[pair_nms[0]] = "H"
                pin_out_axis[pair_nms[1]] = "H"
                pin_out_axis[ctrl_nm] = "V"
    return pin_out_axis


def _accumulate_component_audit(
    comp: Any,
    wpins: List[Dict[str, Any]],
    c_pnet: Dict[str, str],
    p2n: Dict[Tuple[int, int], str],
    net_adj: Dict[str, Dict[Tuple[int, int], Set[Tuple[int, int]]]],
    all_pin_pts: Set[Tuple[int, int]],
    all_label_pts: Set[Tuple[int, int]],
    counts: Dict[str, Any],
) -> None:
    """Update routing cleanliness counters for one schematic component."""
    fam = _routing_family(comp.type)
    pin_out_axis = _expected_pin_outward_axes(comp, wpins, fam)

    if fam == "transistor":
        counts["transistor_total"] += 1
        tr_wired_nets: List[str] = []
        for wp in wpins:
            counts["transistor_pins_total"] += 1
            pt = (int(wp["x"]), int(wp["y"]))
            net_nm = c_pnet.get(wp["name"]) or p2n.get(pt)
            if net_nm and net_nm != "NC" and bool(net_adj.get(net_nm, {}).get(pt)):
                counts["transistor_pins_wired"] += 1
                tr_wired_nets.append(net_nm)
        if len(tr_wired_nets) >= 3:
            counts["transistor_3pin_wired"] += 1
            if len(set(tr_wired_nets)) >= 3:
                counts["transistor_distinct_3net"] += 1

    if comp.type == "ic" or (comp.type in ("opamp", "opamp2") and comp.custom_pins):
        counts["ic_total"] += 1
        for wp in wpins:
            counts["ic_pins_total"] += 1
            if str(wp.get("name", "")).strip().isdigit():
                counts["ic_pins_numbered"] += 1
            if wp.get("connected", True) is not False:
                counts["ic_pins_expected_wired"] += 1
            pt = (int(wp["x"]), int(wp["y"]))
            net_nm = c_pnet.get(wp["name"]) or p2n.get(pt)
            if net_nm and net_nm != "NC" and bool(net_adj.get(net_nm, {}).get(pt)):
                counts["ic_pins_wired"] += 1

    for wp in wpins:
        pt = (int(wp["x"]), int(wp["y"]))
        net_nm = c_pnet.get(wp["name"]) or p2n.get(pt)
        adj = net_adj.get(net_nm or "", {})
        if not net_nm or net_nm == "NC" or not adj.get(pt):
            continue
        counts["total_wired_pins"] += 1
        counts["wired_by_fam"][fam] += 1
        has_elbow, has_off_ax = _classify_pin_elbow(
            pt,
            adj,
            all_pin_pts,
            all_label_pts,
            outward_axis=pin_out_axis.get(str(wp["name"])),
            is_ext_port=(fam == "ext_port"),
        )
        if has_elbow:
            counts["micro_elbow_pins"] += 1
            counts["elbows_by_fam"][fam] += 1
        if has_off_ax:
            counts["off_axis_elbow_pins"] += 1
            counts["off_axis_by_fam"][fam] += 1
        if fam == "ext_port":
            counts["ext_port_total"] += 1
            if not has_off_ax:
                counts["ext_port_straight"] += 1


def audit_schematic_routing_quality(sch: Any, topo: Any) -> Dict[str, Any]:
    """
    Objective pin-binding & wire-routing cleanliness audit on a projected `SchematicModel`.

    Measures pin-attached micro-elbows & Z-doglegs overall and per component family,
    external port straight-connection rate, transistor 3-pin distinct-net wiring, and
    multi-pin IC pin wiring & numeric pin-label coverage.
    """
    from backend.vintage_library import get_world_pins

    all_pin_pts: Set[Tuple[int, int]] = set()
    all_label_pts: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in (sch.labels or [])}
    all_junc_pts: Set[Tuple[int, int]] = {(int(j.x), int(j.y)) for j in (sch.junctions or [])}

    comp_pins_cache: List[Tuple[Any, List[Dict[str, Any]]]] = []
    for comp in (sch.components or []):
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        comp_pins_cache.append((comp, wpins))
        for wp in wpins:
            all_pin_pts.add((int(wp["x"]), int(wp["y"])))

    p2n = getattr(topo, "point_to_net", None) or {}
    net_adj = _build_per_net_adjacency(sch, p2n, all_pin_pts, all_label_pts, all_junc_pts)
    pin_nets_map = getattr(topo, "component_pin_nets", None) or {}

    counts: Dict[str, Any] = {
        "total_wired_pins": 0,
        "micro_elbow_pins": 0,
        "off_axis_elbow_pins": 0,
        "wired_by_fam": {f: 0 for f in _ROUTING_FAMILIES},
        "elbows_by_fam": {f: 0 for f in _ROUTING_FAMILIES},
        "off_axis_by_fam": {f: 0 for f in _ROUTING_FAMILIES},
        "ext_port_total": 0,
        "ext_port_straight": 0,
        "transistor_total": 0,
        "transistor_3pin_wired": 0,
        "transistor_distinct_3net": 0,
        "transistor_pins_total": 0,
        "transistor_pins_wired": 0,
        "ic_total": 0,
        "ic_pins_total": 0,
        "ic_pins_expected_wired": 0,
        "ic_pins_wired": 0,
        "ic_pins_numbered": 0,
    }

    for comp, wpins in comp_pins_cache:
        _accumulate_component_audit(
            comp, wpins, pin_nets_map.get(comp.id, {}), p2n, net_adj, all_pin_pts, all_label_pts, counts
        )

    tot_pins = counts["total_wired_pins"]
    ep_tot = counts["ext_port_total"]
    tr_pt = counts["transistor_pins_total"]
    ic_pew = counts["ic_pins_expected_wired"]
    ic_pt = counts["ic_pins_total"]
    return {
        "total_wired_pins": tot_pins,
        "micro_elbow_pins": counts["micro_elbow_pins"],
        "micro_elbow_rate": round(counts["micro_elbow_pins"] / tot_pins, 4) if tot_pins else 0.0,
        "off_axis_elbow_pins": counts["off_axis_elbow_pins"],
        "off_axis_elbow_rate": round(counts["off_axis_elbow_pins"] / tot_pins, 4) if tot_pins else 0.0,
        "wired_pins_by_family": counts["wired_by_fam"],
        "micro_elbows_by_family": counts["elbows_by_fam"],
        "off_axis_elbows_by_family": counts["off_axis_by_fam"],
        "ext_port_total": ep_tot,
        "ext_port_straight": counts["ext_port_straight"],
        "ext_port_straight_rate": round(counts["ext_port_straight"] / ep_tot, 4) if ep_tot else 1.0,
        "transistor_total": counts["transistor_total"],
        "transistor_3pin_wired": counts["transistor_3pin_wired"],
        "transistor_distinct_3net": counts["transistor_distinct_3net"],
        "transistor_pins_total": tr_pt,
        "transistor_pins_wired": counts["transistor_pins_wired"],
        "transistor_pin_wired_rate": round(counts["transistor_pins_wired"] / tr_pt, 4) if tr_pt else 1.0,
        "ic_total": counts["ic_total"],
        "ic_pins_total": ic_pt,
        "ic_pins_expected_wired": ic_pew,
        "ic_pins_wired": counts["ic_pins_wired"],
        "ic_pins_numbered": counts["ic_pins_numbered"],
        "ic_pin_wired_rate": round(counts["ic_pins_wired"] / ic_pew, 4) if ic_pew else 1.0,
        "ic_pin_numbered_rate": round(counts["ic_pins_numbered"] / ic_pt, 4) if ic_pt else 1.0,
    }


def aggregate_routing_quality(circuit_reps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-tile routing quality dicts across all evaluated circuit tiles."""
    def _sum(key: str) -> int:
        return sum(int((r.get("routing_quality") or {}).get(key, 0)) for r in circuit_reps)

    def _sum_fam(key: str) -> Dict[str, int]:
        return {
            f: sum(int(((r.get("routing_quality") or {}).get(key) or {}).get(f, 0)) for r in circuit_reps)
            for f in _ROUTING_FAMILIES
        }

    tot_pins = _sum("total_wired_pins")
    tot_elbows = _sum("micro_elbow_pins")
    tot_off_ax = _sum("off_axis_elbow_pins")
    ep_tot, ep_str = _sum("ext_port_total"), _sum("ext_port_straight")
    tr_pt, tr_pw = _sum("transistor_pins_total"), _sum("transistor_pins_wired")
    ic_pt, ic_pew = _sum("ic_pins_total"), _sum("ic_pins_expected_wired")
    ic_pw, ic_pn = _sum("ic_pins_wired"), _sum("ic_pins_numbered")

    return {
        "total_wired_pins": tot_pins,
        "micro_elbow_pins": tot_elbows,
        "micro_elbow_rate": round(tot_elbows / tot_pins, 4) if tot_pins else 0.0,
        "off_axis_elbow_pins": tot_off_ax,
        "off_axis_elbow_rate": round(tot_off_ax / tot_pins, 4) if tot_pins else 0.0,
        "wired_pins_by_family": _sum_fam("wired_pins_by_family"),
        "micro_elbows_by_family": _sum_fam("micro_elbows_by_family"),
        "off_axis_elbows_by_family": _sum_fam("off_axis_elbows_by_family"),
        "ext_port_total": ep_tot,
        "ext_port_straight": ep_str,
        "ext_port_straight_rate": round(ep_str / ep_tot, 4) if ep_tot else 1.0,
        "transistor_total": _sum("transistor_total"),
        "transistor_3pin_wired": _sum("transistor_3pin_wired"),
        "transistor_distinct_3net": _sum("transistor_distinct_3net"),
        "transistor_pin_wired_rate": round(tr_pw / tr_pt, 4) if tr_pt else 1.0,
        "ic_total": _sum("ic_total"),
        "ic_pins_total": ic_pt,
        "ic_pins_expected_wired": ic_pew,
        "ic_pins_wired": ic_pw,
        "ic_pins_numbered": ic_pn,
        "ic_pin_wired_rate": round(ic_pw / ic_pew, 4) if ic_pew else 1.0,
        "ic_pin_numbered_rate": round(ic_pn / ic_pt, 4) if ic_pt else 1.0,
    }


__all__ = [
    "aggregate_routing_quality",
    "audit_schematic_routing_quality",
]
