"""
Authentic LTspice IV / XVII / 24 (.asc) Schematic Exporter and Importer.

Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).

Handles:
- Exact LTspice Version 4 SHEET headers, WIRE segments, FLAG ground/net labels,
  SYMBOL placements (R0..R270, M0..M270), SYMATTR InstName/Value attributes,
  and embedded SPICE directives (.model cards + simulation commands).
- Automatic wire splitting at explicit 4-way junction dots so LTspice renders
  connected junctions vs non-connected crossing wires accurately.
- Native LTspice transformer representation (coupled ind pair + K directive).
- Round-trip .asc parser so saved LTspice schematics can be re-imported,
  validated, edited, and simulated right inside the web app.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .common.part_registry import lookup_part_spice_model
from .models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from .netlist import (
    ExtractedTopology,
    _spice_inst_name,
    extract_topology,
    point_on_segment_coords,
)
from .vintage_library import (
    GRID_SIZE,
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    SymbolDef,
    format_si_value,
    get_component_world_pins,
    get_magnetic_group_core_type,
    get_magnetic_group_coupling_k,
    get_magnetic_group_id,
    get_tapped_ind_ordered_tap_pins,
    get_tapped_ind_tap_fraction,
    get_tapped_ind_tap_fractions,
    get_world_pins,
    is_3pin_crystal,
    is_tapped_inductor,
    parse_spice_value,
    parse_transformer_value,
    snap_to_grid,
    split_multi_tapped_inductance,
    split_tapped_inductance,
    transform_point,
)


def _split_wires_at_junctions(
    wires: List[WireModel], junctions: List[JunctionModel]
) -> List[Tuple[int, int, int, int]]:
    """Split grid-snapped wires passing through explicit junction dots and deduplicate segments.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: wires (list of WireModel) and junctions (list of JunctionModel) to index in O(W + J).
    Outputs: Deduplicated list of (x1, y1, x2, y2) integer wire segments preserving LTspice crossing rules.
    """
    raw_segments: List[Tuple[int, int, int, int]] = [
        (snap_to_grid(w.x1), snap_to_grid(w.y1), snap_to_grid(w.x2), snap_to_grid(w.y2))
        for w in wires
        if not (w.x1 == w.x2 and w.y1 == w.y2)
    ]
    j_pts = list(dict.fromkeys((snap_to_grid(j.x), snap_to_grid(j.y)) for j in junctions))

    if not j_pts:
        segments = raw_segments
    else:
        tol = 2
        j_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        j_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for jx, jy in j_pts:
            j_by_y[jy].append((jx, jy))
            j_by_x[jx].append((jx, jy))

        segments: List[Tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in raw_segments:
            splits: List[Tuple[int, int]] = []
            if y1 == y2:
                lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
                for yy in range(y1 - tol, y1 + tol + 1):
                    for jx, jy in j_by_y.get(yy, ()):
                        if (jx == x1 and jy == y1) or (jx == x2 and jy == y2):
                            continue
                        if (lo - tol) <= jx <= (hi + tol):
                            splits.append((jx, jy))
                if splits:
                    splits.sort(key=lambda pt: pt[0], reverse=(x2 < x1))
            elif x1 == x2:
                lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
                for xx in range(x1 - tol, x1 + tol + 1):
                    for jx, jy in j_by_x.get(xx, ()):
                        if (jx == x1 and jy == y1) or (jx == x2 and jy == y2):
                            continue
                        if (lo - tol) <= jy <= (hi + tol):
                            splits.append((jx, jy))
                if splits:
                    splits.sort(key=lambda pt: pt[1], reverse=(y2 < y1))
            else:
                dx = x2 - x1
                dy = y2 - y1
                for jx, jy in j_pts:
                    if (jx == x1 and jy == y1) or (jx == x2 and jy == y2):
                        continue
                    if point_on_segment_coords(jx, jy, x1, y1, x2, y2, tol=tol):
                        splits.append((jx, jy))
                if splits:
                    splits.sort(key=lambda pt: (pt[0] - x1) * dx + (pt[1] - y1) * dy)

            if not splits:
                segments.append((x1, y1, x2, y2))
            else:
                cx, cy = x1, y1
                for sx, sy in splits:
                    if (sx, sy) != (cx, cy):
                        segments.append((cx, cy, sx, sy))
                        cx, cy = sx, sy
                if (x2, y2) != (cx, cy):
                    segments.append((cx, cy, x2, y2))

    # Deduplicate identical segments
    seen = set()
    unique: List[Tuple[int, int, int, int]] = []
    for seg in segments:
        x1, y1, x2, y2 = seg
        key = ((x1, y1), (x2, y2)) if (x1, y1) <= (x2, y2) else ((x2, y2), (x1, y1))
        if key not in seen:
            seen.add(key)
            unique.append(seg)
    return unique


def _sanitize_ltspice_symbol_name(raw: str) -> str:
    """Return a filesystem- and LTspice-safe `.asy` symbol stem capped at 48 characters.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: raw (str) part number, model, or reference label.
    Outputs: Sanitized `[A-Za-z0-9_-]` symbol stem, defaulting to "IC" when empty.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return cleaned[:48] or "IC"


def _resolve_custom_symbol_specs(
    schematic: SchematicModel,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """Assign deterministic collision-free `.asy` symbol names and normalized specs for custom-pin components.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic (SchematicModel) whose non-inductor/non-transistor `custom_pins` instances are inspected.
    Outputs: Tuple of (comp_id_to_sym dict, sym_specs dict keyed by symbol stem with bbox, pins, shape, and apex_dir).
    """
    comp_id_to_sym: Dict[str, str] = {}
    sym_specs: Dict[str, Dict[str, Any]] = {}
    sym_sigs: Dict[str, Tuple[Any, ...]] = {}

    for comp in schematic.components:
        if comp.type == "nmos_dg":
            sym_dg = SYMBOL_LIBRARY["nmos_dg"]
            sym_name = "nmos_dg"
            comp_id_to_sym[comp.id] = sym_name
            if sym_name not in sym_specs:
                norm_dg = [
                    {
                        "name": p.name,
                        "dx": p.dx,
                        "dy": p.dy,
                        "order": p.order,
                        "side": "L" if p.dx == 0 else "R",
                        "connected": True,
                    }
                    for p in sym_dg.pins
                ]
                sym_specs[sym_name] = {
                    "sym_name": sym_name,
                    "value": "3SK40",
                    "bbox": sym_dg.bbox,
                    "pins": norm_dg,
                    "shape": "nmos_dg",
                    "apex_dir": "",
                    "flipped_pol": False,
                }
            continue
        if comp.type in ("ind", "ind_tapped", "npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            # Tapped inductors & inline-pin BJTs/FETs export natively as standard LTspice symbols
            continue
        cpins = getattr(comp, "custom_pins", None)
        if not cpins:
            continue

        ordered_pins = sorted(
            cpins,
            key=lambda p: (int(p.get("order", 9999)), str(p.get("name", ""))),
        )
        cb = getattr(comp, "custom_bbox", None)
        if cb and len(cb) == 4:
            bx0, by0, bx1, by1 = (
                snap_to_grid(int(cb[0])),
                snap_to_grid(int(cb[1])),
                snap_to_grid(int(cb[2])),
                snap_to_grid(int(cb[3])),
            )
        else:
            dxs = [snap_to_grid(int(p["dx"])) for p in ordered_pins]
            dys = [snap_to_grid(int(p["dy"])) for p in ordered_pins]
            bx0, bx1 = min(dxs), max(dxs)
            by0, by1 = min(dys), max(dys)
            if bx1 - bx0 < 32:
                bx0 -= 16
                bx1 += 16
            if by1 - by0 < 32:
                by0 -= 16
                by1 += 16

        norm_pins: List[Dict[str, Any]] = []
        for idx, p in enumerate(ordered_pins, start=1):
            dx = snap_to_grid(int(p["dx"]))
            dy = snap_to_grid(int(p["dy"]))
            side = str(p.get("side") or "").upper()
            if side not in ("T", "B", "L", "R"):
                dists = {
                    "T": abs(dy - by0),
                    "B": abs(dy - by1),
                    "L": abs(dx - bx0),
                    "R": abs(dx - bx1),
                }
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            norm_pins.append({
                "name": str(p.get("name", idx)),
                "dx": dx,
                "dy": dy,
                "order": idx,
                "side": side,
                "connected": bool(p.get("connected", True)),
            })

        shape = (
            "crystal3"
            if comp.type == "crystal"
            else ("triangle" if comp.type in ("opamp", "opamp2") else "rect")
        )
        apex_dir = ""
        if shape == "triangle":
            ann_c = comp.annotations or {}
            apex_dir = str(ann_c.get("apex_dir") or "").upper()
            if apex_dir not in ("R", "L", "U", "D"):
                side_cnt = {"T": 0, "B": 0, "L": 0, "R": 0}
                for p in norm_pins:
                    side_cnt[p["side"]] = side_cnt.get(p["side"], 0) + 1
                if side_cnt["R"] == 1 and side_cnt["L"] >= 1:
                    apex_dir = "R"
                elif side_cnt["L"] == 1 and side_cnt["R"] >= 1:
                    apex_dir = "L"
                elif side_cnt["B"] == 1 and side_cnt["T"] >= 1:
                    apex_dir = "D"
                elif side_cnt["T"] == 1 and side_cnt["B"] >= 1:
                    apex_dir = "U"
                else:
                    apex_dir = "R"
        sig = (
            shape,
            apex_dir,
            (bx0, by0, bx1, by1),
            tuple((p["name"], p["dx"], p["dy"], p["order"], p["side"]) for p in norm_pins),
        )
        raw_label = (comp.part_number or comp.model or comp.value or comp.refdes or "IC").strip()
        base_name = _sanitize_ltspice_symbol_name(raw_label)

        sym_name = base_name
        if sym_name in sym_sigs and sym_sigs[sym_name] != sig:
            ref_tag = _sanitize_ltspice_symbol_name(comp.refdes or comp.id)
            cand = f"{base_name}_{ref_tag}"
            suffix = 2
            while cand in sym_sigs and sym_sigs[cand] != sig:
                cand = f"{base_name}_{ref_tag}_{suffix}"
                suffix += 1
            sym_name = cand

        comp_id_to_sym[comp.id] = sym_name
        if sym_name not in sym_specs:
            sym_sigs[sym_name] = sig
            sym_specs[sym_name] = {
                "sym_name": sym_name,
                "value": raw_label or sym_name,
                "bbox": (bx0, by0, bx1, by1),
                "pins": norm_pins,
                "shape": shape,
                "apex_dir": apex_dir,
                "flipped_pol": bool((comp.annotations or {}).get("invert_polarity_flipped", False)),
            }

    return comp_id_to_sym, sym_specs


def export_ltspice_asy_files(schematic: SchematicModel) -> Dict[str, str]:
    """Generate LTspice Version 4 `SymbolType BLOCK` `.asy` files for custom-pin ICs, op-amps, and 3-pin crystals.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic (SchematicModel) containing components with `custom_pins`.
    Outputs: Dict mapping `"<symbol_name>.asy"` filenames to newline-terminated `.asy` file text matching `.asc` placements.
    """
    _, sym_specs = _resolve_custom_symbol_specs(schematic)
    justify_map = {"T": "TOP", "B": "BOTTOM", "L": "LEFT", "R": "RIGHT"}
    asy_files: Dict[str, str] = {}

    for sym_name, spec in sym_specs.items():
        bx0, by0, bx1, by1 = spec["bbox"]
        cx = snap_to_grid(0.5 * (bx0 + bx1))
        cy = snap_to_grid(0.5 * (by0 + by1))
        pins = spec["pins"]
        val_label = spec["value"]
        shape = spec.get("shape", "rect")

        lines: List[str] = [
            "Version 4",
            "SymbolType BLOCK",
        ]

        if shape == "triangle":
            apex_dir = spec.get("apex_dir", "R")
            r_pins = [p for p in pins if p["side"] == "R"]
            l_pins = [p for p in pins if p["side"] == "L"]
            t_pins = [p for p in pins if p["side"] == "T"]
            b_pins = [p for p in pins if p["side"] == "B"]
            if apex_dir == "R":
                apex_y = r_pins[0]["dy"] if len(r_pins) == 1 else cy
                va, vb, vap = (bx0, by0), (bx0, by1), (bx1, apex_y)
                base_side, apex_side = "L", "R"
            elif apex_dir == "L":
                apex_y = l_pins[0]["dy"] if len(l_pins) == 1 else cy
                va, vb, vap = (bx1, by0), (bx1, by1), (bx0, apex_y)
                base_side, apex_side = "R", "L"
            elif apex_dir == "D":
                apex_x = b_pins[0]["dx"] if len(b_pins) == 1 else cx
                va, vb, vap = (bx0, by0), (bx1, by0), (apex_x, by1)
                base_side, apex_side = "T", "B"
            else:
                apex_x = t_pins[0]["dx"] if len(t_pins) == 1 else cx
                va, vb, vap = (bx0, by1), (bx1, by1), (apex_x, by0)
                base_side, apex_side = "B", "T"

            # 3 triangle body edges
            lines.append(f"LINE Normal {va[0]} {va[1]} {vb[0]} {vb[1]}")
            lines.append(f"LINE Normal {va[0]} {va[1]} {vap[0]} {vap[1]}")
            lines.append(f"LINE Normal {vb[0]} {vb[1]} {vap[0]} {vap[1]}")

            # Lead stubs from sloped triangle edges out to grid-aligned T/B (or L/R) pins
            for p in pins:
                sd = p["side"]
                if sd in (base_side, apex_side):
                    continue
                pdx, pdy = int(p["dx"]), int(p["dy"])
                if apex_dir in ("R", "L"):
                    denom = vap[0] - va[0]
                    t_s = max(0.02, min(0.98, (pdx - va[0]) / float(denom))) if denom != 0 else 0.5
                    v_st = va if sd == "T" else vb
                    wy_wall = int(round(v_st[1] + t_s * (vap[1] - v_st[1])))
                    if abs(pdy - wy_wall) >= 2:
                        lines.append(f"LINE Normal {pdx} {pdy} {pdx} {wy_wall}")
                else:
                    denom = vap[1] - va[1]
                    t_s = max(0.02, min(0.98, (pdy - va[1]) / float(denom))) if denom != 0 else 0.5
                    v_st = va if sd == "L" else vb
                    wx_wall = int(round(v_st[0] + t_s * (vap[0] - v_st[0])))
                    if abs(pdx - wx_wall) >= 2:
                        lines.append(f"LINE Normal {pdx} {pdy} {wx_wall} {pdy}")

            # Input polarity '-' and '+' strokes inside flat base
            base_pins_s = sorted(
                [p for p in pins if p["side"] == base_side],
                key=lambda q: q["dy"] if apex_dir in ("R", "L") else q["dx"],
            )
            if len(base_pins_s) >= 2:
                in_x = 10 if apex_dir == "R" else (-10 if apex_dir == "L" else 0)
                in_y = 10 if apex_dir == "D" else (-10 if apex_dir == "U" else 0)
                flipped = bool(spec.get("flipped_pol", False))
                for idx_bp, bp in enumerate((base_pins_s[0], base_pins_s[-1])):
                    gx = int(bp["dx"]) + in_x
                    gy = int(bp["dy"]) + in_y
                    lines.append(f"LINE Normal {gx - 4} {gy} {gx + 4} {gy}")
                    is_plus = flipped if idx_bp == 0 else (not flipped)
                    if is_plus:
                        lines.append(f"LINE Normal {gx} {gy - 4} {gx} {gy + 4}")

            desc = f"RetroSchem auto-generated triangular OpAmp IC symbol ({len(pins)} pins)"
        elif shape == "nmos_dg":
            # Circled 4-terminal dual-gate N-channel depletion MOSFET (D, G2, G1, S)
            lines.append("CIRCLE Normal 16 16 80 80")
            # Left gate leads & separated vertical insulated gate bars
            lines.append("LINE Normal 0 32 36 32")
            lines.append("LINE Normal 36 24 36 42")
            lines.append("LINE Normal 0 64 36 64")
            lines.append("LINE Normal 36 54 36 72")
            # Vertical channel bar + Drain (top-right) + Source & substrate tie (bottom-right)
            lines.append("LINE Normal 46 24 46 72")
            lines.append("LINE Normal 46 32 96 32")
            lines.append("LINE Normal 46 64 96 64")
            lines.append("LINE Normal 46 48 64 48")
            lines.append("LINE Normal 64 48 64 64")
            lines.append("LINE Normal 46 48 54 44")
            lines.append("LINE Normal 46 48 54 52")
            desc = "RetroSchem auto-generated 4-terminal Dual-Gate N-MOSFET symbol (3SK40 / 3SK45)"
        elif shape == "crystal3":
            # 3-pin ceramic crystal filter (`Z101 10.7MM` style): split top bars + piezo rect + bottom T bar
            lines.append("LINE Normal 16 0 16 18")
            lines.append("LINE Normal 4 18 26 18")
            lines.append("LINE Normal 48 0 48 18")
            lines.append("LINE Normal 38 18 60 18")
            lines.append("RECTANGLE Normal 6 24 58 40")
            lines.append("LINE Normal 18 46 46 46")
            lines.append("LINE Normal 32 46 32 64")
            desc = "RetroSchem auto-generated 3-pin ceramic crystal filter symbol"
        else:
            lines.append(f"RECTANGLE Normal {bx0} {by0} {bx1} {by1}")
            desc = f"RetroSchem auto-generated multi-pin IC symbol ({len(pins)} pins)"

        lines.extend([
            f"WINDOW 0 {cx} {by0 - 16} Bottom 2",
            f"WINDOW 3 {cx} {cy} Center 2",
            "SYMATTR Prefix X",
            f"SYMATTR Value {val_label}",
            f"SYMATTR Description {desc}",
        ])
        for p in pins:
            just = justify_map.get(p["side"], "LEFT")
            lines.append(f"PIN {p['dx']} {p['dy']} {just} 8")
            lines.append(f"PINATTR PinName {p['name']}")
            lines.append(f"PINATTR SpiceOrder {p['order']}")

        asy_files[f"{sym_name}.asy"] = "\n".join(lines) + "\n"

    return asy_files


# Convenient alias
export_ltspice_asy_map = export_ltspice_asy_files


def _ind_origin_and_rot_for_pins(
    ax: int, ay: int, bx: int, by: int
) -> Tuple[int, int, str]:
    """Compute grid-snapped LTspice `SYMBOL ind` origin and rotation placing pins at `(ax, ay)` and `(bx, by)`.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: ax, ay (Pin 1 coordinates) and bx, by (Pin 2 coordinates, axis-aligned 80 units apart).
    Outputs: Tuple of (ox, oy, rotation) where rotation is one of "R0", "R90", "R180", or "R270".
    """
    dx = bx - ax
    dy = by - ay
    if abs(dy) >= abs(dx):
        if dy >= 0:
            return snap_to_grid(ax - 16), snap_to_grid(ay - 16), "R0"
        return snap_to_grid(ax + 16), snap_to_grid(ay + 16), "R180"
    if dx >= 0:
        return snap_to_grid(ax - 16), snap_to_grid(ay + 16), "R270"
    return snap_to_grid(ax + 16), snap_to_grid(ay - 16), "R90"


def _tapped_ind_ltspice_geometry(
    cx: int,
    cy: int,
    rot: str,
    tap_local: Tuple[int, int] = (48, 48),
) -> Dict[str, Tuple[int, int]]:
    """Map local R0 single-tap inductor anchor points through `rot` onto the 16-unit LTspice grid.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: cx, cy (symbol origin ints), rot (LTspice orientation string), tap_local (local R0 (dx, dy) tap offset).
    Outputs: Dict mapping anchor keys ("W1", "W2", "WT", "M1", "M2", "MT") to snapped world (x, y) tuples.
    """
    tdx, tdy = snap_to_grid(tap_local[0]), snap_to_grid(tap_local[1])
    mx = 96 if tdx >= 16 else -64
    pts: Dict[str, Tuple[int, int]] = {}
    for key, (lx, ly) in (
        ("W1", (16, 16)),
        ("W2", (16, 96)),
        ("WT", (tdx, tdy)),
        ("M1", (mx, 16)),
        ("M2", (mx, 96)),
        ("MT", (mx, tdy)),
    ):
        tx, ty = transform_point(lx, ly, rot)
        pts[key] = (snap_to_grid(cx + tx), snap_to_grid(cy + ty))
    return pts


def _build_local_tapped_ind_plan(
    cx: int,
    cy: int,
    rot: str,
    ordered_taps: List[Dict[str, Any]],
) -> Tuple[List[Tuple[Tuple[int, int], Tuple[int, int]]], List[Tuple[int, int, int, int]]]:
    """Build world inductor pin pairs and routing wires for a local 1-tap or multi-tap coil split.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: cx, cy (origin ints), rot (LTspice orientation), ordered_taps (axially ordered tap pin dicts).
    Outputs: Tuple of (list of ((x1, y1), (x2, y2)) sub-inductor pin pairs, list of (x1, y1, x2, y2) wire segments).
    """
    def _tw(lx: int, ly: int) -> Tuple[int, int]:
        """Transform a local R0 grid offset into snapped world coordinates for this tapped inductor.

        Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
        Inputs: lx, ly (local R0 integer offsets relative to `(cx, cy)`).
        Outputs: Snapped world coordinate tuple `(wx, wy)`.
        """
        tx, ty = transform_point(lx, ly, rot)
        return (snap_to_grid(cx + tx), snap_to_grid(cy + ty))

    m_taps = len(ordered_taps)
    if m_taps == 1:
        tdx = snap_to_grid(int(ordered_taps[0].get("dx", 48)))
        tdy = snap_to_grid(int(ordered_taps[0].get("dy", 48)))
        g = _tapped_ind_ltspice_geometry(cx, cy, rot, (tdx, tdy))
        ind_pairs = [(g["W1"], g["M1"]), (g["M2"], g["W2"])]
        wires = [
            (g["M1"][0], g["M1"][1], g["MT"][0], g["MT"][1]),
            (g["MT"][0], g["MT"][1], g["M2"][0], g["M2"][1]),
            (g["WT"][0], g["WT"][1], g["MT"][0], g["MT"][1]),
        ]
        return ind_pairs, wires

    x_col = 64 + 16 * (m_taps + 1)
    y_base = 112
    c_nodes = [(x_col, y_base + 80 * j) for j in range(m_taps + 2)]
    local_inds = [(c_nodes[j], c_nodes[j + 1]) for j in range(m_taps + 1)]
    local_wires: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
        # Pin 1 (16, 16) -> top of L_1
        ((16, 16), (x_col, 16)),
        ((x_col, 16), c_nodes[0]),
        # Pin 2 (16, 96) -> bottom of L_{M+1} on outer right track (x_col + 16)
        ((16, 96), (x_col + 16, 96)),
        ((x_col + 16, 96), (x_col + 16, c_nodes[-1][1])),
        ((x_col + 16, c_nodes[-1][1]), c_nodes[-1]),
    ]
    for k_idx, tp in enumerate(ordered_taps, start=1):
        tdx = snap_to_grid(int(tp.get("dx", 48)))
        tdy = snap_to_grid(int(tp.get("dy", 48)))
        ck = c_nodes[k_idx]
        x_track = (48 + 16 * k_idx) if tdx >= 16 else (-16 - 16 * k_idx)
        local_wires.extend([
            ((tdx, tdy), (x_track, tdy)),
            ((x_track, tdy), (x_track, ck[1])),
            ((x_track, ck[1]), ck),
        ])

    world_inds = [(_tw(a[0], a[1]), _tw(b[0], b[1])) for a, b in local_inds]
    world_wires: List[Tuple[int, int, int, int]] = []
    for a, b in local_wires:
        wa, wb = _tw(a[0], a[1]), _tw(b[0], b[1])
        if wa != wb:
            world_wires.append((wa[0], wa[1], wb[0], wb[1]))
    return world_inds, world_wires


def _local_tapped_plan_collides(
    own_orig_pins: Set[Tuple[int, int]],
    ind_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    cand_wires: List[Tuple[int, int, int, int]],
    other_pts: Set[Tuple[int, int]],
    other_wires: List[Tuple[int, int, int, int]],
) -> bool:
    """Check whether a local tapped-inductor layout collides with any external pin, label, or wire.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: own_orig_pins (set), ind_pairs (sub-inductor endpoints), cand_wires (candidate segments), other_pts (external points), other_wires (existing segments).
    Outputs: True if any external point intersects candidate geometry or a new endpoint touches an existing wire, else False.
    """
    all_segs: List[Tuple[int, int, int, int]] = list(cand_wires)
    new_pts: Set[Tuple[int, int]] = set()
    for pa, pb in ind_pairs:
        all_segs.append((pa[0], pa[1], pb[0], pb[1]))
        if pa not in own_orig_pins:
            new_pts.add(pa)
        if pb not in own_orig_pins:
            new_pts.add(pb)
    for x1, y1, x2, y2 in cand_wires:
        if (x1, y1) not in own_orig_pins:
            new_pts.add((x1, y1))
        if (x2, y2) not in own_orig_pins:
            new_pts.add((x2, y2))

    # 1. No external pin / label / wire endpoint may touch any candidate inductor or wire
    for pt in other_pts:
        if pt in own_orig_pins:
            continue
        if pt in new_pts:
            return True
        px, py = pt
        for x1, y1, x2, y2 in all_segs:
            if point_on_segment_coords(px, py, x1, y1, x2, y2, tol=2):
                return True

    # 2. No newly created candidate endpoint may land on an existing schematic wire
    for px, py in new_pts:
        for wx1, wy1, wx2, wy2 in other_wires:
            if point_on_segment_coords(px, py, wx1, wy1, wx2, wy2, tol=2):
                return True

    return False


@dataclass
class _AscExportState:
    """Mutable accumulator shared across LTspice `.asc` per-device-family emitters.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    """

    lines: List[str]
    comp_id_to_sym: Dict[str, str]
    tapped_plans: Dict[str, Dict[str, Any]]
    emitted_flags: Set[Tuple[int, int, str]]
    used_models: List[str] = field(default_factory=list)
    k_directives: List[str] = field(default_factory=list)
    used_k_upper: Set[str] = field(default_factory=set)
    magnetic_groups: Dict[str, List[Tuple[ComponentModel, List[str]]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    extra_comments: List[Tuple[int, int, str]] = field(default_factory=list)
    ic_subckts: Dict[str, List[str]] = field(default_factory=dict)
    needs_opamp_lib: bool = False
    max_y: int = 64

    def unique_k_name(self, base_tag: str) -> str:
        """Generate a unique LTspice `K_<tag>` mutual-coupling directive name.

        Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
        Inputs: base_tag (str) raw tag sanitized to alphanumeric/underscore characters.
        Outputs: Unique `K_*` identifier string; registers its uppercase form in `self.used_k_upper`.
        """
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(base_tag).strip()).strip("_") or "MG"
        cand = f"K_{safe}"
        idx_k = 2
        while cand.upper() in self.used_k_upper:
            cand = f"K_{safe}_{idx_k}"
            idx_k += 1
        self.used_k_upper.add(cand.upper())
        return cand


_AscEmitter = Callable[
    [_AscExportState, ComponentModel, SymbolDef, str, int, int, str, str, str],
    None,
]


def _collect_base_flags_and_bounds(
    schematic: SchematicModel,
    base_wires: List[Tuple[int, int, int, int]],
) -> Tuple[
    Set[Tuple[int, int, str]],
    List[str],
    Set[Tuple[int, int]],
    Dict[str, List[Dict[str, Any]]],
    int,
]:
    """Collect deduplicated base `FLAG` lines, world pin coordinates, and sheet lower Y bound.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic (SchematicModel) and base_wires (list of grid-snapped wire 4-tuples).
    Outputs: 5-tuple of (emitted_flags set, base_flag_lines, label_pts set, comp_world_pins_map, sheet_max_y).
    """
    emitted_flags: Set[Tuple[int, int, str]] = set()
    base_flag_lines: List[str] = []
    label_pts: Set[Tuple[int, int]] = set()
    sheet_max_y = 64

    for lbl in schematic.labels:
        lx = snap_to_grid(lbl.x)
        ly = snap_to_grid(lbl.y)
        name = "0" if lbl.name.strip().upper() in {"0", "GND", "AGND", "EARTH"} else lbl.name.strip()
        emitted_flags.add((lx, ly, name.upper()))
        base_flag_lines.append(f"FLAG {lx} {ly} {name}")
        label_pts.add((lx, ly))
        sheet_max_y = max(sheet_max_y, ly + 64)

    comp_world_pins_map: Dict[str, List[Dict[str, Any]]] = {}
    for comp in schematic.components:
        wps = get_component_world_pins(comp)
        comp_world_pins_map[comp.id] = wps
        sheet_max_y = max(sheet_max_y, snap_to_grid(comp.y) + 128)
        for p in wps:
            sheet_max_y = max(sheet_max_y, snap_to_grid(p["y"]) + 64)
    for x1, y1, x2, y2 in base_wires:
        sheet_max_y = max(sheet_max_y, y1 + 64, y2 + 64)

    return emitted_flags, base_flag_lines, label_pts, comp_world_pins_map, sheet_max_y


def _resolve_tapped_ind_segments(
    comp: ComponentModel,
    val: str,
) -> Tuple[List[Dict[str, Any]], List[float], List[float], float]:
    """Resolve canonical tap pins, turns fractions, split sub-inductances, and coupling factor `k`.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: comp (ComponentModel tapped inductor) and val (total inductance SPICE value string).
    Outputs: 4-tuple of (ordered_taps list, tap_fracs list, seg_ls inductance floats, k_val float).
    """
    l_tot = parse_spice_value(val)
    l_tot = max(1e-12, l_tot if (l_tot is not None and l_tot > 0) else 10e-3)

    ordered_taps = get_tapped_ind_ordered_tap_pins(comp)
    if not ordered_taps:
        ordered_taps = [{"name": "TAP", "dx": 48, "dy": 48, "order": 3, "side": "R", "connected": True}]
    m_taps = len(ordered_taps)
    raw_fracs = get_tapped_ind_tap_fractions(comp)
    if len(raw_fracs) >= m_taps:
        tap_fracs = list(raw_fracs[:m_taps])
    elif m_taps == 1:
        tap_fracs = [raw_fracs[0] if raw_fracs else get_tapped_ind_tap_fraction(comp)]
    else:
        tap_fracs = [max(0.1, min(0.9, float(i + 1) / float(m_taps + 1))) for i in range(m_taps)]

    k_self = 0.99
    raw_ck = (comp.annotations or {}).get("coupling_k")
    if raw_ck is not None:
        try:
            kv = float(raw_ck)
            if 0.0 < kv < 1.0:
                k_self = kv
        except (TypeError, ValueError):
            pass
    seg_ls, k_val = split_multi_tapped_inductance(l_tot, tap_fracs, k=k_self)
    if len(seg_ls) != m_taps + 1:
        tap_fracs = [max(0.1, min(0.9, float(i + 1) / float(m_taps + 1))) for i in range(m_taps)]
        seg_ls, k_val = split_multi_tapped_inductance(l_tot, tap_fracs, k=k_self)
    return ordered_taps, tap_fracs, seg_ls, k_val


def _plan_tapped_inductor_aux_strip(
    comp: ComponentModel,
    l_base: str,
    ordered_taps: List[Dict[str, Any]],
    seg_ls: List[float],
    own_wps: List[Dict[str, Any]],
    topo: ExtractedTopology,
    emitted_flags: Set[Tuple[int, int, str]],
    extra_flag_lines: List[str],
    aux_x: int,
    aux_y: int,
    plan_max_y: int,
) -> Tuple[List[Tuple[int, int, str, str, float]], List[str], int]:
    """Place a colliding tapped inductor on the auxiliary bottom strip wired via topology `FLAG`s.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: comp, l_base, ordered_taps, seg_ls, own_wps, topo, mutable emitted_flags/extra_flag_lines, aux_x, aux_y, plan_max_y.
    Outputs: 3-tuple of (sub_symbols list, seg_names list, updated plan_max_y); appends deduplicated FLAG lines in place.
    """
    pin_map = topo.component_pin_nets.get(comp.id, {})
    wp_by_name = {
        str(p["name"]): (snap_to_grid(p["x"]), snap_to_grid(p["y"]))
        for p in own_wps
    }
    ordered_term_names = ["1", *[str(tp.get("name", f"TAP{i}")) for i, tp in enumerate(ordered_taps, 1)], "2"]
    term_nets: List[str] = []
    for t_idx, tname in enumerate(ordered_term_names):
        lookup_name = tname
        if lookup_name not in pin_map and lookup_name == "TAP" and "CT" in pin_map:
            lookup_name = "CT"
        net_raw = pin_map.get(lookup_name, f"N_{l_base}_P{t_idx + 1}")
        net_clean = "0" if net_raw == "0" else (re.sub(r"\s+", "_", str(net_raw).strip()) or f"N_{l_base}_P{t_idx + 1}")
        term_nets.append(net_clean)
        orig_pt = wp_by_name.get(lookup_name)
        if orig_pt is not None and (orig_pt[0], orig_pt[1], net_clean.upper()) not in emitted_flags:
            emitted_flags.add((orig_pt[0], orig_pt[1], net_clean.upper()))
            extra_flag_lines.append(f"FLAG {orig_pt[0]} {orig_pt[1]} {net_clean}")

    sub_symbols: List[Tuple[int, int, str, str, float]] = []
    seg_names: List[str] = []
    for idx_s, seg_l in enumerate(seg_ls, start=1):
        sy = aux_y + 80 * (idx_s - 1)
        sname = f"{l_base}_{idx_s}"
        sub_symbols.append((aux_x, sy, "R0", sname, seg_l))
        seg_names.append(sname)
        p1x, p1y = aux_x + 16, sy + 16
        net_top = term_nets[idx_s - 1]
        if (p1x, p1y, net_top.upper()) not in emitted_flags:
            emitted_flags.add((p1x, p1y, net_top.upper()))
            extra_flag_lines.append(f"FLAG {p1x} {p1y} {net_top}")
        plan_max_y = max(plan_max_y, sy + 128)
    p_last_x = aux_x + 16
    p_last_y = aux_y + 80 * (len(seg_ls) - 1) + 96
    net_bot = term_nets[-1]
    if (p_last_x, p_last_y, net_bot.upper()) not in emitted_flags:
        emitted_flags.add((p_last_x, p_last_y, net_bot.upper()))
        extra_flag_lines.append(f"FLAG {p_last_x} {p_last_y} {net_bot}")
    return sub_symbols, seg_names, plan_max_y


def _plan_all_tapped_inductors(
    schematic: SchematicModel,
    comp_inst_names: Dict[str, str],
    base_wires: List[Tuple[int, int, int, int]],
    label_pts: Set[Tuple[int, int]],
    comp_world_pins_map: Dict[str, List[Dict[str, Any]]],
    emitted_flags: Set[Tuple[int, int, str]],
    sheet_max_y: int,
) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[int, int, int, int]], List[str]]:
    """Pre-plan local or collision-free auxiliary-strip splits for every tapped inductor in the schematic.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic, comp_inst_names, base_wires, label_pts, comp_world_pins_map, mutable emitted_flags, sheet_max_y.
    Outputs: 3-tuple of (tapped_plans dict keyed by comp.id, tapped_wires list, extra_flag_lines list).
    """
    tapped_plans: Dict[str, Dict[str, Any]] = {}
    tapped_wires: List[Tuple[int, int, int, int]] = []
    extra_flag_lines: List[str] = []
    claimed_local_pts: Set[Tuple[int, int]] = set()
    claimed_local_wires: List[Tuple[int, int, int, int]] = []
    cached_topo: Optional[ExtractedTopology] = None
    aux_x = 64
    aux_y = snap_to_grid(sheet_max_y + 64)

    for comp in schematic.components:
        if not is_tapped_inductor(comp) or comp.id not in comp_inst_names:
            continue
        sym = SYMBOL_LIBRARY[comp.type]
        inst = comp_inst_names[comp.id]
        l_base = inst if inst.upper().startswith("L") else f"L_{inst}"
        cx = snap_to_grid(comp.x)
        cy = snap_to_grid(comp.y)
        rot = (comp.rotation or "R0").upper()
        val = (comp.value or sym.default_value).strip()

        ordered_taps, tap_fracs, seg_ls, k_val = _resolve_tapped_ind_segments(comp, val)
        own_wps = comp_world_pins_map.get(comp.id, [])
        own_orig_pins = {(snap_to_grid(p["x"]), snap_to_grid(p["y"])) for p in own_wps}
        other_pts: Set[Tuple[int, int]] = set(claimed_local_pts)
        for other_id, wps in comp_world_pins_map.items():
            if other_id == comp.id:
                continue
            for p in wps:
                other_pts.add((snap_to_grid(p["x"]), snap_to_grid(p["y"])))
        for lpt in label_pts:
            if lpt not in own_orig_pins:
                other_pts.add(lpt)
        other_wires = list(base_wires) + list(claimed_local_wires)
        for wx1, wy1, wx2, wy2 in base_wires:
            if (wx1, wy1) not in own_orig_pins:
                other_pts.add((wx1, wy1))
            if (wx2, wy2) not in own_orig_pins:
                other_pts.add((wx2, wy2))

        cand_inds, cand_wires = _build_local_tapped_ind_plan(cx, cy, rot, ordered_taps)
        collides = _local_tapped_plan_collides(
            own_orig_pins, cand_inds, cand_wires, other_pts, other_wires
        )

        plan_max_y = cy + 128
        if not collides:
            sub_symbols: List[Tuple[int, int, str, str, float]] = []
            seg_names: List[str] = []
            tapped_wires.extend(cand_wires)
            claimed_local_wires.extend(cand_wires)
            for idx_s, ((pa, pb), seg_l) in enumerate(zip(cand_inds, seg_ls), start=1):
                ox, oy, srot = _ind_origin_and_rot_for_pins(pa[0], pa[1], pb[0], pb[1])
                sname = f"{l_base}_{idx_s}"
                sub_symbols.append((ox, oy, srot, sname, seg_l))
                seg_names.append(sname)
                claimed_local_pts.add(pa)
                claimed_local_pts.add(pb)
                plan_max_y = max(plan_max_y, pa[1] + 48, pb[1] + 48)
            for x1, y1, x2, y2 in cand_wires:
                claimed_local_pts.add((x1, y1))
                claimed_local_pts.add((x2, y2))
                plan_max_y = max(plan_max_y, y1 + 48, y2 + 48)
        else:
            if cached_topo is None:
                cached_topo = extract_topology(schematic)
            sub_symbols, seg_names, plan_max_y = _plan_tapped_inductor_aux_strip(
                comp,
                l_base,
                ordered_taps,
                seg_ls,
                own_wps,
                cached_topo,
                emitted_flags,
                extra_flag_lines,
                aux_x,
                aux_y,
                plan_max_y,
            )
            aux_x += 128

        if len(ordered_taps) == 1:
            comment_txt = f";TappedInd {inst} {val} (tap={int(round(tap_fracs[0] * 100))}%)"
        else:
            taps_pct = ",".join(f"{int(round(f * 100))}%" for f in tap_fracs)
            comment_txt = f";TappedInd {inst} {val} (taps={taps_pct})"

        tapped_plans[comp.id] = {
            "l_base": l_base,
            "sub_symbols": sub_symbols,
            "seg_names": seg_names,
            "k_val": k_val,
            "comment": comment_txt,
            "max_y": plan_max_y,
        }

    return tapped_plans, tapped_wires, extra_flag_lines


def _emit_varres_wiper_wires(schematic: SchematicModel, lines: List[str]) -> None:
    """Emit short LTspice `WIRE` bridges from each `varres` wiper pin to its resistor body midpoint.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic (SchematicModel) and lines (mutable list of `.asc` output lines).
    Outputs: None; appends rotated, grid-snapped `WIRE` lines in place.
    """
    for comp in schematic.components:
        if comp.type == "varres":
            cx = snap_to_grid(comp.x)
            cy = snap_to_grid(comp.y)
            rot = (comp.rotation or "R0").upper()
            wdx, wdy = transform_point(48, 48, rot)
            mdx, mdy = transform_point(16, 48, rot)
            wx, wy = snap_to_grid(cx + wdx), snap_to_grid(cy + wdy)
            mx, my = snap_to_grid(cx + mdx), snap_to_grid(cy + mdy)
            if (wx, wy) != (mx, my):
                lines.append(f"WIRE {wx} {wy} {mx} {my}")


# ---------------------------------------------------------------------------
# Per-Device-Family LTspice `.asc` Emitters + Dispatch Map
# ---------------------------------------------------------------------------

def _emit_asc_tapped_inductor(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit pre-planned coupled `SYMBOL ind` sub-inductors, coupling directive, and tap comment.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState with `tapped_plans[comp.id]`), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; mutates `state.lines`, `magnetic_groups`/`k_directives`, `extra_comments`, and `max_y`.
    """
    _ = (sym, inst, rot, val, model_name)
    plan = state.tapped_plans[comp.id]
    for ox, oy, srot, sname, seg_l in plan["sub_symbols"]:
        state.lines.append(f"SYMBOL ind {ox} {oy} {srot}")
        state.lines.append(f"SYMATTR InstName {sname}")
        state.lines.append(f"SYMATTR Value {format_si_value(seg_l)}")
    mag_gid = get_magnetic_group_id(comp)
    if mag_gid:
        state.magnetic_groups[mag_gid].append((comp, list(plan["seg_names"])))
    else:
        k_name = state.unique_k_name(plan["l_base"])
        state.k_directives.append(f"{k_name} {' '.join(plan['seg_names'])} {plan['k_val']:.4g}")
    state.extra_comments.append((cx, max(16, cy - 16), plan["comment"]))
    state.max_y = max(state.max_y, int(plan["max_y"]))


def _emit_asc_inductor(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a standard 2-pin `SYMBOL ind` placement and record magnetic group membership.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL`/`SYMATTR` lines to `state.lines` and updates `state.magnetic_groups` when grouped.
    """
    _ = model_name
    mag_gid = get_magnetic_group_id(comp)
    emitted_l = (inst if inst.upper().startswith("L") else f"L_{inst}") if mag_gid else inst
    state.lines.append(f"SYMBOL {sym.ltspice_symbol} {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {emitted_l}")
    state.lines.append(f"SYMATTR Value {val}")
    if mag_gid:
        state.magnetic_groups[mag_gid].append((comp, [emitted_l]))


def _emit_asc_transformer(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit paired LTspice primary/secondary inductors (`R0`/`M0`) and a mutual-coupling `K_` card.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val (transformer spec), model_name.
    Outputs: None; appends two `SYMBOL ind` blocks, a `K_` directive, and an optional winding/core comment.
    """
    _ = (sym, rot, model_name)
    lp, ls, k = parse_transformer_value(val)
    lp_name = f"L_{inst}_P"
    ls_name = f"L_{inst}_S"
    state.lines.append(f"SYMBOL ind {cx - 16} {cy} R0")
    state.lines.append(f"SYMATTR InstName {lp_name}")
    state.lines.append(f"SYMATTR Value {format_si_value(lp)}")
    state.lines.append(f"SYMBOL ind {cx + 80} {cy} M0")
    state.lines.append(f"SYMATTR InstName {ls_name}")
    state.lines.append(f"SYMATTR Value {format_si_value(ls)}")
    k_tx = state.unique_k_name(inst)
    state.k_directives.append(f"{k_tx} {lp_name} {ls_name} {k:.4g}")
    ann = comp.annotations or {}
    wc = ann.get("winding_count")
    core_t = ann.get("core_type")
    if wc or core_t:
        bits = []
        if wc:
            bits.append(f"{wc}-winding")
        if core_t:
            bits.append(f"{core_t} core")
        state.extra_comments.append((cx, max(16, cy - 16), f";Transformer {inst} ({', '.join(bits)})"))


def _emit_asc_antenna(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit an RF net `FLAG` at the antenna pin and an `;ANT` annotation comment.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends a `FLAG` line to `state.lines` and an annotation entry to `state.extra_comments`.
    """
    _ = (comp, sym, model_name)
    pins = get_world_pins("antenna", cx, cy, rot)
    rf_x = snap_to_grid(pins[0]["x"]) if pins else cx
    rf_y = snap_to_grid(pins[0]["y"]) if pins else cy
    state.lines.append(f"FLAG {rf_x} {rf_y} {inst}")
    state.extra_comments.append((cx, max(16, cy), f";ANT {inst} {val}"))


def _emit_asc_ext_port(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit an LTspice external port `FLAG` and bidirectional `IOPIN` marker at pin 1.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends deduplicated `FLAG` and `IOPIN ... BiDir` lines to `state.lines`.
    """
    _ = (sym, val, model_name)
    pins = get_world_pins("ext_port", cx, cy, rot)
    px = snap_to_grid(pins[0]["x"]) if pins else cx
    py = snap_to_grid(pins[0]["y"]) if pins else cy
    raw_pname = (
        (comp.annotations or {}).get("port_label")
        or comp.refdes
        or comp.value
        or inst
    )
    pname = re.sub(r"\s+", "_", str(raw_pname).strip()) or inst
    if (px, py, pname.upper()) not in state.emitted_flags:
        state.lines.append(f"FLAG {px} {py} {pname}")
        state.emitted_flags.add((px, py, pname.upper()))
    state.lines.append(f"IOPIN {px} {py} BiDir")


def _emit_asc_varres(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a `SYMBOL res` placement and wiper-percentage comment for a variable resistor.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp (optional `params["wiper"]`), sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL res` lines to `state.lines` and a `;VarRes` entry to `state.extra_comments`.
    """
    _ = (sym, model_name)
    try:
        wiper = float((comp.params or {}).get("wiper", 0.5))
    except (TypeError, ValueError):
        wiper = 0.5
    wiper = max(0.0, min(1.0, wiper))
    state.lines.append(f"SYMBOL res {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append(f"SYMATTR Value {val}")
    state.extra_comments.append(
        (cx, max(16, cy - 16), f";VarRes {inst} {val} (wiper={int(round(wiper * 100))}%)")
    )


def _emit_asc_crystal(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a stock 2-pin `xtal` symbol or custom 3-pin ceramic filter BLOCK symbol and subckt stub.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL`/`SYMATTR` lines, a crystal comment, and optional 3-pin `ic_subckts` entry.
    """
    _ = (sym, model_name)
    if is_3pin_crystal(comp) and comp.id in state.comp_id_to_sym:
        custom_sym = state.comp_id_to_sym[comp.id]
        state.lines.append(f"SYMBOL {custom_sym} {cx} {cy} {rot}")
        state.lines.append(f"SYMATTR InstName {inst}")
        state.lines.append(f"SYMATTR Value {val}")
        state.extra_comments.append((cx, max(16, cy - 16), f";Crystal3 {inst} {val}"))
        sub_lbl = _sanitize_ltspice_symbol_name(val or custom_sym)
        if sub_lbl not in state.ic_subckts:
            state.ic_subckts[sub_lbl] = ["P1", "P2", "GND"]
    else:
        state.lines.append(f"SYMBOL xtal {cx} {cy} {rot}")
        state.lines.append(f"SYMATTR InstName {inst}")
        state.lines.append(f"SYMATTR Value {val}")
        state.extra_comments.append((cx, max(16, cy - 16), f";Crystal {inst} {val}"))


def _emit_asc_varcap(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a `SYMBOL cap` placement and `;VarCap` comment for a variable or trimmer capacitor.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL cap` lines to `state.lines` and a `;VarCap` comment to `state.extra_comments`.
    """
    _ = (comp, sym, model_name)
    state.lines.append(f"SYMBOL cap {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append(f"SYMATTR Value {val}")
    state.extra_comments.append((cx, max(16, cy - 16), f";VarCap {inst} {val}"))


def _emit_asc_ic_or_custom_opamp(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a multi-pin IC or custom-pin op-amp BLOCK symbol, pin summary comment, and subckt pin list.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL`/`SYMATTR` lines, updates `extra_comments`, `ic_subckts`, and `max_y`.
    """
    _ = model_name
    ic_label = (comp.part_number or comp.model or val or sym.default_model or "IC").strip()
    custom_sym = state.comp_id_to_sym.get(comp.id)
    sym_ref = custom_sym if custom_sym else sym.ltspice_symbol
    state.lines.append(f"SYMBOL {sym_ref} {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append(f"SYMATTR Value {ic_label}")
    ann = comp.annotations or {}
    ic_pins = ann.get("ic_pins") or []
    ann_bits = [f"{k}={ann[k]}" for k in ("pin_count", "orig_refdes", "shared_legend") if ann.get(k) is not None]
    if comp.custom_pins:
        ordered_cp = sorted(
            comp.custom_pins,
            key=lambda p: (int(p.get("order", 9999)), str(p.get("name", ""))),
        )
        pin_nums = ",".join(str(p.get("name", "")) for p in ordered_cp)
        ann_bits.append(f"pins=[{pin_nums}]")
        subckt_pins = [f"P{p.get('name', idx + 1)}" for idx, p in enumerate(ordered_cp)]
    elif ic_pins:
        pin_nums = ",".join(str(p.get("pin", "")) for p in ic_pins)
        ann_bits.append(f"pins=[{pin_nums}]")
        subckt_pins = [f"P{p.get('pin', idx + 1)}" for idx, p in enumerate(ic_pins)]
    else:
        subckt_pins = ["IN1", "IN2", "OUT1", "OUT2"]
    ann_str = f" [{', '.join(ann_bits)}]" if ann_bits else ""
    tag_prefix = ";IC" if comp.type == "ic" else ";OpAmp"
    state.extra_comments.append((cx, max(16, cy - 16), f"{tag_prefix} {inst} {ic_label}{ann_str}"))
    if ic_label not in state.ic_subckts:
        state.ic_subckts[ic_label] = subckt_pins
    if comp.custom_bbox and len(comp.custom_bbox) == 4:
        state.max_y = max(state.max_y, cy + max(abs(int(comp.custom_bbox[1])), abs(int(comp.custom_bbox[3]))) + 48)


def _emit_asc_opamp_family(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a custom-pin triangular op-amp BLOCK or standard LTspice `opamp`/`opamp2` placement.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; delegates custom-pin op-amps or emits stock `SYMBOL` lines and sets `state.needs_opamp_lib = True`.
    """
    if comp.id in state.comp_id_to_sym:
        _emit_asc_ic_or_custom_opamp(state, comp, sym, inst, cx, cy, rot, val, model_name)
        return
    state.lines.append(f"SYMBOL {sym.ltspice_symbol} {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append("SYMATTR Value opamp" if comp.type == "opamp" else f"SYMATTR Value {model_name}")
    ann = comp.annotations or {}
    ic_pins = ann.get("ic_pins") or []
    if len(ic_pins) >= 4:
        pin_nums = ",".join(str(p.get("pin", "")) for p in ic_pins)
        state.extra_comments.append((cx, max(16, cy - 16), f";OpAmp {inst} {model_name} pins=[{pin_nums}]"))
    state.needs_opamp_lib = True


def _emit_asc_semiconductor(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit a semiconductor `SYMBOL` placement, register its model, and bridge any inline custom pins.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends `SYMBOL`/`SYMATTR` lines, optional orthogonal bridge `WIRE`s, and records `model_name`.
    """
    _ = val
    state.lines.append(f"SYMBOL {sym.ltspice_symbol} {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append(f"SYMATTR Value {model_name}")
    if model_name not in state.used_models:
        state.used_models.append(model_name)
    if comp.custom_pins and comp.type in ("npn", "pnp", "njf", "pjf"):
        stock_by_name = {
            p.name: (cx + transform_point(p.dx, p.dy, rot)[0], cy + transform_point(p.dx, p.dy, rot)[1])
            for p in sym.pins
        }
        for cp in comp.custom_pins:
            pname = str(cp.get("name", ""))
            spt = stock_by_name.get(pname)
            if spt is None:
                continue
            cdx, cdy = transform_point(int(cp.get("dx", 0)), int(cp.get("dy", 0)), rot)
            cpt = (cx + cdx, cy + cdy)
            if spt != cpt:
                if spt[0] == cpt[0] or spt[1] == cpt[1]:
                    state.lines.append(f"WIRE {spt[0]} {spt[1]} {cpt[0]} {cpt[1]}")
                else:
                    state.lines.append(f"WIRE {spt[0]} {spt[1]} {spt[0]} {cpt[1]}")
                    state.lines.append(f"WIRE {spt[0]} {cpt[1]} {cpt[0]} {cpt[1]}")


def _emit_asc_passive_or_source(
    state: _AscExportState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    cx: int,
    cy: int,
    rot: str,
    val: str,
    model_name: str,
) -> None:
    """Emit standard LTspice `SYMBOL`, `InstName`, and `Value` cards for passives and sources.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), comp, sym, inst, cx, cy, rot, val, model_name.
    Outputs: None; appends 3 lines (`SYMBOL`, `SYMATTR InstName`, `SYMATTR Value`) to `state.lines`.
    """
    _ = (comp, model_name)
    state.lines.append(f"SYMBOL {sym.ltspice_symbol} {cx} {cy} {rot}")
    state.lines.append(f"SYMATTR InstName {inst}")
    state.lines.append(f"SYMATTR Value {val}")


_ASC_DEVICE_EMITTERS: Dict[str, _AscEmitter] = {
    "ind": _emit_asc_inductor,
    "transformer": _emit_asc_transformer,
    "antenna": _emit_asc_antenna,
    "ext_port": _emit_asc_ext_port,
    "varres": _emit_asc_varres,
    "crystal": _emit_asc_crystal,
    "varcap": _emit_asc_varcap,
    "ic": _emit_asc_ic_or_custom_opamp,
    "opamp": _emit_asc_opamp_family,
    "opamp2": _emit_asc_opamp_family,
    "npn": _emit_asc_semiconductor,
    "pnp": _emit_asc_semiconductor,
    "njf": _emit_asc_semiconductor,
    "pjf": _emit_asc_semiconductor,
    "nmos": _emit_asc_semiconductor,
    "pmos": _emit_asc_semiconductor,
    "nmos_dg": _emit_asc_semiconductor,
    "diode": _emit_asc_semiconductor,
    "zener": _emit_asc_semiconductor,
    "res": _emit_asc_passive_or_source,
    "cap": _emit_asc_passive_or_source,
    "polcap": _emit_asc_passive_or_source,
    "voltage": _emit_asc_passive_or_source,
    "current": _emit_asc_passive_or_source,
}


def _emit_asc_magnetic_groups(state: _AscExportState) -> None:
    """Emit one unified `K_` directive and comment per multi-winding coupled magnetic group.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState) holding `magnetic_groups` entries.
    Outputs: None; appends `K_` strings to `state.k_directives` and `;MagneticGroup` annotations to `state.extra_comments`.
    """
    for gid, entries in state.magnetic_groups.items():
        all_inductors = [lname for _, names in entries for lname in names]
        if len(all_inductors) < 2:
            continue
        grp_comps = [c for c, _ in entries]
        k_grp = get_magnetic_group_coupling_k(grp_comps)
        core_t = get_magnetic_group_core_type(grp_comps)
        k_name = state.unique_k_name(gid)
        state.k_directives.append(f"{k_name} {' '.join(all_inductors)} {k_grp:.4g}")
        first_c = grp_comps[0]
        state.extra_comments.append(
            (
                snap_to_grid(first_c.x),
                max(16, snap_to_grid(first_c.y) - 32),
                f";MagneticGroup {gid} ({core_t} core, {len(grp_comps)} windings)",
            )
        )


def _emit_asc_notes_and_directives(
    state: _AscExportState,
    schematic: SchematicModel,
    height: int,
    sim_directive: Optional[str],
    include_models: bool,
) -> None:
    """Emit sheet title, comments, notes, `K_` cards, IC subcircuits, analysis directive, and `.model` cards.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: state (_AscExportState), schematic (SchematicModel), height (sheet int), sim_directive (optional str), include_models (bool).
    Outputs: None; appends LTspice `TEXT` comment (`;`) and SPICE directive (`!`) lines to `state.lines`.
    """
    directive_x = 32
    directive_y = max(state.max_y + 32, height - 160)

    safe_title = schematic.title.replace("\n", " ").strip()
    state.lines.append(f"TEXT {directive_x} 16 Left 2 ;{safe_title} (RetroSchem GIF->LTspice)")

    for cx_c, cy_c, c_txt in state.extra_comments:
        state.lines.append(f"TEXT {snap_to_grid(cx_c)} {snap_to_grid(cy_c)} Left 2 {c_txt}")

    for note in schematic.notes:
        prefix = "!" if note.is_spice else ";"
        txt = note.text.replace("\n", "\\n")
        state.lines.append(f"TEXT {snap_to_grid(note.x)} {snap_to_grid(note.y)} Left 2 {prefix}{txt}")

    for kd in state.k_directives:
        state.lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{kd}")
        directive_y += 24

    for ic_name, pin_names in state.ic_subckts.items():
        safe_ic = re.sub(r"\s+", "_", ic_name)
        pin_hdr = " ".join(pin_names)
        r_lines = "\\n".join(f"R{idx + 1} {pn} 0 100k" for idx, pn in enumerate(pin_names))
        state.lines.append(
            f"TEXT {directive_x} {directive_y} Left 2 "
            f"!.subckt {safe_ic} {pin_hdr}\\n{r_lines}\\n.ends {safe_ic}"
        )
        directive_y += 24

    if sim_directive:
        state.lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{sim_directive.strip()}")
        directive_y += 24
    else:
        state.lines.append(f"TEXT {directive_x} {directive_y} Left 2 !.op")
        directive_y += 24

    if state.needs_opamp_lib:
        state.lines.append(f"TEXT {directive_x} {directive_y} Left 2 !.lib opamp.sub")
        directive_y += 24

    if include_models:
        for m in state.used_models:
            card = lookup_part_spice_model(m, generic_fallback=True)
            if card and (card.startswith(".model") or card.startswith(".subckt")):
                safe_card = card.replace("\n", "\\n")
                state.lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{safe_card}")
                directive_y += 24


def export_ltspice_asc(
    schematic: SchematicModel,
    sim_directive: Optional[str] = None,
    include_models: bool = True,
) -> str:
    """Export a SchematicModel into an authentic, LTspice-compatible `.asc` schematic string.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: schematic (SchematicModel), optional sim_directive string (defaults to `.op`), include_models flag (default True).
    Outputs: Newline-terminated LTspice Version 4 `.asc` document with wires, flags, symbols, coupling cards, and models.
    """
    width = max(880, snap_to_grid(schematic.sheet_width))
    height = max(680, snap_to_grid(schematic.sheet_height))
    comp_id_to_sym, _ = _resolve_custom_symbol_specs(schematic)

    used_upper: Set[str] = set()
    comp_inst_names: Dict[str, str] = {}
    for comp in schematic.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            continue
        comp_inst_names[comp.id] = _spice_inst_name(comp, used_upper, sym)

    base_wires = _split_wires_at_junctions(schematic.wires, schematic.junctions)
    (
        emitted_flags,
        base_flag_lines,
        label_pts,
        comp_world_pins_map,
        sheet_max_y,
    ) = _collect_base_flags_and_bounds(schematic, base_wires)
    tapped_plans, tapped_wires, extra_flag_lines = _plan_all_tapped_inductors(
        schematic,
        comp_inst_names,
        base_wires,
        label_pts,
        comp_world_pins_map,
        emitted_flags,
        sheet_max_y,
    )

    lines: List[str] = [
        "Version 4",
        f"SHEET 1 {width} {height}",
    ]
    for x1, y1, x2, y2 in base_wires:
        lines.append(f"WIRE {x1} {y1} {x2} {y2}")
    _emit_varres_wiper_wires(schematic, lines)
    for x1, y1, x2, y2 in tapped_wires:
        lines.append(f"WIRE {x1} {y1} {x2} {y2}")
    lines.extend(base_flag_lines)
    lines.extend(extra_flag_lines)

    state = _AscExportState(
        lines=lines,
        comp_id_to_sym=comp_id_to_sym,
        tapped_plans=tapped_plans,
        emitted_flags=emitted_flags,
    )

    for comp in schematic.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym or comp.id not in comp_inst_names:
            continue
        inst = comp_inst_names[comp.id]
        cx = snap_to_grid(comp.x)
        cy = snap_to_grid(comp.y)
        rot = (comp.rotation or "R0").upper()
        val = (comp.value or sym.default_value).strip()
        model_name = (comp.model or comp.part_number or val or sym.default_model or "").strip()
        state.max_y = max(state.max_y, cy + 128)

        if is_tapped_inductor(comp) and comp.id in state.tapped_plans:
            emitter = _emit_asc_tapped_inductor
        else:
            emitter = _ASC_DEVICE_EMITTERS.get(comp.type, _emit_asc_passive_or_source)
        emitter(state, comp, sym, inst, cx, cy, rot, val, model_name)

    _emit_asc_magnetic_groups(state)
    _emit_asc_notes_and_directives(state, schematic, height, sim_directive, include_models)
    return "\n".join(state.lines) + "\n"


# Reverse lookup from LTspice symbol string -> internal comp_type
_LTSPICE_SYM_TO_TYPE: Dict[str, str] = {
    "res": "res",
    "cap": "cap",
    "xtal": "crystal",
    "crystal": "crystal",
    "polcap": "polcap",
    "ind": "ind",
    "ind2": "ind",
    "diode": "diode",
    "zener": "zener",
    "schottky": "diode",
    "npn": "npn",
    "npn2": "npn",
    "pnp": "pnp",
    "pnp2": "pnp",
    "njf": "njf",
    "pjf": "pjf",
    "nmos": "nmos",
    "pmos": "pmos",
    "nmos_dg": "nmos_dg",
    "voltage": "voltage",
    "current": "current",
    "opamp": "opamp",
    "opamps\\opamp": "opamp",
    "opamp2": "opamp2",
    "opamps\\opamp2": "opamp2",
    "opamps\\universalopamp2": "opamp2",
    "universalopamp2": "opamp2",
}


def import_ltspice_asc(asc_text: str, title: str = "Imported LTspice Schematic") -> SchematicModel:
    """Parse an LTspice `.asc` schematic text file back into a SchematicModel with reconstructed junctions.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (LTspice .asc/.asy Export & Import).
    Inputs: asc_text (raw `.asc` file contents) and title (default "Imported LTspice Schematic").
    Outputs: SchematicModel populated with sheet bounds, components, wires, 3+-way junctions, labels, and notes.
    """
    width, height = 880, 680
    wires: List[WireModel] = []
    labels: List[NetLabelModel] = []
    components: List[ComponentModel] = []
    notes: List[TextNoteModel] = []

    current_comp: Optional[ComponentModel] = None
    wire_idx = 1
    label_idx = 1
    comp_idx = 1
    note_idx = 1

    for raw_line in asc_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("SHEET "):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    width = int(parts[2])
                    height = int(parts[3])
                except ValueError:
                    pass
            continue

        if line.startswith("WIRE "):
            parts = line.split()
            if len(parts) >= 5:
                wires.append(
                    WireModel(
                        id=f"w{wire_idx}",
                        x1=int(parts[1]),
                        y1=int(parts[2]),
                        x2=int(parts[3]),
                        y2=int(parts[4]),
                    )
                )
                wire_idx += 1
            current_comp = None
            continue

        if line.startswith("FLAG "):
            parts = line.split(maxsplit=3)
            if len(parts) >= 4:
                labels.append(
                    NetLabelModel(
                        id=f"lbl{label_idx}",
                        x=int(parts[1]),
                        y=int(parts[2]),
                        name=parts[3].strip(),
                    )
                )
                label_idx += 1
            current_comp = None
            continue

        if line.startswith("IOPIN "):
            parts = line.split()
            if len(parts) >= 4:
                ix, iy = int(parts[1]), int(parts[2])
                iopin_dir = parts[3].strip()
                port_name = ""
                for li in range(len(labels) - 1, -1, -1):
                    if labels[li].x == ix and labels[li].y == iy:
                        port_name = labels[li].name
                        if port_name != "0":
                            labels.pop(li)
                        break
                components.append(
                    ComponentModel(
                        id=f"c{comp_idx}",
                        refdes=port_name,
                        type="ext_port",
                        value=port_name,
                        model=None,
                        x=ix,
                        y=iy,
                        rotation="R0",
                        confidence=1.0,
                        annotations={
                            "port_label": port_name,
                            "iopin_dir": iopin_dir,
                            "refdes_source": "ocr" if port_name else "none",
                        },
                    )
                )
                comp_idx += 1
            current_comp = None
            continue

        if line.startswith("SYMBOL "):
            parts = line.split()
            if len(parts) >= 5:
                raw_sym = parts[1].lower()
                comp_type = _LTSPICE_SYM_TO_TYPE.get(raw_sym)
                if not comp_type:
                    # Try suffix after backslash (e.g. Opamps\LT1001 -> opamp2);
                    # unknown custom BLOCK symbols (e.g. HA1137, TA7136P) import as `ic`.
                    tail = raw_sym.split("\\")[-1]
                    comp_type = _LTSPICE_SYM_TO_TYPE.get(tail, "opamp2" if "opamp" in raw_sym else "ic")
                sym_def = SYMBOL_LIBRARY[comp_type]
                current_comp = ComponentModel(
                    id=f"c{comp_idx}",
                    refdes=f"{sym_def.prefix}{comp_idx}",
                    type=comp_type,
                    value=sym_def.default_value,
                    model=sym_def.default_model,
                    x=int(parts[2]),
                    y=int(parts[3]),
                    rotation=parts[4].upper(),
                    confidence=1.0,
                )
                components.append(current_comp)
                comp_idx += 1
            continue

        if line.startswith("SYMATTR ") and current_comp is not None:
            m = re.match(r"^SYMATTR\s+(\S+)\s+(.*)$", line)
            if m:
                attr_key, attr_val = m.group(1), m.group(2).strip()
                if attr_key == "InstName":
                    current_comp.refdes = attr_val
                    up_inst = attr_val.upper()
                    if current_comp.type == "opamp2" and up_inst.startswith("IC"):
                        current_comp.type = "ic"
                    elif current_comp.type == "res" and up_inst.startswith(("VR", "RV")):
                        current_comp.type = "varres"
                    elif current_comp.type == "cap" and up_inst.startswith(("VC", "TC")):
                        current_comp.type = "varcap"
                elif attr_key == "Value":
                    current_comp.value = attr_val
                    if current_comp.type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "diode", "zener", "opamp", "opamp2", "ic"):
                        if attr_val in VINTAGE_MODELS:
                            current_comp.model = attr_val
                        if current_comp.type == "ic":
                            current_comp.part_number = attr_val
            continue

        if line.startswith("TEXT "):
            m = re.match(r"^TEXT\s+(-?\d+)\s+(-?\d+)\s+\S+\s+\S+\s+([!;])(.*)$", line)
            if m:
                tx, ty, kind, body = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
                notes.append(
                    TextNoteModel(
                        id=f"n{note_idx}",
                        x=tx,
                        y=ty,
                        text=body.replace("\\n", "\n"),
                        is_spice=(kind == "!"),
                    )
                )
                note_idx += 1
            current_comp = None

    # Reconstruct junction dots where 3+ wire endpoints meet
    endpoint_counts: Dict[Tuple[int, int], int] = {}
    for w in wires:
        for pt in ((w.x1, w.y1), (w.x2, w.y2)):
            endpoint_counts[pt] = endpoint_counts.get(pt, 0) + 1
    junctions = [JunctionModel(x=pt[0], y=pt[1]) for pt, cnt in endpoint_counts.items() if cnt >= 3]

    return SchematicModel(
        title=title,
        sheet_width=width,
        sheet_height=height,
        components=components,
        wires=wires,
        junctions=junctions,
        labels=labels,
        notes=notes,
    )
