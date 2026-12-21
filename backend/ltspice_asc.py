"""
Authentic LTspice IV / XVII / 24 (.asc) Schematic Exporter and Importer.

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
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from .netlist import point_on_segment
from .vintage_library import (
    GRID_SIZE,
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    SymbolDef,
    format_si_value,
    get_component_world_pins,
    get_tapped_ind_tap_fraction,
    get_world_pins,
    is_3pin_crystal,
    is_tapped_inductor,
    parse_spice_value,
    parse_transformer_value,
    snap_to_grid,
    split_tapped_inductance,
    transform_point,
)


def _point_on_seg_coords(px: int, py: int, x1: int, y1: int, x2: int, y2: int, tol: int = 2) -> bool:
    """Fast scalar check matching `point_on_segment` without Pydantic model instantiation."""
    if px < (x1 if x1 < x2 else x2) - tol or px > (x2 if x2 > x1 else x1) + tol:
        return False
    if py < (y1 if y1 < y2 else y2) - tol or py > (y2 if y2 > y1 else y1) + tol:
        return False
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return (px - x1) * (px - x1) + (py - y1) * (py - y1) <= tol * tol
    cross = abs((px - x1) * dy - (py - y1) * dx)
    return cross * cross <= (tol * tol) * seg_len_sq


def _split_wires_at_junctions(
    wires: List[WireModel], junctions: List[JunctionModel]
) -> List[Tuple[int, int, int, int]]:
    """
    In LTspice .asc, two crossing wires ONLY connect if split at the intersection.
    Split any wire passing strictly through an explicit junction dot.
    Uses O(W + J) coordinate-bucket indexing so 10,000-wire sheets export in <10ms.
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
                    if _point_on_seg_coords(jx, jy, x1, y1, x2, y2, tol=tol):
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
    """Return a clean filesystem- and LTspice-safe `.asy` symbol stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return cleaned[:48] or "IC"


def _resolve_custom_symbol_specs(
    schematic: SchematicModel,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]:
    """
    Assign deterministic, collision-free LTspice `.asy` symbol names to every
    component carrying `custom_pins`. Components with identical part name AND
    identical pin/bbox geometry share one `.asy` symbol; instances with distinct
    pinouts (e.g. mirrored dual op-amp packages) receive distinct suffixed names.
    """
    comp_id_to_sym: Dict[str, str] = {}
    sym_specs: Dict[str, Dict[str, Any]] = {}
    sym_sigs: Dict[str, Tuple[Any, ...]] = {}

    for comp in schematic.components:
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
    """
    Generate authentic LTspice `Version 4` / `SymbolType BLOCK` `.asy` symbol files
    for every multi-pin IC (rectangular DIP/SIP) and multi-pin triangular op-amp
    carrying `custom_pins`.

    Returns `{ "<symbol_name>.asy": asy_content }` whose `PIN dx dy` coordinates
    match the corresponding `SYMBOL <symbol_name> <cx> <cy> <rot>` placements in
    `export_ltspice_asc(schematic)` bit-for-bit.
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


def _spice_inst_name(comp: ComponentModel, used_upper: Set[str], sym: SymbolDef) -> str:
    """
    Derive a valid, unique LTspice `InstName` without mutating `comp.refdes`.
    Uses `comp.refdes` verbatim when present and unique; uses `f"{sym.prefix}_{comp.id}"`
    when `comp.refdes` is empty `""`, and appends `_{k}` for multi-board duplicates.
    """
    raw = (comp.refdes or "").strip()
    if raw:
        base = re.sub(r"\s+", "_", raw)
    else:
        safe_id = re.sub(r"[^A-Za-z0-9_]+", "_", (comp.id or "1").strip()).strip("_") or "1"
        base = f"{sym.prefix}_{safe_id}"
    cand = base
    k = 2
    while cand.upper() in used_upper:
        cand = f"{base}_{k}"
        k += 1
    used_upper.add(cand.upper())
    return cand


def _ind_origin_and_rot_for_pins(
    ax: int, ay: int, bx: int, by: int
) -> Tuple[int, int, str]:
    """
    Compute exact LTspice `SYMBOL ind` origin `(ox, oy)` and rotation (`R0`/`R90`/`R180`/`R270`)
    so Pin 1 lands on `(ax, ay)` and Pin 2 lands on `(bx, by)` (axis-aligned, 80 units apart).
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
    cx: int, cy: int, rot: str
) -> Dict[str, Tuple[int, int]]:
    """
    Map local R0 tapped-inductor anchor points through `rot` onto the 16-unit LTspice grid:
      W1=(16,16), W2=(16,96), WT=(48,48), M1=(96,16), M2=(96,96), MT=(96,48).
    """
    pts: Dict[str, Tuple[int, int]] = {}
    for key, (lx, ly) in (
        ("W1", (16, 16)),
        ("W2", (16, 96)),
        ("WT", (48, 48)),
        ("M1", (96, 16)),
        ("M2", (96, 96)),
        ("MT", (96, 48)),
    ):
        tx, ty = transform_point(lx, ly, rot)
        pts[key] = (snap_to_grid(cx + tx), snap_to_grid(cy + ty))
    return pts


def export_ltspice_asc(
    schematic: SchematicModel,
    sim_directive: Optional[str] = None,
    include_models: bool = True,
) -> str:
    """Export a SchematicModel to an authentic, LTspice-ready .asc file string."""
    width = max(880, snap_to_grid(schematic.sheet_width))
    height = max(680, snap_to_grid(schematic.sheet_height))
    comp_id_to_sym, sym_specs = _resolve_custom_symbol_specs(schematic)

    lines: List[str] = [
        "Version 4",
        f"SHEET 1 {width} {height}",
    ]

    # 1. Wires (split cleanly at explicit junctions) + clean varres wiper tap wires
    for x1, y1, x2, y2 in _split_wires_at_junctions(schematic.wires, schematic.junctions):
        lines.append(f"WIRE {x1} {y1} {x2} {y2}")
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
        elif is_tapped_inductor(comp):
            # Wire the shared middle-tap node between coupled half-inductors L<ref>_1, L<ref>_2 and pin TAP
            cx = snap_to_grid(comp.x)
            cy = snap_to_grid(comp.y)
            rot = (comp.rotation or "R0").upper()
            g = _tapped_ind_ltspice_geometry(cx, cy, rot)
            lines.append(f"WIRE {g['M1'][0]} {g['M1'][1]} {g['MT'][0]} {g['MT'][1]}")
            lines.append(f"WIRE {g['MT'][0]} {g['MT'][1]} {g['M2'][0]} {g['M2'][1]}")
            lines.append(f"WIRE {g['WT'][0]} {g['WT'][1]} {g['MT'][0]} {g['MT'][1]}")

    # 2. Flags (Ground "0" and named net labels)
    emitted_flags: Set[Tuple[int, int, str]] = set()
    for lbl in schematic.labels:
        lx = snap_to_grid(lbl.x)
        ly = snap_to_grid(lbl.y)
        name = "0" if lbl.name.strip().upper() in {"0", "GND", "AGND", "EARTH"} else lbl.name.strip()
        emitted_flags.add((lx, ly, name.upper()))
        lines.append(f"FLAG {lx} {ly} {name}")

    # 3. Symbols
    used_upper: Set[str] = set()
    used_models: List[str] = []
    k_directives: List[str] = []
    extra_comments: List[Tuple[int, int, str]] = []
    ic_subckts: Dict[str, List[str]] = {}
    needs_opamp_lib = False
    max_y = 64

    for comp in schematic.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            continue
        inst = _spice_inst_name(comp, used_upper, sym)
        cx = snap_to_grid(comp.x)
        cy = snap_to_grid(comp.y)
        rot = (comp.rotation or "R0").upper()
        val = (comp.value or sym.default_value).strip()
        model_name = (comp.model or comp.part_number or val or sym.default_model or "").strip()
        max_y = max(max_y, cy + 128)

        if is_tapped_inductor(comp):
            # Export tapped coil as 2 series-aiding coupled LTspice `SYMBOL ind` halves sharing the TAP node
            l_base = inst if inst.upper().startswith("L") else f"L_{inst}"
            l1_name = f"{l_base}_1"
            l2_name = f"{l_base}_2"
            l_tot = parse_spice_value(val)
            l_tot = max(1e-12, l_tot if (l_tot is not None and l_tot > 0) else 10e-3)
            tap_f = get_tapped_ind_tap_fraction(comp)
            l1_val, l2_val, k_val = split_tapped_inductance(l_tot, tap_f, k=0.99)
            g = _tapped_ind_ltspice_geometry(cx, cy, rot)
            o1x, o1y, r1 = _ind_origin_and_rot_for_pins(g["W1"][0], g["W1"][1], g["M1"][0], g["M1"][1])
            o2x, o2y, r2 = _ind_origin_and_rot_for_pins(g["M2"][0], g["M2"][1], g["W2"][0], g["W2"][1])
            lines.append(f"SYMBOL ind {o1x} {o1y} {r1}")
            lines.append(f"SYMATTR InstName {l1_name}")
            lines.append(f"SYMATTR Value {format_si_value(l1_val)}")
            lines.append(f"SYMBOL ind {o2x} {o2y} {r2}")
            lines.append(f"SYMATTR InstName {l2_name}")
            lines.append(f"SYMATTR Value {format_si_value(l2_val)}")
            k_directives.append(f"K_{l_base} {l1_name} {l2_name} {k_val:.4g}")
            extra_comments.append(
                (cx, max(16, cy - 16), f";TappedInd {inst} {val} (tap={int(round(tap_f * 100))}%)")
            )
            max_y = max(max_y, g["M1"][1] + 48, g["M2"][1] + 48)
            continue

        if comp.type == "transformer":
            # Emit two coupled LTspice inductors aligned to exact P1/P2 and S1/S2 pins
            lp, ls, k = parse_transformer_value(val)
            lp_name = f"L_{inst}_P"
            ls_name = f"L_{inst}_S"
            lines.append(f"SYMBOL ind {cx - 16} {cy} R0")
            lines.append(f"SYMATTR InstName {lp_name}")
            lines.append(f"SYMATTR Value {format_si_value(lp)}")
            lines.append(f"SYMBOL ind {cx + 80} {cy} M0")
            lines.append(f"SYMATTR InstName {ls_name}")
            lines.append(f"SYMATTR Value {format_si_value(ls)}")
            k_directives.append(f"K_{inst} {lp_name} {ls_name} {k:.4g}")
            ann = comp.annotations or {}
            wc = ann.get("winding_count")
            core_t = ann.get("core_type")
            if wc or core_t:
                bits = []
                if wc:
                    bits.append(f"{wc}-winding")
                if core_t:
                    bits.append(f"{core_t} core")
                extra_comments.append((cx, max(16, cy - 16), f";Transformer {inst} ({', '.join(bits)})"))
            continue

        if comp.type == "antenna":
            # Emit RF FLAG at the antenna mast pin + TEXT annotation
            pins = get_world_pins("antenna", cx, cy, rot)
            rf_x = snap_to_grid(pins[0]["x"]) if pins else cx
            rf_y = snap_to_grid(pins[0]["y"]) if pins else cy
            lines.append(f"FLAG {rf_x} {rf_y} {inst}")
            extra_comments.append((cx, max(16, cy), f";ANT {inst} {val}"))
            continue

        if comp.type == "ext_port":
            # Emit authentic LTspice external port FLAG + BiDir IOPIN right at pin 1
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
            if (px, py, pname.upper()) not in emitted_flags:
                lines.append(f"FLAG {px} {py} {pname}")
                emitted_flags.add((px, py, pname.upper()))
            lines.append(f"IOPIN {px} {py} BiDir")
            continue

        if comp.type == "varres":
            try:
                wiper = float((comp.params or {}).get("wiper", 0.5))
            except (TypeError, ValueError):
                wiper = 0.5
            wiper = max(0.0, min(1.0, wiper))
            lines.append(f"SYMBOL res {cx} {cy} {rot}")
            lines.append(f"SYMATTR InstName {inst}")
            lines.append(f"SYMATTR Value {val}")
            extra_comments.append(
                (cx, max(16, cy - 16), f";VarRes {inst} {val} (wiper={int(round(wiper * 100))}%)")
            )
            continue

        if comp.type == "crystal":
            if is_3pin_crystal(comp) and comp.id in comp_id_to_sym:
                custom_sym = comp_id_to_sym[comp.id]
                lines.append(f"SYMBOL {custom_sym} {cx} {cy} {rot}")
                lines.append(f"SYMATTR InstName {inst}")
                lines.append(f"SYMATTR Value {val}")
                extra_comments.append((cx, max(16, cy - 16), f";Crystal3 {inst} {val}"))
                sub_lbl = _sanitize_ltspice_symbol_name(val or custom_sym)
                if sub_lbl not in ic_subckts:
                    ic_subckts[sub_lbl] = ["P1", "P2", "GND"]
            else:
                lines.append(f"SYMBOL xtal {cx} {cy} {rot}")
                lines.append(f"SYMATTR InstName {inst}")
                lines.append(f"SYMATTR Value {val}")
                extra_comments.append((cx, max(16, cy - 16), f";Crystal {inst} {val}"))
            continue

        if comp.type == "varcap":
            lines.append(f"SYMBOL cap {cx} {cy} {rot}")
            lines.append(f"SYMATTR InstName {inst}")
            lines.append(f"SYMATTR Value {val}")
            extra_comments.append((cx, max(16, cy - 16), f";VarCap {inst} {val}"))
            continue

        if comp.type == "ic" or (comp.id in comp_id_to_sym and comp.type in ("opamp", "opamp2")):
            ic_label = (comp.part_number or comp.model or val or sym.default_model or "IC").strip()
            custom_sym = comp_id_to_sym.get(comp.id)
            sym_ref = custom_sym if custom_sym else sym.ltspice_symbol
            lines.append(f"SYMBOL {sym_ref} {cx} {cy} {rot}")
            lines.append(f"SYMATTR InstName {inst}")
            lines.append(f"SYMATTR Value {ic_label}")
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
            extra_comments.append((cx, max(16, cy - 16), f"{tag_prefix} {inst} {ic_label}{ann_str}"))
            if ic_label not in ic_subckts:
                ic_subckts[ic_label] = subckt_pins
            if comp.custom_bbox and len(comp.custom_bbox) == 4:
                max_y = max(max_y, cy + max(abs(int(comp.custom_bbox[1])), abs(int(comp.custom_bbox[3]))) + 48)
            continue

        lines.append(f"SYMBOL {sym.ltspice_symbol} {cx} {cy} {rot}")
        lines.append(f"SYMATTR InstName {inst}")

        if comp.type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener"):
            lines.append(f"SYMATTR Value {model_name}")
            if model_name not in used_models:
                used_models.append(model_name)
            # If an inline-collector/emitter BJT/JFET uses `custom_pins`, emit short orthogonal
            # bridge wires from the native LTspice symbol pin to the custom pin coordinate so
            # every schematic wire connects seamlessly in LTspice without a custom .asy block!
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
                            lines.append(f"WIRE {spt[0]} {spt[1]} {cpt[0]} {cpt[1]}")
                        else:
                            lines.append(f"WIRE {spt[0]} {spt[1]} {spt[0]} {cpt[1]}")
                            lines.append(f"WIRE {spt[0]} {cpt[1]} {cpt[0]} {cpt[1]}")
        elif comp.type == "opamp":
            lines.append("SYMATTR Value opamp")
            ann = comp.annotations or {}
            ic_pins = ann.get("ic_pins") or []
            if len(ic_pins) >= 4:
                pin_nums = ",".join(str(p.get("pin", "")) for p in ic_pins)
                extra_comments.append((cx, max(16, cy - 16), f";OpAmp {inst} {model_name} pins=[{pin_nums}]"))
            needs_opamp_lib = True
        elif comp.type == "opamp2":
            lines.append(f"SYMATTR Value {model_name}")
            ann = comp.annotations or {}
            ic_pins = ann.get("ic_pins") or []
            if len(ic_pins) >= 4:
                pin_nums = ",".join(str(p.get("pin", "")) for p in ic_pins)
                extra_comments.append((cx, max(16, cy - 16), f";OpAmp {inst} {model_name} pins=[{pin_nums}]"))
            needs_opamp_lib = True
        else:
            lines.append(f"SYMATTR Value {val}")

    # 4. Notes & SPICE Directives
    directive_x = 32
    directive_y = max(max_y + 32, height - 160)

    # Title comment
    safe_title = schematic.title.replace("\n", " ").strip()
    lines.append(f"TEXT {directive_x} 16 Left 2 ;{safe_title} (RetroSchem GIF->LTspice)")

    for cx_c, cy_c, c_txt in extra_comments:
        lines.append(f"TEXT {snap_to_grid(cx_c)} {snap_to_grid(cy_c)} Left 2 {c_txt}")

    for note in schematic.notes:
        prefix = "!" if note.is_spice else ";"
        txt = note.text.replace("\n", "\\n")
        lines.append(f"TEXT {snap_to_grid(note.x)} {snap_to_grid(note.y)} Left 2 {prefix}{txt}")

    for kd in k_directives:
        lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{kd}")
        directive_y += 24

    for ic_name, pin_names in ic_subckts.items():
        safe_ic = re.sub(r"\s+", "_", ic_name)
        pin_hdr = " ".join(pin_names)
        r_lines = "\\n".join(f"R{idx + 1} {pn} 0 100k" for idx, pn in enumerate(pin_names))
        lines.append(
            f"TEXT {directive_x} {directive_y} Left 2 "
            f"!.subckt {safe_ic} {pin_hdr}\\n{r_lines}\\n.ends {safe_ic}"
        )
        directive_y += 24

    if sim_directive:
        lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{sim_directive.strip()}")
        directive_y += 24
    else:
        lines.append(f"TEXT {directive_x} {directive_y} Left 2 !.op")
        directive_y += 24

    if needs_opamp_lib:
        lines.append(f"TEXT {directive_x} {directive_y} Left 2 !.lib opamp.sub")
        directive_y += 24

    if include_models:
        for m in used_models:
            info = VINTAGE_MODELS.get(m)
            if info and info.get("spice_card", "").startswith(".model"):
                lines.append(f"TEXT {directive_x} {directive_y} Left 2 !{info['spice_card']}")
                directive_y += 24

    return "\n".join(lines) + "\n"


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
    """Parse an LTspice .asc text file back into a SchematicModel."""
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
                    if current_comp.type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"):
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
