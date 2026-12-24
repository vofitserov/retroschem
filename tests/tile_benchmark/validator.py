"""
Tile-level Circuit Extraction & Connection Validator against Gemini API Ground Truth.

Compares RetroSchem's vector-decomposition output (`extract_schematic_from_gif` +
`extract_topology`) on each schematic tile against Gemini API's `TileGroundTruth`:
- Ignores partial elements on tile borders (`is_partial_on_border=True`) and ignores
  external connections leaving the tile.
- Computes optimal bipartite matching between extracted components & ground-truth
  elements (spatial proximity + type family + RefDes/part_number).
- Validates both:
  1. Element detection & classification (Precision, Recall, F1, Type Accuracy)
  2. Element-to-element electrical connectivity (Connection Edge Precision, Recall, F1)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.models import CVOptions
from backend.netlist import extract_topology
from tests.tile_benchmark.gemini_oracle import OracleElement, TileGroundTruth, extract_ground_truth_with_gemini

# Ignore non-SPICE decorative/mechanical classes & external ports when scoring analog extraction
IGNORED_ORACLE_TYPES = {"other", "switch", "ext_port"}

TYPE_FAMILY = {
    "res": "res",
    "varres": "res",
    "cap": "cap",
    "varcap": "cap",
    "polcap": "cap",
    "ind": "mag",
    "transformer": "mag",
    "antenna": "antenna",
    "diode": "diode",
    "zener": "diode",
    "npn": "transistor",
    "pnp": "transistor",
    "njf": "transistor",
    "pjf": "transistor",
    "nmos": "transistor",
    "pmos": "transistor",
    "opamp": "ic",
    "opamp2": "ic",
    "ic": "ic",
    "voltage": "source",
    "current": "source",
    "gnd": "gnd",
}


@dataclass
class TileValidationReport:
    tile_id: str
    oracle_complete_elements: int
    extracted_interior_elements: int
    matched_elements: int
    exact_type_matches: int
    family_type_matches: int
    element_precision: float
    element_recall: float
    element_f1: float
    oracle_connection_pairs: int
    matched_connection_pairs: int
    extracted_connection_pairs: int
    connection_precision: float
    connection_recall: float
    connection_f1: float
    missing_elements: List[str] = field(default_factory=list)
    extra_elements: List[str] = field(default_factory=list)
    type_mismatches: List[str] = field(default_factory=list)
    missing_connections: List[str] = field(default_factory=list)
    spurious_connections: List[str] = field(default_factory=list)


def _norm_comp_center(comp, img_w: int, img_h: int) -> Tuple[float, float]:
    if comp.source_bbox and len(comp.source_bbox) == 4:
        bx, by, bw, bh = comp.source_bbox
        return (bx + bw / 2.0) / max(1.0, float(img_w)), (by + bh / 2.0) / max(1.0, float(img_h))
    return 0.5, 0.5


def _is_touching_tile_border(comp, img_w: int, img_h: int, margin_frac: float = 0.025) -> bool:
    if not comp.source_bbox or len(comp.source_bbox) != 4:
        return False
    bx, by, bw, bh = comp.source_bbox
    mx = max(2.0, img_w * margin_frac)
    my = max(2.0, img_h * margin_frac)
    return bx <= mx or by <= my or (bx + bw) >= (img_w - mx) or (by + bh) >= (img_h - my)


def validate_tile_against_oracle(
    tile_id: str,
    tile_image_path: Path,
    oracle: TileGroundTruth,
    cv_options: Optional[CVOptions] = None,
) -> TileValidationReport:
    """Run RetroSchem extraction on a tile and validate elements + connections against Gemini oracle."""
    raw = tile_image_path.read_bytes()
    cv_res = extract_schematic_from_gif(raw, filename=tile_image_path.name, options=cv_options or CVOptions())
    sch = cv_res["schematic"]
    topo = extract_topology(sch)
    img_w = cv_res["meta"]["orig_width"]
    img_h = cv_res["meta"]["orig_height"]

    # 1. Filter oracle elements: keep ONLY complete non-border analog elements (excluding GND which is a net flag)
    oracle_els: List[OracleElement] = [
        el for el in oracle.elements
        if (not el.is_partial_on_border) and (el.type not in IGNORED_ORACLE_TYPES) and (el.type != "gnd")
    ]
    oracle_by_id = {el.id: el for el in oracle_els}

    # 2. Gather extracted circuit elements with normalized centers (exclude external port terminals
    #    which are board-edge/module interface nodes rather than internal analog circuit elements)
    ext_comps = [c for c in sch.components if c.type != "ext_port"]
    ext_centers = [_norm_comp_center(c, img_w, img_h) for c in ext_comps]

    # 3. Bipartite matching between oracle_els and ext_comps (Hungarian assignment)
    matches: List[Tuple[int, int]] = []  # (oracle_idx, ext_idx)
    if oracle_els and ext_comps:
        n_o, n_e = len(oracle_els), len(ext_comps)
        cost = np.full((n_o, n_e), 1e6, dtype=np.float64)
        for i, oel in enumerate(oracle_els):
            ofam = TYPE_FAMILY.get(oel.type, oel.type)
            for j, ec in enumerate(ext_comps):
                ex, ey = ext_centers[j]
                dist = math.hypot(oel.cx_norm - ex, oel.cy_norm - ey)
                if dist > 0.24:
                    continue
                efam = TYPE_FAMILY.get(ec.type, ec.type)
                type_pen = 0.0 if ec.type == oel.type else (0.04 if efam == ofam else 0.14)
                ref_bonus = 0.0
                if oel.refdes and ec.refdes and oel.refdes.strip().upper() == ec.refdes.strip().upper():
                    ref_bonus = -0.08
                if oel.part_number and ec.part_number and oel.part_number.strip().upper() == ec.part_number.strip().upper():
                    ref_bonus -= 0.08
                cost[i, j] = max(0.0, dist + type_pen + ref_bonus)

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 0.26:
                matches.append((int(r), int(c)))

    matched_oracle_idxs = {r for r, _ in matches}
    matched_ext_idxs = {c for _, c in matches}

    # Ignore unmatched extracted elements sitting directly on the clipped tile border
    interior_ext_idxs = {
        j for j, c in enumerate(ext_comps)
        if (j in matched_ext_idxs) or (not _is_touching_tile_border(c, img_w, img_h))
    }

    exact_type = 0
    fam_type = 0
    type_mismatches: List[str] = []
    oracle_id_to_ext_comp: Dict[str, Any] = {}

    for r, c in matches:
        oel = oracle_els[r]
        ec = ext_comps[c]
        oracle_id_to_ext_comp[oel.id] = ec
        if ec.type == oel.type:
            exact_type += 1
            fam_type += 1
        elif TYPE_FAMILY.get(ec.type) == TYPE_FAMILY.get(oel.type):
            fam_type += 1
        else:
            type_mismatches.append(f"{oel.id}({oel.refdes or ''}:{oel.type}) -> {ec.refdes}:{ec.type}")

    missing_elements = [
        f"{oel.id}({oel.refdes or ''}:{oel.type} {oel.part_number or oel.value or ''})@({oel.cx_norm:.2f},{oel.cy_norm:.2f})"
        for i, oel in enumerate(oracle_els)
        if i not in matched_oracle_idxs
    ]
    extra_elements = [
        f"{ext_comps[j].refdes}:{ext_comps[j].type}({ext_comps[j].value})@({ext_centers[j][0]:.2f},{ext_centers[j][1]:.2f})"
        for j in sorted(interior_ext_idxs)
        if j not in matched_ext_idxs
    ]

    n_o_tot = len(oracle_els)
    n_e_tot = len(interior_ext_idxs)
    n_m = len(matches)
    el_prec = n_m / n_e_tot if n_e_tot else (1.0 if n_o_tot == 0 else 0.0)
    el_rec = n_m / n_o_tot if n_o_tot else 1.0
    el_f1 = (2 * el_prec * el_rec / (el_prec + el_rec)) if (el_prec + el_rec) > 0 else 0.0

    # 4. Connection / Topology Pair Validation across matched complete interior elements
    oracle_pairs: Set[Tuple[str, str]] = set()
    for conn in oracle.connections:
        valid_members = sorted({m for m in conn.members if m in oracle_id_to_ext_comp})
        for i in range(len(valid_members)):
            for j in range(i + 1, len(valid_members)):
                oracle_pairs.add((valid_members[i], valid_members[j]))

    # Build extracted pairwise electrical connectivity among matched components via topology nets
    ext_id_to_oracle_id = {ec.id: oid for oid, ec in oracle_id_to_ext_comp.items()}
    comp_nets: Dict[str, Set[str]] = {}
    for oid, ec in oracle_id_to_ext_comp.items():
        pmap = topo.component_pin_nets.get(ec.id, {})
        comp_nets[oid] = set(pmap.values())

    extracted_pairs: Set[Tuple[str, str]] = set()
    matched_oids = sorted(oracle_id_to_ext_comp.keys())
    for i in range(len(matched_oids)):
        for j in range(i + 1, len(matched_oids)):
            a, b = matched_oids[i], matched_oids[j]
            if comp_nets[a] & comp_nets[b]:
                extracted_pairs.add((a, b))

    matched_pairs = oracle_pairs & extracted_pairs
    c_prec = len(matched_pairs) / len(extracted_pairs) if extracted_pairs else (1.0 if not oracle_pairs else 0.0)
    c_rec = len(matched_pairs) / len(oracle_pairs) if oracle_pairs else 1.0
    c_f1 = (2 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0 else 0.0

    def _lbl(oid: str) -> str:
        o = oracle_by_id[oid]
        return f"{oid}({o.refdes or o.type})"

    missing_conns = [f"{_lbl(a)} -- {_lbl(b)}" for a, b in sorted(oracle_pairs - extracted_pairs)]
    spurious_conns = [f"{_lbl(a)} -- {_lbl(b)}" for a, b in sorted(extracted_pairs - oracle_pairs)]

    return TileValidationReport(
        tile_id=tile_id,
        oracle_complete_elements=n_o_tot,
        extracted_interior_elements=n_e_tot,
        matched_elements=n_m,
        exact_type_matches=exact_type,
        family_type_matches=fam_type,
        element_precision=round(el_prec, 3),
        element_recall=round(el_rec, 3),
        element_f1=round(el_f1, 3),
        oracle_connection_pairs=len(oracle_pairs),
        matched_connection_pairs=len(matched_pairs),
        extracted_connection_pairs=len(extracted_pairs),
        connection_precision=round(c_prec, 3),
        connection_recall=round(c_rec, 3),
        connection_f1=round(c_f1, 3),
        missing_elements=missing_elements,
        extra_elements=extra_elements,
        type_mismatches=type_mismatches,
        missing_connections=missing_conns,
        spurious_connections=spurious_conns,
    )


def run_benchmark(
    manifest_path: Path,
    cache_dir: Path,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    force_refresh: bool = False,
    max_workers: int = 6,
    project: Optional[str] = None,
) -> List[TileValidationReport]:
    from concurrent.futures import ThreadPoolExecutor

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo_root = Path(__file__).resolve().parents[2]

    # 1. Populate/load Gemini ground-truth cache concurrently across tiles
    def _fetch_one(entry: dict) -> Tuple[str, Path, TileGroundTruth]:
        tid = entry["tile_id"]
        raw_p = Path(entry["image_path"])
        img_path = raw_p if raw_p.is_absolute() else (repo_root / raw_p)
        cache_file = cache_dir / f"{tid}.json"
        gt = extract_ground_truth_with_gemini(
            img_path,
            cache_path=cache_file,
            model=model,
            thinking_level=thinking_level,
            force_refresh=force_refresh,
            project=project,
        )
        return tid, img_path, gt

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(manifest)))) as pool:
        oracles = list(pool.map(_fetch_one, manifest))

    # 2. Validate RetroSchem extraction on every tile against cached Gemini ground truth
    reports: List[TileValidationReport] = []
    for tid, img_path, oracle in oracles:
        rep = validate_tile_against_oracle(tid, img_path, oracle)
        reports.append(rep)
        print(
            f"[{tid:24s}] Elem F1={rep.element_f1:.3f} (P={rep.element_precision:.2f} R={rep.element_recall:.2f} "
            f"{rep.matched_elements}/{rep.oracle_complete_elements}, exact={rep.exact_type_matches}, fam={rep.family_type_matches}) | "
            f"Conn F1={rep.connection_f1:.3f} (P={rep.connection_precision:.2f} R={rep.connection_recall:.2f} "
            f"{rep.matched_connection_pairs}/{rep.oracle_connection_pairs})"
        )

    if reports:
        avg_ef1 = sum(r.element_f1 for r in reports) / len(reports)
        avg_cf1 = sum(r.connection_f1 for r in reports) / len(reports)
        tot_m = sum(r.matched_elements for r in reports)
        tot_o = sum(r.oracle_complete_elements for r in reports)
        tot_e = sum(r.extracted_interior_elements for r in reports)
        tot_cm = sum(r.matched_connection_pairs for r in reports)
        tot_co = sum(r.oracle_connection_pairs for r in reports)
        tot_ce = sum(r.extracted_connection_pairs for r in reports)
        micro_ep = tot_m / tot_e if tot_e else 0.0
        micro_er = tot_m / tot_o if tot_o else 0.0
        micro_ef1 = (2 * micro_ep * micro_er / (micro_ep + micro_er)) if (micro_ep + micro_er) else 0.0
        micro_cp = tot_cm / tot_ce if tot_ce else 0.0
        micro_cr = tot_cm / tot_co if tot_co else 0.0
        micro_cf1 = (2 * micro_cp * micro_cr / (micro_cp + micro_cr)) if (micro_cp + micro_cr) else 0.0
        print("-" * 100)
        print(
            f"MACRO AVG: Elem F1={avg_ef1:.3f} | Conn F1={avg_cf1:.3f}\n"
            f"MICRO ALL: Elem F1={micro_ef1:.3f} (P={micro_ep:.3f} R={micro_er:.3f} {tot_m}/{tot_o}, ext={tot_e}) | "
            f"Conn F1={micro_cf1:.3f} (P={micro_cp:.3f} R={micro_cr:.3f} {tot_cm}/{tot_co}, ext={tot_ce})"
        )
    return reports


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    run_benchmark(base / "tiles_sx550_hires" / "manifest.json", base / "oracle_cache_hires")
