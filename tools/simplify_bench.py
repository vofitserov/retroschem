#!/usr/bin/env python3
"""Score heuristic removals on every bench at once (NN-first simplification, docs/nn_first_design.md).

For a candidate (or a '+'-joined combination of candidates) the patches are applied in-process and
scored on:
  * golden composite + check set (tools/ablate.py score),
  * transistor tile bench (tools/transistor_bench.py tile mode; TOTAL row),
  * external-port bench (training/external_port_examples; same matching as tools/port_bench.py),
  * the 1000-tile eval is run separately (spawn workers): see setup_from_env().
Each result is written to tools/ablation_results/simplify/<name>.json.

Usage:
  ./.venv/bin/python tools/simplify_bench.py baseline promote_triangular_ic ...
  ./.venv/bin/python tools/simplify_bench.py --skip transistor diag_bridge_diodes+refdes_rescue
  ./.venv/bin/python tools/simplify_bench.py --list
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.ablate import ABLATIONS, _empty, _noop, patched, score  # noqa: E402
from tools.greedy_ablate import CANDIDATES as GREEDY  # noqa: E402

OUT = REPO / "tools/ablation_results/simplify"
IC = "backend.vector_decomp.ic_pin_extractor"
FUS = "backend.vision_model.fusion"
LAY = "backend.vector_decomp.layers"
VEC = "backend.vector_decomp.vectorizer"

Spec = List[Tuple[str, str, Callable]]


def _stub_vectorize(gray: Any, binary: Any, *, min_wire_length: int = 24, gap_bridge: int = 6, is_dense_sheet: bool = False):
    import numpy as np
    from backend.common.geometry import stroke_width
    from backend.vector_decomp.schema import VectorGraph

    h, w = (binary.shape[:2] if binary is not None and binary.size else (0, 0))
    sw = float(stroke_width(binary)) if binary is not None and binary.size else 1.8
    return VectorGraph(width=w, height=h, avg_stroke_width=round(sw, 2), is_dense_sheet=bool(is_dense_sheet)), np.zeros((h, w), dtype=np.uint8)


def _stub_vectorize_skel(gray: Any, binary: Any, *, min_wire_length: int = 24, gap_bridge: int = 6, is_dense_sheet: bool = False):
    import cv2
    import numpy as np
    from backend.vector_decomp.schema import VectorGraph
    from backend.vector_decomp.vectorizer import _strip_halftone_stipple, skeletonize_binary

    if binary is None or binary.size == 0:
        h, w = (0, 0) if gray is None else gray.shape[:2]
        return VectorGraph(width=w, height=h, is_dense_sheet=bool(is_dense_sheet)), np.zeros((h, w), dtype=np.uint8)
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape
    if not np.any(bin_u8):
        return VectorGraph(width=w, height=h, is_dense_sheet=bool(is_dense_sheet)), np.zeros((h, w), dtype=np.uint8)
    bin_u8 = _strip_halftone_stipple(bin_u8)
    dist = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
    skel = skeletonize_binary(bin_u8)
    sd = dist[skel > 0]
    sw = max(1.0, min(5.0, 2.0 * (0.5 * float(np.median(sd)) + 0.5 * float(np.percentile(sd, 40))) - 0.8)) if sd.size else 1.8
    return VectorGraph(width=w, height=h, avg_stroke_width=round(sw, 2), is_dense_sheet=bool(is_dense_sheet)), np.zeros((h, w), dtype=np.uint8)


def _noop_text_pass2(no_text_gray: Any, no_text_binary: Any, **_k: Any):
    import numpy as np
    from backend.vector_decomp.text_remover import TextRemovalResult

    h, w = no_text_binary.shape[:2]
    z = np.zeros((h, w), dtype=np.uint8)
    return TextRemovalResult(no_text_binary=no_text_binary, bin_erase_mask=z, gray_erase_mask=z), {}


# Heuristics still in the code (HEAD 732c16d); the greedy entries whose functions were deleted are dropped below.
CANDIDATES: Dict[str, Spec] = {"baseline": [], "baseline2": []}
CANDIDATES.update({k: v for k, v in ABLATIONS.items() if k != "baseline"})
CANDIDATES.update(GREEDY)
CANDIDATES.update({
    "borderline_ocr_reclass": [(FUS, "_reconcile_borderline_classes_with_ocr", _noop)],
    "infer_struct_meta": [(FUS, "_infer_missing_structural_metadata", _noop)],
    "switch_hole_ind_filter": [(FUS, "_is_switch_hole_ind_fp", lambda *a, **k: False)],
    "walled_triangle_guard": [(LAY, "_revert_walled_triangles_to_ic", _noop)],
    "red_ink_strip": [(LAY, "_strip_red_annotation_ink", lambda b, bg: b)],
    "plus_mark_junction_suppress": [(
        "backend.vector_decomp.cap_polarity_detector", "suppress_plus_mark_junctions",
        lambda pm, *, junctions, crossings, radius_px=16.0: (list(junctions), list(crossings), 0))],
    "skip_vectorizer": [(LAY, "vectorize_schematic", _stub_vectorize)],
    "skip_vectorizer_skel": [(LAY, "vectorize_schematic", _stub_vectorize_skel)],
    "slim_vectorizer": [
        (VEC, "_extract_polylines_arcs_and_skel_segs", lambda *a, **k: ([], [], [])),
        (VEC, "_extract_symbol_segments", _empty),
    ],
    "vertical_ocr_rescue": [("backend.vector_decomp.vertical_ocr", "extract_component_anchored_vertical_tokens", _empty)],
    "subscript_refdes_tokens": [("backend.vector_decomp.subscript_refdes", "rescue_subscript_refdes_tokens", _noop)],
    "diode_polcap_stage5a": [(LAY, "reconcile_diodes_and_polcaps_pixel", _noop)],
    "ext_port_boundary_wires": [("backend.vector_decomp.external_ports", "_detect_boundary_wire_ports", _empty)],
    "ic_legacy_fallbacks": [
        (IC, "_complete_nn_pins", lambda gray, cb, el, frame, leads, tri, ucb, toks: (frame, leads)),
        (IC, "_extract_legacy_rect_ic_leads", lambda gray, cb, el, bbox, toks, snap: (bbox, [])),
        (IC, "_extract_legacy_opamp_leads", lambda cb, el, bbox: (bbox, [], None)),
    ],
    "text_remover_pass2": [("backend.vector_decomp.text_remover", "verify_and_clean_residual_text_pass2", _noop_text_pass2)],
    "bjt_erased_badge_fp": [(LAY, "_is_empty_or_erased_bjt_fp", lambda *a, **k: False)],
    "cap_collapsed_kp": [(LAY, "_repair_collapsed_cap_keypoints", _noop)],
    "cap_junction_overhang": [(LAY, "_trim_cap_junction_overhang", _noop)],
    "low_conf_diode_rescue": [(LAY, "_rescue_low_conf_diode_dets", _noop)],
})
for _gone in ("var_passive_promotion", "cap_plus_pixel"):  # functions no longer called by the pipeline
    CANDIDATES.pop(_gone, None)


def _live(spec: Spec) -> bool:
    import importlib

    for mod, attr, _ in spec:
        try:
            if not hasattr(importlib.import_module(mod), attr):
                return False
        except Exception:
            return False
    return True


def port_bench() -> Dict[str, Any]:
    from backend.cv_pipeline import CVOptions, extract_schematic_from_gif

    root = REPO / "training/external_port_examples"
    man = json.loads((root / "manifest.json").read_text())
    tot = hit = pred_tot = 0
    for ex in man["examples"]:
        img = root / ex["image"]
        sch = extract_schematic_from_gif(img.read_bytes(), filename=img.name, options=CVOptions())["schematic"]
        preds = []
        for c in sch.components:
            if c.type == "ext_port" and c.source_bbox:
                x, y, w, h = c.source_bbox
                preds.append((x + w / 2, y + h / 2))
        used: set = set()
        for p in ex["ports"]:
            tol = max(25.0, 2.5 * float(p.get("radius") or 10))
            best = None
            for i, (px, py) in enumerate(preds):
                if i in used:
                    continue
                d = math.hypot(px - p["x"], py - p["y"])
                if d <= tol and (best is None or d < best[0]):
                    best = (d, i)
            if best:
                used.add(best[1])
                hit += 1
        tot += len(ex["ports"])
        pred_tot += len(preds)
    return {"recall": hit, "gt": tot, "pred": pred_tot}


def transistor_bench() -> Dict[str, Any]:
    from tools import transistor_bench as tb

    args = argparse.Namespace(tiles=None, limit=0, full=False)
    rows, _meta = tb.tile_mode(args)
    tot = [s for s in tb.summarize(rows, "brand") if s["brand"] == "TOTAL"][0]
    nd = max(1, tot["detected"])
    return {
        "gt": tot["gt"], "recall": round(tot["detected"] / max(1, tot["gt"]), 4),
        "type": round(tot["type_ok"] / nd, 4), "orient": round(tot["orient_ok"] / nd, 4),
        "net_ok": round(tot["net_ok"] / max(1, tot["net_probed"]), 4),
        "net3_ok": round(tot["net3_ok"] / max(1, tot["net3_n"]), 4),
    }


def setup_from_env() -> None:
    """tools/eval_tiles1000.py --setup hook: apply the patches of candidate $SB_CANDIDATE ('+'-joined) for good.

    Usage: SB_CANDIDATE=diag_bridge_diodes .venv/bin/python tools/eval_tiles1000.py \\
               --setup tools.simplify_bench:setup_from_env --name diag_bridge_diodes
    """
    import importlib
    import os

    name = os.environ.get("SB_CANDIDATE", "baseline")
    for n in name.split("+"):
        for mod, attr, repl in CANDIDATES[n]:
            m = importlib.import_module(mod)
            if not hasattr(m, attr):
                raise AttributeError(f"{mod}.{attr} not found")
            setattr(m, attr, repl)


def run(name: str, skip: List[str]) -> Dict[str, Any]:
    parts = name.split("+")
    spec: Spec = [p for n in parts for p in CANDIDATES[n]]
    t0 = time.time()
    res: Dict[str, Any] = {"name": name}
    with patched(spec):
        if "golden" not in skip:
            s = score([])
            s.pop("check_per_tile", None)
            res.update(s)
        if "ports" not in skip:
            res["ports"] = port_bench()
        if "transistor" not in skip:
            res["transistor"] = transistor_bench()
    res["runtime_s"] = round(time.time() - t0, 1)
    return res


def fmt(r: Dict[str, Any]) -> str:
    c = r.get("check") or {}
    t = r.get("transistor") or {}
    p = r.get("ports") or {}
    return (f"{r['name']:34s} gold={r.get('golden_composite')} c_f1={c.get('component_f1')} n_f1={c.get('connection_f1')} "
            f"rare={c.get('rare_class_f1')} ref={c.get('refdes_exact_match')} val={c.get('value_accuracy')} "
            f"tx[rec={t.get('recall')} type={t.get('type')} or={t.get('orient')} net={t.get('net_ok')}] "
            f"ports={p.get('recall')}/{p.get('gt')} (pred {p.get('pred')})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--skip", nargs="*", default=[], choices=["golden", "ports", "transistor"])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in CANDIDATES.items():
            print(f"{k:30s} {'live' if _live(v) else 'GONE'}")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        r = run(name, a.skip)
        (OUT / f"{name}.json").write_text(json.dumps(r, indent=1, default=str))
        print(fmt(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
