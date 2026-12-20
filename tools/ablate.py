#!/usr/bin/env python3
"""Ablation harness: switch off one workaround at a time and score on the check set + golden set.

Usage:
  ./.venv/bin/python tools/ablate.py                 # baseline + every ablation
  ./.venv/bin/python tools/ablate.py baseline tri_opamps
"""
from __future__ import annotations

import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CHECK_MANIFEST = REPO / "training/check_set_v1/manifest.json"
KEYS = (
    "component_f1", "component_precision", "component_recall", "rare_class_f1",
    "connection_f1", "connection_f1_micro", "refdes_exact_match", "value_accuracy",
)


def _noop(*_a: Any, **_k: Any) -> None:
    return None


def _empty(*_a: Any, **_k: Any) -> list:
    return []


# name -> list of (module, attribute, replacement)
ABLATIONS: Dict[str, List[Tuple[str, str, Callable]]] = {
    "baseline": [],
    "tri_opamps": [("backend.vector_decomp.layers", "detect_triangular_opamps", _empty)],
    "text_removed_rescue": [("backend.vector_decomp.layers", "_filter_and_rescue_text_removed_vision_dets", _noop)],
    "erased_dip_rescue": [("backend.vector_decomp.layers", "_maybe_rescue_erased_dip_ics", _noop)],
    "diode_polcap_pixel": [
        ("backend.vector_decomp.layers", "reconcile_diodes_and_polcaps_pixel", _noop),
        ("backend.vision_model.fusion", "reconcile_diodes_and_polcaps_pixel", _noop),
    ],
    "diag_bridge_diodes": [("backend.vision_model.fusion", "detect_diagonal_bridge_diodes", _empty)],
    "var_passive_pixel": [("backend.vision_model.fusion", "_reconcile_vision_variable_passives_pixel", _noop)],
    "refdes_rescue": [("backend.vector_decomp.subscript_refdes", "rescue_missing_component_refdes", _empty)],
}


@contextmanager
def patched(spec: List[Tuple[str, str, Callable]]):
    saved = []
    for mod_name, attr, repl in spec:
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, attr):
            raise AttributeError(f"{mod_name}.{attr} not found")
        saved.append((mod, attr, getattr(mod, attr)))
        setattr(mod, attr, repl)
    try:
        yield
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)


def score(spec) -> Dict[str, Any]:
    from backend.self_improve.golden_eval import evaluate_pipeline_on_golden_set

    with patched(spec):
        chk = evaluate_pipeline_on_golden_set(manifest_path=CHECK_MANIFEST)
        gold = evaluate_pipeline_on_golden_set()
    return {
        "check": {k: chk.get(k) for k in KEYS},
        "golden_composite": gold.get("composite_score"),
        "check_per_tile": chk.get("per_tile"),
    }


LAYOUT_KEYS = (
    "mean_overall_score", "mean_component_score", "mean_ic_pin_score",
    "mean_routing_score", "mean_labeling_score",
)


def layout_score(name: str, spec) -> Dict[str, Any]:
    """Gemini side-by-side layout eval on the 20 held-out tiles (~6 min, LLM-judged, noisy)."""
    sys.path.insert(0, str(REPO / "training"))
    from run_self_improve_layout_loop import load_tiles_from_manifest, run_layout_eval_iteration

    tiles = load_tiles_from_manifest(REPO / "training/tiles_1000/manifest.json", subset="gemini_eval_subset")
    out_dir = REPO / "training/layout_eval_runs" / f"ablate_{name}"
    with patched(spec):
        res = run_layout_eval_iteration(tiles, iteration=f"ablate_{name}", out_dir=out_dir, force=True, verbose=False)
    s = res["summary"]
    out = {k: s.get(k) for k in LAYOUT_KEYS}
    out["total_errors"] = (s.get("error_counts") or {}).get("total")
    return out


def main() -> int:
    args = sys.argv[1:]
    with_layout = "--layout" in args
    names = [a for a in args if not a.startswith("--")] or list(ABLATIONS)
    out_dir = REPO / "tools/ablation_results"
    out_dir.mkdir(exist_ok=True)
    base = None
    for name in names:
        res = score(ABLATIONS[name])
        if with_layout:
            res["layout"] = layout_score(name, ABLATIONS[name])
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
        c = res["check"]
        if name == "baseline":
            base = res
        line = " ".join(f"{k.replace('component_', 'c_').replace('connection_', 'n_')}={c[k]}" for k in KEYS)
        delta = ""
        if base is not None and name != "baseline":
            delta = f" | dF1={c['component_f1'] - base['check']['component_f1']:+.4f} dConn={c['connection_f1'] - base['check']['connection_f1']:+.4f}"
        print(f"{name:22s} gold={res['golden_composite']} {line}{delta}", flush=True)
        if with_layout:
            print(f"{'':22s} layout={json.dumps(res['layout'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
