#!/usr/bin/env python3
"""Scale-normalization evaluation: golden + check + resampled check (x0.6 / x2) under a
scale_params override, one process per set (parallel), with per-tile metrics and the
pipeline's working-resolution meta (symbol_normalization, work size) recorded.

Usage:
  RETROSCHEM_DATA_ROOT=... .venv/bin/python tools/scale_eval.py LABEL '{"symbol_norm_enabled": true}' [--sets golden,check,x0.6,x2]
Writes tools/ablation_results/scale_eval/LABEL.json and prints a one-line summary.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SETS = {
    "golden": REPO / "training/benchmarks/golden/manifest.json",
    "check": REPO / "training/benchmarks/regression/manifest.json",
    "x0.6": REPO / "training/benchmarks/regression/resampled/manifest_x0.6.json",
    "x2": REPO / "training/benchmarks/regression/resampled/manifest_x2.json",
}
KEYS = ("composite_score", "component_f1", "component_precision", "component_recall", "rare_class_f1",
        "connection_f1", "connection_f1_micro", "refdes_exact_match", "value_accuracy")
OUT_DIR = REPO / "tools/ablation_results/scale_eval"


def _run_set(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    import backend.recognition.pipeline as rec_pipeline
    from backend.common.scale import override_params
    from training.pipeline.golden_eval import evaluate_pipeline_on_golden_set

    metas: Dict[str, Any] = {}
    orig = rec_pipeline.recognize_dict

    def wrapped(raw, filename="", options=None, **kw):
        res = orig(raw, filename=filename, options=options, **kw)
        m = res.get("meta") or {}
        metas[filename] = {
            "orig": [m.get("orig_width"), m.get("orig_height")],
            "work": [m.get("work_width"), m.get("work_height")],
            "symnorm": m.get("symbol_normalization"),
            "n_ocr": m.get("ocr_tokens_detected"),
            "n_comp": m.get("components_detected"),
        }
        return res

    rec_pipeline.recognize_dict = wrapped
    t0 = time.perf_counter()
    with override_params(params):
        res = evaluate_pipeline_on_golden_set(manifest_path=SETS[name])
    per_tile = []
    for r in res.get("per_tile") or []:
        keep = {k: r.get(k) for k in ("tile_id", "hard_negative", "gt_elements", "ext_interior_elements",
                                      "family_matched_elements", "connection_f1", "refdes_gt_total",
                                      "refdes_exact_hits", "value_gt_total", "value_hits", "hard_negative_fps",
                                      "latency_ms")}
        per_tile.append(keep)
    for r, (fn, m) in zip(per_tile, metas.items()):
        r["meta"] = m
        r["file"] = fn
    return {"metrics": {k: res.get(k) for k in KEYS}, "per_tile": per_tile,
            "seconds": round(time.perf_counter() - t0, 1)}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    label = args[0]
    params = json.loads(args[1]) if len(args) > 1 else {}
    sets = list(SETS)
    for a in sys.argv[1:]:
        if a.startswith("--sets="):
            sets = a.split("=", 1)[1].split(",")
    root = os.environ.get("RETROSCHEM_DATA_ROOT")
    if root:
        for rel in ("training/sources/tiles/images", "training/multi_brand_tiles/images"):
            dst, src = REPO / rel, Path(root) / rel
            if not dst.exists() and src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src, target_is_directory=True)
    with ProcessPoolExecutor(max_workers=len(sets)) as ex:
        futs = {s: ex.submit(_run_set, s, params) for s in sets}
        out = {s: f.result() for s, f in futs.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{label}.json").write_text(json.dumps({"params": params, "sets": out}, indent=1, default=str))

    def g(s: str, k: str) -> str:
        v = out.get(s, {}).get("metrics", {}).get(k)
        return "-" if v is None else f"{float(v):.4f}"

    print(f"{label}: gold={g('golden', 'composite_score')} | chk F1={g('check', 'component_f1')} "
          f"conn={g('check', 'connection_f1')} rare={g('check', 'rare_class_f1')} ref={g('check', 'refdes_exact_match')} "
          f"val={g('check', 'value_accuracy')} | x0.6 F1={g('x0.6', 'component_f1')} conn={g('x0.6', 'connection_f1')} "
          f"ref={g('x0.6', 'refdes_exact_match')} | x2 F1={g('x2', 'component_f1')} conn={g('x2', 'connection_f1')} "
          f"ref={g('x2', 'refdes_exact_match')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
