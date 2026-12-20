#!/usr/bin/env python3
"""Self-improvement tuner for scale-relative thresholds (backend/common/scale_params.json).

Subcommands
-----------
  measure-refs   Run the pipeline at native resolution on the golden-eval + check-set tiles,
                 record the per-image ScaleContext (context_stroke_width / median_symbol_span /
                 median_text_height) and print the medians (`--write` updates ref_* in
                 scale_params.json).
  resample       Write 0.6x / 2.0x resampled copies of the check-set tiles + manifests under
                 training/check_set_v1/resampled/ (GT uses normalized coordinates, so the
                 annotations are reused unchanged). 2.0x copies whose long side would exceed
                 the large-sheet threshold (2200 px) are skipped so every copy stays on the
                 same layered path as its native tile.
  search         Coordinate search over the alpha_* group exponents (then optionally a small
                 random search over floors/multipliers). Every trial is appended to
                 tools/ablation_results/scale_tuning.jsonl; the best feasible setting is written
                 to backend/common/scale_params_tuned.json with "enabled": false.

Objective (maximised)
---------------------
  native   = golden composite + check (component F1 + connection F1 + rare F1)
  resamp   = sum over 0.6x / 2.0x of check (component F1 + connection F1 + rare F1)
  total    = native + resamp
Hard constraints vs the all-zero baseline: native golden composite may not drop by more than
0.002, native check component/connection/rare F1 may not drop by more than 0.003.

Single process by design (another experiment may share the machine).

Usage:
  RETROSCHEM_DATA_ROOT=... .venv/bin/python tools/tune_scale_params.py resample
  RETROSCHEM_DATA_ROOT=... .venv/bin/python tools/tune_scale_params.py measure-refs [--write]
  RETROSCHEM_DATA_ROOT=... .venv/bin/python tools/tune_scale_params.py search --budget-min 90
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

GOLDEN_MANIFEST = REPO / "training/golden_eval/manifest.json"
CHECK_MANIFEST = REPO / "training/check_set_v1/manifest.json"
RESAMPLED_DIR = REPO / "training/check_set_v1/resampled"
SCALES = (0.6, 2.0)
LARGE_SHEET_MIN_PX = 2200
LOG_PATH = REPO / "tools/ablation_results/scale_tuning.jsonl"
TUNED_PATH = REPO / "backend/common/scale_params_tuned.json"
PARAMS_PATH = REPO / "backend/common/scale_params.json"

ALPHAS = ("alpha_trace", "alpha_ic", "alpha_ic_text", "alpha_ports", "alpha_text_rm", "alpha_vec")
ALPHA_GRID = (0.5, 1.0, 0.25, 0.75)  # 0.0 is the incumbent
CHECK_KEYS = ("component_f1", "connection_f1", "rare_class_f1")
TOL_GOLD = 0.002
TOL_CHECK = 0.003
# Floors / multipliers for the optional stage-B random search (+-30%)
STAGE_B_KNOBS = (
    "trace_min_run_floor", "trace_match_r_floor", "trace_gap_tol_floor", "trace_int_tol_floor",
    "trace_step_out_bjt_floor", "trace_step_out_floor", "ic_perp_pad_cap", "ic_pin_dedupe_r",
    "ic_frame_rail_tol", "ic_frame_gap_max", "ports_min_r_interior", "ports_min_r_edge",
)


def _ensure_data() -> None:
    root = os.environ.get("RETROSCHEM_DATA_ROOT")
    if not root:
        return
    for rel in ("training/tiles_1000/images", "training/multi_brand_tiles/images"):
        dst, src = REPO / rel, Path(root) / rel
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# resample
# ---------------------------------------------------------------------------


def resampled_manifest_path(s: float) -> Path:
    return RESAMPLED_DIR / f"manifest_x{s:g}.json"


def cmd_resample(_args: argparse.Namespace) -> int:
    import cv2

    man = json.loads(CHECK_MANIFEST.read_text())
    for s in SCALES:
        out_dir = RESAMPLED_DIR / f"x{s:g}"
        out_dir.mkdir(parents=True, exist_ok=True)
        tiles: List[Dict[str, Any]] = []
        skipped: List[str] = []
        for t in man["tiles"]:
            src = REPO / t["image_path"]
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            nw, nh = int(round(w * s)), int(round(h * s))
            if max(nw, nh) > LARGE_SHEET_MIN_PX:
                skipped.append(t["tile_id"])
                continue
            interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
            out = cv2.resize(img, (nw, nh), interpolation=interp)
            dst = out_dir / f"{t['tile_id']}.png"
            cv2.imwrite(str(dst), out)
            nt = dict(t)
            nt["image_path"] = str(dst.relative_to(REPO))
            nt["image_size"] = [nw, nh]
            nt["image_sha256"] = _sha256(dst)
            nt["split"] = f"check_set_resampled_x{s:g}"
            nt["tags"] = list(t.get("tags") or []) + [f"resampled_x{s:g}"]
            nt["resample"] = {"scale": s, "source_image": t["image_path"], "interpolation": "area" if s < 1 else "cubic"}
            tiles.append(nt)
        out_man = {
            "version": "1.0.0",
            "frozen": False,
            "description": (
                f"check_set_v1 tiles resampled {s:g}x (synthetic DPI augmentation for scale-param tuning; "
                "annotations reused unchanged - GT is in normalized coordinates). Regenerate with "
                "tools/tune_scale_params.py resample. NEVER train on these tiles."
            ),
            "summary": {"total_tiles": len(tiles), "circuit_tiles": len(tiles), "hard_negative_tiles": 0,
                        "connection_gt_tiles": sum(1 for x in tiles if x.get("has_connection_gt")),
                        "skipped_large_sheet": skipped},
            "tiles": tiles,
        }
        resampled_manifest_path(s).write_text(json.dumps(out_man, indent=1))
        print(f"x{s:g}: {len(tiles)} tiles written, skipped (would route to large-sheet path): {skipped}")
    return 0


# ---------------------------------------------------------------------------
# measure-refs
# ---------------------------------------------------------------------------


@contextmanager
def _record_contexts(sink: List[Any]) -> Iterator[None]:
    import backend.cv_pipeline as cvp
    from backend.common import scale

    orig = cvp.use_scale

    @contextmanager
    def recording(ctx: Any = None) -> Iterator[Any]:
        with orig(ctx) as c:
            try:
                yield c
            finally:
                sink.append(scale.current_scale())

    cvp.use_scale = recording
    try:
        yield
    finally:
        cvp.use_scale = orig


def cmd_measure_refs(args: argparse.Namespace) -> int:
    from backend.cv_pipeline import extract_schematic_from_gif
    from backend.models import CVOptions

    seen: Dict[str, Dict[str, Any]] = {}
    for mp in (GOLDEN_MANIFEST, CHECK_MANIFEST):
        for t in json.loads(mp.read_text())["tiles"]:
            seen.setdefault(t["image_path"], t)
    rows = []
    for rel, t in seen.items():
        sink: List[Any] = []
        p = REPO / rel
        with _record_contexts(sink):
            extract_schematic_from_gif(p.read_bytes(), filename=p.name, options=CVOptions())
        c = sink[-1]
        rows.append({"tile": t["tile_id"], "hard_negative": bool(t.get("hard_negative")),
                     "stroke_w": c.stroke_w, "symbol_px": c.symbol_px, "text_h": c.text_h})
        print(json.dumps(rows[-1]), flush=True)

    def med(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r[key] is not None and not r["hard_negative"]]
        return round(statistics.median(vals), 3) if vals else None

    refs = {"ref_stroke_w": med("stroke_w"), "ref_symbol_px": med("symbol_px"), "ref_text_h": med("text_h")}
    print("REFS", json.dumps(refs), f"(n_images={len(rows)}, circuit={sum(not r['hard_negative'] for r in rows)})")
    out = REPO / "tools/ablation_results/scale_refs.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"refs": refs, "per_tile": rows}, indent=1))
    if args.write:
        import re

        text = PARAMS_PATH.read_text()
        n_circ = sum(not r["hard_negative"] for r in rows)
        note = f" [measured: median over {n_circ} golden+check circuit tiles, native resolution, context estimator]"
        for k, v in refs.items():
            if v is None:
                continue
            text, n = re.subn(rf'("{k}":\s*\{{"default":\s*)[-0-9.eE]+', rf"\g<1>{float(v)!r}", text)
            assert n == 1, k
            text = re.sub(
                rf'("{k}":.*?"description":\s*")([^"]*?)(?: \[measured[^\]]*\])?(")',
                lambda m: m.group(1) + m.group(2) + note + m.group(3),
                text,
                count=1,
            )
        json.loads(text)
        PARAMS_PATH.write_text(text)
        print(f"updated {PARAMS_PATH.relative_to(REPO)}")
    return 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def evaluate(params: Dict[str, Any], *, native: bool = True, resampled: bool = True) -> Dict[str, Any]:
    from backend.common.scale import override_params
    from backend.self_improve.golden_eval import evaluate_pipeline_on_golden_set

    res: Dict[str, Any] = {}
    t0 = time.perf_counter()
    with override_params(params):
        if resampled:
            for s in SCALES:
                m = evaluate_pipeline_on_golden_set(manifest_path=resampled_manifest_path(s))
                res[f"x{s:g}"] = {k: m.get(k) for k in CHECK_KEYS + ("composite_score",)}
        if native:
            chk = evaluate_pipeline_on_golden_set(manifest_path=CHECK_MANIFEST)
            gold = evaluate_pipeline_on_golden_set(manifest_path=GOLDEN_MANIFEST)
            res["check"] = {k: chk.get(k) for k in CHECK_KEYS + ("composite_score",)}
            res["golden_composite"] = gold.get("composite_score")
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def resamp_obj(r: Dict[str, Any]) -> float:
    return sum(float(r[f"x{s:g}"][k]) for s in SCALES for k in CHECK_KEYS)


def native_obj(r: Dict[str, Any]) -> float:
    return float(r["golden_composite"]) + sum(float(r["check"][k]) for k in CHECK_KEYS)


def feasible(r: Dict[str, Any], base: Dict[str, Any]) -> Tuple[bool, List[str]]:
    why: List[str] = []
    if float(r["golden_composite"]) < float(base["golden_composite"]) - TOL_GOLD:
        why.append(f"golden {r['golden_composite']} < {base['golden_composite']}-{TOL_GOLD}")
    for k in CHECK_KEYS:
        if float(r["check"][k]) < float(base["check"][k]) - TOL_CHECK:
            why.append(f"check.{k} {r['check'][k]} < {base['check'][k]}-{TOL_CHECK}")
    return (not why), why


def _log(entry: Dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def _fmt(r: Dict[str, Any]) -> str:
    def g(d: Optional[Dict[str, Any]], k: str) -> str:
        return "-" if not d or d.get(k) is None else f"{float(d[k]):.4f}"

    return (f"gold={r.get('golden_composite', '-')} chk F1={g(r.get('check'), 'component_f1')} "
            f"conn={g(r.get('check'), 'connection_f1')} rare={g(r.get('check'), 'rare_class_f1')} | "
            f"x0.6 F1={g(r.get('x0.6'), 'component_f1')} conn={g(r.get('x0.6'), 'connection_f1')} | "
            f"x2 F1={g(r.get('x2'), 'component_f1')} conn={g(r.get('x2'), 'connection_f1')} | {r['seconds']}s")


def cmd_search(args: argparse.Namespace) -> int:
    from backend.common.scale import registry

    reg = registry()
    if reg.tuned:
        raise SystemExit("tuned overlay is active (RETROSCHEM_SCALE_TUNED / enabled=true); disable it before tuning")
    for s in SCALES:
        if not resampled_manifest_path(s).is_file():
            raise SystemExit(f"missing {resampled_manifest_path(s)}; run `resample` first")
    deadline = time.time() + 60.0 * args.budget_min
    run_id = time.strftime("%Y%m%d-%H%M%S")
    eps = args.min_gain
    alphas = tuple(args.alphas.split(",")) if args.alphas else ALPHAS
    unknown = [a for a in alphas if a not in ALPHAS]
    if unknown:
        raise SystemExit(f"unknown alphas: {unknown}")

    def trial(params: Dict[str, Any], stage: str, *, force_native: bool = False) -> Dict[str, Any]:
        r = evaluate(params, native=False, resampled=True)
        ro = resamp_obj(r)
        # Native evaluation only when the candidate could win (saves ~40% of the budget)
        if force_native or ro > best["resamp"] + eps:
            rn = evaluate(params, native=True, resampled=False)
            r.update({k: v for k, v in rn.items() if k != "seconds"})
            r["seconds"] = round(r["seconds"] + rn["seconds"], 1)
        entry: Dict[str, Any] = {"run": run_id, "stage": stage, "params": params, "metrics": r, "resamp_obj": round(ro, 4)}
        if "check" in r:
            entry["native_obj"] = round(native_obj(r), 4)
            entry["total"] = round(entry["native_obj"] + ro, 4)
            if base_holder:
                ok, why = feasible(r, base_holder[0])
                entry["feasible"], entry["violations"] = ok, why
            else:
                entry["feasible"], entry["violations"] = True, []
        else:
            entry["native_skipped"] = True
        _log(entry)
        print(f"[{stage}] {json.dumps(params)} -> {_fmt(r)} resamp={ro:.4f}"
              + (f" total={entry.get('total')} feasible={entry.get('feasible')}" if "total" in entry else " (native skipped)"),
              flush=True)
        return entry

    base_holder: List[Dict[str, Any]] = []
    best: Dict[str, Any] = {"params": {}, "resamp": float("-inf"), "total": float("-inf")}
    base_e = trial({}, "baseline", force_native=True)
    base_holder.append(base_e["metrics"])
    best = {"params": {}, "resamp": base_e["resamp_obj"], "total": base_e["total"], "entry": base_e}

    # Stage A: coordinate search over the alpha exponents
    for sweep in range(args.sweeps):
        improved_any = False
        for a in alphas:
            for v in ALPHA_GRID:
                if time.time() > deadline:
                    break
                cand = dict(best["params"])
                if cand.get(a, 0.0) == v:
                    continue
                cand[a] = v
                e = trial(cand, f"A{sweep}:{a}")
                if e.get("feasible") and e["total"] > best["total"] + eps:
                    best = {"params": cand, "resamp": e["resamp_obj"], "total": e["total"], "entry": e}
                    improved_any = True
                    print(f"  -> new best {json.dumps(cand)} total={e['total']}", flush=True)
        if not improved_any or time.time() > deadline:
            break

    # Stage B (optional): random search over floors/multipliers within +-30%
    rng = random.Random(args.seed)
    n_b = 0
    while args.stage_b and time.time() < deadline:
        cand = dict(best["params"])
        for k in rng.sample(STAGE_B_KNOBS, 3):
            d = reg.specs[k].default
            val = d * rng.uniform(0.7, 1.3)
            cand[k] = int(round(val)) if isinstance(d, int) else round(val, 3)
        e = trial(cand, f"B:{n_b}")
        n_b += 1
        if e.get("feasible") and e["total"] > best["total"] + eps:
            best = {"params": cand, "resamp": e["resamp_obj"], "total": e["total"], "entry": e}
            print(f"  -> new best {json.dumps(cand)} total={e['total']}", flush=True)

    be = best["entry"]
    summary = {
        "enabled": False,
        "_doc": ("Tuned overlay for backend/common/scale_params.json written by tools/tune_scale_params.py. "
                 "Only applied when enabled=true or env RETROSCHEM_SCALE_TUNED=1."),
        "params": best["params"],
        "meta": {
            "run": run_id,
            "baseline": {"native_obj": base_e["native_obj"], "resamp_obj": base_e["resamp_obj"], "total": base_e["total"],
                         "metrics": base_e["metrics"]},
            "best": {"native_obj": be.get("native_obj"), "resamp_obj": be["resamp_obj"], "total": be.get("total"),
                     "metrics": be["metrics"]},
            "tolerances": {"golden_composite": TOL_GOLD, "check": TOL_CHECK},
            "objective": "golden composite + check(F1+conn+rare) native + sum_{0.6x,2x} check(F1+conn+rare)",
        },
    }
    TUNED_PATH.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"BEST {json.dumps(best['params'])} total={best['total']} (baseline {base_e['total']}) -> {TUNED_PATH.relative_to(REPO)}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Evaluate fixed parameter sets (native + resampled) and log them as `eval:<label>` trials."""
    run_id = time.strftime("%Y%m%d-%H%M%S")
    for spec in args.configs:
        label, _, js = spec.partition("=")
        params = json.loads(js) if js else {}
        r = evaluate(params, native=True, resampled=True)
        entry = {"run": run_id, "stage": f"eval:{label}", "params": params, "metrics": r,
                 "resamp_obj": round(resamp_obj(r), 4), "native_obj": round(native_obj(r), 4)}
        entry["total"] = round(entry["resamp_obj"] + entry["native_obj"], 4)
        _log(entry)
        print(f"[eval:{label}] {json.dumps(params)} -> {_fmt(r)} resamp={entry['resamp_obj']} total={entry['total']}", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("resample")
    m = sub.add_parser("measure-refs")
    m.add_argument("--write", action="store_true")
    s = sub.add_parser("search")
    s.add_argument("--budget-min", type=float, default=90.0)
    s.add_argument("--sweeps", type=int, default=1)
    s.add_argument("--stage-b", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--min-gain", type=float, default=0.002)
    s.add_argument("--alphas", default="", help="comma-separated subset of alpha_* to search (default: all 6)")
    e = sub.add_parser("eval")
    e.add_argument("configs", nargs="+", help='label=JSON params, e.g. on=\'{"symbol_norm_enabled": true}\'')
    args = ap.parse_args(argv)
    _ensure_data()
    return {"resample": cmd_resample, "measure-refs": cmd_measure_refs, "search": cmd_search, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
