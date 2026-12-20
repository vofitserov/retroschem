#!/usr/bin/env python3
"""
Closed-Loop Text-Removal Evaluation & Self-Improvement CLI Runner.

Evaluates production schematic text removal (`extract_text_layer`) on a diverse
real vintage schematic benchmark (Pioneer, Yamaha, Toshiba, unseen 1200-ppi models,
and low-DPI vintage GIFs), runs Pass-2 OCR directly on `no_text_gray`, classifies
every surviving residual text box into the 10-bucket root-cause taxonomy, generates
2x2 visual before/after/residual audit PNGs + a zoomed residual crops gallery, and
optionally executes `--auto-loop` closed-loop policy search gated on Frozen Golden Eval.

Examples:
  # Run Iteration 0 Baseline and write full audit + visual PNGs:
  ./.venv/bin/python training/improve_text_removal.py --label iter_0_baseline

  # Re-run after an algorithm update and compare directly against Iteration 0:
  ./.venv/bin/python training/improve_text_removal.py --label iter_1 \\
      --compare training/text_removal_audit/iter_0_baseline/summary.json

  # Run automated closed-loop parameter/policy search gated on Frozen Golden Eval:
  ./.venv/bin/python training/improve_text_removal.py --auto-loop --label auto_loop_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.self_improve.text_removal_loop import (
    DEFAULT_AUDIT_ROOT,
    FAILURE_TAXONOMY,
    compare_reports,
    evaluate_text_removal_corpus,
    run_auto_config_loop,
)


def _parse_csv(raw: Optional[str]) -> Optional[List[str]]:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def _print_report_summary(
    report: Dict[str, Any],
    *,
    baseline: Optional[Dict[str, Any]] = None,
) -> None:
    s = report["summary"]
    deltas = compare_reports(baseline, report) if baseline is not None else None

    print("\n" + "=" * 88)
    print(f"TEXT REMOVAL AUDIT: {report['run_label']} ({report['tiles_evaluated']} tiles, {report['wall_seconds']:.1f}s)")
    print("=" * 88)

    def _fmt_delta_pct(d_val: Optional[float]) -> str:
        if d_val is None:
            return ""
        sign = "+" if d_val > 0 else ""
        return f" ({sign}{d_val * 100:.2f}pp)"

    print(
        f"  Tokens (extract_ocr_tokens) : {s['before_tokens']:4d} -> {s['after_tokens']:4d}  "
        f"residual={s['residual_token_rate']*100:5.2f}%"
        f"{_fmt_delta_pct(deltas['residual_token_rate_delta'] if deltas else None)}"
    )
    print(
        f"  Boxes  (readable Pass-2)    : {s['before_boxes']:4d} -> {s['after_boxes']:4d}  "
        f"residual={s['residual_box_rate']*100:5.2f}%"
        f"{_fmt_delta_pct(deltas['residual_box_rate_delta'] if deltas else None)}"
    )
    if "genuine_text_boxes" in s:
        fp_kinds = s.get("symbol_fp_by_kind") or {}
        fp_str = ", ".join(f"{k}={v}" for k, v in sorted(fp_kinds.items())) if fp_kinds else "none"
        print(
            f"  Genuine-text boxes (excl FP): {s['before_boxes']:4d} -> {s['genuine_text_boxes']:4d}  "
            f"residual={s['genuine_text_box_rate']*100:5.2f}%  "
            f"(symbol_fps={s.get('likely_symbol_fp_boxes', 0)}: {fp_str})"
        )
    print(
        f"  Raw YOLOv11n-Text boxes     : {s['before_yolo_boxes']:4d} -> {s['after_yolo_boxes']:4d}  "
        f"residual={s['residual_yolo_box_rate']*100:5.2f}%"
        f"{_fmt_delta_pct(deltas['residual_yolo_box_rate_delta'] if deltas else None)}"
    )
    bw_str = ""
    if "black_wire_retention_min" in s:
        bw_str = f"black_wire_min={s['black_wire_retention_min']*100:.2f}% (mean {s['black_wire_retention_mean']*100:.2f}%) | "
    print(
        f"  Safety                      : {bw_str}wire_ret_min={s['wire_retention_min']*100:.2f}% "
        f"(mean {s['wire_retention_mean']*100:.2f}%) | "
        f"ink_ret_min={s['ink_retention_min']*100:.2f}% | "
        f"invented_fg={s['invented_fg_pixels']} | "
        f"healed={s['healed_intersections']}"
    )
    print(
        f"  Latency                     : extract_text_layer={s['mean_extract_ms']:.1f}ms/tile | "
        f"pass2_verify={s['mean_pass2_ms']:.1f}ms/tile"
    )

    print("\nPer-Brand Breakdown:")
    for br, b in report["by_brand"].items():
        print(
            f"  {br:<12s} ({b['tiles']:2d} tiles): "
            f"toks {b['before_tokens']:3d}->{b['after_tokens']:3d} ({b['residual_token_rate']*100:5.1f}%) | "
            f"boxes {b['before_boxes']:3d}->{b['after_boxes']:3d} ({b['residual_box_rate']*100:5.1f}%) | "
            f"yolo {b['before_yolo_boxes']:3d}->{b['after_yolo_boxes']:3d} | "
            f"wire_min={b['wire_retention_min']*100:5.1f}%"
        )

    print("\nRoot-Cause Failure Taxonomy (Readable / All Pass-2):")
    tot_read = max(1, sum(report["taxonomy_readable"].values()))
    for reason, cnt_r in sorted(report["taxonomy_readable"].items(), key=lambda kv: kv[1], reverse=True):
        cnt_a = report["taxonomy_all"].get(reason, 0)
        d_str = ""
        if deltas is not None:
            dr = deltas["taxonomy_readable_delta"].get(reason, 0)
            da = deltas["taxonomy_all_delta"].get(reason, 0)
            d_str = f"  [delta: {dr:+d} / {da:+d}]"
        exs = report["top_examples_by_reason"].get(reason, [])[:3]
        ex_s = ", ".join(f"'{e['text'] or e['pass1_text'] or '?'}'@{e['tile_id']}" for e in exs)
        print(f"  {reason:<36s}: {cnt_r:3d} / {cnt_a:3d} ({cnt_r / tot_read * 100:5.1f}%){d_str}  {ex_s}")

    if report.get("protected_sub_causes"):
        psc = report["protected_sub_causes"]
        print(
            f"  [caught_in_long_wire_or_wall breakdown: filled_symbols={psc.get('filled_symbols', 0)}, "
            f"long_wires={psc.get('long_wires', 0)}, iec_walls={psc.get('iec_walls', 0)}]"
        )

    if report.get("audit_dir"):
        print(f"\nAudit directory : {report['audit_dir']}")
    if report.get("residual_crops_gallery"):
        print(f"Crops gallery   : {report['residual_crops_gallery']}")
    print("=" * 88)


def _load_candidates_json(path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                name = str(item.get("name") or f"cand_{idx}")
                updates = item.get("updates") if isinstance(item.get("updates"), dict) else {
                    k: v for k, v in item.items() if k != "name"
                }
                out.append((name, updates))
    elif isinstance(raw, dict):
        for name, updates in raw.items():
            if isinstance(updates, dict):
                out.append((str(name), updates))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Closed-loop vintage schematic text-removal evaluator, diagnostician, and auto-loop runner."
    )
    parser.add_argument("--label", default="eval", help="Audit run label (subdir under training/text_removal_audit/).")
    parser.add_argument("--audit-dir", default=None, help="Explicit output directory for audit JSON & PNGs.")
    parser.add_argument("--compare", default=None, help="Path to baseline summary.json for delta comparison.")
    parser.add_argument("--brands", default=None, help="Comma-separated brand filter (pioneer,yamaha,toshiba,new_brand,vintage_gif).")
    parser.add_argument("--tiles", default=None, help="Comma-separated tile_id filter.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Limit number of tiles evaluated.")
    parser.add_argument("--no-visuals", action="store_true", help="Skip generating visual 2x2 PNGs & crop gallery.")
    parser.add_argument("--auto-loop", action="store_true", help="Run automated closed-loop parameter/policy search.")
    parser.add_argument("--candidates-json", default=None, help="JSON file of candidate config overrides for --auto-loop.")
    parser.add_argument("--skip-golden", action="store_true", help="Skip Frozen Golden Eval gate during --auto-loop.")
    parser.add_argument("--golden-max-tiles", type=int, default=None, help="Optional tile cap for Frozen Golden Eval in --auto-loop.")
    parser.add_argument("--apply-best", action="store_true", help="Write winning --auto-loop config to ocr_recall_tuned.json.")
    parser.add_argument("--json", action="store_true", help="Print compact summary JSON to stdout.")
    args = parser.parse_args(argv)

    audit_dir = Path(args.audit_dir) if args.audit_dir else (DEFAULT_AUDIT_ROOT / args.label)
    brands = _parse_csv(args.brands)
    tile_ids = _parse_csv(args.tiles)

    if args.auto_loop:
        cands = _load_candidates_json(Path(args.candidates_json)) if args.candidates_json else None
        res = run_auto_config_loop(
            candidates=cands,
            brands=brands,
            tile_ids=tile_ids,
            max_tiles=args.max_tiles,
            run_golden_gate=(not args.skip_golden),
            golden_max_tiles=args.golden_max_tiles,
            audit_dir=audit_dir,
            apply_best=bool(args.apply_best),
            verbose=True,
        )
        print("\n=== AUTO-LOOP SUMMARY ===")
        print(f"Candidates tested : {res['candidates_tested']}")
        print(f"Best candidate    : {res['best_candidate']}  updates={res['best_updates']}")
        print(f"Best objective    : {res['best_objective']}")
        if res.get("applied_config_path"):
            print(f"Applied config    : {res['applied_config_path']}")
        print(f"Results saved to  : {audit_dir / 'auto_loop_results.json'}")
        if args.json:
            print(json.dumps(res, indent=2, default=str))
        return 0

    baseline: Optional[Dict[str, Any]] = None
    if args.compare:
        cp = Path(args.compare)
        if cp.is_file():
            baseline = json.loads(cp.read_text(encoding="utf-8"))

    report = evaluate_text_removal_corpus(
        brands=brands,
        tile_ids=tile_ids,
        max_tiles=args.max_tiles,
        audit_dir=audit_dir,
        save_visuals=(not args.no_visuals),
        run_label=args.label,
        verbose=True,
    )
    _print_report_summary(report, baseline=baseline)

    if args.json:
        compact = {k: v for k, v in report.items() if k != "per_tile"}
        print(json.dumps(compact, indent=2, default=str))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
