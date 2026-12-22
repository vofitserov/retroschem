#!/usr/bin/env python3
"""
RetroSchem Unified Training, Dataset, Prompt & Catalog CLI.

One clean entry point for every dataset, prompt, training, and evaluation workflow:

  python training/cli.py status
  python training/cli.py catalog --rebuild
  python training/cli.py prompts --list
  python training/cli.py prompts --show tiles1000_components
  python training/cli.py tiles [--dry-run] [-- ...]
  python training/cli.py label --target tiles [-- ...]
  python training/cli.py build-dataset --model pose|text|ocr|all [-- ...]
  python training/cli.py train --model pose|text|ocr|all [--eval-only] [-- ...]
  python training/cli.py eval --suite golden|eval20|val80|ports|transistors|all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.pipeline.catalog import build_unified_catalog, load_unified_catalog
from training.pipeline.config import CATALOG_PATH
from training.pipeline.datasets import (
    DATASET_BUILDERS,
    LABELING_TARGETS,
    build_dataset,
    extract_tiles,
    run_labeling,
)
from training.pipeline.prompts import get_prompt, list_prompts
from training.pipeline.trainers import (
    EVAL_SUITES,
    MODEL_TRAINERS,
    get_active_models_status,
    run_eval,
    train_model,
)


def _cmd_status(_args: argparse.Namespace) -> int:
    print("=== Active Promoted ONNX Models (registry.json) ===")
    st = get_active_models_status()
    for kind, info in st.get("models", {}).items():
        print(
            f"  {kind:16s}  ver={info['active_version']}  "
            f"size={info['size_mb']} MB  sha256={info['sha256']}  ({info['num_versions']} versions)"
        )

    print("\n=== Unified Training Data Catalog ===")
    cat = load_unified_catalog(CATALOG_PATH)
    if cat is None:
        print(f"  {CATALOG_PATH} not built yet. Run: python training/cli.py catalog --rebuild")
    else:
        bo = cat.get("by_origin", {})
        print(
            f"  Total: {cat['total_tiles']:,} tiles  "
            f"(Real Schematics: {bo.get('real', 0):,}  |  Synthetic Datasets: {bo.get('synthetic', 0):,})"
        )
        print("  Real Brands:")
        for b in cat.get("brands", []):
            if b.get("origin") == "real":
                models_str = ", ".join(f"{m['name']} ({m['count']})" for m in b.get("models", []))
                print(f"    - {b['name']:10s} [{b['real_count']:4d}]: {models_str}")
        print("  Synthetic Datasets:")
        for d in cat.get("datasets", []):
            if d.get("origin") == "synthetic":
                print(f"    - {d['id']:22s} [{d['count']:4d}]  task={d['task']}  ({d['name']})")

    print(f"\n=== Prompt Registry ===\n  {len(list_prompts())} unified prompts (run `python training/cli.py prompts --list`)")
    return 0


def _cmd_catalog(args: argparse.Namespace) -> int:
    if args.rebuild or not CATALOG_PATH.is_file():
        cat = build_unified_catalog(
            include_synthetic=(not args.real_only),
            write_path=(None if args.no_write else CATALOG_PATH),
        )
        if not args.no_write:
            print(f"Wrote unified catalog -> {CATALOG_PATH} ({CATALOG_PATH.stat().st_size / 1024:.1f} KB)")
    else:
        cat = load_unified_catalog(CATALOG_PATH) or build_unified_catalog(write_path=CATALOG_PATH)

    if args.json:
        summary = {k: v for k, v in cat.items() if k != "items"}
        print(json.dumps(summary, indent=2))
        return 0

    bo = cat.get("by_origin", {})
    print(f"Unified Catalog v{cat.get('version')} — {cat['total_tiles']:,} tiles "
          f"(real={bo.get('real', 0):,}, synthetic={bo.get('synthetic', 0):,})")
    print("\nDatasets:")
    for d in cat.get("datasets", []):
        print(
            f"  [{d['origin']:9s}] {d['id']:24s}  task={d['task']:14s}  "
            f"total={d['count']:4d}  (train={d['train']} val={d['val']} eval={d['eval']})"
        )
    print("\nBrands:")
    for b in cat.get("brands", []):
        print(f"  [{b['origin']:9s}] {b['id']:12s} ({b['name']:20s})  total={b['count']:4d}")
    return 0


def _cmd_prompts(args: argparse.Namespace) -> int:
    if args.show:
        spec = get_prompt(args.show)
        print(f"# {spec.id}  (category={spec.category}, version={spec.version})")
        print(f"# {spec.description}")
        if spec.variables:
            print(f"# variables: {', '.join(spec.variables)}")
        print("-" * 72)
        print(spec.template)
        return 0

    specs = list_prompts(category=args.category)
    for s in specs:
        vars_s = ", ".join(s.variables) if s.variables else "(none)"
        print(f"  {s.id:26s} [{s.category:10s} v{s.version}] vars=({vars_s})")
        print(f"      {s.description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="training/cli.py",
        description="RetroSchem Unified Training, Dataset, Prompt & Catalog CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # status
    s_st = sub.add_parser("status", help="Show active promoted ONNX models, unified catalog totals & prompt count.")
    s_st.set_defaults(func=_cmd_status)

    # catalog
    s_cat = sub.add_parser("catalog", help="Build or inspect the unified real + synthetic training data catalog.")
    s_cat.add_argument("--rebuild", action="store_true", help="Rescan all datasets and rewrite training/catalog.json.")
    s_cat.add_argument("--real-only", action="store_true", help="Exclude synthetic datasets from the build.")
    s_cat.add_argument("--no-write", action="store_true", help="Scan without writing training/catalog.json.")
    s_cat.add_argument("--json", action="store_true", help="Emit summary as JSON.")
    s_cat.set_defaults(func=_cmd_catalog)

    # prompts
    s_pr = sub.add_parser("prompts", help="List or inspect unified Gemini labeling, OCR, transistor & eval prompts.")
    s_pr.add_argument("--list", action="store_true", help="List all registered prompts.")
    s_pr.add_argument("--category", choices=["labeling", "ocr", "transistor", "evaluation"], default=None)
    s_pr.add_argument("--show", metavar="PROMPT_ID", default=None, help="Print full prompt template by ID.")
    s_pr.set_defaults(func=_cmd_prompts)

    # tiles
    s_ti = sub.add_parser("tiles", help="Extract overlapping IC-safe real schematic tiles from schematics/.")
    s_ti.add_argument("--dry-run", action="store_true")
    s_ti.add_argument("extra", nargs=argparse.REMAINDER, help="Pass-through args after `--`.")
    s_ti.set_defaults(func=lambda a: extract_tiles(_strip_dd(a.extra), dry_run=a.dry_run))

    # label
    s_lb = sub.add_parser("label", help="Run Gemini ground-truth labeling or QA.")
    s_lb.add_argument("--target", choices=sorted(LABELING_TARGETS), required=True)
    s_lb.add_argument("--dry-run", action="store_true")
    s_lb.add_argument("extra", nargs=argparse.REMAINDER, help="Pass-through args after `--`.")
    s_lb.set_defaults(func=lambda a: run_labeling(a.target, _strip_dd(a.extra), dry_run=a.dry_run))

    # build-dataset
    s_bd = sub.add_parser("build-dataset", help="Build leak-free training dataset(s) for pose, text, or ocr.")
    s_bd.add_argument("--model", choices=[*sorted(DATASET_BUILDERS), "all"], required=True)
    s_bd.add_argument("--dry-run", action="store_true")
    s_bd.add_argument("extra", nargs=argparse.REMAINDER, help="Pass-through args after `--`.")
    s_bd.set_defaults(func=lambda a: build_dataset(a.model, _strip_dd(a.extra), dry_run=a.dry_run))

    # train
    s_tr = sub.add_parser("train", help="Train (and export ONNX for) pose, text, ocr, or all models.")
    s_tr.add_argument("--model", choices=[*sorted(MODEL_TRAINERS), "all"], required=True)
    s_tr.add_argument("--eval-only", action="store_true", help="Benchmark candidate/active ONNX without retraining.")
    s_tr.add_argument("--dry-run", action="store_true")
    s_tr.add_argument("extra", nargs=argparse.REMAINDER, help="Pass-through args after `--`.")
    s_tr.set_defaults(func=lambda a: train_model(a.model, _strip_dd(a.extra), eval_only=a.eval_only, dry_run=a.dry_run))

    # eval
    s_ev = sub.add_parser("eval", help="Run frozen benchmark evaluation suite(s).")
    s_ev.add_argument("--suite", choices=[*sorted(EVAL_SUITES), "all"], default="golden")
    s_ev.add_argument("--dry-run", action="store_true")
    s_ev.add_argument("extra", nargs=argparse.REMAINDER, help="Pass-through args after `--`.")
    s_ev.set_defaults(func=lambda a: run_eval(a.suite, _strip_dd(a.extra), dry_run=a.dry_run))

    return p


def _strip_dd(extra: List[str]) -> List[str]:
    return extra[1:] if extra and extra[0] == "--" else list(extra)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
