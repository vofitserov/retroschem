#!/usr/bin/env python3
"""
Self-Improving Schematic Layout Evaluation Orchestrator CLI.

Runs an end-to-end evaluation iteration over a manifest subset or explicit tile list:
  1. Extracts a `SchematicModel` on every tile via `extract_schematic_from_gif`.
  2. Renders crisp side-by-side comparison PNGs (`ORIGINAL SCAN` | `GENERATED LAYOUT`).
  3. Evaluates every tile in parallel via Gemini (`gemini-4-neon` / Vertex AI ADC) with
     resumable JSONL persistence and exponential-backoff retries.
  4. Aggregates scores & error taxonomies, computes deltas against a previous iteration
     (`delta_overall`, `delta_ic_pin`, `delta_routing`, `improved: bool`), and writes
     `summary.json` + `report.md` with prioritized model & algorithmic fixes.

Examples:
  # Run Iteration 0 baseline on the 20-tile curated eval subset:
  ./.venv/bin/python training/run_self_improve_layout_loop.py \\
      --iteration iter0_baseline \\
      --manifest training/sources/tiles/manifest.json \\
      --subset gemini_eval_subset \\
      --out training/runs/layout_eval/iter0_baseline/

  # Run Iteration 1 and compare directly against Iteration 0:
  ./.venv/bin/python training/run_self_improve_layout_loop.py \\
      --iteration iter1_crystal_icpin \\
      --manifest training/sources/tiles/manifest.json \\
      --subset gemini_eval_subset \\
      --compare training/runs/layout_eval/iter0_baseline/summary.json \\
      --out training/runs/layout_eval/iter1_crystal_icpin/

  # Quick 3-tile live smoke test on explicit PNG files:
  ./.venv/bin/python training/run_self_improve_layout_loop.py \\
      --iteration smoke_3tiles \\
      --tiles path/to/tile1.png path/to/tile2.png path/to/tile3.png \\
      --out training/runs/layout_eval/smoke_3tiles/
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.recognition.pipeline import recognize
from backend.models import CVOptions
from training.pipeline.gemini_layout_evaluator import (
    DEFAULT_GEMINI_LOCATION,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_PROJECT,
    DEFAULT_TIMEOUT_MS,
    compare_eval_summaries,
    evaluate_batch_with_gemini,
    format_eval_report_markdown,
    render_layout_comparison_png,
)


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    image_path: Path
    brand: str = ""
    stage: str = ""


def _infer_brand_from_tile_id(tile_id: str) -> str:
    low = tile_id.lower()
    for br in ("toshiba", "pioneer", "yamaha", "marantz", "sansui", "kenwood", "sony", "technics", "vintage"):
        if br in low:
            return br
    return "unknown"


def _find_main_repo_root(repo_root: Path) -> Optional[Path]:
    """If running inside a git worktree, return the parent main repo checkout path."""
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        try:
            txt = git_entry.read_text(encoding="utf-8").strip()
            if txt.startswith("gitdir:"):
                gitdir = Path(txt.split(":", 1)[1].strip())
                # <main>/.git/worktrees/<name> -> <main>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    return gitdir.parent.parent.parent
        except Exception:
            pass
    return None


def _resolve_tile_image_path(
    raw_path: str,
    *,
    manifest_dir: Optional[Path] = None,
    image_root: Optional[Path] = None,
) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.is_file():
        return p

    candidates: List[Path] = []
    if image_root is not None:
        candidates.append(image_root / raw_path)
        candidates.append(image_root / p.name)
    if manifest_dir is not None:
        candidates.append(manifest_dir / raw_path)
        candidates.append(manifest_dir / "images" / p.name)
    candidates.append(_REPO_ROOT / raw_path)

    main_root = _find_main_repo_root(_REPO_ROOT)
    if main_root is not None:
        if manifest_dir is not None:
            try:
                rel_mdir = manifest_dir.resolve().relative_to(_REPO_ROOT.resolve())
                candidates.append(main_root / rel_mdir / raw_path)
                candidates.append(main_root / rel_mdir / "images" / p.name)
            except ValueError:
                pass
        candidates.append(main_root / raw_path)

    for c in candidates:
        if c.is_file():
            return c.resolve()

    raise FileNotFoundError(
        f"Could not locate tile image '{raw_path}'. Searched: {[str(c) for c in candidates[:6]]}"
    )


def load_tiles_from_manifest(
    manifest_path: Union[Path, str],
    *,
    subset: Optional[str] = None,
    tile_ids: Optional[Sequence[str]] = None,
    max_tiles: Optional[int] = None,
    image_root: Optional[Union[Path, str]] = None,
) -> List[TileSpec]:
    """
    Load evaluation tiles from a JSON manifest (supporting `training/sources/tiles/manifest.json`
    and `multi_brand_tiles/manifest.json`).

    Supports subset selection via:
      - top-level list `manifest[subset]` (list of tile_ids or tile dicts),
      - top-level dict `manifest["subsets"][subset]`,
      - per-tile boolean flag `tile[subset]` / `tile["in_" + subset]` / `subset in tile["subsets"]`,
      - `tile["split"] == subset` (e.g. `val`, `train`),
      - or `subset in (None, "", "all")`.
    """
    mpath = Path(manifest_path).resolve()
    manifest_dir = mpath.parent
    img_root_p = Path(image_root).resolve() if image_root is not None else None
    data = json.loads(mpath.read_text(encoding="utf-8"))

    all_tiles: List[Dict[str, Any]] = list(data.get("tiles") or [])
    by_id: Dict[str, Dict[str, Any]] = {str(t["tile_id"]): t for t in all_tiles if isinstance(t, dict) and t.get("tile_id")}

    selected_entries: List[Dict[str, Any]] = []
    sub = (subset or "").strip()

    if not sub or sub.lower() == "all":
        selected_entries = all_tiles
    elif isinstance(data.get(sub), list):
        for item in data[sub]:
            if isinstance(item, str) and item in by_id:
                selected_entries.append(by_id[item])
            elif isinstance(item, dict):
                tid = str(item.get("tile_id") or "")
                if tid and tid in by_id and not item.get("image_path"):
                    selected_entries.append(by_id[tid])
                else:
                    selected_entries.append(item)
    elif isinstance((data.get("subsets") or {}).get(sub), list):
        for item in data["subsets"][sub]:
            if isinstance(item, str) and item in by_id:
                selected_entries.append(by_id[item])
            elif isinstance(item, dict):
                selected_entries.append(item)
    else:
        for t in all_tiles:
            if not isinstance(t, dict):
                continue
            if (
                t.get(sub) is True
                or t.get(f"in_{sub}") is True
                or (isinstance(t.get("subsets"), list) and sub in t["subsets"])
                or str(t.get("split") or "").lower() == sub.lower()
            ):
                selected_entries.append(t)

    if tile_ids:
        wanted = {str(tid).strip() for tid in tile_ids if str(tid).strip()}
        selected_entries = [t for t in selected_entries if str(t.get("tile_id") or "") in wanted]

    specs: List[TileSpec] = []
    seen: set[str] = set()
    for entry in selected_entries:
        tid = str(entry.get("tile_id") or Path(str(entry.get("image_path") or "")).stem)
        if not tid or tid in seen:
            continue
        seen.add(tid)
        raw_img = str(entry.get("image_path") or entry.get("path") or f"images/{tid}.png")
        resolved = _resolve_tile_image_path(raw_img, manifest_dir=manifest_dir, image_root=img_root_p)
        brand = str(entry.get("brand") or _infer_brand_from_tile_id(tid))
        stage = str(entry.get("stage") or "")
        specs.append(TileSpec(tile_id=tid, image_path=resolved, brand=brand, stage=stage))
        if max_tiles is not None and len(specs) >= max_tiles:
            break

    return specs


def load_tiles_from_paths(
    paths: Sequence[Union[Path, str]],
    *,
    max_tiles: Optional[int] = None,
) -> List[TileSpec]:
    specs: List[TileSpec] = []
    for raw in paths:
        p = _resolve_tile_image_path(str(raw))
        tid = p.stem
        specs.append(TileSpec(tile_id=tid, image_path=p, brand=_infer_brand_from_tile_id(tid)))
        if max_tiles is not None and len(specs) >= max_tiles:
            break
    return specs


def _load_comparison_summary(compare_path: Union[Path, str]) -> Tuple[Dict[str, Any], str]:
    p = Path(compare_path)
    if p.is_dir():
        p = p / "summary.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    label = str(data.get("iteration") or p.parent.name)
    return data, label


def run_layout_eval_iteration(
    tile_specs: Sequence[TileSpec],
    *,
    iteration: str,
    out_dir: Union[Path, str],
    compare_path: Optional[Union[Path, str]] = None,
    workers: int = 5,
    model: str = DEFAULT_GEMINI_MODEL,
    project: str = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
    force: bool = False,
    render_only: bool = False,
    cv_options: Optional[CVOptions] = None,
    extractor_fn: Optional[Callable[[bytes, str], Dict[str, Any]]] = None,
    eval_fn: Optional[Callable[[bytes, str], Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute a full layout evaluation round on `tile_specs`:
      1. Extract schematic per tile (`extract_schematic_from_gif` or injected `extractor_fn`).
      2. Render & save side-by-side comparison PNGs under `<out_dir>/comparisons/`.
      3. Run batched Gemini evaluation with resumable `<out_dir>/results.jsonl`.
      4. Compute aggregate summary + optional delta comparison against `compare_path`.
      5. Write `<out_dir>/summary.json` and `<out_dir>/report.md`.
    """
    t_start = time.perf_counter()
    out_path = Path(out_dir)
    comp_dir = out_path / "comparisons"
    out_path.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    if not tile_specs:
        raise ValueError("No tiles selected for layout evaluation!")

    extract_cb = extractor_fn or (
        lambda raw_bytes, fname: recognize(raw_bytes, filename=fname, options=cv_options)
    )

    if verbose:
        print(
            f"=== LAYOUT EVAL ITERATION: {iteration} ({len(tile_specs)} tiles, model={model}) ===",
            flush=True,
        )

    batch_items: List[Dict[str, Any]] = []
    extract_times_ms: List[float] = []

    for idx, spec in enumerate(tile_specs, start=1):
        t0 = time.perf_counter()
        raw_bytes = spec.image_path.read_bytes()
        extracted = extract_cb(raw_bytes, spec.image_path.name)
        sch = extracted.schematic if hasattr(extracted, "schematic") else extracted["schematic"]
        meta = extracted.meta if hasattr(extracted, "meta") else extracted.get("meta")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        extract_times_ms.append(dt_ms)

        png_out = comp_dir / f"{spec.tile_id}.png"
        png_bytes = render_layout_comparison_png(
            raw_bytes,
            sch,
            tile_id=spec.tile_id,
            output_path=png_out,
            panel_max_dim=panel_max_dim,
            theme=theme,
            include_overlay=include_overlay,
        )

        if verbose:
            n_c = len(sch.components) if hasattr(sch, "components") else len(sch.get("components", []))
            n_w = len(sch.wires) if hasattr(sch, "wires") else len(sch.get("wires", []))
            print(
                f"  [extract+render {idx:2d}/{len(tile_specs)}] {spec.tile_id:42s} "
                f"comps={n_c:2d} wires={n_w:3d} ({dt_ms:.0f}ms) -> {png_out.name}",
                flush=True,
            )

        batch_items.append(
            {
                "tile_id": spec.tile_id,
                "brand": spec.brand,
                "stage": spec.stage,
                "original_image": raw_bytes,
                "schematic": sch,
                "meta": meta,
                "comparison_png_bytes": png_bytes,
                "comparison_png_path": str(png_out),
            }
        )

    if render_only:
        payload = {
            "iteration": iteration,
            "mode": "render_only",
            "tiles_rendered": len(batch_items),
            "mean_extract_ms": round(sum(extract_times_ms) / max(1, len(extract_times_ms)), 1),
            "comparisons_dir": str(comp_dir),
            "comparison_pngs": [it["comparison_png_path"] for it in batch_items],
        }
        (out_path / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    jsonl_path = out_path / "results.jsonl"

    def _on_progress(done: int, total: int, rec: Dict[str, Any]) -> None:
        if not verbose:
            return
        if rec.get("status") == "ok":
            ic_s = f"{rec['ic_pin_accuracy_score']:.0f}" if rec.get("ic_pin_accuracy_score") is not None else "n/a"
            print(
                f"  [gemini {done:2d}/{total}] {rec['tile_id']:42s} "
                f"overall={rec['overall_layout_score']:5.1f} "
                f"comp={rec['component_accuracy_score']:5.1f} "
                f"ic_pin={ic_s:>4s} "
                f"wire={rec['wire_routing_score']:5.1f} "
                f"lbl={rec['labeling_score']:5.1f} "
                f"({rec.get('elapsed_s', 0.0):.1f}s)",
                flush=True,
            )
        else:
            print(
                f"  [gemini {done:2d}/{total}] ERROR {rec['tile_id']}: {rec.get('error')}",
                flush=True,
            )

    batch_out = evaluate_batch_with_gemini(
        batch_items,
        jsonl_path=jsonl_path,
        workers=workers,
        force=force,
        eval_fn=eval_fn,
        model=model,
        project=project,
        location=location,
        thinking_level=thinking_level,
        max_retries=max_retries,
        timeout_ms=timeout_ms,
        panel_max_dim=panel_max_dim,
        theme=theme,
        include_overlay=include_overlay,
        progress_cb=_on_progress,
    )

    results = batch_out["results"]
    summary = batch_out["summary"]

    comparison: Optional[Dict[str, Any]] = None
    compare_label: Optional[str] = None
    if compare_path is not None:
        prev_data, compare_label = _load_comparison_summary(compare_path)
        comparison = compare_eval_summaries(prev_data, summary)

    wall_s = round(time.perf_counter() - t_start, 2)
    full_summary: Dict[str, Any] = {
        "iteration": iteration,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "project": project,
        "wall_seconds": wall_s,
        "mean_extract_ms": round(sum(extract_times_ms) / max(1, len(extract_times_ms)), 1),
        "out_dir": str(out_path),
        "comparisons_dir": str(comp_dir),
        "results_jsonl": str(jsonl_path),
        "summary": summary,
        "comparison": comparison,
        "compared_against": compare_label,
    }

    summary_path = out_path / "summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_md = format_eval_report_markdown(
        iteration,
        summary,
        results,
        comparison=comparison,
        compare_label=compare_label,
    )
    report_path = out_path / "report.md"
    report_path.write_text(report_md, encoding="utf-8")

    if verbose:
        print("\n" + "=" * 88)
        print(
            f"SUMMARY [{iteration}] | {summary['tiles_ok']}/{summary['tiles_total']} OK | "
            f"wall={wall_s:.1f}s | extract={full_summary['mean_extract_ms']:.0f}ms/tile"
        )
        print(
            f"  Overall={summary['mean_overall_score']} | Comp={summary['mean_component_score']} | "
            f"IC_Pin={summary['mean_ic_pin_score']} (n={summary['ic_tiles_evaluated']}) | "
            f"Routing={summary['mean_routing_score']} | Labeling={summary['mean_labeling_score']}"
        )
        ec = summary["error_counts"]
        print(
            f"  Errors={ec['total']} (missing={ec['missing_components']}, wrong={ec['wrong_components']}, "
            f"ic_pin={ec['ic_pin_errors']}, wire={ec['wire_routing_errors']}, label={ec['label_errors']})"
        )
        if comparison is not None:
            print(
                f"  Delta vs {compare_label}: improved={comparison['improved']} | "
                f"overall={comparison['delta_overall']} | ic_pin={comparison['delta_ic_pin']} | "
                f"routing={comparison['delta_routing']} | errors={comparison['error_deltas']['total']:+d}"
            )
        print(f"  Artifacts: {summary_path} | {report_path}")
        print("=" * 88, flush=True)

    return full_summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a Gemini API schematic layout evaluation iteration and compute deltas vs baseline."
    )
    parser.add_argument("--iteration", required=True, help="Iteration name (e.g. iter0_baseline, iter1_crystal).")
    parser.add_argument("--manifest", default=None, help="Path to tile manifest JSON (e.g. training/sources/tiles/manifest.json).")
    parser.add_argument(
        "--subset",
        default="gemini_eval_subset",
        help="Subset or split name inside manifest (default: gemini_eval_subset; or val/train/all).",
    )
    parser.add_argument(
        "--tiles",
        nargs="+",
        default=None,
        help="Explicit image paths (when --manifest is omitted) or tile_id filters (when --manifest is given).",
    )
    parser.add_argument("--image-root", default=None, help="Optional root directory to resolve relative manifest image paths.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Optional cap on number of tiles evaluated.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory (defaults to training/runs/layout_eval/<iteration>/).",
    )
    parser.add_argument(
        "--compare",
        default=None,
        help="Path to previous iteration's summary.json (or its output directory) for delta comparison.",
    )
    parser.add_argument("--workers", type=int, default=5, help="Parallel Gemini API ThreadPool workers (default: 5).")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL, help=f"Gemini model name (default: {DEFAULT_GEMINI_MODEL}).")
    parser.add_argument("--project", default=DEFAULT_GEMINI_PROJECT, help=f"GCP Vertex AI project (default: {DEFAULT_GEMINI_PROJECT}).")
    parser.add_argument("--location", default=DEFAULT_GEMINI_LOCATION, help=f"Vertex AI location (default: {DEFAULT_GEMINI_LOCATION}).")
    parser.add_argument("--thinking-level", default="MEDIUM", help="Gemini thinking level: LOW, MEDIUM, HIGH, or empty to disable.")
    parser.add_argument("--max-retries", type=int, default=4, help="Max Gemini API retry attempts per tile.")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS, help="Per-call HTTP timeout in ms.")
    parser.add_argument("--panel-max-dim", type=int, default=1280, help="Max width/height in px per comparison panel.")
    parser.add_argument("--theme", choices=("light", "dark"), default="light", help="Generated layout canvas theme.")
    parser.add_argument("--include-overlay", action="store_true", help="Append a 3rd ghost alignment overlay panel.")
    parser.add_argument("--force", action="store_true", help="Ignore existing results.jsonl and re-evaluate all tiles.")
    parser.add_argument("--render-only", action="store_true", help="Extract & render comparison PNGs only (skip Gemini calls).")
    args = parser.parse_args(argv)

    out_dir = Path(args.out) if args.out else (_REPO_ROOT / "training" / "runs" / "layout_eval" / args.iteration)

    if args.manifest:
        # Allow comma-separated or space-separated tile_id filters when --manifest is provided
        tid_filters: Optional[List[str]] = None
        if args.tiles:
            tid_filters = []
            for tok in args.tiles:
                tid_filters.extend(p.strip() for p in tok.split(",") if p.strip())
        tile_specs = load_tiles_from_manifest(
            args.manifest,
            subset=args.subset,
            tile_ids=tid_filters,
            max_tiles=args.max_tiles,
            image_root=args.image_root,
        )
    elif args.tiles:
        tile_specs = load_tiles_from_paths(args.tiles, max_tiles=args.max_tiles)
    else:
        parser.error("Provide either --manifest <manifest.json> or --tiles <img1.png ...>.")

    run_layout_eval_iteration(
        tile_specs,
        iteration=args.iteration,
        out_dir=out_dir,
        compare_path=args.compare,
        workers=args.workers,
        model=args.model,
        project=args.project,
        location=args.location,
        thinking_level=args.thinking_level,
        max_retries=args.max_retries,
        timeout_ms=args.timeout_ms,
        panel_max_dim=args.panel_max_dim,
        theme=args.theme,
        include_overlay=args.include_overlay,
        force=args.force,
        render_only=args.render_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
