#!/usr/bin/env python3
"""Command-line interface for running the RetroSchem schematic recognition pipeline.

Runs the full offline recognition pipeline (Stages 0-8: scan conditioning,
adaptive tiling, YOLOv11n-pose symbol detection, OCR & wire-preserving text
removal, 6-channel neural wire field, crossing-aware wire tracing, 16-unit
grid routing, semantic labeling, ERC validation, and CAD/SPICE export) directly
from the command line without starting the web server.

Examples:
    ./.venv/bin/python run_pipeline.py schematics/esp_p06-f0.gif -o out/
    ./.venv/bin/python run_pipeline.py schematics/pioneer_sx550.png -o out/sx550 --workers 4
    ./.venv/bin/python run_pipeline.py schematics/esp_p06-f0.gif --formats all --autofix
    ./.venv/bin/python run_pipeline.py schematics/ -o out/batch --json-summary
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import io
import json
import logging
from pathlib import Path
import re
import sys
import time
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
)
DEFAULT_FORMATS: Tuple[str, ...] = ("asc", "cir", "json", "svg")
ALL_FORMATS: Tuple[str, ...] = ("asc", "cir", "json", "svg", "erc", "meta", "previews")
VALID_FORMATS: frozenset[str] = frozenset(ALL_FORMATS + ("zip", "all"))


def _safe_stem(path: Path) -> str:
    """Return a filesystem-safe stem matching RetroSchem export conventions."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")
    return cleaned or "schematic"


def parse_formats(raw: str) -> Set[str]:
    """Parse a comma-separated list of output formats into a validated set."""
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("At least one format must be specified for --formats.")
    unknown = [tok for tok in tokens if tok not in VALID_FORMATS]
    if unknown:
        choices = ", ".join(sorted(VALID_FORMATS))
        raise ValueError(f"Unsupported format(s): {', '.join(unknown)} (valid: {choices})")
    resolved: Set[str] = set()
    for tok in tokens:
        if tok == "all":
            resolved.update(ALL_FORMATS)
        else:
            resolved.add(tok)
    return resolved


def collect_input_images(paths: Sequence[str], *, recursive: bool = False) -> List[Path]:
    """Resolve input files and directories into an ordered deduplicated list of images."""
    found: List[Path] = []
    seen: Set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(p)

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")
        if p.is_file():
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise ValueError(f"Unsupported image extension for {p}: expected one of {exts}")
            _add(p)
        elif p.is_dir():
            iterator: Iterable[Path] = p.rglob("*") if recursive else p.iterdir()
            dir_imgs = sorted(
                (child for child in iterator if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS),
                key=lambda item: str(item),
            )
            if not dir_imgs:
                raise FileNotFoundError(f"No supported schematic images found in directory: {p}")
            for child in dir_imgs:
                _add(child)
        else:
            raise FileNotFoundError(f"Input path is neither a file nor a directory: {raw}")

    return found


def build_pipeline_inputs(args: argparse.Namespace) -> Tuple[Any, Any, Optional[int]]:
    """Construct validated `CVOptions`, `PipelineConfig`, and `max_workers` from CLI args."""
    from backend.models import CVOptions
    from backend.recognition.core.config import PipelineConfig

    crop_x = crop_y = crop_w = crop_h = None
    if args.crop is not None:
        crop_x, crop_y, crop_w, crop_h = (float(v) for v in args.crop)
        if not (0.0 <= crop_x < 1.0 and 0.0 <= crop_y < 1.0 and crop_w > 0.02 and crop_h > 0.02):
            raise ValueError(
                "--crop X Y W H expects normalized coordinates with 0 <= X,Y < 1 and W,H > 0.02."
            )
        if crop_x + crop_w > 1.0001 or crop_y + crop_h > 1.0001:
            raise ValueError("--crop region extends past 1.0 (ensure X+W <= 1.0 and Y+H <= 1.0).")

    options = CVOptions(
        threshold_offset=args.threshold_offset,
        denoise_strength=args.denoise_strength,
        min_wire_length=args.min_wire_length,
        gap_bridge=args.gap_bridge,
        auto_deskew=not args.no_deskew,
        enable_ocr=not args.no_ocr,
        use_vision_model=not args.no_vision_model,
        grid_scale=args.grid_scale,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
        normalize_symbol_scale=args.normalize_symbol_scale,
    )

    cfg = PipelineConfig.from_options(
        options,
        strict=(True if args.strict else None),
    )

    updates: Dict[str, Any] = {}
    if args.wire_field is not None:
        updates["wire_field_mode"] = args.wire_field
    if args.neural_outlines is not None:
        updates["neural_outlines_mode"] = args.neural_outlines
    if args.large_sheet_min_px is not None:
        updates["large_sheet_min_px"] = args.large_sheet_min_px
    if args.workers is not None:
        updates["tiled_workers"] = args.workers

    tile_min = args.tile_min if args.tile_min is not None else cfg.tile_min_px
    tile_max = args.tile_max if args.tile_max is not None else cfg.tile_max_px
    if args.tile_min is not None and args.tile_max is None and tile_min > tile_max:
        tile_max = tile_min
    elif args.tile_max is not None and args.tile_min is None and tile_max < tile_min:
        tile_min = tile_max
    if tile_min != cfg.tile_min_px:
        updates["tile_min_px"] = tile_min
    if tile_max != cfg.tile_max_px:
        updates["tile_max_px"] = tile_max

    if updates:
        cfg = replace(cfg, **updates)

    max_workers: Optional[int] = args.workers if (args.workers is not None and args.workers > 0) else None
    return options, cfg, max_workers


def _resolve_target_dirs(
    images: Sequence[Path],
    output_dir: Optional[str],
    *,
    is_batch: bool,
) -> List[Path]:
    """Choose collision-free output directories for each input image."""
    base = Path(output_dir) if output_dir else Path("output")
    if not is_batch and output_dir is not None:
        return [base]

    used: Dict[str, int] = {}
    targets: List[Path] = []
    for img in images:
        stem = _safe_stem(img)
        count = used.get(stem, 0)
        used[stem] = count + 1
        subdir = stem if count == 0 else f"{stem}_{count + 1}"
        targets.append(base / subdir)
    return targets


def _build_bundle_zip_bytes(
    *,
    stem: str,
    title: str,
    asc_text: str,
    asy_files: Dict[str, str],
    cir_text: str,
    sch_json: str,
    vector_svg: str,
) -> bytes:
    """Assemble a self-contained ZIP archive matching the storefront download bundle."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{stem}.asc", asc_text.encode("utf-8"))
        for fname, content in sorted(asy_files.items()):
            zf.writestr(Path(fname).name, content.encode("utf-8"))
        zf.writestr(f"{stem}.cir", cir_text.encode("utf-8"))
        zf.writestr(f"{stem}_schematic.json", sch_json.encode("utf-8"))
        zf.writestr(f"{stem}.svg", vector_svg.encode("utf-8"))
        asy_lines = "".join(
            f"  - {Path(fname).name} (LTspice custom symbol — keep alongside {stem}.asc)\n"
            for fname in sorted(asy_files)
        )
        zf.writestr(
            "README.txt",
            (
                "RetroSchem Converted Schematic Bundle\n"
                f"Title: {title}\n"
                "Files included:\n"
                f"  - {stem}.asc (LTspice IV/XVII/24 Version 4 schematic)\n"
                f"{asy_lines}"
                f"  - {stem}.cir (SPICE netlist)\n"
                f"  - {stem}_schematic.json (Structured components & pin-net graph)\n"
                f"  - {stem}.svg (Clean vector primitives)\n"
            ).encode("utf-8"),
        )
    return buf.getvalue()


def process_image(
    image_path: Path,
    target_dir: Optional[Path],
    *,
    formats: Set[str],
    options: Any,
    config: Any,
    max_workers: Optional[int],
    autofix: bool = False,
    sim_directive: Optional[str] = None,
    title_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the recognition pipeline on one image and write requested export artifacts."""
    from backend.common.image_headers import decode_data_url_bytes
    from backend.erc_validator import auto_fix_schematic, run_erc
    from backend.ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
    from backend.netlist import extract_topology, generate_spice_netlist
    from backend.recognition.pipeline import recognize

    t0 = time.perf_counter()
    raw_bytes = image_path.read_bytes()
    rec = recognize(
        raw_bytes,
        filename=image_path.name,
        options=options,
        config=config,
        max_workers=max_workers,
    )

    sch = rec.schematic
    if title_override:
        sch = sch.model_copy(update={"title": title_override})

    autofix_changes: List[str] = []
    if autofix:
        sch, autofix_changes = auto_fix_schematic(sch)

    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    elapsed_s = time.perf_counter() - t0

    stem = _safe_stem(image_path)
    written: List[str] = []

    if target_dir is not None and formats:
        target_dir.mkdir(parents=True, exist_ok=True)
        need_asc = "asc" in formats or "zip" in formats
        need_cir = "cir" in formats or "zip" in formats
        need_json = "json" in formats or "zip" in formats

        asc_text = export_ltspice_asc(sch, sim_directive=sim_directive) if need_asc else ""
        asy_files = export_ltspice_asy_files(sch) if need_asc else {}
        directives = [sim_directive] if sim_directive else None
        cir_text = generate_spice_netlist(sch, topo, analysis_directives=directives) if need_cir else ""
        sch_json = json.dumps(sch.model_dump(), indent=2) if need_json else ""
        vector_svg = str(rec.vector_svg or "")

        if "asc" in formats:
            asc_path = target_dir / f"{stem}.asc"
            asc_path.write_text(asc_text, encoding="utf-8")
            written.append(str(asc_path))
            for fname, asy_content in sorted(asy_files.items()):
                safe_asy = Path(fname).name
                if safe_asy.endswith(".asy"):
                    asy_path = target_dir / safe_asy
                    asy_path.write_text(asy_content, encoding="utf-8")
                    written.append(str(asy_path))

        if "cir" in formats:
            cir_path = target_dir / f"{stem}.cir"
            cir_path.write_text(cir_text, encoding="utf-8")
            written.append(str(cir_path))

        if "json" in formats:
            json_path = target_dir / f"{stem}.json"
            json_path.write_text(sch_json, encoding="utf-8")
            written.append(str(json_path))

        if "svg" in formats:
            svg_path = target_dir / f"{stem}.svg"
            svg_path.write_text(vector_svg, encoding="utf-8")
            written.append(str(svg_path))

        if "erc" in formats:
            erc_path = target_dir / f"{stem}_erc.json"
            erc_path.write_text(json.dumps(erc.model_dump(), indent=2), encoding="utf-8")
            written.append(str(erc_path))

        if "meta" in formats:
            meta_payload = {
                "meta": rec.meta,
                "ocr_tokens": rec.ocr_tokens,
                "vector_summary": rec.vector_summary,
                "autofix_changes": autofix_changes,
            }
            meta_path = target_dir / f"{stem}_meta.json"
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            written.append(str(meta_path))

        if "previews" in formats and rec.previews:
            prev_dir = target_dir / "previews"
            prev_dir.mkdir(parents=True, exist_ok=True)
            for layer_name, data_url in sorted(rec.previews.items()):
                png_bytes = decode_data_url_bytes(data_url)
                if png_bytes:
                    prev_path = prev_dir / f"{layer_name}.png"
                    prev_path.write_bytes(png_bytes)
                    written.append(str(prev_path))

        if "zip" in formats:
            zip_bytes = _build_bundle_zip_bytes(
                stem=stem,
                title=sch.title,
                asc_text=asc_text,
                asy_files=asy_files,
                cir_text=cir_text,
                sch_json=sch_json,
                vector_svg=vector_svg,
            )
            zip_path = target_dir / f"{stem}_bundle.zip"
            zip_path.write_bytes(zip_bytes)
            written.append(str(zip_path))

    meta = rec.meta or {}
    return {
        "input": str(image_path),
        "title": sch.title,
        "output_dir": str(target_dir) if target_dir is not None else None,
        "elapsed_s": round(elapsed_s, 3),
        "tiled": bool(meta.get("large_sheet_tiled")),
        "components": len(sch.components),
        "wires": len(sch.wires),
        "junctions": len(sch.junctions),
        "nets": erc.node_count,
        "ocr_tokens": len(rec.ocr_tokens or []),
        "erc": {
            "valid": erc.valid,
            "errors": erc.error_count,
            "warnings": erc.warning_count,
            "info": erc.info_count,
        },
        "autofix_changes": autofix_changes,
        "degraded": list(meta.get("degraded") or []),
        "stage_timings_s": dict(meta.get("stage_timings_s") or {}),
        "files": written,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `run_pipeline.py`."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description=(
            "Run the RetroSchem offline schematic recognition pipeline on one or more "
            "vintage circuit images and export LTspice (.asc/.asy), SPICE (.cir), JSON, and SVG."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./.venv/bin/python run_pipeline.py schematics/esp_p06-f0.gif -o out/\n"
            "  ./.venv/bin/python run_pipeline.py schematics/pioneer_sx550.png -o out/sx550 --workers 4\n"
            "  ./.venv/bin/python run_pipeline.py schematics/esp_p06-f0.gif --formats all --autofix\n"
            "  ./.venv/bin/python run_pipeline.py schematics/ -o out/batch --json-summary\n"
            "\n"
            "Exit codes:\n"
            "  0  All schematics converted successfully\n"
            "  1  Input, configuration, or pipeline error (including --strict degradations)\n"
            "  2  Conversion succeeded, but ERC reported errors with --fail-on-erc\n"
        ),
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input schematic image file(s) or directory(ies) (.png, .jpg, .gif, .bmp, .webp, .tif).",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan input directories for schematic images.",
    )

    out_group = parser.add_argument_group("Output & Export Options")
    out_group.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help=(
            "Directory for output files. Single image writes directly into this folder "
            "(defaults to output/<stem>/ when omitted); batch runs create <output-dir>/<stem>/."
        ),
    )
    out_group.add_argument(
        "-f",
        "--formats",
        default=",".join(DEFAULT_FORMATS),
        help=(
            "Comma-separated output formats: asc, cir, json, svg, erc, meta, previews, zip, all "
            f"(default: {','.join(DEFAULT_FORMATS)}). Custom .asy symbols are written with asc."
        ),
    )
    out_group.add_argument(
        "--title",
        default=None,
        help="Override schematic title metadata (single-image runs).",
    )
    out_group.add_argument(
        "--sim-directive",
        default=None,
        help="SPICE analysis directive embedded in .asc and .cir exports (e.g. '.op' or '.tran 0 5m 0 10u').",
    )
    out_group.add_argument(
        "--autofix",
        action="store_true",
        help="Apply automatic ERC repairs before writing exports.",
    )
    out_group.add_argument(
        "--fail-on-erc",
        action="store_true",
        help="Exit with code 2 if Electrical Rule Checks report any errors.",
    )
    out_group.add_argument(
        "--no-write",
        action="store_true",
        help="Run recognition and ERC without writing output files to disk.",
    )
    out_group.add_argument(
        "--json-summary",
        action="store_true",
        help="Emit a machine-readable JSON summary to stdout.",
    )

    cv_group = parser.add_argument_group("Scan & Vision Options")
    cv_group.add_argument(
        "--crop",
        nargs=4,
        type=float,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional normalized ROI crop in [0.0, 1.0] fractions (X Y W H).",
    )
    cv_group.add_argument("--no-deskew", action="store_true", help="Disable automatic Stage 1 deskew.")
    cv_group.add_argument("--no-ocr", action="store_true", help="Disable Stage 2/7 OCR text recognition.")
    cv_group.add_argument(
        "--no-vision-model",
        action="store_true",
        help="Disable ONNX vision models and fall back to classical CV detectors.",
    )
    cv_group.add_argument(
        "--normalize-symbol-scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force-enable or disable NN-probed symbol-scale normalization on single-tile inputs.",
    )
    cv_group.add_argument("--threshold-offset", type=int, default=12, help="Adaptive threshold C offset (default: 12).")
    cv_group.add_argument(
        "--denoise-strength",
        type=int,
        choices=(0, 1, 2, 3),
        default=1,
        help="Median/morph despeckle strength 0..3 (default: 1).",
    )
    cv_group.add_argument("--min-wire-length", type=int, default=22, help="Minimum wire run in pixels (default: 22).")
    cv_group.add_argument("--gap-bridge", type=int, default=6, help="Scan gap bridging radius in pixels (default: 6).")
    cv_group.add_argument("--grid-scale", type=float, default=1.0, help="Multiplier for 16-unit schematic grid scale (default: 1.0).")

    tile_group = parser.add_argument_group("Tiling, Neural Field & Strict Mode (override RETROSCHEM_* env vars)")
    tile_group.add_argument(
        "--wire-field",
        choices=("auto", "on", "off"),
        default=None,
        help="6-channel neural wire_field.onnx cost fusion mode (env: RETROSCHEM_WIRE_FIELD).",
    )
    tile_group.add_argument(
        "--neural-outlines",
        choices=("auto", "on", "off"),
        default=None,
        help="Channel-5 neural non-wire outline suppression mode (env: RETROSCHEM_NEURAL_OUTLINES).",
    )
    tile_group.add_argument(
        "--tile-min",
        type=int,
        default=None,
        help="Minimum adaptive tile side in pixels (default: 1024; env: RETROSCHEM_TILED_MIN).",
    )
    tile_group.add_argument(
        "--tile-max",
        type=int,
        default=None,
        help="Maximum adaptive tile side in pixels (default: 1344; env: RETROSCHEM_TILED_MAX).",
    )
    tile_group.add_argument(
        "--large-sheet-min-px",
        type=int,
        default=None,
        help="Sheet dimension threshold above which adaptive multi-tile mode activates (default: 2200).",
    )
    tile_group.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker threads for parallel tile perception (0 = auto; env: RETROSCHEM_TILED_WORKERS).",
    )
    tile_group.add_argument(
        "--strict",
        action="store_true",
        help="Raise immediately on any recoverable stage degradation (env: RETROSCHEM_STRICT=1).",
    )

    log_group = parser.add_argument_group("Logging")
    log_group.add_argument("-q", "--quiet", action="store_true", help="Suppress human-readable progress output.")
    log_group.add_argument("-v", "--verbose", action="store_true", help="Enable detailed stage INFO/DEBUG logs.")
    return parser


def _print_human_summary(item: Dict[str, Any]) -> None:
    """Format a concise per-schematic recognition summary to stdout."""
    erc = item["erc"]
    mode = "tiled" if item["tiled"] else "single-tile"
    erc_tag = "PASS" if erc["valid"] else f"FAIL ({erc['errors']} err)"
    print(
        f"[ok] {item['input']} ({mode}, {item['elapsed_s']:.2f}s)\n"
        f"     components={item['components']}  wires={item['wires']}  "
        f"junctions={item['junctions']}  nets={item['nets']}  ocr={item['ocr_tokens']}\n"
        f"     ERC={erc_tag} (warnings={erc['warnings']}, info={erc['info']})"
    )
    if item["autofix_changes"]:
        print(f"     autofix: {len(item['autofix_changes'])} repair(s) applied")
    if item["degraded"]:
        print(f"     degraded stages: {len(item['degraded'])}")
    if item["output_dir"] is not None:
        print(f"     output: {item['output_dir']} ({len(item['files'])} file(s))")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning POSIX exit code (0=ok, 1=error, 2=ERC failure)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    log_level = logging.DEBUG if args.verbose else (logging.ERROR if args.quiet else logging.WARNING)
    logging.basicConfig(level=log_level, format="%(levelname)s %(name)s: %(message)s")

    try:
        formats = set() if args.no_write else parse_formats(args.formats)
        images = collect_input_images(args.inputs, recursive=args.recursive)
        options, config, max_workers = build_pipeline_inputs(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    is_batch = len(images) > 1 or any(Path(raw).is_dir() for raw in args.inputs)
    if args.title and is_batch:
        print("Error: --title can only be used when processing a single image.", file=sys.stderr)
        return 1

    target_dirs: List[Optional[Path]] = (
        [None] * len(images)
        if args.no_write
        else list(_resolve_target_dirs(images, args.output_dir, is_batch=is_batch))
    )

    results: List[Dict[str, Any]] = []
    had_runtime_error = False
    had_erc_error = False

    for img_path, out_dir in zip(images, target_dirs):
        try:
            summary = process_image(
                img_path,
                out_dir,
                formats=formats,
                options=options,
                config=config,
                max_workers=max_workers,
                autofix=args.autofix,
                sim_directive=args.sim_directive,
                title_override=args.title,
            )
            results.append(summary)
            if not summary["erc"]["valid"]:
                had_erc_error = True
            if not args.quiet and not args.json_summary:
                _print_human_summary(summary)
        except Exception as exc:
            had_runtime_error = True
            results.append({"input": str(img_path), "error": f"{type(exc).__name__}: {exc}"})
            print(f"[error] {img_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            if args.verbose:
                import traceback

                traceback.print_exc()

    if args.json_summary:
        payload: Any = results[0] if len(results) == 1 else {"results": results}
        print(json.dumps(payload, indent=2))

    if had_runtime_error:
        return 1
    if args.fail_on_erc and had_erc_error:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
