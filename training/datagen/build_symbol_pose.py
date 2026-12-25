#!/usr/bin/env python3
"""
Build the leak-free 26-class YOLOv11n-Pose dataset (`training/scratch/symbol_pose/`)
from the audited 1,000-tile Gemini ground truth (`training/sources/tile_labels/`, 900 train / 80 val;
20 held-out eval + 15 frozen golden_eval strictly excluded with ZERO overlap!).

Key v8 Upgrades over v7:
  1. 100% Complete 26-Class Supervision (ZERO unlabeled-class false-negative poisoning):
       - Replaces v7's noisy auto-labels & unlabeled legacy v6 circuit tiles with all 900
         2-pass Gemini-audited + zoom-verified `tiles_1000_gt/train` tiles (22,338 comps,
         1,395 real `cap_plus` marks, 2,751 real `ext_port`s, 841 `ic_pin`s, 31 crystals,
         80 diagonal 45-deg bridge diodes, 12,132 junctions, 5,034 crossings).
       - Fixes `nmos` dual-gate pin `G1 -> G`, computes perpendicular outward wall normals
         for rectangular `ic_pin` `(pin, exit)` keypoints, filters extreme 1-pin border slivers,
         and skips unresolved `confidence="low"` BJT polarity outliers.
  2. Dual-View Real Supervision (Raw Text-Ful + Runtime-Matched `no_text_gray`):
       - View A: Raw scans with printed text, stipple bands, and red callouts intact (so
         crystals like `Z101 10.7MM` detect cleanly even if OCR misses text!).
       - View B: Fast GT-box text-erased grayscale matching `layers.py`'s `text_layer.no_text_gray`
         (preserving crossing wires & `cap_plus` marks while naturally generating real erased-badge
         hollow-circle hard negatives on ICs!).
  3. Targeted Real Oversampling & Multi-Scale Zoom Crops (from `train` ONLY):
       - Real crystals (4x full-tile + 3x multi-scale jittered crops around each crystal).
       - Real 45-deg diagonal bridge rectifier diodes (2x full-tile + zoom + 90/180/270 deg crops).
       - Rare classes (`njf`, `nmos`, `zener`, `ic`, `opamp`, `varcap`, `varres`, `transformer`, `pnp`).
       - Dense `ic_pin` and `ext_port` zoomed multi-scale crops.
  4. Pure Hard Negatives + 100%-Labeled 26-Class Specialist Synthetic Tiles:
       - Non-leaking real/synth non-schematic hard negatives (3D packages, switch tables, legends,
         sheet margins, rotary wafer switches, erased-badge hollow circles -> 0 HN FPs!).
       - Specialist stipple-band + text-ful `3pin_z101`, `2pin_t103`, `3pin_twin_cf`, `3pin_vnotch_f1`,
         `3pin_plain_box` crystal tiles paired with real contrast `cap`/`polcap`/`res`/`gnd`/`opamp`.
       - Specialist 45-deg diamond diode-bridge + zener + polcap + `cap_plus` tiles.
       - Specialist multi-brand `ext_port` (hollow posts, square lugs, board-edge strips) + `varres`/`varcap`.
       - Patched `synth_dataset` scenes covering rare classes absent from `tiles_1000_gt`
         (`pjf`, `pmos`, `voltage`, `antenna`) with `cap_plus` auto-captured and zero unlabeled pads.

Usage:
    ./.venv/bin/python training/datagen/build_symbol_pose.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)
from training.pipeline.config import load_all_exclusions, resolve_data_path as _resolve_data_path
from training.pipeline.golden_eval import load_golden_exclusions

# Re-export sibling module helpers so existing callers & tests importing from
# `training.datagen.build_symbol_pose` stay 100% compatible.
from training.datagen.build_symbol_pose_labels import (
    _PAD_PASSIVE_SEMI_TYPES,
    _box_overlap_min_frac,
    _clamp01,
    _format_yolo_line,
    _ic_pin_outward_exit,
    _inward_unit_vec,
    _objs_to_yolo_lines,
    _rot90_point,
    _rotate_image_and_objs,
    _should_keep_partial,
    _snap_circled_badge_inward,
    convert_gt_label_to_objects,
    extract_zoom_crop,
    make_runtime_no_text_gray,
)
from training.datagen.build_symbol_pose_specialists import (
    _draw_dashed_rect,
    _draw_halftone_strip,
    _draw_specialist_bridge_polar_scene,
    _draw_specialist_crystal_scene,
    _rot_pt,
)
from training.datagen.build_symbol_pose_specialists_ic_coil import (
    _draw_specialist_circled_ic_scene,
    _draw_specialist_long_tapped_coil_scene,
)
from training.datagen.build_symbol_pose_specialists_ports_hn import (
    _draw_erased_badge_and_hard_neg_scene,
    _draw_specialist_extport_var_scene,
)
from training.datagen.build_symbol_pose_io import (
    _is_rect_blocked,
    _sha256_file,
    _worker_coil_specialist,
    _worker_long_coil_specialist,
    _worker_patched_synth,
    _worker_real_tile,
    _worker_specialist,
    ingest_hard_negatives,
    load_strict_leakage_guards,
    verify_dataset_v8,
    write_data_yaml,
)


DEFAULT_OUT_DIR = REPO_ROOT / "training" / "scratch" / "symbol_pose"


# ---------------------------------------------------------------------------
# Dataset v8 Assembly Orchestration Helpers
# ---------------------------------------------------------------------------

def _filter_leak_free_tiles(
    guards: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[str]]:
    """Split and filter `tiles_1000_gt` train/val tiles against strict zero-leakage guards."""
    gt_man = guards["gt_manifest"]
    raw_train_tiles = [t for t in gt_man["tiles"] if t.get("split") == "train"]
    raw_val_tiles = [t for t in gt_man["tiles"] if t.get("split") == "val"]
    eval_tiles = [t for t in gt_man["tiles"] if t.get("split") == "eval"]

    # Strict zero-leakage filtering (excludes golden_eval, eval20, val80, port_bench, AND frozen coil_bench!)
    train_tiles: List[Dict[str, Any]] = []
    excluded_train_ids: List[str] = []
    for t in raw_train_tiles:
        tid = str(t["tile_id"])
        sha = str(t.get("image_sha256") or "")
        sc = str(t.get("schematic_id") or "")
        xyxy = t.get("native_xyxy")
        if (
            tid in guards["blocked_tile_ids"]
            or (sha and sha in guards["blocked_shas"])
            or (sc and xyxy and len(xyxy) == 4 and _is_rect_blocked(sc, xyxy, guards["blocked_rects"]))
        ):
            excluded_train_ids.append(tid)
            continue
        train_tiles.append(t)

    # Also filter val tiles overlapping frozen coil_bench OR switch_bench so checkpoint selection stays 100% blind!
    val_tiles: List[Dict[str, Any]] = []
    excluded_val_cb_ids: List[str] = []
    cb_ids = guards["coil_bench_tile_ids"] | guards.get("switch_bench_tile_ids", set())
    cb_shas = guards["coil_bench_shas"] | guards.get("switch_bench_shas", set())
    cb_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for src_rects in (guards["coil_bench_rects"], guards.get("switch_bench_rects", {})):
        for sid, rlist in src_rects.items():
            cb_rects.setdefault(sid, []).extend(rlist)
    for t in raw_val_tiles:
        tid = str(t["tile_id"])
        sha = str(t.get("image_sha256") or "")
        sc = str(t.get("schematic_id") or "")
        xyxy = t.get("native_xyxy")
        if (
            tid in cb_ids
            or (sha and sha in cb_shas)
            or (sc and xyxy and len(xyxy) == 4 and _is_rect_blocked(sc, xyxy, cb_rects))
        ):
            excluded_val_cb_ids.append(tid)
            continue
        val_tiles.append(t)

    print(
        f"[Build v8] tiles_1000_gt splits: train={len(train_tiles)}/{len(raw_train_tiles)} "
        f"(excluded={len(excluded_train_ids)}: {excluded_train_ids}), "
        f"val={len(val_tiles)}/{len(raw_val_tiles)} (coil_bench_excluded={len(excluded_val_cb_ids)}), "
        f"eval(HELD-OUT)={len(eval_tiles)}"
    )

    # Belt-and-suspenders check before even writing
    for t in train_tiles:
        assert t["tile_id"] not in guards["blocked_tile_ids"], f"Leakage bug: {t['tile_id']}"
        assert t.get("image_sha256") not in guards["blocked_shas"], f"SHA leakage bug: {t['tile_id']}"

    return train_tiles, val_tiles, excluded_train_ids, excluded_val_cb_ids


def _build_specialist_tasks(
    out_dir: Path,
    seed: int,
    *,
    n_spec_crystal: int,
    n_spec_bridge: int,
    n_spec_extport: int,
    n_spec_circled_ic: int,
    n_spec_switch: int,
    n_spec_hn: int,
    n_synth_val: int,
) -> List[Tuple[int, str, str, str]]:
    spec_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_spec_crystal):
        spec_tasks.append((seed + 10000 + i, "crystal", str(out_dir / "images/train" / f"spec_xtal_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_xtal_{i:04d}.txt")))
    for i in range(n_spec_bridge):
        spec_tasks.append((seed + 20000 + i, "bridge_polar", str(out_dir / "images/train" / f"spec_bridge_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_bridge_{i:04d}.txt")))
    for i in range(n_spec_extport):
        spec_tasks.append((seed + 30000 + i, "extport_var", str(out_dir / "images/train" / f"spec_extvar_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_extvar_{i:04d}.txt")))
    for i in range(n_spec_circled_ic):
        spec_tasks.append((seed + 35000 + i, "circled_ic", str(out_dir / "images/train" / f"spec_cic_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_cic_{i:04d}.txt")))
    for i in range(n_spec_switch):
        spec_tasks.append((seed + 37000 + i, "switch_socket", str(out_dir / "images/train" / f"spec_sw_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_sw_{i:04d}.txt")))
    for i in range(n_spec_hn):
        spec_tasks.append((seed + 40000 + i, "hard_neg", str(out_dir / "images/train" / f"spec_hn_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_hn_{i:04d}.txt")))
    # Small specialist val slice (crystals, bridges, ext_ports, circled ICs, switches/sockets, hard negs)
    for i in range(n_synth_val // 2):
        kind = ["crystal", "bridge_polar", "extport_var", "circled_ic", "switch_socket", "hard_neg"][i % 6]
        spec_tasks.append((seed + 50000 + i, kind, str(out_dir / "images/val" / f"spec_val_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_val_{i:04d}.txt")))
    # Dedicated switch/socket val slice for reliable val-mAP tracking on class 26
    for i in range(16):
        spec_tasks.append((seed + 55000 + i, "switch_socket", str(out_dir / "images/val" / f"spec_val_sw_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_val_sw_{i:04d}.txt")))
    return spec_tasks


def _run_synthetic_generation_stages(
    out_dir: Path,
    seed: int,
    workers: int,
    source_counts: Counter,
    *,
    n_spec_crystal: int,
    n_spec_bridge: int,
    n_spec_extport: int,
    n_spec_circled_ic: int,
    n_spec_switch: int,
    n_spec_hn: int,
    n_spec_coil: int,
    n_spec_coil_val: int,
    n_spec_long_coil: int,
    n_spec_long_coil_val: int,
    n_synth_rare: int,
    n_synth_val: int,
) -> None:
    """Run Steps 3-5: specialist scenes, patched rare-class synth, and coil/long-coil specialist scenes."""
    # 3. Specialist 100%-labeled 27-class scenes
    print("[Build v8] Step 3/4: Generating 100%-labeled specialist scenes...")
    spec_tasks = _build_specialist_tasks(
        out_dir,
        seed,
        n_spec_crystal=n_spec_crystal,
        n_spec_bridge=n_spec_bridge,
        n_spec_extport=n_spec_extport,
        n_spec_circled_ic=n_spec_circled_ic,
        n_spec_switch=n_spec_switch,
        n_spec_hn=n_spec_hn,
        n_synth_val=n_synth_val,
    )
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_specialist, spec_tasks, chunksize=8):
            pass
    source_counts["spec_crystal"] = n_spec_crystal
    source_counts["spec_bridge_polar"] = n_spec_bridge
    source_counts["spec_extport_var"] = n_spec_extport
    source_counts["spec_circled_ic"] = n_spec_circled_ic
    source_counts["spec_switch_socket"] = n_spec_switch
    source_counts["spec_erased_badge_hn"] = n_spec_hn

    # 4. Patched `synth_dataset` scenes for rare classes absent in tiles_1000_gt (`pjf`, `pmos`, `voltage`, `antenna`)
    print("[Build v8] Step 4/5: Generating patched 26-class rare-class synth scenes...")
    archs = ["pioneer", "yamaha", "mixed_dense", "classic_gif"]
    synth_tasks: List[Tuple[int, str, str, str]] = [
        (seed + 60000 + i, str(out_dir / "images/train" / f"syn8_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"syn8_tr_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_synth_rare)
    ] + [
        (seed + 70000 + i, str(out_dir / "images/val" / f"syn8_va_{i:04d}.png"), str(out_dir / "labels/val" / f"syn8_va_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_synth_val - n_synth_val // 2)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_patched_synth, synth_tasks, chunksize=6):
            pass
    source_counts["synth_rare26_train"] = n_synth_rare

    # 5. Coil-specialist synthetic scenes (compact + realistic long 140-440px multi-tap power/IF transformers!)
    print(f"[Build v8] Step 5/5: Generating {n_spec_coil}+{n_spec_long_coil} train and {n_spec_coil_val}+{n_spec_long_coil_val} val coil-specialist scenes...")
    coil_spec_tasks: List[Tuple[int, str, str, Optional[str]]] = [
        (seed + 80000 + i, str(out_dir / "images/train" / f"spec_coil_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_coil_tr_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_spec_coil)
    ] + [
        (seed + 90000 + i, str(out_dir / "images/val" / f"spec_coil_va_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_coil_va_{i:04d}.txt"), archs[i % len(archs)])
        for i in range(n_spec_coil_val)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_coil_specialist, coil_spec_tasks, chunksize=6):
            pass
    long_coil_tasks: List[Tuple[int, str, str]] = [
        (seed + 95000 + i, str(out_dir / "images/train" / f"spec_longcoil_tr_{i:04d}.png"), str(out_dir / "labels/train" / f"spec_longcoil_tr_{i:04d}.txt"))
        for i in range(n_spec_long_coil)
    ] + [
        (seed + 99000 + i, str(out_dir / "images/val" / f"spec_longcoil_va_{i:04d}.png"), str(out_dir / "labels/val" / f"spec_longcoil_va_{i:04d}.txt"))
        for i in range(n_spec_long_coil_val)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for _stem, _cids in ex.map(_worker_long_coil_specialist, long_coil_tasks, chunksize=6):
            pass
    source_counts["spec_coil_train"] = n_spec_coil
    source_counts["spec_coil_val"] = n_spec_coil_val
    source_counts["spec_long_coil_train"] = n_spec_long_coil
    source_counts["spec_long_coil_val"] = n_spec_long_coil_val


def _print_build_summary(audit: Dict[str, Any]) -> None:
    print(
        f"\n[Build v8 Done] passed={audit['passed']} train={audit['train_images']} val={audit['val_images']} "
        f"train_empty={audit['train_empty_images']} leak_hits={audit['train_leak_hits']} val_leak={audit['val_eval_leak_hits']} "
        f"bad_lines={audit['bad_label_lines']} ({audit['elapsed_s']}s)"
    )
    print(f"Ind pin counts: train={audit['ind_pin_counts_train']}  val={audit['ind_pin_counts_val']}")
    print(f"Ind rotations : train={audit['ind_rot_counts_train']}  val={audit['ind_rot_counts_val']}")
    print("Per-class train / val counts:")
    for i, nm in enumerate(CLASS_NAMES):
        print(f"  {i:2d} {nm:12s}: train={audit['class_counts_train'][str(i)]:6d}  val={audit['class_counts_val'][str(i)]:5d}")


def build_dataset_v8(
    out_dir: Path,
    *,
    n_spec_crystal: int = 280,
    n_spec_bridge: int = 80,
    n_spec_extport: int = 120,
    n_spec_circled_ic: int = 160,
    n_spec_switch: int = 420,
    n_spec_hn: int = 110,
    n_spec_coil: int = 200,
    n_spec_coil_val: int = 16,
    n_spec_long_coil: int = 240,
    n_spec_long_coil_val: int = 20,
    n_synth_rare: int = 240,
    n_synth_val: int = 44,
    workers: int = 8,
    seed: int = 8080,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    guards = load_strict_leakage_guards()
    gt_labels_dir = str(_resolve_data_path("training/sources/tile_labels/labels"))
    tiles_img_dir = str(_resolve_data_path("training/sources/tiles/images"))
    train_tiles, val_tiles, excluded_train_ids, excluded_val_cb_ids = _filter_leak_free_tiles(guards)

    source_counts: Counter = Counter()

    # 1. Real audited tiles_1000_gt (train + val) -> View A (raw) + View B (no_text_gray) + rotated coils + zoom crops
    print(f"[Build v8] Step 1/5: Converting {len(train_tiles)} train + {len(val_tiles)} val tiles_1000_gt (raw + no_text_gray + rotated coils + zoom crops)...")
    real_tasks = [
        (t, gt_labels_dir, tiles_img_dir, str(out_dir), True, seed + i)
        for i, t in enumerate(train_tiles)
    ] + [
        (t, gt_labels_dir, tiles_img_dir, str(out_dir), False, seed + 5000 + i)
        for i, t in enumerate(val_tiles)
    ]
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_worker_real_tile, real_tasks, chunksize=8):
            for k, v in res.get("sources", {}).items():
                source_counts[k] += v

    # 2. Pure Hard Negatives (strictly leak-checked against golden_eval, eval20, val80, port_bench)
    print("[Build v8] Step 2/4: Ingesting non-leaking real & synth hard negatives...")
    hn_stats = ingest_hard_negatives(out_dir, guards, max_train_hn=240, max_val_hn=20)
    source_counts["ingested_hn_train"] = hn_stats["train_hn"]
    source_counts["ingested_hn_val"] = hn_stats["val_hn"]

    # 3-5. Synthetic specialist + rare-class + coil generation
    _run_synthetic_generation_stages(
        out_dir,
        seed,
        workers,
        source_counts,
        n_spec_crystal=n_spec_crystal,
        n_spec_bridge=n_spec_bridge,
        n_spec_extport=n_spec_extport,
        n_spec_circled_ic=n_spec_circled_ic,
        n_spec_switch=n_spec_switch,
        n_spec_hn=n_spec_hn,
        n_spec_coil=n_spec_coil,
        n_spec_coil_val=n_spec_coil_val,
        n_spec_long_coil=n_spec_long_coil,
        n_spec_long_coil_val=n_spec_long_coil_val,
        n_synth_rare=n_synth_rare,
        n_synth_val=n_synth_val,
    )

    write_data_yaml(out_dir)

    print("[Build v8] Running strict post-build zero-leakage & integrity audit...")
    audit = verify_dataset_v8(out_dir, guards)
    audit["source_counts"] = dict(source_counts)
    audit["hn_stats"] = hn_stats
    audit["excluded_train_tile_ids"] = excluded_train_ids
    audit["excluded_val_coil_bench_tile_ids"] = excluded_val_cb_ids
    audit["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "dataset_summary.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    _print_build_summary(audit)
    if not audit["passed"]:
        raise RuntimeError(f"Dataset v8 audit FAILED: {audit['errors']}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free 26-class YOLOv11n-Pose v8 dataset from tiles_1000_gt.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--spec-crystal", type=int, default=280)
    ap.add_argument("--spec-bridge", type=int, default=80)
    ap.add_argument("--spec-extport", type=int, default=120)
    ap.add_argument("--spec-circled-ic", type=int, default=160)
    ap.add_argument("--spec-switch", type=int, default=420)
    ap.add_argument("--spec-hn", type=int, default=110)
    ap.add_argument("--spec-coil", type=int, default=200)
    ap.add_argument("--spec-coil-val", type=int, default=16)
    ap.add_argument("--spec-long-coil", type=int, default=240)
    ap.add_argument("--spec-long-coil-val", type=int, default=20)
    ap.add_argument("--synth-rare", type=int, default=240)
    ap.add_argument("--synth-val", type=int, default=44)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=8080)
    args = ap.parse_args()
    build_dataset_v8(
        args.out,
        n_spec_crystal=args.spec_crystal,
        n_spec_bridge=args.spec_bridge,
        n_spec_extport=args.spec_extport,
        n_spec_circled_ic=args.spec_circled_ic,
        n_spec_switch=args.spec_switch,
        n_spec_hn=args.spec_hn,
        n_spec_coil=args.spec_coil,
        n_spec_coil_val=args.spec_coil_val,
        n_spec_long_coil=args.spec_long_coil,
        n_spec_long_coil_val=args.spec_long_coil_val,
        n_synth_rare=args.synth_rare,
        n_synth_val=args.synth_val,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
