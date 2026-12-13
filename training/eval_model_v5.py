#!/usr/bin/env python3
"""
Side-by-side 3-brand benchmark comparing YOLOv11n-pose checkpoints (e.g. v4 vs v5) on:
  1. All 22 spatially disjoint real-world held-out validation tiles across:
     - Toshiba SA-725 (7 val tiles: 6 circuit + 1 3D-package hard-negative)
     - Pioneer SX-550 (7 val tiles: 6 circuit + 1 switch-table hard-negative)
     - Yamaha CR-620  (8 val tiles: 7 circuit + 1 3D-package hard-negative)
  2. Per-class precision/recall/F1 (`ic`, `opamp`, `gnd`, `antenna`, `res`, `cap`,
     `polcap`, `diode`, `zener`, `npn`, `pnp`, `ind`, `transformer`, `nmos`/`njf`)
     plus hard-negative false-positive counts per brand.
  3. Pioneer SX-550 12-tile Gemini oracle benchmark (must stay >= 0.95) &
     4 Pioneer IC tile pin tests (must stay 60/60 pins).
  4. ONNX file size & median CPU inference latency.

Usage:
    ./.venv/bin/python training/eval_model_v5.py \
        --models v4=training/runs/pose/yolov11n_circuit_v4_final/yolov11n_pose_circuit_v4.onnx \
                 v5=training/runs/pose/yolov11n_circuit_v5/weights/yolov11n_pose_circuit_v5.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.detector import VisionDetector
from backend.vision_model.schema import CLASS_NAMES, NUM_KEYPOINTS

DEFAULT_MULTI_DIR = REPO_ROOT / "training" / "multi_brand_tiles"
BENCH_TILE = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires" / "tile_01_mic_preamp.png"


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _load_gt_comp_boxes(lbl_path: Path, w: int, h: int) -> List[Tuple[str, Tuple[float, float, float, float]]]:
    out: List[Tuple[str, Tuple[float, float, float, float]]] = []
    txt = lbl_path.read_text(encoding="utf-8").strip()
    if not txt:
        return out
    for ln in txt.splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cname = CLASS_NAMES[cid]
        if cname in ("junction", "crossing"):
            continue
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        x0 = (cx - 0.5 * bw) * w
        y0 = (cy - 0.5 * bh) * h
        x1 = (cx + 0.5 * bw) * w
        y1 = (cy + 0.5 * bh) * h
        out.append((cname, (x0, y0, x1, y1)))
    return out


def eval_multi_brand_val(det: VisionDetector, multi_dir: Path, conf_thresh: float = 0.28) -> Dict[str, Any]:
    manifest = json.loads((multi_dir / "manifest.json").read_text(encoding="utf-8"))
    val_entries = [t for t in manifest["tiles"] if t["split"] == "val"]

    brand_tp: Counter = Counter()
    brand_fp: Counter = Counter()
    brand_fn: Counter = Counter()
    brand_hn_fp: Counter = Counter()
    brand_hn_opamp_fp: Counter = Counter()
    brand_ant_fp: Counter = Counter()
    cls_tp: Counter = Counter()
    cls_fp: Counter = Counter()
    cls_fn: Counter = Counter()

    for entry in val_entries:
        tid = entry["tile_id"]
        brand = entry["brand"]
        is_hn = bool(entry["hard_negative"])
        img = cv2.imread(str(multi_dir / entry["image_path"]), cv2.IMREAD_COLOR)
        assert img is not None
        h, w = img.shape[:2]
        gt = _load_gt_comp_boxes(multi_dir / "labels_distilled" / f"{tid}.txt", w, h)

        vres = det.detect(img, conf_threshold=conf_thresh)
        preds = [
            (d.comp_type, (float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3])), float(d.confidence))
            for d in (vres.detections if vres else [])
        ]

        if is_hn:
            brand_hn_fp[brand] += len(preds)
            brand_hn_opamp_fp[brand] += sum(1 for c, _, _ in preds if c == "opamp")
            brand_fp[brand] += len(preds)
            for c, _, _ in preds:
                cls_fp[c] += 1
            continue

        preds.sort(key=lambda t: t[2], reverse=True)
        matched_gt: set[int] = set()
        for pc, pb, _ in preds:
            best_i = -1
            best_iou = 0.35
            for gi, (gc, gb) in enumerate(gt):
                if gi in matched_gt or gc != pc:
                    continue
                v = _iou(pb, gb)
                if v >= best_iou:
                    best_iou = v
                    best_i = gi
            if best_i >= 0:
                matched_gt.add(best_i)
                brand_tp[brand] += 1
                cls_tp[pc] += 1
            else:
                brand_fp[brand] += 1
                cls_fp[pc] += 1
                if pc == "antenna":
                    brand_ant_fp[brand] += 1
        for gi, (gc, _) in enumerate(gt):
            if gi not in matched_gt:
                brand_fn[brand] += 1
                cls_fn[gc] += 1

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4)}

    by_brand: Dict[str, Any] = {}
    for b in ("toshiba", "pioneer", "yamaha"):
        st = _prf(brand_tp[b], brand_fp[b], brand_fn[b])
        st["hn_fp"] = brand_hn_fp[b]
        st["hn_opamp_fp"] = brand_hn_opamp_fp[b]
        st["ant_fp"] = brand_ant_fp[b]
        by_brand[b] = st

    overall = _prf(sum(brand_tp.values()), sum(brand_fp.values()), sum(brand_fn.values()))
    overall["hn_fp"] = sum(brand_hn_fp.values())
    overall["ant_fp"] = sum(brand_ant_fp.values())

    by_class = {}
    for c in sorted(set(cls_tp) | set(cls_fp) | set(cls_fn)):
        by_class[c] = _prf(cls_tp[c], cls_fp[c], cls_fn[c])

    # Measure CPU latency on canonical Pioneer tile
    lat_ms = 0.0
    if BENCH_TILE.is_file():
        b_img = cv2.imread(str(BENCH_TILE), cv2.IMREAD_COLOR)
        det.detect(b_img)  # warmup
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            det.detect(b_img)
            times.append((time.perf_counter() - t0) * 1000.0)
        lat_ms = round(float(np.median(times)), 2)

    return {
        "weights": str(det.weights_path),
        "size_mb": round(det.weights_path.stat().st_size / (1024 * 1024), 3),
        "cpu_median_ms": lat_ms,
        "overall_22tile_val": overall,
        "by_brand_val": by_brand,
        "by_class_val": by_class,
    }


def _eval_pioneer_12_and_ics_and_gifs(onnx_path: Path) -> Dict[str, Any]:
    """Run Pioneer 12-tile Gemini benchmark, 4 Pioneer IC pin tests (60/60), and vintage GIF checks."""
    from backend.cv_pipeline import extract_schematic_from_gif
    from backend.models import CVOptions
    from tests.tile_benchmark.gemini_oracle import extract_ground_truth_with_gemini
    from tests.tile_benchmark.validator import validate_tile_against_oracle
    from training.eval_model_v4 import use_onnx_weights

    bench_dir = REPO_ROOT / "tests" / "tile_benchmark"
    manifest_p = bench_dir / "tiles_sx550_hires" / "manifest.json"
    cache_dir = bench_dir / "oracle_cache_hires"
    ic_dir = bench_dir / "tiles_sx550_ics"
    real_dir = REPO_ROOT / "tests" / "real_circuits"

    out: Dict[str, Any] = {}
    with use_onnx_weights(onnx_path):
        # 1. Pioneer 12-tile hi-res Gemini oracle benchmark
        if manifest_p.is_file():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            tiles_list = manifest["tiles"] if isinstance(manifest, dict) else manifest
            reports = []
            for item in tiles_list:
                tid = str(item.get("tile_id") or item.get("id"))
                raw_p = Path(item["image_path"]) if item.get("image_path") else (bench_dir / "tiles_sx550_hires" / item["filename"])
                tpath = raw_p if raw_p.is_absolute() else (REPO_ROOT / raw_p)
                cache_file = cache_dir / f"{tid}.json"
                gt = extract_ground_truth_with_gemini(tpath, cache_path=cache_file)
                reports.append(validate_tile_against_oracle(tid, tpath, gt))
            tot_m = sum(r.matched_elements for r in reports)
            tot_o = sum(r.oracle_complete_elements for r in reports)
            tot_e = sum(r.extracted_interior_elements for r in reports)
            tot_cm = sum(r.matched_connection_pairs for r in reports)
            tot_co = sum(r.oracle_connection_pairs for r in reports)
            tot_ce = sum(r.extracted_connection_pairs for r in reports)
            ep = tot_m / max(1, tot_e)
            er = tot_m / max(1, tot_o)
            cp = tot_cm / max(1, tot_ce)
            cr = tot_cm / max(1, tot_co)
            out["pioneer_12tile"] = {
                "micro_ef1": round(2 * ep * er / max(1e-9, ep + er), 4),
                "macro_ef1": round(sum(r.element_f1 for r in reports) / max(1, len(reports)), 4),
                "micro_cf1": round(2 * cp * cr / max(1e-9, cp + cr), 4),
                "macro_cf1": round(sum(r.connection_f1 for r in reports) / max(1, len(reports)), 4),
            }

        # 2. Pioneer 4 IC tiles (60/60 pins)
        ic_specs = [
            ("ic_01_fm_if_ha1137.png", "ic", 1, 16),
            ("ic_02_am_tuner_ha1138.png", "ic", 1, 16),
            ("ic_03_mpx_ha1156w.png", "ic", 1, 14),
            ("ic_04_phono_ta7136p.png", "opamp", 2, 14),
        ]
        pins_got = 0
        pins_exp = 0
        ic_details = {}
        for fname, ctype, exp_cnt, exp_pins in ic_specs:
            p = ic_dir / fname
            if not p.is_file():
                continue
            pins_exp += exp_pins
            res = extract_schematic_from_gif(p.read_bytes(), filename=fname, options=CVOptions())
            comps = [c for c in res["schematic"].components if (c.type == "ic" if ctype == "ic" else c.type in ("opamp", "opamp2"))]
            got_p = sum(len((c.annotations or {}).get("ic_pins") or []) for c in comps)
            pins_got += got_p
            ic_details[fname] = {"count": len(comps), "expected_count": exp_cnt, "pins": got_p, "expected_pins": exp_pins}
        out["pioneer_4ic"] = {"pins_got": pins_got, "pins_expected": pins_exp, "details": ic_details}

        # 3. te_BuckRegulator.gif inductor regression check
        buck_p = real_dir / "te_BuckRegulator.gif"
        if buck_p.is_file():
            res = extract_schematic_from_gif(buck_p.read_bytes(), filename=buck_p.name, options=CVOptions())
            types = Counter(c.type for c in res["schematic"].components)
            out["buck_regulator"] = {
                "ind_count": int(types["ind"]),
                "has_all_required": {"npn", "pnp", "zener", "diode", "ind", "cap", "polcap", "voltage"}.issubset(set(types)),
                "types": dict(types),
            }
    return out


def _eval_toshiba_full_sheet(det: VisionDetector) -> Dict[str, Any]:
    """Quick vision-only audit of Toshiba SA-725 full sheet: pink ICs/opamps, left 3D package FPs, tile stats."""
    from backend.vision_model.tiler import detect_large_schematic_tiled

    tpath = REPO_ROOT / "tests" / "real_circuits" / "toshiba_sa725_schematic.jpg"
    if not tpath.is_file():
        return {}
    img = cv2.imread(str(tpath), cv2.IMREAD_COLOR)
    vres, plan = detect_large_schematic_tiled(img, det)
    # Known physical bounding boxes of Toshiba's 6 pink-shaded ICs / hybrid opamps on 13200x10200:
    targets = {
        "Q103_HA11211_ic": ("ic", (5050, 2750, 6900, 3850)),
        "Q201_uPC1161_ic": ("ic", (7550, 2000, 8850, 3300)),
        "Q301_RC4558_opamp": ("opamp", (3500, 5850, 4450, 6750)),
        "Q401_RC4558_opamp": ("opamp", (7700, 6500, 8650, 7450)),
        "Q501_1_STK463_opamp": ("opamp", (9400, 5400, 10450, 6350)),
        "Q501_2_STK463_opamp": ("opamp", (10750, 5350, 11850, 6300)),
    }
    found = {}
    for label, (req_cls, (tx0, ty0, tx1, ty1)) in targets.items():
        hits = [
            d for d in vres.detections
            if d.comp_type == req_cls and tx0 <= d.cx <= tx1 and ty0 <= d.cy <= ty1
        ]
        found[label] = len(hits)
    # Left 3D semiconductor/IC package drawings region: x < 1850, y > 3300
    left_pkg_fps = [d.comp_type for d in vres.detections if d.cx < 1850 and d.cy > 3300]
    counts = Counter(d.comp_type for d in vres.detections)
    in_win = [
        sum(1 for d in vres.detections if w.x0 <= d.cx <= w.x1 and w.y0 <= d.cy <= w.y1)
        for w in plan.active_windows
    ]
    nz_win = [n for n in in_win if n > 0]
    return {
        "tile_size": plan.tile_size,
        "estimated_symbol_px": plan.estimated_symbol_px,
        "overlap": plan.overlap,
        "active_tiles": plan.active_count,
        "total_tiles": plan.total_tiles,
        "median_el_per_circuit_tile": round(float(np.median(nz_win)), 1) if nz_win else 0.0,
        "total_detections": len(vres.detections),
        "type_counts": dict(counts),
        "pink_ic_targets": found,
        "pink_ics_found": sum(1 for v in found.values() if v >= 1),
        "left_pkg_fp_count": len(left_pkg_fps),
        "left_pkg_fp_types": dict(Counter(left_pkg_fps)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark ONNX checkpoints across Toshiba, Pioneer & Yamaha held-out val tiles.")
    ap.add_argument("--models", nargs="+", required=True, help="Pairs like v4=path/to/v4.onnx v5=path/to/v5.onnx")
    ap.add_argument("--multi-dir", type=Path, default=DEFAULT_MULTI_DIR)
    ap.add_argument("--full-gates", action="store_true", help="Also run Pioneer 12T, 4 IC tiles, BuckRegulator GIF, and full Toshiba sheet audit.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    results: Dict[str, Any] = {}
    for spec in args.models:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
        else:
            p = Path(spec)
            name, path_s = p.stem, spec
        det = VisionDetector(weights_path=Path(path_s))
        res = eval_multi_brand_val(det, args.multi_dir)
        if args.full_gates:
            res["regression_gates"] = _eval_pioneer_12_and_ics_and_gifs(Path(path_s))
            res["toshiba_full_sheet"] = _eval_toshiba_full_sheet(det)
        results[name] = res
        ov = res["overall_22tile_val"]
        print(f"\n=== {name} ({res['size_mb']} MB, {res['cpu_median_ms']} ms/tile) ===")
        print(f"  OVERALL 22-tile Val: F1={ov['F1']:.4f} (P={ov['P']:.4f}, R={ov['R']:.4f}) | hn_fp={ov['hn_fp']} | ant_fp={ov['ant_fp']}")
        for b in ("toshiba", "pioneer", "yamaha"):
            bs = res["by_brand_val"][b]
            print(f"  {b:8s} val: F1={bs['F1']:.4f} (P={bs['P']:.4f}, R={bs['R']:.4f}) | hn_fp={bs['hn_fp']} (opamp={bs['hn_opamp_fp']}) | ant_fp={bs['ant_fp']}")
        key_cls = ["ic", "opamp", "gnd", "antenna", "res", "cap", "polcap", "diode", "zener", "npn", "pnp", "ind", "transformer", "nmos", "njf"]
        cls_summary = " | ".join(
            f"{c}:{res['by_class_val'][c]['F1']:.2f}" for c in key_cls if c in res["by_class_val"]
        )
        print(f"  Classes F1: {cls_summary}")
        if args.full_gates:
            rg = res["regression_gates"]
            p12 = rg.get("pioneer_12tile", {})
            p4 = rg.get("pioneer_4ic", {})
            bk = rg.get("buck_regulator", {})
            tf = res.get("toshiba_full_sheet", {})
            print(f"  Pioneer 12T: micro_ef1={p12.get('micro_ef1')} macro_ef1={p12.get('macro_ef1')} micro_cf1={p12.get('micro_cf1')} macro_cf1={p12.get('macro_cf1')}")
            print(f"  Pioneer 4IC: {p4.get('pins_got')}/{p4.get('pins_expected')} pins | BuckReg ind={bk.get('ind_count')} ok={bk.get('has_all_required')}")
            print(f"  Toshiba Full: pink_ics={tf.get('pink_ics_found')}/6 {tf.get('pink_ic_targets')} | left_pkg_fp={tf.get('left_pkg_fp_count')} | tile={tf.get('tile_size')}px med_el={tf.get('median_el_per_circuit_tile')}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
