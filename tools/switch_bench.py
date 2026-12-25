#!/usr/bin/env python3
"""Frozen real-data Switch & Socket Pin Benchmark (`training/benchmarks/switches/`).

Evaluates switch and socket terminal-pin detection, unwired spare-lug suppression,
open-pin isolation (no accidental shorting across drawn shorting bars, toggle levers,
or DIN/jack shells), routed wire attachment, and switch-scoped labeling across
Pioneer, Toshiba, and Yamaha schematics.

Usage:
  ./.venv/bin/python tools/switch_bench.py
  ./.venv/bin/python tools/switch_bench.py --detector-only --weights training/staging/candidates/yolov11n_pose_v9_switches.onnx
  ./.venv/bin/python tools/switch_bench.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models import CVOptions
from backend.netlist import extract_point_to_net
from backend.recognition.pipeline import recognize
from backend.vision_model.detector import DEFAULT_WEIGHTS_PATH, VisionDetector

DEFAULT_MANIFEST_PATH: Path = (
    REPO_ROOT / "training" / "benchmarks" / "switches" / "manifest.json"
)


def _match_tol(img_w: int, img_h: int) -> float:
    return max(26.0, 0.032 * float(max(img_w, img_h)))


def _vec_to_cardinal(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "R" if dx >= 0.0 else "L"
    return "B" if dy >= 0.0 else "T"


def evaluate_detector_only(
    manifest: Dict[str, Any],
    weights_path: Path,
    conf_thresh: float = 0.25,
) -> Dict[str, Any]:
    """Evaluate raw Stage-3 ONNX `switch_pin` (class 26) detections on all benchmark tiles."""
    det = VisionDetector(weights_path=weights_path)
    tot_wired = hit_wired = hit_dir = 0
    tot_unwired = fp_unwired = 0
    tot_preds = 0
    per_tile: List[Dict[str, Any]] = []

    for tile in manifest["tiles"]:
        img_p = REPO_ROOT / tile["image_path"]
        bgr = cv2.imread(str(img_p))
        H, W = bgr.shape[:2]
        tol = _match_tol(W, H)
        vres = det.detect(bgr, switch_pin_conf_threshold=conf_thresh)
        sp_dets = list(getattr(vres, "switch_pins", []) or [])
        preds: List[Tuple[float, float, Optional[str], float]] = []
        for d in sp_dets:
            kps = {kp.name: kp for kp in (d.keypoints or [])}
            kp_pin = kps.get("pin")
            kp_exit = kps.get("exit")
            px = float(kp_pin.x) if kp_pin is not None and kp_pin.conf >= 0.2 else float(d.cx)
            py = float(kp_pin.y) if kp_pin is not None and kp_pin.conf >= 0.2 else float(d.cy)
            edir = None
            if kp_exit is not None and kp_exit.conf >= 0.2:
                dx, dy = float(kp_exit.x) - px, float(kp_exit.y) - py
                if math.hypot(dx, dy) >= 2.0:
                    edir = _vec_to_cardinal(dx, dy)
            preds.append((px, py, edir, float(d.confidence)))

        used = set()
        t_w = t_h = t_dir = t_u = t_ufp = 0
        for sw in tile["switches"]:
            for wp in sw["wired_pins"]:
                t_w += 1
                best = None
                for i, (px, py, edir, conf) in enumerate(preds):
                    if i in used:
                        continue
                    dist = math.hypot(px - wp["x"], py - wp["y"])
                    if dist <= tol and (best is None or dist < best[0]):
                        best = (dist, i, edir)
                if best is not None:
                    used.add(best[1])
                    t_h += 1
                    if best[2] == wp["exit_dir"]:
                        t_dir += 1
            for up in sw["unwired_pins"]:
                t_u += 1
                for i, (px, py, _, _) in enumerate(preds):
                    if i in used:
                        continue
                    if math.hypot(px - up["x"], py - up["y"]) <= tol:
                        used.add(i)
                        t_ufp += 1
                        break

        tot_wired += t_w
        hit_wired += t_h
        hit_dir += t_dir
        tot_unwired += t_u
        fp_unwired += t_ufp
        tot_preds += len(preds)
        per_tile.append({
            "tile_id": tile["tile_id"],
            "family": tile["family"],
            "wired_hit": t_h,
            "wired_gt": t_w,
            "dir_ok": t_dir,
            "unwired_fp": t_ufp,
            "unwired_gt": t_u,
            "preds": len(preds),
        })

    rec = hit_wired / max(1, tot_wired)
    prec = hit_wired / max(1, tot_preds)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "mode": "detector_only",
        "weights": str(weights_path),
        "wired_hit": hit_wired,
        "wired_total": tot_wired,
        "wired_recall": round(rec, 4),
        "wired_precision_approx": round(prec, 4),
        "wired_f1_approx": round(f1, 4),
        "exit_dir_acc": round(hit_dir / max(1, hit_wired), 4),
        "unwired_fp": fp_unwired,
        "unwired_total": tot_unwired,
        "total_preds": tot_preds,
        "per_tile": per_tile,
    }


def evaluate_end_to_end(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate full pipeline on all benchmark tiles (pin recall, unwired suppression, A1 isolation, wire attachment)."""
    tot_wired = hit_wired = hit_wired_routed = 0
    tot_unwired = fp_unwired = 0
    tot_iso = pass_iso = eval_iso = 0
    tot_switch_preds = 0
    per_tile: List[Dict[str, Any]] = []

    for tile in manifest["tiles"]:
        img_p = REPO_ROOT / tile["image_path"]
        bgr = cv2.imread(str(img_p))
        H, W = bgr.shape[:2]
        tol = _match_tol(W, H)

        res = recognize(img_p.read_bytes(), filename=img_p.name, options=CVOptions())
        sch = res.schematic
        pt_to_net = extract_point_to_net(
            sch.components, sch.wires, sch.junctions, sch.labels, include_nc_pins=False
        )
        wire_endpoints = set()
        for w in sch.wires:
            wire_endpoints.add((int(w.x1), int(w.y1)))
            wire_endpoints.add((int(w.x2), int(w.y2)))

        # Collect all placed ext_port components (including switch_pin ports)
        port_comps: List[Dict[str, Any]] = []
        for c in sch.components:
            if c.type != "ext_port" or not c.source_bbox or len(c.source_bbox) != 4:
                continue
            bx, by, bw, bh = c.source_bbox
            cx, cy = bx + 0.5 * bw, by + 0.5 * bh
            pt = (int(c.x), int(c.y))
            touches_wire = pt in wire_endpoints or pt in pt_to_net
            ann = c.annotations or {}
            port_comps.append({
                "comp": c,
                "cx": cx,
                "cy": cy,
                "net": pt_to_net.get(pt),
                "routed": touches_wire,
                "port_kind": str(ann.get("port_kind") or ""),
                "label": str(c.refdes or c.value or ""),
            })

        used = set()
        t_w = t_h = t_r = t_u = t_ufp = t_iso = t_iso_eval = t_iso_pass = 0
        for sw in tile["switches"]:
            matched_by_name: Dict[str, Dict[str, Any]] = {}
            for wp in sw["wired_pins"]:
                t_w += 1
                best = None
                for i, pc in enumerate(port_comps):
                    if i in used:
                        continue
                    dist = math.hypot(pc["cx"] - wp["x"], pc["cy"] - wp["y"])
                    if dist <= tol and (best is None or dist < best[0]):
                        best = (dist, i, pc)
                if best is not None:
                    used.add(best[1])
                    t_h += 1
                    matched_by_name[wp["name"]] = best[2]
                    if best[2]["routed"]:
                        t_r += 1
            for up in sw["unwired_pins"]:
                t_u += 1
                for i, pc in enumerate(port_comps):
                    if i in used:
                        continue
                    if math.hypot(pc["cx"] - up["x"], pc["cy"] - up["y"]) <= tol:
                        used.add(i)
                        t_ufp += 1
                        break
            for a_name, b_name in sw.get("isolated_pairs", []):
                t_iso += 1
                if a_name in matched_by_name and b_name in matched_by_name:
                    t_iso_eval += 1
                    na = matched_by_name[a_name]["net"]
                    nb = matched_by_name[b_name]["net"]
                    if na is None or nb is None or na != nb:
                        t_iso_pass += 1

        sw_preds = sum(1 for pc in port_comps if pc["port_kind"] == "switch_pin")
        tot_switch_preds += sw_preds
        tot_wired += t_w
        hit_wired += t_h
        hit_wired_routed += t_r
        tot_unwired += t_u
        fp_unwired += t_ufp
        tot_iso += t_iso
        eval_iso += t_iso_eval
        pass_iso += t_iso_pass
        per_tile.append({
            "tile_id": tile["tile_id"],
            "family": tile["family"],
            "wired_hit": t_h,
            "wired_routed": t_r,
            "wired_gt": t_w,
            "unwired_fp": t_ufp,
            "unwired_gt": t_u,
            "iso_pass": t_iso_pass,
            "iso_eval": t_iso_eval,
            "iso_total": t_iso,
            "switch_pin_preds": sw_preds,
            "all_ext_ports": len(port_comps),
        })

    return {
        "mode": "end_to_end",
        "wired_hit": hit_wired,
        "wired_routed": hit_wired_routed,
        "wired_total": tot_wired,
        "wired_recall": round(hit_wired / max(1, tot_wired), 4),
        "routed_recall": round(hit_wired_routed / max(1, tot_wired), 4),
        "unwired_fp": fp_unwired,
        "unwired_total": tot_unwired,
        "iso_pass": pass_iso,
        "iso_eval": eval_iso,
        "iso_total": tot_iso,
        "iso_rate": round(pass_iso / max(1, eval_iso), 4) if eval_iso else 1.0,
        "switch_pin_preds": tot_switch_preds,
        "per_tile": per_tile,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen Switch & Socket Pin Benchmark")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--detector-only", action="store_true")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.detector_only:
        res = evaluate_detector_only(manifest, args.weights, conf_thresh=args.conf)
    else:
        res = evaluate_end_to_end(manifest)

    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(f"=== Switch & Socket Benchmark ({res['mode']}) ===")
    for row in res["per_tile"]:
        if res["mode"] == "detector_only":
            print(
                f"  {row['tile_id']:30s} [{row['family']:20s}] "
                f"wired={row['wired_hit']:2d}/{row['wired_gt']:2d} "
                f"dir={row['dir_ok']:2d}/{row['wired_hit']:2d} "
                f"unwired_fp={row['unwired_fp']}/{row['unwired_gt']} preds={row['preds']:2d}"
            )
        else:
            print(
                f"  {row['tile_id']:30s} [{row['family']:20s}] "
                f"wired={row['wired_hit']:2d}/{row['wired_gt']:2d} "
                f"routed={row['wired_routed']:2d}/{row['wired_gt']:2d} "
                f"unwired_fp={row['unwired_fp']}/{row['unwired_gt']} "
                f"iso={row['iso_pass']}/{row['iso_eval']} "
                f"sw_preds={row['switch_pin_preds']:2d}"
            )
    if res["mode"] == "detector_only":
        print(
            f"TOTAL wired_recall={res['wired_hit']}/{res['wired_total']} ({res['wired_recall']:.1%}) "
            f"prec~={res['wired_precision_approx']:.1%} F1~={res['wired_f1_approx']:.1%} "
            f"exit_dir={res['exit_dir_acc']:.1%} unwired_fp={res['unwired_fp']}/{res['unwired_total']}"
        )
    else:
        print(
            f"TOTAL wired_recall={res['wired_hit']}/{res['wired_total']} ({res['wired_recall']:.1%}) "
            f"routed={res['wired_routed']}/{res['wired_total']} ({res['routed_recall']:.1%}) "
            f"unwired_fp={res['unwired_fp']}/{res['unwired_total']} "
            f"iso={res['iso_pass']}/{res['iso_eval']} ({res['iso_rate']:.1%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
