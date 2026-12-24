#!/usr/bin/env python3
"""Regression gate for refactors.

Two checks:
  1. Exact output fingerprints: runs the full pipeline on a fixed input set (20 held-out
     Gemini-eval tiles + optional full sheets) and hashes the canonical schematic output.
     A pure refactor must reproduce every fingerprint bit-for-bit.
  2. Frozen Golden Eval metrics (composite / component / connection F1, HN FPs, ...).
     Behaviour-changing edits must not drop below the recorded baseline.

Usage:
  ./.venv/bin/python tools/regression_gate.py snapshot --out tools/baselines/base.json [--full]
  ./.venv/bin/python tools/regression_gate.py compare  --baseline tools/baselines/base.json [--full]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

TILES_MANIFEST = REPO / "training/sources/tiles/manifest.json"
FULL_SHEETS = ["schematics/toshiba_sa725.jpg", "schematics/yamaha_cr620.jpg"]
GOLDEN_KEYS = (
    "composite_score",
    "component_f1",
    "connection_f1",
    "connection_f1_micro",
    "rare_class_f1",
    "refdes_recall",
    "refdes_exact_match",
    "value_accuracy",
    "hard_negative_fps",
    "auto_number_violations",
    "false_junction_on_plus_rate",
)
# Metrics where lower is better
LOWER_IS_BETTER = {"hard_negative_fps", "auto_number_violations", "false_junction_on_plus_rate"}


# Untracked (gitignored) data the gate needs; symlinked from RETROSCHEM_DATA_ROOT when the
# gate runs inside a separate git worktree / workspace copy.
_UNTRACKED_DATA = ["training/sources/tiles/images", "training/multi_brand_tiles/images"]


def _ensure_data() -> None:
    import os

    root = os.environ.get("RETROSCHEM_DATA_ROOT")
    if not root:
        return
    for rel in _UNTRACKED_DATA:
        dst, src = REPO / rel, Path(root) / rel
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)


def _inputs(full: bool) -> List[Path]:
    man = json.loads(TILES_MANIFEST.read_text())
    tiles = [REPO / t["repo_image_path"] for t in man["tiles"] if t.get("in_gemini_eval_subset")]
    paths = sorted(p for p in tiles if p.is_file())
    if len(paths) < len(tiles):
        raise SystemExit(f"missing {len(tiles) - len(paths)} gate tiles; set RETROSCHEM_DATA_ROOT")
    if full:
        paths += [REPO / p for p in FULL_SHEETS if (REPO / p).is_file()]
    return paths


def _r(v: Any) -> Any:
    """Round floats so harmless FP noise never flips a fingerprint."""
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, dict):
        return {k: _r(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_r(x) for x in v]
    return v


def _canonical(sch: Any) -> Dict[str, Any]:
    d = sch.model_dump() if hasattr(sch, "model_dump") else dict(sch)
    comps = sorted(
        (
            (
                c.get("type"), c.get("x"), c.get("y"), c.get("rotation"), c.get("refdes"),
                c.get("value"), c.get("part_number"), _r(c.get("custom_pins")),
            )
            for c in d.get("components", [])
        ),
        key=repr,
    )
    wires = sorted(
        (min((w["x1"], w["y1"]), (w["x2"], w["y2"])), max((w["x1"], w["y1"]), (w["x2"], w["y2"])))
        for w in d.get("wires", [])
    )
    juncs = sorted((j.get("x"), j.get("y")) for j in d.get("junctions", []))
    labels = sorted((l.get("x"), l.get("y"), l.get("text") or l.get("name")) for l in d.get("labels", []))
    return {"components": comps, "wires": wires, "junctions": juncs, "labels": labels}


def _fingerprint(path: Path) -> Dict[str, Any]:
    from backend.models import CVOptions
    from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif

    t0 = time.perf_counter()
    res = extract_schematic_from_gif(path.read_bytes(), filename=path.name, options=CVOptions())
    dt = time.perf_counter() - t0
    canon = _canonical(res["schematic"])
    blob = json.dumps(canon, sort_keys=True, default=str).encode()
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "counts": {k: len(v) for k, v in canon.items()},
        "seconds": round(dt, 2),
        "canonical": canon,
    }


def _golden() -> Dict[str, Any]:
    from training.pipeline.golden_eval import evaluate_pipeline_on_golden_set

    rep = evaluate_pipeline_on_golden_set()
    return {k: rep.get(k) for k in GOLDEN_KEYS}


def snapshot(full: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {"inputs": {}, "golden": _golden()}
    for p in _inputs(full):
        out["inputs"][str(p.relative_to(REPO))] = _fingerprint(p)
        fp = out["inputs"][str(p.relative_to(REPO))]
        print(f"  {p.name:45s} {fp['sha256'][:12]} {fp['counts']} {fp['seconds']}s", flush=True)
    return out


def _diff_canon(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    msgs = []
    for key in ("components", "wires", "junctions", "labels"):
        sa = {json.dumps(x, default=str) for x in a.get(key, [])}
        sb = {json.dumps(x, default=str) for x in b.get(key, [])}
        if sa != sb:
            msgs.append(f"{key}: -{len(sa - sb)} +{len(sb - sa)}")
            for x in sorted(sa - sb)[:3]:
                msgs.append(f"    - {x[:160]}")
            for x in sorted(sb - sa)[:3]:
                msgs.append(f"    + {x[:160]}")
    return msgs


def compare(baseline: Dict[str, Any], current: Dict[str, Any]) -> Tuple[bool, bool]:
    exact = True
    for name, base_fp in baseline["inputs"].items():
        cur_fp = current["inputs"].get(name)
        if cur_fp is None:
            continue
        if cur_fp["sha256"] != base_fp["sha256"]:
            exact = False
            print(f"CHANGED {name}: {base_fp['counts']} -> {cur_fp['counts']}")
            for m in _diff_canon(base_fp["canonical"], cur_fp["canonical"]):
                print("  " + m)
    metrics_ok = True
    print("\nGolden eval:")
    for k in GOLDEN_KEYS:
        b, c = baseline["golden"].get(k), current["golden"].get(k)
        if b is None or c is None:
            continue
        worse = (c > b + 1e-9) if k in LOWER_IS_BETTER else (c < b - 1e-9)
        metrics_ok &= not worse
        print(f"  {k:30s} {b} -> {c} {'WORSE' if worse else ''}")
    print(f"\nexact_outputs={'IDENTICAL' if exact else 'CHANGED'}  metrics={'OK' if metrics_ok else 'REGRESSED'}")
    return exact, metrics_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("snapshot", "compare"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--full", action="store_true", help="also fingerprint 134 MP full sheets")
    args = ap.parse_args()
    _ensure_data()

    if args.mode == "snapshot":
        snap = snapshot(args.full)
        out = args.out or (REPO / "tools/baselines/baseline.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(snap, default=str))
        print(f"golden: {snap['golden']}\nwrote {out}")
        return 0

    base = json.loads(args.baseline.read_text())
    cur = snapshot(args.full)
    exact, ok = compare(base, cur)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
