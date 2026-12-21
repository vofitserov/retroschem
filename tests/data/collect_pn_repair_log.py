#!/usr/bin/env python3
"""Run check set + golden set, logging every _repair_part_number_ocr(input) call and scoring.

Usage: python tests/data/collect_pn_repair_log.py OUT.json
Writes {"inputs": {raw: count}, "check": {...}, "golden_composite": float}.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import ablate  # noqa: E402
import backend.ocr.repair as repair  # noqa: E402

calls: collections.Counter = collections.Counter()
_orig = repair._repair_part_number_ocr


def _logged(cand: str) -> str:
    calls[cand] += 1
    return _orig(cand)


spec = []
for mod in ("backend.ocr.classify", "backend.ocr.raw_box", "backend.vector_decomp.ocr_annotator", "backend.ocr.repair"):
    spec.append((mod, "_repair_part_number_ocr", _logged))
res = ablate.score(spec)
res.pop("check_per_tile", None)
res["inputs"] = dict(calls)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, sort_keys=True))
print(json.dumps({k: v for k, v in res.items() if k != "inputs"}, indent=1), len(calls))
