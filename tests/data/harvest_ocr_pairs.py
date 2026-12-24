#!/usr/bin/env python3
"""Harvest real OCR (raw_text -> ground-truth text/category) pairs from labeled tiles.

Runs `extract_ocr_tokens` on every tile of training/sources/ocr_labels (Gemini-labeled
boxes with text + category), matches each OCR token to the GT box it overlaps most, and
writes tests/data/ocr_pn_corpus.json: [{"raw", "gt", "cat", "tile"}].

Usage: python tests/data/harvest_ocr_pairs.py [OUT.json]
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from backend.models import CVOptions  # noqa: E402
from backend.recognition.stages.s1_scan import _preprocess_vintage_image
from backend.ocr.extract import extract_ocr_tokens  # noqa: E402


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter or 1)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "tests/data/ocr_pn_corpus.json"
    gt_by_tile = collections.defaultdict(list)
    for f in ("crops_train.jsonl", "crops_val.jsonl"):
        for line in (REPO / "training/sources/ocr_labels" / f).read_text().splitlines():
            d = json.loads(line)
            gt_by_tile[d["tile_image_path"]].append(d)
    rows = []
    for tile, gts in sorted(gt_by_tile.items()):
        p = REPO / tile
        if not p.is_file():
            print("missing", tile, file=sys.stderr)
            continue
        bgr = cv2.imread(str(p))
        gray, binary, _, _, _ = _preprocess_vintage_image(bgr, CVOptions(auto_deskew=False))
        toks, _ = extract_ocr_tokens(gray, binary, is_dense_sheet=False, bgr=bgr)
        for t in toks:
            best, best_iou = None, 0.3
            for g in gts:
                v = _iou(tuple(t.bbox), tuple(g["bbox"]))
                if v > best_iou:
                    best, best_iou = g, v
            if best is None:
                continue
            rows.append({"raw": t.raw_text, "gt": best["text"], "cat": best["category"], "tile": best["tile_id"]})
        print(tile, len(toks), file=sys.stderr)
    out.write_text(json.dumps(rows, indent=0, ensure_ascii=False))
    print(len(rows), "pairs ->", out)


if __name__ == "__main__":
    main()
