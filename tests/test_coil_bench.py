"""Unit tests for Phase 0 Frozen Coil-Winding Benchmark (`training/benchmarks/coils/` & `tools/coil_bench.py`).

Verifies:
  - Canonical 4-way coil orientation right-hand rule (`R0`, `R90`, `R180`, `R270`)
    and screen-space bulge normal `b = (d_y, -d_x)` matching `frontend/js/symbols.js`.
  - Pixel bulge-side ink verification across all 4 rotations (correctly oriented vs swapped).
  - Pure scoring logic (`score_tile`, `aggregate_results`): strict `ind` F1, legacy
    `transformer` coverage, partial-border ignoring, 4-way orientation accuracy,
    2/3/4-pin accuracy, and per-pin localization error (px).
  - Zero-leakage exclusion loading in `training.pipeline.config.load_all_exclusions()`
    (isolated fixture + real frozen `training/benchmarks/coils/manifest.json`, zero overlap
    with `golden_eval`, zero pairwise tile overlap).
  - `EVAL_SUITES["coils"]` registration in `training.pipeline.trainers`.
  - Full manifest integrity (SHA-256 checksums, image dimensions, canonical `p0->p1`
    and `tap1`/`tap2` ordering, pixel bulge-side agreement, brand/orientation/pin coverage).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vintage_library import transform_point
from tools.coil_bench import (
    BULGE_SIDE_TO_ROT,
    ROT_TO_BULGE_SIDE,
    aggregate_results,
    bulge_normal_from_p0_p1,
    measure_pixel_bulge_margin,
    orientation_from_p0_p1,
    score_tile,
)
from training.pipeline.config import load_all_exclusions
from training.pipeline.trainers import EVAL_SUITES

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "training" / "benchmarks" / "coils" / "manifest.json"
AUDIT_PATH = REPO_ROOT / "training" / "benchmarks" / "coils" / "audit_summary.json"


# ---------------------------------------------------------------------------
# 1. Canonical 4-Way Geometry & Pixel Bulge-Side Verifier
# ---------------------------------------------------------------------------

def _draw_synthetic_coil(rot: str, size: int = 160):
    """Draw a clean 4-hump open-semicircle coil in canonical rotation `rot`."""
    img = np.full((size, size), 255, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    spine = 14
    hump_r = 14
    n_humps = 4
    span = n_humps * 2 * hump_r  # 112 px

    # Build points in canonical R0 local frame: p0=(0, -span/2), p1=(0, +span/2), humps bulge +x
    p0_loc = (0.0, -span / 2.0)
    p1_loc = (0.0, +span / 2.0)

    def _xform(lx: float, ly: float):
        tx, ty = transform_point(lx, ly, rot)
        return (cx + tx, cy + ty)

    pts = []
    for k in range(n_humps):
        y0 = -span / 2.0 + k * (2 * hump_r)
        for s in range(17):
            th = math.pi * s / 16.0
            lx = hump_r * math.sin(th)
            ly = y0 + (2 * hump_r) * (s / 16.0)
            pts.append(_xform(lx, ly))

    poly = np.array([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)
    cv2.polylines(img, [poly], isClosed=False, color=0, thickness=3, lineType=cv2.LINE_AA)

    p0 = _xform(*p0_loc)
    p1 = _xform(*p1_loc)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = (min(xs) - 3.0, min(ys) - 3.0, max(xs) + 3.0, max(ys) + 3.0)
    return img, bbox, p0, p1


@pytest.mark.parametrize(
    "rot,expected_dp,expected_bulge,expected_side",
    [
        ("R0", (0, 1), (1, 0), "R"),
        ("R90", (-1, 0), (0, 1), "B"),
        ("R180", (0, -1), (-1, 0), "L"),
        ("R270", (1, 0), (0, -1), "T"),
    ],
)
def test_canonical_four_way_orientation_and_pixel_bulge_check(rot, expected_dp, expected_bulge, expected_side):
    assert ROT_TO_BULGE_SIDE[rot] == expected_side
    assert BULGE_SIDE_TO_ROT[expected_side] == rot

    img, bbox, p0, p1 = _draw_synthetic_coil(rot)
    assert orientation_from_p0_p1(p0, p1) == rot

    bx, by = bulge_normal_from_p0_p1(p0, p1)
    assert math.isclose(bx, expected_bulge[0], abs_tol=1e-6)
    assert math.isclose(by, expected_bulge[1], abs_tol=1e-6)

    # Forward unit vector d and bulge b satisfy screen-space cross product d x b = -1
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    assert math.isclose(ux, expected_dp[0], abs_tol=1e-6)
    assert math.isclose(uy, expected_dp[1], abs_tol=1e-6)
    assert math.isclose(ux * by - uy * bx, -1.0, abs_tol=1e-6)

    # Correctly ordered (p0, p1) yields strong positive pixel bulge margin
    ok_res = measure_pixel_bulge_margin(img, bbox, p0, p1)
    assert ok_res["agrees"] is True
    assert ok_res["bulge_margin"] > 0.25

    # Swapping (p0, p1) by 180 deg flips bulge margin negative!
    swapped_res = measure_pixel_bulge_margin(img, bbox, p1, p0)
    assert swapped_res["agrees"] is False
    assert swapped_res["bulge_margin"] < -0.25


# ---------------------------------------------------------------------------
# 2. Scoring Logic Unit Tests
# ---------------------------------------------------------------------------

def test_score_tile_and_aggregate_metrics():
    gt_windings = [
        {
            "winding_id": "w0_2pin_R0",
            "topology": "standalone",
            "is_partial_on_border": False,
            "bbox_xyxy": [100.0, 100.0, 130.0, 200.0],
            "rotation": "R0",
            "pin_count": 2,
            "keypoints": {
                "p0": {"x": 100.0, "y": 100.0},
                "p1": {"x": 100.0, "y": 200.0},
                "tap1": None,
                "tap2": None,
            },
        },
        {
            "winding_id": "w1_3pin_R180",
            "topology": "transformer_2w",
            "is_partial_on_border": False,
            "bbox_xyxy": [200.0, 100.0, 230.0, 200.0],
            "rotation": "R180",
            "pin_count": 3,
            "keypoints": {
                "p0": {"x": 230.0, "y": 200.0},
                "p1": {"x": 230.0, "y": 100.0},
                "tap1": {"x": 230.0, "y": 150.0},
                "tap2": None,
            },
        },
        {
            "winding_id": "w2_4pin_R90",
            "topology": "transformer_2w",
            "is_partial_on_border": False,
            "bbox_xyxy": [300.0, 300.0, 420.0, 330.0],
            "rotation": "R90",
            "pin_count": 4,
            "keypoints": {
                "p0": {"x": 420.0, "y": 300.0},
                "p1": {"x": 300.0, "y": 300.0},
                "tap1": {"x": 380.0, "y": 300.0},
                "tap2": {"x": 340.0, "y": 300.0},
            },
        },
        {
            "winding_id": "w3_border_partial",
            "topology": "standalone",
            "is_partial_on_border": True,
            "bbox_xyxy": [0.0, 500.0, 24.0, 560.0],
            "rotation": "R0",
            "pin_count": 2,
            "keypoints": {"p0": {"x": 0.0, "y": 500.0}, "p1": {"x": 0.0, "y": 560.0}, "tap1": None, "tap2": None},
        },
    ]

    preds = [
        # Perfect 2-pin R0 match (offset by 3px in x on p0, 4px in y on p1)
        {
            "comp_type": "ind",
            "bbox_xyxy": [101.0, 99.0, 131.0, 201.0],
            "confidence": 0.92,
            "rotation": "R0",
            "keypoints": {
                "p0": {"x": 103.0, "y": 100.0, "conf": 0.95},
                "p1": {"x": 100.0, "y": 204.0, "conf": 0.95},
                "tap1": {"x": 0.0, "y": 0.0, "conf": 0.05},
                "tap2": {"x": 0.0, "y": 0.0, "conf": 0.02},
            },
        },
        # Matched 3-pin winding but 180-deg flipped (R0 instead of R180) and missed tap1
        {
            "comp_type": "ind",
            "bbox_xyxy": [198.0, 102.0, 232.0, 199.0],
            "confidence": 0.85,
            "rotation": "R0",
            "keypoints": {
                "p0": {"x": 230.0, "y": 100.0, "conf": 0.90},
                "p1": {"x": 230.0, "y": 200.0, "conf": 0.90},
                "tap1": {"x": 0.0, "y": 0.0, "conf": 0.10},
                "tap2": {"x": 0.0, "y": 0.0, "conf": 0.05},
            },
        },
        # Legacy monolithic transformer covering w2_4pin_R90
        {
            "comp_type": "transformer",
            "bbox_xyxy": [290.0, 290.0, 430.0, 380.0],
            "confidence": 0.80,
            "rotation": "R0",
            "keypoints": {},
        },
        # Prediction on the partial border coil -> must NOT count as FP!
        {
            "comp_type": "ind",
            "bbox_xyxy": [0.0, 502.0, 22.0, 558.0],
            "confidence": 0.70,
            "rotation": "R0",
            "keypoints": {"p0": {"x": 0.0, "y": 502.0, "conf": 0.9}, "p1": {"x": 0.0, "y": 558.0, "conf": 0.9}},
        },
        # Genuine false positive `ind`
        {
            "comp_type": "ind",
            "bbox_xyxy": [600.0, 600.0, 630.0, 680.0],
            "confidence": 0.60,
            "rotation": "R0",
            "keypoints": {},
        },
    ]

    tr = score_tile(gt_windings, preds, tile_ctx={"tile_id": "t0", "brand": "pioneer"}, allow_legacy_transformer=True)
    assert tr["gt_complete"] == 3
    assert tr["gt_partial"] == 1
    assert tr["strict_tp"] == 2
    assert tr["strict_fp"] == 1  # border-partial ind ignored; only x=600 ind is FP
    assert tr["strict_fn"] == 1
    assert tr["legacy_tp"] == 3
    assert tr["legacy_tx_matched_windings"] == 1

    agg = aggregate_results([tr])
    assert agg["strict_ind"]["precision"] == round(2 / 3, 4)
    assert agg["strict_ind"]["recall"] == round(2 / 3, 4)
    assert agg["strict_ind"]["winding_f1"] == round(2 / 3, 4)
    assert agg["legacy_with_transformer"]["recall"] == 1.0
    assert agg["orientation"]["orient_4way_ok"] == 1
    assert agg["orientation"]["orient_4way_acc"] == 0.5
    assert agg["orientation"]["axis_2way_acc"] == 1.0
    assert agg["orientation"]["flipped_180_count"] == 1
    assert agg["pin_count"]["exact_ok"] == 1
    assert agg["pin_count"]["pin_count_acc"] == 0.5
    # On w0: p0 err=3.0, p1 err=4.0 (unordered=3.5); on w1: flipped so unordered=0.0!
    assert agg["pin_localization_px"]["unordered_endpoints"]["mean_px"] == 1.75


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Exclusions & Eval Suite Registration
# ---------------------------------------------------------------------------

def test_eval_suite_coils_registered():
    assert "coils" in EVAL_SUITES
    assert EVAL_SUITES["coils"]["cmd"] == ["tools/coil_bench.py"]


def test_load_all_exclusions_includes_coil_bench_fixture(tmp_path: Path):
    cb_dir = tmp_path / "benchmarks" / "coils"
    cb_dir.mkdir(parents=True)
    fixture_manifest = {
        "version": "1.0.0",
        "frozen": True,
        "tiles": [
            {
                "tile_id": "cb_fixture_tile",
                "source_tile_id": "pioneer_sx750_val_001_ic",
                "schematic_id": "pioneer_sx750",
                "native_xyxy": [100, 200, 500, 700],
                "image_sha256": "deadbeef" * 8,
                "windings": [],
            }
        ],
        "exclusions": {
            "all_excluded_tile_ids": ["extra_overlapping_train_tile"],
            "excluded_image_sha256s": {"cafebabe" * 8: "extra_overlapping_train_tile"},
            "exclusion_rects_by_schematic": {"pioneer_sx750": [[100, 200, 400, 500]]},
        },
    }
    (cb_dir / "manifest.json").write_text(json.dumps(fixture_manifest), encoding="utf-8")

    excl = load_all_exclusions(training_root=tmp_path)
    assert "cb_fixture_tile" in excl["excluded_tile_ids"]
    assert "pioneer_sx750_val_001_ic" in excl["excluded_tile_ids"]
    assert "extra_overlapping_train_tile" in excl["excluded_tile_ids"]
    assert ("deadbeef" * 8) in excl["excluded_sha256s"]
    assert ("cafebabe" * 8) in excl["excluded_sha256s"]
    assert (100, 200, 400, 500) in excl["exclusion_rects_by_schematic"]["pioneer_sx750"]


# ---------------------------------------------------------------------------
# 4. Frozen Real `training/benchmarks/coils/` Manifest & Audit Integrity
# ---------------------------------------------------------------------------

def test_frozen_coil_bench_manifest_integrity_and_zero_leakage():
    assert MANIFEST_PATH.is_file(), "training/benchmarks/coils/manifest.json must exist"
    assert AUDIT_PATH.is_file(), "training/benchmarks/coils/audit_summary.json must exist"

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["pin_count_distribution"]["kpt_shape_4_3_meets_98pct_gate"] is True

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert man.get("frozen") is True
    tiles = man.get("tiles") or []
    assert len(tiles) >= 12

    excl = load_all_exclusions()
    ge_man = json.loads((REPO_ROOT / "training/benchmarks/golden/manifest.json").read_text(encoding="utf-8"))
    b2s = {"pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620", "toshiba": "toshiba_sa725"}

    brands = set()
    rotations = set()
    pin_counts = set()
    topologies = set()
    complete_windings = 0

    for idx, t in enumerate(tiles):
        tid = t["tile_id"]
        sid = t["schematic_id"]
        img_p = REPO_ROOT / t["image_path"]
        assert img_p.is_file(), f"Missing bench image: {img_p}"

        # SHA-256 checksum matches disk
        actual_sha = hashlib.sha256(img_p.read_bytes()).hexdigest()
        assert actual_sha == t["image_sha256"], f"SHA mismatch on {tid}"

        # Exclusions wired into config.load_all_exclusions()
        assert tid in excl["excluded_tile_ids"], f"{tid} missing from load_all_exclusions()"
        assert actual_sha in excl["excluded_sha256s"], f"SHA for {tid} missing from load_all_exclusions()"
        assert sid in excl["exclusion_rects_by_schematic"], f"{sid} missing exclusion rects"

        # Dimensions match image
        im = cv2.imread(str(img_p))
        assert im is not None
        h, w = im.shape[:2]
        assert [w, h] == t["image_size"], f"Size mismatch on {tid}"

        # Mutually disjoint with all other coil_bench tiles
        ax0, ay0, ax1, ay1 = t["native_xyxy"]
        for j in range(idx + 1, len(tiles)):
            o = tiles[j]
            if o["schematic_id"] == sid:
                bx0, by0, bx1, by1 = o["native_xyxy"]
                assert max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0)) == 0, (
                    f"coil_bench tiles overlap: {tid} vs {o['tile_id']}"
                )

        # Zero overlap with golden_eval
        for gt in ge_man["tiles"]:
            if gt.get("pixel_bbox") and b2s.get(gt["brand"]) == sid:
                gx, gy, gw, gh = gt["pixel_bbox"]
                assert max(0, min(ax1, gx + gw) - max(ax0, gx)) * max(0, min(ay1, gy + gh) - max(ay0, gy)) == 0, (
                    f"coil_bench tile {tid} overlaps golden_eval {gt['tile_id']}"
                )

        brands.add(t["brand"])
        for w_obj in t["windings"]:
            if w_obj.get("is_partial_on_border"):
                continue
            complete_windings += 1
            rot = w_obj["rotation"]
            rotations.add(rot)
            topologies.add(w_obj["topology"])
            kpts = w_obj["keypoints"]
            p0 = (kpts["p0"]["x"], kpts["p0"]["y"])
            p1 = (kpts["p1"]["x"], kpts["p1"]["y"])
            assert orientation_from_p0_p1(p0, p1) == rot, f"p0->p1 disagrees with rotation on {tid}:{w_obj['winding_id']}"
            pc = 2 + (1 if kpts.get("tap1") else 0) + (1 if kpts.get("tap2") else 0)
            assert pc == w_obj["pin_count"]
            pin_counts.add(pc)
            # If 4-pin, verify tap1 is closer to p0 than tap2 along p0->p1
            if kpts.get("tap1") and kpts.get("tap2"):
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                t1_proj = (kpts["tap1"]["x"] - p0[0]) * dx + (kpts["tap1"]["y"] - p0[1]) * dy
                t2_proj = (kpts["tap2"]["x"] - p0[0]) * dx + (kpts["tap2"]["y"] - p0[1]) * dy
                assert t1_proj < t2_proj, f"tap1 must be closer to p0 than tap2 on {tid}:{w_obj['winding_id']}"
            # Pixel bulge verification record must agree with canonical right-hand rule
            pv = w_obj.get("pixel_verification") or {}
            assert pv.get("agrees") is True, f"Pixel bulge check failed on {tid}:{w_obj['winding_id']}"

    assert 40 <= complete_windings <= 60, f"Expected 40-60 windings, got {complete_windings}"
    assert brands == {"pioneer", "toshiba", "yamaha"}
    assert rotations == {"R0", "R90", "R180", "R270"}
    assert {2, 3, 4}.issubset(pin_counts)
    assert "standalone" in topologies
    assert any(tp.startswith("transformer_") for tp in topologies)
