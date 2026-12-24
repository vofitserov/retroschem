"""
Unit tests for Phase 3.1 Vision Schema, Tiler, Detector, Frontend Mirror, and
Rigid 90-deg Rotation Right-Hand-Rule Invariance for Independent Coil Windings.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vintage_library import transform_point
from backend.vision_model.detector import (
    VisionDetector,
    infer_rotation_from_keypoints,
)
from backend.vision_model.schema import (
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    COMPONENT_CLASS_IDS,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    TRANSFORMER_CLASS_ID,
    VisionDetection,
    VisionKeypoint,
)
from backend.vision_model.tiler import (
    _SYMMETRIC_TWO_PIN_CLASSES,
    _TileDetectionCandidate,
    _align_keypoints_to_anchor,
    _fuse_detection_cluster,
)
from tools.coil_bench import measure_pixel_bulge_margin, orientation_from_p0_p1
from training.datagen.build_symbol_pose import (
    _rotate_image_and_objs,
    convert_gt_label_to_objects,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_schema_ind_4_keypoints_and_reserved_transformer_slot():
    assert NUM_CLASSES == 26
    assert CLASS_NAMES[3] == "ind"
    assert CLASS_NAMES[4] == "transformer"
    assert TRANSFORMER_CLASS_ID == 4
    assert CLASS_TO_ID["ind"] == 3
    assert CLASS_TO_ID["transformer"] == 4
    # IDs 5..25 preserved bit-for-bit
    assert CLASS_TO_ID["antenna"] == 5
    assert CLASS_TO_ID["crystal"] == 25
    assert CLASS_PIN_NAMES["ind"] == ("p0", "p1", "tap1", "tap2")
    assert CLASS_PIN_COUNT["ind"] == 4


def test_frontend_training_js_mirrors_ind_pin_names():
    js_text = (REPO_ROOT / "frontend" / "js" / "training" / "state.js").read_text(encoding="utf-8")
    assert 'ind: ["p0", "p1", "tap1", "tap2"]' in js_text


@pytest.mark.parametrize(
    "p0,p1,expected_rot",
    [
        ((100.0, 100.0), (100.0, 200.0), "R0"),    # top -> bottom, bulge RIGHT (+x)
        ((200.0, 100.0), (100.0, 100.0), "R90"),   # right -> left, bulge DOWN (+y)
        ((100.0, 200.0), (100.0, 100.0), "R180"),  # bottom -> top, bulge LEFT (-x)
        ((100.0, 100.0), (200.0, 100.0), "R270"),  # left -> right, bulge UP (-y)
    ],
)
def test_infer_rotation_from_keypoints_ind_matches_coil_bench_4way(p0, p1, expected_rot):
    kpts = [
        VisionKeypoint("p0", p0[0], p0[1], 0.95),
        VisionKeypoint("p1", p1[0], p1[1], 0.95),
        VisionKeypoint("tap1", 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.90),
        VisionKeypoint("tap2", 0.0, 0.0, 0.02),
    ]
    bbox = (80, 80, 140, 140)
    rot_det = infer_rotation_from_keypoints("ind", kpts, bbox)
    rot_bench = orientation_from_p0_p1(p0, p1)
    assert rot_det == expected_rot
    assert rot_det == rot_bench


def test_detector_preserves_ind_taps_and_suppresses_retired_transformer():
    det = VisionDetector(conf_threshold=0.25)
    kpt_ch = NUM_KEYPOINTS * KPT_DIMS
    raw = np.zeros((1, 4 + NUM_CLASSES + kpt_ch, 4), dtype=np.float32)

    # Anchor 0: 2-pin vertical R0 coil (p0 top, p1 bottom, tap1/tap2 low conf)
    raw[0, 0:4, 0] = [100.0, 150.0, 32.0, 90.0]
    raw[0, 4 + 3, 0] = 0.92
    raw[0, 4 + NUM_CLASSES : 4 + NUM_CLASSES + kpt_ch, 0] = [
        90.0, 105.0, 0.96,
        90.0, 195.0, 0.95,
        0.0, 0.0, 0.04,
        0.0, 0.0, 0.02,
    ]

    # Anchor 1: 3-pin R180 coil (p0 bottom, p1 top, tap1 visible)
    raw[0, 0:4, 1] = [260.0, 150.0, 34.0, 96.0]
    raw[0, 4 + 3, 1] = 0.89
    raw[0, 4 + NUM_CLASSES : 4 + NUM_CLASSES + kpt_ch, 1] = [
        275.0, 198.0, 0.94,
        275.0, 102.0, 0.93,
        275.0, 150.0, 0.88,
        0.0, 0.0, 0.03,
    ]

    # Anchor 2: 4-pin R90 coil (p0 right, p1 left, tap1 & tap2 visible)
    raw[0, 0:4, 2] = [440.0, 300.0, 120.0, 34.0]
    raw[0, 4 + 3, 2] = 0.87
    raw[0, 4 + NUM_CLASSES : 4 + NUM_CLASSES + kpt_ch, 2] = [
        500.0, 285.0, 0.92,
        380.0, 285.0, 0.91,
        460.0, 285.0, 0.84,
        420.0, 285.0, 0.81,
    ]

    # Anchor 3: Stray retired class-4 transformer box overlapping nothing -> must be suppressed
    raw[0, 0:4, 3] = [150.0, 450.0, 100.0, 100.0]
    raw[0, 4 + TRANSFORMER_CLASS_ID, 3] = 0.88
    raw[0, 4 + 3, 3] = 0.72  # ind on same anchor should win instead of being stolen by class 4!
    raw[0, 4 + NUM_CLASSES : 4 + NUM_CLASSES + kpt_ch, 3] = [
        100.0, 450.0, 0.90,
        200.0, 450.0, 0.90,
        0.0, 0.0, 0.01,
        0.0, 0.0, 0.01,
    ]

    boxes, scores, cids, kpts = det._decode_raw_output(raw, 1.0, 1.0, 0, 0, 0.0, 0.0, 0.25)
    res = det._postprocess_raw(
        boxes, scores, cids, kpts,
        img_w=640, img_h=640, comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.30, model_name="v8_coils.onnx", elapsed_ms=1.0, tiled=False,
    )

    assert all(d.comp_type != "transformer" for d in res.detections)
    inds = sorted([d for d in res.detections if d.comp_type == "ind"], key=lambda d: (round(d.cy, -1), d.cx))
    assert len(inds) == 4

    # 2-pin R0
    d0 = inds[0]
    assert d0.rotation == "R0"
    assert [kp.name for kp in d0.keypoints] == ["p0", "p1", "tap1", "tap2"]
    assert [p["name"] for p in d0.to_ports(min_conf=0.25)] == ["p0", "p1"]

    # 3-pin R180
    d1 = inds[1]
    assert d1.rotation == "R180"
    assert [p["name"] for p in d1.to_ports(min_conf=0.25)] == ["p0", "p1", "tap1"]

    # 4-pin R90
    d2 = inds[2]
    assert d2.rotation == "R90"
    assert [p["name"] for p in d2.to_ports(min_conf=0.25)] == ["p0", "p1", "tap1", "tap2"]

    # Anchor 3 decoded as `ind` R270 instead of being stolen by retired class 4
    d3 = inds[3]
    assert d3.rotation == "R270"
    assert [p["name"] for p in d3.to_ports(min_conf=0.25)] == ["p0", "p1"]


def test_tiler_never_flips_ind_orientation_and_preserves_taps():
    assert "ind" not in _SYMMETRIC_TWO_PIN_CLASSES
    assert "res" in _SYMMETRIC_TWO_PIN_CLASSES
    assert "cap" in _SYMMETRIC_TWO_PIN_CLASSES

    anchor_kpts = [
        VisionKeypoint("p0", 100.0, 200.0, 0.95),  # R180: bottom -> top
        VisionKeypoint("p1", 100.0, 100.0, 0.95),
        VisionKeypoint("tap1", 100.0, 150.0, 0.88),
        VisionKeypoint("tap2", 0.0, 0.0, 0.02),
    ]
    # Suppose an adjacent tile had p0/p1 flipped by mistake
    flipped_cand_kpts = [
        VisionKeypoint("p0", 100.0, 100.0, 0.70),
        VisionKeypoint("p1", 100.0, 200.0, 0.70),
        VisionKeypoint("tap1", 100.0, 151.0, 0.82),
        VisionKeypoint("tap2", 0.0, 0.0, 0.03),
    ]
    aligned = _align_keypoints_to_anchor("ind", anchor_kpts, flipped_cand_kpts)
    # Must preserve exact pin names (NOT swap p0 <-> p1!)
    assert aligned["p0"].y == 100.0
    assert aligned["p1"].y == 200.0

    # When fused in cluster, outlier flipped candidate points exceed max_kp_dist and anchor's R180 + tap1 survive!
    det_anchor = VisionDetection(
        class_id=3, comp_type="ind", bbox=(84, 98, 32, 104), cx=100.0, cy=150.0,
        confidence=0.95, rotation="R180", keypoints=anchor_kpts,
    )
    det_cand = VisionDetection(
        class_id=3, comp_type="ind", bbox=(84, 98, 32, 104), cx=100.0, cy=150.0,
        confidence=0.70, rotation="R0", keypoints=flipped_cand_kpts,
    )
    fused = _fuse_detection_cluster(
        [
            _TileDetectionCandidate(det=det_anchor, tile_id="t0", centeredness=0.95, weight=0.95),
            _TileDetectionCandidate(det=det_cand, tile_id="t1", centeredness=0.50, weight=0.50),
        ],
        img_w=640,
        img_h=640,
    )
    assert fused.rotation == "R180"
    ports = fused.to_ports(min_conf=0.25)
    assert [p["name"] for p in ports] == ["p0", "p1", "tap1"]


def test_rigid_90deg_rotation_preserves_coil_right_hand_rule():
    """Verify `_rotate_image_and_objs` preserves screen-space right-hand-rule `b = (d_y, -d_x)`
    and positive pixel bulge margin across all 4 rigid rotations (0, 90, 180, 270 deg CW)."""
    size = 240
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    cx, cy = 120.0, 120.0
    hump_r = 14.0
    n_humps = 4
    span = n_humps * 2 * hump_r  # 112px

    # Canonical R0 coil: p0 top (120, 64) -> p1 bottom (120, 176), humps bulge RIGHT (+x)
    pts = []
    for k in range(n_humps):
        y0 = cy - 0.5 * span + k * (2 * hump_r)
        for s in range(17):
            th = math.pi * s / 16.0
            pts.append((cx + hump_r * math.sin(th), y0 + (2 * hump_r) * (s / 16.0)))
    poly = np.array([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)
    cv2.polylines(img, [poly], False, (0, 0, 0), 3, cv2.LINE_AA)

    p0 = (cx, cy - 0.5 * span)
    p1 = (cx, cy + 0.5 * span)
    tap1 = (cx, cy - 0.15 * span)
    tap2 = (cx, cy + 0.25 * span)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    obj = {
        "cid": 3,
        "xyxy": (min(xs) - 3.0, min(ys) - 3.0, max(xs) + 3.0, max(ys) + 3.0),
        "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (tap1[0], tap1[1], 2), (tap2[0], tap2[1], 2)],
    }

    expected_rots = {0: "R0", 1: "R90", 2: "R180", 3: "R270"}
    for k, exp_rot in expected_rots.items():
        r_img, r_objs = _rotate_image_and_objs(img, [obj], k)
        ro = r_objs[0]
        rp0 = (ro["kpts"][0][0], ro["kpts"][0][1])
        rp1 = (ro["kpts"][1][0], ro["kpts"][1][1])
        rt1 = (ro["kpts"][2][0], ro["kpts"][2][1])
        rt2 = (ro["kpts"][3][0], ro["kpts"][3][1])
        assert orientation_from_p0_p1(rp0, rp1) == exp_rot

        # Pixel bulge margin must stay strongly positive!
        pv = measure_pixel_bulge_margin(r_img, ro["xyxy"], rp0, rp1)
        assert pv["agrees"] is True, f"rot_k={k} ({exp_rot}) failed pixel bulge check: {pv}"
        assert pv["bulge_margin"] > 0.25

        # tap1 must stay closer to p0 than tap2 along p0 -> p1!
        dx, dy = rp1[0] - rp0[0], rp1[1] - rp0[1]
        t1_proj = (rt1[0] - rp0[0]) * dx + (rt1[1] - rp0[1]) * dy
        t2_proj = (rt2[0] - rp0[0]) * dx + (rt2[1] - rp0[1]) * dy
        assert 0 < t1_proj < t2_proj


def test_convert_gt_label_exports_4kpt_ind_and_skips_transformer():
    label = {
        "image_w": 1000,
        "image_h": 1000,
        "components": [
            {
                "id": "E1",
                "type": "ind",
                "bbox_norm": [0.20, 0.20, 0.24, 0.35],
                "pins": [
                    {"name": "p0", "x_norm": 0.21, "y_norm": 0.20},
                    {"name": "p1", "x_norm": 0.21, "y_norm": 0.35},
                    {"name": "tap1", "x_norm": 0.21, "y_norm": 0.25},
                    {"name": "tap2", "x_norm": 0.21, "y_norm": 0.30},
                ],
                "is_partial_on_border": False,
            },
            {
                "id": "E2",
                "type": "transformer",
                "bbox_norm": [0.50, 0.50, 0.70, 0.70],
                "pins": [
                    {"name": "pri1", "x_norm": 0.50, "y_norm": 0.52},
                    {"name": "pri2", "x_norm": 0.50, "y_norm": 0.68},
                    {"name": "sec1", "x_norm": 0.70, "y_norm": 0.52},
                    {"name": "sec2", "x_norm": 0.70, "y_norm": 0.68},
                ],
                "is_partial_on_border": False,
            },
        ],
    }
    objs, meta = convert_gt_label_to_objects(label)
    assert len(objs) == 1
    assert objs[0]["cid"] == 3
    assert [kv for _, _, kv in objs[0]["kpts"]] == [2, 2, 2, 2]
    assert len(meta["inds"]) == 1
    assert len(meta["ind_tapped"]) == 1
    assert len(meta["ind_4pin"]) == 1
