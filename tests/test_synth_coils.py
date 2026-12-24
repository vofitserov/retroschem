"""Comprehensive unit tests for Phase 2 Synthetic Independent Coil-Winding &
Multi-Winding Transformer Generator (`training/datagen/synth/synth_circuits.py`).

Verifies the locked architecture contract:
  - ZERO class `4` (`transformer`) boxes across 60+ full & specialist scenes.
  - All 4 canonical right-hand-rule orientations (`R0`, `R90`, `R180`, `R270`) match
    screen-space pixel ink center-of-mass along `b = (d_y, -d_x)`.
  - 2-pin, 3-pin (`tap1` vis=2, `tap2` vis=0), and 4-pin (`tap1` & `tap2` vis=2,
    with `tap1` closer to `p0` than `tap2`) coils are all emitted with >= 30% tapped ratio
    and taps exiting both spine (`-b`) and bulge (`+b`) sides.
  - Multi-winding 2W & 3W transformers / IF cans emit 2-3 clean, distinct,
    non-overlapping `ind` boxes across vertical (`R0<->R180`) and horizontal
    (`R90<->R270`) orientations, all 4 core styles, shield boxes, and tuning caps.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
from typing import Tuple

import cv2
import numpy as np
import pytest

from backend.vision_model.schema import (
    CLASS_TO_ID,
    KPT_DIMS,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)
import training.datagen.synth.synth_circuits as sd


IND_CID = CLASS_TO_ID["ind"]
XFMR_CID = CLASS_TO_ID["transformer"]
CAP_CID = CLASS_TO_ID["cap"]


# ---------------------------------------------------------------------------
# Helpers: Pixel Ink Bulge-Side Verifier & Box IoU
# ---------------------------------------------------------------------------

def _measure_bulge_ink_signed_offset(
    img: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> Tuple[float, float]:
    """Measure dark foreground pixel ink offset along canonical right-hand bulge normal
    `b = (d_y, -d_x)` relative to the directed chord `p0 -> p1`.

    Returns `(mean_signed_b_offset_px, pos_bulge_fraction)`.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = gray.shape[:2]
    x0 = max(0, int(math.floor(bbox_xyxy[0])))
    y0 = max(0, int(math.floor(bbox_xyxy[1])))
    x1 = min(W, int(math.ceil(bbox_xyxy[2])))
    y1 = min(H, int(math.ceil(bbox_xyxy[3])))
    crop = gray[y0:y1, x0:x1]
    ys_rel, xs_rel = np.where(crop < 175)
    assert len(xs_rel) >= 25, f"Coil crop has too few ink pixels ({len(xs_rel)})"

    xs = xs_rel.astype(np.float64) + x0
    ys = ys_rel.astype(np.float64) + y0

    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    chord_len = math.hypot(dx, dy)
    assert chord_len >= 20.0, f"Degenerate p0->p1 chord length: {chord_len}"
    ux, uy = dx / chord_len, dy / chord_len
    bx, by = uy, -ux  # screen-space right-hand-rule bulge normal

    # Restrict to interior axial span between p0 and p1 so external lead tips don't dilute ink
    rel_x = xs - p0[0]
    rel_y = ys - p0[1]
    u_axial = rel_x * ux + rel_y * uy
    interior = (u_axial >= 0.06 * chord_len) & (u_axial <= 0.94 * chord_len)
    assert int(interior.sum()) >= 20, "Too few interior ink pixels between p0 and p1"

    s_bulge = rel_x[interior] * bx + rel_y[interior] * by
    mean_s = float(np.mean(s_bulge))
    pos_cnt = int(np.sum(s_bulge > 1.0))
    neg_cnt = int(np.sum(s_bulge < -1.0))
    pos_frac = pos_cnt / float(max(1, pos_cnt + neg_cnt))
    return mean_s, pos_frac


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


# ---------------------------------------------------------------------------
# 1. Exact 4-Way Right-Hand-Rule Pixel Ink Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rot_deg,expected_rot", [(0, "R0"), (90, "R90"), (180, "R180"), (270, "R270")])
@pytest.mark.parametrize("coil_style", ["semicircular", "tight_scalloped", "cursive", "elongated_if"])
@pytest.mark.parametrize("n_taps", [0, 1, 2])
def test_standalone_coil_right_hand_rule_pixel_ink_all_rotations_styles_and_taps(
    rot_deg: int,
    expected_rot: str,
    coil_style: str,
    n_taps: int,
):
    """Every standalone coil across all 4 rotations, 4 styles, and 2/3/4-pin counts must
    have its loop ink center-of-mass strictly on the `+b = (d_y, -d_x)` side of `p0 -> p1`.
    """
    for tap_side_mode in (-1.0, +1.0):
        img = np.full((320, 320, 3), 255, dtype=np.uint8)
        rng = random.Random(10_000 + rot_deg * 17 + hash(coil_style) % 997 + n_taps * 31 + (1 if tap_side_mode > 0 else 0))
        tap_sides = [tap_side_mode] * n_taps if n_taps > 0 else None
        sym = sd.render_ind(
            img,
            160.0,
            160.0,
            "V" if rot_deg in (0, 180) else "H",
            "pioneer",
            2,
            (10, 10, 10),
            rng,
            rot_deg=rot_deg,
            n_taps=n_taps,
            coil_style=coil_style,
            lead_style="axial" if tap_side_mode > 0 else "side_exit",
            tap_sides=tap_sides,
            allow_core=(n_taps == 0),
        )
        assert sym.comp_type == "ind"
        assert len(sym.pins) == 2 + n_taps

        p0, p1 = sym.pins[0], sym.pins[1]
        assert sd.coil_orientation_from_pins(p0, p1) == expected_rot

        # Pixel ink right-hand-rule check: b = (d_y, -d_x) MUST point directly into loop ink!
        mean_s, pos_frac = _measure_bulge_ink_signed_offset(img, (sym.x1, sym.y1, sym.x2, sym.y2), p0, p1)
        assert mean_s > 2.5, (
            f"Right-hand bulge check failed for {expected_rot}/{coil_style}/{2 + n_taps}p "
            f"(tap_side={tap_side_mode}): mean_s={mean_s:.2f}, pos_frac={pos_frac:.2f}"
        )
        assert pos_frac > 0.72, (
            f"Insufficient bulge-side ink fraction for {expected_rot}/{coil_style}/{2 + n_taps}p: {pos_frac:.2f}"
        )

        # Verify every pin sits cleanly inside the winding bbox
        for px, py in sym.pins:
            assert sym.x1 - 1.0 <= px <= sym.x2 + 1.0
            assert sym.y1 - 1.0 <= py <= sym.y2 + 1.0

        # Verify tap ordering & exit side
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        chord_len = math.hypot(dx, dy)
        ux, uy = dx / chord_len, dy / chord_len
        bx, by = uy, -ux

        if n_taps >= 1:
            t1 = sym.pins[2]
            u1 = (t1[0] - p0[0]) * ux + (t1[1] - p0[1]) * uy
            assert 0.08 * chord_len < u1 < 0.92 * chord_len, f"tap1 axial position out of range: {u1}/{chord_len}"
            s1 = (t1[0] - p0[0]) * bx + (t1[1] - p0[1]) * by
            if tap_side_mode > 0:
                assert s1 > 5.0, f"Bulge-side tap1 should have positive +b offset, got {s1:.2f}"
            else:
                assert s1 <= 1.0, f"Spine-side tap1 should be on spine/negative side, got {s1:.2f}"

        if n_taps == 2:
            t1, t2 = sym.pins[2], sym.pins[3]
            u1 = (t1[0] - p0[0]) * ux + (t1[1] - p0[1]) * uy
            u2 = (t2[0] - p0[0]) * ux + (t2[1] - p0[1]) * uy
            assert u1 < u2, f"Expected tap1 closer to p0 axially than tap2: {u1:.1f} vs {u2:.1f}"
            d1 = math.hypot(t1[0] - p0[0], t1[1] - p0[1])
            d2 = math.hypot(t2[0] - p0[0], t2[1] - p0[1])
            assert d1 < d2, f"Expected tap1 closer to p0 in Euclidean distance than tap2: {d1:.1f} vs {d2:.1f}"


# ---------------------------------------------------------------------------
# 2. Multi-Winding Transformers & IF Cans (2W & 3W, V & H, All 4 Cores)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_windings", [2, 3])
@pytest.mark.parametrize("base_rot,expected_rots", [
    (0, {"R0", "R180"}),
    (180, {"R0", "R180"}),
    (90, {"R90", "R270"}),
    (270, {"R90", "R270"}),
])
@pytest.mark.parametrize("core_style", ["iron_double", "ferrite_dashed", "tuning_slug", "air"])
def test_multi_winding_transformers_and_if_cans_emit_distinct_ind_boxes(
    n_windings: int,
    base_rot: int,
    expected_rots: set,
    core_style: str,
):
    """Multi-winding transformers & IF cans emit 2-3 distinct, non-overlapping `ind` boxes
    with ZERO class 4 `transformer` boxes, facing right-hand-rule rotations, and clean pixel ink.
    """
    img = np.full((460, 460, 3), 255, dtype=np.uint8)
    rng = random.Random(50_000 + n_windings * 313 + base_rot * 13 + hash(core_style) % 97)
    add_cap = (n_windings == 2 and core_style in ("tuning_slug", "ferrite_dashed"))
    syms, extra_wires, asm_box = sd.render_transformer_assembly(
        img,
        230.0,
        230.0,
        "V" if base_rot in (0, 180) else "H",
        "pioneer",
        2,
        (12, 12, 12),
        rng,
        n_windings=n_windings,
        core_style=core_style,
        shield_box=(core_style in ("tuning_slug", "ferrite_dashed")),
        add_tuning_cap=add_cap,
        base_rot_deg=base_rot,
        triple_parallel_mode=False if n_windings == 3 else None,
    )
    for w in extra_wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    assert all(s.comp_type != "transformer" for s in syms), "Transformer assembly MUST emit zero class 4 boxes"
    ind_syms = [s for s in syms if s.comp_type == "ind"]
    cap_syms = [s for s in syms if s.comp_type == "cap"]
    assert len(ind_syms) == n_windings
    if add_cap:
        assert len(cap_syms) == 1, "Expected labeled parallel tuning cap when add_tuning_cap=True"

    # Non-degenerate, strictly non-overlapping `ind` boxes!
    for i, s in enumerate(ind_syms):
        bw, bh = s.x2 - s.x1, s.y2 - s.y1
        assert bw >= 16.0 and bh >= 16.0, f"Degenerate winding box: {bw:.1f}x{bh:.1f}"
        for j in range(i + 1, len(ind_syms)):
            iou = _box_iou((s.x1, s.y1, s.x2, s.y2), (ind_syms[j].x1, ind_syms[j].y1, ind_syms[j].x2, ind_syms[j].y2))
            assert iou == 0.0, f"Transformer windings {i} and {j} overlap! IoU={iou:.3f}"
        for cs in cap_syms:
            iou_c = _box_iou((s.x1, s.y1, s.x2, s.y2), (cs.x1, cs.y1, cs.x2, cs.y2))
            assert iou_c == 0.0, f"Tuning cap overlaps winding {i}! IoU={iou_c:.3f}"

    # Verify facing orientations match expected pair (`R0<->R180` or `R90<->R270`) + pixel bulge ink!
    rots_seen = set()
    for s in ind_syms:
        rot_s = sd.coil_orientation_from_pins(s.pins[0], s.pins[1])
        rots_seen.add(rot_s)
        mean_s, pos_frac = _measure_bulge_ink_signed_offset(img, (s.x1, s.y1, s.x2, s.y2), s.pins[0], s.pins[1])
        assert mean_s > 2.0 and pos_frac > 0.70, (
            f"Transformer winding ({core_style}, {rot_s}) failed bulge ink check: mean_s={mean_s:.2f}, frac={pos_frac:.2f}"
        )
    assert rots_seen == expected_rots, f"Expected facing orientations {expected_rots}, got {rots_seen}"


def test_triple_parallel_3winding_transformer_non_overlapping():
    """Triple-parallel 3-winding IF transformer also emits 3 clean non-overlapping `ind` boxes."""
    for base_rot in (0, 90):
        img = np.full((460, 460, 3), 255, dtype=np.uint8)
        rng = random.Random(7700 + base_rot)
        syms, _, _ = sd.render_transformer_assembly(
            img,
            230.0,
            230.0,
            "V" if base_rot == 0 else "H",
            "mixed_dense",
            2,
            (10, 10, 10),
            rng,
            n_windings=3,
            core_style="iron_double",
            shield_box=True,
            add_tuning_cap=False,
            base_rot_deg=base_rot,
            triple_parallel_mode=True,
        )
        ind_syms = [s for s in syms if s.comp_type == "ind"]
        assert len(ind_syms) == 3
        for i in range(3):
            for j in range(i + 1, 3):
                assert _box_iou(
                    (ind_syms[i].x1, ind_syms[i].y1, ind_syms[i].x2, ind_syms[i].y2),
                    (ind_syms[j].x1, ind_syms[j].y1, ind_syms[j].x2, ind_syms[j].y2),
                ) == 0.0


# ---------------------------------------------------------------------------
# 3. Large-Scale Scene Audits (60+ Full Scenes + Specialist Scenes)
# ---------------------------------------------------------------------------

def test_zero_transformer_boxes_and_coil_distributions_across_60_scenes():
    """Across 60 generated scenes (all archetypes), verify:
      - ZERO class 4 (`transformer`) annotations emitted.
      - All 4 coil orientations (`R0`, `R90`, `R180`, `R270`) are well-represented.
      - 2-pin, 3-pin (`tap1` vis=2, `tap2` vis=0), and 4-pin (`tap1` & `tap2` vis=2,
        with `tap1` closer to `p0` than `tap2`) are all present with >= 30% tapped ratio.
      - Valid 17-token YOLO-pose formatting on every emitted object.
    """
    archetypes = ["pioneer", "classic_gif", "mixed_dense", "yamaha", "partial_board"]
    rot_counts: Counter = Counter()
    pin_counts: Counter = Counter()
    total_ind = 0
    total_xfmr = 0

    for i in range(60):
        arch = archetypes[i % len(archetypes)]
        img, anns = sd.generate_scene(20_000 + i * 19, archetype=arch)
        H, W = img.shape[:2]
        lines = sd.format_yolo_pose_lines(anns, W, H)
        assert len(lines) == len(anns)

        for a, ln in zip(anns, lines):
            parts = ln.split()
            assert len(parts) == 5 + NUM_KEYPOINTS * KPT_DIMS
            cid = int(parts[0])
            assert 0 <= cid < NUM_CLASSES
            if cid == XFMR_CID:
                total_xfmr += 1
            if cid != IND_CID:
                continue

            total_ind += 1
            kps = a.keypoints
            assert len(kps) == 4
            assert kps[0][2] == KPT_VIS_VISIBLE and kps[1][2] == KPT_VIS_VISIBLE
            p0 = (kps[0][0], kps[0][1])
            p1 = (kps[1][0], kps[1][1])
            rot_counts[sd.coil_orientation_from_pins(p0, p1)] += 1

            vis_t1 = kps[2][2] == KPT_VIS_VISIBLE
            vis_t2 = kps[3][2] == KPT_VIS_VISIBLE
            assert not (vis_t2 and not vis_t1), "4th keypoint tap2 cannot be visible when tap1 is unused"

            if not vis_t1 and not vis_t2:
                pin_counts[2] += 1
                assert int(parts[5 + 2 * 3 + 2]) == 0 and int(parts[5 + 3 * 3 + 2]) == 0
            elif vis_t1 and not vis_t2:
                pin_counts[3] += 1
                assert int(parts[5 + 2 * 3 + 2]) == KPT_VIS_VISIBLE and int(parts[5 + 3 * 3 + 2]) == 0
            else:
                pin_counts[4] += 1
                assert int(parts[5 + 2 * 3 + 2]) == KPT_VIS_VISIBLE and int(parts[5 + 3 * 3 + 2]) == KPT_VIS_VISIBLE
                t1 = (kps[2][0], kps[2][1])
                t2 = (kps[3][0], kps[3][1])
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                chord_len = math.hypot(dx, dy) or 1.0
                ux, uy = dx / chord_len, dy / chord_len
                u1 = (t1[0] - p0[0]) * ux + (t1[1] - p0[1]) * uy
                u2 = (t2[0] - p0[0]) * ux + (t2[1] - p0[1]) * uy
                assert u1 < u2, f"4-pin winding has tap1 farther from p0 than tap2: {u1:.1f} vs {u2:.1f}"
                assert math.hypot(t1[0] - p0[0], t1[1] - p0[1]) < math.hypot(t2[0] - p0[0], t2[1] - p0[1])

    assert total_xfmr == 0, f"Expected ZERO class 4 (transformer) boxes, got {total_xfmr}"
    assert total_ind >= 60, f"Expected >= 60 ind windings across 60 scenes, got {total_ind}"

    for r in ("R0", "R90", "R180", "R270"):
        assert rot_counts[r] >= 8, f"Orientation {r} underrepresented across 60 scenes: {dict(rot_counts)}"

    assert pin_counts[2] >= 20, f"Expected 2-pin coils, got {dict(pin_counts)}"
    assert pin_counts[3] >= 12, f"Expected 3-pin coils, got {dict(pin_counts)}"
    assert pin_counts[4] >= 5, f"Expected 4-pin coils, got {dict(pin_counts)}"

    tapped_ratio = (pin_counts[3] + pin_counts[4]) / float(total_ind)
    assert tapped_ratio >= 0.30, f"Tapped coil ratio too low: {tapped_ratio:.3f} ({dict(pin_counts)})"


def test_coil_specialist_generator_and_wave2_backwards_compat(tmp_path: Path):
    """Verify `generate_coil_specialist_sample()` (for Wave 2 integration) and
    `training/datagen/build_symbol_pose.py` backwards compatibility + verification mosaic export.
    """
    rot_counts: Counter = Counter()
    pin_counts: Counter = Counter()
    total_ind = 0
    total_xfmr = 0

    for i in range(25):
        img, anns = sd.generate_coil_specialist_sample(88_000 + i * 29)
        assert img.ndim == 3 and img.shape[2] == 3
        ind_anns = [a for a in anns if a.class_id == IND_CID]
        assert len(ind_anns) >= 4, f"Coil specialist scene {i} had too few windings: {len(ind_anns)}"
        for a in anns:
            if a.class_id == XFMR_CID:
                total_xfmr += 1
        # Check pairwise non-overlap among `ind` boxes in specialist scene
        for idx_a in range(len(ind_anns)):
            a = ind_anns[idx_a]
            total_ind += 1
            rot_counts[sd.coil_orientation_from_pins(a.keypoints[0][:2], a.keypoints[1][:2])] += 1
            n_vis = sum(1 for _, _, kv in a.keypoints if kv == KPT_VIS_VISIBLE)
            pin_counts[n_vis] += 1
            for idx_b in range(idx_a + 1, len(ind_anns)):
                b = ind_anns[idx_b]
                assert _box_iou((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2)) < 0.05

    assert total_xfmr == 0
    for r in ("R0", "R90", "R180", "R270"):
        assert rot_counts[r] >= 12, f"Specialist orientation {r} underrepresented: {dict(rot_counts)}"
    tapped_ratio = (pin_counts[3] + pin_counts[4]) / float(max(1, total_ind))
    assert tapped_ratio >= 0.30, f"Specialist tapped ratio too low: {tapped_ratio:.3f}"

    # Verify Wave 2 monkey-patch compatibility (`LocalDraw.plus_sign` + `draw_pcb_border_and_distractors`)
    captured = []
    orig_plus = sd.LocalDraw.plus_sign
    orig_border = sd.draw_pcb_border_and_distractors
    try:
        def _wrap_plus(self, lx, ly, arm=4.5, thickness=2):
            captured.append(self.pt(lx, ly))
            return orig_plus(self, lx, ly, arm=arm, thickness=thickness)
        sd.LocalDraw.plus_sign = _wrap_plus
        sd.draw_pcb_border_and_distractors = lambda *a, **kw: []
        im, anns = sd.generate_scene(4242, archetype="pioneer")
        assert im.shape[0] > 200 and len(anns) > 5
        assert all(a.class_id != XFMR_CID for a in anns)
    finally:
        sd.LocalDraw.plus_sign = orig_plus
        sd.draw_pcb_border_and_distractors = orig_border

    # Verify 4x4 coil verification mosaic renders cleanly
    mosaic_p = tmp_path / "test_synth_coils_mosaic.png"
    out_p = sd.save_coil_verification_mosaic(mosaic_p, base_seed=202601)
    assert out_p.is_file()
    m_img = cv2.imread(str(out_p))
    assert m_img is not None and m_img.shape[0] >= 1200 and m_img.shape[1] >= 1400
