"""Comprehensive unit tests for Phase 2A Exact 6-Channel Wire-Field Masks
(`wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline`),
`comp_body_mask`, Geometric Alignment, Non-Wire Outline Supervision, Hard Negatives,
and Hard-Wire Specialist Generator (`training/datagen/synth/synth_circuits.py`).

Verifies:
  - 100% backwards compatibility and bit-for-bit RNG determinism when
    `return_wire_masks=False` vs `return_wire_masks=True`.
  - Exact shapes `(6, H, W)` / `(H, W)`, `uint8` dtypes, strictly `{0, 255}` values,
    non-empty `wire_H`/`wire_V`/`wire_diag`/`junction`/`crossing`/`comp_body_mask`
    and balanced `non_wire_outline` coverage across all 3 generators.
  - Strict disjointness between `junction` (Ch 3) and `crossing` (Ch 4).
  - Non-wire outline invariants:
      * Dotted/dashed/dash-dot shield cans & enclosures have `0` on Ch 0..4 and `255` on Ch 5.
      * Vertical/horizontal dash-dot board dividers (`2..9 px`) have ZERO parallel wire leakage
        (`(wire_V & non_wire_outline) == 0` on V dividers; `(wire_H & non_wire_outline) == 0` on
        H dividers) while preserving perpendicular crossing wires (`(wire_H & non_wire_outline) > 0`
        on crossed V dividers; `(wire_V & non_wire_outline) > 0` on crossed H dividers).
      * Collinear hollow `terminal_post` circles keep white interiors clear and entering solid
        wires intact up to their rims.
      * Coverage of open/closed dashed rectangles, dotted outlines, RF shield boxes, mechanical
        ganging lines, heavy `8..12 px` divider bars, and callout boxes.
  - Explicit hard-negative invariants (`non_wire_outline == 0`!):
      * Near-border vertical/horizontal transistors (`Q13` pattern) with C/E leads reaching
        tile borders (`wire_V == 255` or `wire_H == 255`, `non_wire_outline == 0`).
      * Rows of 3–6 horizontally aligned GND symbols (`toshiba_sa500` pattern) with
        `non_wire_outline == 0` and `comp_body_mask == 0`.
      * Hyphenated labels (`CCT-IF-`, `R43-A`) with `non_wire_outline == 0`.
  - Text-over-wire & L-corner grazing keep continuous `wire_H`/`wire_V` GT pixels
    unbroken right through every text box.
  - Scan fade / photocopy ink dropouts keep continuous GT wire masks right through
    every 5–20 px faded/whiteout wire gap.
  - `comp_body_mask` covers all placed component interiors while excluding `gnd`,
    `junction`, `crossing`, `cap_plus`, `ic_pin`, and `ext_port`.
  - Pixel-exact geometric alignment under ±2° affine warp, edge crop, and 90°/180°/270°
    rotations (including exact `wire_H <-> wire_V` swap while preserving `non_wire_outline`).
  - Multi-DPI stroke thickness diversity (`stroke_w = 1..5 px`) and junction/crossing
    disc radius scaling `max(4, round(2.5 * base_stroke))`.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_VISIBLE,
)
import training.datagen.synth.synth_circuits as sd


GND_CID = CLASS_TO_ID["gnd"]
EXCLUDED_BODY_CIDS = {
    JUNCTION_CLASS_ID,
    CROSSING_CLASS_ID,
    GND_CID,
    CAP_PLUS_CLASS_ID,
    IC_PIN_CLASS_ID,
    EXT_PORT_CLASS_ID,
}


def _assert_valid_wire_masks_contract(img: np.ndarray, wm: dict) -> None:
    H, W = img.shape[:2]
    assert sd.WIRE_MASK_CHANNELS == (
        "wire_H",
        "wire_V",
        "wire_diag",
        "junction",
        "crossing",
        "non_wire_outline",
    )
    assert set(wm.keys()) >= {
        "masks",
        "wire_H",
        "wire_V",
        "wire_diag",
        "junction",
        "crossing",
        "non_wire_outline",
        "comp_body_mask",
    }
    m6 = wm["masks"]
    cb = wm["comp_body_mask"]
    assert m6.shape == (6, H, W) and m6.dtype == np.uint8
    assert cb.shape == (H, W) and cb.dtype == np.uint8

    # Strictly binary {0, 255} values everywhere
    assert set(np.unique(m6).tolist()).issubset({0, 255})
    assert set(np.unique(cb).tolist()).issubset({0, 255})

    # Named views must match channels 0..5 exactly and share underlying buffer
    for idx, ch_name in enumerate(sd.WIRE_MASK_CHANNELS):
        arr = wm[ch_name]
        assert arr.shape == (H, W) and arr.dtype == np.uint8
        assert np.shares_memory(arr, m6)
        assert np.array_equal(arr, m6[idx])

    # Strict disjointness between junction (ch 3) and crossing (ch 4)
    overlap = int(((wm["junction"] > 0) & (wm["crossing"] > 0)).sum())
    assert overlap == 0, f"Expected strictly disjoint junction & crossing channels, found {overlap} overlap px"


# ---------------------------------------------------------------------------
# 1. Backwards Compatibility & Exact Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["pioneer", "classic_gif", "mixed_dense", "yamaha", "partial_board"])
def test_generate_scene_backwards_compat_and_bit_exact_determinism(arch: str):
    """`return_wire_masks=False` (default) returns `(img, anns)` and matches
    `return_wire_masks=True` bit-for-bit on both image pixels and annotations.
    """
    seed = 71_000 + abs(hash(arch)) % 997
    res_default = sd.generate_scene(seed, archetype=arch)
    assert isinstance(res_default, tuple) and len(res_default) == 2
    img0, anns0 = res_default

    res_masks = sd.generate_scene(seed, archetype=arch, return_wire_masks=True)
    assert isinstance(res_masks, tuple) and len(res_masks) == 3
    img1, anns1, wm = res_masks

    assert np.array_equal(img0, img1), f"generate_scene({arch}) image drifted when return_wire_masks=True"
    assert anns0 == anns1, f"generate_scene({arch}) anns drifted when return_wire_masks=True"
    _assert_valid_wire_masks_contract(img1, wm)
    assert int((wm["wire_H"] > 0).sum()) > 100
    assert int((wm["wire_V"] > 0).sum()) > 100
    assert int((wm["comp_body_mask"] > 0).sum()) > 200


def test_generate_coil_specialist_backwards_compat_and_bit_exact_determinism():
    """`generate_coil_specialist_sample` preserves 2-tuple default and matches bit-for-bit
    when `return_wire_masks=True`.
    """
    for seed in (82_001, 82_017, 82_033):
        res0 = sd.generate_coil_specialist_sample(seed)
        assert isinstance(res0, tuple) and len(res0) == 2
        img0, anns0 = res0

        res1 = sd.generate_coil_specialist_sample(seed, return_wire_masks=True)
        assert isinstance(res1, tuple) and len(res1) == 3
        img1, anns1, wm = res1

        assert np.array_equal(img0, img1)
        assert anns0 == anns1
        _assert_valid_wire_masks_contract(img1, wm)
        assert int((wm["wire_H"] > 0).sum()) > 200
        assert int((wm["wire_V"] > 0).sum()) > 200
        assert int((wm["junction"] > 0).sum()) > 0
        assert int((wm["comp_body_mask"] > 0).sum()) > 500


# ---------------------------------------------------------------------------
# 2. Hard-Wire Specialist Contract, All 6 Channels + `comp_body_mask` & Balance
# ---------------------------------------------------------------------------

def test_wire_specialist_all_channels_non_empty_disjoint_and_stroke_diversity():
    """Across 30 hard-wire specialist seeds, ALL 5 wire/topology channels + `comp_body_mask`
    must be non-empty, strictly binary `{0, 255}`, strictly disjoint on junc/cross,
    `non_wire_outline` must be balanced (both positive outline tiles and pure hard-negative
    zero-outline tiles), and strokes must span `1..5 px` across multiple paper domains.
    """
    strokes_seen = set()
    domains_seen = set()
    outline_pos_cnt = 0
    outline_neg_cnt = 0
    for i in range(30):
        seed = 91_000 + i * 17
        img, anns, wm, meta = sd.generate_wire_specialist_sample(seed, return_meta=True)
        _assert_valid_wire_masks_contract(img, wm)
        strokes_seen.add(meta["base_stroke"])
        domains_seen.add(meta["domain"])

        assert len(anns) >= 20
        assert int((wm["wire_H"] > 0).sum()) >= 500, f"Seed {seed}: wire_H too sparse"
        assert int((wm["wire_V"] > 0).sum()) >= 500, f"Seed {seed}: wire_V too sparse"
        assert int((wm["wire_diag"] > 0).sum()) >= 150, f"Seed {seed}: wire_diag too sparse"
        assert int((wm["junction"] > 0).sum()) >= 80, f"Seed {seed}: junction too sparse"
        assert int((wm["crossing"] > 0).sum()) >= 80, f"Seed {seed}: crossing too sparse"
        assert int((wm["comp_body_mask"] > 0).sum()) >= 800, f"Seed {seed}: comp_body_mask too sparse"
        out_px = int((wm["non_wire_outline"] > 0).sum())
        if meta["has_outlines"]:
            assert out_px >= 400, f"Seed {seed}: outline-positive tile had too few non_wire_outline px ({out_px})"
            outline_pos_cnt += 1
        else:
            assert out_px == 0, f"Seed {seed}: hard-negative tile leaked {out_px} non_wire_outline px"
            outline_neg_cnt += 1

    # Also verify default 3-tuple return signature
    out3 = sd.generate_wire_specialist_sample(91_999)
    assert isinstance(out3, tuple) and len(out3) == 3
    _assert_valid_wire_masks_contract(out3[0], out3[2])

    assert strokes_seen == {1, 2, 3, 4, 5}, f"Expected all strokes 1..5, got {strokes_seen}"
    assert len(domains_seen) >= 3, f"Expected diverse paper/contrast domains, got {domains_seen}"
    assert 10 <= outline_pos_cnt <= 24, f"Expected balanced ~50-65% positive outlines, got {outline_pos_cnt}/30"
    assert outline_neg_cnt >= 6, f"Expected pure hard-negative zero-outline tiles, got {outline_neg_cnt}/30"


# ---------------------------------------------------------------------------
# 3. Component Body Mask Inclusion / Exclusion Contract
# ---------------------------------------------------------------------------

def test_comp_body_mask_covers_components_and_excludes_gnd_junc_cross():
    """`comp_body_mask` covers every placed component interior while strictly excluding
    `gnd`, `junction`, `crossing`, `cap_plus`, `ic_pin`, and `ext_port`.
    """
    checked_comps = 0
    checked_gnds = 0
    checked_jcs = 0

    for i in range(12):
        img, anns, wm = sd.generate_wire_specialist_sample(93_000 + i * 19, apply_augmentations=False)
        H, W = img.shape[:2]
        cb = wm["comp_body_mask"]
        comp_boxes = [
            (a.x1, a.y1, a.x2, a.y2)
            for a in anns
            if a.class_id not in EXCLUDED_BODY_CIDS
        ]

        for a in anns:
            cx = int(round(0.5 * (a.x1 + a.x2)))
            cy = int(round(0.5 * (a.y1 + a.y2)))
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            if a.class_id not in EXCLUDED_BODY_CIDS:
                x0, y0 = max(0, int(math.floor(a.x1))), max(0, int(math.floor(a.y1)))
                x1, y1 = min(W, int(math.ceil(a.x2))), min(H, int(math.ceil(a.y2)))
                area_px = int((cb[y0:y1, x0:x1] > 0).sum())
                assert area_px >= 25, f"Component cid={a.class_id} missing from comp_body_mask (area={area_px})"
                assert cb[cy, cx] == 255, f"Component cid={a.class_id} center not masked in comp_body_mask"
                checked_comps += 1
            elif a.class_id == GND_CID:
                x0, y0 = max(0, int(math.floor(a.x1))), max(0, int(math.floor(a.y1)))
                x1, y1 = min(W, int(math.ceil(a.x2))), min(H, int(math.ceil(a.y2)))
                assert int((cb[y0:y1, x0:x1] > 0).sum()) == 0, "gnd symbol must be 0 in comp_body_mask"
                checked_gnds += 1
            elif a.class_id in (JUNCTION_CLASS_ID, CROSSING_CLASS_ID):
                kx, ky, kv = a.keypoints[0]
                if kv == KPT_VIS_VISIBLE:
                    ix, iy = int(round(kx)), int(round(ky))
                    in_comp = any(b[0] - 2 <= ix <= b[2] + 2 and b[1] - 2 <= iy <= b[3] + 2 for b in comp_boxes)
                    if not in_comp and 0 <= ix < W and 0 <= iy < H:
                        assert cb[iy, ix] == 0, f"junction/crossing at ({ix},{iy}) must be 0 in comp_body_mask"
                        checked_jcs += 1

    assert checked_comps >= 80
    assert checked_gnds >= 12
    assert checked_jcs >= 100


# ---------------------------------------------------------------------------
# 4. Non-Wire Outline Supervision, Crossing Preservation & Hard Negatives
# ---------------------------------------------------------------------------

def test_dotted_dashed_enclosure_pixels_have_zero_wire_mask_and_positive_outline():
    """Pixels along dotted/dashed/dash-dot enclosure perimeters (outside actual crossing wires)
    must be strictly `0` on ALL 5 wire/topology channels (`masks[:5]`) while being `255` on
    Channel 5 (`non_wire_outline`) and having dark ink on `img`.
    """
    verified_enclosures = 0
    for i in range(12):
        img, _, wm, meta = sd.generate_wire_specialist_sample(
            94_000 + i * 23, apply_augmentations=False, return_meta=True, include_outlines=True
        )
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        any_wire_ch = np.any(wm["masks"][:3] > 0, axis=0)
        any_wire_5 = np.any(wm["masks"][:5] > 0, axis=0)
        out_ch = wm["non_wire_outline"] > 0
        # Dilate real wires by 4 px to identify regions away from genuine wire crossings
        wire_near = cv2.dilate(any_wire_ch.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

        for (ex0, ey0, ex1, ey1, ekind) in meta["enclosure_boxes"]:
            # Build a 3 px band along the 4 perimeter edges of the enclosure rectangle
            perim = np.zeros((H, W), dtype=bool)
            perim[max(0, ey0 - 1) : min(H, ey0 + 2), max(0, ex0) : min(W, ex1 + 1)] = True
            perim[max(0, ey1 - 1) : min(H, ey1 + 2), max(0, ex0) : min(W, ex1 + 1)] = True
            perim[max(0, ey0) : min(H, ey1 + 1), max(0, ex0 - 1) : min(W, ex0 + 2)] = True
            perim[max(0, ey0) : min(H, ey1 + 1), max(0, ex1 - 1) : min(W, ex1 + 2)] = True

            # Enclosure ink pixels strictly away from any real crossing wire (and away from comp bodies)
            pure_encl_ink = perim & (gray < 140) & (~wire_near) & (wm["comp_body_mask"] == 0)
            n_encl_ink = int(pure_encl_ink.sum())
            assert n_encl_ink >= 40, f"Expected real drawn ink on {ekind} enclosure perimeter, got {n_encl_ink} px"

            # EVERY pure enclosure ink pixel away from real wires MUST have 0 on all 5 wire/topology channels!
            leaked = int((pure_encl_ink & any_wire_5).sum())
            assert leaked == 0, f"{ekind} enclosure leaked {leaked} px onto wire/topology channels 0..4!"

            # AND Channel 5 (`non_wire_outline`) must cover the pure enclosure ink pixel-for-pixel!
            out_dil = cv2.dilate(out_ch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            recall = float((pure_encl_ink & out_dil).sum()) / float(n_encl_ink)
            assert recall >= 0.95, f"{ekind} enclosure missing from non_wire_outline (recall={recall:.3f})"
            verified_enclosures += 1

    assert verified_enclosures >= 24


def test_dashdot_dividers_zero_parallel_leakage_and_perpendicular_crossing_preservation():
    """Verify vertical & horizontal dash-dot board dividers (`2..9 px`, with collinear hollow
    `terminal_post` circles and perpendicular crossing solid signal wires):
      - Parallel wire channel has ZERO overlap with `non_wire_outline` along the divider band
        (`(wire_V & non_wire_outline) == 0` on V dividers; `(wire_H & non_wire_outline) == 0` on H).
      - Perpendicular solid signal wire crossing directly over the divider stays `255` in BOTH
        `wire_H` (or `wire_V`) AND `non_wire_outline` (`> 0` overlap at crossing!).
      - Hollow terminal post white interiors have `non_wire_outline == 0` and `wire_* == 0`.
      - All `non_wire_outline` pixels align pixel-for-pixel with drawn ink on `img`.
    """
    v_divs = 0
    h_divs = 0
    posts_checked = 0
    widths_seen = set()

    for i in range(24):
        img, _, wm, meta = sd.generate_wire_specialist_sample(
            94_500 + i * 31, apply_augmentations=False, return_meta=True, include_outlines=True
        )
        _assert_valid_wire_masks_contract(img, wm)
        H, W = img.shape[:2]
        out_m = wm["non_wire_outline"] > 0
        assert int(out_m.sum()) >= 500

        # Pixel-exact alignment of `non_wire_outline` with drawn (dark or colored) ink on `img`
        ink_dil = cv2.dilate((img.min(axis=2) < 210).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        align = float((out_m & ink_dil).sum()) / float(out_m.sum())
        assert align >= 0.99, f"non_wire_outline misaligned with drawn RGB ink ({align:.4f})"

        assert len(meta["dividers"]) >= 1
        for d in meta["dividers"]:
            c = int(d["coord"])
            t = int(d["thickness"])
            widths_seen.add(t)
            assert 2 <= t <= 9
            band = max(4, t // 2 + 2)
            if d["orient"] == "V":
                v_divs += 1
                x0, x1 = max(0, c - band), min(W, c + band + 1)
                par_leak = int(((wm["wire_V"][:, x0:x1] > 0) & out_m[:, x0:x1]).sum())
                perp_cross = int(((wm["wire_H"][:, x0:x1] > 0) & out_m[:, x0:x1]).sum())
                assert par_leak == 0, f"Vertical divider leaked {par_leak} px onto wire_V!"
                assert perp_cross > 0, "Expected perpendicular wire_H crossing overlap with vertical divider!"
            else:
                h_divs += 1
                y0, y1 = max(0, c - band), min(H, c + band + 1)
                par_leak = int(((wm["wire_H"][y0:y1, :] > 0) & out_m[y0:y1, :]).sum())
                perp_cross = int(((wm["wire_V"][y0:y1, :] > 0) & out_m[y0:y1, :]).sum())
                assert par_leak == 0, f"Horizontal divider leaked {par_leak} px onto wire_H!"
                assert perp_cross > 0, "Expected perpendicular wire_V crossing overlap with horizontal divider!"

            # Hollow terminal post interior invariance: white center is 0 on non_wire_outline & wire channels!
            for (px, py, r) in d["terminal_posts"]:
                if 0 <= py < H and 0 <= px < W:
                    assert wm["non_wire_outline"][py, px] == 0, "Hollow terminal post center leaked non_wire_outline!"
                    assert wm["wire_H"][py, px] == 0 and wm["wire_V"][py, px] == 0, (
                        "Hollow terminal post white center leaked wire mask!"
                    )
                    posts_checked += 1

    assert v_divs >= 6 and h_divs >= 6, f"Expected both V and H dividers, got V={v_divs}, H={h_divs}"
    assert posts_checked >= 20, f"Expected collinear hollow terminal posts on dividers, checked {posts_checked}"
    assert len(widths_seen) >= 4, f"Expected varied dash-dot stroke widths 2..9 px, got {sorted(widths_seen)}"


def test_hard_negatives_have_zero_non_wire_outline_on_border_transistors_gnd_rows_and_hyphenated_labels():
    """Verify explicit hard negatives NEVER leak onto `non_wire_outline`:
      - Near-border vertical/horizontal transistors (`Q13` on `pioneer_sx626_tr_049` pattern):
        collector/emitter leads reach tile edge with `wire_V=255` (or `wire_H=255`) and `non_wire_outline=0`.
      - Rows of 3–6 horizontally aligned GND symbols (`toshiba_sa500_val_001_opamp` pattern):
        all GND bars & teeth have `non_wire_outline == 0` and `comp_body_mask == 0`.
      - Hyphenated labels (`CCT-IF-`, `R43-A`): `non_wire_outline == 0`.
      - Pure hard-negative scenes (`include_outlines=False`): `non_wire_outline == 0` everywhere!
    """
    seen_bt_v = 0
    seen_bt_h = 0
    gnd_rows_verified = 0
    hyph_verified = 0

    for i in range(20):
        want_outlines = (i >= 10)  # first 10 pure hard-negative scenes, next 10 with outlines present too!
        img, _, wm, meta = sd.generate_wire_specialist_sample(
            94_800 + i * 37, apply_augmentations=False, return_meta=True, include_outlines=want_outlines
        )
        _assert_valid_wire_masks_contract(img, wm)
        H, W = img.shape[:2]
        out_m = wm["non_wire_outline"] > 0

        if not want_outlines:
            assert int(out_m.sum()) == 0, f"Pure hard-negative tile {i} had {int(out_m.sum())} non_wire_outline px!"

        # 1) Near-border transistor C/E wires: intact on wire_V/wire_H, strictly 0 on non_wire_outline!
        bt = meta["border_transistor"]
        assert bt is not None and len(bt["ce_wires"]) >= 1
        if bt["orient"] == "V":
            seen_bt_v += 1
            w_ch = wm["wire_V"]
        else:
            seen_bt_h += 1
            w_ch = wm["wire_H"]
        bx1, by1, bx2, by2 = bt["bbox"]
        assert int(out_m[max(0, int(by1)):min(H, int(by2) + 1), max(0, int(bx1)):min(W, int(bx2) + 1)].sum()) == 0
        for (wx1, wy1, wx2, wy2) in bt["ce_wires"]:
            mx, my = int(round(0.5 * (wx1 + wx2))), int(round(0.5 * (wy1 + wy2)))
            assert w_ch[my, mx] == 255, f"Border transistor C/E wire missing from {'wire_V' if bt['orient'] == 'V' else 'wire_H'}"
            rx0, rx1 = max(0, int(min(wx1, wx2)) - 2), min(W, int(max(wx1, wx2)) + 3)
            ry0, ry1 = max(0, int(min(wy1, wy2)) - 2), min(H, int(max(wy1, wy2)) + 3)
            assert int(out_m[ry0:ry1, rx0:rx1].sum()) == 0, "Border transistor C/E wire leaked onto non_wire_outline!"

        # 2) Horizontally aligned GND symbol row (`>= 3` aligned symbols): strictly 0 on non_wire_outline & comp_body!
        gboxes = meta["gnd_row_boxes"]
        assert len(gboxes) >= 3, f"Expected >= 3 aligned GND symbols, got {len(gboxes)}"
        ys_centers = [0.5 * (b[1] + b[3]) for b in gboxes]
        assert max(ys_centers) - min(ys_centers) <= 6.0, f"GND row not horizontally aligned: {ys_centers}"
        for (gx1, gy1, gx2, gy2) in gboxes:
            x0, x1 = max(0, int(gx1)), min(W, int(gx2) + 1)
            y0, y1 = max(0, int(gy1)), min(H, int(gy2) + 1)
            assert int(out_m[y0:y1, x0:x1].sum()) == 0, "GND symbol bar leaked onto non_wire_outline!"
            assert int((wm["comp_body_mask"][y0:y1, x0:x1] > 0).sum()) == 0, "GND symbol leaked onto comp_body_mask!"
        gnd_rows_verified += 1

        # 3) Hyphenated labels (`CCT-IF-`, `R43-A`, ...): strictly 0 on non_wire_outline!
        for (hx0, hy0, hx1, hy1) in meta["hyphenated_label_boxes"]:
            assert int(out_m[hy0:hy1, hx0:hx1].sum()) == 0, "Hyphenated label leaked onto non_wire_outline!"
            hyph_verified += 1

    assert seen_bt_v >= 4 and seen_bt_h >= 4, f"Expected both V & H border transistors, got V={seen_bt_v}, H={seen_bt_h}"
    assert gnd_rows_verified == 20
    assert hyph_verified >= 40


def test_rich_outline_diversity_and_positive_negative_balance_across_all_three_generators():
    """Across all 3 generators (`generate_scene`, `generate_coil_specialist_sample`,
    `generate_wire_specialist_sample`), verify:
      - Valid 6-channel masks `(6, H, W)` uint8 `{0, 255}`.
      - Balanced positive/negative scene mix (~50–60% positive overall) and healthy
        `non_wire_outline / foreground_ink` fraction (target ~2–8% overall).
      - Zero `non_wire_outline` leakage onto `gnd` annotations across all 3 generators.
      - All rich outline types appear in positive wire-specialist scenes (dash-dot dividers,
        enclosures, RF shield boxes, mechanical ganging lines, heavy divider bars, callout boxes).
    """
    gen_specs = [
        ("scene", lambda s: sd.generate_scene(s, return_wire_masks=True)),
        ("coil", lambda s: sd.generate_coil_specialist_sample(s, return_wire_masks=True)),
        ("wire_spec", lambda s: sd.generate_wire_specialist_sample(s)),
    ]
    overall_pos = []
    overall_out_fg = []
    for name, fn in gen_specs:
        pos_flags = []
        out_fg_list = []
        for i in range(20):
            img, anns, wm = fn(95_500 + i * 29)
            _assert_valid_wire_masks_contract(img, wm)
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            fg = max(1, int((gray < 180).sum()))
            out_m = wm["non_wire_outline"] > 0
            out_px = int(out_m.sum())
            pos_flags.append(out_px > 0)
            out_fg_list.append(out_px / float(fg))

            # Zero leakage onto any GND symbol bbox across all 3 generators!
            for a in anns:
                if a.class_id == GND_CID:
                    x0, y0 = max(0, int(a.x1)), max(0, int(a.y1))
                    x1, y1 = min(W, int(a.x2) + 1), min(H, int(a.y2) + 1)
                    assert int(out_m[y0:y1, x0:x1].sum()) == 0, f"{name}: GND symbol leaked onto non_wire_outline"

        pos_rate = float(np.mean(pos_flags))
        mean_out_fg = float(np.mean(out_fg_list))
        assert 0.30 <= pos_rate <= 0.85, f"{name}: unbalanced outline positive rate {pos_rate:.2f}"
        assert 0.015 <= mean_out_fg <= 0.12, f"{name}: out/fg ink ratio {mean_out_fg:.4f} out of range"
        overall_pos.extend(pos_flags)
        overall_out_fg.extend(out_fg_list)

    agg_pos = float(np.mean(overall_pos))
    agg_out_fg = float(np.mean(overall_out_fg))
    assert 0.40 <= agg_pos <= 0.72, f"Overall outline positive rate {agg_pos:.2f} outside balanced window"
    assert 0.02 <= agg_out_fg <= 0.09, f"Overall non_wire_outline/fg ratio {agg_out_fg:.4f} outside 2-8% target"

    # Verify every outline archetype is generated across 25 positive wire_specialist seeds
    n_div, n_encl, n_rf, n_gang, n_heavy, n_call = 0, 0, 0, 0, 0, 0
    for i in range(25):
        _, _, _, meta = sd.generate_wire_specialist_sample(
            95_900 + i * 19, apply_augmentations=False, return_meta=True, include_outlines=True
        )
        n_div += int(len(meta["dividers"]) > 0)
        n_encl += int(len(meta["enclosure_boxes"]) > 0)
        n_rf += int(len(meta["rf_shield_boxes"]) > 0)
        n_gang += int(len(meta["ganging_lines"]) > 0)
        n_heavy += int(len(meta["heavy_dividers"]) > 0)
        n_call += int(len(meta["callout_boxes"]) > 0)

    assert n_div >= 20, f"Dash-dot dividers underrepresented: {n_div}/25"
    assert n_encl >= 20, f"Enclosure boxes underrepresented: {n_encl}/25"
    assert n_rf >= 8, f"RF shield boxes underrepresented: {n_rf}/25"
    assert n_gang >= 8, f"Mechanical ganging lines underrepresented: {n_gang}/25"
    assert n_heavy >= 2, f"Heavy PCB divider bars underrepresented: {n_heavy}/25"
    assert n_call >= 20, f"Callout boxes underrepresented: {n_call}/25"


# ---------------------------------------------------------------------------
# 5. Text-Over-Wire & L-Corner Grazing Continuity Invariant
# ---------------------------------------------------------------------------

def test_text_over_wire_and_l_corner_grazing_preserve_continuous_gt_masks():
    """Text stamped directly across H/V rails and onto 90° L-corners must NEVER break
    the underlying `wire_H`/`wire_V` ground-truth wire masks.
    """
    checked_h = 0
    checked_v = 0
    checked_l = 0

    for i in range(12):
        img, _, wm, meta = sd.generate_wire_specialist_sample(
            95_000 + i * 29, apply_augmentations=False, return_meta=True
        )
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        wH = wm["wire_H"] > 0
        wV = wm["wire_V"] > 0

        for (tx0, ty0, tx1, ty1, tag) in meta["text_over_wire_boxes"]:
            x0, y0 = max(0, tx0), max(0, ty0)
            x1, y1 = min(W, tx1), min(H, ty1)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            # Confirm actual text ink was drawn in the box
            assert int((gray[y0:y1, x0:x1] < 160).sum()) >= 15

            if tag == "H_wire":
                # Continuous horizontal wire right through EVERY column of the text box!
                sub_h = wH[y0:y1, x0:x1]
                col_has_wire = np.any(sub_h, axis=0)
                assert bool(np.all(col_has_wire)), (
                    f"wire_H broke inside H_wire text box {(x0, y0, x1, y1)}: "
                    f"{int(col_has_wire.sum())}/{len(col_has_wire)} cols covered"
                )
                checked_h += 1
            elif tag == "V_wire":
                # Continuous vertical wire right through EVERY row of the text box!
                sub_v = wV[y0:y1, x0:x1]
                row_has_wire = np.any(sub_v, axis=1)
                assert bool(np.all(row_has_wire)), (
                    f"wire_V broke inside V_wire text box {(x0, y0, x1, y1)}: "
                    f"{int(row_has_wire.sum())}/{len(row_has_wire)} rows covered"
                )
                checked_v += 1
            elif tag == "L_corner":
                # Expand by 2 px in case of jitter offset; BOTH wire_H and wire_V meet at the grazed corner
                px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
                px1, py1 = min(W, x1 + 4), min(H, y1 + 4)
                assert bool(np.any(wH[py0:py1, px0:px1])) and bool(np.any(wV[py0:py1, px0:px1])), (
                    f"L-corner text box {(x0, y0, x1, y1)} did not graze both wire_H and wire_V"
                )
                checked_l += 1

    assert checked_h >= 40
    assert checked_v >= 30
    assert checked_l >= 30


# ---------------------------------------------------------------------------
# 6. Scan Fade / Photocopy Ink Dropout Continuity Invariant
# ---------------------------------------------------------------------------

def test_scan_fade_dropouts_preserve_continuous_gt_wire_masks():
    """Photocopy ink fade/whiteout gaps (5-20 px) painted over wires must visually
    lighten/break RGB ink while GT wire masks remain 100% continuous underneath.
    """
    checked_fades = 0
    for i in range(10):
        img, _, wm, meta = sd.generate_wire_specialist_sample(
            96_000 + i * 31, apply_augmentations=False, return_meta=True
        )
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fades = meta["fade_boxes"]
        assert len(fades) >= 5, f"Expected >= 5 fade dropouts, got {len(fades)}"

        for (fx0, fy0, fx1, fy1, ch_idx) in fades:
            x0, y0 = max(0, fx0), max(0, fy0)
            x1, y1 = min(W, fx1), min(H, fy1)
            sub_gt = wm["masks"][ch_idx, y0:y1, x0:x1] > 0
            assert int(sub_gt.sum()) >= 5, "Fade dropout did not cover GT wire pixels"
            # GT wire inside fade patch must span continuously across the full fade gap!
            if ch_idx == 0:
                assert bool(np.all(np.any(sub_gt, axis=0))), "wire_H broke inside fade dropout box"
            elif ch_idx == 1:
                assert bool(np.all(np.any(sub_gt, axis=1))), "wire_V broke inside fade dropout box"
            else:
                # Diagonal wire: unbroken across every column (or row) of the unpadded fade span
                assert bool(np.all(np.any(sub_gt, axis=0))) or bool(np.all(np.any(sub_gt, axis=1))), (
                    "wire_diag broke inside fade dropout box"
                )
            # Verify RGB ink on the faded wire pixels is measurably lightened (median gray >= 115)
            med_gray = float(np.median(gray[y0:y1, x0:x1][sub_gt]))
            assert med_gray >= 115.0, f"Fade dropout failed to lighten wire RGB (median gray={med_gray:.1f})"
            checked_fades += 1

    assert checked_fades >= 60


# ---------------------------------------------------------------------------
# 7. Multi-DPI Junction/Crossing Disc Radius & Pixel-Exact Geometric Transforms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sw", [1, 2, 3, 4, 5])
def test_multi_dpi_stroke_and_junction_disc_radius(sw: int):
    """Junction & crossing disc radius scales cleanly as `max(4, round(2.5 * base_stroke))`."""
    expected_r = max(4, int(round(2.5 * sw)))
    img, anns, wm = sd.generate_wire_specialist_sample(97_000 + sw * 41, stroke_w=sw, apply_augmentations=False)
    _assert_valid_wire_masks_contract(img, wm)

    # Check isolated junctions (at least 2*expected_r + 4 away from any crossing) have expected disc radius
    j_pts = [
        (a.keypoints[0][0], a.keypoints[0][1])
        for a in anns
        if a.class_id == JUNCTION_CLASS_ID and a.keypoints[0][2] == KPT_VIS_VISIBLE
    ]
    c_pts = [
        (a.keypoints[0][0], a.keypoints[0][1])
        for a in anns
        if a.class_id == CROSSING_CLASS_ID and a.keypoints[0][2] == KPT_VIS_VISIBLE
    ]
    assert len(j_pts) >= 4 and len(c_pts) >= 4

    H, W = img.shape[:2]
    checked_iso = 0
    for jx, jy in j_pts:
        if min((math.hypot(jx - cx, jy - cy) for cx, cy in c_pts), default=1e9) < 2 * expected_r + 4:
            continue
        if min((math.hypot(jx - ox, jy - oy) for ox, oy in j_pts if (ox, oy) != (jx, jy)), default=1e9) < 2 * expected_r + 4:
            continue
        ix, iy = int(round(jx)), int(round(jy))
        if expected_r + 2 <= ix < W - expected_r - 2 and expected_r + 2 <= iy < H - expected_r - 2:
            assert wm["junction"][iy, ix] == 255
            assert wm["junction"][iy, ix + expected_r] == 255
            assert wm["junction"][iy, ix - expected_r] == 255
            assert wm["junction"][iy, ix + expected_r + 2] == 0
            checked_iso += 1
    assert checked_iso >= 2, f"Could not verify isolated junction radius for stroke_w={sw}"


def test_rot90_swaps_wire_H_and_wire_V_and_preserves_pixel_alignment():
    """90° and 270° rotations MUST swap `wire_H <-> wire_V` while preserving `wire_diag`,
    `junction`, `crossing`, `non_wire_outline`, `comp_body_mask`, and exact pixel alignment.
    """
    img, anns, wm = sd.generate_wire_specialist_sample(
        98_001, stroke_w=2, apply_augmentations=False, include_outlines=True
    )
    assert int((wm["non_wire_outline"] > 0).sum()) >= 500

    for k in (1, 2, 3):
        r_img, r_anns, r_wm = sd.rotate_sample_90(img, anns, wm, k)
        _assert_valid_wire_masks_contract(r_img, r_wm)
        assert len(r_anns) == len(anns)

        if k in (1, 3):
            # Odd 90° rotations MUST swap wire_H <-> wire_V!
            assert np.array_equal(r_wm["wire_H"], np.rot90(wm["wire_V"], k=k))
            assert np.array_equal(r_wm["wire_V"], np.rot90(wm["wire_H"], k=k))
        else:
            # 180° rotation keeps wire_H as wire_H and wire_V as wire_V!
            assert np.array_equal(r_wm["wire_H"], np.rot90(wm["wire_H"], k=k))
            assert np.array_equal(r_wm["wire_V"], np.rot90(wm["wire_V"], k=k))

        assert np.array_equal(r_wm["wire_diag"], np.rot90(wm["wire_diag"], k=k))
        assert np.array_equal(r_wm["junction"], np.rot90(wm["junction"], k=k))
        assert np.array_equal(r_wm["crossing"], np.rot90(wm["crossing"], k=k))
        assert np.array_equal(r_wm["non_wire_outline"], np.rot90(wm["non_wire_outline"], k=k))
        assert np.array_equal(r_wm["comp_body_mask"], np.rot90(wm["comp_body_mask"], k=k))

    # 4 consecutive 90° rotations recover original image & masks bit-for-bit!
    cur_im, cur_anns, cur_wm = img, anns, wm
    for _ in range(4):
        cur_im, cur_anns, cur_wm = sd.rotate_sample_90(cur_im, cur_anns, cur_wm, 1)
    assert np.array_equal(cur_im, img)
    assert np.array_equal(cur_wm["masks"], wm["masks"])
    assert np.array_equal(cur_wm["comp_body_mask"], wm["comp_body_mask"])

    # Also verify `warp_wire_masks_affine` swaps wire_H <-> wire_V and preserves non_wire_outline on 90°!
    H, W = img.shape[:2]
    M90 = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), 90.0, 1.0)
    w_wm = sd.warp_wire_masks_affine(wm, M90, (W, H))
    _assert_valid_wire_masks_contract(img, w_wm)
    expected_v = cv2.warpAffine(wm["wire_H"], M90, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    expected_out = cv2.warpAffine(wm["non_wire_outline"], M90, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    assert np.array_equal(w_wm["wire_V"], expected_v)
    assert np.array_equal(w_wm["non_wire_outline"], expected_out)


def test_pixel_alignment_after_scan_augmentations_skew_and_crop():
    """Even after `apply_scan_augmentations` (±2° affine rotation + edge crop + blur/JPEG),
    `wire_H`/`wire_V` AND `non_wire_outline` GT masks stay tightly aligned with scan ink in `img`.
    """
    aligned_checked = 0
    outline_aligned_checked = 0
    for i in range(15):
        img, _, wm = sd.generate_scene(99_000 + i * 13, archetype="pioneer", return_wire_masks=True)
        _assert_valid_wire_masks_contract(img, wm)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        wire_union = (wm["wire_H"] > 0) | (wm["wire_V"] > 0)
        n_wire = int(wire_union.sum())
        assert n_wire > 200
        # Allow 1 px tolerance for sub-pixel nearest-neighbor vs bilinear rounding & minor erode/dilate
        dark_dilated = cv2.dilate((gray < 170).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        overlap_ratio = float((wire_union & dark_dilated).sum()) / float(n_wire)
        assert overlap_ratio >= 0.90, f"Seed {99_000 + i * 13}: wire mask misaligned with scan ink ({overlap_ratio:.3f})"
        aligned_checked += 1

        out_union = wm["non_wire_outline"] > 0
        n_out = int(out_union.sum())
        if n_out > 0:
            ink_dilated = cv2.dilate((img.min(axis=2) < 200).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            out_overlap = float((out_union & ink_dilated).sum()) / float(n_out)
            assert out_overlap >= 0.90, f"Seed {99_000 + i * 13}: non_wire_outline misaligned ({out_overlap:.3f})"
            outline_aligned_checked += 1
    assert aligned_checked == 15
    assert outline_aligned_checked >= 4


# ---------------------------------------------------------------------------
# 8. Visual Inspection Mosaic Export
# ---------------------------------------------------------------------------

def test_save_wire_masks_mosaic(tmp_path: Path):
    """Verify 2x4 6-channel wire-mask visual inspection mosaic renders cleanly."""
    out_p = sd.save_wire_masks_mosaic(tmp_path / "test_wire_masks_mosaic.png", base_seed=303007)
    assert out_p.is_file()
    m_img = cv2.imread(str(out_p))
    assert m_img is not None and m_img.shape[0] >= 800 and m_img.shape[1] >= 1200
