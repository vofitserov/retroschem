#!/usr/bin/env python3
"""
Multi-style synthetic vintage schematic dataset generator for YOLOv11n-pose
(26 classes: circuit symbols + junction + crossing + cap_plus + ic_pin + crystal,
4 pin keypoints per object).

Modular layout under `training/datagen/synth/`:
  - `synth_primitives.py` — shared dataclasses (`Annotation`, `WireSeg`, `PlacedSymbol`),
                            constants, coil orientation helpers, and `LocalDraw`
  - `synth_augment.py`    — vintage scan aging, halftone/stipple, text/stencil/callout
                            rendering, non-wire outlines/distractors, and wire-mask warps
  - `synth_symbols.py`    — individual component symbol drawing primitives + pin generators
  - `synth_layouts.py`    — circuit topology, coil-specialist & wire-specialist generators
  - `synth_circuits.py`   — CLI entrypoint, debug/verification mosaics, dataset writers,
                            and full backwards-compatible re-exports
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_KEYPOINTS,
)

# Backwards-compatible re-exports of all public & helper symbols
from training.datagen.synth.synth_primitives import (
    COIL_DEG_TO_ROT,
    COIL_ROT_TO_DEG,
    COMP_BODY_EXCLUDED_CLASS_IDS,
    COMP_BODY_EXCLUDED_TYPES,
    IND_CLASS_ID,
    IND_PIN_NAMES,
    TRANSFORMER_CLASS_ID,
    WIRE_MASK_CHANNELS,
    Annotation,
    LocalDraw,
    PlacedSymbol,
    WireSeg,
    _make_ic_pin_annotation,
    coil_bulge_normal_from_pins,
    coil_orientation_from_pins,
)
from training.datagen.synth.synth_augment import (
    _AVAILABLE_BOLD,
    _AVAILABLE_REGULAR,
    _FONT_CACHE,
    _FONT_PATHS_BOLD,
    _FONT_PATHS_REGULAR,
    _HYPHENATED_VINTAGE_LABELS,
    _TERMINAL_POST_LABELS,
    _WIRE_SPEC_LABELS,
    _apply_wire_fade_dropout,
    _draw_local_halftone_band,
    _find_clear_coord,
    _get_font,
    _line_collides_boxes,
    _line_collides_parallel_wires,
    apply_scan_augmentations,
    build_comp_body_mask,
    build_wire_field_masks,
    crop_wire_masks,
    draw_callout_box,
    draw_dashdot_board_divider,
    draw_dashdot_line,
    draw_dashed_line,
    draw_dotted_line,
    draw_enclosure_box,
    draw_halftone_stipple_bands,
    draw_heavy_divider_bar,
    draw_mechanical_ganging_line,
    draw_pcb_border_and_distractors,
    draw_rf_shield_box_around_box,
    draw_text_pil_or_cv,
    pack_wire_masks,
    place_ganged_pair_and_link,
    random_component_label,
    resize_wire_masks,
    rotate_sample_90,
    rotate_wire_masks_90,
    warp_wire_masks_affine,
)
from training.datagen.synth.synth_symbols import (
    _choose_tap_cusps,
    _draw_coil_winding_r0,
    _draw_dashed_local_line,
    _render_single_winding_on_ld,
    render_antenna,
    render_bjt,
    render_cap,
    render_crystal,
    render_diode_or_zener,
    render_gnd,
    render_ic,
    render_ind,
    render_jfet,
    render_mosfet,
    render_opamp,
    render_polcap,
    render_res,
    render_transformer,
    render_transformer_assembly,
    render_voltage,
)
from training.datagen.synth.synth_layouts import (
    _boxes_overlap,
    _merge_collinear_wires,
    _segment_hits_box,
    _segment_intersection_2d,
    generate_coil_specialist_sample,
    generate_scene,
    generate_wire_specialist_sample,
    place_aligned_gnd_row,
    place_near_border_transistor,
    resolve_intersections,
)


# ---------------------------------------------------------------------------
# YOLO-Pose Label Formatting & Verification Mosaic
# ---------------------------------------------------------------------------

def format_yolo_pose_lines(anns: List[Annotation], W: int, H: int) -> List[str]:
    lines: List[str] = []
    inv_w = 1.0 / float(W)
    inv_h = 1.0 / float(H)
    for a in anns:
        cx = max(0.0, min(1.0, 0.5 * (a.x1 + a.x2) * inv_w))
        cy = max(0.0, min(1.0, 0.5 * (a.y1 + a.y2) * inv_h))
        bw = max(1e-4, min(1.0, (a.x2 - a.x1) * inv_w))
        bh = max(1e-4, min(1.0, (a.y2 - a.y1) * inv_h))
        parts = [f"{a.class_id}", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE:
                parts.append(f"{max(0.0, min(1.0, kx * inv_w)):.6f}")
                parts.append(f"{max(0.0, min(1.0, ky * inv_h)):.6f}")
                parts.append(str(KPT_VIS_VISIBLE))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        lines.append(" ".join(parts))
    return lines


def draw_debug_overlay(img: np.ndarray, anns: List[Annotation]) -> np.ndarray:
    """Draw color-coded bboxes, class names, named pin keypoints, and right-hand-rule
    coil orientation arrows (`p0 -> p1` + bulge normal `b = (d_y, -d_x)`) for visual QC.
    """
    vis = img.copy()
    pin_colors = [(0, 0, 255), (255, 0, 0), (0, 175, 0), (210, 0, 210)]
    for a in anns:
        cname = CLASS_NAMES[a.class_id]
        x1, y1, x2, y2 = int(round(a.x1)), int(round(a.y1)), int(round(a.x2)), int(round(a.y2))
        if a.class_id == JUNCTION_CLASS_ID:
            col = (0, 185, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            kx, ky, kv = a.keypoints[0]
            if kv == KPT_VIS_VISIBLE:
                cv2.circle(vis, (int(round(kx)), int(round(ky))), 4, col, -1)
        elif a.class_id == CROSSING_CLASS_ID:
            col = (0, 0, 230)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            kx, ky, kv = a.keypoints[0]
            if kv == KPT_VIS_VISIBLE:
                ix, iy = int(round(kx)), int(round(ky))
                cv2.line(vis, (ix - 5, iy - 5), (ix + 5, iy + 5), col, 2)
                cv2.line(vis, (ix - 5, iy + 5), (ix + 5, iy - 5), col, 2)
        else:
            col = (210, 90, 210) if a.class_id == IC_PIN_CLASS_ID else ((60, 200, 110) if a.class_id == CRYSTAL_CLASS_ID else (230, 110, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            lbl_txt = cname
            if a.class_id == IND_CLASS_ID and a.keypoints[0][2] == KPT_VIS_VISIBLE and a.keypoints[1][2] == KPT_VIS_VISIBLE:
                p0 = (a.keypoints[0][0], a.keypoints[0][1])
                p1 = (a.keypoints[1][0], a.keypoints[1][1])
                rot_tag = coil_orientation_from_pins(p0, p1)
                n_vis = sum(1 for _, _, kv in a.keypoints if kv == KPT_VIS_VISIBLE)
                lbl_txt = f"ind {rot_tag} {n_vis}p"
                # Directed p0 -> p1 arrow (cyan/teal)
                cv2.arrowedLine(
                    vis,
                    (int(round(p0[0])), int(round(p0[1]))),
                    (int(round(p1[0])), int(round(p1[1]))),
                    (200, 180, 0),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.22,
                )
                # Bulge normal arrow b = (d_y, -d_x) from chord midpoint (bright orange)
                bx, by = coil_bulge_normal_from_pins(p0, p1)
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                arrow_len = max(16.0, min(26.0, 0.35 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])))
                cv2.arrowedLine(
                    vis,
                    (int(round(mx)), int(round(my))),
                    (int(round(mx + bx * arrow_len)), int(round(my + by * arrow_len))),
                    (0, 130, 255),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.35,
                )
            cv2.putText(vis, lbl_txt, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            pnames = IND_PIN_NAMES if cname == "ind" else CLASS_PIN_NAMES[cname]
            for idx, (kx, ky, kv) in enumerate(a.keypoints):
                if kv == KPT_VIS_VISIBLE:
                    pc = pin_colors[idx % len(pin_colors)]
                    ix, iy = int(round(kx)), int(round(ky))
                    cv2.circle(vis, (ix, iy), 4, pc, -1)
                    if idx < len(pnames):
                        cv2.putText(vis, pnames[idx], (ix + 4, iy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, pc, 1, cv2.LINE_AA)
    return vis


def _render_coil_mosaic_panel(
    title: str,
    fn,
    seed_i: int,
    cell_w: int,
    cell_h: int,
    ink: Tuple[int, int, int],
) -> np.ndarray:
    """Render one zoomed, annotated verification panel for `save_coil_verification_mosaic`."""
    rng_p = random.Random(seed_i)
    raw_w, raw_h = 360, 320
    raw_canvas = np.full((raw_h, raw_w, 3), 252, dtype=np.uint8)
    syms, extra_wires = fn(raw_canvas, rng_p, raw_w * 0.5, raw_h * 0.5)
    for w in extra_wires:
        cv2.line(raw_canvas, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)
    for s in syms:
        for (px, py), (dx, dy) in zip(s.pins, s.pin_dirs):
            cv2.line(raw_canvas, (int(round(px)), int(round(py))), (int(round(px + dx * 24.0)), int(round(py + dy * 24.0))), ink, 2, cv2.LINE_AA)

    anns_p: List[Annotation] = []
    for s in syms:
        cid = CLASS_TO_ID[s.comp_type]
        n_exp = 4 if s.comp_type == "ind" else CLASS_PIN_COUNT[s.comp_type]
        kps = [
            (float(s.pins[k][0]), float(s.pins[k][1]), KPT_VIS_VISIBLE) if (k < n_exp and k < len(s.pins)) else (0.0, 0.0, KPT_VIS_UNUSED)
            for k in range(NUM_KEYPOINTS)
        ]
        anns_p.append(Annotation(cid, s.x1, s.y1, s.x2, s.y2, kps))

    bx0, by0 = min(a.x1 for a in anns_p), min(a.y1 for a in anns_p)
    bx1, by1 = max(a.x2 for a in anns_p), max(a.y2 for a in anns_p)
    ink_ys, ink_xs = np.where(cv2.cvtColor(raw_canvas, cv2.COLOR_BGR2GRAY) < 220)
    if len(ink_xs) > 0:
        bx0, by0 = min(bx0, float(ink_xs.min())), min(by0, float(ink_ys.min()))
        bx1, by1 = max(bx1, float(ink_xs.max())), max(by1, float(ink_ys.max()))
    pad = 22.0
    cx0, cy0 = max(0, int(math.floor(bx0 - pad))), max(0, int(math.floor(by0 - pad)))
    cx1, cy1 = min(raw_w, int(math.ceil(bx1 + pad))), min(raw_h, int(math.ceil(by1 + pad)))
    crop = raw_canvas[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]

    header_h = 30
    scale = min(2.45, (cell_w - 20) / max(1.0, float(cw)), (cell_h - header_h - 16) / max(1.0, float(ch)))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    panel = np.full((cell_h, cell_w, 3), 252, dtype=np.uint8)
    ox, oy = (cell_w - nw) // 2, header_h + (cell_h - header_h - nh) // 2
    panel[oy : oy + nh, ox : ox + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)

    scaled_anns = [
        Annotation(
            a.class_id,
            (a.x1 - cx0) * scale + ox, (a.y1 - cy0) * scale + oy,
            (a.x2 - cx0) * scale + ox, (a.y2 - cy0) * scale + oy,
            [((kx - cx0) * scale + ox, (ky - cy0) * scale + oy, kv) if kv == KPT_VIS_VISIBLE else (0.0, 0.0, KPT_VIS_UNUSED) for (kx, ky, kv) in a.keypoints],
        )
        for a in anns_p
    ]
    vis = draw_debug_overlay(panel, scaled_anns)
    cv2.rectangle(vis, (0, 0), (cell_w - 1, header_h - 1), (235, 238, 244), -1)
    cv2.putText(vis, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (cell_w - 1, cell_h - 1), (170, 175, 185), 1)
    return vis


def save_coil_verification_mosaic(out_path: Path, base_seed: int = 202601) -> Path:
    """Render a 4x4 (16-panel) visual verification mosaic of synthetic coils & multi-winding
    transformers with `(p0, p1, tap1, tap2)` keypoints, directed `p0 -> p1` arrows, and
    bulge-normal `b = (d_y, -d_x)` arrows drawn on every winding.
    """
    cell_w, cell_h = 420, 340
    ink = (14, 14, 14)
    panel_specs = [
        ("1. 2-pin R0 | semicircular + iron core", lambda im, r, x, y: ([render_ind(im, x, y, "V", "classic_gif", 2, ink, r, rot_deg=0, n_taps=0, coil_style="semicircular", n_loops=5, core_kind="double_bar")], [])),
        ("2. 2-pin R90 | tight_scalloped + dashed", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=0, coil_style="tight_scalloped", n_loops=4, core_kind="dashed")], [])),
        ("3. 2-pin R180 | cursive + tuning arrow", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=0, coil_style="cursive", n_loops=5, core_kind="tuning_arrow")], [])),
        ("4. 2-pin R270 | elongated_if (air)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "pioneer", 2, ink, r, rot_deg=270, n_taps=0, coil_style="elongated_if", n_loops=6, core_kind="none")], [])),
        ("5. 3-pin R0 | center tap (spine)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=0, n_taps=1, coil_style="semicircular", n_loops=4, tap_sides=[-1.0], core_kind="none")], [])),
        ("6. 3-pin R90 | off-center tap (bulge)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=1, coil_style="tight_scalloped", n_loops=5, tap_sides=[+1.0], core_kind="none")], [])),
        ("7. 3-pin R180 | tap (bulge, cursive)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=1, coil_style="cursive", n_loops=5, tap_sides=[+1.0], core_kind="none")], [])),
        ("8. 3-pin R270 | tap (spine, side_exit)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "yamaha", 2, ink, r, rot_deg=270, n_taps=1, coil_style="semicircular", n_loops=6, lead_style="side_exit", tap_sides=[-1.0], core_kind="none")], [])),
        ("9. 4-pin R0 | dual-tap (spine)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=0, n_taps=2, coil_style="semicircular", n_loops=6, tap_sides=[-1.0, -1.0], core_kind="none")], [])),
        ("10. 4-pin R90 | dual-tap (bulge)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=2, coil_style="tight_scalloped", n_loops=6, tap_sides=[+1.0, +1.0], core_kind="none")], [])),
        ("11. 4-pin R180 | dual-tap (mixed)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=2, coil_style="cursive", n_loops=6, tap_sides=[-1.0, +1.0], core_kind="none")], [])),
        ("12. 4-pin R270 | dual-tap (elongated)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "pioneer", 2, ink, r, rot_deg=270, n_taps=2, coil_style="elongated_if", n_loops=7, tap_sides=[-1.0, -1.0], core_kind="none")], [])),
        ("13. 2W Vert Iron | R0<->R180 CT sec", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "classic_gif", 2, ink, r, n_windings=2, core_style="iron_double", shield_box=False, add_tuning_cap=False, base_rot_deg=0, force_tap_counts=[0, 1])[:2]),
        ("14. 2W Horiz Ferrite | R90<->R270 tap", lambda im, r, x, y: render_transformer_assembly(im, x, y, "H", "mixed_dense", 2, ink, r, n_windings=2, core_style="ferrite_dashed", shield_box=False, add_tuning_cap=False, base_rot_deg=90, force_tap_counts=[1, 0])[:2]),
        ("15. 2W IF Can | Slug+Shield+TuneCap", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "pioneer", 2, ink, r, n_windings=2, core_style="tuning_slug", shield_box=True, add_tuning_cap=True, base_rot_deg=0, force_tap_counts=[0, 1])[:2]),
        ("16. 3W Split-Sec | Air Core + Taps", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "pioneer", 2, ink, r, n_windings=3, core_style="air", shield_box=True, add_tuning_cap=False, base_rot_deg=0, force_tap_counts=[2, 0, 1], triple_parallel_mode=False)[:2]),
    ]
    panels = [_render_coil_mosaic_panel(title, fn, base_seed + idx * 31, cell_w, cell_h, ink) for idx, (title, fn) in enumerate(panel_specs)]
    grid = np.vstack([np.hstack(panels[r * 4 : (r + 1) * 4]) for r in range(4)])
    legend_h = 38
    legend = np.full((legend_h, grid.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        legend,
        "Synthetic Independent Coil-Winding Verification (Class 3 `ind`, ZERO Class 4)  |  p0=Red  p1=Blue  tap1=Green  tap2=Magenta  |  Cyan=p0->p1  Orange=Bulge Normal b=(dy,-dx)",
        (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1, cv2.LINE_AA,
    )
    out = np.vstack([legend, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


def save_sample_mosaic(out_path: Path, base_seed: int = 100001):
    """Render a 2x2 annotated verification mosaic covering all archetypes."""
    archetypes = ["pioneer", "pioneer", "classic_gif", "mixed_dense"]
    cell_w, cell_h = 840, 680
    panels = []
    for i, arch in enumerate(archetypes):
        im, anns = generate_scene(base_seed + i * 17, archetype=arch)
        vis = draw_debug_overlay(im, anns)
        # Fit into (cell_w, cell_h) preserving aspect ratio
        h, w = vis.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((cell_h, cell_w, 3), 240, dtype=np.uint8)
        ox, oy = (cell_w - nw) // 2, (cell_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(canvas, f"{arch} ({len(anns)} objs)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        panels.append(canvas)

    top = np.hstack([panels[0], panels[1]])
    bot = np.hstack([panels[2], panels[3]])
    grid = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def save_wire_masks_mosaic(
    out_path: Path,
    base_seed: int = 303007,
    *,
    stroke_w: Optional[int] = None,
    apply_augmentations: bool = True,
) -> Path:
    """Render a crisp 2x4 visual inspection mosaic of a `generate_wire_specialist_sample` tile:
      Row 0: (RGB Scan | wire_H | wire_V | wire_diag)
      Row 1: (junction + crossing | non_wire_outline | comp_body_mask | Wires vs Outline + Crossings)
    Each mask panel blends bright binary mask pixels over a subtle 24% ghost of the RGB scan
    so pixel-exact alignment across text, fades, dash-dot dividers, shield boxes, and slight skew
    is immediately verifiable.
    """
    img, anns, wm = generate_wire_specialist_sample(
        base_seed, stroke_w=stroke_w, apply_augmentations=apply_augmentations, include_outlines=True
    )
    H, W = img.shape[:2]

    # Subtle faded grayscale ghost background for instant alignment inspection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ghost_l = np.clip(255.0 - (255.0 - gray.astype(np.float32)) * 0.24, 0, 255).astype(np.uint8)
    ghost_bgr = cv2.cvtColor(ghost_l, cv2.COLOR_GRAY2BGR)

    def _overlay_single(mask: np.ndarray, bgr_col: Tuple[int, int, int]) -> np.ndarray:
        vis = ghost_bgr.copy()
        vis[mask > 0] = bgr_col
        return vis

    vis_h = _overlay_single(wm["wire_H"], (210, 60, 0))                # vivid blue-cyan
    vis_v = _overlay_single(wm["wire_V"], (185, 0, 185))               # vivid magenta
    vis_d = _overlay_single(wm["wire_diag"], (0, 125, 245))            # vivid orange
    vis_jc = ghost_bgr.copy()
    vis_jc[wm["junction"] > 0] = (0, 185, 0)                           # vivid green = junction
    vis_jc[wm["crossing"] > 0] = (0, 0, 235)                           # vivid red = crossing
    vis_out = _overlay_single(wm["non_wire_outline"], (195, 175, 0))   # vivid teal-cyan
    vis_cb = _overlay_single(wm["comp_body_mask"], (190, 95, 40))      # steel blue

    wire_any = (wm["wire_H"] > 0) | (wm["wire_V"] > 0) | (wm["wire_diag"] > 0)
    out_any = wm["non_wire_outline"] > 0
    vis_cmp = ghost_bgr.copy()
    vis_cmp[wire_any] = (210, 80, 0)                                   # blue = electrical wires
    vis_cmp[out_any] = (0, 0, 225)                                     # red = non_wire_outline
    vis_cmp[wire_any & out_any] = (0, 230, 255)                        # bright yellow = wire-over-outline crossings!

    panel_specs = [
        (f"1. RGB Scan ({W}x{H}, {len(anns)} objs)", img),
        (f"2. Ch0: wire_H ({int((wm['wire_H'] > 0).sum()):,} px)", vis_h),
        (f"3. Ch1: wire_V ({int((wm['wire_V'] > 0).sum()):,} px)", vis_v),
        (f"4. Ch2: wire_diag ({int((wm['wire_diag'] > 0).sum()):,} px)", vis_d),
        (
            f"5. Ch3 Junc(G:{int((wm['junction'] > 0).sum()):,}) + Ch4 Cross(R:{int((wm['crossing'] > 0).sum()):,})",
            vis_jc,
        ),
        (f"6. Ch5: non_wire_outline ({int((wm['non_wire_outline'] > 0).sum()):,} px)", vis_out),
        (f"7. comp_body_mask ({int((wm['comp_body_mask'] > 0).sum()):,} px)", vis_cb),
        (f"8. Wire(B) vs Outline(R) | X-over(Y:{int((wire_any & out_any).sum()):,})", vis_cmp),
    ]

    header_h = 30
    cell_w = max(520, min(580, W))
    scale = cell_w / float(W)
    cell_h = int(round(H * scale))
    interp = cv2.INTER_NEAREST if scale != 1.0 else cv2.INTER_AREA

    rendered: List[np.ndarray] = []
    for idx_p, (title, p_img) in enumerate(panel_specs):
        p_interp = cv2.INTER_AREA if idx_p == 0 else interp
        resized = cv2.resize(p_img, (cell_w, cell_h), interpolation=p_interp) if (cell_w != W or cell_h != H) else p_img.copy()
        panel = np.full((cell_h + header_h, cell_w, 3), 240, dtype=np.uint8)
        panel[header_h:, :] = resized
        cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (cell_w - 1, cell_h + header_h - 1), (160, 165, 175), 1)
        rendered.append(panel)

    row0 = np.hstack(rendered[0:4])
    row1 = np.hstack(rendered[4:8])
    grid = np.vstack([row0, row1])

    legend_h = 36
    legend = np.full((legend_h, grid.shape[1], 3), 248, dtype=np.uint8)
    cv2.putText(
        legend,
        f"Phase 2A Wire-Field 6-Ch GT + comp_body_mask Verification (seed={base_seed})  |  Blue=wire_H  Magenta=wire_V  Orange=wire_diag  Green=junc  Red=cross  Teal=non_wire_outline  Yellow=wire-over-outline crossing",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    out = np.vstack([legend, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


# ---------------------------------------------------------------------------
# Multiprocessing Worker & Main Driver
# ---------------------------------------------------------------------------

def _worker_generate_one(task: Tuple[int, str, str, str]) -> List[int]:
    seed, img_path, lbl_path, kind = task
    if kind == "coil_specialist":
        img, anns = generate_coil_specialist_sample(seed)
    else:
        img, anns = generate_scene(seed)
    H, W = img.shape[:2]
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    lines = format_yolo_pose_lines(anns, W, H)
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return [a.class_id for a in anns]


def write_data_yaml(out_dir: Path):
    lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"kpt_shape: [{NUM_KEYPOINTS}, 3]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ingest_gemini_ic_tiles(
    gemini_dir: Path,
    out_dir: Path,
    counts: List[int],
    copies_per_tile: int = 16,
    seed: int = 2026,
) -> Tuple[int, int]:
    """
    Mix augmented copies of Gemini-generated + distilled IC training tiles into
    `out_dir/images/{train,val}` and `out_dir/labels/{train,val}` (crop/pad/scale,
    stroke erosion/dilation, paper contrast, stipple/scan grain augmentations).
    """
    img_dir = gemini_dir / "images"
    lbl_dir = gemini_dir / "labels_distilled"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return 0, 0

    rng = random.Random(seed)
    imgs = sorted(img_dir.glob("*.png"))
    added_tr, added_val = 0, 0

    for img_p in imgs:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        base_bgr = cv2.imread(str(img_p))
        if base_bgr is None:
            continue
        bh, bw = base_bgr.shape[:2]
        raw_objs = []
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 17:
                continue
            cid = int(parts[0])
            cx, cy, w_n, h_n = [float(v) for v in parts[1:5]]
            kps = [(float(parts[5 + 3 * k]), float(parts[6 + 3 * k]), int(parts[7 + 3 * k])) for k in range(4)]
            raw_objs.append((cid, cx * bw, cy * bh, w_n * bw, h_n * bh, kps))
        if not raw_objs:
            continue

        # Save 1 clean copy to val + `copies_per_tile` diverse augmented copies to train
        for copy_idx in range(copies_per_tile + 1):
            is_val = (copy_idx == 0)
            split = "val" if is_val else "train"
            if is_val:
                aug_img = base_bgr.copy()
                ox, oy, nw, nh = 0, 0, bw, bh
            else:
                # Random canvas pad/crop (simulating full-sheet tiling offsets & aspect shifts)
                pad_l = rng.randint(0, int(bw * 0.14))
                pad_r = rng.randint(0, int(bw * 0.14))
                pad_t = rng.randint(0, int(bh * 0.18))
                pad_b = rng.randint(0, int(bh * 0.18))
                padded = cv2.copyMakeBorder(base_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                ph, pw = padded.shape[:2]
                # Mild random crop keeping central IC cleanly inside
                crop_x0 = rng.randint(0, max(0, int(pw * 0.08)))
                crop_y0 = rng.randint(0, max(0, int(ph * 0.08)))
                crop_x1 = pw - rng.randint(0, max(0, int(pw * 0.08)))
                crop_y1 = ph - rng.randint(0, max(0, int(ph * 0.08)))
                aug_img = padded[crop_y0:crop_y1, crop_x0:crop_x1].copy()
                ox = pad_l - crop_x0
                oy = pad_t - crop_y0
                nh, nw = aug_img.shape[:2]

                # Vintage ink/scan realism augmentations
                if rng.random() < 0.35:
                    # Slight stroke thickening (erode dark ink) like 600 DPI Pioneer scans
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                    aug_img = cv2.erode(aug_img, k, iterations=1)
                elif rng.random() < 0.25:
                    aug_img = cv2.GaussianBlur(aug_img, (3, 3), 0.65)
                if rng.random() < 0.35:
                    # Faint halftone stipple band overlay
                    sx0 = rng.randint(0, max(1, nw - 80))
                    sw = rng.randint(40, min(140, nw - sx0))
                    aug_img[::5, sx0 : sx0 + sw : 5] = np.minimum(aug_img[::5, sx0 : sx0 + sw : 5], 175)
                if rng.random() < 0.35:
                    alpha = rng.uniform(0.90, 1.08)
                    beta = rng.uniform(-12, 8)
                    aug_img = np.clip(aug_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            out_lines: List[str] = []
            for cid, ocx, ocy, obw, obh, kps in raw_objs:
                x0 = max(0.0, min(float(nw), ocx - obw * 0.5 + ox))
                y0 = max(0.0, min(float(nh), ocy - obh * 0.5 + oy))
                x1 = max(0.0, min(float(nw), ocx + obw * 0.5 + ox))
                y1 = max(0.0, min(float(nh), ocy + obh * 0.5 + oy))
                if (x1 - x0) < 6.0 or (y1 - y0) < 6.0:
                    continue
                ncx = 0.5 * (x0 + x1) / nw
                ncy = 0.5 * (y0 + y1) / nh
                nbw = (x1 - x0) / nw
                nbh = (y1 - y0) / nh
                kp_tokens = []
                for kxn, kyn, kv in kps:
                    if kv > 0:
                        kx = (kxn * bw + ox) / nw
                        ky = (kyn * bh + oy) / nh
                        if 0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0:
                            kp_tokens.append(f"{kx:.6f} {ky:.6f} {kv}")
                        else:
                            kp_tokens.append("0.000000 0.000000 0")
                    else:
                        kp_tokens.append("0.000000 0.000000 0")
                out_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f} " + " ".join(kp_tokens))
                counts[cid] += 1

            if not out_lines:
                continue
            stem = f"gemini_{img_p.stem}_{copy_idx:02d}"
            cv2.imwrite(str(out_dir / "images" / split / f"{stem}.png"), aug_img)
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if is_val:
                added_val += 1
            else:
                added_tr += 1

    return added_tr, added_val


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic vintage schematic YOLOv11-pose dataset.")
    parser.add_argument("--train", type=int, default=2800, help="Number of training tiles")
    parser.add_argument("--val", type=int, default=300, help="Number of validation tiles")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "training" / "scratch" / "synth_scenes"), help="Output directory")
    parser.add_argument("--mosaic", type=str, default=str(REPO_ROOT / "training" / "scratch" / "synth_scenes" / "sample_mosaic.png"), help="2x2 verification mosaic path")
    parser.add_argument("--coil-specialist", nargs="?", const=400, default=0, type=int, help="Number of dedicated coil-specialist training tiles to mix in (+10%% val)")
    parser.add_argument("--coil-mosaic", type=str, default="", help="Optional path to save 4x4 coil & transformer verification mosaic")
    parser.add_argument("--gemini-ic-dir", type=str, default=str(REPO_ROOT / "training" / "sources" / "synth_ic_tiles"), help="Optional Gemini-generated IC tile dir to blend")
    parser.add_argument("--gemini-copies", type=int, default=18, help="Augmented train copies per Gemini IC tile")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 8) - 2)), help="Parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--clean", action="store_true", help="Remove existing dataset output dir before generating")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.train):
        stem = f"train_{i:05d}"
        tasks.append((
            args.seed + i * 31 + 1,
            str(out_dir / "images" / "train" / f"{stem}.png"),
            str(out_dir / "labels" / "train" / f"{stem}.txt"),
            "train",
        ))
    for i in range(args.val):
        stem = f"val_{i:05d}"
        tasks.append((
            args.seed + 1_000_000 + i * 37 + 7,
            str(out_dir / "images" / "val" / f"{stem}.png"),
            str(out_dir / "labels" / "val" / f"{stem}.txt"),
            "val",
        ))
    if args.coil_specialist > 0:
        n_cs_train = int(args.coil_specialist)
        n_cs_val = max(1, n_cs_train // 10)
        for i in range(n_cs_train):
            stem = f"coil_spec_train_{i:05d}"
            tasks.append((
                args.seed + 2_000_000 + i * 41 + 13,
                str(out_dir / "images" / "train" / f"{stem}.png"),
                str(out_dir / "labels" / "train" / f"{stem}.txt"),
                "coil_specialist",
            ))
        for i in range(n_cs_val):
            stem = f"coil_spec_val_{i:05d}"
            tasks.append((
                args.seed + 3_000_000 + i * 43 + 17,
                str(out_dir / "images" / "val" / f"{stem}.png"),
                str(out_dir / "labels" / "val" / f"{stem}.txt"),
                "coil_specialist",
            ))

    counts = [0] * len(CLASS_NAMES)
    total = len(tasks)
    print(f"Generating {args.train} train + {args.val} val (+{args.coil_specialist} coil-specialist) = {total} tiles using {args.workers} workers...")

    if args.workers <= 1:
        for idx, task in enumerate(tasks, 1):
            for cid in _worker_generate_one(task):
                counts[cid] += 1
            if idx % 250 == 0 or idx == total:
                print(f"  [{idx}/{total}] elapsed {time.time() - t0:.1f}s", flush=True)
    else:
        with mp.Pool(processes=args.workers) as pool:
            for idx, cids in enumerate(pool.imap_unordered(_worker_generate_one, tasks, chunksize=16), 1):
                for cid in cids:
                    counts[cid] += 1
                if idx % 500 == 0 or idx == total:
                    print(f"  [{idx}/{total}] elapsed {time.time() - t0:.1f}s", flush=True)

    if args.gemini_ic_dir:
        gtr, gval = _ingest_gemini_ic_tiles(
            Path(args.gemini_ic_dir),
            out_dir,
            counts,
            copies_per_tile=args.gemini_copies,
            seed=args.seed + 777,
        )
        if gtr or gval:
            print(f"  Blended Gemini IC tiles: +{gtr} train, +{gval} val from {args.gemini_ic_dir}")

    write_data_yaml(out_dir)
    save_sample_mosaic(Path(args.mosaic), base_seed=args.seed + 99991)
    if args.coil_mosaic:
        save_coil_verification_mosaic(Path(args.coil_mosaic), base_seed=args.seed + 202601)

    dt = time.time() - t0
    print(f"\nDone in {dt:.1f}s ({total / max(0.1, dt):.1f} tiles/s).")
    print(f"Dataset YAML: {out_dir / 'data.yaml'}")
    print(f"Sample mosaic: {args.mosaic}")
    print("\nPer-class instance counts (train + val):")
    for cid, name in enumerate(CLASS_NAMES):
        print(f"  {cid:2d} {name:12s}: {counts[cid]:6d}")
    print(f"  TOTAL          : {sum(counts):6d}")


if __name__ == "__main__":
    main()
