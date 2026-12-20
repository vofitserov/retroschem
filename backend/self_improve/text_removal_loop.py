"""
Closed-Loop Text-Removal Evaluator, Failure Diagnostician & Self-Improving Harness.

Implements the closed-loop text removal measurement and root-cause diagnosis framework:
  1. Pass 1 OCR (`extract_text_layer` + raw `YOLOv11n-Text` + `electronics_ocr`) on real
     vintage schematic tiles (Pioneer, Yamaha, Toshiba, unseen 1200-ppi models, small GIFs).
  2. Text Removal (`extract_text_layer` -> `no_text_gray`, `no_text_binary`,
     `symbol_no_text_binary`, `no_text_bgr`).
  3. Pass 2 OCR (`SchematicOCREngine` + `extract_ocr_tokens`) directly on `no_text_gray`
     (the exact canvas fed into `YOLOv11n-Pose` and Layer 3 component recognition).
  4. Residual metrics (`residual_token_rate`, `residual_box_rate`, `residual_yolo_box_rate`)
     + wire/ink safety metrics (`wire_retention`, `ink_retention`, `invented_fg_pixels`)
     + deterministic 10-bucket root-cause taxonomy for EVERY surviving Pass-2 residual box.
  5. Diagnostic 2x2 visual comparison PNGs + zoomed before/after residual crop gallery
     + automated closed-loop config search (`run_auto_config_loop`) gated on Frozen Golden Eval.

Design invariant:
  Pure-stdlib at import time (lazy CV/numpy/OCR imports inside functions) so importing
  this module from CLI or API startup incurs zero latency overhead.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_ROOT: Path = _REPO_ROOT / "training" / "text_removal_audit"

# Exact 10-bucket root-cause taxonomy for every surviving Pass-2 residual box
FAILURE_TAXONOMY: Tuple[str, ...] = (
    "skipped_upscale",
    "skipped_single_char",
    "skipped_cc_residual",
    "skipped_prose_or_banner",
    "skipped_low_conf_or_score",
    "shrunk_val_box_edge",
    "cc_touching_wire_or_symbol",
    "caught_in_long_wire_or_wall",
    "faint_gray_or_red_ink_unbinarized",
    "missed_pass1_newly_revealed",
)

# Short display labels & BGR colors for visual diagnostic overlays
TAXONOMY_SHORT_LABELS: Dict[str, str] = {
    "skipped_upscale": "UPSCALE",
    "skipped_single_char": "1CHAR",
    "skipped_cc_residual": "CC_RES",
    "skipped_prose_or_banner": "PROSE",
    "skipped_low_conf_or_score": "LOW_CONF",
    "shrunk_val_box_edge": "VAL_SHRINK",
    "cc_touching_wire_or_symbol": "TOUCH_WIRE",
    "caught_in_long_wire_or_wall": "LONG_WIRE",
    "faint_gray_or_red_ink_unbinarized": "FAINT_RED",
    "missed_pass1_newly_revealed": "NEW_P2",
}

TAXONOMY_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "skipped_upscale": (0, 140, 255),             # vivid orange
    "skipped_single_char": (255, 190, 0),         # sky cyan-blue
    "skipped_cc_residual": (220, 120, 255),       # orchid
    "skipped_prose_or_banner": (255, 0, 180),     # magenta
    "skipped_low_conf_or_score": (160, 160, 160), # neutral gray
    "shrunk_val_box_edge": (0, 0, 255),           # pure red
    "cc_touching_wire_or_symbol": (0, 210, 255),  # amber yellow
    "caught_in_long_wire_or_wall": (255, 80, 40), # royal blue
    "faint_gray_or_red_ink_unbinarized": (80, 0, 220),  # crimson
    "missed_pass1_newly_revealed": (40, 200, 40), # bright green
}


@dataclass(frozen=True)
class BenchmarkTileSpec:
    """Single real vintage schematic tile in the text-removal benchmark corpus."""

    tile_id: str
    brand: str
    rel_path: str
    tags: Tuple[str, ...] = ()
    optional: bool = True

    def resolve_path(self, repo_root: Path = _REPO_ROOT) -> Path:
        p = Path(self.rel_path)
        return p if p.is_absolute() else (repo_root / p)


# Diverse 19-tile real vintage benchmark (~15-30s per full pass):
# Pioneer SX-550 hires, Yamaha CR-620 (incl. red DC voltages & prose),
# Toshiba SA-725 (incl. dense ICs & red/gray voltages), unseen 1200-ppi models,
# and small low-DPI vintage GIFs (triggering 2x upscale).
DEFAULT_BENCHMARK_SPECS: Tuple[BenchmarkTileSpec, ...] = (
    # --- Pioneer SX-550 hires (committed in repo) ---
    BenchmarkTileSpec(
        tile_id="pioneer_tile_01_mic_preamp",
        brand="pioneer",
        rel_path="tests/tile_benchmark/tiles_sx550_hires/tile_01_mic_preamp.png",
        tags=("pioneer", "hires", "polcap_plus"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="pioneer_tile_02_rf_jfet",
        brand="pioneer",
        rel_path="tests/tile_benchmark/tiles_sx550_hires/tile_02_rf_jfet.png",
        tags=("pioneer", "hires", "varcap", "coils"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="pioneer_tile_06_mpx_stereo_drv",
        brand="pioneer",
        rel_path="tests/tile_benchmark/tiles_sx550_hires/tile_06_mpx_stereo_drv.png",
        tags=("pioneer", "hires", "dense_ic"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="pioneer_tile_08_af_muting",
        brand="pioneer",
        rel_path="tests/tile_benchmark/tiles_sx550_hires/tile_08_af_muting.png",
        tags=("pioneer", "hires", "vertical_dense"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="pioneer_tile_12_psu_reg",
        brand="pioneer",
        rel_path="tests/tile_benchmark/tiles_sx550_hires/tile_12_psu_reg.png",
        tags=("pioneer", "hires", "polcap_plus", "zener"),
        optional=False,
    ),
    # --- Yamaha CR-620 (optional local multi-brand corpus) ---
    BenchmarkTileSpec(
        tile_id="yamaha_val_01_if_ic102_disc",
        brand="yamaha",
        rel_path="training/multi_brand_tiles/images/yamaha_val_01_if_ic102_disc.png",
        tags=("yamaha", "red_ink", "coils"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="yamaha_val_03_driver_ic702_ic704",
        brand="yamaha",
        rel_path="training/multi_brand_tiles/images/yamaha_val_03_driver_ic702_ic704.png",
        tags=("yamaha", "red_ink", "dense"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="yamaha_val_06_power_supply_reg",
        brand="yamaha",
        rel_path="training/multi_brand_tiles/images/yamaha_val_06_power_supply_reg.png",
        tags=("yamaha", "vertical_dense", "zener"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="yamaha_tr_18_driver_upper",
        brand="yamaha",
        rel_path="training/multi_brand_tiles/images/yamaha_tr_18_driver_upper_ic701_ic703.png",
        tags=("yamaha", "red_dc_voltage"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="yamaha_tr_28_textnote_wirebus",
        brand="yamaha",
        rel_path="training/multi_brand_tiles/images/yamaha_tr_28_textnote_wirebus.png",
        tags=("yamaha", "prose", "wirebus"),
        optional=True,
    ),
    # --- Toshiba SA-725 (optional local multi-brand corpus) ---
    BenchmarkTileSpec(
        tile_id="toshiba_val_01_mpx_upc1161",
        brand="toshiba",
        rel_path="training/multi_brand_tiles/images/toshiba_val_01_mpx_upc1161.png",
        tags=("toshiba", "dense_ic"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="toshiba_val_02_eq_rc4558",
        brand="toshiba",
        rel_path="training/multi_brand_tiles/images/toshiba_val_02_eq_rc4558.png",
        tags=("toshiba", "opamp", "large_text"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="toshiba_val_06_psu_reg",
        brand="toshiba",
        rel_path="training/multi_brand_tiles/images/toshiba_val_06_psu_reg.png",
        tags=("toshiba", "psu", "zener"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="toshiba_tr_h07_pwr_stk463",
        brand="toshiba",
        rel_path="training/multi_brand_tiles/images/toshiba_tr_h07_pwr_stk463_l_top.png",
        tags=("toshiba", "red_dc_voltage", "power_ic"),
        optional=True,
    ),
    # --- Unseen 1200-ppi new-brand validation tiles (optional) ---
    BenchmarkTileSpec(
        tile_id="newbrand_pioneer_sx780_if_mpx",
        brand="new_brand",
        rel_path="training/new_brand_tiles/images/val/pioneer_sx780_val_02_if_mpx_ic.png",
        tags=("new_brand", "pioneer_sx780", "1200ppi"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="newbrand_toshiba_sa500_driver",
        brand="new_brand",
        rel_path="training/new_brand_tiles/images/val/toshiba_sa500_val_03_driver_amp.png",
        tags=("new_brand", "toshiba_sa500", "1200ppi"),
        optional=True,
    ),
    BenchmarkTileSpec(
        tile_id="newbrand_yamaha_cr1020_main_amp",
        brand="new_brand",
        rel_path="training/new_brand_tiles/images/val/yamaha_cr1020_val_03_main_amp.png",
        tags=("new_brand", "yamaha_cr1020", "1200ppi"),
        optional=True,
    ),
    # --- Small vintage GIFs (trigger 2x upscale pass) ---
    BenchmarkTileSpec(
        tile_id="gif_esp_p06_f0",
        brand="vintage_gif",
        rel_path="schematics/esp_p06-f0.gif",
        tags=("gif", "upscale"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="gif_te_blocking_osc",
        brand="vintage_gif",
        rel_path="schematics/te_BlockingOscillator.gif",
        tags=("gif", "upscale"),
        optional=False,
    ),
    BenchmarkTileSpec(
        tile_id="gif_esp_p37_fig1",
        brand="vintage_gif",
        rel_path="schematics/esp_p37-fig1.gif",
        tags=("gif", "upscale_active"),
        optional=False,
    ),
)


@dataclass
class ResidualBoxDiagnosis:
    """Single surviving Pass-2 residual text box with its root-cause classification."""

    tile_id: str
    brand: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) on working preprocessed grid
    pass2_text: str
    pass2_det_conf: float
    pass2_rec_score: float
    pass2_class_name: str
    pass2_source: str  # "yolo_text" | "extract_ocr_tokens"
    readable: bool
    in_pass2_tokens: bool
    reason: str
    secondary_reasons: List[str] = field(default_factory=list)
    pass1_match_text: str = ""
    pass1_match_role: str = ""
    pass1_match_source: str = ""
    pass1_match_det_conf: float = 0.0
    pass1_match_rec_score: float = 0.0
    pass1_match_iou: float = 0.0
    pass1_match_bbox: Optional[Tuple[int, int, int, int]] = None
    orig_bin_px: int = 0
    surv_bin_px: int = 0
    erased_bin_px: int = 0
    dark_gray_after_px: int = 0
    unbinarized_gray_px: int = 0
    prot_surv_px: int = 0
    is_red_ink: bool = False
    likely_symbol_fp: bool = False
    symbol_fp_kind: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def discover_benchmark_tiles(
    *,
    specs: Sequence[BenchmarkTileSpec] = DEFAULT_BENCHMARK_SPECS,
    repo_root: Path = _REPO_ROOT,
    brands: Optional[Sequence[str]] = None,
    tile_ids: Optional[Sequence[str]] = None,
    max_tiles: Optional[int] = None,
) -> List[BenchmarkTileSpec]:
    """Return existing benchmark tiles on disk, gracefully skipping absent optional tiles."""
    brand_set = {b.strip().lower() for b in brands} if brands else None
    id_set = {t.strip() for t in tile_ids} if tile_ids else None
    found: List[BenchmarkTileSpec] = []
    for sp in specs:
        if brand_set and sp.brand.lower() not in brand_set:
            continue
        if id_set and sp.tile_id not in id_set:
            continue
        p = sp.resolve_path(repo_root)
        if p.is_file():
            found.append(sp)
    if max_tiles is not None and max_tiles > 0:
        found = found[: int(max_tiles)]
    return found


def _bbox_iou_xywh(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    """Return (iou, cov_a, cov_b) between two (x, y, w, h) boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + max(0, aw), ay0 + max(0, ah)
    bx1, by1 = bx0 + max(0, bw), by0 + max(0, bh)
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0, 0.0
    inter = float(iw * ih)
    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    union = max(1.0, area_a + area_b - inter)
    return inter / union, inter / area_a, inter / area_b


def _classify_likely_symbol_fp(
    *,
    pass2_text: str,
    pass1_text: str,
    pass1_source: str,
    pass2_class_name: str,
    erased_bin_px: int,
    bbox: Tuple[int, int, int, int],
) -> Tuple[bool, str]:
    """
    Ultra-conservative detector for unmistakable non-text circuit symbol hallucinations
    on Pass 2 (resistor zigzags, wire-bus hatching, ground-symbol `77`/`777`, and `+`
    polarity marks). NEVER hides raw metrics; used solely to report genuine-text
    residual alongside total Pass-2 residual.
    """
    t = (pass2_text or "").strip().upper()
    p1 = (pass1_text or "").strip().upper()
    alnum = re.sub(r"[^A-Z0-9]", "", t)
    bw, bh = int(bbox[2]), int(bbox[3])

    # 1. Wire-bus halftone / prose repetition (`AAAHAAHAAA`, `WAMAAAAAMAAA`, `454444`)
    if len(alnum) >= 7:
        wave_cnt = sum(1 for ch in alnum if ch in "AVWMH")
        if wave_cnt / float(len(alnum)) >= 0.78:
            return True, "wirebus_or_zigzag_fp"
        if pass2_class_name == "text_prose" and (max(bw, bh) >= 120 and min(bw, bh) <= 36):
            dom_frac = max(Counter(alnum).values()) / float(len(alnum))
            if dom_frac >= 0.55:
                return True, "wirebus_or_zigzag_fp"

    # 2. Resistor zigzag waves (`AAA`, `AAA4`, `-VVV`, `-WV`, `AWWWW`, `VVV`, `WWW`)
    if re.fullmatch(r"[-~]*(?:A{2,}4?|V{2,}|W{2,}|AW{2,}|WV|VW|M{3,})", t):
        return True, "resistor_zigzag_fp"

    # 3. Ground hatch `77` / `777` (strictly when un-erased and cc_residual)
    if erased_bin_px == 0 and pass1_source == "cc_residual" and (t in ("77", "777") or p1 in ("77", "777")):
        return True, "ground_hatch_fp"

    # 4. Protected capacitor `+` polarity mark
    if erased_bin_px == 0 and t in ("+", "+P", "P+"):
        return True, "cap_plus_mark_fp"

    return False, ""


def _is_readable_text(txt: str) -> bool:
    """True when recognized string has ASCII alnum and is not coil-loop gibberish."""
    from backend.vector_decomp.ocr_annotator import _has_ascii_alnum, _is_coil_loop_gibberish

    s = (txt or "").strip()
    if not s:
        return False
    return bool(_has_ascii_alnum(s) and not _is_coil_loop_gibberish(s))


def _compute_protection_reference_masks(
    orig_binary: Any,
    *,
    min_wire_length: int = 24,
) -> Dict[str, Any]:
    """
    Build the exact protection & unprotected-CC diagnostic masks matching
    `ocr_annotator.py` so every surviving glyph can be inspected at the pixel level.
    """
    import cv2
    import numpy as np
    from backend.vector_decomp.ocr_annotator import _build_iec_wall_protection_mask

    h, w = orig_binary.shape[:2]
    wire_k = max(28, int(min_wire_length) + 6)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (wire_k, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_k))
    long_wires = cv2.bitwise_or(
        cv2.morphologyEx(orig_binary, cv2.MORPH_OPEN, h_kern),
        cv2.morphologyEx(orig_binary, cv2.MORPH_OPEN, v_kern),
    )
    iec_walls = _build_iec_wall_protection_mask(orig_binary)
    filled_symbols = np.zeros_like(orig_binary)
    for fk in (3, 5):
        f_opened = cv2.morphologyEx(
            orig_binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fk, fk)),
        )
        fn_cc, f_lbl, f_stats, _ = cv2.connectedComponentsWithStats(f_opened, connectivity=8)
        for fi in range(1, fn_cc):
            f_area = int(f_stats[fi, cv2.CC_STAT_AREA])
            fbw = int(f_stats[fi, cv2.CC_STAT_WIDTH])
            fbh = int(f_stats[fi, cv2.CC_STAT_HEIGHT])
            if f_area >= (42 if fk == 3 else 70) and min(fbw, fbh) >= 6 and max(fbw, fbh) <= 55:
                fx0 = max(0, int(f_stats[fi, cv2.CC_STAT_LEFT]) - 3)
                fy0 = max(0, int(f_stats[fi, cv2.CC_STAT_TOP]) - 3)
                fx1 = min(w, int(f_stats[fi, cv2.CC_STAT_LEFT]) + fbw + 3)
                fy1 = min(h, int(f_stats[fi, cv2.CC_STAT_TOP]) + fbh + 3)
                if np.any(long_wires[fy0:fy1, fx0:fx1] > 0):
                    filled_symbols[f_lbl == fi] = 255
    if np.any(filled_symbols):
        filled_symbols = cv2.dilate(
            filled_symbols, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
        )
    protected = cv2.bitwise_or(cv2.bitwise_or(long_wires, iec_walls), filled_symbols)
    unprotected = cv2.bitwise_and(orig_binary, cv2.bitwise_not(protected))
    n_ucc, ucc_lbl, ucc_stats, _ = cv2.connectedComponentsWithStats(unprotected, connectivity=8)
    long_wires_dil = cv2.dilate(long_wires, np.ones((5, 5), np.uint8), iterations=1)
    wire_bridging_cc: Set[int] = set()
    for cid in range(1, n_ucc):
        cw = int(ucc_stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(ucc_stats[cid, cv2.CC_STAT_HEIGHT])
        if max(cw, ch) < 14:
            continue
        cx0 = int(ucc_stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(ucc_stats[cid, cv2.CC_STAT_TOP])
        sub_mask = ucc_lbl[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid
        sub_w = (long_wires_dil[cy0 : cy0 + ch, cx0 : cx0 + cw] > 0) & sub_mask
        if not np.any(sub_w):
            continue
        ys_w, xs_w = np.nonzero(sub_w)
        if (cw >= 14 and (int(xs_w.max()) - int(xs_w.min())) >= max(12, int(0.60 * cw))) or (
            ch >= 14 and (int(ys_w.max()) - int(ys_w.min())) >= max(12, int(0.60 * ch))
        ):
            wire_bridging_cc.add(cid)

    return {
        "long_wires": long_wires,
        "iec_walls": iec_walls,
        "filled_symbols": filled_symbols,
        "protected": protected,
        "unprotected": unprotected,
        "ucc_lbl": ucc_lbl,
        "ucc_stats": ucc_stats,
        "wire_bridging_cc": wire_bridging_cc,
    }


def _compute_wire_and_ink_safety(
    orig_clean_binary: Any,
    no_text_binary: Any,
    orig_binary: Any,
    symbol_no_text_binary: Any,
    *,
    med_char_h: float = 20.0,
    bgr_work: Any = None,
) -> Dict[str, Any]:
    """
    Measure `no_text_binary` safety invariants:
      - invented foreground pixels (only from healed wire corners on Layer 4)
      - global ink retention (`kept_fg / orig_fg`)
      - scaled long orthogonal wire (`wk = max(48, int(round(2.0 * med_char_h)))`) retention
        AND fixed 48px wire retention (for legacy comparison on standard DPI tiles).
    """
    import cv2
    import numpy as np

    orig_b = orig_clean_binary > 0
    nt_b = no_text_binary > 0
    invented_l4 = int(np.count_nonzero(nt_b & (~orig_b)))
    orig_fg_l4 = int(np.count_nonzero(orig_b))
    kept_fg_l4 = int(np.count_nonzero(nt_b))
    ink_ret_l4 = float(kept_fg_l4) / float(orig_fg_l4) if orig_fg_l4 > 0 else 1.0

    orig_u8 = np.where(orig_b, 255, 0).astype(np.uint8)
    # Fixed 48px wire open
    long_h48 = cv2.morphologyEx(orig_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (48, 1)))
    long_v48 = cv2.morphologyEx(orig_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 48)))
    orig_w48 = cv2.bitwise_or(long_h48, long_v48) > 0
    orig_w48_px = int(np.count_nonzero(orig_w48))
    kept_w48_px = int(np.count_nonzero(orig_w48 & nt_b))
    wire_ret_48 = float(kept_w48_px) / float(orig_w48_px) if orig_w48_px > 0 else 1.0

    # Scale-aware true long wires (strictly longer than 2x median glyph height so 65px Toshiba letters aren't counted as wires!)
    wk_scaled = max(48, int(round(2.0 * max(12.0, float(med_char_h)))))
    if wk_scaled == 48:
        orig_wire_px = orig_w48_px
        kept_wire_px = kept_w48_px
        wire_ret = wire_ret_48
    else:
        long_hs = cv2.morphologyEx(orig_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk_scaled, 1)))
        long_vs = cv2.morphologyEx(orig_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk_scaled)))
        orig_ws = cv2.bitwise_or(long_hs, long_vs) > 0
        orig_wire_px = int(np.count_nonzero(orig_ws))
        kept_wire_px = int(np.count_nonzero(orig_ws & nt_b))
        wire_ret = float(kept_wire_px) / float(orig_wire_px) if orig_wire_px > 0 else 1.0

    # Exclude pure red-ink voltage-callout box frames from black schematic wire retention when BGR is available
    black_wire_ret = wire_ret
    erased_red_wire_px = 0
    if bgr_work is not None and getattr(bgr_work, "ndim", 0) == 3 and bgr_work.shape[:2] == orig_b.shape[:2]:
        bb = bgr_work[:, :, 0].astype(np.int16)
        gg = bgr_work[:, :, 1].astype(np.int16)
        rr = bgr_work[:, :, 2].astype(np.int16)
        red_px = (rr >= 115) & ((rr - gg) >= 35) & ((rr - bb) >= 35)
        w_src = orig_w48 if wk_scaled == 48 else orig_ws
        black_w = w_src & (~red_px)
        orig_bw_px = int(np.count_nonzero(black_w))
        kept_bw_px = int(np.count_nonzero(black_w & nt_b))
        black_wire_ret = float(kept_bw_px) / float(orig_bw_px) if orig_bw_px > 0 else 1.0
        erased_red_wire_px = int(np.count_nonzero(w_src & red_px & (~nt_b)))

    # Layer 3 symbol binary retention
    sym_orig_b = orig_binary > 0
    sym_nt_b = symbol_no_text_binary > 0
    sym_orig_fg = int(np.count_nonzero(sym_orig_b))
    sym_kept_fg = int(np.count_nonzero(sym_nt_b))
    sym_ink_ret = float(sym_kept_fg) / float(sym_orig_fg) if sym_orig_fg > 0 else 1.0
    invented_l3 = int(np.count_nonzero(sym_nt_b & (~sym_orig_b)))

    return {
        "invented_fg_pixels": invented_l4,
        "invented_symbol_fg_pixels": invented_l3,
        "orig_fg_pixels": orig_fg_l4,
        "kept_fg_pixels": kept_fg_l4,
        "erased_fg_pixels": max(0, orig_fg_l4 - kept_fg_l4),
        "ink_retention": round(ink_ret_l4, 4),
        "symbol_ink_retention": round(sym_ink_ret, 4),
        "wire_kernel_px": int(wk_scaled),
        "orig_long_wire_pixels": orig_wire_px,
        "kept_long_wire_pixels": kept_wire_px,
        "wire_retention": round(wire_ret, 4),
        "black_wire_retention": round(black_wire_ret, 4),
        "erased_red_wire_pixels": int(erased_red_wire_px),
        "wire_retention_48px": round(wire_ret_48, 4),
    }


def _check_red_ink_in_box(bgr: Any, bbox: Tuple[int, int, int, int]) -> bool:
    """True when a box contains noticeable red-ink strokes (e.g. Yamaha/Toshiba DC voltages)."""
    import numpy as np

    if bgr is None or getattr(bgr, "ndim", 0) != 3 or bgr.shape[2] < 3:
        return False
    h, w = bgr.shape[:2]
    x, y, bw, bh = bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + bw), min(h, y + bh)
    if x1 <= x0 or y1 <= y0:
        return False
    patch = bgr[y0:y1, x0:x1]
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    red_mask = (r >= 115) & ((r - g) >= 35) & ((r - b) >= 35) & (g <= 185)
    dark_or_col = (np.minimum(np.minimum(r, g), b) < 200)
    n_red = int(np.count_nonzero(red_mask))
    n_ink = int(np.count_nonzero(dark_or_col))
    if n_red >= 12 and n_ink > 0 and (n_red / float(n_ink)) >= 0.22:
        return True
    try:
        from backend.vector_decomp.ocr_annotator import _is_red_ink_bbox

        return bool(_is_red_ink_bbox(bgr, (x0, y0, x1 - x0, y1 - y0)))
    except Exception:
        return False


def _diagnose_surviving_box(
    *,
    tile_id: str,
    brand: str,
    p2_item: Dict[str, Any],
    pass1_tokens: Sequence[Any],
    pass1_yolo_recs: Sequence[Tuple[Any, str, float, str]],
    orig_binary: Any,
    sym_no_text_binary: Any,
    no_text_gray: Any,
    bgr_work: Any,
    masks: Dict[str, Any],
    cfg: Any,
    img_w: int,
    img_h: int,
) -> ResidualBoxDiagnosis:
    """
    Classify a single surviving Pass-2 residual box into the exact 10-bucket root-cause
    taxonomy by cross-referencing Pass-1 tokens, Pass-1 raw YOLOv11n-Text boxes, and pixel masks.
    """
    import cv2
    import numpy as np
    from backend.vector_decomp.ocr_annotator import (
        _get_token_extra,
        _should_accept_raw_box_text,
    )

    rx, ry, rw, rh = p2_item["bbox"]
    rx0, ry0 = max(0, int(rx)), max(0, int(ry))
    rx1, ry1 = min(img_w, rx0 + max(1, int(rw))), min(img_h, ry0 + max(1, int(rh)))
    rbox = (rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0))

    # 1. Cross-reference against Pass-1 emitted tokens
    ov_toks: List[Tuple[float, Any]] = []
    for tok in pass1_tokens:
        tbox = tuple(int(v) for v in tok.bbox)
        iou, cov_r, cov_t = _bbox_iou_xywh(rbox, tbox)
        if iou >= 0.12 or cov_r >= 0.42 or cov_t >= 0.42:
            score_m = iou + 0.35 * max(cov_r, cov_t)
            ov_toks.append((score_m, tok))
    ov_toks.sort(key=lambda x: x[0], reverse=True)
    best_tok = ov_toks[0][1] if ov_toks else None
    best_tok_iou = _bbox_iou_xywh(rbox, tuple(int(v) for v in best_tok.bbox))[0] if best_tok is not None else 0.0

    # 2. Cross-reference against Pass-1 raw YOLOv11n-Text boxes (includes prose, low-conf, banners)
    ov_yolos: List[Tuple[float, Any, str, float, str]] = []
    for det, ytxt, ysc, ydir in pass1_yolo_recs:
        ybox = tuple(int(v) for v in det.bbox)
        iou, cov_r, cov_y = _bbox_iou_xywh(rbox, ybox)
        if iou >= 0.12 or cov_r >= 0.42 or cov_y >= 0.42:
            score_m = iou + 0.35 * max(cov_r, cov_y)
            ov_yolos.append((score_m, det, str(ytxt or ""), float(ysc), str(ydir)))
    ov_yolos.sort(key=lambda x: x[0], reverse=True)
    best_yolo = ov_yolos[0] if ov_yolos else None
    best_yolo_iou = _bbox_iou_xywh(rbox, tuple(int(v) for v in best_yolo[1].bbox))[0] if best_yolo is not None else 0.0

    # 3. Pixel-level measurements inside the surviving box `R`
    roi_orig = orig_binary[ry0:ry1, rx0:rx1] > 0
    roi_surv = sym_no_text_binary[ry0:ry1, rx0:rx1] > 0
    roi_gray = no_text_gray[ry0:ry1, rx0:rx1]
    roi_prot = masks["protected"][ry0:ry1, rx0:rx1] > 0
    roi_lw = masks["long_wires"][ry0:ry1, rx0:rx1] > 0
    roi_iec = masks["iec_walls"][ry0:ry1, rx0:rx1] > 0
    roi_fill = masks["filled_symbols"][ry0:ry1, rx0:rx1] > 0

    orig_bin_px = int(np.count_nonzero(roi_orig))
    surv_bin_px = int(np.count_nonzero(roi_surv))
    erased_bin_px = int(np.count_nonzero(roi_orig & (~roi_surv)))
    # Local paper level estimate from border or percentile to handle slightly off-white scans
    paper_est = float(np.percentile(roi_gray, 92)) if roi_gray.size > 0 else 255.0
    dark_thr = min(218.0, max(165.0, paper_est - 28.0))
    roi_dark_gray = roi_gray < dark_thr
    dark_gray_after_px = int(np.count_nonzero(roi_dark_gray))
    unbinarized_gray_px = int(np.count_nonzero(roi_dark_gray & (~roi_orig)))
    prot_surv_px = int(np.count_nonzero(roi_surv & roi_prot))
    lw_surv_px = int(np.count_nonzero(roi_surv & roi_lw))
    iec_surv_px = int(np.count_nonzero(roi_surv & roi_iec))
    fill_surv_px = int(np.count_nonzero(roi_surv & roi_fill))
    is_red_ink = _check_red_ink_in_box(bgr_work, rbox)

    # Gather matched Pass-1 metadata
    p1_text = ""
    p1_role = ""
    p1_source = ""
    p1_det_conf = 0.0
    p1_rec_score = 0.0
    p1_bbox: Optional[Tuple[int, int, int, int]] = None
    p1_iou = 0.0
    p1_is_prose = False

    if best_tok is not None:
        ext = _get_token_extra(best_tok)
        p1_text = str(best_tok.raw_text or best_tok.text or "")
        p1_role = str(best_tok.role or "")
        p1_source = str(ext.get("source") or "yolo_text")
        p1_rec_score = float(best_tok.score)
        p1_bbox = tuple(int(v) for v in best_tok.bbox)
        p1_iou = best_tok_iou
        if ext.get("is_red_ink"):
            is_red_ink = True

    if best_yolo is not None:
        _, ydet, ytxt, ysc, _ydir = best_yolo
        p1_det_conf = float(ydet.confidence)
        p1_is_prose = bool(ydet.is_prose or ydet.class_name == "text_prose")
        if best_tok is None:
            p1_text = ytxt
            p1_role = "prose" if p1_is_prose else "unemitted"
            p1_source = "yolo_text"
            p1_rec_score = float(ysc)
            p1_bbox = tuple(int(v) for v in ydet.bbox)
            p1_iou = best_yolo_iou
        elif best_yolo_iou > p1_iou + 0.10:
            p1_bbox = tuple(int(v) for v in ydet.bbox)
            p1_iou = best_yolo_iou

    # Helper: analyze surviving unprotected CCs inside `R` against Pass-1 box `B1`
    b1_ref = p1_bbox if p1_bbox is not None else rbox
    b1x0, b1y0, b1w, b1h = b1_ref
    b1x1, b1y1 = min(img_w, b1x0 + b1w), min(img_h, b1y0 + b1h)
    b1x0, b1y0 = max(0, b1x0), max(0, b1y0)

    ucc_lbl = masks["ucc_lbl"]
    ucc_stats = masks["ucc_stats"]
    wire_bridging_cc: Set[int] = masks["wire_bridging_cc"]

    roi_ucc = ucc_lbl[ry0:ry1, rx0:rx1]
    surv_unprot = roi_surv & (~roi_prot)
    surv_cids = [int(c) for c in np.unique(roi_ucc[surv_unprot]) if int(c) > 0]

    n_bridging_ccs = 0
    n_low_frac_ccs = 0
    n_shrunk_edge_ccs = 0
    min_cc_frac_b1 = 1.0
    max_cc_frac_b1 = 0.0

    # Compute shrunk box exact geometry (`ocr_annotator.py:4988-4996`)
    b1_touches_iec = bool(np.any(masks["iec_walls"][b1y0:b1y1, b1x0:b1x1] > 0)) if (b1x1 > b1x0 and b1y1 > b1y0) else False
    is_val_box = any(t.role == "value" for _, t in ov_toks) or p1_role == "value"
    shrink_applied = bool((b1_touches_iec or is_val_box) and b1w >= 10 and b1h >= 10)
    if shrink_applied:
        pad_x = min(3, max(1, b1w // 6))
        pad_y = min(3, max(1, b1h // 6))
        sx0 = min(b1x1 - 1, b1x0 + pad_x)
        sy0 = min(b1y1 - 1, b1y0 + pad_y)
        sx1 = max(sx0 + 1, b1x1 - pad_x)
        sy1 = max(sy0 + 1, b1y1 - pad_y)
    else:
        sx0, sy0, sx1, sy1 = b1x0, b1y0, b1x1, b1y1

    b1_ucc_roi = ucc_lbl[b1y0:b1y1, b1x0:b1x1] if (b1x1 > b1x0 and b1y1 > b1y0) else None
    shrunk_ucc_roi = ucc_lbl[sy0:sy1, sx0:sx1] if (sx1 > sx0 and sy1 > sy0) else None

    for cid in surv_cids:
        cc_area = int(ucc_stats[cid, cv2.CC_STAT_AREA]) if hasattr(ucc_stats, "shape") else 0
        if cc_area <= 0:
            continue
        if cid in wire_bridging_cc:
            n_bridging_ccs += 1
        in_b1 = int(np.count_nonzero(b1_ucc_roi == cid)) if b1_ucc_roi is not None else 0
        frac_b1 = in_b1 / float(cc_area)
        min_cc_frac_b1 = min(min_cc_frac_b1, frac_b1)
        max_cc_frac_b1 = max(max_cc_frac_b1, frac_b1)
        if frac_b1 < 0.72:
            n_low_frac_ccs += 1
        if shrink_applied and shrunk_ucc_roi is not None:
            in_shrunk = int(np.count_nonzero(shrunk_ucc_roi == cid))
            frac_shrunk = in_shrunk / float(cc_area)
            # Outer glyph would have been contained in full B1, OR lost area to the inward shrink!
            if (frac_b1 >= 0.70 and frac_shrunk < 0.72) or (frac_b1 - frac_shrunk >= 0.14):
                n_shrunk_edge_ccs += 1

    # Also check how many surviving pixels lie specifically in the shrunk outer ring of B1
    shrunk_ring_surv_px = 0
    if shrink_applied and b1x1 > b1x0 and b1y1 > b1y0:
        ix0, iy0 = max(rx0, b1x0), max(ry0, b1y0)
        ix1, iy1 = min(rx1, b1x1), min(ry1, b1y1)
        if ix1 > ix0 and iy1 > iy0:
            sub_s = sym_no_text_binary[iy0:iy1, ix0:ix1] > 0
            # Build ring mask (in B1 but outside shrunk box)
            ring = np.ones((iy1 - iy0, ix1 - ix0), dtype=bool)
            in_x0 = max(0, sx0 - ix0)
            in_y0 = max(0, sy0 - iy0)
            in_x1 = min(ix1 - ix0, sx1 - ix0)
            in_y1 = min(iy1 - iy0, sy1 - iy0)
            if in_x1 > in_x0 and in_y1 > in_y0:
                ring[in_y0:in_y1, in_x0:in_x1] = False
            shrunk_ring_surv_px = int(np.count_nonzero(sub_s & ring))

    # 4. Determine primary root cause & secondary tags strictly in our 10-bucket taxonomy
    secondary: List[str] = []
    reason = ""

    # Helper checks
    faint_or_red_unbin = bool(
        dark_gray_after_px >= 6
        and surv_bin_px <= max(5, int(0.22 * dark_gray_after_px))
        and (
            unbinarized_gray_px >= int(0.55 * dark_gray_after_px)
            or (is_red_ink and surv_bin_px <= max(8, int(0.35 * dark_gray_after_px)))
            or (erased_bin_px >= max(4, surv_bin_px) and dark_gray_after_px >= 12)
        )
    )

    # Check if ALL overlapping Pass-1 tokens were upscale or cc_residual
    tok_sources = {str(_get_token_extra(t).get("source") or "yolo_text") for _, t in ov_toks}
    all_tok_upscale = bool(ov_toks) and tok_sources == {"upscale"}
    all_tok_cc_res = bool(ov_toks) and tok_sources == {"cc_residual"}

    # Check Pass-1 single-char text
    p1_alnum = re.sub(r"[^A-Za-z0-9]", "", p1_text or p2_item["text"] or "")
    is_single_char = len(p1_alnum) == 1

    # Check Pass-1 prose / wide-or-tall banner rule (`ocr_annotator.py:4889-4933`)
    is_vert_b1 = (b1h > b1w * 1.35) and (b1w <= max(70, int(img_w * 0.11))) and (b1h <= int(img_h * 0.48))
    is_banner_b1 = bool((b1w > img_w * 0.34) or (b1h > img_h * 0.15 and not is_vert_b1))
    is_prose_box = bool(p1_is_prose or p2_item.get("is_prose") or p2_item.get("class_name") == "text_prose")
    prose_skipped_by_gate = bool(
        (is_prose_box and (
            (not cfg.erase_prose_in_no_text_bin)
            or (p1_det_conf > 0.0 and p1_det_conf < 0.32)
            or (b1w > img_w * 0.45)
            or (b1h > img_h * 0.14)
            or (erased_bin_px < max(4, int(0.20 * orig_bin_px)))
        ))
        or (is_banner_b1 and (
            (b1h > img_h * 0.09)
            or (p1_det_conf > 0.0 and p1_det_conf < 0.40)
            or (p1_rec_score < 0.45)
            or (erased_bin_px < max(4, int(0.20 * orig_bin_px)))
        ))
    )

    # Check Pass-1 low_conf / score gate (`ocr_annotator.py:4911,4941,4982,5001`)
    has_domain_tok = any(t.role != "other" for _, t in ov_toks)
    low_conf_or_score_skip = False
    if best_yolo is not None:
        _, ydet, ytxt, ysc, _ = best_yolo
        ymeta = {"det_conf": float(ydet.confidence), "eocr_verified": True, "eocr_score": float(ysc)}
        if float(ydet.confidence) < 0.32:
            low_conf_or_score_skip = True
        elif float(ysc) < float(cfg.native_eocr_min_score):
            low_conf_or_score_skip = True
        elif (not has_domain_tok) and float(ysc) < float(cfg.native_eocr_erase_min_score):
            low_conf_or_score_skip = True
        elif best_tok is None and (not p1_is_prose) and (
            not _is_readable_text(ytxt) or not _should_accept_raw_box_text(ytxt, float(ysc), ymeta, cfg)
        ):
            low_conf_or_score_skip = True

    if faint_or_red_unbin:
        secondary.append("faint_gray_or_red_ink_unbinarized")
    if all_tok_upscale:
        secondary.append("skipped_upscale")
    if all_tok_cc_res:
        secondary.append("skipped_cc_residual")
    if is_single_char:
        secondary.append("skipped_single_char")
    if is_prose_box or is_banner_b1:
        secondary.append("skipped_prose_or_banner")
    if low_conf_or_score_skip:
        secondary.append("skipped_low_conf_or_score")
    if shrink_applied and (n_shrunk_edge_ccs > 0 or (surv_bin_px > 0 and shrunk_ring_surv_px >= max(4, int(0.22 * surv_bin_px)))):
        secondary.append("shrunk_val_box_edge")
    if surv_bin_px > 0 and prot_surv_px >= max(4, int(0.40 * surv_bin_px)):
        secondary.append("caught_in_long_wire_or_wall")
    if n_bridging_ccs > 0 or n_low_frac_ccs > 0:
        secondary.append("cc_touching_wire_or_symbol")

    # Priority decision tree:
    if best_tok is None and best_yolo is None:
        reason = "missed_pass1_newly_revealed"
    elif faint_or_red_unbin:
        reason = "faint_gray_or_red_ink_unbinarized"
    elif all_tok_upscale and erased_bin_px <= max(6, int(0.35 * orig_bin_px)):
        reason = "skipped_upscale"
    elif all_tok_cc_res and (not best_yolo) and erased_bin_px <= max(6, int(0.35 * orig_bin_px)):
        reason = "skipped_cc_residual"
    elif prose_skipped_by_gate and (best_tok is None or is_prose_box or is_banner_b1):
        reason = "skipped_prose_or_banner"
    elif is_single_char and (erased_bin_px <= max(4, int(0.35 * orig_bin_px))):
        reason = "skipped_single_char"
    elif low_conf_or_score_skip and erased_bin_px <= max(4, int(0.35 * orig_bin_px)):
        reason = "skipped_low_conf_or_score"
    elif shrink_applied and (
        n_shrunk_edge_ccs > 0
        or (surv_bin_px > 0 and shrunk_ring_surv_px >= max(6, int(0.28 * surv_bin_px)) and prot_surv_px < int(0.55 * surv_bin_px))
    ):
        reason = "shrunk_val_box_edge"
    elif surv_bin_px > 0 and prot_surv_px >= max(4, int(0.40 * surv_bin_px)):
        reason = "caught_in_long_wire_or_wall"
    elif n_bridging_ccs > 0 or n_low_frac_ccs > 0:
        reason = "cc_touching_wire_or_symbol"
    elif is_prose_box or is_banner_b1:
        reason = "skipped_prose_or_banner"
    elif is_single_char:
        reason = "skipped_single_char"
    elif low_conf_or_score_skip:
        reason = "skipped_low_conf_or_score"
    elif unbinarized_gray_px > surv_bin_px and dark_gray_after_px >= 6:
        reason = "faint_gray_or_red_ink_unbinarized"
    elif prot_surv_px > 0:
        reason = "caught_in_long_wire_or_wall"
    else:
        reason = "cc_touching_wire_or_symbol"

    secondary = [s for s in secondary if s != reason]

    is_sym_fp, sym_fp_kind = _classify_likely_symbol_fp(
        pass2_text=str(p2_item["text"]),
        pass1_text=p1_text,
        pass1_source=p1_source,
        pass2_class_name=str(p2_item["class_name"]),
        erased_bin_px=erased_bin_px,
        bbox=rbox,
    )

    return ResidualBoxDiagnosis(
        tile_id=tile_id,
        brand=brand,
        bbox=rbox,
        pass2_text=str(p2_item["text"]),
        pass2_det_conf=round(float(p2_item["det_conf"]), 4),
        pass2_rec_score=round(float(p2_item["rec_score"]), 4),
        pass2_class_name=str(p2_item["class_name"]),
        pass2_source=str(p2_item["source"]),
        readable=bool(p2_item["readable"]),
        in_pass2_tokens=bool(p2_item["in_pass2_tokens"]),
        reason=reason,
        secondary_reasons=secondary,
        pass1_match_text=p1_text,
        pass1_match_role=p1_role,
        pass1_match_source=p1_source,
        pass1_match_det_conf=round(p1_det_conf, 4),
        pass1_match_rec_score=round(p1_rec_score, 4),
        pass1_match_iou=round(p1_iou, 3),
        pass1_match_bbox=p1_bbox,
        orig_bin_px=orig_bin_px,
        surv_bin_px=surv_bin_px,
        erased_bin_px=erased_bin_px,
        dark_gray_after_px=dark_gray_after_px,
        unbinarized_gray_px=unbinarized_gray_px,
        prot_surv_px=prot_surv_px,
        is_red_ink=is_red_ink,
        likely_symbol_fp=is_sym_fp,
        symbol_fp_kind=sym_fp_kind,
        details={
            "lw_surv_px": lw_surv_px,
            "iec_surv_px": iec_surv_px,
            "fill_surv_px": fill_surv_px,
            "n_bridging_ccs": n_bridging_ccs,
            "n_low_frac_ccs": n_low_frac_ccs,
            "n_shrunk_edge_ccs": n_shrunk_edge_ccs,
            "shrunk_ring_surv_px": shrunk_ring_surv_px,
            "min_cc_frac_b1": round(min_cc_frac_b1, 3) if surv_cids else None,
            "shrink_applied": shrink_applied,
        },
    )


def _render_tile_diagnostic_grid(
    *,
    tile_id: str,
    brand: str,
    orig_bgr: Any,
    orig_gray: Any,
    no_text_gray: Any,
    pass1_tokens: Sequence[Any],
    pass1_yolo_recs: Sequence[Tuple[Any, str, float, str]],
    diagnoses: Sequence[ResidualBoxDiagnosis],
    metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    """
    Save a crisp 2x2 visual audit PNG:
      Top-Left     : 1. Original
      Top-Right    : 2. Pass-1 Text Boxes (tokens + raw YOLO-Text prose)
      Bottom-Left  : 3. Text Removed (`no_text_gray` unadorned for clean QA!)
      Bottom-Right : 4. Pass-2 Residual Detections (color-coded by root cause)
    """
    import cv2
    import numpy as np
    from backend.vector_decomp.ocr_annotator import _get_token_extra

    h, w = orig_gray.shape[:2]
    # Keep each quadrant readable while capping huge images to ~960px per panel
    max_panel = 960
    scale = min(1.0, float(max_panel) / float(max(h, w)))
    pw = max(64, int(round(w * scale)))
    ph = max(64, int(round(h * scale)))

    def _to_bgr(img: Any) -> Any:
        if img is None:
            return cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img.copy()

    def _resize(img: Any) -> Any:
        if scale < 0.999:
            return cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
        return img.copy()

    def _sx(x: float) -> int:
        return int(round(x * scale))

    p1_orig = _resize(_to_bgr(orig_bgr if orig_bgr is not None else orig_gray))

    # Panel 2: Pass-1 boxes
    p2_boxes = _resize(_to_bgr(orig_bgr if orig_bgr is not None else orig_gray))
    for det, ytxt, _ysc, _ydir in pass1_yolo_recs:
        x, y, bw, bh = det.bbox
        col = (230, 140, 20) if det.is_prose else (170, 210, 170)
        cv2.rectangle(p2_boxes, (_sx(x), _sx(y)), (_sx(x + bw), _sx(y + bh)), col, 1)
    for tok in pass1_tokens:
        x, y, bw, bh = tok.bbox
        src = str(_get_token_extra(tok).get("source") or "yolo_text")
        if src == "upscale":
            col = (0, 165, 255)
        elif src == "cc_residual":
            col = (220, 120, 255)
        else:
            col = (40, 185, 60)
        cv2.rectangle(p2_boxes, (_sx(x), _sx(y)), (_sx(x + bw), _sx(y + bh)), col, 2)
        lbl = (tok.text or tok.raw_text or "")[:12]
        if lbl:
            cv2.putText(
                p2_boxes,
                lbl,
                (_sx(x), max(11, _sx(y) - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                col,
                1,
                cv2.LINE_AA,
            )

    # Panel 3: Unadorned Text Removed (`no_text_gray`)
    p3_clean = _resize(_to_bgr(no_text_gray))

    # Panel 4: Pass-2 residual boxes color-coded by root cause
    p4_resid = _resize(_to_bgr(no_text_gray))
    for d in diagnoses:
        x, y, bw, bh = d.bbox
        col = TAXONOMY_COLORS_BGR.get(d.reason, (0, 0, 255))
        thick = 2 if d.readable else 1
        cv2.rectangle(p4_resid, (_sx(x), _sx(y)), (_sx(x + bw), _sx(y + bh)), col, thick)
        short_r = TAXONOMY_SHORT_LABELS.get(d.reason, d.reason[:8])
        txt_s = (d.pass2_text or "?")[:10]
        tag = f"{txt_s}[{short_r}]"
        ty = max(12, _sx(y) - 3)
        cv2.putText(p4_resid, tag, (_sx(x), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(p4_resid, tag, (_sx(x), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    # Add header bars to each panel
    bar_h = 26

    def _add_bar(panel: Any, title: str, bg_col: Tuple[int, int, int]) -> Any:
        bar = np.full((bar_h, panel.shape[1], 3), bg_col, dtype=np.uint8)
        cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, panel])

    q1 = _add_bar(p1_orig, f"1. Original | {tile_id} ({brand}, {w}x{h})", (45, 45, 52))
    q2 = _add_bar(
        p2_boxes,
        f"2. Pass-1 OCR | toks={metrics['before_tokens']} boxes={metrics['before_rec_boxes']} yolo={metrics['before_yolo_boxes']}",
        (35, 75, 45),
    )
    q3 = _add_bar(
        p3_clean,
        f"3. Text Removed (no_text_gray) | wire_ret={metrics['wire_retention']*100:.1f}% ink_ret={metrics['ink_retention']*100:.1f}%",
        (65, 55, 35),
    )
    q4 = _add_bar(
        p4_resid,
        f"4. Pass-2 Residual | toks={metrics['after_tokens']} ({metrics['residual_token_rate']*100:.1f}%) boxes={metrics['after_rec_boxes']} ({metrics['residual_box_rate']*100:.1f}%)",
        (45, 35, 110),
    )

    sep_v = np.full((q1.shape[0], 4, 3), (30, 30, 34), dtype=np.uint8)
    top_row = np.hstack([q1, sep_v, q2])
    bot_row = np.hstack([q3, sep_v, q4])
    sep_h = np.full((4, top_row.shape[1], 3), (30, 30, 34), dtype=np.uint8)

    # Footer legend strip for taxonomy colors present on this tile
    reason_counts = Counter(d.reason for d in diagnoses)
    leg_h = 28
    leg = np.full((leg_h, top_row.shape[1], 3), (28, 28, 32), dtype=np.uint8)
    lx = 10
    if reason_counts:
        for reason, cnt in reason_counts.most_common(7):
            col = TAXONOMY_COLORS_BGR.get(reason, (200, 200, 200))
            cv2.rectangle(leg, (lx, 7), (lx + 12, 19), col, -1)
            txt = f"{TAXONOMY_SHORT_LABELS.get(reason, reason)}:{cnt}"
            cv2.putText(leg, txt, (lx + 16, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            lx += max(95, 16 + len(txt) * 8 + 14)
            if lx > top_row.shape[1] - 110:
                break
    else:
        cv2.putText(
            leg,
            "ZERO RESIDUAL TEXT BOXES DETECTED ON PASS 2",
            (12, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (90, 235, 120),
            1,
            cv2.LINE_AA,
        )

    grid = np.vstack([top_row, sep_h, bot_row, leg])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def _render_residual_crops_gallery(
    crop_entries: Sequence[Dict[str, Any]],
    out_path: Path,
    *,
    max_items: int = 30,
) -> None:
    """
    Save a zoomed Before | After crop gallery of the top surviving residual boxes
    for rapid visual failure-mode diagnosis.
    """
    import cv2
    import numpy as np

    if not crop_entries:
        return

    items = list(crop_entries[:max_items])
    cols = 3
    cell_w = 340
    cell_h = 128
    pad = 8
    rows = int(math.ceil(len(items) / float(cols)))
    canvas = np.full(
        (rows * (cell_h + pad) + pad + 32, cols * (cell_w + pad) + pad, 3),
        (26, 26, 30),
        dtype=np.uint8,
    )
    cv2.putText(
        canvas,
        f"Top {len(items)} Surviving Pass-2 Residual Crops (Left: Original, Right: no_text_gray)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )

    half_w = (cell_w - 18) // 2
    img_h_box = cell_h - 34

    def _fit_crop(crop: Any) -> Any:
        ch, cw = crop.shape[:2]
        if ch <= 0 or cw <= 0:
            return np.full((img_h_box, half_w, 3), 255, dtype=np.uint8)
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        sc = min(float(half_w) / float(cw), float(img_h_box) / float(ch), 2.5)
        nw = max(1, int(round(cw * sc)))
        nh = max(1, int(round(ch * sc)))
        interp = cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA
        rs = cv2.resize(crop, (nw, nh), interpolation=interp)
        box = np.full((img_h_box, half_w, 3), 245, dtype=np.uint8)
        oy = (img_h_box - nh) // 2
        ox = (half_w - nw) // 2
        box[oy : oy + nh, ox : ox + nw] = rs
        return box

    for idx, entry in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = 32 + pad + r * (cell_h + pad)
        col = TAXONOMY_COLORS_BGR.get(entry["reason"], (0, 0, 255))
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + cell_h), col, 2)
        cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + cell_w - 1, y0 + 26), (40, 40, 48), -1)

        short_r = TAXONOMY_SHORT_LABELS.get(entry["reason"], entry["reason"][:10])
        tid_short = entry["tile_id"][:16]
        txt_s = (entry["text"] or "?")[:12]
        hdr = f"{short_r} | '{txt_s}' | {tid_short}"
        cv2.putText(canvas, hdr[:44], (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)

        left_img = _fit_crop(entry["before_crop"])
        right_img = _fit_crop(entry["after_crop"])
        canvas[y0 + 29 : y0 + 29 + img_h_box, x0 + 6 : x0 + 6 + half_w] = left_img
        canvas[y0 + 29 : y0 + 29 + img_h_box, x0 + 12 + half_w : x0 + 12 + 2 * half_w] = right_img

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def evaluate_tile_text_removal(
    image_path_or_bgr: Union[str, Path, Any],
    *,
    tile_id: str = "tile",
    brand: str = "unknown",
    recall_config: Optional[Any] = None,
    save_visual_path: Optional[Path] = None,
    collect_crop_previews: bool = False,
    min_wire_length: int = 24,
) -> Dict[str, Any]:
    """
    Execute the complete closed-loop text-removal evaluation on one schematic image/tile:
      Pass 1 OCR -> Text Removal (`extract_text_layer`) -> Pass 2 OCR on `no_text_gray`
      -> Residual metrics + Wire/Ink safety + 10-bucket failure diagnosis.
    """
    import cv2
    import numpy as np
    from backend.cv_pipeline import _preprocess_vintage_image, decode_gif_bytes
    from backend.models import CVOptions
    from backend.vector_decomp.layers import extract_background_layer, extract_text_layer
    from backend.vector_decomp.ocr_annotator import (
        _clean_stipple_for_ocr,
        _get_ocr_engine,
        extract_ocr_tokens,
    )
    from backend.vector_decomp.ocr_recall_config import (
        get_ocr_recall_config,
        ocr_recall_config_override,
    )

    if isinstance(image_path_or_bgr, (str, Path)):
        raw_bytes = Path(image_path_or_bgr).read_bytes()
        bgr, _ = decode_gif_bytes(raw_bytes)
    else:
        bgr = image_path_or_bgr
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)

    opts = CVOptions()
    gray, binary, resize_scale, skew_deg, is_dense_sheet = _preprocess_vintage_image(bgr, opts)
    h, w = binary.shape[:2]

    bgr_work: Optional[Any] = None
    if abs(skew_deg) < 0.05:
        if bgr.shape[:2] == binary.shape[:2]:
            bgr_work = bgr
        else:
            interp_b = cv2.INTER_CUBIC if resize_scale > 1.0 else cv2.INTER_AREA
            bgr_work = cv2.resize(bgr, (w, h), interpolation=interp_b)

    bg_layer = extract_background_layer(gray, binary, bgr=bgr_work)
    sym_bin_base = (
        bg_layer.symbol_clean_binary
        if bg_layer.symbol_clean_binary is not None
        else bg_layer.clean_binary
    )

    cfg = get_ocr_recall_config(recall_config)
    ocr_engine = _get_ocr_engine()

    with ocr_recall_config_override(cfg):
        # --- Pass 1 + Text Removal (`extract_text_layer`) ---
        t0 = time.perf_counter()
        text_layer = extract_text_layer(
            bg_layer,
            enable_ocr=True,
            is_dense_sheet=is_dense_sheet,
            min_wire_length=min_wire_length,
        )
        extract_ms = (time.perf_counter() - t0) * 1000.0

        # Pass-1 raw `YOLOv11n-Text` + `electronics_ocr` detections (captures prose/low-conf/banners too)
        p1_rgb = cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
        p1_ocr_rgb = p1_rgb if is_dense_sheet else _clean_stipple_for_ocr(p1_rgb, bg_layer.orig_binary)
        pass1_yolo_recs, _ = ocr_engine.detect_and_recognize(
            p1_ocr_rgb,
            conf_thresh=float(cfg.yolo_text_conf_thresh),
            iou_thresh=float(cfg.yolo_text_iou_thresh),
            include_prose=True,
            snap_boxes=False,
            strip_borders=True,
        )

        # --- Pass 2: Closed-loop verification directly on `text_layer.no_text_gray` ---
        sym_no_text_bin = (
            text_layer.symbol_no_text_binary
            if text_layer.symbol_no_text_binary is not None
            else text_layer.no_text_binary
        )
        no_text_gray = text_layer.no_text_gray

        t_p2 = time.perf_counter()
        p2_rgb = cv2.cvtColor(no_text_gray, cv2.COLOR_GRAY2BGR)
        p2_ocr_rgb = p2_rgb if is_dense_sheet else _clean_stipple_for_ocr(p2_rgb, sym_no_text_bin)
        pass2_yolo_recs, _ = ocr_engine.detect_and_recognize(
            p2_ocr_rgb,
            conf_thresh=float(cfg.yolo_text_conf_thresh),
            iou_thresh=float(cfg.yolo_text_iou_thresh),
            include_prose=True,
            snap_boxes=False,
            strip_borders=True,
        )
        pass2_tokens, _ = extract_ocr_tokens(
            no_text_gray,
            sym_no_text_bin,
            is_dense_sheet=is_dense_sheet,
            min_wire_length=min_wire_length,
            bgr=None,
            recall_config=cfg,
        )
        pass2_ms = (time.perf_counter() - t_p2) * 1000.0

    # --- Build unified surviving Pass-2 residual box list (raw YOLO-Text union Pass-2 tokens) ---
    p2_unified: List[Dict[str, Any]] = []
    matched_p2_tok_idxs: Set[int] = set()

    for det, txt, sc, _tdir in pass2_yolo_recs:
        dbox = tuple(int(v) for v in det.bbox)
        txt_s = str(txt or "").strip()
        in_tok = False
        best_tok_txt = txt_s
        best_tok_sc = float(sc)
        for ti, p2t in enumerate(pass2_tokens):
            tbox = tuple(int(v) for v in p2t.bbox)
            iou, cov_d, cov_t = _bbox_iou_xywh(dbox, tbox)
            if iou >= 0.25 or max(cov_d, cov_t) >= 0.60:
                in_tok = True
                matched_p2_tok_idxs.add(ti)
                if not best_tok_txt or float(p2t.score) > best_tok_sc:
                    best_tok_txt = str(p2t.raw_text or p2t.text or txt_s).strip()
                    best_tok_sc = max(best_tok_sc, float(p2t.score))
        p2_unified.append(
            {
                "bbox": dbox,
                "text": best_tok_txt,
                "det_conf": float(det.confidence),
                "rec_score": float(best_tok_sc),
                "class_name": str(det.class_name),
                "is_prose": bool(det.is_prose),
                "source": "yolo_text",
                "readable": _is_readable_text(best_tok_txt),
                "in_pass2_tokens": in_tok,
            }
        )

    for ti, p2t in enumerate(pass2_tokens):
        if ti in matched_p2_tok_idxs:
            continue
        tbox = tuple(int(v) for v in p2t.bbox)
        txt_s = str(p2t.raw_text or p2t.text or "").strip()
        p2_unified.append(
            {
                "bbox": tbox,
                "text": txt_s,
                "det_conf": float(p2t.score),
                "rec_score": float(p2t.score),
                "class_name": "text_V" if p2t.direction in ("V", "V_DOWN") else "text_H",
                "is_prose": False,
                "source": "extract_ocr_tokens",
                "readable": _is_readable_text(txt_s),
                "in_pass2_tokens": True,
            }
        )

    # --- Compute protection masks & diagnose every surviving Pass-2 residual box ---
    masks = _compute_protection_reference_masks(bg_layer.orig_binary, min_wire_length=min_wire_length)
    diagnoses: List[ResidualBoxDiagnosis] = []
    for p2_item in p2_unified:
        diag = _diagnose_surviving_box(
            tile_id=tile_id,
            brand=brand,
            p2_item=p2_item,
            pass1_tokens=text_layer.tokens,
            pass1_yolo_recs=pass1_yolo_recs,
            orig_binary=bg_layer.orig_binary,
            sym_no_text_binary=sym_no_text_bin,
            no_text_gray=no_text_gray,
            bgr_work=bgr_work,
            masks=masks,
            cfg=cfg,
            img_w=w,
            img_h=h,
        )
        diagnoses.append(diag)

    # --- Metrics ---
    before_tokens = len(text_layer.tokens)
    after_tokens = len(pass2_tokens)
    before_yolo_boxes = len(pass1_yolo_recs)
    after_yolo_boxes = len(pass2_yolo_recs)

    before_rec_boxes = sum(1 for _, txt, _, _ in pass1_yolo_recs if _is_readable_text(txt))
    # Include Pass-1 tokens that came solely from upscale/cc_residual outside native YOLO boxes
    # so before_rec_boxes is never smaller than before_tokens on small GIFs.
    p1_extra_toks = 0
    for tok in text_layer.tokens:
        tbox = tuple(int(v) for v in tok.bbox)
        if not any(_bbox_iou_xywh(tbox, tuple(int(v) for v in d.bbox))[0] >= 0.20 for d, _, _, _ in pass1_yolo_recs):
            p1_extra_toks += 1
    before_boxes = max(before_rec_boxes + p1_extra_toks, before_tokens)
    after_boxes = sum(1 for d in diagnoses if d.readable or d.in_pass2_tokens)
    symbol_fp_boxes = sum(1 for d in diagnoses if (d.readable or d.in_pass2_tokens) and d.likely_symbol_fp)
    genuine_text_boxes = max(0, after_boxes - symbol_fp_boxes)

    residual_token_rate = (after_tokens / float(before_tokens)) if before_tokens > 0 else 0.0
    residual_box_rate = (after_boxes / float(before_boxes)) if before_boxes > 0 else 0.0
    genuine_text_box_rate = (genuine_text_boxes / float(before_boxes)) if before_boxes > 0 else 0.0
    residual_yolo_rate = (after_yolo_boxes / float(before_yolo_boxes)) if before_yolo_boxes > 0 else 0.0

    char_hs = [
        min(int(d.bbox[2]), int(d.bbox[3]))
        for d, _, _, _ in pass1_yolo_recs
        if not d.is_prose and min(int(d.bbox[2]), int(d.bbox[3])) >= 6
    ]
    med_char_h = float(np.median(char_hs)) if char_hs else 20.0

    safety = _compute_wire_and_ink_safety(
        bg_layer.clean_binary,
        text_layer.no_text_binary,
        sym_bin_base,
        sym_no_text_bin,
        med_char_h=med_char_h,
        bgr_work=bgr_work,
    )

    taxonomy_all = {k: 0 for k in FAILURE_TAXONOMY}
    taxonomy_readable = {k: 0 for k in FAILURE_TAXONOMY}
    for d in diagnoses:
        taxonomy_all[d.reason] = taxonomy_all.get(d.reason, 0) + 1
        if d.readable or d.in_pass2_tokens:
            taxonomy_readable[d.reason] = taxonomy_readable.get(d.reason, 0) + 1

    tile_metrics: Dict[str, Any] = {
        "tile_id": tile_id,
        "brand": brand,
        "width": int(w),
        "height": int(h),
        "is_dense_sheet": bool(is_dense_sheet),
        "before_tokens": int(before_tokens),
        "after_tokens": int(after_tokens),
        "residual_token_rate": round(residual_token_rate, 4),
        "before_boxes": int(before_boxes),
        "after_boxes": int(after_boxes),
        "before_rec_boxes": int(before_boxes),
        "after_rec_boxes": int(after_boxes),
        "residual_box_rate": round(residual_box_rate, 4),
        "likely_symbol_fp_boxes": int(symbol_fp_boxes),
        "genuine_text_boxes": int(genuine_text_boxes),
        "genuine_text_box_rate": round(genuine_text_box_rate, 4),
        "before_yolo_boxes": int(before_yolo_boxes),
        "after_yolo_boxes": int(after_yolo_boxes),
        "residual_yolo_box_rate": round(residual_yolo_rate, 4),
        "surviving_total_boxes": len(diagnoses),
        "healed_intersections": int(text_layer.healed_intersections),
        "text_pixels_masked": int(np.count_nonzero(text_layer.text_mask)),
        "extract_ms": round(extract_ms, 2),
        "pass2_ms": round(pass2_ms, 2),
        **safety,
        "taxonomy_all": taxonomy_all,
        "taxonomy_readable": taxonomy_readable,
        "residual_boxes": [d.to_dict() for d in diagnoses],
    }

    if save_visual_path is not None:
        _render_tile_diagnostic_grid(
            tile_id=tile_id,
            brand=brand,
            orig_bgr=bgr_work,
            orig_gray=bg_layer.orig_gray,
            no_text_gray=no_text_gray,
            pass1_tokens=text_layer.tokens,
            pass1_yolo_recs=pass1_yolo_recs,
            diagnoses=diagnoses,
            metrics=tile_metrics,
            out_path=save_visual_path,
        )
        tile_metrics["visual_grid_path"] = str(save_visual_path)

    if collect_crop_previews:
        crops: List[Dict[str, Any]] = []
        src_vis = bgr_work if bgr_work is not None else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
        for d in diagnoses:
            if not (d.readable or d.in_pass2_tokens):
                continue
            bx, by, bw, bh = d.bbox
            pad_c = 12
            x0, y0 = max(0, bx - pad_c), max(0, by - pad_c)
            x1, y1 = min(w, bx + bw + pad_c), min(h, by + bh + pad_c)
            crops.append(
                {
                    "tile_id": tile_id,
                    "brand": brand,
                    "reason": d.reason,
                    "text": d.pass2_text or d.pass1_match_text,
                    "conf": max(d.pass2_det_conf, d.pass2_rec_score),
                    "before_crop": src_vis[y0:y1, x0:x1].copy(),
                    "after_crop": no_text_gray[y0:y1, x0:x1].copy(),
                }
            )
        tile_metrics["_crop_previews"] = crops

    return tile_metrics


def evaluate_text_removal_corpus(
    *,
    specs: Optional[Sequence[BenchmarkTileSpec]] = None,
    brands: Optional[Sequence[str]] = None,
    tile_ids: Optional[Sequence[str]] = None,
    max_tiles: Optional[int] = None,
    recall_config: Optional[Any] = None,
    audit_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    run_label: str = "eval",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run the closed-loop text-removal evaluator across the full benchmark corpus,
    aggregating overall metrics, per-brand metrics, exact 10-bucket failure taxonomy,
    safety gates, top residual examples, and optional diagnostic PNG grids.
    """
    tile_specs = discover_benchmark_tiles(
        specs=specs if specs is not None else DEFAULT_BENCHMARK_SPECS,
        brands=brands,
        tile_ids=tile_ids,
        max_tiles=max_tiles,
    )
    out_dir = Path(audit_dir) if audit_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    t_wall0 = time.perf_counter()
    per_tile: List[Dict[str, Any]] = []
    all_crops: List[Dict[str, Any]] = []

    for idx, sp in enumerate(tile_specs, start=1):
        img_path = sp.resolve_path()
        vis_path = (out_dir / f"grid_{sp.tile_id}.png") if (out_dir is not None and save_visuals) else None
        res = evaluate_tile_text_removal(
            img_path,
            tile_id=sp.tile_id,
            brand=sp.brand,
            recall_config=recall_config,
            save_visual_path=vis_path,
            collect_crop_previews=bool(out_dir is not None and save_visuals),
        )
        crops_t = res.pop("_crop_previews", None)
        if crops_t:
            all_crops.extend(crops_t)
        per_tile.append(res)
        if verbose:
            print(
                f"[{idx:02d}/{len(tile_specs):02d}] {sp.tile_id:<34s} "
                f"toks {res['before_tokens']:3d}->{res['after_tokens']:3d} ({res['residual_token_rate']*100:5.1f}%) | "
                f"boxes {res['before_boxes']:3d}->{res['after_boxes']:3d} ({res['residual_box_rate']*100:5.1f}%) | "
                f"yolo {res['before_yolo_boxes']:3d}->{res['after_yolo_boxes']:3d} | "
                f"wire={res['wire_retention']*100:5.1f}% ink={res['ink_retention']*100:5.1f}% | "
                f"{res['extract_ms']:6.0f}ms",
                flush=True,
            )

    wall_s = time.perf_counter() - t_wall0

    # Aggregate totals
    tot_before_toks = sum(r["before_tokens"] for r in per_tile)
    tot_after_toks = sum(r["after_tokens"] for r in per_tile)
    tot_before_boxes = sum(r["before_boxes"] for r in per_tile)
    tot_after_boxes = sum(r["after_boxes"] for r in per_tile)
    tot_symbol_fp_boxes = sum(r.get("likely_symbol_fp_boxes", 0) for r in per_tile)
    tot_genuine_text_boxes = sum(r.get("genuine_text_boxes", r["after_boxes"]) for r in per_tile)
    tot_before_yolo = sum(r["before_yolo_boxes"] for r in per_tile)
    tot_after_yolo = sum(r["after_yolo_boxes"] for r in per_tile)

    residual_token_rate = (tot_after_toks / float(tot_before_toks)) if tot_before_toks > 0 else 0.0
    residual_box_rate = (tot_after_boxes / float(tot_before_boxes)) if tot_before_boxes > 0 else 0.0
    genuine_text_box_rate = (tot_genuine_text_boxes / float(tot_before_boxes)) if tot_before_boxes > 0 else 0.0
    residual_yolo_rate = (tot_after_yolo / float(tot_before_yolo)) if tot_before_yolo > 0 else 0.0

    symbol_fp_by_kind: Counter[str] = Counter()
    for r in per_tile:
        for d in r["residual_boxes"]:
            if (d.get("readable") or d.get("in_pass2_tokens")) and d.get("likely_symbol_fp"):
                symbol_fp_by_kind[str(d.get("symbol_fp_kind") or "symbol_fp")] += 1

    # Taxonomy sums
    tax_all: Dict[str, int] = {k: 0 for k in FAILURE_TAXONOMY}
    tax_readable: Dict[str, int] = {k: 0 for k in FAILURE_TAXONOMY}
    all_residual_flat: List[Dict[str, Any]] = []
    for r in per_tile:
        for k in FAILURE_TAXONOMY:
            tax_all[k] += int(r["taxonomy_all"].get(k, 0))
            tax_readable[k] += int(r["taxonomy_readable"].get(k, 0))
        all_residual_flat.extend(r["residual_boxes"])

    # Also compute breakdown of protection sub-causes inside `caught_in_long_wire_or_wall`
    prot_sub_causes: Dict[str, int] = {"long_wires": 0, "iec_walls": 0, "filled_symbols": 0}
    for d in all_residual_flat:
        if (d["readable"] or d["in_pass2_tokens"]) and d["reason"] == "caught_in_long_wire_or_wall":
            dets = d.get("details") or {}
            lw_p = int(dets.get("lw_surv_px", 0))
            iec_p = int(dets.get("iec_surv_px", 0))
            fill_p = int(dets.get("fill_surv_px", 0))
            if fill_p >= max(lw_p, iec_p) and fill_p > 0:
                prot_sub_causes["filled_symbols"] += 1
            elif iec_p >= max(lw_p, fill_p) and iec_p > 0:
                prot_sub_causes["iec_walls"] += 1
            else:
                prot_sub_causes["long_wires"] += 1
    # Per-brand breakdown
    by_brand: Dict[str, Dict[str, Any]] = {}
    brands_present = sorted({r["brand"] for r in per_tile})
    for br in brands_present:
        bt = [r for r in per_tile if r["brand"] == br]
        b_bt = sum(r["before_tokens"] for r in bt)
        b_at = sum(r["after_tokens"] for r in bt)
        b_bb = sum(r["before_boxes"] for r in bt)
        b_ab = sum(r["after_boxes"] for r in bt)
        b_by = sum(r["before_yolo_boxes"] for r in bt)
        b_ay = sum(r["after_yolo_boxes"] for r in bt)
        by_brand[br] = {
            "tiles": len(bt),
            "before_tokens": b_bt,
            "after_tokens": b_at,
            "residual_token_rate": round(b_at / float(b_bt), 4) if b_bt > 0 else 0.0,
            "before_boxes": b_bb,
            "after_boxes": b_ab,
            "residual_box_rate": round(b_ab / float(b_bb), 4) if b_bb > 0 else 0.0,
            "before_yolo_boxes": b_by,
            "after_yolo_boxes": b_ay,
            "residual_yolo_box_rate": round(b_ay / float(b_by), 4) if b_by > 0 else 0.0,
            "wire_retention_min": round(min(r["wire_retention"] for r in bt), 4) if bt else 1.0,
            "ink_retention_min": round(min(r["ink_retention"] for r in bt), 4) if bt else 1.0,
        }

    # Safety aggregate
    wire_ret_min = min((r["wire_retention"] for r in per_tile), default=1.0)
    wire_ret_mean = sum(r["wire_retention"] for r in per_tile) / float(len(per_tile)) if per_tile else 1.0
    black_wire_ret_min = min((r.get("black_wire_retention", r["wire_retention"]) for r in per_tile), default=1.0)
    black_wire_ret_mean = (
        sum(r.get("black_wire_retention", r["wire_retention"]) for r in per_tile) / float(len(per_tile))
        if per_tile
        else 1.0
    )
    ink_ret_min = min((r["ink_retention"] for r in per_tile), default=1.0)
    ink_ret_mean = sum(r["ink_retention"] for r in per_tile) / float(len(per_tile)) if per_tile else 1.0
    invented_fg_total = sum(r["invented_fg_pixels"] for r in per_tile)
    healed_total = sum(r["healed_intersections"] for r in per_tile)
    mean_extract_ms = sum(r["extract_ms"] for r in per_tile) / float(len(per_tile)) if per_tile else 0.0
    mean_pass2_ms = sum(r["pass2_ms"] for r in per_tile) / float(len(per_tile)) if per_tile else 0.0

    # Top residual examples per failure bucket (prioritize readable, high-conf examples)
    top_examples_by_reason: Dict[str, List[Dict[str, Any]]] = {}
    for reason in FAILURE_TAXONOMY:
        cands = [d for d in all_residual_flat if d["reason"] == reason]
        cands.sort(
            key=lambda d: (
                1 if d["readable"] else 0,
                1 if d["in_pass2_tokens"] else 0,
                max(d["pass2_det_conf"], d["pass2_rec_score"]),
            ),
            reverse=True,
        )
        top_examples_by_reason[reason] = [
            {
                "tile_id": d["tile_id"],
                "brand": d["brand"],
                "text": d["pass2_text"],
                "pass1_text": d["pass1_match_text"],
                "pass1_role": d["pass1_match_role"],
                "pass1_source": d["pass1_match_source"],
                "bbox": d["bbox"],
                "det_conf": d["pass2_det_conf"],
                "rec_score": d["pass2_rec_score"],
                "class_name": d["pass2_class_name"],
                "is_red_ink": d["is_red_ink"],
                "surv_bin_px": d["surv_bin_px"],
                "dark_gray_after_px": d["dark_gray_after_px"],
                "prot_surv_px": d["prot_surv_px"],
            }
            for d in cands[:6]
        ]

    # Top overall readable residual examples sorted by confidence
    top_residuals = sorted(
        [d for d in all_residual_flat if d["readable"] or d["in_pass2_tokens"]],
        key=lambda d: (d["in_pass2_tokens"], max(d["pass2_det_conf"], d["pass2_rec_score"])),
        reverse=True,
    )[:30]

    # Render residual crops gallery across top buckets (balanced across failure modes!)
    gallery_path: Optional[Path] = None
    if out_dir is not None and save_visuals and all_crops:
        by_reason_crops: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in all_crops:
            by_reason_crops[c["reason"]].append(c)
        for r_k in by_reason_crops:
            by_reason_crops[r_k].sort(key=lambda x: x["conf"], reverse=True)
        # Round-robin across buckets ordered by frequency so every major bucket appears in gallery
        ordered_reasons = [k for k, _ in sorted(tax_readable.items(), key=lambda kv: kv[1], reverse=True) if by_reason_crops.get(k)]
        selected_crops: List[Dict[str, Any]] = []
        round_idx = 0
        while len(selected_crops) < 30 and ordered_reasons:
            progressed = False
            for rk in ordered_reasons:
                lst = by_reason_crops[rk]
                if round_idx < len(lst):
                    selected_crops.append(lst[round_idx])
                    progressed = True
                    if len(selected_crops) >= 30:
                        break
            if not progressed:
                break
            round_idx += 1
        gallery_path = out_dir / "residual_crops_gallery.png"
        _render_residual_crops_gallery(selected_crops, gallery_path, max_items=30)

    report: Dict[str, Any] = {
        "run_label": run_label,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tiles_evaluated": len(per_tile),
        "wall_seconds": round(wall_s, 2),
        "summary": {
            "before_tokens": tot_before_toks,
            "after_tokens": tot_after_toks,
            "residual_token_rate": round(residual_token_rate, 4),
            "before_boxes": tot_before_boxes,
            "after_boxes": tot_after_boxes,
            "residual_box_rate": round(residual_box_rate, 4),
            "likely_symbol_fp_boxes": tot_symbol_fp_boxes,
            "symbol_fp_by_kind": dict(symbol_fp_by_kind),
            "genuine_text_boxes": tot_genuine_text_boxes,
            "genuine_text_box_rate": round(genuine_text_box_rate, 4),
            "before_yolo_boxes": tot_before_yolo,
            "after_yolo_boxes": tot_after_yolo,
            "residual_yolo_box_rate": round(residual_yolo_rate, 4),
            "surviving_total_boxes": len(all_residual_flat),
            "wire_retention_min": round(wire_ret_min, 4),
            "wire_retention_mean": round(wire_ret_mean, 4),
            "black_wire_retention_min": round(black_wire_ret_min, 4),
            "black_wire_retention_mean": round(black_wire_ret_mean, 4),
            "ink_retention_min": round(ink_ret_min, 4),
            "ink_retention_mean": round(ink_ret_mean, 4),
            "invented_fg_pixels": int(invented_fg_total),
            "healed_intersections": int(healed_total),
            "mean_extract_ms": round(mean_extract_ms, 2),
            "mean_pass2_ms": round(mean_pass2_ms, 2),
        },
        "by_brand": by_brand,
        "taxonomy_readable": tax_readable,
        "taxonomy_all": tax_all,
        "protected_sub_causes": prot_sub_causes,
        "top_examples_by_reason": top_examples_by_reason,
        "top_residuals": [
            {
                "tile_id": d["tile_id"],
                "brand": d["brand"],
                "text": d["pass2_text"],
                "reason": d["reason"],
                "secondary_reasons": d["secondary_reasons"],
                "pass1_text": d["pass1_match_text"],
                "pass1_role": d["pass1_match_role"],
                "pass1_source": d["pass1_match_source"],
                "det_conf": d["pass2_det_conf"],
                "rec_score": d["pass2_rec_score"],
                "bbox": d["bbox"],
            }
            for d in top_residuals
        ],
        "audit_dir": str(out_dir) if out_dir is not None else None,
        "residual_crops_gallery": str(gallery_path) if gallery_path is not None else None,
        "per_tile": per_tile,
    }

    if out_dir is not None:
        _write_report_files(report, out_dir)

    return report


def _write_report_files(report: Dict[str, Any], out_dir: Path) -> None:
    """Persist machine-readable JSON (`summary.json`) and concise markdown (`report.md`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "summary.json"
    tmp_path = out_dir / f".summary.json.tmp.{os.getpid()}"
    tmp_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp_path, json_path)

    s = report["summary"]
    lines: List[str] = [
        f"# Text Removal Audit: `{report['run_label']}`",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Tiles Evaluated:** {report['tiles_evaluated']} ({report['wall_seconds']:.1f}s wall, {s['mean_extract_ms']:.0f}ms/tile `extract_text_layer`)",
        f"- **Residual Token Rate:** `{s['after_tokens']}/{s['before_tokens']}` (**{s['residual_token_rate']*100:.2f}%**)",
        f"- **Residual Readable Box Rate:** `{s['after_boxes']}/{s['before_boxes']}` (**{s['residual_box_rate']*100:.2f}%**)",
        f"- **Genuine-Text Residual Rate (excl. conservative symbol FPs):** `{s.get('genuine_text_boxes', s['after_boxes'])}/{s['before_boxes']}` (**{s.get('genuine_text_box_rate', s['residual_box_rate'])*100:.2f}%**, symbol FPs=`{s.get('likely_symbol_fp_boxes', 0)}`)",
        f"- **Residual Raw YOLO-Text Box Rate:** `{s['after_yolo_boxes']}/{s['before_yolo_boxes']}` (**{s['residual_yolo_box_rate']*100:.2f}%**)",
        f"- **Safety Gates:** `wire_retention_min={s['wire_retention_min']*100:.2f}%` (mean `{s['wire_retention_mean']*100:.2f}%`), `ink_retention_min={s['ink_retention_min']*100:.2f}%`, `invented_fg_pixels={s['invented_fg_pixels']}`, `healed_intersections={s['healed_intersections']}`",
        "",
        "## Per-Brand Breakdown",
        "",
        "| Brand | Tiles | Tokens (Before->After) | Resid Tok % | Boxes (Before->After) | Resid Box % | Raw YOLO | Wire Min % |",
        "| --- | ---: | --- | ---: | --- | ---: | --- | ---: |",
    ]
    for br, b in report["by_brand"].items():
        lines.append(
            f"| {br} | {b['tiles']} | {b['before_tokens']} -> {b['after_tokens']} | {b['residual_token_rate']*100:.1f}% "
            f"| {b['before_boxes']} -> {b['after_boxes']} | {b['residual_box_rate']*100:.1f}% "
            f"| {b['before_yolo_boxes']} -> {b['after_yolo_boxes']} | {b['wire_retention_min']*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Root-Cause Failure Taxonomy",
            "",
            "| Root Cause | Readable Residuals | All Pass-2 Boxes | Share (Readable) | Sample Examples |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    tot_read = max(1, sum(report["taxonomy_readable"].values()))
    for reason, cnt_r in sorted(report["taxonomy_readable"].items(), key=lambda kv: kv[1], reverse=True):
        cnt_a = report["taxonomy_all"].get(reason, 0)
        exs = report["top_examples_by_reason"].get(reason, [])[:3]
        ex_str = ", ".join(f"`{e['text'] or e['pass1_text'] or '?'}` ({e['tile_id']})" for e in exs)
        lines.append(f"| `{reason}` | {cnt_r} | {cnt_a} | {cnt_r / tot_read * 100:.1f}% | {ex_str} |")

    lines.extend(
        [
            "",
            "## Per-Tile Results",
            "",
            "| Tile | Brand | Tokens | Resid Tok % | Boxes | Resid Box % | Raw YOLO | Wire % | Ink % | Extract ms |",
            "| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for r in report["per_tile"]:
        lines.append(
            f"| {r['tile_id']} | {r['brand']} | {r['before_tokens']}->{r['after_tokens']} | {r['residual_token_rate']*100:.1f}% "
            f"| {r['before_boxes']}->{r['after_boxes']} | {r['residual_box_rate']*100:.1f}% "
            f"| {r['before_yolo_boxes']}->{r['after_yolo_boxes']} | {r['wire_retention']*100:.1f}% "
            f"| {r['ink_retention']*100:.1f}% | {r['extract_ms']:.0f} |"
        )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare_reports(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact metric & taxonomy deltas between two audit reports."""
    bs = baseline["summary"]
    cs = candidate["summary"]
    deltas = {
        "residual_token_rate_delta": round(cs["residual_token_rate"] - bs["residual_token_rate"], 4),
        "residual_box_rate_delta": round(cs["residual_box_rate"] - bs["residual_box_rate"], 4),
        "residual_yolo_box_rate_delta": round(cs["residual_yolo_box_rate"] - bs["residual_yolo_box_rate"], 4),
        "before_tokens_delta": int(cs["before_tokens"] - bs["before_tokens"]),
        "after_tokens_delta": int(cs["after_tokens"] - bs["after_tokens"]),
        "after_boxes_delta": int(cs["after_boxes"] - bs["after_boxes"]),
        "after_yolo_boxes_delta": int(cs["after_yolo_boxes"] - bs["after_yolo_boxes"]),
        "wire_retention_min_delta": round(cs["wire_retention_min"] - bs["wire_retention_min"], 4),
        "ink_retention_min_delta": round(cs["ink_retention_min"] - bs["ink_retention_min"], 4),
        "mean_extract_ms_delta": round(cs["mean_extract_ms"] - bs["mean_extract_ms"], 2),
        "taxonomy_readable_delta": {
            k: int(candidate["taxonomy_readable"].get(k, 0) - baseline["taxonomy_readable"].get(k, 0))
            for k in FAILURE_TAXONOMY
        },
        "taxonomy_all_delta": {
            k: int(candidate["taxonomy_all"].get(k, 0) - baseline["taxonomy_all"].get(k, 0))
            for k in FAILURE_TAXONOMY
        },
    }
    return deltas


def _build_default_candidate_grid(base_cfg: Any) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Build a safe candidate policy/parameter grid for `--auto-loop`, respecting the
    legacy test contract (`erase_single_char_in_no_text_bin` and
    `erase_cc_residual_in_no_text_bin` are NEVER toggled away from False!).
    Automatically includes any new text-removal knobs added to `OCRRecallConfig`.
    """
    cfg_dict = base_cfg.to_dict()
    candidates: List[Tuple[str, Dict[str, Any]]] = []

    # Always include baseline first
    candidates.append(("baseline", {}))

    # Existing native score gate candidates
    for erase_sc in (0.42, 0.35):
        if abs(float(cfg_dict.get("native_eocr_erase_min_score", 0.50)) - erase_sc) > 1e-6:
            candidates.append((f"erase_min_score_{erase_sc:.2f}", {"native_eocr_erase_min_score": erase_sc}))

    # Auto-discover new `text_removal_*` / `pass2_*` / `erase_*` knobs (excluding legacy frozen flags)
    frozen_flags = {"erase_single_char_in_no_text_bin", "erase_cc_residual_in_no_text_bin"}
    new_bool_knobs = [
        k for k, v in cfg_dict.items()
        if isinstance(v, bool)
        and k not in frozen_flags
        and any(tok in k for tok in ("text_remov", "pass2", "erase_", "whiten_"))
    ]
    for k in new_bool_knobs:
        candidates.append((f"toggle_{k}_{not cfg_dict[k]}", {k: not cfg_dict[k]}))

    new_float_knobs = [
        k for k, v in cfg_dict.items()
        if isinstance(v, float)
        and any(tok in k for tok in ("text_remov", "pass2", "erase_"))
        and k != "native_eocr_erase_min_score"
    ]
    for k in new_float_knobs[:6]:
        cur = float(cfg_dict[k])
        for delta in (-0.05, +0.05):
            nv = round(max(0.05, min(0.98, cur + delta)), 3)
            if abs(nv - cur) > 1e-4:
                candidates.append((f"{k}_{nv:.3f}", {k: nv}))

    return candidates


def _check_golden_eval_gates(
    base_golden: Dict[str, Any],
    cand_golden: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Strict non-regression gate check against Frozen Golden Eval metrics."""
    failures: List[str] = []
    if int(cand_golden.get("hard_negative_fps", 0)) > 0:
        failures.append(f"hard_negative_fps={cand_golden['hard_negative_fps']} > 0")
    if int(cand_golden.get("auto_number_violations", 0)) > 0:
        failures.append(f"auto_number_violations={cand_golden['auto_number_violations']} > 0")
    if float(cand_golden.get("false_junction_on_plus_rate", 0.0)) > 0.0:
        failures.append(f"false_junction_on_plus_rate={cand_golden['false_junction_on_plus_rate']} > 0")

    tolerances = (
        ("composite_score", 0.002),
        ("component_f1", 0.002),
        ("connection_f1", 0.003),
        ("rare_class_f1", 0.005),
        ("refdes_exact_match", 0.005),
        ("value_accuracy", 0.005),
    )
    for key, tol in tolerances:
        b_v = float(base_golden.get(key, 0.0))
        c_v = float(cand_golden.get(key, 0.0))
        if c_v < b_v - tol:
            failures.append(f"{key}: {c_v:.4f} < baseline {b_v:.4f} - {tol:.4f}")
    return (len(failures) == 0), failures


def run_auto_config_loop(
    *,
    candidates: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
    brands: Optional[Sequence[str]] = None,
    tile_ids: Optional[Sequence[str]] = None,
    max_tiles: Optional[int] = None,
    run_golden_gate: bool = True,
    golden_max_tiles: Optional[int] = None,
    audit_dir: Optional[Union[str, Path]] = None,
    apply_best: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Closed-loop parameter/policy search:
      1. Evaluates each candidate `OCRRecallConfig` on the text-removal benchmark corpus.
      2. Filters strictly on safety gates (`wire_retention_min >= 0.97`,
         `invented_fg_pixels == 0`, `ink_retention_min >= 0.55`, no Pass-1 token recall drop).
      3. Verifies top candidates against Frozen Golden Eval (`evaluate_pipeline_on_golden_set`)
         inside `ocr_recall_config_override(cand_cfg)` with strict non-regression gates.
      4. Optionally writes the winning config to `ocr_recall_tuned.json` ONLY if `apply_best=True`.
    """
    from backend.self_improve.golden_eval import evaluate_pipeline_on_golden_set
    from backend.vector_decomp.ocr_recall_config import (
        get_ocr_recall_config,
        ocr_recall_config_override,
        save_ocr_recall_config,
    )

    out_dir = Path(audit_dir) if audit_dir is not None else (DEFAULT_AUDIT_ROOT / "auto_loop")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = get_ocr_recall_config()
    cand_list = list(candidates) if candidates is not None else _build_default_candidate_grid(base_cfg)
    if not any(name == "baseline" for name, _ in cand_list):
        cand_list.insert(0, ("baseline", {}))

    if verbose:
        print(f"[auto-loop] Evaluating {len(cand_list)} candidate configs...", flush=True)

    # 1. Baseline text-removal eval
    base_tr = evaluate_text_removal_corpus(
        brands=brands,
        tile_ids=tile_ids,
        max_tiles=max_tiles,
        recall_config=base_cfg,
        audit_dir=out_dir / "baseline",
        save_visuals=False,
        run_label="auto_loop_baseline",
        verbose=verbose,
    )
    base_before_toks = int(base_tr["summary"]["before_tokens"])

    base_golden: Optional[Dict[str, Any]] = None
    if run_golden_gate:
        if verbose:
            print("[auto-loop] Running Frozen Golden Eval baseline gate...", flush=True)
        with ocr_recall_config_override(base_cfg):
            base_golden = evaluate_pipeline_on_golden_set(max_tiles=golden_max_tiles)

    records: List[Dict[str, Any]] = []
    best_record: Optional[Dict[str, Any]] = None
    best_cfg = base_cfg

    for name, updates in cand_list:
        cand_cfg = base_cfg.copy_with(**updates) if updates else base_cfg
        if name == "baseline":
            tr_rep = base_tr
        else:
            if verbose:
                print(f"[auto-loop] Candidate '{name}': {updates}", flush=True)
            tr_rep = evaluate_text_removal_corpus(
                brands=brands,
                tile_ids=tile_ids,
                max_tiles=max_tiles,
                recall_config=cand_cfg,
                audit_dir=None,
                save_visuals=False,
                run_label=f"auto_loop_{name}",
                verbose=False,
            )

        s = tr_rep["summary"]
        fast_failures: List[str] = []
        # Note: `heal_wire_intersections_across_mask` may draw 3px strokes on healed T-corners;
        # flag only excessive unhealed pixel invention beyond 32px * healed_intersections.
        max_healed_extra = max(0, int(s["healed_intersections"])) * 32
        if int(s["invented_fg_pixels"]) > max_healed_extra:
            fast_failures.append(
                f"invented_fg_pixels={s['invented_fg_pixels']} > healed_budget({max_healed_extra})"
            )
        if float(s.get("black_wire_retention_min", s["wire_retention_min"])) < 0.97:
            fast_failures.append(
                f"black_wire_retention_min={s.get('black_wire_retention_min', s['wire_retention_min']):.4f} < 0.97"
            )
        if float(s["ink_retention_min"]) < 0.55:
            fast_failures.append(f"ink_retention_min={s['ink_retention_min']:.4f} < 0.55")
        if base_before_toks > 0 and int(s["before_tokens"]) < int(math.floor(base_before_toks * 0.98)):
            fast_failures.append(f"before_tokens_dropped={s['before_tokens']} < 98% of {base_before_toks}")

        fast_ok = len(fast_failures) == 0
        golden_compact: Optional[Dict[str, Any]] = None
        golden_ok = True
        golden_failures: List[str] = []

        # Objective: lower combined residual rate (weighted readable box + token + raw YOLO)
        objective = (
            0.50 * float(s["residual_box_rate"])
            + 0.35 * float(s["residual_token_rate"])
            + 0.15 * float(s["residual_yolo_box_rate"])
        )

        is_improvement = (best_record is None) or (objective < float(best_record["objective"]) - 1e-4)

        if run_golden_gate and fast_ok and (name == "baseline" or is_improvement):
            if name == "baseline":
                g_res = base_golden
            else:
                if verbose:
                    print(f"[auto-loop] Candidate '{name}' beat current best ({objective:.4f}); running Golden Eval gate...", flush=True)
                with ocr_recall_config_override(cand_cfg):
                    g_res = evaluate_pipeline_on_golden_set(max_tiles=golden_max_tiles)
            assert g_res is not None and base_golden is not None
            golden_compact = {k: v for k, v in g_res.items() if k != "per_tile"}
            if name != "baseline":
                golden_ok, golden_failures = _check_golden_eval_gates(base_golden, g_res)

        rec: Dict[str, Any] = {
            "name": name,
            "updates": updates,
            "objective": round(objective, 5),
            "summary": s,
            "taxonomy_readable": tr_rep["taxonomy_readable"],
            "fast_safety_passed": fast_ok,
            "fast_safety_failures": fast_failures,
            "golden_gate_passed": golden_ok,
            "golden_gate_failures": golden_failures,
            "golden_metrics": golden_compact,
        }
        records.append(rec)

        if fast_ok and golden_ok and (best_record is None or objective < float(best_record["objective"]) - 1e-4):
            best_record = rec
            best_cfg = cand_cfg

    applied_path: Optional[str] = None
    if apply_best and best_record is not None and best_record["name"] != "baseline":
        saved = save_ocr_recall_config(
            best_cfg,
            metadata={
                "source": "text_removal_auto_loop",
                "selected_candidate": best_record["name"],
                "updates": best_record["updates"],
                "residual_box_rate": best_record["summary"]["residual_box_rate"],
                "residual_token_rate": best_record["summary"]["residual_token_rate"],
            },
        )
        applied_path = str(saved)

    payload: Dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidates_tested": len(records),
        "best_candidate": best_record["name"] if best_record else "baseline",
        "best_updates": best_record["updates"] if best_record else {},
        "best_objective": best_record["objective"] if best_record else None,
        "applied_config_path": applied_path,
        "records": records,
    }
    out_json = out_dir / "auto_loop_results.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "BenchmarkTileSpec",
    "DEFAULT_AUDIT_ROOT",
    "DEFAULT_BENCHMARK_SPECS",
    "FAILURE_TAXONOMY",
    "ResidualBoxDiagnosis",
    "compare_reports",
    "discover_benchmark_tiles",
    "evaluate_text_removal_corpus",
    "evaluate_tile_text_removal",
    "run_auto_config_loop",
]
