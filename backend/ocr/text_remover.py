"""
Production Wire-Safe, Symbol-Safe Schematic Text Removal Engine.

Removes recognized OCR text glyphs cleanly from both binary (`no_text_binary` /
`symbol_no_text_binary`) and grayscale/color (`no_text_gray` / `no_text_bgr`)
canvases while strictly preserving:
  1. Solid orthogonal AND 45° diagonal wires, bus lines, T-junctions, and L-corners
     (via box-local external-extending wire-arm detection with cross-axis bus-leak
     suppression + `heal_wire_intersections_across_mask`).
  2. Circuit symbols: protected via fast coarse YOLOv11n-pose core-CC & IC-frame wall
     masks (`_build_coarse_yolo_symbol_protection`) plus electrolytic `+` polarity
     marks (`is_plus_cross_cc`) and topological 2-terminal bridge preservation.
  3. Faint gray and red-ink DC voltage labels (including red-ink voltage annotation
     frames on Toshiba/Yamaha color scans, strictly whitening red ink only while
     keeping black circuit wires 100% untouched).

Supports Pass-1 removal (`ocr_annotator.extract_ocr_tokens`), lightweight closed-loop
Pass-2 verify-and-clean (`layers.extract_text_layer`), and tile-local & preview text
masking (`large_sheet_pipeline.py`).

Zero `rapidocr` dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.color import chromatic_mask, non_neutral_ink_mask
from ..common.geometry import iou_cover_xywh, stroke_width
from ..common.scale import area as _sarea, param as _sp, px as _spx
from ..vision_model import detector as _vision_detector
from . import engine as _ocr_engine_mod
from .classify import classify_text_token
from .ocr_recall_config import OCRRecallConfig
from .preprocess import _is_red_ink_bbox
import logging

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TextRemovalBox:
    """Candidate detected text box submitted to the schematic text remover."""

    x0: int
    y0: int
    x1: int
    y1: int
    raw_text: str = ""
    score: float = 0.0
    det_conf: float = 0.0
    direction: str = "H"          # "H" | "V" | "V_DOWN"
    source: str = "yolo_text"     # "yolo_text" | "upscale" | "cc_residual" | "pass2_yolo"
    is_prose: bool = False
    is_red_ink: bool = False
    has_domain_token: bool = False
    domain_roles: Tuple[str, ...] = ()
    has_hinted_value: bool = False
    overlaps_pass1: bool = False

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def is_vertical(self) -> bool:
        return self.direction in ("V", "V_DOWN") or (self.height > int(round(self.width * 1.35)))

    @property
    def char_h(self) -> float:
        return float(max(6, self.width if self.is_vertical else self.height))


@dataclass
class TextRemovalResult:
    """Output masks and telemetry produced by `remove_text_from_schematic`."""

    no_text_binary: np.ndarray
    bin_erase_mask: np.ndarray
    gray_erase_mask: np.ndarray
    erased_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text / Symbol Gibberish & Polarity Patterns
# ---------------------------------------------------------------------------

_RE_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_RE_COIL_LOOP_GIBBERISH = re.compile(r"^(?:0[0Oo8Qq1Il]+|[0Oo8Qq]{2,}|[1Il][0Oo8Qq]{4,})$")
# Repeating zigzag / bus-wire OCR hallucinations (e.g. 'AAA', 'VVV', 'WWW', 'MMM', 'WAAAHAAA', 'AAHAAAHAA')
_RE_ZIGZAG_OR_WIRE_GIBBERISH = re.compile(
    r"^(?:[Aa]{2,}|[Vv]{2,}|[Ww]{2,}|[Mm]{2,}|[Nn]{3,}|[Zz]{3,}|[Hh]{3,}|[Il1]{4,}|[4]{4,})$"
)
# Signed voltage / rail labels where a leading '+' is genuinely part of the text ('+12V', '+B', '+ve', '+0.6')
_RE_SIGNED_PLUS_VOLTAGE = re.compile(
    r"^\+\s*(?:\d+(?:\.\d+)?\s*(?:m?[Vv])?|[BbVv][A-Za-z0-9]*|VCC|VDD|VEE|VE)$",
    re.IGNORECASE,
)
# Clean single-character schematic labels safe to erase when isolated and verified
_SAFE_SINGLE_DIGITS: Set[str] = set("0123456789")
_SAFE_SINGLE_LETTERS: Set[str] = {
    "A", "B", "C", "D", "E", "F", "G", "K", "M", "N", "P", "R", "S", "U", "V", "W", "X", "Y", "Z",
}
_AMBIGUOUS_SINGLE_CHARS: Set[str] = {"I", "L", "T", "O", "H", "1", "0"}
_RE_REPEAT_DASH_NOISE = re.compile(r"^[\-_=.|~:;]+$")


def has_ascii_alnum(s: str) -> bool:
    return bool(_RE_ASCII_ALNUM.search(s or ""))


def is_symbol_gibberish(raw_txt: str) -> bool:
    """
    Return True when `raw_txt` is a known false OCR reading on circuit symbols
    (coil loops like '0000'/'00', resistor zigzags like 'AAA'/'VVV'/'WWW'/'MMM',
    or bus-wire prose hallucinations like 'WAAAHAAA'/'AAHAAAHAA').

    NEVER rejects genuine decimal or fractional values like '0.0022', '0.001',
    '0.0047', '0.01', '100/25', or '4.7/35'.
    """
    s = (raw_txt or "").strip()
    if not s:
        return True
    if _RE_REPEAT_DASH_NOISE.fullmatch(s):
        return True
    compact = re.sub(r"[^A-Za-z0-9]", "", s)
    if not compact:
        return True

    # Never reject decimal or slash-rated electronic values (e.g. '0.0022', '0.001', '4.7/35')
    if ("." in s or "/" in s) and re.search(r"[1-9]", compact):
        return False

    if "." not in s and "/" not in s and len(compact) >= 2:
        if _RE_COIL_LOOP_GIBBERISH.fullmatch(compact):
            return True
    if _RE_ZIGZAG_OR_WIRE_GIBBERISH.fullmatch(compact):
        return True

    # Long repetitive zigzag / wire-bus hallucinations ('WAAAHAAA', 'AAHAAAHAA', 'WA0AAAAAA')
    if len(compact) >= 5:
        up = compact.upper()
        zigzag_chars = sum(1 for ch in up if ch in "AVWMHO0@")
        if zigzag_chars / float(len(up)) >= 0.80 and len(set(up)) <= 4:
            if not re.search(r"[1-9]", up):
                return True
        # Repeating single/dual-character non-numeric noise (never reject digit-bearing values!)
        if len(set(up)) <= 2 and not re.search(r"[1-9]", up):
            return True
    return False


# ---------------------------------------------------------------------------
# Fast Scale-Invariant Structural Protection Masks
# ---------------------------------------------------------------------------


def _score_plus_cross_patch(patch: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Score a compact binary CC patch `(ch, cw)` as a genuine `+` polarity cross.
    Returns `(confidence, rel_cx, rel_cy)` or `None` if it fails `+` cross geometry.
    """
    ch, cw = patch.shape[:2]
    if cw < 6 or ch < 6:
        return None
    aspect = float(cw) / float(max(1, ch))
    if not (0.62 <= aspect <= 1.62):
        return None

    area = int(np.count_nonzero(patch))
    fill = float(area) / float(max(1, cw * ch))
    # A real `+` cross fills ~22%..62% of its bounding box; solid dots/diamonds exceed 0.66
    if not (0.16 <= fill <= 0.65):
        return None

    row_sums = np.sum(patch, axis=1)
    col_sums = np.sum(patch, axis=0)
    r_lo = max(1, int(round(0.22 * ch)))
    r_hi = min(ch - 1, int(round(0.78 * ch)))
    c_lo = max(1, int(round(0.22 * cw)))
    c_hi = min(cw - 1, int(round(0.78 * cw)))
    if r_hi <= r_lo or c_hi <= c_lo:
        return None

    best_r = r_lo + int(np.argmax(row_sums[r_lo:r_hi]))
    best_c = c_lo + int(np.argmax(col_sums[c_lo:c_hi]))

    h_band = patch[max(0, best_r - 1) : min(ch, best_r + 2), :]
    v_band = patch[:, max(0, best_c - 1) : min(cw, best_c + 2)]
    h_span = float(np.count_nonzero(np.any(h_band, axis=0))) / float(cw)
    v_span = float(np.count_nonzero(np.any(v_band, axis=1))) / float(ch)
    if h_span < 0.78 or v_span < 0.78:
        return None

    if not np.any(patch[max(0, best_r - 1) : min(ch, best_r + 2), max(0, best_c - 1) : min(cw, best_c + 2)]):
        return None

    h_thick = int(np.count_nonzero(row_sums >= 0.55 * cw))
    v_thick = int(np.count_nonzero(col_sums >= 0.55 * ch))
    if h_thick > max(2, int(round(0.46 * ch))) or v_thick > max(2, int(round(0.46 * cw))):
        return None

    hr_half = max(1, (h_thick + 1) // 2)
    vc_half = max(1, (v_thick + 1) // 2)
    q_top_end = max(1, best_r - hr_half)
    q_bot_beg = min(ch - 1, best_r + hr_half + 1)
    q_lft_end = max(1, best_c - vc_half)
    q_rgt_beg = min(cw - 1, best_c + vc_half + 1)

    if q_top_end < 1 or q_bot_beg >= ch or q_lft_end < 1 or q_rgt_beg >= cw:
        return None

    q_tl = patch[:q_top_end, :q_lft_end]
    q_tr = patch[:q_top_end, q_rgt_beg:]
    q_bl = patch[q_bot_beg:, :q_lft_end]
    q_br = patch[q_bot_beg:, q_rgt_beg:]
    q_dens = [
        float(np.mean(q_tl)) if q_tl.size > 0 else 1.0,
        float(np.mean(q_tr)) if q_tr.size > 0 else 1.0,
        float(np.mean(q_bl)) if q_bl.size > 0 else 1.0,
        float(np.mean(q_br)) if q_br.size > 0 else 1.0,
    ]
    if max(q_dens) > 0.16 or float(np.mean(q_dens)) > 0.08:
        return None

    arm_up = int(np.count_nonzero(np.any(v_band[: max(1, best_r), :], axis=1)))
    arm_dn = int(np.count_nonzero(np.any(v_band[min(ch - 1, best_r + 1) :, :], axis=1)))
    arm_lt = int(np.count_nonzero(np.any(h_band[:, : max(1, best_c)], axis=0)))
    arm_rt = int(np.count_nonzero(np.any(h_band[:, min(cw - 1, best_c + 1) :], axis=0)))
    min_arm = max(2, int(round(0.20 * min(cw, ch))))
    if min(arm_up, arm_dn, arm_lt, arm_rt) < min_arm:
        return None

    sym_ratio = min(aspect, 1.0 / aspect)
    bar_score = 0.5 * (h_span + v_span)
    quad_clean = 1.0 - float(np.mean(q_dens)) / 0.16
    conf = 0.45 + 0.25 * bar_score + 0.16 * sym_ratio + 0.13 * quad_clean
    return min(0.99, round(conf, 3)), float(best_c), float(best_r)


def is_plus_cross_cc(patch_bool: np.ndarray) -> bool:
    """
    Return True if a compact binary CC patch `(ch, cw)` matches an electrolytic
    capacitor `+` polarity cross (both thin crisp `+` marks AND slightly bold
    vintage `+` marks such as Pioneer SX-780 `+C29`).
    """
    if patch_bool is None or patch_bool.size == 0:
        return False
    ch, cw = patch_bool.shape[:2]
    if cw < 6 or ch < 6 or cw > 38 or ch > 38:
        return False
    aspect = float(cw) / float(max(1, ch))
    if not (0.58 <= aspect <= 1.72):
        return False

    patch_01 = (patch_bool > 0).astype(np.uint8)
    scored = _score_plus_cross_patch(patch_01)
    if scored is not None and float(scored[0]) >= 0.65:
        return True

    # Explicit 4-white-corner-quadrant + 4-protruding-arm cross check (catches bold-bar '+'
    # marks like Pioneer SX-780 '+C29' where one bar is ~40% of box height!)
    area = int(np.count_nonzero(patch_01))
    fill = float(area) / float(max(1, cw * ch))
    if not (0.16 <= fill <= 0.68):
        return False

    row_sums = np.sum(patch_01, axis=1)
    col_sums = np.sum(patch_01, axis=0)
    r_lo, r_hi = max(1, int(round(0.20 * ch))), min(ch - 1, int(round(0.80 * ch)))
    c_lo, c_hi = max(1, int(round(0.20 * cw))), min(cw - 1, int(round(0.80 * cw)))
    if r_hi <= r_lo or c_hi <= c_lo:
        return False

    best_r = r_lo + int(np.argmax(row_sums[r_lo:r_hi]))
    best_c = c_lo + int(np.argmax(col_sums[c_lo:c_hi]))

    h_band = patch_01[max(0, best_r - 1) : min(ch, best_r + 2), :]
    v_band = patch_01[:, max(0, best_c - 1) : min(cw, best_c + 2)]
    h_span = float(np.count_nonzero(np.any(h_band, axis=0))) / float(cw)
    v_span = float(np.count_nonzero(np.any(v_band, axis=1))) / float(ch)
    if h_span < 0.78 or v_span < 0.78:
        return False

    # Contiguous central H bar rows and central V bar columns
    h_rows = np.nonzero(row_sums >= 0.55 * cw)[0]
    v_cols = np.nonzero(col_sums >= 0.55 * ch)[0]
    if h_rows.size == 0 or v_cols.size == 0:
        return False
    h_top, h_bot = int(h_rows[0]), int(h_rows[-1])
    v_lft, v_rgt = int(v_cols[0]), int(v_cols[-1])
    h_thick = h_bot - h_top + 1
    v_thick = v_rgt - v_lft + 1
    if h_thick > max(2, int(round(0.52 * ch))) or v_thick > max(2, int(round(0.52 * cw))):
        return False

    # All 4 arms must protrude clearly outside the opposite bar
    min_arm = max(2, int(round(0.18 * min(cw, ch))))
    if h_top < min_arm or (ch - 1 - h_bot) < min_arm or v_lft < min_arm or (cw - 1 - v_rgt) < min_arm:
        return False

    # All 4 corner quadrants strictly outside the two bars MUST be crisp white!
    q_tl = patch_01[:h_top, :v_lft]
    q_tr = patch_01[:h_top, v_rgt + 1 :]
    q_bl = patch_01[h_bot + 1 :, :v_lft]
    q_br = patch_01[h_bot + 1 :, v_rgt + 1 :]
    q_dens = [
        float(np.mean(q_tl)) if q_tl.size > 0 else 1.0,
        float(np.mean(q_tr)) if q_tr.size > 0 else 1.0,
        float(np.mean(q_bl)) if q_bl.size > 0 else 1.0,
        float(np.mean(q_br)) if q_br.size > 0 else 1.0,
    ]
    return max(q_dens) <= 0.14 and float(np.mean(q_dens)) <= 0.06


def _build_coarse_yolo_symbol_protection(
    gray: Optional[np.ndarray],
    bin_u8: np.ndarray,
    stroke_w: float,
    *,
    force_tiling: Optional[bool] = False,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Fast coarse YOLOv11n-pose symbol protection replacing morphological
    IEC/diode/coil/ground/bridge guards:
      - `sym_protect`: pixel ink mask for compact/filled/delicate symbols
        (`diode`, `zener`, `varres`, `varcap`, `ind`, `crystal`, `gnd`, `junction`, `ext_port`).
      - `frame_walls`: outer perimeter walls of `ic`/`opamp`/`opamp2` frames
        (keeps hollow interiors open for internal text while blocking cross-wall expansion).
      - `symbol_boxes`: all coarse non-IC symbol bboxes `(x0, y0, x1, y1)` used to reject
        non-domain / single-char OCR hallucinations sitting directly on top of any symbol
        WITHOUT freezing adjacent real RefDes/value labels beside `res`/`cap`/`npn`/`pnp`!
    """
    h, w = bin_u8.shape[:2]
    sym_protect = np.zeros((h, w), dtype=np.uint8)
    frame_walls = np.zeros((h, w), dtype=np.uint8)
    symbol_boxes: List[Tuple[int, int, int, int]] = []
    if gray is None or gray.shape[:2] != (h, w) or not np.any(bin_u8):
        return sym_protect, frame_walls, symbol_boxes

    det = _vision_detector.get_detector()
    if det is None or not det.is_available:
        return sym_protect, frame_walls, symbol_boxes
    vres = det.detect(
        gray,
        conf_threshold=0.32,
        force_tiling=force_tiling,
        auto_scale_tiling=False,
    )
    if vres is None:
        return sym_protect, frame_walls, symbol_boxes

    _round_types = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos", "voltage", "current"})
    _, cc_lbl = cv2.connectedComponents(bin_u8, connectivity=8)
    min_box_area = _sarea("text_rm_min_box_area")
    wall_w = max(4, min(10, int(round(stroke_w * 2.4))))
    for d in list(getattr(vres, "detections", None) or ()) + list(getattr(vres, "ext_ports", None) or ()):
        bx, by, bw, bh = [int(v) for v in d.bbox]
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + bw), min(h, by + bh)
        bw_c, bh_c = x1 - x0, y1 - y0
        if bw_c <= 2 or bh_c <= 2 or (bw_c * bh_c) < min_box_area:
            continue
        if d.comp_type in ("ic", "opamp", "opamp2"):
            sub_b = bin_u8[y0:y1, x0:x1]
            if d.comp_type == "ic" and bw_c > 24 and bh_c > 24:
                # Extract actual H/V frame walls in the outer 20% perimeter band (handles both
                # loose YOLO boxes and slight scan tilt without freezing exterior labels!).
                by_band = max(10, min(28, int(round(0.20 * bh_c))))
                bx_band = max(10, min(28, int(round(0.20 * bw_c))))
                hk = max(16, min(32, bw_c // 6))
                vk = max(16, min(32, bh_c // 5))
                h_op = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, np.ones((1, hk), dtype=np.uint8))
                v_op = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, np.ones((vk, 1), dtype=np.uint8))
                h_band = np.zeros_like(sub_b)
                h_band[:by_band, :] = h_op[:by_band, :]
                h_band[bh_c - by_band :, :] = h_op[bh_c - by_band :, :]
                v_band = np.zeros_like(sub_b)
                v_band[:, :bx_band] = v_op[:, :bx_band]
                v_band[:, bw_c - bx_band :] = v_op[:, bw_c - bx_band :]
                wall = np.zeros_like(sub_b)
                nh, hl, hs, _ = cv2.connectedComponentsWithStats(h_band, connectivity=8)
                min_hw = int(0.40 * bw_c)
                for cid in range(1, nh):
                    if int(hs[cid, cv2.CC_STAT_WIDTH]) >= min_hw:
                        wall[hl == cid] = 255
                nv, vl, vs, _ = cv2.connectedComponentsWithStats(v_band, connectivity=8)
                min_vh = int(0.40 * bh_c)
                for cid in range(1, nv):
                    if int(vs[cid, cv2.CC_STAT_HEIGHT]) >= min_vh:
                        wall[vl == cid] = 255
                wall = cv2.bitwise_and(cv2.dilate(wall, np.ones((3, 3), dtype=np.uint8)), sub_b)
                frame_walls[y0:y1, x0:x1] = cv2.bitwise_or(frame_walls[y0:y1, x0:x1], wall)
            else:
                ins = min(wall_w, max(1, min(bw_c, bh_c) // 4))
                ring = np.zeros((bh_c, bw_c), dtype=np.uint8)
                ring[:, :] = 255
                if bw_c > 2 * ins + 2 and bh_c > 2 * ins + 2:
                    ring[ins : bh_c - ins, ins : bw_c - ins] = 0
                frame_walls[y0:y1, x0:x1] = cv2.bitwise_or(
                    frame_walls[y0:y1, x0:x1], cv2.bitwise_and(ring, sub_b)
                )
            continue

        symbol_boxes.append((x0, y0, x1, y1))
        # Core-CC reconstruction: seed strictly from the inner 70% core of the coarse YOLO bbox,
        # then protect ONLY those symbol CCs across the full bbox (or inscribed ellipse for round
        # transistors). Preserves 100% of symbol rims/arrows without freezing adjacent floating text!
        ix = min(max(1, int(round(0.15 * bw_c))), max(1, bw_c // 3))
        iy = min(max(1, int(round(0.15 * bh_c))), max(1, bh_c // 3))
        sub_lbl = cc_lbl[y0:y1, x0:x1]
        core_lbl = sub_lbl[iy : max(iy + 1, bh_c - iy), ix : max(ix + 1, bw_c - ix)]
        core_ids = np.unique(core_lbl)
        core_ids = core_ids[core_ids > 0]
        if core_ids.size == 0:
            continue
        keep = np.isin(sub_lbl, core_ids)
        if d.comp_type in _round_types:
            ell = np.zeros((bh_c, bw_c), dtype=np.uint8)
            cv2.ellipse(
                ell,
                (bw_c // 2, bh_c // 2),
                (max(2, int(round(0.52 * bw_c))), max(2, int(round(0.52 * bh_c)))),
                0,
                0,
                360,
                255,
                -1,
            )
            keep = keep & (ell > 0)
        sym_protect[y0:y1, x0:x1][keep] = 255

    rad_pt = max(3, int(round(stroke_w * 1.6)))
    for pt in getattr(vres, "junctions", None) or ():
        px, py = int(round(float(pt.x))), int(round(float(pt.y)))
        cv2.circle(sym_protect, (px, py), rad_pt, 255, -1)
    sym_protect = cv2.bitwise_and(sym_protect, bin_u8)
    return sym_protect, frame_walls, symbol_boxes


def _box_heavily_overlaps_symbol(
    box: TextRemovalBox,
    symbol_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    is_domain_or_prose: bool = False,
) -> bool:
    """
    Return True if `box` is an OCR hallucination sitting directly on top of a
    coarse YOLO discrete symbol:
      - Non-domain / single-char boxes: box covered >= 48% by a symbol bbox.
      - Domain-like boxes (e.g. cap plates misread as '1p'): covers >= 75% of the
        symbol AND >= 50% of itself (never triggers on adjacent side labels!).
    """
    b_area = float(max(1, box.width * box.height))
    for sx0, sy0, sx1, sy1 in symbol_boxes:
        ix = min(box.x1, sx1) - max(box.x0, sx0)
        iy = min(box.y1, sy1) - max(box.y0, sy0)
        if ix <= 0 or iy <= 0:
            continue
        inter = float(ix * iy)
        cov_b = inter / b_area
        if not is_domain_or_prose:
            if cov_b >= 0.48:
                return True
        else:
            s_area = float(max(1, (sx1 - sx0) * (sy1 - sy0)))
            if cov_b >= 0.50 and (inter / s_area) >= 0.75:
                return True
    return False


# ---------------------------------------------------------------------------
# Box-Local External Wire Detection (H, V, and 45° Diagonal)
# ---------------------------------------------------------------------------


def _make_diag_kernel(k: int, anti: bool = False) -> np.ndarray:
    """Thin 45° or 135° diagonal morphological line kernel (thickness ~2px for anti-aliased scans)."""
    sz = max(9, int(k))
    kern = np.zeros((sz, sz), dtype=np.uint8)
    for i in range(sz):
        j = (sz - 1 - i) if anti else i
        kern[i, j] = 1
    return kern


def _build_local_external_wire_masks(
    sub_bin: np.ndarray,
    lbx0: int,
    lby0: int,
    lbx1: int,
    lby1: int,
    *,
    char_h: float,
    stroke_w: float,
    is_vertical: bool,
    min_wire_length: int,
    is_tiny_overview: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build box-local `(ext_h_wires, ext_v_wires, ext_diag_wires)` inside window
    `sub_bin` around local box `[lbx0..lbx1, lby0..lby1]`.

    Cross-axis bus-leak fix:
      When a horizontal text label sits directly above or below a thick horizontal bus
      wire (e.g. Yamaha `2SD438` / `2SC1815` / `TR803` / `D804` or Toshiba `RC4558P-L`),
      a vertical letter stem grazing the bus wire appears to protrude into the bus wire's
      thickness. Measuring each V-run's external protrusion STRICTLY OUTSIDE `ext_h`
      (and each H-run's external protrusion strictly outside `ext_v`) completely eliminates
      false bus-leak protection of letter stems while keeping 100% of real crossing wires!

    Also detects 45° / 135° diagonal lines extending well outside the text box (e.g.
    diode bridge arms, op-amp diagonal walls, varres/varcap arrows, transistor leads).
    """
    wh, ww = sub_bin.shape[:2]
    ext_h = np.zeros((wh, ww), dtype=np.uint8)
    ext_v = np.zeros((wh, ww), dtype=np.uint8)
    ext_d = np.zeros((wh, ww), dtype=np.uint8)

    # Scale morphological wire lengths down cleanly ONLY on ultra-low-res full-page overview
    # scans (`is_tiny_overview=True`, where resistors are ~12x5px and BJTs are ~18x18px!)
    # while keeping the proven 14px minimum on all standard/hi-res tiles & clean vintage GIFs.
    min_k_floor = 7 if is_tiny_overview else 14
    min_ext_floor = 3 if is_tiny_overview else 6
    k_local = max(min_k_floor, min(int(min_wire_length), int(round(max(float(min_k_floor), 0.72 * char_h)))))
    ext_min = max(min_ext_floor, int(round(max(2.2 * stroke_w, 0.25 * char_h))))
    span_protect_h = max(24 if is_tiny_overview else 44, int(round((1.95 if not is_vertical else 2.10) * char_h)))
    span_protect_v = max(24 if is_tiny_overview else 44, int(round((2.10 if not is_vertical else 1.95) * char_h)))

    h_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_local, 1)))
        if ww >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )
    v_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_local)))
        if wh >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )

    # Pass 1: Identify strong horizontal runs extending well past the box horizontally
    raw_h_ext = np.zeros((wh, ww), dtype=np.uint8)
    if np.any(h_open):
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats(h_open, connectivity=8)
        for cid in range(1, nh):
            hx = int(hst[cid, cv2.CC_STAT_LEFT])
            hw_c = int(hst[cid, cv2.CC_STAT_WIDTH])
            hx1 = hx + hw_c
            extends_out = (hx <= lbx0 - ext_min) or (hx1 >= lbx1 + ext_min)
            spans_both_edges = (
                (hx <= lbx0 + 1)
                and (hx1 >= lbx1 - 1)
                and (hw_c >= max(16, int(round(1.25 * char_h))))
            )
            if extends_out or spans_both_edges or hw_c >= span_protect_h:
                raw_h_ext[hlbl == cid] = 255

    # Pass 2: Identify strong vertical runs extending well past the box vertically
    raw_v_ext = np.zeros((wh, ww), dtype=np.uint8)
    if np.any(v_open):
        nv, vlbl, vst, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)
        for cid in range(1, nv):
            vy = int(vst[cid, cv2.CC_STAT_TOP])
            vh_c = int(vst[cid, cv2.CC_STAT_HEIGHT])
            vy1 = vy + vh_c
            extends_out = (vy <= lby0 - ext_min) or (vy1 >= lby1 + ext_min)
            spans_both_edges = (
                (vy <= lby0 + 1)
                and (vy1 >= lby1 - 1)
                and (vh_c >= max(16, int(round(1.25 * char_h))))
            )
            if extends_out or spans_both_edges or vh_c >= span_protect_v:
                raw_v_ext[vlbl == cid] = 255

    # Pass 3 (Cross-axis bus-leak suppression!):
    # Filter `h_open` requiring horizontal protrusion outside `[lbx0..lbx1]` NOT explained by `raw_v_ext`,
    # and filter `v_open` requiring vertical protrusion outside `[lby0..lby1]` NOT explained by `raw_h_ext`!
    if np.any(raw_h_ext):
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats(raw_h_ext, connectivity=8)
        for cid in range(1, nh):
            hx = int(hst[cid, cv2.CC_STAT_LEFT])
            hy = int(hst[cid, cv2.CC_STAT_TOP])
            hw_c = int(hst[cid, cv2.CC_STAT_WIDTH])
            hh_c = int(hst[cid, cv2.CC_STAT_HEIGHT])
            hx1 = hx + hw_c
            if hw_c >= span_protect_h:
                ext_h[hlbl == cid] = 255
                continue
            cm = hlbl[hy : hy + hh_c, hx : hx1] == cid
            non_v = cm & (raw_v_ext[hy : hy + hh_c, hx : hx1] == 0)
            cols_nv = np.nonzero(np.any(non_v, axis=0))[0]
            if cols_nv.size == 0:
                continue
            nv_x0 = hx + int(cols_nv[0])
            nv_x1 = hx + int(cols_nv[-1]) + 1
            real_ext_l = max(0, lbx0 - nv_x0)
            real_ext_r = max(0, nv_x1 - lbx1)
            spans_both = (nv_x0 <= lbx0 + 1) and (nv_x1 >= lbx1 - 1) and ((nv_x1 - nv_x0) >= max(16, int(round(1.25 * char_h))))
            if max(real_ext_l, real_ext_r) >= ext_min or spans_both:
                ext_h[hlbl == cid] = 255

    if np.any(raw_v_ext):
        nv, vlbl, vst, _ = cv2.connectedComponentsWithStats(raw_v_ext, connectivity=8)
        for cid in range(1, nv):
            vx = int(vst[cid, cv2.CC_STAT_LEFT])
            vy = int(vst[cid, cv2.CC_STAT_TOP])
            vw_c = int(vst[cid, cv2.CC_STAT_WIDTH])
            vh_c = int(vst[cid, cv2.CC_STAT_HEIGHT])
            vy1 = vy + vh_c
            if vh_c >= span_protect_v:
                ext_v[vlbl == cid] = 255
                continue
            cm = vlbl[vy : vy1, vx : vx + vw_c] == cid
            non_h = cm & (raw_h_ext[vy : vy1, vx : vx + vw_c] == 0)
            rows_nh = np.nonzero(np.any(non_h, axis=1))[0]
            if rows_nh.size == 0:
                continue
            nh_y0 = vy + int(rows_nh[0])
            nh_y1 = vy + int(rows_nh[-1]) + 1
            real_ext_t = max(0, lby0 - nh_y0)
            real_ext_b = max(0, nh_y1 - lby1)
            spans_both = (nh_y0 <= lby0 + 1) and (nh_y1 >= lby1 - 1) and ((nh_y1 - nh_y0) >= max(16, int(round(1.25 * char_h))))
            if max(real_ext_t, real_ext_b) >= ext_min or spans_both:
                ext_v[vlbl == cid] = 255

    # Pass 3b: Short inter-wire H/V connector protection (e.g. a 25-45px horizontal lead
    # running from a capacitor plate `ext_v` to a vertical bus wire `ext_v` right under a
    # tight label like `C73`, which terminates at both vertical wires instead of protruding
    # past the box!). A thin `h_open` bar bridging two DISTINCT `ext_v` components (or a
    # thin `v_open` bar bridging two DISTINCT `ext_h` components) is always a circuit wire.
    max_conn_thick = max(7, int(round(stroke_w * 2.5)))
    if np.any(h_open) and np.any(ext_v):
        nv_e, ev_lbl = cv2.connectedComponents(ext_v, connectivity=8)
        if nv_e >= 3:
            nh2, h2_lbl, h2_st, _ = cv2.connectedComponentsWithStats(h_open, connectivity=8)
            for cid in range(1, nh2):
                hx = int(h2_st[cid, cv2.CC_STAT_LEFT])
                hy = int(h2_st[cid, cv2.CC_STAT_TOP])
                hw_c = int(h2_st[cid, cv2.CC_STAT_WIDTH])
                hh_c = int(h2_st[cid, cv2.CC_STAT_HEIGHT])
                if hw_c < k_local or hh_c > max_conn_thick:
                    continue
                hx1 = hx + hw_c
                y0_p = max(0, hy - 2)
                y1_p = min(wh, hy + hh_c + 2)
                l_ids = {
                    int(v)
                    for v in np.unique(ev_lbl[y0_p:y1_p, max(0, hx - 3) : min(ww, hx + 4)])
                    if int(v) > 0
                }
                r_ids = {
                    int(v)
                    for v in np.unique(ev_lbl[y0_p:y1_p, max(0, hx1 - 4) : min(ww, hx1 + 3)])
                    if int(v) > 0
                }
                if l_ids and r_ids and (l_ids != r_ids or len(l_ids | r_ids) >= 2):
                    ext_h[h2_lbl == cid] = 255

    if np.any(v_open) and np.any(ext_h):
        nh_e, eh_lbl = cv2.connectedComponents(ext_h, connectivity=8)
        if nh_e >= 3:
            nv2, v2_lbl, v2_st, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)
            for cid in range(1, nv2):
                vx = int(v2_st[cid, cv2.CC_STAT_LEFT])
                vy = int(v2_st[cid, cv2.CC_STAT_TOP])
                vw_c = int(v2_st[cid, cv2.CC_STAT_WIDTH])
                vh_c = int(v2_st[cid, cv2.CC_STAT_HEIGHT])
                if vh_c < k_local or vw_c > max_conn_thick:
                    continue
                vy1 = vy + vh_c
                x0_p = max(0, vx - 2)
                x1_p = min(ww, vx + vw_c + 2)
                t_ids = {
                    int(v)
                    for v in np.unique(eh_lbl[max(0, vy - 3) : min(wh, vy + 4), x0_p:x1_p])
                    if int(v) > 0
                }
                b_ids = {
                    int(v)
                    for v in np.unique(eh_lbl[max(0, vy1 - 4) : min(wh, vy1 + 3), x0_p:x1_p])
                    if int(v) > 0
                }
                if t_ids and b_ids and (t_ids != b_ids or len(t_ids | b_ids) >= 2):
                    ext_v[v2_lbl == cid] = 255

    # Pass 4: 45° / 135° external diagonal wire protection (protects diode bridge arms,
    # op-amp diagonal walls, varres/varcap arrows, transistor slanted legs extending outside box!)
    min_diag_floor = 7 if is_tiny_overview else 11
    k_diag = max(min_diag_floor, min(25, int(round(max(float(min_diag_floor), 0.52 * char_h)))))
    if wh >= k_diag and ww >= k_diag:
        d_ext_req = max(4 if is_tiny_overview else 7, int(round(max(2.4 * stroke_w, 0.28 * char_h))))
        for anti in (False, True):
            dk = _make_diag_kernel(k_diag, anti=anti)
            d_open = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, dk)
            if not np.any(d_open):
                continue
            nd, dlbl, dst, _ = cv2.connectedComponentsWithStats(d_open, connectivity=8)
            for cid in range(1, nd):
                dx = int(dst[cid, cv2.CC_STAT_LEFT])
                dy = int(dst[cid, cv2.CC_STAT_TOP])
                dw_c = int(dst[cid, cv2.CC_STAT_WIDTH])
                dh_c = int(dst[cid, cv2.CC_STAT_HEIGHT])
                dx1, dy1 = dx + dw_c, dy + dh_c
                # Must extend clearly OUTSIDE the text box! (Glyph slashes '/' stay inside!)
                out_dist = max(lbx0 - dx, dx1 - lbx1, lby0 - dy, dy1 - lby1)
                if out_dist >= d_ext_req:
                    ext_d[dlbl == cid] = 255
        if np.any(ext_d):
            ext_d = cv2.bitwise_and(cv2.dilate(ext_d, np.ones((3, 3), dtype=np.uint8), iterations=1), sub_bin)

    return ext_h, ext_v, ext_d


# ---------------------------------------------------------------------------
# Erasure Eligibility Policy
# ---------------------------------------------------------------------------


def should_erase_box(
    box: TextRemovalBox,
    img_w: int,
    img_h: int,
    cfg: OCRRecallConfig,
    *,
    stroke_w: float = 2.0,
    is_pass2: bool = False,
    gray: Optional[np.ndarray] = None,
    med_char_h: float = 0.0,
) -> Tuple[bool, bool]:
    """
    Decide whether `box` is eligible for safe text removal.

    Returns `(eligible, is_single_char_mode)`.
    """
    bw, bh = box.width, box.height
    if bw <= 1 or bh <= 1:
        return False, False

    raw_s = (box.raw_text or "").strip()
    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_s)
    det_conf = float(box.det_conf)
    score = float(box.score)
    src = box.source

    # 1. `text_prose` boxes (headers, section titles, legends, notes)
    if box.is_prose:
        if not cfg.erase_prose_in_no_text_bin:
            return False, False
        if src == "upscale" and not cfg.text_remover_erase_upscale:
            return False, False
        # Guard against ultra-thin horizontal/vertical bus-wire prose hallucinations
        min_dim = min(bw, bh)
        max_dim = max(bw, bh)
        if min_dim <= max(9, int(round(stroke_w * 3.4))) and max_dim >= 8 * max(1, min_dim):
            return False, False
        if raw_s and is_symbol_gibberish(raw_s):
            return False, False
        # Guard against embedded dark/shaded photographic regions (e.g. ferrite coil photo on GIFs)
        if gray is not None:
            x0c = max(0, min(img_w - 1, box.x0))
            y0c = max(0, min(img_h - 1, box.y0))
            x1c = max(x0c + 1, min(img_w, box.x1))
            y1c = max(y0c + 1, min(img_h, box.y1))
            patch_g = gray[y0c:y1c, x0c:x1c]
            if patch_g.size >= 64:
                if (not raw_s or score < 0.55) and float(np.percentile(patch_g, 75)) < 180.0:
                    return False, False
                if bw * bh >= 4000 and not re.search(r"[A-Za-z]{3,}", raw_s):
                    img_paper = float(np.percentile(gray[::4, ::4], 90))
                    shaded_frac = float(np.mean((patch_g >= 60) & (patch_g <= max(180.0, img_paper - 8.0))))
                    if shaded_frac >= 0.42:
                        return False, False
        min_prose_conf = 0.34 if (is_pass2 and not box.overlaps_pass1) else 0.28
        if det_conf < min_prose_conf:
            return False, False
        if bw > img_w * 0.94 or bh > img_h * 0.38:
            return False, False
        return True, False

    # 2. Reject empty, non-ASCII, or coil/zigzag/wire-bus gibberish
    if not raw_s or not has_ascii_alnum(raw_s) or is_symbol_gibberish(raw_s):
        return False, False

    # 3. Source-specific gates
    if src == "upscale" and not cfg.text_remover_erase_upscale:
        return False, False

    # 4. Giant wide/tall non-prose banners (e.g. 'LED TORCH CIRCUIT', 'RC4558P', 'STK-46')
    is_vert = box.is_vertical and bw <= max(90, int(img_w * 0.14)) and bh <= int(img_h * 0.55)
    if bw > img_w * 0.34 or (bh > img_h * 0.15 and not is_vert):
        if src == "cc_residual":
            return False, False
        if bw > img_w * 0.94 or bh > img_h * 0.28:
            return False, False
        # Never let a giant short non-domain hallucination (e.g. Pass-2 'MH' 282x165px spanning
        # adjacent ceramic filters F2+F3!) wipe out circuit symbols!
        if (not box.has_domain_token) and (not box.is_red_ink):
            if len(stripped_alnum) <= 3 and (is_pass2 or min(bw, bh) >= 90):
                return False, False
            if is_pass2 and (det_conf < 0.45 or score < 0.72):
                return False, False
        if (box.has_domain_token and score >= 0.85 and det_conf >= 0.22) or (det_conf >= 0.28 and score >= 0.40):
            return True, False
        return False, False

    # 5. Single-character labels ('1'..'9', '0', 'B', 'E', 'C', 'G', 'D', 'S', etc.)
    if len(stripped_alnum) <= 1:
        if len(stripped_alnum) == 0 or "+" in raw_s or raw_s in ("-", "~", ".", ",", ":", ";"):
            return False, False
        if src == "cc_residual":
            return False, False
        allow_single = bool(cfg.erase_single_char_in_no_text_bin or cfg.text_remover_erase_safe_single_char)
        if not allow_single:
            return False, False

        ch_u = stripped_alnum.upper()
        if ch_u not in _SAFE_SINGLE_DIGITS and ch_u not in _SAFE_SINGLE_LETTERS and ch_u not in _AMBIGUOUS_SINGLE_CHARS:
            return False, False

        is_ambig = ch_u in _AMBIGUOUS_SINGLE_CHARS
        if is_pass2 and not box.overlaps_pass1:
            req_det = 0.50 if is_ambig else (0.32 if score >= 0.92 else 0.42)
            req_sc = 0.90 if is_ambig else 0.84
        elif is_pass2 and box.overlaps_pass1:
            req_det = 0.24
            req_sc = 0.62 if is_ambig else 0.55
        else:
            req_det = 0.32 if is_ambig else 0.26
            req_sc = max(float(cfg.text_remover_single_char_min_score), 0.78 if is_ambig else 0.72)

        if det_conf >= req_det and score >= req_sc:
            return True, True
        return False, False

    # 6. `cc_residual` multi-character boxes:
    #    ONLY erase high-confidence verified domain refdes / part_number / unit-hinted value
    if src == "cc_residual":
        allow_cc = bool(cfg.erase_cc_residual_in_no_text_bin or cfg.text_remover_erase_safe_cc_residual)
        if not allow_cc:
            return False, False
        if re.fullmatch(r"(\d)\1+", stripped_alnum):
            return False, False
        strong_role = any(r in ("refdes", "part_number", "multi_refdes") for r in box.domain_roles) or box.has_hinted_value
        if strong_role and score >= 0.88:
            return True, False
        return False, False

    # 7. Pass-2 multi-character boxes
    if is_pass2:
        # Guard against oversized non-domain Pass-2 symbol hallucinations (char_h >> median text height)
        if (
            (not box.has_domain_token)
            and (not box.is_red_ink)
            and med_char_h >= 12.0
            and box.char_h > 2.4 * med_char_h
            and len(stripped_alnum) <= 3
        ):
            return False, False
        if box.overlaps_pass1:
            if det_conf >= 0.22 and (box.has_domain_token or box.is_red_ink or score >= 0.40):
                return True, False
            return False, False
        if box.has_domain_token and det_conf >= 0.32 and score >= 0.60:
            return True, False
        if box.is_red_ink and det_conf >= 0.28 and score >= 0.52:
            return True, False
        if det_conf >= 0.38 and score >= 0.66:
            return True, False
        return False, False

    # 8. Standard Pass-1 native `yolo_text` & `upscale` multi-character boxes
    min_det = float(cfg.text_remover_min_det_conf)
    if box.has_domain_token or box.is_red_ink:
        # Allow high-confidence recognized domain tokens (e.g. 'RC4558P-1' det=0.29 rec=0.99) down to 0.18
        req_d = 0.18 if score >= 0.82 else max(0.18, min_det - 0.02)
        if det_conf >= req_d and score >= float(cfg.native_eocr_min_score):
            return True, False
        return False, False

    other_min_sc = float(cfg.text_remover_other_min_score)
    if (det_conf >= max(0.26, min_det + 0.04) and score >= other_min_sc) or (
        det_conf >= min_det and score >= max(0.60, other_min_sc + 0.18)
    ):
        return True, False
    return False, False


# ---------------------------------------------------------------------------
# Core Box-Local Surgical Text Eraser
# ---------------------------------------------------------------------------


def _compute_local_red_ink_mask(
    sub_bgr: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return boolean mask of saturated red-ink pixels (never black circuit wires!)."""
    if sub_bgr is None or sub_bgr.ndim != 3 or sub_bgr.shape[2] < 3 or sub_bgr.size == 0:
        return None
    if np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
        return None
    # R - max(G, B) >= 30 & R >= 100
    return chromatic_mask(sub_bgr, "red_ink_text")


def _erase_single_box(
    box: TextRemovalBox,
    *,
    is_single_char: bool,
    binary: np.ndarray,
    no_text_bin: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
    gray_erase_mask: np.ndarray,
    yolo_symbols: np.ndarray,
    frame_walls: np.ndarray,
    extra_protect: Optional[np.ndarray],
    stroke_w: float,
    min_wire_length: int,
    enable_narrow_neck_cut: bool,
    enable_gray_red_whitening: bool,
    is_tiny_overview: bool = False,
    is_pass2: bool = False,
) -> Tuple[int, int]:
    """
    Surgically erase text glyph pixels belonging to `box` from `no_text_bin` (and
    record faint-gray / red-ink pixels in `gray_erase_mask`), while strictly
    protecting external-extending H/V/45° wires, IEC walls, filled symbols,
    `+` polarity marks, and coaxial wire-bridging circuit symbols.
    """
    h, w = binary.shape[:2]
    bx0 = max(0, min(w - 1, int(box.x0)))
    by0 = max(0, min(h - 1, int(box.y0)))
    bx1 = max(bx0 + 1, min(w, int(box.x1)))
    by1 = max(by0 + 1, min(h, int(box.y1)))
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 1 or bh <= 1:
        return 0, 0

    char_h = box.char_h
    is_vert = box.is_vertical
    raw_s = (box.raw_text or "").strip()
    allow_leading_plus_erase = (
        (not is_single_char)
        and (not box.is_prose)
        and bool(_RE_SIGNED_PLUS_VOLTAGE.fullmatch(raw_s))
    )
    allow_infix_plus_erase = (
        (not is_single_char)
        and bool(re.search(r"[A-Za-z0-9]\s*\+\s*[A-Za-z0-9]", raw_s))
    )

    pad_w = max(28, min(96, int(round(max(1.6 * char_h, min_wire_length * 1.2)))))
    wx0 = max(0, bx0 - pad_w)
    wy0 = max(0, by0 - pad_w)
    wx1 = min(w, bx1 + pad_w)
    wy1 = min(h, by1 + pad_w)

    sub_bin = binary[wy0:wy1, wx0:wx1]
    sub_out = no_text_bin[wy0:wy1, wx0:wx1]
    sub_bgr = (
        bgr[wy0:wy1, wx0:wx1]
        if (bgr is not None and isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
        else None
    )

    lbx0, lby0 = bx0 - wx0, by0 - wy0
    lbx1, lby1 = bx1 - wx0, by1 - wy0
    wh, ww = sub_bin.shape[:2]

    # On color scans, compute local red-ink / red-highlighter mask:
    #   1. For confirmed red-ink DC voltages (e.g. Toshiba red boxes, Yamaha red numbers),
    #      wire protection is computed strictly from NON-RED (black circuit) pixels so red
    #      voltage borders & red digits touching black wires lift cleanly with 0px black loss.
    #   2. Even for BLACK labels sitting flush against Yamaha's thick red-highlighted bus
    #      wires (e.g. '2SD438', 'D804', 'TR803', '2SC1815', 'R812'), excluding bright red/pink
    #      highlighter halo pixels from wire detection keeps `ext_h`/`ext_v` tight to the true
    #      black wire core instead of swallowing the adjacent black letters!
    local_red_mask = _compute_local_red_ink_mask(sub_bgr)
    if local_red_mask is not None and np.any(local_red_mask):
        wire_src_bin = np.where((sub_bin > 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
    else:
        wire_src_bin = sub_bin

    ext_h, ext_v, ext_d = _build_local_external_wire_masks(
        wire_src_bin,
        lbx0,
        lby0,
        lbx1,
        lby1,
        char_h=char_h,
        stroke_w=stroke_w,
        is_vertical=is_vert,
        min_wire_length=min_wire_length,
        is_tiny_overview=is_tiny_overview,
    )
    ext_wires = cv2.bitwise_or(cv2.bitwise_or(ext_h, ext_v), ext_d)

    local_sym = yolo_symbols[wy0:wy1, wx0:wx1]
    local_frame = frame_walls[wy0:wy1, wx0:wx1]
    local_protect = cv2.bitwise_or(cv2.bitwise_or(ext_wires, local_sym), local_frame)
    if extra_protect is not None:
        local_protect = cv2.bitwise_or(local_protect, extra_protect[wy0:wy1, wx0:wx1])

    touches_frame = bool(np.any(local_frame[lby0:lby1, lbx0:lbx1] > 0))
    if touches_frame or is_single_char or is_tiny_overview:
        tol_x = 0
        tol_y = 0
    elif box.is_red_ink and local_red_mask is not None:
        # Encompass Toshiba/Yamaha red voltage box frame edges cleanly (incl. vertical `[ ]` sides!)
        tol_x = max(8, min(22, int(round(0.32 * char_h))))
        tol_y = max(4, min(10, int(round(0.15 * char_h))))
    else:
        tol_x = 2 if char_h >= 22.0 else 1
        tol_y = tol_x

    pbx0 = max(0, lbx0 - tol_x)
    pby0 = max(0, lby0 - tol_y)
    pbx1 = min(ww, lbx1 + tol_x)
    pby1 = min(wh, lby1 + tol_y)

    # Build CC candidates from `sub_out` (current remaining foreground) while keeping ALL wire/wall/
    # symbol protection masks strictly from untouched `sub_bin`: once an adjacent stacked label
    # (e.g. `Q16` touching `2SA816` by 1-2px) is cleanly erased, the neighboring label detaches into
    # clean standalone letters with `frac_pad ~ 1.0` instead of staying stuck to already-erased pixels!
    if (not box.is_red_ink) and local_red_mask is not None and np.any(local_red_mask):
        cc_src = np.where((sub_out > 0) & (local_protect == 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
        if not np.any(cc_src[pby0:pby1, pbx0:pbx1]):
            cc_src = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))
    else:
        cc_src = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))
    unprot = cc_src

    k3 = np.ones((3, 3), dtype=np.uint8)
    ext_h_dil = cv2.dilate(ext_h, k3, iterations=1) > 0 if np.any(ext_h) else np.zeros((wh, ww), dtype=np.bool_)
    ext_v_dil = cv2.dilate(ext_v, k3, iterations=1) > 0 if np.any(ext_v) else np.zeros((wh, ww), dtype=np.bool_)
    frame_dil = cv2.dilate(local_frame, k3, iterations=1) > 0 if np.any(local_frame) else np.zeros((wh, ww), dtype=np.bool_)

    erased_bin_px = 0
    if np.any(unprot[pby0:pby1, pbx0:pbx1] > 0):
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(unprot, connectivity=8)
        roi_lbl = cc_lbl[pby0:pby1, pbx0:pbx1]
        uniq_ids = np.unique(roi_lbl)

        alnum_u = re.sub(r"[^A-Za-z0-9]", "", raw_s).upper()
        single_ch = alnum_u if len(alnum_u) == 1 else ""
        max_prose_glyph_dim = max(44, int(round(min(bw, bh) * 1.35)))
        max_leak_px = max(4, int(round(0.24 * char_h)))

        box_mask_local = np.zeros((wh, ww), dtype=np.bool_)
        box_mask_local[pby0:pby1, pbx0:pbx1] = True
        # Tighter core box mask for black pixels when `tol_x` was expanded for red voltage frames
        core_mask_local = np.zeros((wh, ww), dtype=np.bool_)
        core_mask_local[lby0:lby1, lbx0:lbx1] = True

        for cid_np in uniq_ids:
            cid = int(cid_np)
            if cid == 0:
                continue
            cc_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if cc_area <= 0:
                continue
            cx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
            cy = int(cc_stats[cid, cv2.CC_STAT_TOP])
            cw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            cx1, cy1 = cx + cw, cy + ch

            in_pad_mask = roi_lbl == cid
            in_pad_area = int(np.count_nonzero(in_pad_mask))
            if in_pad_area <= 0:
                continue
            frac_pad = float(in_pad_area) / float(cc_area)
            cc_patch = cc_lbl[cy:cy1, cx:cx1] == cid

            # --- GUARD 1: Electrolytic capacitor '+' polarity cross ---
            if is_plus_cross_cc(cc_patch):
                is_text_plus = False
                if allow_leading_plus_erase:
                    if not is_vert:
                        is_text_plus = cx <= lbx0 + max(6, int(round(0.35 * char_h)))
                    else:
                        is_text_plus = (cy <= lby0 + max(6, int(round(0.35 * char_h)))) or (
                            cy1 >= lby1 - max(6, int(round(0.35 * char_h)))
                        )
                if (not is_text_plus) and allow_infix_plus_erase:
                    if not is_vert and bw >= 24:
                        is_text_plus = (cx >= lbx0 + int(0.15 * bw)) and (cx1 <= lbx1 - int(0.15 * bw))
                    elif is_vert and bh >= 24:
                        is_text_plus = (cy >= lby0 + int(0.15 * bh)) and (cy1 <= lby1 - int(0.15 * bh))
                if not is_text_plus:
                    continue

            touches_h = bool(np.any(cc_patch & ext_h_dil[cy:cy1, cx:cx1]))
            touches_v = bool(np.any(cc_patch & ext_v_dil[cy:cy1, cx:cx1]))

            # --- GUARD 1b2: Non-domain short Pass-2 hallucination attached to circuit wires ---
            if (
                is_pass2
                and (not box.overlaps_pass1)
                and (not box.has_domain_token)
                and (not box.is_red_ink)
                and len(alnum_u) <= 2
                and (touches_h or touches_v)
            ):
                continue

            # --- Special Red-Ink-Only Erasure inside confirmed red voltage boxes/numbers ---
            if box.is_red_ink and local_red_mask is not None:
                in_red = in_pad_mask & local_red_mask[pby0:pby1, pbx0:pbx1]
                in_red_px = int(np.count_nonzero(in_red))
                if in_red_px >= 6 and (float(in_red_px) / float(in_pad_area)) >= 0.45:
                    safe_red = in_red & (local_protect[pby0:pby1, pbx0:pbx1] == 0)
                    if np.any(safe_red):
                        prev_nz = int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_red] > 0))
                        sub_out[pby0:pby1, pbx0:pbx1][safe_red] = 0
                        erased_bin_px += prev_nz
                    continue

            # --- GUARD 1d: Ultra-low-res dense full-page overview protection ---
            if is_tiny_overview:
                if (touches_h or touches_v) and (
                    char_h < _spx("text_rm_small_char_h") or is_single_char or (not box.has_domain_token) or frac_pad < 0.90
                ):
                    continue
                if char_h < 12.0 and frac_pad < 0.92:
                    continue

            # --- GUARD 3: Single-character extra structural guards ---
            if is_single_char:
                if frac_pad < 0.84:
                    continue
                if cw > max(56, int(round(char_h * 1.6))) or ch > max(56, int(round(char_h * 1.6))):
                    continue
                if touches_h and touches_v:
                    continue
                if single_ch in _AMBIGUOUS_SINGLE_CHARS:
                    is_safe_pin_digit = (
                        single_ch in ("0", "1")
                        and box.det_conf >= 0.38
                        and box.score >= 0.88
                        and (single_ch != "1" or (not touches_v) or cw > int(round(stroke_w * 2.2)))
                        and (single_ch != "0" or (not touches_h and not touches_v))
                    )
                    if (touches_h or touches_v) and not is_safe_pin_digit:
                        continue

            touches_interior_win_edge = (
                (cx <= 0 and wx0 > 0)
                or (cy <= 0 and wy0 > 0)
                or (cx1 >= ww and wx1 < w)
                or (cy1 >= wh and wy1 < h)
            )

            # --- GUARD 4: Prose box safety ---
            if box.is_prose:
                if touches_interior_win_edge:
                    continue
                if (cw >= int(0.82 * bw) and ch <= max(6, int(round(stroke_w * 2.5)))) or (
                    ch >= int(0.82 * bh) and cw <= max(6, int(round(stroke_w * 2.5)))
                ):
                    continue
                if min(cw, ch) > max_prose_glyph_dim and frac_pad < 0.90:
                    continue

            # --- CASE A: Cleanly contained glyph CC ---
            leak_l = max(0, pbx0 - cx)
            leak_r = max(0, cx1 - pbx1)
            leak_t = max(0, pby0 - cy)
            leak_b = max(0, cy1 - pby1)
            max_leak = max(leak_l, leak_r, leak_t, leak_b)

            if (
                frac_pad >= 0.72
                or (
                    (not is_single_char)
                    and (not touches_interior_win_edge)
                    and frac_pad >= 0.58
                    and max_leak <= max_leak_px
                    and cc_area <= max(480, int(round(char_h * char_h * 1.4)))
                )
            ):
                if max_leak <= max(3, int(round(0.18 * char_h))) and (not touches_frame):
                    prev_nz = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][cc_patch] > 0))
                    sub_out[cy:cy1, cx:cx1][cc_patch] = 0
                    erased_bin_px += prev_nz
                else:
                    safe_m = (in_pad_mask & (~frame_dil[pby0:pby1, pbx0:pbx1])) if touches_frame else in_pad_mask
                    if np.any(safe_m):
                        prev_nz = int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_m] > 0))
                        sub_out[pby0:pby1, pbx0:pbx1][safe_m] = 0
                        erased_bin_px += prev_nz
                continue

            # --- CASE B: Narrow-Neck Boundary Severing ---
            if (
                enable_narrow_neck_cut
                and (not is_tiny_overview)
                and (not is_single_char)
                and (not touches_frame)
                and (box.has_domain_token or box.is_red_ink or (box.det_conf >= 0.36 and box.score >= 0.58))
                and 0.08 <= frac_pad < 0.72
                and in_pad_area >= max(16, int(round(stroke_w * stroke_w * 2.5)))
            ):
                active_bmask = core_mask_local if (box.is_red_ink and tol_x > 2) else box_mask_local
                c_in_patch = cc_patch & active_bmask[cy:cy1, cx:cx1]
                c_out_patch = cc_patch & (~active_bmask[cy:cy1, cx:cx1])
                if not np.any(c_in_patch) or not np.any(c_out_patch):
                    continue
                c_in_area = int(np.count_nonzero(c_in_patch))
                if c_in_area < max(16, int(round(stroke_w * stroke_w * 2.5))):
                    continue
                c_out_dil = cv2.dilate(c_out_patch.astype(np.uint8), k3, iterations=1) > 0
                contact_px = int(np.count_nonzero(c_in_patch & c_out_dil))
                max_neck_px = max(int(_spx("text_rm_neck_floor")), int(round(stroke_w * _sp("text_rm_neck_k"))))

                in_ys, in_xs = np.nonzero(c_in_patch)
                in_w = int(in_xs.max() - in_xs.min() + 1)
                in_h = int(in_ys.max() - in_ys.min() + 1)
                in_cross_span = float(in_w if is_vert else in_h)
                in_min_span = float(min(in_w, in_h))

                if (
                    contact_px <= max_neck_px
                    and float(contact_px) / float(max(1, c_in_area)) <= 0.18
                    and in_cross_span >= max(6.0, 0.42 * char_h)
                    and in_min_span >= max(4.0, 1.4 * stroke_w)
                ):
                    in_y0_r, in_y1_r = int(in_ys.min()), int(in_ys.max()) + 1
                    in_x0_r, in_x1_r = int(in_xs.min()), int(in_xs.max()) + 1
                    sub_in_crop = c_in_patch[in_y0_r:in_y1_r, in_x0_r:in_x1_r]
                    # Topological 2-terminal bridge invariant: never sever a CC whose removal
                    # splits the exterior circuit into >= 2 substantial disconnected leads.
                    c_in_dil = cv2.dilate(c_in_patch.astype(np.uint8), k3, iterations=1) > 0
                    _, out_lbl, out_st, _ = cv2.connectedComponentsWithStats(
                        c_out_patch.astype(np.uint8) * 255, connectivity=8
                    )
                    min_lead_area = max(10, int(round(stroke_w * 4.0)))
                    touched_sig_leads = [
                        int(oid)
                        for oid in np.unique(out_lbl[c_in_dil])
                        if int(oid) > 0 and int(out_st[int(oid), cv2.CC_STAT_AREA]) >= min_lead_area
                    ]
                    if len(touched_sig_leads) < 2 and (not is_plus_cross_cc(sub_in_crop)):
                        safe_in = c_in_patch & (~c_out_dil)
                        if np.any(safe_in):
                            prev_nz = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][safe_in] > 0))
                            sub_out[cy:cy1, cx:cx1][safe_in] = 0
                            erased_bin_px += prev_nz

    # --- Faint Gray & Red-Ink Whitening Mask ---
    erased_gray_px = 0
    if enable_gray_red_whitening and gray is not None and gray.shape[:2] == (h, w):
        sub_gray = gray[wy0:wy1, wx0:wx1]
        bright = sub_gray[sub_bin == 0]
        paper_local = float(np.percentile(bright, 85)) if bright.size >= 32 else 248.0
        paper_local = max(210.0, min(255.0, paper_local))

        faint_thr = min(232.0, paper_local - 16.0)
        vis_ink = sub_gray < faint_thr

        if sub_bgr is not None and not np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
            colored_ink = non_neutral_ink_mask(sub_bgr, "loose") & (
                sub_bgr.min(axis=2) < int(round(paper_local - 16.0))
            )
            vis_ink = vis_ink | colored_ink

        surv_local = sub_out > 0
        surv_local_dil = cv2.dilate(surv_local.astype(np.uint8) * 255, k3, iterations=1) > 0
        prot_dil = cv2.dilate(local_protect, k3, iterations=1) > 0
        cand_gray = vis_ink & (~surv_local_dil) & (~prot_dil)

        if np.any(cand_gray[pby0:pby1, pbx0:pbx1]):
            ng, glbl, gst, _ = cv2.connectedComponentsWithStats(cand_gray.astype(np.uint8) * 255, connectivity=8)
            g_roi = glbl[pby0:pby1, pbx0:pbx1]
            sub_g_erase = gray_erase_mask[wy0:wy1, wx0:wx1]
            for gid_np in np.unique(g_roi):
                gid = int(gid_np)
                if gid == 0:
                    continue
                g_area = int(gst[gid, cv2.CC_STAT_AREA])
                if g_area <= 0:
                    continue
                in_g = g_roi == gid
                in_g_area = int(np.count_nonzero(in_g))
                if in_g_area / float(g_area) >= 0.72:
                    sub_g_erase[pby0:pby1, pbx0:pbx1][in_g] = 255
                    erased_gray_px += in_g_area
                elif box.is_red_ink and local_red_mask is not None:
                    # Red voltage box faint halos inside `[pby0:pby1, pbx0:pbx1]`
                    in_g_red = in_g & local_red_mask[pby0:pby1, pbx0:pbx1]
                    if np.any(in_g_red):
                        sub_g_erase[pby0:pby1, pbx0:pbx1][in_g_red] = 255
                        erased_gray_px += int(np.count_nonzero(in_g_red))

    return erased_bin_px, erased_gray_px


# ---------------------------------------------------------------------------
# Public Entry Point 1: Schematic Text Removal (Pass 1 & Pass 2)
# ---------------------------------------------------------------------------


def remove_text_from_schematic(
    binary: np.ndarray,
    boxes: Sequence[TextRemovalBox],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    min_wire_length: int = 24,
    stroke_w: Optional[float] = None,
    cfg: Optional[OCRRecallConfig] = None,
    extra_protect_mask: Optional[np.ndarray] = None,
    is_pass2: bool = False,
    med_char_h_hint: Optional[float] = None,
) -> TextRemovalResult:
    """
    Erase approved text boxes from `binary` (producing `no_text_binary` with STRICTLY
    ZERO invented foreground pixels) and compute `gray_erase_mask` for faint-gray /
    red-ink pixels strictly inside erased text boxes.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    no_text_bin = bin_u8.copy()
    gray_erase_mask = np.zeros((h, w), dtype=np.uint8)

    if not boxes or not np.any(bin_u8):
        return TextRemovalResult(
            no_text_binary=no_text_bin,
            bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
            gray_erase_mask=gray_erase_mask,
            erased_boxes=[],
            stats={
                "boxes_in": len(boxes),
                "boxes_eligible": 0,
                "boxes_erased": 0,
                "bin_pixels_erased": 0,
                "gray_extra_pixels": 0,
            },
        )

    eff_cfg = cfg if cfg is not None else OCRRecallConfig()
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else stroke_width(bin_u8)

    char_hs = [
        b.char_h
        for b in boxes
        if (not b.is_prose) and 6.0 <= b.char_h <= 120.0
    ]
    if med_char_h_hint is not None and med_char_h_hint >= 6.0:
        med_char_h = float(med_char_h_hint)
    else:
        med_char_h = float(np.median(char_hs)) if char_hs else max(16.0, sw * 8.0)

    # Ultra-low-res full-page overview scans (e.g. pioneer_sx550_overview.jpg where an entire
    # receiver fits in 1024x644: med_char_h ~ 11px, 800+ boxes, resistors ~ 12x5px, BJTs ~ 18x18px).
    # Restrict erasure strictly to high-confidence native multi-char domain tokens so tiny
    # 12px resistors and 18px transistor circles are never clipped by dense upscale/other boxes!
    is_tiny_overview = (med_char_h < _spx("text_rm_tiny_overview_char_h")) and (len(boxes) >= 120)
    small_char_h = _spx("text_rm_small_char_h")

    eligible_pairs: List[Tuple[TextRemovalBox, bool]] = []
    for box in boxes:
        ok, is_single = should_erase_box(
            box, w, h, eff_cfg, stroke_w=sw, is_pass2=is_pass2, gray=gray, med_char_h=med_char_h
        )
        if not ok:
            continue
        if is_tiny_overview:
            if (
                is_single
                or box.char_h < small_char_h
                or box.source == "upscale"
                or (not box.has_domain_token and not box.is_prose)
                or box.det_conf < 0.32
                or box.score < 0.72
            ):
                continue
        eligible_pairs.append((box, is_single))

    if not eligible_pairs:
        return TextRemovalResult(
            no_text_binary=no_text_bin,
            bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
            gray_erase_mask=gray_erase_mask,
            erased_boxes=[],
            stats={
                "boxes_in": len(boxes),
                "boxes_eligible": 0,
                "boxes_erased": 0,
                "bin_pixels_erased": 0,
                "gray_extra_pixels": 0,
            },
        )

    yolo_symbols, frame_walls, symbol_boxes = _build_coarse_yolo_symbol_protection(gray, bin_u8, sw)

    # Process eligible boxes in top-to-bottom reading order so when stacked labels touch by 1-2px
    # (e.g. `Q16` above `2SA816`), erasing the upper label detaches the lower label cleanly!
    eligible_pairs.sort(key=lambda pair: (pair[0].y0, pair[0].x0))

    erased_boxes: List[Tuple[int, int, int, int]] = []
    total_bin_erased = 0
    total_gray_extra = 0

    for box, is_single in eligible_pairs:
        if (
            symbol_boxes
            and (not box.is_red_ink)
            and _box_heavily_overlaps_symbol(
                box,
                symbol_boxes,
                is_domain_or_prose=(not is_single) and (box.has_domain_token or box.is_prose),
            )
        ):
            continue
        eb, eg = _erase_single_box(
            box,
            is_single_char=is_single,
            binary=bin_u8,
            no_text_bin=no_text_bin,
            gray=gray,
            bgr=bgr,
            gray_erase_mask=gray_erase_mask,
            yolo_symbols=yolo_symbols,
            frame_walls=frame_walls,
            extra_protect=extra_protect_mask,
            stroke_w=sw,
            min_wire_length=min_wire_length,
            enable_narrow_neck_cut=bool(eff_cfg.text_remover_enable_narrow_neck_cut),
            enable_gray_red_whitening=bool(eff_cfg.text_remover_enable_gray_red_whitening),
            is_tiny_overview=is_tiny_overview,
            is_pass2=is_pass2,
        )
        if eb > 0 or eg > 0:
            erased_boxes.append((box.x0, box.y0, box.x1, box.y1))
            total_bin_erased += eb
            total_gray_extra += eg

    no_text_bin = cv2.bitwise_and(no_text_bin, bin_u8)
    bin_erase_mask = ((bin_u8 > 0) & (no_text_bin == 0)).astype(np.uint8) * 255

    return TextRemovalResult(
        no_text_binary=no_text_bin,
        bin_erase_mask=bin_erase_mask,
        gray_erase_mask=gray_erase_mask,
        erased_boxes=erased_boxes,
        stats={
            "boxes_in": len(boxes),
            "boxes_eligible": len(eligible_pairs),
            "boxes_erased": len(erased_boxes),
            "bin_pixels_erased": int(np.count_nonzero(bin_erase_mask)),
            "gray_extra_pixels": int(np.count_nonzero(gray_erase_mask)),
            "stroke_width": round(sw, 2),
            "med_char_h": round(med_char_h, 1),
        },
    )


# ---------------------------------------------------------------------------
# Public Entry Point 2: Lightweight Pass-2 Closed-Loop Verify-and-Clean
# ---------------------------------------------------------------------------


def _box_overlaps_any_pass1(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    pass1_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    margin: Optional[int] = None,
) -> bool:
    if not pass1_boxes:
        return False
    bw_a = max(1, x1 - x0)
    bh_a = max(1, y1 - y0)
    char_h_a = float(min(bw_a, bh_a))
    # Expand generously along each Pass-1 box's reading axis so clipped remnants like '-A'
    # beside 'PA3001' or 'r' beside 'or' recognize their Pass-1 parent box cleanly, while
    # keeping cross-axis expansion tight so disjoint symbols directly above/below a label
    # (e.g. a capacitor plate pair misread as 'H' under '/16') never inherit Pass-1 overlap.
    along_pad = int(margin) if margin is not None else min(40, max(8, int(round(0.55 * char_h_a))))
    cross_pad = int(margin) if margin is not None else min(6, max(2, int(round(0.10 * char_h_a))))
    box_orig = (x0, y0, bw_a, bh_a)
    area_a = float(bw_a * bh_a)
    for px0, py0, px1, py1 in pass1_boxes:
        pw1 = max(0, px1 - px0)
        ph1 = max(0, py1 - py0)
        if pw1 <= 0 or ph1 <= 0:
            continue
        box_p1 = (px0, py0, pw1, ph1)
        mx, my = (along_pad, cross_pad) if pw1 >= ph1 else (cross_pad, along_pad)
        ew, eh = bw_a + 2 * mx, bh_a + 2 * my
        box_exp = (x0 - mx, y0 - my, ew, eh)
        _, cov_exp, _ = iou_cover_xywh(box_exp, box_p1)
        if cov_exp <= 0.0:
            continue
        area_p1 = float(pw1 * ph1)
        _, u_cov_a, _ = iou_cover_xywh(box_orig, box_p1)
        if area_a > 3.5 * area_p1 and u_cov_a < 0.12:
            continue
        inter = cov_exp * float(ew * eh)
        if inter / area_a >= 0.18:
            return True
    return False


def verify_and_clean_residual_text_pass2(
    no_text_gray: np.ndarray,
    no_text_binary: np.ndarray,
    *,
    no_text_bgr: Optional[np.ndarray] = None,
    pass1_boxes: Sequence[Tuple[int, int, int, int]] = (),
    min_wire_length: int = 24,
    stroke_w: Optional[float] = None,
    cfg: Optional[OCRRecallConfig] = None,
) -> Tuple[TextRemovalResult, Dict[str, Any]]:
    """
    Lightweight closed-loop Pass-2 text verifier & surgical cleaner:
      1. Runs a SINGLE fast `YOLOv11n-Text` detection pass (`snap_boxes=False`, no
         upscale, no CC residual) on `no_text_gray` reusing the cached singleton ONNX engine.
      2. If zero residual boxes are found -> exits immediately!
      3. Batch-recognizes ONLY the surviving residual boxes with `electronics_ocr`,
         tags whether each overlaps a Pass-1 box (prior boost), applies strict
         symbol/wire/`+` safety guards, and surgically removes verified residual text.
    """
    bin_u8 = np.where(no_text_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    empty_res = TextRemovalResult(
        no_text_binary=bin_u8.copy(),
        bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
        gray_erase_mask=np.zeros((h, w), dtype=np.uint8),
        erased_boxes=[],
        stats={"boxes_in": 0, "boxes_eligible": 0, "boxes_erased": 0, "bin_pixels_erased": 0, "gray_extra_pixels": 0},
    )
    telem: Dict[str, Any] = {
        "pass2_ran": False,
        "pass2_detected": 0,
        "pass2_cleaned": 0,
        "pass2_pixels_cleaned": 0,
    }

    if no_text_gray is None or no_text_gray.size == 0 or not np.any(bin_u8):
        return empty_res, telem

    # Skip Pass-2 on ultra-low-res full-page overview scans (`med_char_h < 15px` AND `>= 120`
    # Pass-1 boxes, where discrete resistors are ~12x5px and transistors are ~18x18px!).
    # Zero effect on standard/hi-res tiles or clean vintage GIFs (`< 120` boxes).
    pass1_med_char_h: Optional[float] = None
    if pass1_boxes:
        _p1_hs = [
            float(min(px1 - px0, py1 - py0))
            for px0, py0, px1, py1 in pass1_boxes
            if px1 > px0 and py1 > py0
        ]
        if _p1_hs:
            pass1_med_char_h = float(np.median(_p1_hs))
        if len(_p1_hs) >= 120 and pass1_med_char_h is not None and pass1_med_char_h < 15.0:
            return empty_res, telem

    eff_cfg = cfg if cfg is not None else OCRRecallConfig()
    eng = _ocr_engine_mod._get_ocr_engine()
    if eng is None or not hasattr(eng, "detect_boxes") or not hasattr(eng, "recognize_boxes"):
        return empty_res, telem

    telem["pass2_ran"] = True
    try:
        det_boxes = eng.detect_boxes(
            no_text_gray,
            conf_thresh=float(eff_cfg.text_remover_pass2_conf_thresh),
            iou_thresh=float(eff_cfg.yolo_text_iou_thresh),
            include_prose=bool(eff_cfg.yolo_text_include_prose),
            snap_boxes=False,
        )
    except Exception:
        return empty_res, telem

    telem["pass2_detected"] = len(det_boxes)
    if not det_boxes:
        return empty_res, telem

    try:
        recognized = eng.recognize_boxes(no_text_gray, det_boxes, strip_borders=True)
    except Exception:
        return empty_res, telem

    p2_boxes: List[TextRemovalBox] = []
    for det, txt, sc, tdir in recognized:
        bx, by, bw_b, bh_b = det.bbox
        x0, y0, x1, y1 = int(bx), int(by), int(bx + bw_b), int(by + bh_b)
        txt_s = (txt or "").strip()
        sc_f = float(sc)
        info = classify_text_token(txt_s) if (txt_s and not det.is_prose) else {"role": "other", "comp_hint": None}
        role = str(info.get("role", "other"))
        has_dom = role != "other"
        is_red = bool(
            no_text_bgr is not None
            and _is_red_ink_bbox(no_text_bgr, x0, y0, x1, y1, src_w=w, src_h=h)
        )
        ov_p1 = _box_overlaps_any_pass1(x0, y0, x1, y1, pass1_boxes)

        p2_boxes.append(
            TextRemovalBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                raw_text=txt_s,
                score=sc_f,
                det_conf=float(det.confidence),
                direction=str(tdir or det.orientation or "H"),
                source="pass2_yolo",
                is_prose=bool(det.is_prose),
                is_red_ink=is_red,
                has_domain_token=has_dom,
                domain_roles=(role,) if has_dom else (),
                has_hinted_value=bool(role == "value" and info.get("comp_hint") is not None),
                overlaps_pass1=ov_p1,
            )
        )

    res = remove_text_from_schematic(
        bin_u8,
        p2_boxes,
        gray=no_text_gray,
        bgr=no_text_bgr,
        min_wire_length=min_wire_length,
        stroke_w=stroke_w,
        cfg=eff_cfg,
        is_pass2=True,
        med_char_h_hint=pass1_med_char_h,
    )
    telem["pass2_cleaned"] = len(res.erased_boxes)
    telem["pass2_pixels_cleaned"] = int(res.stats.get("bin_pixels_erased", 0)) + int(
        res.stats.get("gray_extra_pixels", 0)
    )
    return res, telem


__all__ = [
    "TextRemovalBox",
    "TextRemovalResult",
    "has_ascii_alnum",
    "is_plus_cross_cc",
    "is_symbol_gibberish",
    "remove_text_from_schematic",
    "should_erase_box",
    "verify_and_clean_residual_text_pass2",
]
