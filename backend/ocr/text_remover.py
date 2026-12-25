"""Production wire-safe, symbol-safe schematic text removal engine (Pass 1 and closed-loop Pass 2).

Stage: Stage 2 (Offline OCR & Text Removal — Eligibility Gating, Surgical CC/Chromatic Erasure & Pass-2 Residual Cleaning).
Removes verified OCR text glyphs from binary (`no_text_binary`) and grayscale/color (`gray_erase_mask`)
canvases while strictly preserving orthogonal/45-degree wires, coarse YOLO symbol cores, IC/op-amp
frame walls, electrolytic `+` polarity crosses, and 2-terminal symbol bridges.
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
from ..common.scale import param as _sp, px as _spx
from . import engine as _ocr_engine_mod
from .classify import classify_text_token
from .common import _has_ascii_alnum, _is_coil_loop_gibberish
from .ocr_recall_config import OCRRecallConfig
from .preprocess import _is_red_ink_bbox
from .text_remover_masks import (
    _build_coarse_yolo_symbol_protection,
    _build_local_external_wire_masks,
    _make_diag_kernel,
    is_plus_cross_cc,
)

# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TextRemovalBox:
    """Candidate OCR text bounding box and metadata submitted to the Stage 2 text remover.

    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
    Coordinates `(x0, y0, x1, y1)` are in `work_px` with recognition scores, orientation, source, and domain flags.
    """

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
        """Return non-negative horizontal width of the box in `work_px`.

        Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
        Inputs: `self` (`TextRemovalBox` with `x0`, `x1` bounds).
        Outputs: Integer width `max(0, x1 - x0)` in pixels.
        """
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        """Return non-negative vertical height of the box in `work_px`.

        Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
        Inputs: `self` (`TextRemovalBox` with `y0`, `y1` bounds).
        Outputs: Integer height `max(0, y1 - y0)` in pixels.
        """
        return max(0, self.y1 - self.y0)

    @property
    def is_vertical(self) -> bool:
        """Determine whether the text box is vertically oriented.

        Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
        Inputs: `self` (`TextRemovalBox` with `direction`, `width`, `height`).
        Outputs: `True` when `direction` is `"V"`/`"V_DOWN"` or `height > round(width * 1.35)`; else `False`.
        """
        return self.direction in ("V", "V_DOWN") or (self.height > int(round(self.width * 1.35)))

    @property
    def char_h(self) -> float:
        """Estimate character height along the short text-line axis in `work_px`.

        Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
        Inputs: `self` (`TextRemovalBox` geometry and orientation).
        Outputs: Float character height `max(6, width if is_vertical else height)` in pixels.
        """
        return float(max(6, self.width if self.is_vertical else self.height))


@dataclass
class TextRemovalResult:
    """Output masks, erased box rectangles, and telemetry produced by Stage 2 text removal.

    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Data Model).
    Holds `no_text_binary`, `bin_erase_mask`, `gray_erase_mask` (`uint8` 0/255 in `work_px`), `erased_boxes`, and `stats`.
    """

    no_text_binary: np.ndarray
    bin_erase_mask: np.ndarray
    gray_erase_mask: np.ndarray
    erased_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text / Symbol Gibberish & Polarity Patterns
# ---------------------------------------------------------------------------

_RE_ZIGZAG_OR_WIRE_GIBBERISH = re.compile(
    r"^(?:[Aa]{2,}|[Vv]{2,}|[Ww]{2,}|[Mm]{2,}|[Nn]{3,}|[Zz]{3,}|[Hh]{3,}|[Il1]{4,}|[4]{4,})$"
)
_RE_SIGNED_PLUS_VOLTAGE = re.compile(
    r"^\+\s*(?:\d+(?:\.\d+)?\s*(?:m?[Vv])?|[BbVv][A-Za-z0-9]*|VCC|VDD|VEE|VE)$",
    re.IGNORECASE,
)
_SAFE_SINGLE_DIGITS: Set[str] = set("0123456789")
_SAFE_SINGLE_LETTERS: Set[str] = {
    "A", "B", "C", "D", "E", "F", "G", "K", "M", "N", "P", "R", "S", "U", "V", "W", "X", "Y", "Z",
}
_AMBIGUOUS_SINGLE_CHARS: Set[str] = {"I", "L", "T", "O", "H", "1", "0"}
_RE_REPEAT_DASH_NOISE = re.compile(r"^[\-_=.|~:;]+$")


def is_symbol_gibberish(raw_txt: str) -> bool:
    """Detect false OCR strings hallucinated on circuit symbols (coils, resistor zigzags, wire noise).

    Preserves genuine decimal or fractional electronics values containing nonzero digits (e.g., `0.0022`, `100/25`).
    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `raw_txt` (raw OCR text string).
    Outputs: `True` if `raw_txt` is empty, dash/punctuation noise, coil-loop gibberish, or repetitive zigzag characters; else `False`.
    """
    s = (raw_txt or "").strip()
    if not s or _RE_REPEAT_DASH_NOISE.fullmatch(s):
        return True
    compact = re.sub(r"[^A-Za-z0-9]", "", s)
    if not compact:
        return True

    if ("." in s or "/" in s) and re.search(r"[1-9]", compact):
        return False

    if _is_coil_loop_gibberish(s) or _RE_ZIGZAG_OR_WIRE_GIBBERISH.fullmatch(compact):
        return True

    if len(compact) >= 5:
        up = compact.upper()
        zigzag_chars = sum(1 for ch in up if ch in "AVWMHO0@")
        if zigzag_chars / float(len(up)) >= 0.80 and len(set(up)) <= 4 and not re.search(r"[1-9]", up):
            return True
        if len(set(up)) <= 2 and not re.search(r"[1-9]", up):
            return True
    return False


def _box_heavily_overlaps_symbol(
    box: TextRemovalBox,
    symbol_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    is_domain_or_prose: bool = False,
) -> bool:
    """Check whether a text box heavily overlaps a coarse YOLO discrete symbol bbox and is likely a hallucination.

    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `box` (`TextRemovalBox` in `work_px`), `symbol_boxes` (sequence of `(x0, y0, x1, y1)` non-IC symbol rects), `is_domain_or_prose` (uses stricter joint box/symbol coverage thresholds when `True`).
    Outputs: `True` if overlap meets the hallucination threshold (`>= 0.48` box coverage, or `>= 0.50` box and `>= 0.75` symbol coverage for domain/prose); else `False`.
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
# Erasure Eligibility Policy
# ---------------------------------------------------------------------------


def _should_erase_prose_box(
    box: TextRemovalBox,
    raw_s: str,
    img_w: int,
    img_h: int,
    cfg: OCRRecallConfig,
    *,
    stroke_w: float,
    is_pass2: bool,
    gray: Optional[np.ndarray],
) -> bool:
    """Decide whether a `text_prose` box (header, note, or legend) is safe to erase.

    Rejects wire-thin strips, symbol gibberish, dark/shaded non-text patches, oversized boxes, and low-confidence detections.
    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `box`, stripped `raw_s`, image size `img_w`/`img_h` (`work_px`), `cfg`, `stroke_w` (px), `is_pass2`, optional grayscale `gray`.
    Outputs: `True` if the prose box passes all structural, intensity, and confidence gates; else `False`.
    """
    bw, bh = box.width, box.height
    if not cfg.erase_prose_in_no_text_bin:
        return False
    if box.source == "upscale" and not cfg.text_remover_erase_upscale:
        return False
    min_dim, max_dim = min(bw, bh), max(bw, bh)
    if min_dim <= max(9, int(round(stroke_w * 3.4))) and max_dim >= 8 * max(1, min_dim):
        return False
    if raw_s and is_symbol_gibberish(raw_s):
        return False
    if gray is not None:
        x0c, y0c = max(0, min(img_w - 1, box.x0)), max(0, min(img_h - 1, box.y0))
        x1c, y1c = max(x0c + 1, min(img_w, box.x1)), max(y0c + 1, min(img_h, box.y1))
        patch_g = gray[y0c:y1c, x0c:x1c]
        if patch_g.size >= 64:
            if (not raw_s or float(box.score) < 0.55) and float(np.percentile(patch_g, 75)) < 180.0:
                return False
            if bw * bh >= 4000 and not re.search(r"[A-Za-z]{3,}", raw_s):
                img_paper = float(np.percentile(gray[::4, ::4], 90))
                shaded_frac = float(np.mean((patch_g >= 60) & (patch_g <= max(180.0, img_paper - 8.0))))
                if shaded_frac >= 0.42:
                    return False
    min_prose_conf = 0.34 if (is_pass2 and not box.overlaps_pass1) else 0.28
    return float(box.det_conf) >= min_prose_conf and bw <= img_w * 0.94 and bh <= img_h * 0.38


def _should_erase_giant_banner(
    box: TextRemovalBox, stripped_alnum: str, img_w: int, img_h: int, is_pass2: bool
) -> bool:
    """Decide whether a wide or tall non-prose banner box is eligible for erasure.

    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `box`, alphanumeric-only `stripped_alnum`, image size `img_w`/`img_h` (`work_px`), `is_pass2`.
    Outputs: `True` if the banner is non-`cc_residual`, within size limits, and passes domain/confidence thresholds; else `False`.
    """
    bw, bh = box.width, box.height
    det_conf, score = float(box.det_conf), float(box.score)
    if box.source == "cc_residual" or bw > img_w * 0.94 or bh > img_h * 0.28:
        return False
    if (not box.has_domain_token) and (not box.is_red_ink):
        if len(stripped_alnum) <= 3 and (is_pass2 or min(bw, bh) >= 90):
            return False
        if is_pass2 and (det_conf < 0.45 or score < 0.72):
            return False
    return (box.has_domain_token and score >= 0.85 and det_conf >= 0.22) or (det_conf >= 0.28 and score >= 0.40)


def _should_erase_single_char_box(
    box: TextRemovalBox, raw_s: str, stripped_alnum: str, cfg: OCRRecallConfig, is_pass2: bool
) -> bool:
    """Decide whether a single-character label box (`0-9`, `B`, `C`, `E`, etc.) is safe to erase.

    Rejects polarity signs/punctuation and `cc_residual`, applying stricter thresholds for wire-ambiguous glyphs (`I/L/T/O/H/1/0`).
    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `box`, stripped `raw_s`, alphanumeric `stripped_alnum`, `cfg`, `is_pass2`.
    Outputs: `True` if the single character is whitelisted and meets Pass-1/Pass-2 confidence thresholds; else `False`.
    """
    if len(stripped_alnum) == 0 or "+" in raw_s or raw_s in ("-", "~", ".", ",", ":", ";"):
        return False
    if box.source == "cc_residual":
        return False
    if not cfg.text_remover_erase_safe_single_char:
        return False

    ch_u = stripped_alnum.upper()
    if ch_u not in _SAFE_SINGLE_DIGITS and ch_u not in _SAFE_SINGLE_LETTERS and ch_u not in _AMBIGUOUS_SINGLE_CHARS:
        return False

    det_conf, score = float(box.det_conf), float(box.score)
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
    return det_conf >= req_det and score >= req_sc


def _should_erase_pass2_box(box: TextRemovalBox, stripped_alnum: str, med_char_h: float) -> bool:
    """Decide whether a multi-character Pass-2 residual box should be erased.

    Rejects oversized short non-domain hallucinations and relaxes bars when the box overlaps a Pass-1 detection.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-2 Eligibility Gating).
    Inputs: `box`, alphanumeric `stripped_alnum`, `med_char_h` (median character height in `work_px`).
    Outputs: `True` if Pass-2 overlap, domain-token, red-ink, or general confidence bars are met; else `False`.
    """
    det_conf, score = float(box.det_conf), float(box.score)
    if (
        (not box.has_domain_token)
        and (not box.is_red_ink)
        and med_char_h >= 12.0
        and box.char_h > 2.4 * med_char_h
        and len(stripped_alnum) <= 3
    ):
        return False
    if box.overlaps_pass1:
        return det_conf >= 0.22 and (box.has_domain_token or box.is_red_ink or score >= 0.40)
    if box.has_domain_token and det_conf >= 0.32 and score >= 0.60:
        return True
    if box.is_red_ink and det_conf >= 0.28 and score >= 0.52:
        return True
    return det_conf >= 0.38 and score >= 0.66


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
    """Route a candidate `TextRemovalBox` through all Stage 2 erasure eligibility policies.

    Dispatches across prose, symbol gibberish, giant banner, single-char, `cc_residual`, Pass-2, and Pass-1 rules.
    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `box`, `img_w`/`img_h` (`work_px`), `cfg`, `stroke_w`, `is_pass2`, optional grayscale `gray`, `med_char_h`.
    Outputs: `(eligible, is_single_char_mode)` boolean tuple controlling erasure admission and single-char safety mode.
    """
    bw, bh = box.width, box.height
    if bw <= 1 or bh <= 1:
        return False, False

    raw_s = (box.raw_text or "").strip()
    if box.is_prose:
        return _should_erase_prose_box(
            box, raw_s, img_w, img_h, cfg, stroke_w=stroke_w, is_pass2=is_pass2, gray=gray
        ), False

    if not raw_s or not _has_ascii_alnum(raw_s) or is_symbol_gibberish(raw_s):
        return False, False
    if box.source == "upscale" and not cfg.text_remover_erase_upscale:
        return False, False

    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_s)
    is_vert = box.is_vertical and bw <= max(90, int(img_w * 0.14)) and bh <= int(img_h * 0.55)
    if bw > img_w * 0.34 or (bh > img_h * 0.15 and not is_vert):
        return _should_erase_giant_banner(box, stripped_alnum, img_w, img_h, is_pass2), False

    if len(stripped_alnum) <= 1:
        ok = _should_erase_single_char_box(box, raw_s, stripped_alnum, cfg, is_pass2)
        return ok, ok

    det_conf, score = float(box.det_conf), float(box.score)
    if box.source == "cc_residual":
        if not cfg.text_remover_erase_safe_cc_residual or re.fullmatch(r"(\d)\1+", stripped_alnum):
            return False, False
        strong_role = any(r in ("refdes", "part_number", "multi_refdes") for r in box.domain_roles) or box.has_hinted_value
        return (strong_role and score >= 0.88), False

    if is_pass2:
        return _should_erase_pass2_box(box, stripped_alnum, med_char_h), False

    min_det = float(cfg.text_remover_min_det_conf)
    if box.has_domain_token or box.is_red_ink:
        req_d = 0.18 if score >= 0.82 else max(0.18, min_det - 0.02)
        return (det_conf >= req_d and score >= float(cfg.native_eocr_min_score)), False

    other_min_sc = float(cfg.text_remover_other_min_score)
    ok_other = (det_conf >= max(0.26, min_det + 0.04) and score >= other_min_sc) or (
        det_conf >= min_det and score >= max(0.60, other_min_sc + 0.18)
    )
    return ok_other, False


# ---------------------------------------------------------------------------
# Core Box-Local Surgical Text Eraser
# ---------------------------------------------------------------------------


def _compute_local_red_ink_mask(sub_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Compute a local boolean mask of saturated red-ink pixels while leaving neutral black wires untouched.

    Stage: Stage 2 (Offline OCR & Text Removal — Chromatic Red-Ink Masking).
    Inputs: `sub_bgr` (optional local BGR `uint8` crop of shape `(wh, ww, 3)`).
    Outputs: Boolean mask matching `sub_bgr[:2]` via `chromatic_mask(..., "red_ink_text")`, or `None` if grayscale/empty.
    """
    if sub_bgr is None or sub_bgr.ndim != 3 or sub_bgr.shape[2] < 3 or sub_bgr.size == 0:
        return None
    if np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
        return None
    return chromatic_mask(sub_bgr, "red_ink_text")


def _is_protected_plus_cross_cc(
    cc_patch: np.ndarray,
    cx: int,
    cy: int,
    cx1: int,
    cy1: int,
    lbx0: int,
    lby0: int,
    lbx1: int,
    lby1: int,
    *,
    bw: int,
    bh: int,
    char_h: float,
    is_vert: bool,
    allow_leading_plus_erase: bool,
    allow_infix_plus_erase: bool,
) -> bool:
    """Decide whether a binary CC is an electrolytic `+` polarity mark that must be shielded from erasure.

    Permits erasing a `+` glyph only when it sits at a verified leading signed-voltage or infix text position.
    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Inputs: `cc_patch` (local boolean CC mask), CC bounds `cx/cy/cx1/cy1` and box bounds `lbx0..lby1` in window px, `bw`/`bh`, `char_h`, `is_vert`, and leading/infix erase flags.
    Outputs: `True` if `cc_patch` is a protected polarity `+` cross; `False` otherwise.
    """
    if not is_plus_cross_cc(cc_patch):
        return False
    is_text_plus = False
    if allow_leading_plus_erase:
        lim = max(6, int(round(0.35 * char_h)))
        if not is_vert:
            is_text_plus = cx <= lbx0 + lim
        else:
            is_text_plus = (cy <= lby0 + lim) or (cy1 >= lby1 - lim)
    if (not is_text_plus) and allow_infix_plus_erase:
        if not is_vert and bw >= 24:
            is_text_plus = (cx >= lbx0 + int(0.15 * bw)) and (cx1 <= lbx1 - int(0.15 * bw))
        elif is_vert and bh >= 24:
            is_text_plus = (cy >= lby0 + int(0.15 * bh)) and (cy1 <= lby1 - int(0.15 * bh))
    return not is_text_plus


def _passes_cc_structural_guards(
    box: TextRemovalBox,
    *,
    is_single_char: bool,
    single_ch: str,
    is_tiny_overview: bool,
    touches_h: bool,
    touches_v: bool,
    touches_interior_win_edge: bool,
    cw: int,
    ch: int,
    bw: int,
    bh: int,
    char_h: float,
    stroke_w: float,
    frac_pad: float,
    max_prose_glyph_dim: int,
) -> bool:
    """Apply tiny-overview, single-character, and prose structural safety checks to one candidate glyph CC.

    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Inputs: `box`, mode flags (`is_single_char`, `single_ch`, `is_tiny_overview`), wire/edge contact flags, CC/box sizes (`cw/ch/bw/bh`, `char_h`, `stroke_w`), `frac_pad` (fraction of CC inside padded box), `max_prose_glyph_dim`.
    Outputs: `True` if the CC clears all structural safety guards for erasure; `False` if it must be preserved.
    """
    if is_tiny_overview:
        if (touches_h or touches_v) and (
            char_h < _spx("text_rm_small_char_h") or is_single_char or (not box.has_domain_token) or frac_pad < 0.90
        ):
            return False
        if char_h < 12.0 and frac_pad < 0.92:
            return False

    if is_single_char:
        if frac_pad < 0.84 or (touches_h and touches_v):
            return False
        if cw > max(56, int(round(char_h * 1.6))) or ch > max(56, int(round(char_h * 1.6))):
            return False
        if single_ch in _AMBIGUOUS_SINGLE_CHARS:
            is_safe_pin_digit = (
                single_ch in ("0", "1")
                and box.det_conf >= 0.38
                and box.score >= 0.88
                and (single_ch != "1" or (not touches_v) or cw > int(round(stroke_w * 2.2)))
                and (single_ch != "0" or (not touches_h and not touches_v))
            )
            if (touches_h or touches_v) and not is_safe_pin_digit:
                return False

    if box.is_prose:
        if touches_interior_win_edge:
            return False
        if (cw >= int(0.82 * bw) and ch <= max(6, int(round(stroke_w * 2.5)))) or (
            ch >= int(0.82 * bh) and cw <= max(6, int(round(stroke_w * 2.5)))
        ):
            return False
        if min(cw, ch) > max_prose_glyph_dim and frac_pad < 0.90:
            return False

    return True


def _try_sever_narrow_neck_cc(
    cc_patch: np.ndarray,
    sub_out: np.ndarray,
    active_bmask: np.ndarray,
    cx: int,
    cy: int,
    cx1: int,
    cy1: int,
    *,
    char_h: float,
    stroke_w: float,
    is_vert: bool,
    k3: np.ndarray,
) -> int:
    """Surgically sever a glyph CC attached to exterior ink by a narrow neck while preserving 2-terminal bridges.

    Aborts if the interior part bridges `>= 2` significant exterior leads or matches a `+` polarity cross.
    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Inputs: `cc_patch` (boolean CC crop), `sub_out` (`uint8` binary window mutated in place), `active_bmask` (boolean interior box mask), CC coords `cx/cy/cx1/cy1` in window px, `char_h`, `stroke_w`, `is_vert`, 3x3 kernel `k3`.
    Outputs: Integer count of foreground pixels cleared in `sub_out` (`0` if safety checks abort the cut).
    """
    c_in_patch = cc_patch & active_bmask[cy:cy1, cx:cx1]
    c_out_patch = cc_patch & (~active_bmask[cy:cy1, cx:cx1])
    if not np.any(c_in_patch) or not np.any(c_out_patch):
        return 0
    c_in_area = int(np.count_nonzero(c_in_patch))
    if c_in_area < max(16, int(round(stroke_w * stroke_w * 2.5))):
        return 0
    c_out_dil = cv2.dilate(c_out_patch.astype(np.uint8), k3, iterations=1) > 0
    contact_px = int(np.count_nonzero(c_in_patch & c_out_dil))
    max_neck_px = max(int(_spx("text_rm_neck_floor")), int(round(stroke_w * _sp("text_rm_neck_k"))))

    in_ys, in_xs = np.nonzero(c_in_patch)
    in_w = int(in_xs.max() - in_xs.min() + 1)
    in_h = int(in_ys.max() - in_ys.min() + 1)
    in_cross_span = float(in_w if is_vert else in_h)
    if not (
        contact_px <= max_neck_px
        and float(contact_px) / float(max(1, c_in_area)) <= 0.18
        and in_cross_span >= max(6.0, 0.42 * char_h)
        and float(min(in_w, in_h)) >= max(4.0, 1.4 * stroke_w)
    ):
        return 0

    sub_in_crop = c_in_patch[int(in_ys.min()) : int(in_ys.max()) + 1, int(in_xs.min()) : int(in_xs.max()) + 1]
    c_in_dil = cv2.dilate(c_in_patch.astype(np.uint8), k3, iterations=1) > 0
    _, out_lbl, out_st, _ = cv2.connectedComponentsWithStats(c_out_patch.astype(np.uint8) * 255, connectivity=8)
    min_lead_area = max(10, int(round(stroke_w * 4.0)))
    touched_sig_leads = [
        int(oid)
        for oid in np.unique(out_lbl[c_in_dil])
        if int(oid) > 0 and int(out_st[int(oid), cv2.CC_STAT_AREA]) >= min_lead_area
    ]
    if len(touched_sig_leads) >= 2 or is_plus_cross_cc(sub_in_crop):
        return 0

    safe_in = c_in_patch & (~c_out_dil)
    if not np.any(safe_in):
        return 0
    prev_nz = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][safe_in] > 0))
    sub_out[cy:cy1, cx:cx1][safe_in] = 0
    return prev_nz


@dataclass(frozen=True)
class _BoxEraseCtx:
    """Immutable box-local window geometry and safety flags shared across binary CC erasure helpers.

    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Stores global window bounds (`wx0..wy1`), local/padded box coords (`lbx0..pby1`), scale metrics, and mode flags.
    """

    box: TextRemovalBox
    wx0: int
    wy0: int
    wx1: int
    wy1: int
    w: int
    h: int
    lbx0: int
    lby0: int
    lbx1: int
    lby1: int
    pbx0: int
    pby0: int
    pbx1: int
    pby1: int
    tol_x: int
    bw: int
    bh: int
    char_h: float
    stroke_w: float
    is_vert: bool
    is_single_char: bool
    touches_frame: bool
    enable_narrow_neck_cut: bool
    is_tiny_overview: bool
    is_pass2: bool


def _try_erase_contained_cc(
    ctx: _BoxEraseCtx,
    sub_out: np.ndarray,
    frame_dil: np.ndarray,
    cc_patch: np.ndarray,
    in_pad_mask: np.ndarray,
    cx: int,
    cy: int,
    cx1: int,
    cy1: int,
    *,
    cc_area: int,
    frac_pad: float,
    touches_edge: bool,
) -> Optional[int]:
    """Erase a binary CC cleanly contained within the padded box while keeping IC frame walls intact.

    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Inputs: `ctx` (`_BoxEraseCtx`), `sub_out` (`uint8` binary window mutated in place), `frame_dil` (boolean dilated frame wall mask), `cc_patch`, `in_pad_mask`, CC bounds `cx/cy/cx1/cy1`, `cc_area`, `frac_pad`, `touches_edge`.
    Outputs: Integer count of cleared foreground pixels when contained, or `None` if the CC is not contained.
    """
    max_leak_px = max(4, int(round(0.24 * ctx.char_h)))
    max_leak = max(max(0, ctx.pbx0 - cx), max(0, cx1 - ctx.pbx1), max(0, ctx.pby0 - cy), max(0, cy1 - ctx.pby1))
    contained = frac_pad >= 0.72 or (
        (not ctx.is_single_char)
        and (not touches_edge)
        and frac_pad >= 0.58
        and max_leak <= max_leak_px
        and cc_area <= max(480, int(round(ctx.char_h * ctx.char_h * 1.4)))
    )
    if not contained:
        return None
    if max_leak <= max(3, int(round(0.18 * ctx.char_h))) and (not ctx.touches_frame):
        erased = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][cc_patch] > 0))
        sub_out[cy:cy1, cx:cx1][cc_patch] = 0
        return erased
    pby0, pby1, pbx0, pbx1 = ctx.pby0, ctx.pby1, ctx.pbx0, ctx.pbx1
    safe_m = (in_pad_mask & (~frame_dil[pby0:pby1, pbx0:pbx1])) if ctx.touches_frame else in_pad_mask
    if not np.any(safe_m):
        return 0
    erased = int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_m] > 0))
    sub_out[pby0:pby1, pbx0:pbx1][safe_m] = 0
    return erased


def _erase_box_binary_ccs(
    ctx: _BoxEraseCtx,
    unprot: np.ndarray,
    sub_out: np.ndarray,
    local_protect: np.ndarray,
    local_red_mask: Optional[np.ndarray],
    ext_h_dil: np.ndarray,
    ext_v_dil: np.ndarray,
    frame_dil: np.ndarray,
    k3: np.ndarray,
) -> int:
    """Inspect unprotected binary CCs inside one padded text box and surgically erase verified glyph ink.

    Handles `+` cross preservation, Pass-2 wire-contact guards, red-ink priority erasure, containment erasure, and narrow-neck cuts.
    Stage: Stage 2 (Offline OCR & Text Removal — Surgical Binary CC Erasure).
    Inputs: `ctx`, `unprot` (`uint8` unprotected binary window), `sub_out` (output window mutated in place), `local_protect`, optional `local_red_mask`, dilated boolean wire/frame masks `ext_h_dil`/`ext_v_dil`/`frame_dil`, 3x3 kernel `k3`.
    Outputs: Total count of foreground binary pixels cleared in `sub_out`.
    """
    pbx0, pby0, pbx1, pby1 = ctx.pbx0, ctx.pby0, ctx.pbx1, ctx.pby1
    if not np.any(unprot[pby0:pby1, pbx0:pbx1] > 0):
        return 0

    box = ctx.box
    wh, ww = unprot.shape[:2]
    raw_s = (box.raw_text or "").strip()
    allow_leading_plus = (not ctx.is_single_char) and (not box.is_prose) and bool(_RE_SIGNED_PLUS_VOLTAGE.fullmatch(raw_s))
    allow_infix_plus = (not ctx.is_single_char) and bool(re.search(r"[A-Za-z0-9]\s*\+\s*[A-Za-z0-9]", raw_s))
    alnum_u = re.sub(r"[^A-Za-z0-9]", "", raw_s).upper()
    single_ch = alnum_u if len(alnum_u) == 1 else ""
    max_prose_glyph_dim = max(44, int(round(min(ctx.bw, ctx.bh) * 1.35)))

    box_mask_local = np.zeros((wh, ww), dtype=np.bool_)
    box_mask_local[pby0:pby1, pbx0:pbx1] = True
    core_mask_local = np.zeros((wh, ww), dtype=np.bool_)
    core_mask_local[ctx.lby0 : ctx.lby1, ctx.lbx0 : ctx.lbx1] = True

    _, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(unprot, connectivity=8)
    roi_lbl = cc_lbl[pby0:pby1, pbx0:pbx1]
    erased_bin_px = 0

    for cid_np in np.unique(roi_lbl):
        cid = int(cid_np)
        if cid == 0:
            continue
        cc_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if cc_area <= 0:
            continue
        cx, cy = int(cc_stats[cid, cv2.CC_STAT_LEFT]), int(cc_stats[cid, cv2.CC_STAT_TOP])
        cw, ch = int(cc_stats[cid, cv2.CC_STAT_WIDTH]), int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        cx1, cy1 = cx + cw, cy + ch
        in_pad_mask = roi_lbl == cid
        in_pad_area = int(np.count_nonzero(in_pad_mask))
        if in_pad_area <= 0:
            continue
        frac_pad = float(in_pad_area) / float(cc_area)
        cc_patch = cc_lbl[cy:cy1, cx:cx1] == cid

        if _is_protected_plus_cross_cc(
            cc_patch, cx, cy, cx1, cy1, ctx.lbx0, ctx.lby0, ctx.lbx1, ctx.lby1,
            bw=ctx.bw, bh=ctx.bh, char_h=ctx.char_h, is_vert=ctx.is_vert,
            allow_leading_plus_erase=allow_leading_plus, allow_infix_plus_erase=allow_infix_plus,
        ):
            continue

        touches_h = bool(np.any(cc_patch & ext_h_dil[cy:cy1, cx:cx1]))
        touches_v = bool(np.any(cc_patch & ext_v_dil[cy:cy1, cx:cx1]))
        if (
            ctx.is_pass2 and (not box.overlaps_pass1) and (not box.has_domain_token)
            and (not box.is_red_ink) and len(alnum_u) <= 2 and (touches_h or touches_v)
        ):
            continue

        if box.is_red_ink and local_red_mask is not None:
            in_red = in_pad_mask & local_red_mask[pby0:pby1, pbx0:pbx1]
            in_red_px = int(np.count_nonzero(in_red))
            if in_red_px >= 6 and (float(in_red_px) / float(in_pad_area)) >= 0.45:
                safe_red = in_red & (local_protect[pby0:pby1, pbx0:pbx1] == 0)
                if np.any(safe_red):
                    erased_bin_px += int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_red] > 0))
                    sub_out[pby0:pby1, pbx0:pbx1][safe_red] = 0
                continue

        touches_edge = (cx <= 0 and ctx.wx0 > 0) or (cy <= 0 and ctx.wy0 > 0) or (cx1 >= ww and ctx.wx1 < ctx.w) or (cy1 >= wh and ctx.wy1 < ctx.h)
        if not _passes_cc_structural_guards(
            box, is_single_char=ctx.is_single_char, single_ch=single_ch, is_tiny_overview=ctx.is_tiny_overview,
            touches_h=touches_h, touches_v=touches_v, touches_interior_win_edge=touches_edge,
            cw=cw, ch=ch, bw=ctx.bw, bh=ctx.bh, char_h=ctx.char_h, stroke_w=ctx.stroke_w,
            frac_pad=frac_pad, max_prose_glyph_dim=max_prose_glyph_dim,
        ):
            continue

        contained_erased = _try_erase_contained_cc(
            ctx, sub_out, frame_dil, cc_patch, in_pad_mask, cx, cy, cx1, cy1,
            cc_area=cc_area, frac_pad=frac_pad, touches_edge=touches_edge,
        )
        if contained_erased is not None:
            erased_bin_px += contained_erased
            continue

        if (
            ctx.enable_narrow_neck_cut and (not ctx.is_tiny_overview) and (not ctx.is_single_char) and (not ctx.touches_frame)
            and (box.has_domain_token or box.is_red_ink or (box.det_conf >= 0.36 and box.score >= 0.58))
            and 0.08 <= frac_pad < 0.72 and in_pad_area >= max(16, int(round(ctx.stroke_w * ctx.stroke_w * 2.5)))
        ):
            active_bmask = core_mask_local if (box.is_red_ink and ctx.tol_x > 2) else box_mask_local
            erased_bin_px += _try_sever_narrow_neck_cc(
                cc_patch, sub_out, active_bmask, cx, cy, cx1, cy1,
                char_h=ctx.char_h, stroke_w=ctx.stroke_w, is_vert=ctx.is_vert, k3=k3,
            )

    return erased_bin_px


def _erase_box_faint_gray_and_color(
    box: TextRemovalBox,
    sub_bin: np.ndarray,
    sub_out: np.ndarray,
    sub_gray: np.ndarray,
    sub_bgr: Optional[np.ndarray],
    local_protect: np.ndarray,
    local_red_mask: Optional[np.ndarray],
    sub_g_erase: np.ndarray,
    pbx0: int,
    pby0: int,
    pbx1: int,
    pby1: int,
    k3: np.ndarray,
) -> int:
    """Mark faint unbinarized gray or colored text CCs inside a padded box for grayscale/color whitening.

    Excludes dilated surviving binary ink and protected pixels so wires and symbols stay intact.
    Stage: Stage 2 (Offline OCR & Text Removal — Faint-Gray & Red-Ink Whitening).
    Inputs: `box`, local binary/gray/BGR crops (`sub_bin`, `sub_out`, `sub_gray`, `sub_bgr`), `local_protect`, `local_red_mask`, `sub_g_erase` (`uint8` mask mutated in place), padded bounds `pbx0..pby1`, kernel `k3`.
    Outputs: Count of faint-gray/chromatic pixels marked `255` in `sub_g_erase`.
    """
    bright = sub_gray[sub_bin == 0]
    paper_local = float(np.percentile(bright, 85)) if bright.size >= 32 else 248.0
    paper_local = max(210.0, min(255.0, paper_local))

    vis_ink = sub_gray < min(232.0, paper_local - 16.0)
    if sub_bgr is not None and not np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
        colored_ink = non_neutral_ink_mask(sub_bgr, "loose") & (
            sub_bgr.min(axis=2) < int(round(paper_local - 16.0))
        )
        vis_ink = vis_ink | colored_ink

    surv_dil = cv2.dilate((sub_out > 0).astype(np.uint8) * 255, k3, iterations=1) > 0
    prot_dil = cv2.dilate(local_protect, k3, iterations=1) > 0
    cand_gray = vis_ink & (~surv_dil) & (~prot_dil)
    if not np.any(cand_gray[pby0:pby1, pbx0:pbx1]):
        return 0

    _, glbl, gst, _ = cv2.connectedComponentsWithStats(cand_gray.astype(np.uint8) * 255, connectivity=8)
    g_roi = glbl[pby0:pby1, pbx0:pbx1]
    erased_gray_px = 0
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
            in_g_red = in_g & local_red_mask[pby0:pby1, pbx0:pbx1]
            if np.any(in_g_red):
                sub_g_erase[pby0:pby1, pbx0:pbx1][in_g_red] = 255
                erased_gray_px += int(np.count_nonzero(in_g_red))
    return erased_gray_px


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
    """Surgically erase text glyph ink for one `TextRemovalBox` while shielding wires, symbols, and IC walls.

    Builds local external H/V/diagonal wire masks, combines coarse YOLO/frame protection, clears safe binary CCs, and optionally marks faint-gray/red-ink pixels.
    Stage: Stage 2 (Offline OCR & Text Removal — Per-Box Surgical Erasure).
    Inputs: `box`, `is_single_char`, full-image `binary`/`gray`/`bgr`, mutable `no_text_bin` and `gray_erase_mask`, protection masks (`yolo_symbols`, `frame_walls`, `extra_protect`), scale/mode options.
    Outputs: `(erased_bin_px, erased_gray_px)` counts; mutates `no_text_bin` and `gray_erase_mask` in place.
    """
    h, w = binary.shape[:2]
    bx0, by0 = max(0, min(w - 1, int(box.x0))), max(0, min(h - 1, int(box.y0)))
    bx1, by1 = max(bx0 + 1, min(w, int(box.x1))), max(by0 + 1, min(h, int(box.y1)))
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 1 or bh <= 1:
        return 0, 0

    char_h, is_vert = box.char_h, box.is_vertical
    pad_w = max(28, min(96, int(round(max(1.6 * char_h, min_wire_length * 1.2)))))
    wx0, wy0 = max(0, bx0 - pad_w), max(0, by0 - pad_w)
    wx1, wy1 = min(w, bx1 + pad_w), min(h, by1 + pad_w)

    sub_bin, sub_out = binary[wy0:wy1, wx0:wx1], no_text_bin[wy0:wy1, wx0:wx1]
    sub_bgr = (
        bgr[wy0:wy1, wx0:wx1]
        if (bgr is not None and isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
        else None
    )
    lbx0, lby0, lbx1, lby1 = bx0 - wx0, by0 - wy0, bx1 - wx0, by1 - wy0
    wh, ww = sub_bin.shape[:2]

    local_red_mask = _compute_local_red_ink_mask(sub_bgr)
    wire_src_bin = (
        np.where((sub_bin > 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
        if (local_red_mask is not None and np.any(local_red_mask))
        else sub_bin
    )
    ext_h, ext_v, ext_d = _build_local_external_wire_masks(
        wire_src_bin, lbx0, lby0, lbx1, lby1,
        char_h=char_h, stroke_w=stroke_w, is_vertical=is_vert,
        min_wire_length=min_wire_length, is_tiny_overview=is_tiny_overview,
    )
    ext_wires = cv2.bitwise_or(cv2.bitwise_or(ext_h, ext_v), ext_d)
    local_frame = frame_walls[wy0:wy1, wx0:wx1]
    local_protect = cv2.bitwise_or(cv2.bitwise_or(ext_wires, yolo_symbols[wy0:wy1, wx0:wx1]), local_frame)
    if extra_protect is not None:
        local_protect = cv2.bitwise_or(local_protect, extra_protect[wy0:wy1, wx0:wx1])

    touches_frame = bool(np.any(local_frame[lby0:lby1, lbx0:lbx1] > 0))
    if touches_frame or is_single_char or is_tiny_overview:
        tol_x = tol_y = 0
    elif box.is_red_ink and local_red_mask is not None:
        tol_x, tol_y = max(8, min(22, int(round(0.32 * char_h)))), max(4, min(10, int(round(0.15 * char_h))))
    else:
        tol_x = tol_y = 2 if char_h >= 22.0 else 1

    pbx0, pby0 = max(0, lbx0 - tol_x), max(0, lby0 - tol_y)
    pbx1, pby1 = min(ww, lbx1 + tol_x), min(wh, lby1 + tol_y)
    if (not box.is_red_ink) and local_red_mask is not None and np.any(local_red_mask):
        unprot = np.where((sub_out > 0) & (local_protect == 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
        if not np.any(unprot[pby0:pby1, pbx0:pbx1]):
            unprot = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))
    else:
        unprot = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))

    k3 = np.ones((3, 3), dtype=np.uint8)
    ext_h_dil = cv2.dilate(ext_h, k3, iterations=1) > 0 if np.any(ext_h) else np.zeros((wh, ww), dtype=np.bool_)
    ext_v_dil = cv2.dilate(ext_v, k3, iterations=1) > 0 if np.any(ext_v) else np.zeros((wh, ww), dtype=np.bool_)
    frame_dil = cv2.dilate(local_frame, k3, iterations=1) > 0 if np.any(local_frame) else np.zeros((wh, ww), dtype=np.bool_)

    ctx = _BoxEraseCtx(
        box=box, wx0=wx0, wy0=wy0, wx1=wx1, wy1=wy1, w=w, h=h,
        lbx0=lbx0, lby0=lby0, lbx1=lbx1, lby1=lby1, pbx0=pbx0, pby0=pby0, pbx1=pbx1, pby1=pby1,
        tol_x=tol_x, bw=bw, bh=bh, char_h=char_h, stroke_w=stroke_w, is_vert=is_vert,
        is_single_char=is_single_char, touches_frame=touches_frame,
        enable_narrow_neck_cut=enable_narrow_neck_cut, is_tiny_overview=is_tiny_overview, is_pass2=is_pass2,
    )
    erased_bin_px = _erase_box_binary_ccs(
        ctx, unprot, sub_out, local_protect, local_red_mask, ext_h_dil, ext_v_dil, frame_dil, k3
    )
    erased_gray_px = 0
    if enable_gray_red_whitening and gray is not None and gray.shape[:2] == (h, w):
        erased_gray_px = _erase_box_faint_gray_and_color(
            box, sub_bin, sub_out, gray[wy0:wy1, wx0:wx1], sub_bgr, local_protect, local_red_mask,
            gray_erase_mask[wy0:wy1, wx0:wx1], pbx0, pby0, pbx1, pby1, k3,
        )
    return erased_bin_px, erased_gray_px


# ---------------------------------------------------------------------------
# Public Entry Point 1: Schematic Text Removal (Pass 1 & Pass 2)
# ---------------------------------------------------------------------------


def _empty_removal_result(bin_u8: np.ndarray, *, boxes_in: int = 0) -> TextRemovalResult:
    """Build a no-op `TextRemovalResult` cloning `bin_u8` with empty erase masks and zeroed stats.

    Stage: Stage 2 (Offline OCR & Text Removal — Text Removal Orchestration).
    Inputs: `bin_u8` (`uint8` 0/255 foreground binary mask), `boxes_in` (count of input boxes for telemetry).
    Outputs: `TextRemovalResult` with an unchanged copy of `bin_u8` and zero erased pixels/boxes.
    """
    h, w = bin_u8.shape[:2]
    return TextRemovalResult(
        no_text_binary=bin_u8.copy(),
        bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
        gray_erase_mask=np.zeros((h, w), dtype=np.uint8),
        erased_boxes=[],
        stats={
            "boxes_in": boxes_in,
            "boxes_eligible": 0,
            "boxes_erased": 0,
            "bin_pixels_erased": 0,
            "gray_extra_pixels": 0,
        },
    )


def _select_eligible_removal_boxes(
    boxes: Sequence[TextRemovalBox],
    w: int,
    h: int,
    eff_cfg: OCRRecallConfig,
    *,
    sw: float,
    is_pass2: bool,
    gray: Optional[np.ndarray],
    med_char_h: float,
    is_tiny_overview: bool,
) -> List[Tuple[TextRemovalBox, bool]]:
    """Filter candidate text boxes through `should_erase_box` and stricter tiny-overview safety gates.

    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Eligibility Gating).
    Inputs: `boxes` (sequence of `TextRemovalBox`), image size `w`/`h` (`work_px`), `eff_cfg`, `sw` (stroke width px), `is_pass2`, optional `gray`, `med_char_h`, `is_tiny_overview`.
    Outputs: List of `(box, is_single_char)` pairs sorted deterministically by `(y0, x0)`.
    """
    small_char_h = _spx("text_rm_small_char_h")
    eligible_pairs: List[Tuple[TextRemovalBox, bool]] = []
    for box in boxes:
        ok, is_single = should_erase_box(
            box, w, h, eff_cfg, stroke_w=sw, is_pass2=is_pass2, gray=gray, med_char_h=med_char_h
        )
        if not ok:
            continue
        if is_tiny_overview and (
            is_single
            or box.char_h < small_char_h
            or box.source == "upscale"
            or (not box.has_domain_token and not box.is_prose)
            or box.det_conf < 0.32
            or box.score < 0.72
        ):
            continue
        eligible_pairs.append((box, is_single))
    eligible_pairs.sort(key=lambda pair: (pair[0].y0, pair[0].x0))
    return eligible_pairs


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
    """Erase eligible text boxes from a schematic binary mask while strictly inventing zero foreground pixels.

    Estimates stroke/character scales, builds coarse YOLO symbol and IC-frame protection, skips symbol-overlapping hallucinations, and runs per-box surgical erasure.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-1 & Pass-2 Text Removal).
    Inputs: `binary` (foreground mask in `work_px`), `boxes` (`TextRemovalBox` sequence), optional `gray`/`bgr`/`extra_protect_mask`, scale hints (`min_wire_length`, `stroke_w`, `med_char_h_hint`), `cfg`, `is_pass2`.
    Outputs: `TextRemovalResult` containing `no_text_binary`, `bin_erase_mask`, `gray_erase_mask`, `erased_boxes`, and telemetry `stats`.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if not boxes or not np.any(bin_u8):
        return _empty_removal_result(bin_u8, boxes_in=len(boxes))

    eff_cfg = cfg if cfg is not None else OCRRecallConfig()
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else stroke_width(bin_u8)

    if med_char_h_hint is not None and med_char_h_hint >= 6.0:
        med_char_h = float(med_char_h_hint)
    else:
        char_hs = [b.char_h for b in boxes if (not b.is_prose) and 6.0 <= b.char_h <= 120.0]
        med_char_h = float(np.median(char_hs)) if char_hs else max(16.0, sw * 8.0)

    is_tiny_overview = (med_char_h < _spx("text_rm_tiny_overview_char_h")) and (len(boxes) >= 120)
    eligible_pairs = _select_eligible_removal_boxes(
        boxes, w, h, eff_cfg, sw=sw, is_pass2=is_pass2, gray=gray,
        med_char_h=med_char_h, is_tiny_overview=is_tiny_overview,
    )
    if not eligible_pairs:
        return _empty_removal_result(bin_u8, boxes_in=len(boxes))

    no_text_bin = bin_u8.copy()
    gray_erase_mask = np.zeros((h, w), dtype=np.uint8)
    yolo_symbols, frame_walls, symbol_boxes = _build_coarse_yolo_symbol_protection(gray, bin_u8, sw)
    erased_boxes: List[Tuple[int, int, int, int]] = []

    for box, is_single in eligible_pairs:
        if (
            symbol_boxes
            and (not box.is_red_ink)
            and _box_heavily_overlaps_symbol(
                box, symbol_boxes, is_domain_or_prose=(not is_single) and (box.has_domain_token or box.is_prose)
            )
        ):
            continue
        eb, eg = _erase_single_box(
            box, is_single_char=is_single, binary=bin_u8, no_text_bin=no_text_bin, gray=gray, bgr=bgr,
            gray_erase_mask=gray_erase_mask, yolo_symbols=yolo_symbols, frame_walls=frame_walls,
            extra_protect=extra_protect_mask, stroke_w=sw, min_wire_length=min_wire_length,
            enable_narrow_neck_cut=bool(eff_cfg.text_remover_enable_narrow_neck_cut),
            enable_gray_red_whitening=bool(eff_cfg.text_remover_enable_gray_red_whitening),
            is_tiny_overview=is_tiny_overview, is_pass2=is_pass2,
        )
        if eb > 0 or eg > 0:
            erased_boxes.append((box.x0, box.y0, box.x1, box.y1))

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
    """Check whether a Pass-2 box overlaps any Pass-1 box within an orientation-aware expanded margin.

    Guards against large Pass-2 boxes falsely matching tiny Pass-1 fragments via an unexpanded overlap check.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-2 Residual Text Verification).
    Inputs: `x0`/`y0`/`x1`/`y1` (candidate box in `work_px`), `pass1_boxes` (Pass-1 `(x0, y0, x1, y1)` rects), optional fixed `margin` in px.
    Outputs: `True` if the candidate matches any Pass-1 box with `>= 0.18` normalized expanded overlap; else `False`.
    """
    if not pass1_boxes:
        return False
    bw_a = max(1, x1 - x0)
    bh_a = max(1, y1 - y0)
    char_h_a = float(min(bw_a, bh_a))
    along_pad = int(margin) if margin is not None else min(40, max(8, int(round(0.55 * char_h_a))))
    cross_pad = int(margin) if margin is not None else min(6, max(2, int(round(0.10 * char_h_a))))
    box_orig = (x0, y0, bw_a, bh_a)
    area_a = float(bw_a * bh_a)
    for px0, py0, px1, py1 in pass1_boxes:
        pw1, ph1 = max(0, px1 - px0), max(0, py1 - py0)
        if pw1 <= 0 or ph1 <= 0:
            continue
        box_p1 = (px0, py0, pw1, ph1)
        mx, my = (along_pad, cross_pad) if pw1 >= ph1 else (cross_pad, along_pad)
        ew, eh = bw_a + 2 * mx, bh_a + 2 * my
        _, cov_exp, _ = iou_cover_xywh((x0 - mx, y0 - my, ew, eh), box_p1)
        if cov_exp <= 0.0:
            continue
        _, u_cov_a, _ = iou_cover_xywh(box_orig, box_p1)
        if area_a > 3.5 * float(pw1 * ph1) and u_cov_a < 0.12:
            continue
        if (cov_exp * float(ew * eh)) / area_a >= 0.18:
            return True
    return False


def _build_pass2_removal_boxes(
    recognized: Sequence[Tuple[Any, str, float, str]],
    no_text_bgr: Optional[np.ndarray],
    pass1_boxes: Sequence[Tuple[int, int, int, int]],
    w: int,
    h: int,
) -> List[TextRemovalBox]:
    """Convert Pass-2 recognized residual detections into classified `TextRemovalBox` instances.

    Stage: Stage 2 (Offline OCR & Text Removal — Pass-2 Residual Text Verification).
    Inputs: `recognized` (sequence of `(det, text, score, dir)` from `engine.recognize_boxes`), optional `no_text_bgr`, `pass1_boxes` rects, image dimensions `w`/`h` in `work_px`.
    Outputs: List of `TextRemovalBox` objects tagged with domain roles, red-ink status, and `overlaps_pass1`.
    """
    p2_boxes: List[TextRemovalBox] = []
    for det, txt, sc, tdir in recognized:
        bx, by, bw_b, bh_b = det.bbox
        x0, y0, x1, y1 = int(bx), int(by), int(bx + bw_b), int(by + bh_b)
        txt_s = (txt or "").strip()
        info = classify_text_token(txt_s) if (txt_s and not det.is_prose) else {"role": "other", "comp_hint": None}
        role = str(info.get("role", "other"))
        has_dom = role != "other"
        is_red = bool(no_text_bgr is not None and _is_red_ink_bbox(no_text_bgr, x0, y0, x1, y1, src_w=w, src_h=h))
        p2_boxes.append(
            TextRemovalBox(
                x0=x0, y0=y0, x1=x1, y1=y1,
                raw_text=txt_s, score=float(sc), det_conf=float(det.confidence),
                direction=str(tdir or det.orientation or "H"), source="pass2_yolo",
                is_prose=bool(det.is_prose), is_red_ink=is_red,
                has_domain_token=has_dom, domain_roles=(role,) if has_dom else (),
                has_hinted_value=bool(role == "value" and info.get("comp_hint") is not None),
                overlaps_pass1=_box_overlaps_any_pass1(x0, y0, x1, y1, pass1_boxes),
            )
        )
    return p2_boxes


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
    """Run closed-loop Pass-2 detection, recognition, and surgical cleaning on residual schematic text.

    Re-runs `YOLOv11n-Text` on `no_text_gray` (skipping tiny-font dense overviews), exits early if zero boxes remain, and removes verified residuals via `remove_text_from_schematic`.
    Stage: Stage 2 (Offline OCR & Text Removal — Closed-Loop Pass-2 Residual Cleaning).
    Inputs: `no_text_gray`/`no_text_binary` (Pass-1 cleaned `work_px` images), optional `no_text_bgr`, `pass1_boxes` rects, `min_wire_length`, `stroke_w`, `cfg`.
    Outputs: `(TextRemovalResult, telemetry)` where `telemetry` reports `pass2_ran`, `pass2_detected`, `pass2_cleaned`, and `pass2_pixels_cleaned`.
    """
    bin_u8 = np.where(no_text_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    empty_res = _empty_removal_result(bin_u8)
    telem: Dict[str, Any] = {
        "pass2_ran": False,
        "pass2_detected": 0,
        "pass2_cleaned": 0,
        "pass2_pixels_cleaned": 0,
    }
    if no_text_gray is None or no_text_gray.size == 0 or not np.any(bin_u8):
        return empty_res, telem

    pass1_med_char_h: Optional[float] = None
    if pass1_boxes:
        p1_hs = [float(min(px1 - px0, py1 - py0)) for px0, py0, px1, py1 in pass1_boxes if px1 > px0 and py1 > py0]
        if p1_hs:
            pass1_med_char_h = float(np.median(p1_hs))
        if len(p1_hs) >= 120 and pass1_med_char_h is not None and pass1_med_char_h < 15.0:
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

    p2_boxes = _build_pass2_removal_boxes(recognized, no_text_bgr, pass1_boxes, w, h)
    res = remove_text_from_schematic(
        bin_u8, p2_boxes, gray=no_text_gray, bgr=no_text_bgr,
        min_wire_length=min_wire_length, stroke_w=stroke_w, cfg=eff_cfg,
        is_pass2=True, med_char_h_hint=pass1_med_char_h,
    )
    telem["pass2_cleaned"] = len(res.erased_boxes)
    telem["pass2_pixels_cleaned"] = int(res.stats.get("bin_pixels_erased", 0)) + int(
        res.stats.get("gray_extra_pixels", 0)
    )
    return res, telem


__all__ = [
    "TextRemovalBox",
    "TextRemovalResult",
    "_build_local_external_wire_masks",
    "_make_diag_kernel",
    "is_plus_cross_cc",
    "is_symbol_gibberish",
    "remove_text_from_schematic",
    "should_erase_box",
    "verify_and_clean_residual_text_pass2",
]
