"""External port label grammar, normalization, local OCR micro-crops, and Voronoi matching.

Rank-1 leaf module in the ``backend/recognition/ports/`` DAG (zero imports from
``nn_ports``, ``legacy_ports``, ``vision_model``, ``layers``, or ``pipeline``).
Delegates component RefDes/value/part-number classification to
``backend.ocr.classify.classify_text_token`` and lazily imports native OCR /
``electronics_ocr`` only when local micro-crop OCR is actually invoked.
"""

from __future__ import annotations

import logging
import math
import re
from typing import List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.ocr.classify import classify_text_token
from backend.recognition.core.vector_graph import AnnotatedTextToken

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Port Label Grammar & Normalization Constants
# ---------------------------------------------------------------------------

# Universal global power/ground rail names that may repeat across distinct ports
# without unique _1/_2 SPICE suffix disambiguation.
_GLOBAL_PORT_NAMES: Set[str] = {
    "GND",
    "0",
    "EARTH",
    "VCC",
    "VDD",
    "VEE",
    "VSS",
    "+B",
    "-B",
    "B+",
    "B-",
}

# Generic power/ground rail syntax (+B, -B, +B1, +BR, B+, VCC, VDD, VEE, VSS, GND, EARTH)
_POWER_RAIL_RE = re.compile(
    r"^(?:[+-]B[A-Z0-9]{0,4}|B[+-]|VCC|VDD|VEE|VSS|GND|EARTH)$",
    re.IGNORECASE,
)

# Minimal universal electronics I/O & test-point tags (accepted even on un-posted boundary wires)
_CORE_IO_TAGS: Set[str] = {
    "IN",
    "OUT",
    "INPUT",
    "OUTPUT",
    "GND",
    "EARTH",
    "VCC",
    "VDD",
    "VEE",
    "VSS",
    "ANT",
    "TP",
    "AC",
    "DC",
    "RF",
    "IF",
    "AF",
    "AUDIO",
    "VIDEO",
    "CLK",
    "RST",
    "AUX",
    "MIC",
    "LINE",
    "SPK",
    "PRE",
    "MAIN",
    "MONO",
    "STEREO",
    "E",
    "G",
    "L",
    "R",
}

# Universal component RefDes pattern (strictly standard IEEE/IEC RefDes prefixes)
_COMPONENT_REFDES_RE = re.compile(
    r"^(?:[RCQLDTUYZFX]\d{1,4}[A-Z]?|(?:VR|TR|IC|SW|CF|ZD|CR|RV|VC|TC)\d{1,4}[A-Z]?)$",
    re.IGNORECASE,
)
_COMPONENT_REFDES_PREFIXES: Set[str] = {
    "R", "C", "Q", "L", "D", "T", "U", "Y", "Z", "F", "X",
    "VR", "TR", "IC", "SW", "CF", "ZD", "CR", "RV", "VC", "TC",
}
_VOLTAGE_CALLOUT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?\s*V$", re.IGNORECASE)
_DECIMAL_VAL_RE = re.compile(r"^[+-]?\d*\.\d+$")

# Valid alphanumeric connector / board terminal IDs (N901, J301, P14, TP1, CN2, K1)
_TERMINAL_ID_RE = re.compile(
    r"^(?:N\d{2,4}|J\d{2,4}|P\d{1,3}|TP\d{1,3}|CN\d{1,3}|K\d{1,3})$",
    re.IGNORECASE,
)
_BARE_PIN_NUM_RE = re.compile(r"^(\d{1,3})$")
_IMPEDANCE_UNIT_RE = re.compile(r"^(300|75|50|600)\s*(?:Ω|Ω|OHM|OHMS)$", re.IGNORECASE)
_TP_TOKEN_RE = re.compile(r"^T\.?\s*P\.?(?:\s*\d{1,3})?$", re.IGNORECASE)

# Short board-terminal alphanumeric tags (e.g. A1, B1, E1, M1, P1) excluding standard RefDes prefixes
_SHORT_PORT_ALNUM_RE = re.compile(r"^[ABEHMNPVWXY]\d$", re.IGNORECASE)

# Units and common English schematic prose words never accepted as standalone signal tags
_SI_UNIT_WORDS: Set[str] = {
    "V", "K", "M", "P", "U", "F", "H", "W", "A", "R",
    "OHM", "OHMS", "KHZ", "MHZ", "GHZ", "PF", "NF", "UF", "MH", "UH", "MA", "MV", "KV", "DB", "HZ",
}
_SHORT_PORT_REJECT_WORDS: Set[str] = _SI_UNIT_WORDS | {
    "OR", "TO", "BY", "OF", "AT", "ON", "NO", "NC", "OK", "IS", "AS", "AN", "IF",
    "OFF", "SEE", "FIG", "ALL", "USE", "FOR", "THE", "AND", "NOT", "MAX", "MIN", "TYP", "NOTE",
    "DC", "AC", "GND", "VCC", "VDD", "VEE", "VSS",
}
_SINGLE_CHAR_PORT_ALLOWED: Set[str] = {"A", "E", "G", "H", "L", "N", "R", "V", "W", "Y"}


def _is_global_port_name(name: str) -> bool:
    up = (name or "").strip().upper()
    return up in _GLOBAL_PORT_NAMES or bool(_POWER_RAIL_RE.fullmatch(up))


def _is_tp_token_text(raw_text: str) -> bool:
    """Return True if ``raw_text`` is an explicit test-point tag (``TP``, ``T.P.``, ``TP1``)."""
    cleaned = re.sub(r"\s+", " ", (raw_text or "").strip()).strip(".,:;()[]{}\"'`~|\\")
    return bool(cleaned and _TP_TOKEN_RE.fullmatch(cleaned))


def _is_rejected_component_token(
    compact: str,
    *,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> bool:
    """Return True if ``compact`` is a component RefDes, value, voltage callout, or part number.

    Delegates part-number / value / RefDes classification to ``backend.ocr.classify.classify_text_token``.
    """
    if not compact:
        return True
    if _VOLTAGE_CALLOUT_RE.fullmatch(compact) or _DECIMAL_VAL_RE.fullmatch(compact):
        return True
    if _COMPONENT_REFDES_RE.fullmatch(compact):
        return True

    # Allow bare pin numbers (1..99, 0, 300, 75) to be judged by the pin-number rule
    # even though E24 values like "27"/"47"/"300" also classify as bare-int values.
    if _BARE_PIN_NUM_RE.fullmatch(compact):
        return False
    if allow_bare_impedance and _IMPEDANCE_UNIT_RE.fullmatch(compact):
        return False
    if _TERMINAL_ID_RE.fullmatch(compact):
        return False

    info = classify_text_token(compact)
    role = info.get("role", "other")
    hint = info.get("comp_hint")
    extra = info.get("extra") or {}

    if role == "part_number":
        return True
    if role == "value":
        if extra.get("is_bare_e24") and compact.isdigit():
            return False
        return True
    if role in ("refdes", "multi_refdes"):
        # Allow un-numbered signal word "ANT" and short alphanumeric terminal tags like "B1"
        if hint == "antenna" and not any(ch.isdigit() for ch in compact):
            return False
        if allow_short_terminal_tag and _SHORT_PORT_ALNUM_RE.fullmatch(compact):
            return False
        return True
    return False


def _is_valid_signal_tag(tag_raw: str) -> bool:
    """Return True if ``tag_raw`` is a clean short alphabetic/dotted/hyphenated signal tag."""
    t = tag_raw.strip().upper()
    if not t:
        return False
    parts = [p for p in re.split(r"[\s.\-]+", t) if p]
    if not parts or len(parts) > 2:
        return False
    if any(not p.isalpha() for p in parts):
        return False
    joined = "".join(parts)
    if not (2 <= len(joined) <= 6):
        return False
    if joined in _SHORT_PORT_REJECT_WORDS or any(p in _SHORT_PORT_REJECT_WORDS for p in parts if len(p) >= 2):
        return False
    if _is_rejected_component_token(joined, allow_bare_impedance=False, allow_short_terminal_tag=False):
        return False
    return True


def _sanitize_spice_label(text: str) -> str:
    """Produce a compact whitespace-free SPICE/LTspice-safe label name."""
    s = text.strip().upper()
    s = s.replace("Ω", "OHM").replace("Ω", "OHM")
    # Convert interior hyphens between word parts (e.g. "AM-EXT" -> "AM_EXT") while keeping rail signs (+B/-B/B+)
    s = re.sub(r"(?<=[A-Z0-9])-(?=[A-Z0-9])", "_", s)
    s = re.sub(r"[^A-Z0-9_+-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _normalize_port_label(
    raw_text: str,
    *,
    allow_single_letter_ground: bool = True,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Parse raw OCR text near a terminal post or boundary wire into ``(pin_number, clean_label_name)``.

    Returns ``(None, None)`` if the text looks like a component RefDes, value,
    part number, DC voltage, or noise.
    """
    if not raw_text:
        return None, None
    cleaned = re.sub(r"\s+", " ", raw_text.strip())
    cleaned = cleaned.strip(".,:;()[]{}\"'`~|\\")
    if not cleaned:
        return None, None

    # Universal test-point notation: "T.P. 31" / "TP 31" / "T.P.31"
    m_tp = re.match(r"^T\.?\s*P\.?\s*(\d{1,3})$", cleaned, re.IGNORECASE)
    if m_tp:
        num = m_tp.group(1)
        return num, f"TP_{num}"

    # Explicit RF/audio characteristic impedance label (e.g. "300Ω", "75Ω") when requested
    if allow_bare_impedance:
        m_imp = _IMPEDANCE_UNIT_RE.fullmatch(cleaned)
        if m_imp:
            num = m_imp.group(1)
            return num, f"ANT_{num}"

    compact = cleaned.replace(" ", "")

    # Power rail patterns: +B, -B, +B1, +BR, B+, VCC, VDD, VEE, VSS, GND, EARTH
    if " " not in cleaned and _POWER_RAIL_RE.fullmatch(compact):
        up = compact.upper()
        return None, ("GND" if up == "EARTH" else up)

    # Reject component values, RefDes, DC voltages, and semiconductor/IC part numbers
    if _is_rejected_component_token(
        compact,
        allow_bare_impedance=allow_bare_impedance,
        allow_short_terminal_tag=allow_short_terminal_tag,
    ):
        return None, None

    # Bare terminal number: 1..99 (or 300/75 for antenna posts); reject leading-zero fragments ("047").
    m_num = _BARE_PIN_NUM_RE.fullmatch(compact)
    if m_num:
        num_str = m_num.group(1)
        if len(num_str) > 1 and num_str.startswith("0"):
            return None, None
        val = int(num_str)
        if 1 <= val <= 99:
            return num_str, f"PIN_{num_str}"
        if allow_bare_impedance and val in (300, 75):
            return num_str, f"ANT_{num_str}"
        if val == 0:
            return "0", "PIN_0"
        return None, None

    # Alphanumeric terminal ID: N901..N999, J301, P14, TP1
    if " " not in cleaned and _TERMINAL_ID_RE.fullmatch(compact):
        up = compact.upper()
        return up, up

    # Generic compound: "<num> <TAG>" or "<TAG> <num>" (e.g. "25 S.MET", "26 MUT", "MUT 27")
    m_num_tag = re.match(r"^(\d{1,2})\s+([A-Z][A-Z0-9.\-]{0,7})$", cleaned, re.IGNORECASE)
    if m_num_tag:
        num_str, tag_raw = m_num_tag.group(1), m_num_tag.group(2).upper()
        if not (len(num_str) > 1 and num_str.startswith("0")) and not _is_rejected_component_token(
            tag_raw, allow_bare_impedance=False, allow_short_terminal_tag=False
        ):
            tag_key = tag_raw.replace(".", "")
            if tag_key in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_raw)):
                return num_str, f"{num_str}_{_sanitize_spice_label(tag_key)}"
            if tag_key not in _SI_UNIT_WORDS:
                return num_str, f"PIN_{num_str}"

    m_tag_num = re.match(r"^([A-Z][A-Z0-9.\-]{1,7})\s+(\d{1,2})$", cleaned, re.IGNORECASE)
    if m_tag_num:
        tag_raw, num_str = m_tag_num.group(1).upper(), m_tag_num.group(2)
        if not (len(num_str) > 1 and num_str.startswith("0")) and not _is_rejected_component_token(
            tag_raw, allow_bare_impedance=False, allow_short_terminal_tag=False
        ):
            tag_key = tag_raw.replace(".", "")
            if tag_key not in _COMPONENT_REFDES_PREFIXES and (
                tag_key in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_raw))
            ):
                return num_str, f"{_sanitize_spice_label(tag_key)}_{num_str}"

    # Generic fused "<num><TAG>" or "<TAG><num>" without space
    if " " not in cleaned:
        m_fused1 = re.fullmatch(r"(\d{1,2})([A-Z]{2,5})", compact, re.IGNORECASE)
        if m_fused1:
            num_str, tag_k = m_fused1.group(1), m_fused1.group(2).upper()
            if not (len(num_str) > 1 and num_str.startswith("0")) and (
                tag_k in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_k))
            ):
                return num_str, f"{num_str}_{tag_k}"
        m_fused2 = re.fullmatch(r"([A-Z]{2,5})(\d{1,2})", compact, re.IGNORECASE)
        if m_fused2:
            tag_k, num_str = m_fused2.group(1).upper(), m_fused2.group(2)
            if (
                not (len(num_str) > 1 and num_str.startswith("0"))
                and tag_k not in _COMPONENT_REFDES_PREFIXES
                and (tag_k in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_k)))
            ):
                return num_str, f"{tag_k}_{num_str}"

    up_sp = cleaned.upper()
    up_ns = compact.upper().replace(".", "")

    # Universal core I/O & ground tags
    if up_sp in _CORE_IO_TAGS or up_ns in _CORE_IO_TAGS:
        if len(up_ns) == 1:
            if not allow_single_letter_ground:
                return None, None
            if up_ns in ("G", "E", "L", "R"):
                return (up_ns if up_ns == "G" else None), up_ns
            return None, None
        return None, _sanitize_spice_label(up_ns if up_ns == "TP" else up_sp)

    # Generic short signal/terminal labels beside confirmed terminal posts
    if allow_short_terminal_tag:
        if " " not in cleaned:
            if len(up_ns) == 1 and up_ns in _SINGLE_CHAR_PORT_ALLOWED:
                return (up_ns if up_ns == "G" else None), up_ns
            if _SHORT_PORT_ALNUM_RE.fullmatch(up_ns):
                return None, up_ns
        if _is_valid_signal_tag(cleaned):
            return None, _sanitize_spice_label(cleaned)

    return None, None


# ---------------------------------------------------------------------------
# Local Native OCR Micro-Crop + electronics_ocr Single-Digit Fallback
# ---------------------------------------------------------------------------


def _run_local_port_ocr(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    stroke_w: float,
    *,
    is_strip_terminal: bool = False,
) -> List[Tuple[str, float, float, float]]:
    """Run padded native-scale local OCR + ``electronics_ocr`` on a tight neighborhood around ``(cx, cy)``.

    Returns list of ``(text, score, global_cx, global_cy)``.
    """
    h, w = gray.shape[:2]
    rad_base = max(68, int(round(r * 6.0)))
    left_ext = right_ext = top_ext = bot_ext = rad_base

    if len(wire_dirs) == 1:
        wd = wire_dirs[0]
        opp_ext = max(160, int(round(r * 13.5))) if is_strip_terminal else max(112, int(round(r * 9.5)))
        near_ext = max(62, int(round(r * 2.2))) if is_strip_terminal else rad_base
        if wd == "R":
            left_ext, right_ext = opp_ext, near_ext
        elif wd == "L":
            right_ext, left_ext = opp_ext, near_ext
        elif wd == "B":
            top_ext, bot_ext = opp_ext, near_ext
        elif wd == "T":
            bot_ext, top_ext = opp_ext, near_ext

    x0 = max(0, int(math.floor(cx - left_ext)))
    x1 = min(w, int(math.ceil(cx + right_ext)))
    y0 = max(0, int(math.floor(cy - top_ext)))
    y1 = min(h, int(math.ceil(cy + bot_ext)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []

    crop_g = gray[y0:y1, x0:x1].copy()
    lcx = int(round(cx - x0))
    lcy = int(round(cy - y0))
    bg_fill = int(round(float(np.percentile(crop_g, 88))))
    erase_r = int(math.ceil(r + max(2.0, stroke_w * 0.9)))
    cv2.circle(crop_g, (lcx, lcy), erase_r, bg_fill, -1)
    if dotted_mask is not None and dotted_mask.shape[:2] == gray.shape[:2]:
        dm_sub = dotted_mask[y0:y1, x0:x1] > 0
        if np.any(dm_sub):
            crop_g[dm_sub] = bg_fill

    # Remove long straight wires from crop copy so detector & electronics_ocr see crisp isolated digits
    sub_bin_crop = (bin_u8[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    cv2.circle(sub_bin_crop, (lcx, lcy), erase_r, 0, -1)
    if dotted_mask is not None and dotted_mask.shape[:2] == gray.shape[:2]:
        sub_bin_crop[dotted_mask[y0:y1, x0:x1] > 0] = 0
    wl_clean = max(28, int(round(r * 2.8)))
    h_wire_m = cv2.morphologyEx(sub_bin_crop, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wl_clean, 1)))
    v_wire_m = cv2.morphologyEx(sub_bin_crop, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wl_clean)))
    wire_erase_m = cv2.dilate(cv2.bitwise_or(h_wire_m, v_wire_m), np.ones((3, 3), dtype=np.uint8))
    crop_g_clean = crop_g.copy()
    crop_g_clean[wire_erase_m > 0] = bg_fill

    # Upscale small crops so tiny 10-18px pin numbers sit in the detector's sweet spot
    scale = 2.0 if r < 16.0 else 1.0
    crop_scaled = (
        cv2.resize(crop_g_clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if scale > 1.01
        else crop_g_clean
    )
    crop_bgr = cv2.cvtColor(crop_scaled, cv2.COLOR_GRAY2BGR)

    raw_res = None
    try:
        from backend.ocr.engine import _get_ocr_engine, _pad_crop_for_native_ocr

        ocr = _get_ocr_engine()
        padded = _pad_crop_for_native_ocr(crop_bgr, min_side=64)
        raw_res, _ = ocr(padded)
    except Exception:
        raw_res = None

    results: List[Tuple[str, float, float, float]] = []
    min_rim_dist = r + max(5.0, stroke_w * 1.2)
    if raw_res:
        for item in raw_res:
            if not item or len(item) < 3:
                continue
            pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
            if not txt or score < 0.35 or txt == "0":
                continue
            xs = [float(p[0]) / scale for p in pts]
            ys = [float(p[1]) / scale for p in pts]
            gx = x0 + 0.5 * (min(xs) + max(xs))
            gy = y0 + 0.5 * (min(ys) + max(ys))
            if math.hypot(gx - cx, gy - cy) < min_rim_dist:
                continue
            if is_strip_terminal and len(wire_dirs) == 1 and len(txt) <= 1:
                wd_c = wire_dirs[0]
                if (
                    (wd_c == "R" and gx > cx + r)
                    or (wd_c == "L" and gx < cx - r)
                    or (wd_c == "B" and gy > cy + r)
                    or (wd_c == "T" and gy < cy - r)
                ):
                    continue
            results.append((txt, score, gx, gy))

    # Isolated-glyph fallback via electronics_ocr for single digits ('1'..'9', 'G', 'E')
    has_valid_port_tok = any(_normalize_port_label(t[0])[1] is not None for t in results)
    if not has_valid_port_tok:
        try:
            from backend.ocr.electronics_ocr import (
                is_electronics_ocr_available,
                recognize_general_ocr_crops,
            )

            if is_electronics_ocr_available():
                sub_glyph = cv2.bitwise_and(sub_bin_crop, cv2.bitwise_not(wire_erase_m))
                dil = cv2.dilate(
                    sub_glyph,
                    cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, int(round(r * 0.75))), 3)),
                )
                n_c, _, st, ct = cv2.connectedComponentsWithStats(dil, connectivity=8)
                glyph_crops: List[Tuple[np.ndarray, float, float, float]] = []
                min_glyph_h = max(7, int(round(r * 0.65)))
                for ci in range(1, n_c):
                    gx0 = int(st[ci, cv2.CC_STAT_LEFT])
                    gy0 = int(st[ci, cv2.CC_STAT_TOP])
                    gbw = int(st[ci, cv2.CC_STAT_WIDTH])
                    gbh = int(st[ci, cv2.CC_STAT_HEIGHT])
                    if not (
                        min_glyph_h <= gbh <= max(52, int(round(r * 4.0)))
                        and 3 <= gbw <= max(140, int(round(r * 9.0)))
                    ):
                        continue
                    gcx = float(ct[ci][0])
                    gcy = float(ct[ci][1])
                    d_c = math.hypot(gcx - lcx, gcy - lcy)
                    if d_c < min_rim_dist or d_c > max(58.0, r * 5.0):
                        continue
                    pad_g = 4
                    cx0 = max(0, gx0 - pad_g)
                    cy0 = max(0, gy0 - pad_g)
                    cx1 = min(crop_g_clean.shape[1], gx0 + gbw + pad_g)
                    cy1 = min(crop_g_clean.shape[0], gy0 + gbh + pad_g)
                    gpatch = crop_g_clean[cy0:cy1, cx0:cx1]
                    if gpatch.size == 0:
                        continue
                    gpatch_pad = cv2.copyMakeBorder(gpatch, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=bg_fill)
                    glyph_crops.append((gpatch_pad, d_c, x0 + gcx, y0 + gcy))

                glyph_crops.sort(key=lambda t: t[1])
                glyph_crops = glyph_crops[:6]
                if glyph_crops:
                    rec_out = recognize_general_ocr_crops([gc[0] for gc in glyph_crops], strip_borders=True)
                    retry_idxs: List[int] = []
                    for gi, ((txt_r, sc_r), (_, _, gx_c, gy_c)) in enumerate(zip(rec_out, glyph_crops)):
                        txt_s = str(txt_r).strip()
                        min_cc_sc = 0.82 if len(txt_s) <= 1 else 0.72
                        if txt_s and txt_s != "0" and float(sc_r) >= min_cc_sc:
                            results.append((txt_s, float(sc_r), gx_c, gy_c))
                        else:
                            retry_idxs.append(gi)
                    if retry_idxs:
                        rec_raw = recognize_general_ocr_crops(
                            [glyph_crops[gi][0] for gi in retry_idxs],
                            strip_borders=False,
                        )
                        for gi, (txt_r, sc_r) in zip(retry_idxs, rec_raw):
                            txt_s = str(txt_r).strip()
                            min_cc_sc = 0.84 if len(txt_s) <= 1 else 0.75
                            if txt_s and txt_s != "0" and float(sc_r) >= min_cc_sc:
                                _, _, gx_c, gy_c = glyph_crops[gi]
                                results.append((txt_s, float(sc_r), gx_c, gy_c))
        except Exception:
            _log.warning("port_labels._run_local_port_ocr: electronics_ocr fallback failed", exc_info=True)

    return results


def _match_label_for_terminal(
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    all_terminal_centers: Sequence[Tuple[float, float]],
    ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_tok_idxs: Set[int],
    gray: np.ndarray,
    bin_u8: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
    *,
    is_strip_terminal: bool,
    enable_local_ocr: bool,
    ocr_budget: List[int],
    claimed_tok_pts: Optional[List[Tuple[float, float]]] = None,
    symbol_px: float = 67.5,
) -> Tuple[Optional[str], Optional[str], str, float]:
    """Find and normalize the pin number / port label adjacent to terminal ``(cx, cy, r)``.

    Uses Voronoi nearest-terminal ownership + ``claimed_tok_idxs`` / ``claimed_tok_pts`` so
    adjacent posts never steal each other's pin numbers.
    Returns ``(pin_number, label_name, raw_text, confidence)``.
    """

    def _owned_by_other_terminal(tx: float, ty: float, d_self: float) -> bool:
        for ocx, ocy in all_terminal_centers:
            if abs(ocx - cx) < 1.0 and abs(ocy - cy) < 1.0:
                continue
            if math.hypot(tx - ocx, ty - ocy) < d_self * 0.86:
                return True
        return False

    claimed_tol = max(14.0, 0.27 * symbol_px)

    def _near_claimed_pt(tx: float, ty: float) -> bool:
        if not claimed_tok_pts:
            return False
        return any(math.hypot(tx - px, ty - py) <= claimed_tol for px, py in claimed_tok_pts)

    search_r = max(1.15 * symbol_px, r * 6.5)
    strip_r = max(2.65 * symbol_px, r * 14.0) if is_strip_terminal else search_r

    near_toks: List[Tuple[float, str, float, float, float, int, bool]] = []
    for tidx, tok in enumerate(ocr_tokens):
        if tidx in claimed_tok_idxs or tok.assigned_element_id is not None:
            continue
        if _near_claimed_pt(tok.cx, tok.cy):
            continue
        if tok.role in ("refdes", "part_number", "multi_refdes"):
            if not _TERMINAL_ID_RE.match(tok.text.strip()):
                continue
        if tok.role == "value" and tok.comp_hint in ("cap", "polcap", "varcap", "res", "varres", "ind", "crystal"):
            continue
        dx = tok.cx - cx
        dy = tok.cy - cy
        d = math.hypot(dx, dy)
        t_clean_g = tok.text.strip().upper()
        if d < r + max(4.0, stroke_w * 1.2) and len(t_clean_g) <= 1 and t_clean_g in ("0", "O", "C", "Q"):
            continue
        if _owned_by_other_terminal(tok.cx, tok.cy, d):
            continue
        is_val_tok = tok.role == "value" and t_clean_g not in ("300", "75")
        if d <= search_r:
            near_toks.append((d, tok.text, float(tok.score), tok.cx, tok.cy, tidx, is_val_tok))
        elif is_strip_terminal and len(wire_dirs) == 1 and d <= strip_r:
            wd = wire_dirs[0]
            if (
                (wd == "R" and dx < -r and abs(dy) <= max(56.0, r * 3.2))
                or (wd == "L" and dx > r and abs(dy) <= max(56.0, r * 3.2))
                or (wd == "B" and dy < -r and abs(dx) <= max(56.0, r * 3.2))
                or (wd == "T" and dy > r and abs(dx) <= max(56.0, r * 3.2))
            ):
                near_toks.append((d * 0.65, tok.text, float(tok.score), tok.cx, tok.cy, tidx, is_val_tok))

    def _pick_best(
        cands: List[Tuple[float, str, float, float, float, int, bool]],
    ) -> Tuple[Optional[str], Optional[str], str, float, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]:
        scored: List[
            Tuple[float, Optional[str], str, str, float, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]
        ] = []
        short_tag_max_d = strip_r if is_strip_terminal else max(0.80 * symbol_px, r * 5.2)

        for d, txt, sc, tx, ty, tidx, is_val_tok in cands:
            allow_short = d <= short_tag_max_d and sc >= 0.55
            pnum, lname = _normalize_port_label(txt, allow_short_terminal_tag=allow_short)
            if lname is not None:
                inside_bonus = 45.0 if (pnum is not None and d <= max(8.0, r * 0.65)) else 0.0
                t_up = txt.strip().upper().replace(".", "")
                is_core = (t_up in _CORE_IO_TAGS) or bool(_POWER_RAIL_RE.fullmatch(t_up))
                is_multi_tag = (not pnum) and (2 <= len(t_up) <= 6)
                num_bonus = 6.0 if (pnum is not None or is_core) else (4.0 if is_multi_tag else 0.0)
                val_pen = 8.0 if is_val_tok else 0.0
                rank = d + val_pen - inside_bonus - num_bonus - 10.0 * sc
                scored.append((rank, pnum, lname, txt, sc, d, (tidx,) if tidx >= 0 else (), ((tx, ty),)))

        n_c = len(cands)
        for i in range(n_c):
            d1, t1, s1, x1, y1, ti1, _ = cands[i]
            for j in range(i + 1, n_c):
                d2, t2, s2, x2, y2, ti2, _ = cands[j]
                if math.hypot(x1 - x2, y1 - y2) > max(1.55 * symbol_px, r * 7.2):
                    continue
                t1_c, t2_c = t1.strip().strip("()."), t2.strip().strip("().")
                if t1_c.isdigit() and t2_c.isdigit():
                    continue
                has_digit_part = t1_c.isdigit() or t2_c.isdigit()
                same_h_line = abs(y1 - y2) <= max(12.0, r * 0.85)
                if not has_digit_part and not same_h_line:
                    continue
                if abs(y1 - y2) <= max(20.0, r * 1.5):
                    comb = f"{t1} {t2}" if x1 <= x2 else f"{t2} {t1}"
                else:
                    comb = f"{t1} {t2}" if y1 <= y2 else f"{t2} {t1}"
                d_pair = min(d1, d2)
                pnum, lname = _normalize_port_label(
                    comb, allow_short_terminal_tag=(d_pair <= short_tag_max_d)
                )
                if lname is not None and not (pnum is not None and lname == f"PIN_{pnum}"):
                    sc_pair = 0.5 * (s1 + s2)
                    tids = tuple(t for t in (ti1, ti2) if t >= 0)
                    rank = d_pair - 40.0 - 10.0 * sc_pair
                    scored.append((rank, pnum, lname, comb, sc_pair, d_pair, tids, ((x1, y1), (x2, y2))))

        if not scored:
            return None, None, "", 0.0, 1e9, (), ()
        scored.sort(key=lambda t: t[0])
        _, pnum, lname, raw_t, sc, best_d, used_tids, used_pts = scored[0]
        return pnum, lname, raw_t, sc, best_d, used_tids, used_pts

    pnum, lname, raw_t, sc, best_d, used_tids, used_pts = _pick_best(near_toks)

    already_clean_pin = (
        lname is not None
        and sc >= 0.85
        and ((pnum is not None and best_d <= max(54.0, r * 4.8)) or best_d <= max(38.0, r * 3.8))
    )
    need_local = (
        (lname is None or (not already_clean_pin and best_d > max(38.0, r * 3.5)))
        and enable_local_ocr
        and ocr_budget[0] > 0
    )
    if need_local:
        ocr_budget[0] -= 1
        loc_hits = _run_local_port_ocr(
            gray,
            bin_u8,
            dotted_mask,
            cx,
            cy,
            r,
            wire_dirs,
            stroke_w,
            is_strip_terminal=is_strip_terminal,
        )
        if loc_hits:
            loc_cands = []
            for txt, lsc, gx, gy in loc_hits:
                d_loc = math.hypot(gx - cx, gy - cy)
                if _owned_by_other_terminal(gx, gy, d_loc) or _near_claimed_pt(gx, gy):
                    continue
                loc_cands.append((d_loc, txt, lsc, gx, gy, -1, False))
            if loc_cands:
                lpnum, llname, lraw, lsc, lbest_d, lused_tids, lused_pts = _pick_best(loc_cands + near_toks)
                is_weak_1d_override = (
                    lname is not None
                    and not pnum
                    and lpnum is not None
                    and len(lpnum) == 1
                    and lbest_d >= best_d - 10.0
                )
                if llname is not None and not is_weak_1d_override and (lname is None or lbest_d < best_d - 6.0):
                    pnum, lname, raw_t, sc, used_tids, used_pts = lpnum, llname, lraw, lsc, lused_tids, lused_pts

    for tid in used_tids:
        if tid >= 0:
            claimed_tok_idxs.add(tid)
    if claimed_tok_pts is not None and used_pts:
        claimed_tok_pts.extend(used_pts)

    return pnum, lname, raw_t, sc
