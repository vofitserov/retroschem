"""Stage 3 external port label grammar, normalization, local OCR micro-crops, and Voronoi matching.

Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
Rank-1 leaf module in the ``backend/recognition/ports/`` DAG (zero imports from
``nn_ports``, ``legacy_ports``, ``vision_model``, ``layers``, or ``pipeline``).
Delegates component RefDes/value/part-number classification to
``backend.ocr.classify.classify_text_token`` and lazily imports the native OCR
engine only when local micro-crop OCR is actually invoked.
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.ocr.classify import classify_text_token
from backend.recognition.core.vector_graph import AnnotatedTextToken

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
    """Check whether a port label is a global power/ground rail exempt from unique suffixing.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `name` candidate port label string.
    Outputs: `True` if `name` matches `_GLOBAL_PORT_NAMES` or `_POWER_RAIL_RE`, else `False`.
    """
    up = (name or "").strip().upper()
    return up in _GLOBAL_PORT_NAMES or bool(_POWER_RAIL_RE.fullmatch(up))


def _is_tp_token_text(raw_text: str) -> bool:
    """Check whether raw OCR text represents an explicit test-point tag (`TP`, `T.P.`, `TP1`).

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `raw_text` raw OCR string.
    Outputs: `True` if cleaned text matches `_TP_TOKEN_RE`, else `False`.
    """
    cleaned = re.sub(r"\s+", " ", (raw_text or "").strip()).strip(".,:;()[]{}\"'`~|\\")
    return bool(cleaned and _TP_TOKEN_RE.fullmatch(cleaned))


def _is_rejected_component_token(
    compact: str,
    *,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> bool:
    """Reject OCR strings that look like component RefDes, values, voltages, or part numbers.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `compact` whitespace-stripped token text, `allow_bare_impedance`, and `allow_short_terminal_tag` flags.
    Outputs: `True` if `compact` should be excluded as a component/voltage token, else `False`.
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
    """Validate whether a short alphabetic, dotted, or hyphenated string is a clean signal tag.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `tag_raw` raw signal tag text.
    Outputs: `True` if `tag_raw` has 1–2 alpha parts (2–6 chars total) outside stop-words and component patterns.
    """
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
    """Normalize a port label into a compact whitespace-free SPICE/LTspice-safe identifier.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `text` raw or partially normalized label string.
    Outputs: Uppercase SPICE-safe label preserving rail signs (`+`/`-`) and replacing disallowed chars with `_`.
    """
    s = text.strip().upper()
    s = s.replace("Ω", "OHM").replace("Ω", "OHM")
    # Convert interior hyphens between word parts (e.g. "AM-EXT" -> "AM_EXT") while keeping rail signs (+B/-B/B+)
    s = re.sub(r"(?<=[A-Z0-9])-(?=[A-Z0-9])", "_", s)
    s = re.sub(r"[^A-Z0-9_+-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _parse_compound_pin_tag(
    cleaned: str,
    compact: str,
    *,
    allow_short_terminal_tag: bool,
) -> Optional[Tuple[str, str]]:
    """Parse spaced or fused `<num> <TAG>` and `<TAG> <num>` port strings into `(pin_num, label)`.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `cleaned` whitespace-normalized string, `compact` spaceless string, and `allow_short_terminal_tag` flag.
    Outputs: `(pin_num, spice_label)` tuple if a valid compound pin+tag matched, else `None`.
    """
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
    return None


def _normalize_port_label(
    raw_text: str,
    *,
    allow_single_letter_ground: bool = True,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Parse and normalize raw OCR text adjacent to a terminal post or boundary wire.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `raw_text` OCR string plus `allow_single_letter_ground`, `allow_bare_impedance`, and `allow_short_terminal_tag` flags.
    Outputs: `(pin_number, clean_label_name)` tuple, or `(None, None)` for rejected component/noise text.
    """
    if not raw_text:
        return None, None
    cleaned = re.sub(r"\s+", " ", raw_text.strip()).strip(".,:;()[]{}\"'`~|\\")
    if not cleaned:
        return None, None

    m_tp = re.match(r"^T\.?\s*P\.?\s*(\d{1,3})$", cleaned, re.IGNORECASE)
    if m_tp:
        num = m_tp.group(1)
        return num, f"TP_{num}"

    if allow_bare_impedance:
        m_imp = _IMPEDANCE_UNIT_RE.fullmatch(cleaned)
        if m_imp:
            num = m_imp.group(1)
            return num, f"ANT_{num}"

    compact = cleaned.replace(" ", "")
    if " " not in cleaned and _POWER_RAIL_RE.fullmatch(compact):
        up = compact.upper()
        return None, ("GND" if up == "EARTH" else up)

    if _is_rejected_component_token(
        compact,
        allow_bare_impedance=allow_bare_impedance,
        allow_short_terminal_tag=allow_short_terminal_tag,
    ):
        return None, None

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
        return ("0", "PIN_0") if val == 0 else (None, None)

    if " " not in cleaned and _TERMINAL_ID_RE.fullmatch(compact):
        up = compact.upper()
        return up, up

    compound = _parse_compound_pin_tag(cleaned, compact, allow_short_terminal_tag=allow_short_terminal_tag)
    if compound is not None:
        return compound

    up_sp = cleaned.upper()
    up_ns = compact.upper().replace(".", "")
    if up_sp in _CORE_IO_TAGS or up_ns in _CORE_IO_TAGS:
        if len(up_ns) == 1:
            if not allow_single_letter_ground or up_ns not in ("G", "E", "L", "R"):
                return None, None
            return (up_ns if up_ns == "G" else None), up_ns
        return None, _sanitize_spice_label(up_ns if up_ns == "TP" else up_sp)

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
# Local Native OCR Micro-Crop & Voronoi Terminal Label Matching
# ---------------------------------------------------------------------------

_PortTokenCand = Tuple[float, str, float, float, float, int, bool]


def _prepare_local_port_crop(
    gray: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    stroke_w: float,
    *,
    is_strip_terminal: bool,
) -> Optional[Tuple[np.ndarray, int, int, float]]:
    """Build an erased, optionally 2x-upscaled BGR neighborhood crop around a terminal post.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `gray` and optional `dotted_mask` in `work_px`, terminal `(cx, cy, r)`, `wire_dirs`, `stroke_w`, and `is_strip_terminal`.
    Outputs: `(crop_bgr, x0, y0, scale)` with `work_px` crop origin `(x0, y0)`, or `None` if crop is `< 16x16`.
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
        return None

    crop_g = gray[y0:y1, x0:x1].copy()
    bg_fill = int(round(float(np.percentile(crop_g, 88))))
    erase_r = int(math.ceil(r + max(2.0, stroke_w * 0.9)))
    cv2.circle(crop_g, (int(round(cx - x0)), int(round(cy - y0))), erase_r, bg_fill, -1)
    if dotted_mask is not None and dotted_mask.shape[:2] == gray.shape[:2]:
        dm_sub = dotted_mask[y0:y1, x0:x1] > 0
        if np.any(dm_sub):
            crop_g[dm_sub] = bg_fill

    scale = 2.0 if r < 16.0 else 1.0
    crop_scaled = (
        cv2.resize(crop_g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if scale > 1.01
        else crop_g
    )
    return cv2.cvtColor(crop_scaled, cv2.COLOR_GRAY2BGR), x0, y0, scale


def _filter_local_port_ocr_hits(
    raw_res: Optional[Sequence[Sequence[object]]],
    x0: int,
    y0: int,
    scale: float,
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    stroke_w: float,
    *,
    is_strip_terminal: bool,
) -> List[Tuple[str, float, float, float]]:
    """Convert raw local OCR detections to global `work_px` coordinates and filter rim/noise hits.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `raw_res` OCR engine output, crop origin `(x0, y0)`, `scale`, terminal `(cx, cy, r)`, `wire_dirs`, `stroke_w`, and `is_strip_terminal`.
    Outputs: List of `(text, score, global_cx, global_cy)` tuples in `work_px`.
    """
    if not raw_res:
        return []
    results: List[Tuple[str, float, float, float]] = []
    min_rim_dist = r + max(5.0, stroke_w * 1.2)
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
    return results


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
    """Run padded native-scale local OCR on an erased neighborhood crop around a terminal post.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `gray`, unused `bin_u8`, optional `dotted_mask` (`work_px`), terminal `(cx, cy, r)`, `wire_dirs`, `stroke_w`, and `is_strip_terminal`.
    Outputs: List of `(text, score, global_cx, global_cy)` tuples in `work_px`.
    """
    del bin_u8
    prepared = _prepare_local_port_crop(
        gray, dotted_mask, cx, cy, r, wire_dirs, stroke_w, is_strip_terminal=is_strip_terminal
    )
    if prepared is None:
        return []
    crop_bgr, x0, y0, scale = prepared

    raw_res = None
    try:
        from backend.ocr.engine import _get_ocr_engine, _pad_crop_for_native_ocr

        ocr = _get_ocr_engine()
        padded = _pad_crop_for_native_ocr(crop_bgr, min_side=64)
        raw_res, _ = ocr(padded)
    except Exception:
        raw_res = None

    return _filter_local_port_ocr_hits(
        raw_res, x0, y0, scale, cx, cy, r, wire_dirs, stroke_w, is_strip_terminal=is_strip_terminal
    )


def _owned_by_other_terminal(
    tx: float,
    ty: float,
    d_self: float,
    cx: float,
    cy: float,
    all_terminal_centers: Sequence[Tuple[float, float]],
) -> bool:
    """Test whether a token point belongs to a closer rival terminal under Voronoi ownership.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: Token center `(tx, ty)`, distance `d_self`, own terminal `(cx, cy)`, and `all_terminal_centers` in `work_px`.
    Outputs: `True` if another terminal is closer than `0.86 * d_self`, else `False`.
    """
    for ocx, ocy in all_terminal_centers:
        if abs(ocx - cx) < 1.0 and abs(ocy - cy) < 1.0:
            continue
        if math.hypot(tx - ocx, ty - ocy) < d_self * 0.86:
            return True
    return False


def _near_claimed_pt(
    tx: float,
    ty: float,
    claimed_tok_pts: Optional[Sequence[Tuple[float, float]]],
    claimed_tol: float,
) -> bool:
    """Test whether a token coordinate lies within tolerance of any previously claimed token point.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: Token center `(tx, ty)`, optional `claimed_tok_pts`, and distance threshold `claimed_tol` in `work_px`.
    Outputs: `True` if within `claimed_tol` of a claimed point, else `False`.
    """
    if not claimed_tok_pts:
        return False
    return any(math.hypot(tx - px, ty - py) <= claimed_tol for px, py in claimed_tok_pts)


def _collect_near_terminal_tokens(
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    all_terminal_centers: Sequence[Tuple[float, float]],
    ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_tok_idxs: Set[int],
    claimed_tok_pts: Optional[Sequence[Tuple[float, float]]],
    stroke_w: float,
    *,
    is_strip_terminal: bool,
    search_r: float,
    strip_r: float,
    claimed_tol: float,
) -> List[_PortTokenCand]:
    """Gather unclaimed, Voronoi-owned global OCR tokens within search range of a terminal post.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: Terminal `(cx, cy, r)`, `wire_dirs`, `all_terminal_centers`, `ocr_tokens`, claimed sets, `stroke_w`, and `work_px` radii (`search_r`, `strip_r`, `claimed_tol`).
    Outputs: List of `_PortTokenCand` tuples `(dist, text, score, tx, ty, tidx, is_val_tok)`.
    """
    near_toks: List[_PortTokenCand] = []
    for tidx, tok in enumerate(ocr_tokens):
        if tidx in claimed_tok_idxs or tok.assigned_element_id is not None:
            continue
        if _near_claimed_pt(tok.cx, tok.cy, claimed_tok_pts, claimed_tol):
            continue
        if tok.role in ("refdes", "part_number", "multi_refdes") and not _TERMINAL_ID_RE.match(tok.text.strip()):
            continue
        if tok.role == "value" and tok.comp_hint in ("cap", "polcap", "varcap", "res", "varres", "ind", "crystal"):
            continue
        dx, dy = tok.cx - cx, tok.cy - cy
        d = math.hypot(dx, dy)
        t_clean_g = tok.text.strip().upper()
        if d < r + max(4.0, stroke_w * 1.2) and len(t_clean_g) <= 1 and t_clean_g in ("0", "O", "C", "Q"):
            continue
        if _owned_by_other_terminal(tok.cx, tok.cy, d, cx, cy, all_terminal_centers):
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
    return near_toks


def _pick_best_terminal_token(
    cands: Sequence[_PortTokenCand],
    r: float,
    *,
    is_strip_terminal: bool,
    strip_r: float,
    symbol_px: float,
) -> Tuple[Optional[str], Optional[str], str, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]:
    """Normalize and rank nearby token candidates to choose the winning label for a terminal post.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: `cands` `_PortTokenCand` sequence, terminal radius `r`, `is_strip_terminal`, `strip_r`, and `symbol_px` in `work_px`.
    Outputs: `(pin_num, label_name, raw_text, score, used_tids, used_pts)` for the best match, or Nones/empty tuples.
    """
    scored: List[
        Tuple[float, Optional[str], str, str, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]
    ] = []
    short_tag_max_d = strip_r if is_strip_terminal else max(0.80 * symbol_px, r * 5.2)

    for d, txt, sc, tx, ty, tidx, is_val_tok in cands:
        allow_short = d <= short_tag_max_d and sc >= 0.55
        pnum, lname = _normalize_port_label(txt, allow_short_terminal_tag=allow_short)
        if lname is None:
            continue
        inside_bonus = 45.0 if (pnum is not None and d <= max(8.0, r * 0.65)) else 0.0
        t_up = txt.strip().upper().replace(".", "")
        is_core = (t_up in _CORE_IO_TAGS) or bool(_POWER_RAIL_RE.fullmatch(t_up))
        is_multi_tag = (not pnum) and (2 <= len(t_up) <= 6)
        num_bonus = 6.0 if (pnum is not None or is_core) else (4.0 if is_multi_tag else 0.0)
        val_pen = 8.0 if is_val_tok else 0.0
        rank = d + val_pen - inside_bonus - num_bonus - 10.0 * sc
        scored.append((rank, pnum, lname, txt, sc, (tidx,) if tidx >= 0 else (), ((tx, ty),)))

    if not scored:
        return None, None, "", 0.0, (), ()
    scored.sort(key=lambda t: t[0])
    _, pnum, lname, raw_t, sc, used_tids, used_pts = scored[0]
    return pnum, lname, raw_t, sc, used_tids, used_pts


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
    """Match and normalize the adjacent pin number or port label for a terminal post via global/local OCR.

    Stage: Stage 3 (Ports — Port Label Grammar & Local OCR).
    Inputs: Terminal `(cx, cy, r)`, `wire_dirs`, `all_terminal_centers`, `ocr_tokens`, mutable `claimed_tok_idxs`/`claimed_tok_pts`, `gray`/`bin_u8`/`dotted_mask` (`work_px`), `stroke_w`, `ocr_budget`, and `symbol_px`.
    Outputs: `(pin_number, label_name, raw_text, confidence)`; records claimed tokens and decrements `ocr_budget[0]` in place.
    """
    claimed_tol = max(14.0, 0.27 * symbol_px)
    search_r = max(1.15 * symbol_px, r * 6.5)
    strip_r = max(2.65 * symbol_px, r * 14.0) if is_strip_terminal else search_r

    near_toks = _collect_near_terminal_tokens(
        cx, cy, r, wire_dirs, all_terminal_centers, ocr_tokens, claimed_tok_idxs, claimed_tok_pts,
        stroke_w, is_strip_terminal=is_strip_terminal, search_r=search_r, strip_r=strip_r,
        claimed_tol=claimed_tol,
    )
    pnum, lname, raw_t, sc, used_tids, used_pts = _pick_best_terminal_token(
        near_toks, r, is_strip_terminal=is_strip_terminal, strip_r=strip_r, symbol_px=symbol_px
    )

    if lname is None and enable_local_ocr and ocr_budget[0] > 0:
        ocr_budget[0] -= 1
        loc_hits = _run_local_port_ocr(
            gray, bin_u8, dotted_mask, cx, cy, r, wire_dirs, stroke_w,
            is_strip_terminal=is_strip_terminal,
        )
        loc_cands: List[_PortTokenCand] = []
        for txt, lsc, gx, gy in loc_hits:
            d_loc = math.hypot(gx - cx, gy - cy)
            if _owned_by_other_terminal(gx, gy, d_loc, cx, cy, all_terminal_centers):
                continue
            if _near_claimed_pt(gx, gy, claimed_tok_pts, claimed_tol):
                continue
            loc_cands.append((d_loc, txt, lsc, gx, gy, -1, False))
        if loc_cands:
            lpnum, llname, lraw, lsc, lused_tids, lused_pts = _pick_best_terminal_token(
                loc_cands + near_toks, r,
                is_strip_terminal=is_strip_terminal, strip_r=strip_r, symbol_px=symbol_px,
            )
            if llname is not None:
                pnum, lname, raw_t, sc, used_tids, used_pts = lpnum, llname, lraw, lsc, lused_tids, lused_pts

    for tid in used_tids:
        if tid >= 0:
            claimed_tok_idxs.add(tid)
    if claimed_tok_pts is not None and used_pts:
        claimed_tok_pts.extend(used_pts)

    return pnum, lname, raw_t, sc
