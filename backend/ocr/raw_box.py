"""Raw OCR box normalization, splitting, token emission, deduplication, and acceptance filtering.

Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Splitting, Decoding & Token Emission; also called in Stage 3 oversized-IC interior OCR & vertical rescue).

Converts raw polygon/bbox OCR detections into structured `AnnotatedTextToken` instances in
image pixel coordinates, splitting multi-part labels, shared legends, and fused RefDes+value
strings, deduplicating overlapping multi-pass boxes, and filtering single-character or bare-number noise.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common.part_registry import (
    E24_BARE_RES_VALS,
    E24_TWO_DIGIT,
    KNOWN_PART_HINTS as _KNOWN_PART_HINTS,
)
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .ocr_recall_config import OCRRecallConfig
from .common import (
    _RE_ANT_BARE,
    _RE_REFDES,
    _STRICT_SINGLE_SCHEMATIC_LETTERS,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _has_ascii_alnum,
    _hints_same_family,
    _is_coil_loop_gibberish,
    _set_token_extra,
    _strip_edge_noise,
)
from .repair import _repair_part_number_ocr, _split_glued_refdes_value
from .classify import (
    _is_prose_banner,
    _match_part_number,
    classify_text_token,
    parse_shared_legend,
)


@dataclass(frozen=True)
class _RawBoxGeom:
    """Immutable pixel geometry of one raw OCR bounding box in image pixel coordinates (`bbox` is `(x, y, w, h)`).

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Decoding; also Stage 3 IC/vertical rescue).
    """

    x0: int
    y0: int
    x1: int
    y1: int
    bw: int
    bh: int
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]

    @classmethod
    def from_xyxy(cls, x0: int, y0: int, x1: int, y1: int) -> "_RawBoxGeom":
        """Construct a `_RawBoxGeom` from integer corner coordinates `(x0, y0, x1, y1)`.

        Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Decoding; also Stage 3 IC/vertical rescue).
        Inputs: `x0`, `y0`, `x1`, `y1` (`int`) top-left and bottom-right pixel coordinates in schematic image space.
        Outputs: `_RawBoxGeom` with `bw`/`bh` clamped to `>= 1`, center `(cx, cy)`, and `(x0, y0, bw, bh)` bbox.
        """
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        return cls(x0, y0, x1, y1, bw, bh, x0 + bw / 2.0, y0 + bh / 2.0, (x0, y0, bw, bh))


def _whole_box_token(s: str, g: _RawBoxGeom, score: float, **fields: Any) -> AnnotatedTextToken:
    """Build an `AnnotatedTextToken` spanning the full pixel bounding box `g`.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence; `**fields` (`Any`) token keyword fields (`text`, `role`, `comp_hint`, `parsed_value`, `refdes_list`).
    Outputs: `AnnotatedTextToken` anchored at `(g.cx, g.cy)` with `bbox=g.bbox`.
    """
    return AnnotatedTextToken(raw_text=s, cx=g.cx, cy=g.cy, bbox=g.bbox, score=score, **fields)


def _normalize_raw_box_text(s: str) -> str:
    """Normalize vintage-scan OCR spacing, punctuation, rank tags, and glued resistor labels before splitting.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Normalization).
    Inputs: `s` (`str`) stripped raw OCR box string.
    Outputs: `str` cleaned text with fullwidth punctuation normalized, Japanese hFE rank parentheticals removed (preserving fusible resistor wattage), spaced units/RefDes/Zener codes collapsed, and glued E24 resistor labels separated.
    """
    # Normalize fullwidth parentheses/commas and strip Japanese hFE rank tags like '(Y,GR)', '(E,F)', '(O.Y)', '(GR.BL)'
    # (Protect fusible resistor wattage '(I)' / '(1)' like 'SI00(I)' / 'S100(I)'!)
    s_clean = s.replace("（", "(").replace("）", ")").replace("，", ",")
    if not re.fullmatch(r"S[0-9Il.]+[KkMmRrΩ]?\([0-9Il/]+[Ww]?\)", s_clean.replace(" ", "")):
        s_clean = re.sub(
            r"\(\s*[A-Z]{1,2}(?:\s*[.,/]\s*[A-Z]{1,2})?\s*\.?\s*\)",
            " ",
            s_clean,
        )
    # Normalize vintage scan spacing artifacts before splitting:
    # - '560 K' -> '560K', '1200 P' -> '1200P', '18 uH' -> '18uH'
    # - '10/ 25' -> '10/25', '100- B' -> '100-B'
    # - '2 2K' -> '2.2K', '3 3K' -> '3.3K', '4 7/25' -> '4.7/25'
    # - '0 068' -> '0.068', '0 01' -> '0.01'
    # - '100K A2' / '100K↑ A2' -> '100K'
    # Repair vertical 'IR4 M' -> 'R4 1M' BEFORE space-unit collapsing turns '4 M' into '4M'.
    s_clean = re.sub(r"^[1IlL]([RCLD]\d{1,2})\s+M$", r"\1 1M", s_clean)
    s_clean = re.sub(r"(\d)\s+([KkMmPp]|[uµμm]H|[uµμnp]F)\b", r"\1\2", s_clean)
    s_clean = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", s_clean)
    s_clean = re.sub(r"(\d)\s*-\s*([ABC]\d?)\b", r"\1-\2", s_clean)
    s_clean = re.sub(r"(?<![A-Za-z0-9])(\d)\s+(\d(?:[KkMm]|/\d{1,3}))\b", r"\1.\2", s_clean)
    s_clean = re.sub(r"(?<![A-Za-z0-9])0\s+(0\d{1,4})\b", r"0.\1", s_clean)
    s_clean = re.sub(r"(\d+(?:\.\d+)?[KkMm])\W*\s+[ABC]\d\b", r"\1", s_clean)
    # Collapse spaced RefDes followed by value: 'C 43 0.47/35' -> 'C43 0.47/35', 'C 3 1200P' -> 'C3 1200P'
    s_clean = re.sub(
        r"^([RCLQDT]|VR|VC|TC|ZD|IC)\s+(\d{1,3}[A-Za-z]?)\s+(?=\d)",
        r"\1\2 ",
        s_clean,
    )
    # Collapse standalone spaced RefDes: 'C 707' -> 'C707', 'R 713' -> 'R713', 'C 230' -> 'C230'
    s_clean = re.sub(
        r"^(VR|VC|TC|ZD|IC|TR|[RCLQD])\s+([1-9]\d{0,2}[A-Za-z]?)$",
        r"\1\2",
        s_clean,
    )
    # Collapse spaced/doubled hyphens inside part numbers: 'HA1156W -- p' -> 'HA1156W-p', 'WZ - 140' -> 'WZ-140'
    s_clean = re.sub(r"([A-Za-z0-9])\s*-+\s*([A-Za-z0-9])", r"\1-\2", s_clean)
    # Collapse spaced Japanese Zener part numbers: 'WZ 061' -> 'WZ-061', 'HZ 6C' -> 'HZ6C', 'BZ 320' -> 'BZ-320'
    s_clean = re.sub(r"(?i)\b([WB]Z)\s+(\d{2,3}[A-Z]?)\b", r"\1-\2", s_clean)
    s_clean = re.sub(r"(?i)\b(HZ)\s+(\d{1,2}[A-Z](?:-\d)?)\b", r"\1\2", s_clean)
    s_clean = _split_glued_resistor_e24(s_clean)
    # Handle 'R22.10K' or 'C14. 0.01' where dot replaced space between refdes and value
    s_clean = re.sub(r"^([RCL]\d{1,3})[.,]\s*(\d+(?:\.\d+)?(?:[KkMmPp]|/\d{1,3})?)$", r"\1 \2", s_clean)
    return s_clean


def _split_glued_resistor_e24(s_clean: str) -> str:
    """Insert a space between a glued resistor RefDes and an E24 k/M value before dot-separator splitting.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Normalization).
    Inputs: `s_clean` (`str`) partially normalized single-box OCR text.
    Outputs: `str` space-separated `'<RefDes> <Value>'` for glued decimal E24 (`'R554.3K'` -> `'R55 4.3K'`) or non-E24 multi-digit integer stems (`'R6430K'` -> `'R6 430K'`, leaving `'R220K'` intact), or `s_clean` unchanged.
    """
    m_glued_dec = re.fullmatch(r"([Rr][1-9]\d{0,2})([1-9])\.(\d)([KkMm])", s_clean)
    if m_glued_dec and int(m_glued_dec.group(2) + m_glued_dec.group(3)) in E24_TWO_DIGIT:
        return f"{m_glued_dec.group(1)} {m_glued_dec.group(2)}.{m_glued_dec.group(3)}{m_glued_dec.group(4)}"
    m_glued_int = re.fullmatch(r"([Rr])([1-9]\d{2,5})([KkMm])", s_clean)
    if m_glued_int:
        d_all = m_glued_int.group(2)
        u_all = m_glued_int.group(3)
        if not (len(d_all) <= 3 and int(d_all) in E24_BARE_RES_VALS):
            # Prefer longest valid E24 suffix (3 digits before 2 digits before 1 digit)
            for v_len in (3, 2, 1):
                r_len = len(d_all) - v_len
                if not (1 <= r_len <= 3):
                    continue
                r_part, v_part = d_all[:r_len], d_all[r_len:]
                if v_part.startswith("0"):
                    continue
                v_int = int(v_part)
                valid_v = (v_int in E24_BARE_RES_VALS) or (v_len == 1 and v_int >= 1)
                if valid_v:
                    return f"{m_glued_int.group(1)}{r_part} {v_part}{u_all}"
    return s_clean


def _inductance_note_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Extract an explicit `mH`/`uH` inductance value token from a descriptive note when present.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` 1-element list with `role="value"` if an embedded inductance classifies as a value, else `None`.
    """
    m_ind = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(mH|uH|µH|μH)", s)
    if not m_ind:
        return None
    info = classify_text_token(f"{m_ind.group(1)}{m_ind.group(2)}")
    if info["role"] != "value":
        return None
    return [
        _whole_box_token(
            s, g, score,
            text=info["text"],
            role="value",
            comp_hint=info["comp_hint"],
            parsed_value=info["parsed_value"],
        )
    ]


def _parenthetical_alt_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Reject pure parenthetical alternate values (`'(82n)'`, `'910)'`) unless they carry an inductance note.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Filtering).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` inductance token list or `[]` when `s` is a parenthetical fragment, else `None` to continue decoding.
    """
    if not (re.fullmatch(r"\([^)]+\)?", s) or (s.endswith(")") and "(" not in s)):
        return None
    return _inductance_note_tokens(s, g, score) or []


def _prose_banner_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Suppress descriptive prose banners while salvaging explicit inductance values from `<= 3`-word notes.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Filtering).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` inductance token list or `[]` when `_is_prose_banner(s)` is true, else `None`.
    """
    if not _is_prose_banner(s):
        return None
    if len(s.split()) <= 3:
        return _inductance_note_tokens(s, g, score) or []
    return []


def _shared_legend_tokens(
    legend: Dict[str, Any], s: str, g: _RawBoxGeom, score: float
) -> List[AnnotatedTextToken]:
    """Emit linked `multi_refdes` (and split `part_number` when present) tokens for a parsed shared legend.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `legend` (`Dict[str, Any]`) output of `parse_shared_legend`; `s` (`str`) normalized box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `List[AnnotatedTextToken]` with 1 whole-box `multi_refdes` token when `part_number` is `None`, or 2 horizontally split tokens (`multi_refdes` left 48%, `part_number` right 52%, both carrying `refdes_list`).
    """
    ref_list = legend["refdes_list"]
    pn = legend["part_number"]
    hint = legend["comp_hint"]
    if pn is None:
        return [
            _whole_box_token(
                s, g, score,
                text=", ".join(ref_list),
                role="multi_refdes",
                comp_hint=hint,
                parsed_value=None,
                refdes_list=list(ref_list),
            )
        ]
    # Emit linked multi_refdes + part_number pair with proportionate horizontal sub-bboxes
    mid_x = g.x0 + int(round(g.bw * 0.48))
    b1 = (g.x0, g.y0, max(1, mid_x - g.x0), g.bh)
    b2 = (mid_x, g.y0, max(1, g.x1 - mid_x), g.bh)
    return [
        AnnotatedTextToken(
            text=", ".join(ref_list),
            raw_text=s,
            cx=b1[0] + b1[2] / 2.0,
            cy=g.cy,
            bbox=b1,
            score=score,
            role="multi_refdes",
            comp_hint=hint,
            parsed_value=None,
            refdes_list=list(ref_list),
        ),
        AnnotatedTextToken(
            text=pn,
            raw_text=s,
            cx=b2[0] + b2[2] / 2.0,
            cy=g.cy,
            bbox=b2,
            score=score,
            role="part_number",
            comp_hint=hint,
            parsed_value=None,
            refdes_list=list(ref_list),
        ),
    ]


def _part_number_token(s: str, g: _RawBoxGeom, score: float, pn: Tuple[str, Any]) -> List[AnnotatedTextToken]:
    """Wrap a matched part-number tuple into a single whole-box `part_number` token list.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence; `pn` (`Tuple[str, Any]`) `(canonical_part, comp_hint, ...)` match tuple.
    Outputs: `List[AnnotatedTextToken]` 1-element list with `role="part_number"`.
    """
    return [_whole_box_token(s, g, score, text=pn[0], role="part_number", comp_hint=pn[1])]


def _special_whole_box_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Decode special whole-box combinations (`5v6 Z`, bare antenna, spaced/multiplicity/comma-prefixed part numbers).

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `s` (`str`) normalized raw box text; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` 1-element token list when matched (without swallowing leading valid RefDes before part numbers), else `None`.
    """
    m_z_pair = re.fullmatch(r"(\d{1,2}[vV]\d)\s*[Zz]", s)
    if m_z_pair:
        info = classify_text_token(m_z_pair.group(1))
        return [
            _whole_box_token(
                s, g, score,
                text=info["text"],
                role="value",
                comp_hint="zener",
                parsed_value=info["parsed_value"],
            )
        ]

    if _RE_ANT_BARE.fullmatch(s):
        return [_whole_box_token(s, g, score, text="ANT", role="refdes", comp_hint="antenna")]

    # Spaced part number or part number with 'x2' multiplier: 'BC 338', '2SA726 x2', 'NE 5532'
    # Do NOT swallow a leading valid RefDes like 'Q2 2SC535', 'Q3 2SC461', 'Q13 2SD313', 'IC1 HA1137' —
    # let the sub-part split link refdes_list=[refdes].
    s_no_mult = re.sub(r"(?i)\s*[x×]\s*\d\s*$", "", s).strip()
    if s_no_mult == s:
        # Handle vintage multiplicity 'x2'..'x6' misread as 'V2'..'V6' on exact known parts (e.g. '1S1886V4' -> '1S1886')
        m_vmult = re.fullmatch(r"([A-Za-z0-9-]{4,})\s*[Vv]\s*([2-6])", s)
        if m_vmult and _repair_part_number_ocr(_strip_edge_noise(m_vmult.group(1))) in _KNOWN_PART_HINTS:
            s_no_mult = m_vmult.group(1).strip()
    joined_no_space = _strip_edge_noise(s_no_mult.replace(" ", ""))
    if " " in s_no_mult:
        ws = s_no_mult.split()
        first_is_ref = bool(ws and _RE_REFDES.fullmatch(_strip_edge_noise(ws[0])))
        if not first_is_ref:
            pn_joined = _match_part_number(joined_no_space)
            if pn_joined is not None:
                return _part_number_token(s, g, score, pn_joined)
    elif s_no_mult != s:
        # e.g. '2SA726 x2'
        pn_m = _match_part_number(_strip_edge_noise(s_no_mult))
        if pn_m is not None:
            return _part_number_token(s, g, score, pn_m)

    # Low-DPI comma-prefixed part number like 'G,2SC461', '0.4,25A725', '4,2SA735'
    if "," in s and " " not in s:
        tail = s.split(",")[-1]
        pn_tail = _match_part_number(_strip_edge_noise(tail))
        if pn_tail is not None:
            return _part_number_token(s, g, score, pn_tail)
    return None


def _strip_pn_tail(sp: str) -> str:
    """Extract the post-comma, edge-cleaned part-number tail of sub-chunk `sp` without trailing multiplicity.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Decoding).
    Inputs: `sp` (`str`) single whitespace/delimiter-split sub-part string.
    Outputs: `str` cleaned tail after the last comma with edge noise, trailing punctuation, and `x<n>`/`×<n>` stripped.
    """
    tail = _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:")
    return re.sub(r"(?i)[x×]\d+$", "", tail)


def _gate_long_sub_parts(
    s: str, sub_parts: List[str], g: _RawBoxGeom, score: float
) -> Tuple[Optional[List[AnnotatedTextToken]], bool]:
    """Gate raw boxes split into more than 4 sub-parts, retaining SPICE waveforms and multi-part callout legends.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Filtering).
    Inputs: `s` (`str`) normalized box text; `sub_parts` (`List[str]`) split chunks; `g` (`_RawBoxGeom`) pixel geometry; `score` (`float`) OCR confidence.
    Outputs: `Tuple[Optional[List[AnnotatedTextToken]], bool]` `(early_tokens_or_None, long_legend_pn_only)`; non-`None` `early_tokens` short-circuits extraction, while `long_legend_pn_only=True` allows `5..10`-chunk part-number legends.
    """
    if len(sub_parts) <= 4:
        return None, False
    # Check if full string is SPICE waveform
    if re.search(r"(?i)\b(sin|sine|pulse)\b", s):
        return [_whole_box_token(s, g, score, text=s, role="value", comp_hint="voltage")], False
    # Never drop multi-device diode/transistor callout legends split into 5..10 chunks
    # (e.g. 'Ds, D4 STV3Hx2 Ds, De WO6Ax2.' -> extract both STV3H and W06A!)
    if len(sub_parts) <= 10 and any(
        classify_text_token(_strip_pn_tail(sp)).get("role") == "part_number" for sp in sub_parts
    ):
        return None, True
    return [], False


def _classify_sub_part(sp: str) -> Dict[str, Any]:
    """Classify one sub-part via `classify_text_token`, falling back to its comma-stripped part-number tail.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Decoding).
    Inputs: `sp` (`str`) single sub-part string from a raw OCR box.
    Outputs: `Dict[str, Any]` classification result dict, promoted to `role="part_number"` if `_strip_pn_tail(sp)` matches a part number when `sp` initially classified as `"other"`.
    """
    info = classify_text_token(sp)
    if info["role"] == "other":
        sp_pn_tail = _strip_pn_tail(sp)
        if sp_pn_tail and sp_pn_tail != sp:
            tail_info = classify_text_token(sp_pn_tail)
            if tail_info.get("role") == "part_number":
                info = tail_info
    return info


def _sub_part_bbox(
    g: _RawBoxGeom, idx: int, n_sub: int, is_vert_box: bool
) -> Tuple[Tuple[int, int, int, int], float, float]:
    """Compute the proportional pixel slice `(bbox, cx, cy)` for sub-part `idx` of `n_sub` along the reading axis.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Geometry).
    Inputs: `g` (`_RawBoxGeom`) parent pixel geometry; `idx` (`int`) 0-based chunk index; `n_sub` (`int`) total chunk count; `is_vert_box` (`bool`) `True` for bottom-to-top vertical text, `False` for left-to-right horizontal text.
    Outputs: `Tuple[Tuple[int, int, int, int], float, float]` `((x, y, w, h), cx, cy)` in schematic pixel coordinates.
    """
    if is_vert_box:
        # Vertical text reads bottom-to-top: earlier sub_parts sit lower in Y
        sub_y1 = g.y1 - int(round((g.bh * idx) / max(1, n_sub)))
        sub_y0 = g.y1 - int(round((g.bh * (idx + 1)) / max(1, n_sub)))
        sub_h = max(1, sub_y1 - sub_y0)
        return (g.x0, sub_y0, g.bw, sub_h), g.cx, sub_y0 + sub_h / 2.0
    sub_x0 = g.x0 + int(round((g.bw * idx) / max(1, n_sub)))
    sub_x1 = g.x0 + int(round((g.bw * (idx + 1)) / max(1, n_sub)))
    sub_w = max(1, sub_x1 - sub_x0)
    return (sub_x0, g.y0, sub_w, g.bh), sub_x0 + sub_w / 2.0, g.cy


def _info_token(
    info: Dict[str, Any],
    raw_text: str,
    cx: float,
    cy: float,
    bbox: Tuple[int, int, int, int],
    score: float,
    role: str,
    parsed_value: Optional[float],
) -> AnnotatedTextToken:
    """Build an `AnnotatedTextToken` from a `classify_text_token` dictionary and attach its `extra` metadata.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `info` (`Dict[str, Any]`) classifier result; `raw_text` (`str`) source text; `cx`, `cy` (`float`) pixel center; `bbox` (`Tuple[int, int, int, int]`) `(x, y, w, h)` pixel box; `score` (`float`) OCR confidence; `role` (`str`) semantic role; `parsed_value` (`Optional[float]`) parsed SI value.
    Outputs: `AnnotatedTextToken` with semantic attributes populated and `info.get("extra")` attached via `_set_token_extra`.
    """
    return _set_token_extra(
        AnnotatedTextToken(
            text=info["text"],
            raw_text=raw_text,
            cx=cx,
            cy=cy,
            bbox=bbox,
            score=score,
            role=role,
            comp_hint=info["comp_hint"],
            parsed_value=parsed_value,
        ),
        info.get("extra"),
    )


def _split_two_glued_refdes(
    sp: str, sub_bbox: Tuple[int, int, int, int], sub_cy: float, score: float
) -> Optional[List[AnnotatedTextToken]]:
    """Split a single chunk containing two glued RefDes designators (e.g. `'C711R713'`) into two half-width tokens.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Decoding).
    Inputs: `sp` (`str`) sub-chunk classified as `"other"`; `sub_bbox` (`Tuple[int, int, int, int]`) `(x, y, w, h)` pixel slice; `sub_cy` (`float`) vertical center pixel; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` 2-element list of left/right `refdes` tokens when both halves classify as `"refdes"`, else `None`.
    """
    m_two_refs = re.fullmatch(
        r"((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})",
        _strip_edge_noise(sp),
    )
    if not m_two_refs:
        return None
    ra_info = classify_text_token(m_two_refs.group(1))
    rb_info = classify_text_token(m_two_refs.group(2))
    if not (ra_info["role"] == "refdes" and rb_info["role"] == "refdes"):
        return None
    sx0, sy0, sw0, sh0 = sub_bbox
    half_w = max(1, sw0 // 2)
    b_a = (sx0, sy0, half_w, sh0)
    b_b = (sx0 + half_w, sy0, max(1, sw0 - half_w), sh0)
    return [
        _info_token(ra_info, m_two_refs.group(1), b_a[0] + b_a[2] / 2.0, sub_cy, b_a, score, "refdes", None),
        _info_token(rb_info, m_two_refs.group(2), b_b[0] + b_b[2] / 2.0, sub_cy, b_b, score, "refdes", None),
    ]


def _split_glued_sub_part(
    sp: str, sub_bbox: Tuple[int, int, int, int], is_vert_box: bool, score: float
) -> Optional[List[AnnotatedTextToken]]:
    """Split a fused `<RefDes><Value>` sub-chunk via `_split_glued_refdes_value` into sliced tokens.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Decoding).
    Inputs: `sp` (`str`) sub-chunk classified as `"other"`; `sub_bbox` (`Tuple[int, int, int, int]`) `(x, y, w, h)` pixel slice; `is_vert_box` (`bool`) vertical reading flag; `score` (`float`) OCR confidence.
    Outputs: `Optional[List[AnnotatedTextToken]]` list of 0–2 proportionally sliced `refdes`/`value` tokens when `_split_glued_refdes_value(sp)` succeeds, else `None`.
    """
    glued = _split_glued_refdes_value(sp)
    if glued is None:
        return None
    g_ref, g_val = glued
    sx0, sy0, sw0, sh0 = sub_bbox
    if g_ref:
        r_frac = max(0.25, min(0.70, float(len(g_ref)) / float(max(2, len(g_ref) + len(g_val)))))
        if is_vert_box:
            # Bottom-to-top vertical text: prefix sits in lower part, value in upper part
            split_h = max(1, int(round(sh0 * r_frac)))
            b_ref = (sx0, sy0 + sh0 - split_h, sw0, split_h)
            b_val = (sx0, sy0, sw0, max(1, sh0 - split_h))
        else:
            split_w = max(1, int(round(sw0 * r_frac)))
            b_ref = (sx0, sy0, split_w, sh0)
            b_val = (sx0 + split_w, sy0, max(1, sw0 - split_w), sh0)
    else:
        b_ref = sub_bbox
        b_val = sub_bbox

    out: List[AnnotatedTextToken] = []
    if g_ref:
        r_info = classify_text_token(g_ref)
        if r_info["role"] == "refdes":
            out.append(
                _info_token(
                    r_info, g_ref, b_ref[0] + b_ref[2] / 2.0, b_ref[1] + b_ref[3] / 2.0, b_ref, score, "refdes", None
                )
            )
    v_info = classify_text_token(g_val)
    if v_info["role"] == "value":
        out.append(
            _info_token(
                v_info,
                g_val,
                b_val[0] + b_val[2] / 2.0,
                b_val[1] + b_val[3] / 2.0,
                b_val,
                score,
                "value",
                v_info["parsed_value"],
            )
        )
    return out


def _sub_part_tokens(
    s: str, sub_parts: List[str], g: _RawBoxGeom, score: float, long_legend_pn_only: bool
) -> List[AnnotatedTextToken]:
    """Decode whitespace/delimiter-split sub-parts of one raw box into positioned `AnnotatedTextToken`s.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Sub-Part Decoding).
    Inputs: `s` (`str`) normalized raw box text; `sub_parts` (`List[str]`) split chunks; `g` (`_RawBoxGeom`) pixel box geometry; `score` (`float`) OCR confidence; `long_legend_pn_only` (`bool`) restrict output to `part_number`/`refdes`/`multi_refdes` for long legends.
    Outputs: `List[AnnotatedTextToken]` decoded tokens (skipping coil-loop gibberish, falling back to glued RefDes/value splitters, and orienting slices vertically when `g.bh > 1.35 * g.bw`).
    """
    is_vert_box = g.bh > 1.35 * g.bw
    tokens: List[AnnotatedTextToken] = []
    n_sub = len(sub_parts)
    for idx, sp in enumerate(sub_parts):
        if _is_coil_loop_gibberish(sp):
            continue
        info = _classify_sub_part(sp)
        sub_bbox, sub_cx, sub_cy = _sub_part_bbox(g, idx, n_sub, is_vert_box)

        if info["role"] == "other":
            fused = _split_two_glued_refdes(sp, sub_bbox, sub_cy, score)
            if fused is None:
                fused = _split_glued_sub_part(sp, sub_bbox, is_vert_box, score)
            if fused is not None:
                tokens.extend(fused)
                continue

        if not info["text"]:
            continue
        if long_legend_pn_only and info["role"] not in ("part_number", "refdes", "multi_refdes"):
            continue
        tokens.append(
            _info_token(
                info, sp if n_sub > 1 else s, sub_cx, sub_cy, sub_bbox, score, info["role"], info["parsed_value"]
            )
        )
    return tokens


def _link_refdes_part_pair(tokens: List[AnnotatedTextToken]) -> None:
    """Link a 2-token single-box `<RefDes> <PartNumber>` pair by setting `refdes_list` on the part token in place.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Token Emission).
    Inputs: `tokens` (`List[AnnotatedTextToken]`) tokens extracted from a single raw OCR box.
    Outputs: `None`; mutates the `part_number` token's `refdes_list` in place to `[refdes.text]` when `len(tokens) == 2`, one is `refdes`, the other is an unlinked `part_number`, and `_hints_same_family` agrees.
    """
    if len(tokens) != 2:
        return
    t0, t1 = tokens[0], tokens[1]
    if t0.role == "refdes" and t1.role == "part_number" and not t1.refdes_list:
        if _hints_same_family(t0.comp_hint, t1.comp_hint):
            t1.refdes_list = [t0.text]
    elif t1.role == "refdes" and t0.role == "part_number" and not t0.refdes_list:
        if _hints_same_family(t1.comp_hint, t0.comp_hint):
            t0.refdes_list = [t1.text]


def _extract_tokens_from_raw_box(
    raw_txt: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    score: float,
) -> List[AnnotatedTextToken]:
    """Convert one raw OCR detection box into zero, one, or more structured `AnnotatedTextToken` instances.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Decoding; also called in Stage 3 oversized-IC interior OCR & vertical rescue).
    Inputs: `raw_txt` (`str`) OCR text; `x0`, `y0`, `x1`, `y1` (`int`) pixel bounding-box corners in schematic image space; `score` (`float`) OCR confidence.
    Outputs: `List[AnnotatedTextToken]` tokens produced by text normalization, parenthetical/prose filtering, shared-legend and special whole-box parsing, sub-part splitting, and single-box RefDes-to-part linking.
    """
    g = _RawBoxGeom.from_xyxy(x0, y0, x1, y1)

    s = raw_txt.strip()
    if not s or not _has_ascii_alnum(s) or _is_coil_loop_gibberish(s):
        return []
    s = _normalize_raw_box_text(s)

    early = _parenthetical_alt_tokens(s, g, score)
    if early is not None:
        return early

    legend = parse_shared_legend(s)
    if legend is not None:
        return _shared_legend_tokens(legend, s, g, score)

    for stage in (_prose_banner_tokens, _special_whole_box_tokens):
        early = stage(s, g, score)
        if early is not None:
            return early

    sub_parts = [p for p in re.split(r"[\s=:]+", s) if p]
    early, long_legend_pn_only = _gate_long_sub_parts(s, sub_parts, g, score)
    if early is not None:
        return early

    tokens = _sub_part_tokens(s, sub_parts, g, score, long_legend_pn_only)
    _link_refdes_part_pair(tokens)
    return tokens


_DEDUP_ROLE_RANK: Dict[str, int] = {
    "part_number": 5,
    "multi_refdes": 5,
    "refdes": 4,
    "value": 3,
    "net": 3,
    "other": 0,
}

_ScoredRawItem = Tuple[
    float, List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]
]
_KeptRawItem = Tuple[
    List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]
]


def _score_raw_ocr_item(item: Tuple[Any, ...]) -> _ScoredRawItem:
    """Compute a semantic deduplication priority score and cached pixel geometry for one raw OCR detection.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Deduplication).
    Inputs: `item` (`Tuple[Any, ...]`) raw detection tuple `(polygon_box, text, score[, direction[, meta_dict]])` with polygon points in pixel coordinates.
    Outputs: `_ScoredRawItem` `(quality, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta)` combining preview `_DEDUP_ROLE_RANK`, confidence, hint/ASCII/RefDes bonuses, orientation-aspect consistency, upright pin-number protection, and source/detector-span adjustments.
    """
    box, txt, sc = item[0], item[1], item[2]
    tdir = str(item[3]) if len(item) >= 4 else "H"
    meta = dict(item[4]) if (len(item) >= 5 and isinstance(item[4], dict)) else {}
    xs = [float(pt[0]) for pt in box]
    ys = [float(pt[1]) for pt in box]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)

    preview_toks = _extract_tokens_from_raw_box(txt, int(x0), int(y0), int(x1), int(y1), sc)
    best_r = max((_DEDUP_ROLE_RANK.get(t.role, 0) for t in preview_toks), default=0)
    top_role = preview_toks[0].role if preview_toks else "other"

    hint_bonus = 0.30 if any(t.role == "value" and t.comp_hint is not None for t in preview_toks) else 0.0
    clean_bonus = 0.12 if all(ord(c) < 128 for c in txt) else 0.0
    spec_bonus = 0.05 if any(t.role == "refdes" and len(t.text) >= 3 for t in preview_toks) else 0.0

    # Orientation-geometry consistency & upright pin-number protection
    orient_bonus = 0.0
    if tdir in ("V", "V_DOWN"):
        if bw >= 1.25 * bh:
            orient_bonus = -1.60
    else:
        if bw >= 1.15 * bh:
            orient_bonus = 0.25
        elif float(sc) >= 0.55 and re.fullmatch(r"\d{1,2}", txt.strip()) and bw >= 0.72 * bh:
            orient_bonus = 4.20

    src_bonus = -0.04 if meta.get("source") == "cc_residual" else 0.0
    det_span_bonus = 0.0
    if top_role == "other" and meta.get("native_eocr"):
        det_span_bonus = 0.50 * float(meta.get("det_conf", sc)) + 0.02 * min(14, len(txt.strip()))

    quality = best_r * 1.0 + sc + hint_bonus + clean_bonus + spec_bonus + orient_bonus + src_bonus + det_span_bonus
    return (quality, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta)


def _is_duplicate_raw_box(
    txt: str,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    top_role: str,
    kept_item: _KeptRawItem,
) -> bool:
    """Check whether a candidate raw OCR box spatially or textually duplicates a higher-priority kept box.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Deduplication).
    Inputs: `txt` (`str`) candidate text; `cx`, `cy`, `bw`, `bh` (`float`) candidate pixel center and dimensions; `top_role` (`str`) primary preview role; `kept_item` (`_KeptRawItem`) previously accepted raw box record.
    Outputs: `bool` `True` if IoU `>= 0.38`, same-line overlap, or near-identical text proximity triggers (preserving stacked horizontal or side-by-side vertical distinct-role labels separated by `>= 0.45 * min_dim`).
    """
    _, ktxt, _, kcx, kcy, kbw, kbh, krole, _, _ = kept_item
    x0, y0, x1, y1 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
    kx0, ky0, kx1, ky1 = kcx - kbw / 2.0, kcy - kbh / 2.0, kcx + kbw / 2.0, kcy + kbh / 2.0
    inter = max(0.0, min(x1, kx1) - max(x0, kx0)) * max(0.0, min(y1, ky1) - max(y0, ky0))
    iou = inter / max(1.0, bw * bh + kbw * kbh - inter)
    dy_c = abs(cy - kcy)
    dx_c = abs(cx - kcx)
    min_h = min(bh, kbh)
    min_w = min(bw, kbw)
    both_vert = (bh > 1.2 * bw) and (kbh > 1.2 * kbw)

    # Never merge two vertically stacked horizontal lines or side-by-side vertical labels with distinct roles
    if top_role != krole and top_role != "other" and krole != "other":
        if not both_vert and dy_c >= 0.45 * min_h:
            return False
        if both_vert and dx_c >= 0.45 * min_w:
            return False

    same_line_ov = (
        (dx_c < 0.42 * min_w and dy_c < 0.55 * max(bh, kbh) and inter > 0)
        if both_vert
        else (dy_c < 0.42 * min_h and dx_c < 0.55 * max(bw, kbw) and inter > 0)
    )
    near_identical = (
        math.hypot(dx_c, dy_c) < max(14.0, 0.48 * min(max(bw, bh), max(kbw, kbh)))
        and txt.strip().lower() == ktxt.strip().lower()
    )
    return iou >= 0.38 or same_line_ov or near_identical


def _dedup_raw_ocr_boxes(
    raw_items: Sequence[Tuple[Any, ...]],
    *,
    return_meta: bool = False,
) -> List[Tuple[Any, ...]]:
    """Deduplicate overlapping multi-pass raw OCR boxes in descending semantic quality order.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Deduplication).
    Inputs: `raw_items` (`Sequence[Tuple[Any, ...]]`) raw detection tuples `(box, text, score[, direction[, meta]])` from tiled/upscale/CC-residual passes; `return_meta` (`bool`, default `False`) whether to keep the metadata dict in outputs.
    Outputs: `List[Tuple[Any, ...]]` surviving non-duplicate tuples `(box, txt, sc, tdir)` or `(box, txt, sc, tdir, meta)` when `return_meta=True`, preserving reading direction (`"H"`, `"V"`, `"V_DOWN"`).
    """
    scored_items = sorted((_score_raw_ocr_item(it) for it in raw_items), key=lambda it: it[0], reverse=True)

    kept: List[_KeptRawItem] = []
    for _, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta in scored_items:
        if not any(_is_duplicate_raw_box(txt, cx, cy, bw, bh, top_role, k) for k in kept):
            kept.append((box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta))

    if return_meta:
        return [(b, t, s, d, m) for b, t, s, _, _, _, _, _, d, m in kept]
    return [(b, t, s, d) for b, t, s, _, _, _, _, _, d, _ in kept]


def _should_accept_raw_box_text(
    raw_txt: str,
    score: float,
    meta: Dict[str, Any],
    cfg: OCRRecallConfig,
) -> bool:
    """Decide whether a raw OCR box passes single-character retention gates (`0..9` pins and schematic letters).

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Acceptance Filtering).
    Inputs: `raw_txt` (`str`) raw box text; `score` (`float`) OCR confidence; `meta` (`Dict[str, Any]`) detection metadata (`source`, `eocr_verified`, `eocr_score`, `det_conf`); `cfg` (`OCRRecallConfig`) single-char recall toggles and score thresholds.
    Outputs: `bool` `True` for `>= 2` alnum chars or single-char digits/schematic letters meeting `cfg` or eOCR verification gates (always `False` for empty alnum or 1-char `cc_residual`).
    """
    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
    if len(stripped_alnum) == 0:
        return False
    if len(stripped_alnum) >= 2:
        return True
    if meta.get("source") == "cc_residual":
        return False

    ch_u = stripped_alnum.upper()
    is_digit = ch_u.isdigit()
    is_letter = ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS or ch_u in _STRICT_SINGLE_SCHEMATIC_LETTERS
    if is_digit and not cfg.allow_single_digit_tokens:
        return score >= cfg.single_char_min_score
    if not is_digit and is_letter and not cfg.allow_single_letter_tokens:
        return score >= cfg.single_char_min_score

    if meta.get("eocr_verified"):
        eocr_sc = float(meta.get("eocr_score", score))
        if is_digit:
            return eocr_sc >= cfg.single_char_eocr_min_score
        det_c = float(meta.get("det_conf", 1.0))
        if det_c > 0.0 and det_c < 0.28:
            return False
        if ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS:
            return eocr_sc >= cfg.single_char_eocr_min_score
        if ch_u in _STRICT_SINGLE_SCHEMATIC_LETTERS:
            return eocr_sc >= max(0.88, cfg.single_char_eocr_min_score + 0.10)
        return False

    return score >= cfg.single_char_min_score


def _should_keep_bare_value_token(
    tok: AnnotatedTextToken,
    meta: Dict[str, Any],
    cfg: OCRRecallConfig,
) -> bool:
    """Decide whether to retain a hintless bare-number `value` token using confidence or eOCR verification.

    Stage: Stage 2 (Offline OCR & Text Removal — Raw OCR Box Acceptance Filtering).
    Inputs: `tok` (`AnnotatedTextToken`) emitted token; `meta` (`Dict[str, Any]`) parent raw-box metadata; `cfg` (`OCRRecallConfig`) `bare_num_min_score` and `bare_num_eocr_min_score` thresholds.
    Outputs: `bool` `True` if `tok` is not a hintless `"value"` token, or `tok.score >= cfg.bare_num_min_score`, or `meta["eocr_verified"]` holds with `eocr_score >= cfg.bare_num_eocr_min_score`.
    """
    if not (tok.role == "value" and tok.comp_hint is None):
        return True
    if tok.score >= cfg.bare_num_min_score:
        return True
    if meta.get("eocr_verified") and float(meta.get("eocr_score", tok.score)) >= cfg.bare_num_eocr_min_score:
        return True
    return False
