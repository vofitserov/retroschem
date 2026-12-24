"""Raw OCR box -> AnnotatedTextToken conversion and raw-box deduplication."""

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
    """Pixel geometry of one raw OCR box (bbox is `(x, y, w, h)`)."""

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
        bw = max(1, x1 - x0)
        bh = max(1, y1 - y0)
        return cls(x0, y0, x1, y1, bw, bh, x0 + bw / 2.0, y0 + bh / 2.0, (x0, y0, bw, bh))


def _whole_box_token(s: str, g: _RawBoxGeom, score: float, **fields: Any) -> AnnotatedTextToken:
    """Token spanning the whole raw box (text/role/comp_hint/... passed through as keywords)."""
    return AnnotatedTextToken(raw_text=s, cx=g.cx, cy=g.cy, bbox=g.bbox, score=score, **fields)


def _normalize_raw_box_text(s: str) -> str:
    """Normalize vintage-scan OCR artifacts and split glued RefDes+value before token splitting."""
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
    """Split glued resistor RefDes + E24 value (must run BEFORE the dot-separator rule).

    'R554.3K' -> 'R55 4.3K', 'R24.7M' -> 'R2 4.7M'; integer values only when the whole integer is
    NOT E24: 'R6430K' -> 'R6 430K', 'R6411K' -> 'R64 11K' (keeps 'R220K' intact as value '220K').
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
    """Extract an explicit inductance ('10mH', '18uH') from a note; None if there is none."""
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
    """Reject pure parenthetical alternate values like '(82n)', '(820 or', '910)'; None if not one.

    Exception: short inductor notes like '(use 10mHcore)' keep their explicit inductance.
    """
    if not (re.fullmatch(r"\([^)]+\)?", s) or (s.endswith(")") and "(" not in s)):
        return None
    return _inductance_note_tokens(s, g, score) or []


def _prose_banner_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Skip descriptive prose banners (except short inductor notes); None if `s` is not prose."""
    if not _is_prose_banner(s):
        return None
    if len(s.split()) <= 3:
        return _inductance_note_tokens(s, g, score) or []
    return []


def _shared_legend_tokens(
    legend: Dict[str, Any], s: str, g: _RawBoxGeom, score: float
) -> List[AnnotatedTextToken]:
    """Tokens for shared multi-device legends ('Q1, Q2 2SK30AW', 'D1, D2 1S2473', 'Q1, Q2')."""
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
    return [_whole_box_token(s, g, score, text=pn[0], role="part_number", comp_hint=pn[1])]


def _special_whole_box_tokens(s: str, g: _RawBoxGeom, score: float) -> Optional[List[AnnotatedTextToken]]:
    """Whole-box combinations: '5v6 Z', 'FM ANT', 'BC 338', '2SA726 x2', 'G,2SC461'; None if none match."""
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
    """Last comma chunk of `sp`, edge-noise/punctuation stripped, without an 'x2' multiplier."""
    tail = _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:")
    return re.sub(r"(?i)[x×]\d+$", "", tail)


def _gate_long_sub_parts(
    s: str, sub_parts: List[str], g: _RawBoxGeom, score: float
) -> Tuple[Optional[List[AnnotatedTextToken]], bool]:
    """Gate boxes with > 4 chunks: returns `(early_tokens, long_legend_pn_only)`.

    `early_tokens` is not None when the caller must return it directly (SPICE waveform or noise).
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
    """Classify one chunk, falling back to its part-number tail ('4,2SA735' -> '2SA735')."""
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
    """Proportional slice `(bbox, cx, cy)` of chunk `idx` among `n_sub` along the reading axis."""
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
    """Token built from a `classify_text_token` result, carrying its `extra` metadata."""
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
    """Split two glued RefDeses like 'C711R713' -> 'C711' + 'R713'; None if not applicable."""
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
    """Split fused '<RefDes><Value>' like 'R603.6K', 'Rn560K', 'Cios10/25', 'L918uH'; None if not glued."""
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
    """Split combined single-box tokens like 'R1 10k', 'C2=10uF', 'Q1 2N2222', '75K R63910K'."""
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
    """Link single-box '<RefDes> <PartNumber>' legends (e.g. 'Q2 2SC535', 'D2 1S2473') in place."""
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
    """Convert a single raw OCR box into 0, 1, or more structured AnnotatedTextTokens."""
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
    """Compute semantic tie-breaking quality score for one raw OCR box."""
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
    """Return True if candidate box duplicates an already-kept higher-priority box."""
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
    """
    Deduplicate overlapping OCR detections (from overlapping tiles, upscale pass,
    or CC residual pass), preferring detections that yield valid electronics roles
    over 'other' and higher confidence. Preserves explicit reading direction
    (`"H"`, `"V"`, `"V_DOWN"`) and optional metadata dict when `return_meta=True`.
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
    """Smart retention rule for single-char tokens (`0..9`, `B/E/C/L/R`) vs noise."""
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
    """Keep bare unitless E24 numbers when score >= bare_num_min_score OR verified by eOCR."""
    if not (tok.role == "value" and tok.comp_hint is None):
        return True
    if tok.score >= cfg.bare_num_min_score:
        return True
    if meta.get("eocr_verified") and float(meta.get("eocr_score", tok.score)) >= cfg.bare_num_eocr_min_score:
        return True
    return False
