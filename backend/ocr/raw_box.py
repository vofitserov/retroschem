"""Raw OCR box -> AnnotatedTextToken conversion, raw-box dedup and merged-box splitting."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..vector_decomp.ocr_recall_config import OCRRecallConfig
from ..vector_decomp.schema import AnnotatedTextToken
from .parts import _KNOWN_PART_HINTS
from .common import (
    _E24_BARE_RES_VALS,
    _E24_BASE_MANTISSAS,
    _RE_ANT_BARE,
    _RE_REFDES,
    _STRICT_SINGLE_SCHEMATIC_LETTERS,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _has_ascii_alnum,
    _hints_same_family,
    _is_coil_loop_gibberish,
    _is_numeric_or_voltage_like,
    _set_token_extra,
    _strip_edge_noise,
)
from .repair import _repair_part_number_ocr, _split_glued_refdes_value
from .classify import (
    _is_prose_banner,
    _match_part_number,
    _quick_domain_bonus,
    classify_text_token,
    parse_shared_legend,
)


def _extract_tokens_from_raw_box(
    raw_txt: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    score: float,
) -> List[AnnotatedTextToken]:
    """Convert a single raw OCR box into 0, 1, or more structured AnnotatedTextTokens."""
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0
    bbox = (x0, y0, bw, bh)

    s = raw_txt.strip()
    if not s or not _has_ascii_alnum(s) or _is_coil_loop_gibberish(s):
        return []

    # Normalize fullwidth parentheses/commas and strip Japanese hFE rank tags like '(Y,GR)', '(E,F)', '(O.Y)', '(GR.BL)'
    # (Protect Toshiba fusible resistor wattage '(I)' / '(1)' like 'SI00(I)' / 'S100(I)'!)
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
    # Repair vertical 'IR4 M' -> 'R4 1M' BEFORE space-unit collapsing turns '4 M' into '4M'!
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
    # Split glued resistor RefDes + decimal E24 value BEFORE dot-separator rule!
    # e.g. 'R554.3K' -> 'R55 4.3K', 'R603.6K' -> 'R60 3.6K', 'R24.7M' -> 'R2 4.7M'
    m_glued_dec = re.fullmatch(r"([Rr][1-9]\d{0,2})([1-9])\.(\d)([KkMm])", s_clean)
    if m_glued_dec and int(m_glued_dec.group(2) + m_glued_dec.group(3)) in _E24_BASE_MANTISSAS:
        s_clean = f"{m_glued_dec.group(1)} {m_glued_dec.group(2)}.{m_glued_dec.group(3)}{m_glued_dec.group(4)}"
    else:
        # Split glued resistor RefDes + integer E24 SI value when whole integer is NOT E24:
        # e.g. 'R6430K' -> 'R6 430K', 'R6411K' -> 'R64 11K', 'R8110K' -> 'R8 110K', 'R922K' -> 'R9 22K'
        # (Preserves 'R220K' intact as value '220K' since 220 is itself E24!)
        m_glued_int = re.fullmatch(r"([Rr])([1-9]\d{2,5})([KkMm])", s_clean)
        if m_glued_int:
            d_all = m_glued_int.group(2)
            u_all = m_glued_int.group(3)
            if not (len(d_all) <= 3 and int(d_all) in _E24_BARE_RES_VALS):
                # Prefer longest valid E24 suffix (3 digits before 2 digits before 1 digit)
                for v_len in (3, 2, 1):
                    r_len = len(d_all) - v_len
                    if not (1 <= r_len <= 3):
                        continue
                    r_part, v_part = d_all[:r_len], d_all[r_len:]
                    if v_part.startswith("0"):
                        continue
                    v_int = int(v_part)
                    valid_v = (v_int in _E24_BARE_RES_VALS) or (v_len == 1 and v_int >= 1)
                    if valid_v:
                        s_clean = f"{m_glued_int.group(1)}{r_part} {v_part}{u_all}"
                        break
    # Handle 'R22.10K' or 'C14. 0.01' where dot replaced space between refdes and value
    s_clean = re.sub(r"^([RCL]\d{1,3})[.,]\s*(\d+(?:\.\d+)?(?:[KkMmPp]|/\d{1,3})?)$", r"\1 \2", s_clean)
    s = s_clean

    # Reject pure parenthetical alternate values like '(82n)', '(820 or', '910)' so they don't hijack primary values
    if re.fullmatch(r"\([^)]+\)?", s) or (s.endswith(")") and "(" not in s):
        # Exception: short inductor note like '(use 10mHcore)' or '(10mH core)' -> extract explicit inductance!
        m_ind = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(mH|uH|µH|μH)", s)
        if m_ind:
            ind_str = f"{m_ind.group(1)}{m_ind.group(2)}"
            info = classify_text_token(ind_str)
            if info["role"] == "value":
                return [
                    AnnotatedTextToken(
                        text=info["text"],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="value",
                        comp_hint=info["comp_hint"],
                        parsed_value=info["parsed_value"],
                    )
                ]
        return []

    # 1. Shared Multi-Device Legends ('Q1, Q2 2SK30AW', 'Q5, Q6 2SA726 x2', 'D1, D2 1S2473', 'Q1, Q2')
    legend = parse_shared_legend(s)
    if legend is not None:
        out: List[AnnotatedTextToken] = []
        ref_list = legend["refdes_list"]
        pn = legend["part_number"]
        hint = legend["comp_hint"]
        if pn is not None:
            # Emit linked multi_refdes + part_number pair with proportionate horizontal sub-bboxes
            mid_x = x0 + int(round(bw * 0.48))
            b1 = (x0, y0, max(1, mid_x - x0), bh)
            b2 = (mid_x, y0, max(1, x1 - mid_x), bh)
            out.append(
                AnnotatedTextToken(
                    text=", ".join(ref_list),
                    raw_text=s,
                    cx=b1[0] + b1[2] / 2.0,
                    cy=cy,
                    bbox=b1,
                    score=score,
                    role="multi_refdes",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
            out.append(
                AnnotatedTextToken(
                    text=pn,
                    raw_text=s,
                    cx=b2[0] + b2[2] / 2.0,
                    cy=cy,
                    bbox=b2,
                    score=score,
                    role="part_number",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
        else:
            out.append(
                AnnotatedTextToken(
                    text=", ".join(ref_list),
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="multi_refdes",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
        return out

    # 2. Skip descriptive prose banners (except short inductor notes with explicit mH/uH)
    if _is_prose_banner(s):
        m_ind = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(mH|uH|µH|μH)", s)
        if m_ind and len(s.split()) <= 3:
            info = classify_text_token(f"{m_ind.group(1)}{m_ind.group(2)}")
            if info["role"] == "value":
                return [
                    AnnotatedTextToken(
                        text=info["text"],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="value",
                        comp_hint=info["comp_hint"],
                        parsed_value=info["parsed_value"],
                    )
                ]
        return []

    # 3. Special whole-box combinations: '5v6 Z', 'BC 338', '2N 2222', 'FM ANT', '2SA726 x2'
    m_z_pair = re.fullmatch(r"(\d{1,2}[vV]\d)\s*[Zz]", s)
    if m_z_pair:
        info = classify_text_token(m_z_pair.group(1))
        return [
            AnnotatedTextToken(
                text=info["text"],
                raw_text=s,
                cx=cx,
                cy=cy,
                bbox=bbox,
                score=score,
                role="value",
                comp_hint="zener",
                parsed_value=info["parsed_value"],
            )
        ]

    if _RE_ANT_BARE.fullmatch(s):
        return [
            AnnotatedTextToken(
                text="ANT",
                raw_text=s,
                cx=cx,
                cy=cy,
                bbox=bbox,
                score=score,
                role="refdes",
                comp_hint="antenna",
            )
        ]

    # Spaced part number or part number with 'x2' multiplier: 'BC 338', '2SA726 x2', 'NE 5532'
    # Do NOT swallow a leading valid RefDes like 'Q2 2SC535', 'Q3 2SC461', 'Q13 2SD313', 'IC1 HA1137' —
    # let step 4 split and link refdes_list=[refdes]!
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
                return [
                    AnnotatedTextToken(
                        text=pn_joined[0],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="part_number",
                        comp_hint=pn_joined[1],
                    )
                ]
    elif s_no_mult != s:
        # e.g. '2SA726 x2'
        pn_m = _match_part_number(_strip_edge_noise(s_no_mult))
        if pn_m is not None:
            return [
                AnnotatedTextToken(
                    text=pn_m[0],
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="part_number",
                    comp_hint=pn_m[1],
                )
            ]

    # Low-DPI Pioneer SX-550 comma-prefixed part number like 'G,2SC461', '0.4,25A725', '4,2SA735'
    if "," in s and " " not in s:
        tail = s.split(",")[-1]
        pn_tail = _match_part_number(_strip_edge_noise(tail))
        if pn_tail is not None:
            return [
                AnnotatedTextToken(
                    text=pn_tail[0],
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="part_number",
                    comp_hint=pn_tail[1],
                )
            ]

    # 4. Split combined single-box tokens like 'R1 10k', 'C2=10uF', 'Q1 2N2222', 'IC1 HA1137', '75K R63910K'
    sub_parts = [p for p in re.split(r"[\s=:]+", s) if p]
    long_legend_pn_only = False
    if len(sub_parts) > 4:
        # Check if full string is SPICE waveform
        if re.search(r"(?i)\b(sin|sine|pulse)\b", s):
            return [
                AnnotatedTextToken(
                    text=s,
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="value",
                    comp_hint="voltage",
                )
            ]
        # Never drop multi-device diode/transistor callout legends split into 5..10 chunks
        # (e.g. 'Ds, D4 STV3Hx2 Ds, De WO6Ax2.' -> extract both STV3H and W06A!)
        if len(sub_parts) <= 10 and any(
            classify_text_token(
                re.sub(r"(?i)[x×]\d+$", "", _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:"))
            ).get("role")
            == "part_number"
            for sp in sub_parts
        ):
            long_legend_pn_only = True
        else:
            return []

    is_vert_box = bh > 1.35 * bw
    tokens: List[AnnotatedTextToken] = []
    n_sub = len(sub_parts)
    for idx, sp in enumerate(sub_parts):
        if _is_coil_loop_gibberish(sp):
            continue
        info = classify_text_token(sp)
        if info["role"] == "other":
            sp_pn_tail = _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:")
            sp_pn_tail = re.sub(r"(?i)[x×]\d+$", "", sp_pn_tail)
            if sp_pn_tail and sp_pn_tail != sp:
                tail_info = classify_text_token(sp_pn_tail)
                if tail_info.get("role") == "part_number":
                    info = tail_info
        if is_vert_box:
            # Vertical text reads bottom-to-top: earlier sub_parts sit lower in Y
            sub_y1 = y1 - int(round((bh * idx) / max(1, n_sub)))
            sub_y0 = y1 - int(round((bh * (idx + 1)) / max(1, n_sub)))
            sub_h = max(1, sub_y1 - sub_y0)
            sub_bbox = (x0, sub_y0, bw, sub_h)
            sub_cx, sub_cy = cx, sub_y0 + sub_h / 2.0
        else:
            sub_x0 = x0 + int(round((bw * idx) / max(1, n_sub)))
            sub_x1 = x0 + int(round((bw * (idx + 1)) / max(1, n_sub)))
            sub_w = max(1, sub_x1 - sub_x0)
            sub_bbox = (sub_x0, y0, sub_w, bh)
            sub_cx, sub_cy = sub_x0 + sub_w / 2.0, cy

        # If classified as 'other', try splitting fused '<RefDes><Value>' like 'R603.6K', 'Rn560K', 'Cios10/25', 'L918uH'
        # OR two glued RefDeses like 'C711R713' -> 'C711' + 'R713'
        if info["role"] == "other":
            m_two_refs = re.fullmatch(
                r"((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})",
                _strip_edge_noise(sp),
            )
            if m_two_refs:
                ra_info = classify_text_token(m_two_refs.group(1))
                rb_info = classify_text_token(m_two_refs.group(2))
                if ra_info["role"] == "refdes" and rb_info["role"] == "refdes":
                    sx0, sy0, sw0, sh0 = sub_bbox
                    half_w = max(1, sw0 // 2)
                    b_a = (sx0, sy0, half_w, sh0)
                    b_b = (sx0 + half_w, sy0, max(1, sw0 - half_w), sh0)
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=ra_info["text"],
                                raw_text=m_two_refs.group(1),
                                cx=b_a[0] + b_a[2] / 2.0,
                                cy=sub_cy,
                                bbox=b_a,
                                score=score,
                                role="refdes",
                                comp_hint=ra_info["comp_hint"],
                                parsed_value=None,
                            ),
                            ra_info.get("extra"),
                        )
                    )
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=rb_info["text"],
                                raw_text=m_two_refs.group(2),
                                cx=b_b[0] + b_b[2] / 2.0,
                                cy=sub_cy,
                                bbox=b_b,
                                score=score,
                                role="refdes",
                                comp_hint=rb_info["comp_hint"],
                                parsed_value=None,
                            ),
                            rb_info.get("extra"),
                        )
                    )
                    continue
            glued = _split_glued_refdes_value(sp)
            if glued is not None:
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

                if g_ref:
                    r_info = classify_text_token(g_ref)
                    if r_info["role"] == "refdes":
                        tokens.append(
                            _set_token_extra(
                                AnnotatedTextToken(
                                    text=r_info["text"],
                                    raw_text=g_ref,
                                    cx=b_ref[0] + b_ref[2] / 2.0,
                                    cy=b_ref[1] + b_ref[3] / 2.0,
                                    bbox=b_ref,
                                    score=score,
                                    role="refdes",
                                    comp_hint=r_info["comp_hint"],
                                    parsed_value=None,
                                ),
                                r_info.get("extra"),
                            )
                        )
                v_info = classify_text_token(g_val)
                if v_info["role"] == "value":
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=v_info["text"],
                                raw_text=g_val,
                                cx=b_val[0] + b_val[2] / 2.0,
                                cy=b_val[1] + b_val[3] / 2.0,
                                bbox=b_val,
                                score=score,
                                role="value",
                                comp_hint=v_info["comp_hint"],
                                parsed_value=v_info["parsed_value"],
                            ),
                            v_info.get("extra"),
                        )
                    )
                continue

        if not info["text"]:
            continue
        if long_legend_pn_only and info["role"] not in ("part_number", "refdes", "multi_refdes"):
            continue
        tokens.append(
            _set_token_extra(
                AnnotatedTextToken(
                    text=info["text"],
                    raw_text=sp if n_sub > 1 else s,
                    cx=sub_cx,
                    cy=sub_cy,
                    bbox=sub_bbox,
                    score=score,
                    role=info["role"],
                    comp_hint=info["comp_hint"],
                    parsed_value=info["parsed_value"],
                ),
                info.get("extra"),
            )
        )

    # Link single-box '<RefDes> <PartNumber>' legends (e.g. 'Q2 2SC535', 'Q1 2SK55', 'D2 1S2473')
    if len(tokens) == 2:
        t0, t1 = tokens[0], tokens[1]
        if t0.role == "refdes" and t1.role == "part_number" and not t1.refdes_list:
            if _hints_same_family(t0.comp_hint, t1.comp_hint):
                t1.refdes_list = [t0.text]
        elif t1.role == "refdes" and t0.role == "part_number" and not t0.refdes_list:
            if _hints_same_family(t1.comp_hint, t0.comp_hint):
                t0.refdes_list = [t1.text]

    return tokens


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
    role_rank = {
        "part_number": 5,
        "multi_refdes": 5,
        "refdes": 4,
        "value": 3,
        "net": 3,
        "other": 0,
    }

    scored_items: List[Tuple[float, List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]]] = []
    for item in raw_items:
        box, txt, sc = item[0], item[1], item[2]
        tdir = str(item[3]) if len(item) >= 4 else "H"
        meta = dict(item[4]) if (len(item) >= 5 and isinstance(item[4], dict)) else {}
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        # Quick semantic quality score for tie-breaking overlapping detections
        preview_toks = _extract_tokens_from_raw_box(txt, int(x0), int(y0), int(x1), int(y1), sc)
        best_r = max((role_rank.get(t.role, 0) for t in preview_toks), default=0)
        top_role = preview_toks[0].role if preview_toks else "other"
        # Prefer unit-bearing values (e.g. 100u(polcap), 22u(polcap)) over bare unhinted integers (100, 22)
        hint_bonus = 0.30 if any(t.role == "value" and t.comp_hint is not None for t in preview_toks) else 0.0
        # Slight bonus for clean ASCII without CJK/noise prefix
        clean_bonus = 0.12 if all(ord(c) < 128 for c in txt) else 0.0
        # Slight bonus for more specific refdes like ZD1 vs D1
        spec_bonus = 0.05 if any(t.role == "refdes" and len(t.text) >= 3 for t in preview_toks) else 0.0
        # Orientation-geometry consistency: never let a sideways V misread on a wide H box
        # (e.g. 'Q9' on a 132x80 '18uH') override a clean H reading, and never let a weak
        # empty/CJK eOCR-rescued H box override clean native tall vertical text!
        # Note: RapidOCR's `get_crop_img_list` auto-rotates tall boxes (bh >= 1.5*bw) upright
        # during the H pass, so do NOT penalize valid tall H-pass detections (e.g. Yamaha '225')!
        orig_r_sc = float(meta.get("orig_rapid_score", sc))
        orig_r_ascii = bool(meta.get("orig_rapid_has_ascii", True))
        is_weak_eocr_h = bool(
            tdir == "H"
            and meta.get("eocr_rescued")
            and (not orig_r_ascii or orig_r_sc < 0.35)
        )
        orient_bonus = 0.0
        if tdir in ("V", "V_DOWN"):
            if bw >= 1.25 * bh:
                orient_bonus = -1.60
        else:
            if is_weak_eocr_h:
                orient_bonus = -0.35
            elif bw >= 1.15 * bh:
                orient_bonus = 0.25
            elif (
                not meta.get("eocr_rescued")
                and orig_r_sc >= 0.55
                and re.fullmatch(r"\d{1,2}", txt.strip())
                and bw >= 0.72 * bh
            ):
                # Protect genuine RapidOCR upright horizontal pin numbers ('12', '13', '15', '26')
                # from sideways V RefDes hallucinations, WITHOUT letting eOCR-rescued single-digit
                # guesses (e.g. '7' on a 0.08 box) kill real vertical values like '2K'!
                orient_bonus = 4.20
        # Slight preference for primary detector boxes over CC residual proposals at identical role+score;
        # among overlapping `other`/prose boxes, prefer higher detector confidence & fuller word span
        # so a clipped half-word stub never suppresses the full enclosing word!
        src_bonus = -0.04 if meta.get("source") == "cc_residual" else 0.0
        det_span_bonus = 0.0
        if top_role == "other" and meta.get("native_eocr"):
            det_span_bonus = 0.50 * float(meta.get("det_conf", sc)) + 0.02 * min(14, len(txt.strip()))
        quality = best_r * 1.0 + sc + hint_bonus + clean_bonus + spec_bonus + orient_bonus + src_bonus + det_span_bonus
        scored_items.append((quality, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta))

    scored_items.sort(key=lambda it: it[0], reverse=True)

    kept: List[Tuple[List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]]] = []
    for _, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta in scored_items:
        x0, y0, x1, y1 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        area = bw * bh
        cand_clean_native_v = bool(
            tdir in ("V", "V_DOWN")
            and bh >= 1.25 * bw
            and not meta.get("eocr_rescued")
            and bool(meta.get("orig_rapid_has_ascii", True))
            and float(meta.get("orig_rapid_score", sc)) >= 0.45
        )
        dup = False
        for kbox, ktxt, ksc, kcx, kcy, kbw, kbh, krole, kdir, kmeta in kept:
            # Never let a weak empty/CJK eOCR-rescued H box (e.g. a wide box spanning vertical
            # labels + a component body) suppress a clean native 90° CW vertical token!
            if cand_clean_native_v and kdir == "H" and kmeta.get("eocr_rescued"):
                if not bool(kmeta.get("orig_rapid_has_ascii", True)) or float(kmeta.get("orig_rapid_score", ksc)) < 0.35:
                    continue
            kx0, ky0, kx1, ky1 = kcx - kbw / 2.0, kcy - kbh / 2.0, kcx + kbw / 2.0, kcy + kbh / 2.0
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = max(1.0, area + kbw * kbh - inter)
            iou = inter / union
            dy_c = abs(cy - kcy)
            dx_c = abs(cx - kcx)
            min_h = min(bh, kbh)
            min_w = min(bw, kbw)
            both_vert = (bh > 1.2 * bw) and (kbh > 1.2 * kbw)
            # Never merge two vertically stacked horizontal lines (e.g. 'C3L' above '+22W')
            # OR two side-by-side vertical labels (e.g. 'C109' beside '10/25') with distinct roles!
            if top_role != krole and top_role != "other" and krole != "other":
                if not both_vert and dy_c >= 0.45 * min_h:
                    continue
                if both_vert and dx_c >= 0.45 * min_w:
                    continue
            if both_vert:
                same_line_ov = (dx_c < 0.42 * min_w and dy_c < 0.55 * max(bh, kbh) and inter > 0)
            else:
                same_line_ov = (dy_c < 0.42 * min_h and dx_c < 0.55 * max(bw, kbw) and inter > 0)
            if (
                iou >= 0.38
                or same_line_ov
                or (math.hypot(dx_c, dy_c) < max(14.0, 0.48 * min(max(bw, bh), max(kbw, kbh))) and txt.strip().lower() == ktxt.strip().lower())
            ):
                dup = True
                break
        if not dup:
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


def _find_ink_valley_split(
    crop_bgr: np.ndarray,
    *,
    axis: str,
    min_valley_px: int,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Find the widest clean whitespace valley splitting a merged 2-token box
    (e.g. `R65 910K`, `C109 10/25`, `Q1 2SC535`) along its reading axis
    (`axis="x"` for horizontal boxes, `axis="y"` for vertical boxes).

    Returns two tightened local sub-boxes `(box_a, box_b)` in `(x0, y0, x1, y1)`
    crop-local coordinates, or `None` if no clean interior blank valley exists.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    ch, cw = crop_bgr.shape[:2]
    if ch < 8 or cw < 8:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    bg = float(np.percentile(gray, 90))
    thr = min(188, max(118, int(round(bg - 42.0))))
    bw = (gray < thr).astype(np.uint8)

    # Erase grazed long border wires spanning >= 82% of reading axis so they don't fill the valley
    if axis == "x":
        long_k = max(16, int(round(0.82 * cw)))
        if long_k < cw:
            h_line = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long_k, 1)))
            bw = cv2.bitwise_and(bw, cv2.bitwise_not(h_line))
        proj = bw.sum(axis=0)
        span_len = cw
        short_len = ch
    else:
        long_k = max(16, int(round(0.82 * ch)))
        if long_k < ch:
            v_line = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, long_k)))
            bw = cv2.bitwise_and(bw, cv2.bitwise_not(v_line))
        proj = bw.sum(axis=1)
        span_len = ch
        short_len = cw

    nz = np.nonzero(proj > 0)[0]
    if nz.size < 12:
        return None
    ink_lo = int(nz[0])
    ink_hi = int(nz[-1]) + 1
    min_part = max(8, int(round(0.45 * short_len)))
    if (ink_hi - ink_lo) < (2 * min_part + min_valley_px):
        return None

    # Locate widest interior blank (or <= 1px speck) run strictly between the two ink halves
    best_v: Optional[Tuple[int, int, int]] = None  # (width, v0, v1)
    i = ink_lo + min_part
    limit = ink_hi - min_part
    while i < limit:
        if proj[i] <= 1:
            j = i
            while j < limit and proj[j] <= 1:
                j += 1
            vw = j - i
            if vw >= min_valley_px:
                # Verify both sides have genuine ink mass
                if int(proj[ink_lo:i].sum()) >= 14 and int(proj[j:ink_hi].sum()) >= 14:
                    if best_v is None or vw > best_v[0]:
                        best_v = (vw, i, j)
            i = j
        else:
            i += 1

    if best_v is None:
        return None
    _, v0, v1 = best_v

    def _tight_local(lx0: int, ly0: int, lx1: int, ly1: int) -> Optional[Tuple[int, int, int, int]]:
        sub = bw[ly0:ly1, lx0:lx1]
        ys, xs = np.nonzero(sub > 0)
        if ys.size < 8:
            return None
        tx0 = max(lx0, lx0 + int(xs.min()) - 2)
        ty0 = max(ly0, ly0 + int(ys.min()) - 2)
        tx1 = min(lx1, lx0 + int(xs.max()) + 3)
        ty1 = min(ly1, ly0 + int(ys.max()) + 3)
        if (tx1 - tx0) < 4 or (ty1 - ty0) < 4:
            return None
        return (tx0, ty0, tx1, ty1)

    if axis == "x":
        box_a = _tight_local(0, 0, v0, ch)
        box_b = _tight_local(v1, 0, cw, ch)
    else:
        box_a = _tight_local(0, 0, cw, v0)
        box_b = _tight_local(0, v1, cw, ch)

    if box_a is None or box_b is None:
        return None
    return (box_a, box_b)


def _split_merged_raw_boxes_with_eocr(
    img_bgr: np.ndarray,
    raw_items: Sequence[Tuple[List[List[float]], str, float, str, Dict[str, Any]]],
    cfg: OCRRecallConfig,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    Split wide/tall merged boxes (e.g. `R65 910K`, `C109 10/25`, or garbled merged
    RefDes+Value boxes) along clean interior whitespace valleys into two tight,
    individually localized & `electronics_ocr`-verified boxes so neither token
    swallows the other.
    """
    if not cfg.enable_merged_box_split or not raw_items or img_bgr is None or img_bgr.size == 0:
        return list(raw_items)

    try:
        from ..vector_decomp.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
        from ..vector_decomp.vertical_ocr import recover_missing_decimal_dot

        if not is_electronics_ocr_available():
            return list(raw_items)
    except Exception:
        return list(raw_items)

    h_img, w_img = img_bgr.shape[:2]
    # Candidate jobs: (item_idx, trigger_kind, is_vert, gbox_a, gbox_b, crop_a, crop_b)
    h_jobs: List[Tuple[int, str, Tuple[int, int, int, int], Tuple[int, int, int, int], np.ndarray, np.ndarray]] = []
    v_jobs: List[Tuple[int, str, Tuple[int, int, int, int], Tuple[int, int, int, int], np.ndarray, np.ndarray]] = []

    for idx, (box, raw_txt, sc, tdir, meta) in enumerate(raw_items):
        txt = (raw_txt or "").strip()
        if not txt or meta.get("is_prose") or meta.get("class_name") == "text_prose":
            continue
        if meta.get("source") == "cc_residual":
            continue
        # Never split shared multi-device legends or spaced part numbers ('WZ 061', 'BC 338')
        if parse_shared_legend(txt) is not None:
            continue
        words = [w_i for w_i in re.split(r"\s+", txt) if w_i]
        if len(words) >= 4:
            continue
        if len(words) == 2:
            # Protect spaced unit values ('560 K', '8 2K') and spaced part numbers ('WZ 061', 'BC 338')
            if re.fullmatch(r"\d+(?:\.\d+)?\s+(?:[KkMmPpVv]|[uµμm]H|[uµμnp]F)", txt):
                continue
            if re.fullmatch(r"[1-9]\s+[0-9][KkMmUuPpNn]", txt):
                continue
            if not _RE_REFDES.fullmatch(_strip_edge_noise(words[0])):
                if _match_part_number(_strip_edge_noise(txt.replace(" ", ""))) is not None:
                    continue

        xs = [int(round(float(pt[0]))) for pt in box]
        ys = [int(round(float(pt[1]))) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w_img, max(xs))
        by0, by1 = max(0, min(ys)), min(h_img, max(ys))
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 10 or bh < 10:
            continue

        is_vert = (tdir in ("V", "V_DOWN")) or (bh > 1.35 * bw)
        long_side = bh if is_vert else bw
        short_side = bw if is_vert else bh
        if short_side < 8 or short_side > 92 or long_side > 420:
            continue
        if long_side < max(34, int(round(2.05 * short_side))):
            continue

        # Determine trigger kind:
        #   "known_pair": text already splits into 2 valid electronics tokens (e.g. 'R65 910K', 'R603.6K')
        #   "weak_wide":  full-box decode is weak/other and may have merged two separate labels
        trigger: Optional[str] = None
        if len(words) == 2:
            r0 = classify_text_token(words[0]).get("role", "other")
            r1 = classify_text_token(words[1]).get("role", "other")
            if r0 in ("refdes", "value", "part_number") and r1 in ("refdes", "value", "part_number"):
                trigger = "known_pair"
        elif len(words) == 1:
            glued = _split_glued_refdes_value(txt)
            if glued is not None and glued[0] is not None:
                trigger = "known_pair"

        if trigger is None:
            q_bonus = _quick_domain_bonus(txt)
            if (q_bonus < 0.20 or float(sc) < 0.72) and long_side >= max(42, int(round(2.45 * short_side))):
                trigger = "weak_wide"

        if trigger is None:
            continue

        crop = img_bgr[by0:by1, bx0:bx1]
        min_v_px = (
            max(3, int(round(0.22 * short_side)))
            if trigger == "known_pair"
            else max(5, int(round(0.42 * short_side)))
        )
        split_res = _find_ink_valley_split(crop, axis="y" if is_vert else "x", min_valley_px=min_v_px)
        if split_res is None:
            continue

        (ax0, ay0, ax1, ay1), (cx0, cy0, cx1, cy1) = split_res
        ga = (bx0 + ax0, by0 + ay0, bx0 + ax1, by0 + ay1)
        gb = (bx0 + cx0, by0 + cy0, bx0 + cx1, by0 + cy1)
        crop_a = img_bgr[ga[1] : ga[3], ga[0] : ga[2]]
        crop_b = img_bgr[gb[1] : gb[3], gb[0] : gb[2]]
        if crop_a.size == 0 or crop_b.size == 0:
            continue

        if is_vert:
            v_jobs.append((idx, trigger, ga, gb, crop_a, crop_b))
        else:
            h_jobs.append((idx, trigger, ga, gb, crop_a, crop_b))

    if not h_jobs and not v_jobs:
        return list(raw_items)

    replacements: Dict[int, List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]] = {}

    def _pts_from_xyxy(b: Tuple[int, int, int, int]) -> List[List[float]]:
        return [
            [float(b[0]), float(b[1])],
            [float(b[2]), float(b[1])],
            [float(b[2]), float(b[3])],
            [float(b[0]), float(b[3])],
        ]

    def _eval_pair(
        orig_item: Tuple[List[List[float]], str, float, str, Dict[str, Any]],
        trigger: str,
        ga: Tuple[int, int, int, int],
        gb: Tuple[int, int, int, int],
        ta: str,
        sa: float,
        da: str,
        tb: str,
        sb: float,
        db: str,
    ) -> Optional[List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]]:
        ta_s = (ta or "").strip()
        tb_s = (tb or "").strip()
        if not ta_s or not tb_s or not _has_ascii_alnum(ta_s) or not _has_ascii_alnum(tb_s):
            return None
        if _is_coil_loop_gibberish(ta_s) or _is_coil_loop_gibberish(tb_s):
            return None
        ia = classify_text_token(ta_s)
        ib = classify_text_token(tb_s)
        ra = ia.get("role", "other")
        rb = ib.get("role", "other")
        ba = _quick_domain_bonus(ta_s)
        bb = _quick_domain_bonus(tb_s)
        _, orig_txt, orig_sc, _, orig_meta = orig_item
        orig_bonus = _quick_domain_bonus(orig_txt)

        valid_roles = ("refdes", "value", "part_number", "net")
        if trigger == "known_pair":
            if ra in valid_roles and rb in valid_roles and min(sa, sb) >= 0.50:
                pass
            else:
                return None
        else:
            # Strict gate on weak/garbled merged boxes: both halves must be genuine high-conf domain/numeric tokens!
            a_ok = (ra in ("refdes", "value", "part_number")) or (sa >= 0.85 and _is_numeric_or_voltage_like(ta_s))
            b_ok = (rb in ("refdes", "value", "part_number")) or (sb >= 0.85 and _is_numeric_or_voltage_like(tb_s))
            if not (a_ok and b_ok and (ra in ("refdes", "value", "part_number") or rb in ("refdes", "value", "part_number"))):
                return None
            if min(sa, sb) < 0.65:
                return None
            mean_new = 0.5 * ((sa + ba) + (sb + bb))
            if mean_new < (float(orig_sc) + orig_bonus + 0.12):
                return None

        ma = dict(orig_meta)
        ma["eocr_verified"] = True
        ma["eocr_score"] = float(sa)
        ma["split_from_merged"] = True
        mb = dict(orig_meta)
        mb["eocr_verified"] = True
        mb["eocr_score"] = float(sb)
        mb["split_from_merged"] = True
        return [
            (_pts_from_xyxy(ga), ta_s, float(sa), da, ma),
            (_pts_from_xyxy(gb), tb_s, float(sb), db, mb),
        ]

    if h_jobs:
        crops_flat: List[np.ndarray] = []
        for _, _, _, _, ca, cb in h_jobs:
            crops_flat.append(ca)
            crops_flat.append(cb)
        preds_h = recognize_general_ocr_crops(crops_flat, strip_borders=True)
        for k, (idx, trigger, ga, gb, ca, cb) in enumerate(h_jobs):
            ta_raw, sa = preds_h[2 * k]
            tb_raw, sb = preds_h[2 * k + 1]
            ta = recover_missing_decimal_dot(str(ta_raw or ""), ca)
            tb = recover_missing_decimal_dot(str(tb_raw or ""), cb)
            rep = _eval_pair(raw_items[idx], trigger, ga, gb, ta, float(sa), "H", tb, float(sb), "H")
            if rep is not None:
                replacements[idx] = rep

    if v_jobs:
        crops_v_flat: List[np.ndarray] = []
        for _, _, _, _, ca, cb in v_jobs:
            crops_v_flat.append(cv2.rotate(ca, cv2.ROTATE_90_CLOCKWISE))
            crops_v_flat.append(cv2.rotate(cb, cv2.ROTATE_90_CLOCKWISE))
        preds_v = recognize_general_dual_orientation(crops_v_flat, strip_borders=True)
        for k, (idx, trigger, ga, gb, ca, cb) in enumerate(v_jobs):
            ta_raw, sa, da = preds_v[2 * k]
            tb_raw, sb, db = preds_v[2 * k + 1]
            ca_up = cv2.rotate(crops_v_flat[2 * k], cv2.ROTATE_180) if da == "V_DOWN" else crops_v_flat[2 * k]
            cb_up = cv2.rotate(crops_v_flat[2 * k + 1], cv2.ROTATE_180) if db == "V_DOWN" else crops_v_flat[2 * k + 1]
            ta = recover_missing_decimal_dot(str(ta_raw or ""), ca_up)
            tb = recover_missing_decimal_dot(str(tb_raw or ""), cb_up)
            rep = _eval_pair(raw_items[idx], trigger, ga, gb, ta, float(sa), da, tb, float(sb), db)
            if rep is not None:
                replacements[idx] = rep

    if not replacements:
        return list(raw_items)

    out_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    for idx, item in enumerate(raw_items):
        if idx in replacements:
            out_items.extend(replacements[idx])
        else:
            out_items.append(item)
    return out_items
