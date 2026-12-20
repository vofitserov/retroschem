"""Pure OCR-confusion repairs (part numbers, noisy RefDes pairs, glued RefDes+value)."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .parts import _KNOWN_PART_HINTS
from .common import (
    _CAP_VOLT_RATINGS,
    _E24_RES_INT_VALS,
    _REFDES_PREFIX_TO_HINT,
    _RE_REFDES,
    _STD_CAP_P_VALS,
    _canonicalize_refdes,
    _strip_edge_noise,
)


def _pn_strip_suffixes(up: str) -> str:
    """Strip multiplicity / half-package / hFE-rank-list / stray trailing suffixes."""
    # Strip trailing Japanese service manual multiplicity suffix like 'x2', '×2', 'x4', or '-1'
    # (never strip '-140' on WZ-140, '-320' on BZ-320, '-02' on ERC01-02, '-41' on M4C-41, or '-P'!)
    if up.startswith(("WZ", "BZ", "ERC", "EQA", "M4", "S1B", "S2B", "STV")):
        up = re.sub(r"[X×]\d+$", "", up)
    else:
        up = re.sub(r"(?:[X×]\d+|-\d)$", "", up)
    # Strip trailing half-package suffix on dual power ICs like 'STK-463/2' -> 'STK-463'
    m_stk_half = re.fullmatch(r"(STK-?\d{3,4})/[12]", up)
    if m_stk_half:
        up = m_stk_half.group(1)
    # Strip comma-separated JIS hFE rank lists (e.g. '2SC458C,D' -> '2SC458C', '2SC1815-Y,GR' -> '2SC1815'),
    # while PRESERVING clean single hyphenated hFE gain-rank suffixes ('2SC1923-O', '2SC1815-GR', '2SA733-P', '2SC496-Y')!
    m_jis_rank_list = re.fullmatch(
        r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)(?:,(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B)(?:,[A-Z]{1,2})?|-(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B),[A-Z]{1,2})",
        up,
    )
    if m_jis_rank_list:
        up = m_jis_rank_list.group(1)
    # Strip stray trailing hyphen or lone 'X' multiplicity fragment (e.g. 'STV3HX' -> 'STV3H', 'AHA56W-' -> 'AHA56W')
    up = up.rstrip("-")
    if len(up) >= 5 and up.endswith("X") and up[:-1] in _KNOWN_PART_HINTS:
        up = up[:-1]
    # Strip OCR-confused '×N' multiplicity suffix ('V4'/'K4'/'Y2') ONLY when exact base is in _KNOWN_PART_HINTS
    # (e.g. '1S1886K4' / '1S1886V4' -> '1S1886')
    m_mult_ocr = re.fullmatch(r"(.{5,})[VKY]([2-6])", up)
    if m_mult_ocr and m_mult_ocr.group(1) in _KNOWN_PART_HINTS:
        up = m_mult_ocr.group(1)
    return up


def _pn_repair_opa_prefix(up: str) -> str:
    """Remove stray internal comma/dot in OPA part numbers like QPA,2134; QPA -> OPA."""
    up = re.sub(r"^([OQ]PA)[.,](\d{3,4})", r"OPA\2", up)
    if up.startswith("QPA") and len(up) >= 6 and up[3:6].isdigit():
        up = "OPA" + up[3:]
    return up


def _pn_strip_leading_noise(up: str) -> str:
    """Recover JIS / diode part numbers glued to leading scan or RefDes noise."""
    # Recover JIS part number with leading scan/refdes prefix noise (e.g. 'LO.025C1312' -> '25C1312', 'Q2SK55' -> '2SK55')
    m_emb_jis = re.search(r"(2[S5][ABCDKJ][0-9A-Z]{2,5})$", up)
    if m_emb_jis and len(up) > len(m_emb_jis.group(1)):
        cand_jis = m_emb_jis.group(1)
        if re.match(r"^2[S5][ABCDKJ]\d{2,4}[A-Z]{0,2}$", cand_jis) or (
            "2S" + cand_jis[2:] in _KNOWN_PART_HINTS
        ):
            up = cand_jis
    else:
        # Recover glued RefDes + diode/zener part number (e.g. 'DeW06A' -> 'W06A', 'D6WO6A' -> 'WO6A', 'D11S2473' -> '1S2473')
        m_emb_dio = re.match(
            r"^[QD][0-9A-Z,.:;]{0,3}(W[O0]6[A-C]|1[S5]\d{4}|STV\d[A-Z]|ERC[0-9OQIL]{2}-?[0-9OQIL]{2}|[WB]Z-?\d{2,3})$",
            up,
        )
        if m_emb_dio:
            up = m_emb_dio.group(1)
    return up


def _pn_repair_erc(up: str) -> str:
    """Fuji Electric ERC rectifier diode repair: ERCO1-02 / ERC01-O2 / ERC0I-02 / ERC0102 -> ERC01-02."""
    m_erc = re.match(r"^ERC([0-9OQIL]{2})-?([0-9OQIL]{2})([A-Z]?)$", up)
    if m_erc:
        erc_tr = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1"})
        a_e = m_erc.group(1).translate(erc_tr)
        b_e = m_erc.group(2).translate(erc_tr)
        if a_e.isdigit() and b_e.isdigit():
            up = f"ERC{a_e}-{b_e}{m_erc.group(3)}"
    return up


def _pn_repair_w0x(up: str) -> str:
    """Strip glued 'OR'/'0R' on known parts and normalize WO6A / WO3B -> W06A / W03B."""
    if len(up) >= 6 and up.endswith(("OR", "0R")) and up[:-2] in _KNOWN_PART_HINTS:
        up = up[:-2]
    if re.fullmatch(r"WO[36][A-C]", up):
        up = "W0" + up[2:]
    return up


def _pn_repair_upc(up: str) -> str:
    """NEC stylized italic μPC prefix repair ('从PC577H'/'μPC1161'/'APC577H'/'C577H' -> 'UPC...').

    Only accepted when the candidate is an exact hit in _KNOWN_PART_HINTS.
    """
    m_upc = re.fullmatch(r"[AUI1L\u039c\u03bc\u00b5]?PC(\d{3,4}[A-Z]{0,2})", up)
    if m_upc:
        cand_upc = "UPC" + m_upc.group(1)
        if cand_upc in _KNOWN_PART_HINTS:
            up = cand_upc
    else:
        # Clipped stylized 'μP' prefix leaving NEC SIP package tail ('C577H' -> 'UPC577H');
        # requires a non-capacitor package suffix.
        m_upc_c = re.fullmatch(r"C(\d{3,4}[HFGKMNPQSTW])", up)
        if m_upc_c:
            cand_upc_c = "UPC" + m_upc_c.group(1)
            if cand_upc_c in _KNOWN_PART_HINTS:
                up = cand_upc_c
    return up


def _pn_repair_package_suffix_l(up: str) -> str:
    """Package suffix '-I'/'-1' -> '-L' on exact known hyphenated parts (e.g. 'RC4558P-I' -> 'RC4558P-L')."""
    if up.endswith(("-I", "-1")) and (up[:-1] + "L") in _KNOWN_PART_HINTS:
        up = up[:-1] + "L"
    return up


def _pn_repair_yamaha_ig(up: str) -> str:
    """Yamaha custom IG0xxxx IC repair ('1G02920'->'IG02920', '602950'->'IG02950'); exact known hits only."""
    m_ig = re.fullmatch(r"(?:[1IL]?[G6])(0\d{4}[A-Z]?)", up)
    if m_ig:
        cand_ig = "IG" + m_ig.group(1)
        if cand_ig in _KNOWN_PART_HINTS:
            up = cand_ig
    return up


def _pn_normalize_stv(up: str) -> str:
    """Normalize STV-3H -> STV3H."""
    m_stv = re.fullmatch(r"STV-(\d[A-Z]?)", up)
    if m_stv:
        up = "STV" + m_stv.group(1)
    return up


def _pn_repair_m4(up: str) -> str:
    """Toshiba M4C-41 bridge rectifier repair (e.g. 'M4C-4D', 'M4C-4I', 'M4C41' -> 'M4C-41')."""
    m_m4 = re.fullmatch(r"M4([A-Z])-?([0-9ILOD]{2})", up)
    if m_m4:
        m4_tr = str.maketrans({"I": "1", "L": "1", "D": "1", "O": "0"})
        d_m4 = m_m4.group(2).translate(m4_tr)
        if d_m4.isdigit():
            up = f"M4{m_m4.group(1)}-{d_m4}"
    return up


def _pn_repair_toshiba_0xz(up: str) -> str:
    """Toshiba 02Z / 05Z Zener diode repair (e.g. '02ZI5A', 'O2Z15A', '02Z1SA' -> '02Z15A')."""
    m_02z = re.fullmatch(r"[0O]([25])Z([0-9IOLS]{1,2}(?:\.[0-9IOLS])?)([A-Z]{0,2})", up)
    if m_02z:
        z_tr = str.maketrans({"I": "1", "L": "1", "O": "0", "S": "5"})
        v_str = m_02z.group(2).translate(z_tr)
        if re.fullmatch(r"\d{1,2}(?:\.\d)?", v_str):
            up = f"0{m_02z.group(1)}Z{v_str}{m_02z.group(3)}"
    return up


def _pn_repair_jis_and_vintage(up: str) -> str:
    """JIS 5<->S / 1S diode repairs and high-specificity vintage clipped/merged part shapes (first match wins)."""
    # JIS 5<->S repair: 25A/B/C/D/K/J -> 2SA/B/C/D/K/J (including digit-glitched body or hFE suffix like '25C1923-O')
    if re.match(r"^25[ABCDKJ][0-9A-Z]{2,5}(?:-[A-Z]{1,2})?$", up):
        up = "2S" + up[2:]
    # JIS 1S diode repair: 15xxxx / ISxxxx / ISI885 / LSxxxx -> 1Sxxxx (e.g. 152473, IS2473 -> 1S2473, ISI885 -> 1S1885)
    elif re.match(r"^(?:15|[1IL][S5])[0-9IOLS]{4}[A-Z]{0,2}$", up):
        m_1s = re.fullmatch(r"(?:15|[1IL][S5])([0-9IOLS]{4})([A-Z]{0,2})", up)
        if m_1s:
            d_tr = str.maketrans({"I": "1", "L": "1", "O": "0", "S": "5"})
            body_1s = m_1s.group(1).translate(d_tr)
            if body_1s.isdigit():
                up = "1S" + body_1s + m_1s.group(2)
    # Common 7<->1 OCR confusion on 1S2473 diode (1S2413 -> 1S2473)
    elif up == "1S2413":
        up = "1S2473"
    # Low-DPI Pioneer SX-550 specific clipped JIS prefixes (high specificity!)
    elif re.match(r"^[3B58]?2473$", up):
        up = "1S2473"
    elif re.match(r"^[35]5C(?:345|945)$", up) or up == "250945":
        up = "2SC945"
    elif re.match(r"^2SC743[68]$", up):
        up = "2SC1438"
    elif re.match(r"^[0-9A-Z]?\.?[HKX][A4][IJ1][1I]?3[7T]$", up):
        up = "HA1137"
    elif re.match(r"^[0-9A-Z]?\.?[HKA][A4][IJ1R(]?[1I]?[5S]6[WN]?(?:-?P)?$", up) and (
        "56W" in up or "S6W" in up or "56N" in up or "S6N" in up or up.startswith("HA")
    ):
        up = "HA1156W-P" if up.endswith("P") else "HA1156W"
    elif re.fullmatch(r"1156[WN]-?P?", up):
        up = "HA1156W-P" if up.endswith("P") else "HA1156W"
    elif re.match(r"^[0-9A-Z]?\.?H[A4][/IJL1][IJL1]?2[1IL][1IL]$", up):
        up = "HA11211"
    elif re.match(r"^0P\.?[A4](\d{3,4}[A-Z]{0,2})$", up):
        m_opa = re.fullmatch(r"0P\.?[A4](\d{3,4}[A-Z]{0,2})", up)
        if m_opa:
            up = "OPA" + m_opa.group(1)
    elif re.match(r"^0P(07|27|37|275|177)[A-Z]?$", up):
        up = "O" + up[1:]
    elif re.match(r"^2[S5]A735$", up):
        up = "2SA735"
    elif re.match(r"^S([ABCDKJ]\d{3,4}[A-Z]?)$", up):
        # Clipped leading '2' on known Japanese JIS transistor (e.g. SA725 -> 2SA725, SC1312 -> 2SC1312)
        pref_2 = "2" + up
        if pref_2 in _KNOWN_PART_HINTS or pref_2[:-1] in _KNOWN_PART_HINTS:
            up = pref_2
    elif re.match(r"^([ABCDKJ])(\d{4}[A-Z]?)$", up):
        # 4-digit clipped Japanese transistor shorthand (e.g. C1312 -> 2SC1312)
        pref_2s = "2S" + up
        if pref_2s in _KNOWN_PART_HINTS or pref_2s[:-1] in _KNOWN_PART_HINTS:
            up = pref_2s
    return up


def _pn_strip_trailing_one(up: str) -> str:
    """Strip stray trailing '1'/'I' artifact on known parts (e.g. 'TA7136P1x2' -> 'TA7136P')."""
    if len(up) >= 6 and up[-1] in ("1", "I") and up[:-1] in _KNOWN_PART_HINTS:
        up = up[:-1]
    return up


def _pn_repair_clipped_ic_lead(up: str) -> str:
    """Clipped leading-letter vintage IC repair ('A1201'->'HA1201', 'A7060'->'TA7060'); exact known hits only.

    Also repairs trailing '0' misread for 'C' on 2SC458C.
    """
    if re.fullmatch(r"A-?\d{4}[A-Z]{0,2}", up) and up not in _KNOWN_PART_HINTS:
        for lead_ch in ("H", "T", "L"):
            cand_ic = lead_ch + up
            if cand_ic in _KNOWN_PART_HINTS:
                up = cand_ic
                break
    if up == "2SC4580":
        up = "2SC458C"
    return up


def _pn_repair_jis_digit_slots(up: str) -> str:
    """JIS digit-slot letter->digit repair ('2SAT33'->'2SA733', '2SK3OAW'->'2SK30AW'); exact known hits only."""
    _m_jis_rank_split = re.fullmatch(r"(2S[ABCDKJ][0-9A-Z]{2,5})(-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?", up)
    if _m_jis_rank_split and _m_jis_rank_split.group(1) not in _KNOWN_PART_HINTS:
        _jis_base_raw = _m_jis_rank_split.group(1)
        _jis_rank_sfx = _m_jis_rank_split.group(2) or ""
        pref_jis = _jis_base_raw[:3]
        body_jis = _jis_base_raw[3:]
        m_grade = re.match(r"^(.+?)([A-Z]{0,2})$", body_jis)
        if m_grade:
            # Try translating common OCR letter->digit glitches in the numeric body
            digit_trans = str.maketrans({"T": "7", "B": "8", "O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "R": "5", "F": "5", "Z": "2"})
            for g_len in (0, 1, 2):
                if len(body_jis) - g_len < 2:
                    continue
                num_part = body_jis[: len(body_jis) - g_len].translate(digit_trans)
                grade_part = body_jis[len(body_jis) - g_len :]
                if num_part.isdigit():
                    repaired_jis = pref_jis + num_part + grade_part
                    if repaired_jis in _KNOWN_PART_HINTS:
                        up = repaired_jis + _jis_rank_sfx
                        break
    return up


def _pn_repair_wz_bz(up: str) -> str:
    """WZ/BZ zener hyphen normalization (WZ140 -> WZ-140) and clipped 'W' repair ('1Z-140' -> 'WZ-140', known only)."""
    if re.fullmatch(r"[WB]Z\d{2,3}[A-Z]?", up):
        up = up[:2] + "-" + up[2:]
    else:
        m_wz_clip = re.fullmatch(r"[1IVL]Z-?(\d{2,3}[A-Z]?)", up)
        if m_wz_clip:
            cand_wz = "WZ-" + m_wz_clip.group(1)
            if cand_wz in _KNOWN_PART_HINTS:
                up = cand_wz
    return up


def _pn_repair_hitachi_hz(up: str) -> str:
    """Hitachi HZ-series Zener repair (dash/grade artifact as '1'/'I', e.g. 'HZ61B'/'HZ6IB'/'HZ6B1' -> 'HZ6B')."""
    if up.startswith("HZ") and up not in _KNOWN_PART_HINTS:
        m_hz_ins = re.fullmatch(r"HZ(\d{1,2})[1I]([A-C])", up)
        if m_hz_ins:
            cand_hz = f"HZ{m_hz_ins.group(1)}{m_hz_ins.group(2)}"
            if cand_hz in _KNOWN_PART_HINTS:
                up = cand_hz
        else:
            m_hz_tr = re.fullmatch(r"HZ(\d{1,2}[A-C])[12]", up)
            if m_hz_tr:
                cand_hz = f"HZ{m_hz_tr.group(1)}"
                if cand_hz in _KNOWN_PART_HINTS:
                    up = cand_hz
    return up


# Ordered repair pipeline: each step maps the current upper-cased candidate to its repaired form.
_PART_NUMBER_REPAIR_STEPS = (
    _pn_strip_suffixes,
    _pn_repair_opa_prefix,
    _pn_strip_leading_noise,
    _pn_repair_erc,
    _pn_repair_w0x,
    _pn_repair_upc,
    _pn_repair_package_suffix_l,
    _pn_repair_yamaha_ig,
    _pn_normalize_stv,
    _pn_repair_m4,
    _pn_repair_toshiba_0xz,
    _pn_repair_jis_and_vintage,
    _pn_strip_trailing_one,
    _pn_repair_clipped_ic_lead,
    _pn_repair_jis_digit_slots,
    _pn_repair_wz_bz,
    _pn_repair_hitachi_hz,
)


def _repair_part_number_ocr(cand: str) -> str:
    """
    Repair high-confidence low-DPI OCR confusions in semiconductor/IC part numbers:
    - Japanese JIS 5<->S: 25A726 -> 2SA726, 25C1312 -> 2SC1312, 25K30AW -> 2SK30AW, 152473 -> 1S2473
    - Diode I/L<->1 & Fuji ERC O<->0: IS2473 -> 1S2473, ERCO1-02 -> ERC01-02, WO6A -> W06A
    - Glued RefDes prefix: Q2SK55 -> 2SK55, DeW06A -> W06A
    - Clipped leading '2' on known JIS parts: SA725 -> 2SA725, SC1312 -> 2SC1312, C1312 -> 2SC1312
    - Op-Amp O<->Q: QPA2134 / QPA,2134 -> OPA2134
    - Vintage Pioneer/Hitachi IC low-DPI merges: HAJI3T / HAJ13T -> HA1137, AHA56W / HAJ156W -> HA1156W
    - Missing hyphen in WZ140 -> WZ-140, BZ320 -> BZ-320
    """
    up = cand.upper().strip()
    for step in _PART_NUMBER_REPAIR_STEPS:
        up = step(up)
    return up


def _parse_refdes_sequence(seq_str: str) -> Tuple[List[str], Optional[str]]:
    """
    Parse a multi-refdes sequence like:
      'Q1, Q2' -> (['Q1', 'Q2'], 'npn')
      'Q5, Q6' -> (['Q5', 'Q6'], 'npn')
      'D1, D2' -> (['D1', 'D2'], 'diode')
      'Q3,4' -> (['Q3', 'Q4'], 'npn')
      'TR1, TR2' -> (['Q1', 'Q2'], 'npn')
      'Q1-Q3' / 'Q1~Q3' -> (['Q1', 'Q2', 'Q3'], 'npn')
      'Q1/Q2' -> (['Q1', 'Q2'], 'npn')
    Returns (canonical_refdes_list, comp_hint) or ([], None).
    """
    s = seq_str.strip().rstrip(":;,")
    if not s:
        return [], None

    # Handle range form: Q1-Q3, Q1~Q4, D1-D2
    m_rng = re.fullmatch(
        r"(TR|ZD|CR|IC|VR|RV|R|C|L|T|D|Q|J|M|U|V|B)(\d{1,3})\s*[-~]\s*(?:\1)?(\d{1,3})",
        s,
        re.IGNORECASE,
    )
    if m_rng:
        pref, a_s, b_s = m_rng.groups()
        a, b = int(a_s), int(b_s)
        if 0 < b - a <= 6:
            out: List[str] = []
            hint: Optional[str] = None
            for k in range(a, b + 1):
                c_ref, _, h = _canonicalize_refdes(pref, str(k))
                out.append(c_ref)
                hint = h
            return out, hint

    # Comma / slash / ampersand separated list
    has_slash = "/" in s
    parts = [p.strip() for p in re.split(r"[,/&]+", s) if p.strip()]
    if len(parts) < 2:
        return [], None

    # Guard against electrolytic capacitor value/voltage ratings misparsed as slash RefDes pairs
    # (e.g. 'C24/50' from 'C24 1/50', 'C241/5' from 'C24 1/50', or 'j0Q/35' from '100/35' -> NEVER 'C24, C50' or 'C241, C5'!)
    if has_slash and len(parts) == 2:
        p0_c = _strip_edge_noise(parts[0])
        p1_c = _strip_edge_noise(parts[1])
        m0 = _RE_REFDES.fullmatch(p0_c)
        if m0 and re.fullmatch(r"\d{1,3}", p1_c):
            n0_s = m0.group(2)
            if p1_c in _CAP_VOLT_RATINGS:
                if (not n0_s.isdigit()) or n0_s.startswith("0") or abs(int(p1_c) - int(n0_s)) > 4:
                    return [], None
            if m0.group(1).upper() == "C" and n0_s.isdigit() and len(n0_s) >= 3 and len(p1_c) == 1:
                return [], None

    ref_list: List[str] = []
    last_pref: Optional[str] = None
    hint: Optional[str] = None

    for p in parts:
        p_clean = _strip_edge_noise(p)
        m_full = _RE_REFDES.fullmatch(p_clean)
        if m_full:
            if m_full.group(2).startswith("0"):
                return [], None
            last_pref = m_full.group(1).upper()
            c_ref, _, h = _canonicalize_refdes(last_pref, m_full.group(2))
            ref_list.append(c_ref)
            hint = hint or h
        elif last_pref is not None and re.fullmatch(r"[1-9]\d{0,2}[A-Za-z]?", p_clean):
            c_ref, _, h = _canonicalize_refdes(last_pref, p_clean)
            ref_list.append(c_ref)
            hint = hint or h
        else:
            return [], None

    if len(ref_list) >= 2:
        return ref_list, hint
    return [], None


def _repair_noisy_refdes_pair(seq_str: str) -> Tuple[List[str], Optional[str]]:
    """
    Recover vintage schematic shared semiconductor/diode RefDes headers whose tiny
    subscript digits suffered OCR confusion (e.g. 'Qs, Q6' -> ['Q5', 'Q6'],
    'Q14, Qt5' -> ['Q14', 'Q15'], 'Qn, Q8' -> ['Q7', 'Q8'], 'Qn, Q12' -> ['Q11', 'Q12'],
    'Ds, D4' -> ['D3', 'D4'], 'Ds, De' -> ['D5', 'D6'], 'Dr~ D10' -> ['D7'..'D10']).
    Strict safety: ONLY accepts same-prefix Q/D pairs/ranges with `1 <= a < b <= a + 4`.
    """
    s = seq_str.strip().rstrip(":;,.")
    if not s:
        return [], None
    exact, hint = _parse_refdes_sequence(s)
    if len(exact) >= 2:
        return exact, hint

    m = re.fullmatch(
        r"([QD])([0-9A-Za-z.:?]{1,3})\s*([,~.-])\s*\1([0-9A-Za-z.:?]{1,3})",
        s,
        re.IGNORECASE,
    )
    if not m:
        return [], None
    pref = m.group(1).upper()
    raw_a, sep, raw_b = m.group(2), m.group(3), m.group(4)

    sub_trans = str.maketrans({
        "s": "5", "S": "5",
        "t": "1", "T": "1", "i": "1", "I": "1", "l": "1", "L": "1",
        "e": "6", "b": "6",
        "r": "7", "n": "7",
        "o": "0", "O": "0", "q": "0", "Q": "0",
        "g": "9", "G": "9",
        "z": "2", "Z": "2",
        "B": "8",
    })

    def _to_int_clean(tok: str) -> Optional[int]:
        c = re.sub(r"[^0-9]", "", tok)
        if c and c == re.sub(r"[.:?]", "", tok) and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 80 else None
        return None

    def _to_int_rep(tok: str) -> Optional[int]:
        c = re.sub(r"[.:?]", "", tok).translate(sub_trans)
        if c.isdigit() and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 80 else None
        return None

    ca, cb = _to_int_clean(raw_a), _to_int_clean(raw_b)
    ra, rb = _to_int_rep(raw_a), _to_int_rep(raw_b)

    a: Optional[int] = None
    b: Optional[int] = None
    if sep == "~":
        # Tilde range (e.g. 'Dr~ D10' -> 7..10, 'Dn~ D14' -> 11..14)
        b = cb if cb is not None else rb
        a = ca if ca is not None else ra
        if b is not None and (a is None or not (1 <= a < b <= a + 4)):
            if b >= 4:
                a = b - 3
        if a is not None and b is not None and 1 <= a < b <= a + 4:
            out = [f"{pref}{k}" for k in range(a, b + 1)]
            return out, _REFDES_PREFIX_TO_HINT.get(pref)
        return [], None

    # Comma / dot / dash pair
    if ca is not None and rb is not None and ca < rb <= ca + 2:
        a, b = ca, rb
    elif cb is not None and ra is not None and 1 <= ra < cb <= ra + 2:
        a, b = ra, cb
    elif cb is not None and cb >= 2:
        a, b = cb - 1, cb
    elif ca is not None and ca >= 1:
        a, b = ca, ca + 1
    elif ra is not None and rb is not None and 1 <= ra < rb <= ra + 2:
        a, b = ra, rb
    elif ra is not None and ra >= 1 and rb is None:
        a, b = ra, ra + 1

    if a is not None and b is not None and 1 <= a < b <= a + 2:
        return [f"{pref}{a}", f"{pref}{b}"], _REFDES_PREFIX_TO_HINT.get(pref)
    return [], None


def _split_glued_refdes_value(tok_str: str) -> Optional[Tuple[Optional[str], str]]:
    """
    Split a vintage schematic label where RapidOCR fused RefDes and Value without whitespace,
    e.g. 'R603.6K' -> ('R60', '3.6K'), 'R9560K' -> ('R9', '560K'), 'Rn560K' -> (None, '560K'),
    'Cios10/25' -> (None, '10/25'), 'Cn0.0035' -> (None, '0.0035'), 'L918uH' -> (None, '18uH').
    Returns (clean_refdes_or_None, value_str) or None.
    """
    s = _strip_edge_noise(tok_str)
    if len(s) < 4:
        return None
    m_pref = re.match(r"^(VR|VC|TC|ZD|R|C|L)(.+)$", s, re.IGNORECASE)
    if not m_pref:
        return None
    pref = m_pref.group(1).upper()
    rest = m_pref.group(2)
    if len(rest) < 3:
        return None

    def _clean_ref(head: str) -> Optional[str]:
        if re.fullmatch(r"\d{1,3}[A-Za-z]?", head):
            return f"{pref}{head.upper()}"
        return None

    if pref in ("R", "VR"):
        # 1. Decimal + K/M at end: e.g. R603.6K, R554.3K, Re11.1K, Rg6.8K, Ras5.1K
        m_dec = re.search(r"(\d\.\d+[KkMm])$", rest)
        if m_dec and m_dec.start() >= 1:
            head = rest[: m_dec.start()]
            return (_clean_ref(head), m_dec.group(1))
        # 2. Integer + K/M at end: pick longest standard E24 value leaving a plausible 1-3 char refdes suffix
        m_km = re.search(r"(\d+)([KkMm])$", rest)
        if m_km:
            digits = m_km.group(1)
            unit = m_km.group(2)
            pre_non_digit = rest[: m_km.start()]
            # If non-digit garbled subscript precedes digits (e.g. Rn560K, Rs22K, Rm51K)
            if pre_non_digit:
                # Try full digit run first, then suffix E24 (e.g. Rs147K -> head='s1', val='47K')
                for k in range(len(digits)):
                    cand_d = digits[k:]
                    if not cand_d or len(cand_d) > 3:
                        continue
                    if int(cand_d) in _E24_RES_INT_VALS:
                        return (None, f"{cand_d}{unit}")
            elif len(digits) >= 2:
                # Pure digits like R6411K, R9560K, R63910K, R128100K: leave 1..3 refdes digits + E24 value
                for val_len in (3, 2, 1):
                    if len(digits) - val_len < 1 or len(digits) - val_len > 3:
                        continue
                    head_d = digits[: len(digits) - val_len]
                    cand_d = digits[len(digits) - val_len :]
                    if int(cand_d) in _E24_RES_INT_VALS:
                        return (_clean_ref(head_d), f"{cand_d}{unit}")
        # 3. Bare resistor ohms glued to 1-2 digit refdes: e.g. R2100 -> ('R2', '100'), Ru100 -> (None, '100')
        m_bare = re.fullmatch(r"([A-Za-z0-9]{1,3}?)(\d{2,3})", rest)
        if m_bare:
            head_b, tail_b = m_bare.group(1), m_bare.group(2)
            if int(tail_b) in {10, 22, 33, 47, 56, 68, 100, 120, 150, 180, 220, 270, 300, 330, 470, 510, 560, 680}:
                if re.fullmatch(r"\d{1,2}", head_b):
                    return (_clean_ref(head_b), tail_b)
                if re.fullmatch(r"[A-Za-z]{1,2}", head_b):
                    return (None, tail_b)

    elif pref in ("C", "VC", "TC"):
        # 1. Electrolytic <num>/<volt> at end: e.g. Cios10/25, Cm47/25, Cn220/6, Cso100/25, C320.47/10
        m_el = re.search(r"((?:0\.\d+|\d+(?:\.\d+)?)/\d+(?:\.\d+)?[Vv]?)$", rest)
        if m_el and m_el.start() >= 1:
            tail = m_el.group(1)
            head = rest[: m_el.start()]
            # If digits were fused before '/', e.g. C43100/25 -> trim leading refdes digits if needed
            num_part, volt_part = tail.split("/", 1)
            v_clean = volt_part.rstrip("Vv")
            if v_clean in _CAP_VOLT_RATINGS:
                if "." not in num_part and len(num_part) >= 3 and not head.isdigit():
                    # e.g. Cso100/25 -> head='so', num='100' (valid!)
                    if int(num_part) in {1, 2, 3, 4, 10, 22, 33, 47, 100, 220, 330, 470, 1000}:
                        return (_clean_ref(head), tail)
                    for vlen in (3, 2, 1):
                        if len(num_part) > vlen and int(num_part[-vlen:]) in {1, 2, 3, 4, 10, 22, 33, 47, 100, 220, 330, 470}:
                            return (None, f"{num_part[-vlen:]}/{volt_part}")
                return (_clean_ref(head), tail)
        # 2. Decimal-uF at end: e.g. Cn0.0035, C180.01
        m_duf = re.search(r"(0\.\d{1,5})$", rest)
        if m_duf and m_duf.start() >= 1:
            return (_clean_ref(rest[: m_duf.start()]), m_duf.group(1))
        # 3. Picofarad/Nanofarad at end: e.g. Cn147P, C1s56P, Cns15P, Co56P, C10839P
        m_pn = re.search(r"(\d+)([PpNn])$", rest)
        if m_pn:
            digits = m_pn.group(1)
            unit = m_pn.group(2)
            pre = rest[: m_pn.start()]
            if pre:
                for k in range(len(digits)):
                    cand_d = digits[k:]
                    if cand_d and int(cand_d) in _STD_CAP_P_VALS:
                        return (None, f"{cand_d}{unit}")
            elif len(digits) >= 3:
                for vlen in (4, 3, 2, 1):
                    if 1 <= len(digits) - vlen <= 3:
                        cand_d = digits[len(digits) - vlen :]
                        if int(cand_d) in _STD_CAP_P_VALS:
                            return (_clean_ref(digits[: len(digits) - vlen]), f"{cand_d}{unit}")

    elif pref == "L":
        # e.g. L918uH, L318uH, L12.2uH
        m_ldec = re.search(r"(\d+\.\d+[uµμm][Hh])$", rest)
        if m_ldec and m_ldec.start() >= 1:
            return (_clean_ref(rest[: m_ldec.start()]), m_ldec.group(1))
        m_lint = re.search(r"(\d+)([uµμm][Hh])$", rest)
        if m_lint:
            digits = m_lint.group(1)
            unit = m_lint.group(2)
            pre = rest[: m_lint.start()]
            if pre:
                return (None, f"{digits}{unit}")
            if len(digits) >= 3:
                for vlen in (2, 3, 1):
                    if 1 <= len(digits) - vlen <= 2:
                        cand_d = digits[len(digits) - vlen :]
                        if int(cand_d) in _E24_RES_INT_VALS:
                            return (_clean_ref(digits[: len(digits) - vlen]), f"{cand_d}{unit}")

    return None
