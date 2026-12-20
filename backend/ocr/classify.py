"""Pure text classification: OCR text -> role / comp_hint / parsed value."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

from ..vintage_library import VINTAGE_MODELS, format_si_value, parse_spice_value
from ..vector_decomp.schema import AnnotatedTextToken
from .parts import _DISPLAY_CASE_PARTS, _KNOWN_PART_HINTS, _PART_FAMILY_RULES
from .common import (
    _CAP_VOLT_RATINGS,
    _E24_BARE_RES_VALS,
    _PROSE_STOPWORDS,
    _RE_ANT_BARE,
    _RE_NET_LABEL,
    _RE_REFDES,
    _RE_SHORT_NUM_OR_VOLT,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _canonicalize_refdes,
    _has_ascii_alnum,
    _strip_edge_noise,
)
from .repair import _parse_refdes_sequence, _repair_noisy_refdes_pair, _repair_part_number_ocr


def _match_part_number(token_str: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """
    Test if a single token is a recognized semiconductor/IC/op-amp/diode part number.
    Returns (canonical_part_number, comp_hint, spice_model_or_None) or None.
    """
    if not token_str or len(token_str) < 3:
        return None
    repaired = _repair_part_number_ocr(token_str)
    if not repaired or len(repaired) < 3:
        return None

    # 1. Exact lookup in curated knowledge base (also strip single hyphenated JIS hFE gain-rank for lookup!)
    _m_jis_sfx = re.fullmatch(r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)(-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))", repaired)
    lookup_key = _m_jis_sfx.group(1) if _m_jis_sfx else repaired
    hint: Optional[str] = _KNOWN_PART_HINTS.get(repaired) or _KNOWN_PART_HINTS.get(lookup_key)
    if hint is None:
        # Try stripping 1-char grade suffix (e.g. BC547B -> BC547, 2SK30AW -> 2SK30A, 1N4148W -> 1N4148)
        for trim in (1, 2):
            if len(lookup_key) - trim >= 4 and lookup_key[:-trim] in _KNOWN_PART_HINTS:
                # Only inherit if suffix is alphabetic or package suffix like -P, W, A, B, C, GR, BL
                suf = lookup_key[-trim:]
                if re.fullmatch(r"[A-Z-]{1,2}", suf):
                    hint = _KNOWN_PART_HINTS[lookup_key[:-trim]]
                    break
        # Also recover exact hyphenated known parts with 1-2 trailing grazed-junction noise digits
        # (e.g. Toshiba bridge rectifier 'M4C-41' touching a junction dot read as 'M4C-415' / 'M4C-4159')
        if hint is None and "-" in repaired and not _m_jis_sfx:
            for trim in (1, 2):
                cand_base = repaired[:-trim]
                if len(cand_base) >= 6 and "-" in cand_base and cand_base in _KNOWN_PART_HINTS:
                    repaired = cand_base
                    hint = _KNOWN_PART_HINTS[cand_base]
                    break

    # 2. Regex family rules
    if hint is None:
        for pat, fam_hint in _PART_FAMILY_RULES:
            if pat.fullmatch(repaired):
                hint = fam_hint
                break

    if hint is None:
        return None

    # Preserve exact display casing for special parts like uA741 / uPC16C
    display = _DISPLAY_CASE_PARTS.get(repaired, repaired)
    if display.startswith("UA741"):
        display = "uA741" + display[5:]

    # Resolve matching SPICE model in VINTAGE_MODELS (if available)
    spice_model: Optional[str] = None
    up_disp = display.upper()
    up_disp_base = _m_jis_sfx.group(1) if _m_jis_sfx else up_disp
    if up_disp_base in ("LM741", "UA741", "MC1741"):
        spice_model = "uA741"
    else:
        for mk in VINTAGE_MODELS:
            mku = mk.upper()
            if mku == up_disp or mku == up_disp_base:
                spice_model = mk
                break
        if spice_model is None:
            for mk in VINTAGE_MODELS:
                mku = mk.upper()
                if up_disp_base.startswith(mku) and 1 <= len(up_disp_base) - len(mku) <= 2:
                    if re.fullmatch(r"[A-Z-]{1,2}", up_disp_base[len(mku):]):
                        spice_model = mk
                        break

    return display, hint, spice_model


def _format_normalized_value(val: float, raw_unit: str, comp_hint: Optional[str]) -> str:
    """Format a parsed component value into clean SPICE/schematic notation."""
    if comp_hint == "crystal" or raw_unit == "Hz":
        from ..vintage_library import format_frequency_hz

        return format_frequency_hz(val)
    if comp_hint == "zener" or raw_unit == "V":
        num_str = str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:.3g}"
        return f"{num_str}V"
    if comp_hint == "ind" or raw_unit == "H":
        return f"{format_si_value(val)}H"
    if comp_hint == "current" or raw_unit == "A":
        return f"{format_si_value(val)}A"
    if raw_unit == "Ω" and abs(val - 300.0) < 1e-6:
        return "300Ω"
    if raw_unit == "Ω" and abs(val - 75.0) < 1e-6:
        return "75Ω"
    if comp_hint in ("res", "varres") and 0.01 <= val < 1.0:
        return f"{val:g}"
    return format_si_value(val)


def classify_text_token(raw_text: str) -> Dict[str, Any]:
    """
    Classify a single cleaned OCR token into structured electronics semantics:
    Returns a dict with keys:
      text, role, comp_hint, parsed_value, orig_refdes, spice_model, multiplicity, extra
    """
    t_raw = raw_text.strip()
    if not t_raw or not _has_ascii_alnum(t_raw):
        return {
            "text": "",
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Check bare antenna words before stripping spaces
    m_ant_bare = _RE_ANT_BARE.fullmatch(t_raw)
    if m_ant_bare:
        return {
            "text": "ANT",
            "role": "refdes",
            "comp_hint": "antenna",
            "parsed_value": None,
            "orig_refdes": t_raw if t_raw.upper() != "ANT" else None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Detect explicit multiplicity suffix (e.g. '2SA726x2')
    mult = 1
    m_mult = re.search(r"(?i)[x×](\d)$", t_raw.replace(" ", ""))
    if m_mult:
        mult = max(1, int(m_mult.group(1)))

    t_nospace = (
        t_raw.replace(" ", "")
        .replace("（", "(")
        .replace("）", ")")
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("Ω", "Ω")
    )
    # Guard split electrolytic voltage-rating denominators like '/25', '/16', '/35', '/50', '/63'
    # BEFORE _strip_edge_noise strips the leading '/'!
    m_slash_v = re.fullmatch(r"/(\d+(?:\.\d+)?)[Vv]?", t_nospace)
    if m_slash_v and m_slash_v.group(1) in _CAP_VOLT_RATINGS:
        return {
            "text": t_nospace,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {
                "cap_voltage_rating_fragment": True,
                "voltage_rating": f"{m_slash_v.group(1)}V",
            },
        }

    # Preserve balanced trailing ')' for parenthetical resistor formats like 'S100(1)' or '150(5W)'
    t_paren_cand = re.sub(
        r"^[^A-Za-z0-9+\-.]+|[^A-Za-z0-9+\-.Ω/)]+$",
        "",
        t_nospace,
    )
    if t_paren_cand.endswith(")") and "(" not in t_paren_cand:
        t_paren_cand = t_paren_cand.rstrip(")")

    t_norm = _strip_edge_noise(t_raw.replace(" ", ""))
    if not t_norm:
        return {
            "text": "",
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Special keyword 'zener' -> domain hint (do not overwrite real part number)
    if t_norm.lower() == "zener":
        return {
            "text": "zener",
            "role": "other",
            "comp_hint": "zener",
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"keyword": "zener"},
        }

    # 1. Semiconductor / IC / Op-Amp / Diode Part Number (checked BEFORE refdes so J201/BC109/LM358/TA7136P/UF4004 win!)
    pn_match = _match_part_number(t_norm)
    if pn_match is None and len(t_norm) >= 6 and t_norm.endswith("or"):
        # Vintage schematic alternative-part suffix glued onto part number (e.g. 'WZ130or' -> 'WZ-130')
        pn_match = _match_part_number(t_norm[:-2])
    if pn_match is not None:
        pn_text, pn_hint, spice_model = pn_match
        return {
            "text": pn_text,
            "role": "part_number",
            "comp_hint": pn_hint,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": spice_model,
            "multiplicity": mult,
            "extra": {},
        }

    # 2. Net / Power Rail / Signal Port label
    if _RE_NET_LABEL.fullmatch(t_norm):
        up = t_norm.upper()
        if up in ("GND", "GNO", "GMD", "GMO", "0V", "OV", "AGND", "DGND", "PGND", "EARTH", "COM"):
            return {
                "text": "0",
                "role": "net",
                "comp_hint": "gnd",
                "parsed_value": 0.0,
                "orig_refdes": up if up != "0" else None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        if up in ("+VE", "+V"):
            return {
                "text": "VCC",
                "role": "net",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": up,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        if up in ("-VE", "-V"):
            return {
                "text": "VEE",
                "role": "net",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": up,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        # Signed voltage rail like +12V, +15V, -15V
        m_rail_v = re.fullmatch(r"([+-]\d{1,3}(?:\.\d+)?)V", up)
        parsed_v = float(m_rail_v.group(1)) if m_rail_v else None
        return {
            "text": up,
            "role": "net",
            "comp_hint": None,
            "parsed_value": parsed_v,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 3. Reference Designator (R1, R2L, VR1, VC1, TC1, C4, C1L, Q1, TR1->Q1, ZD1, IC1, U1A, ANT1, V1, B1, L1, T1, J1, D1)
    # Guard against 'I2V' (OCR for '12V' voltage) being misread as current-source RefDes!
    m_i_volt = re.fullmatch(r"[Il](\d{1,2}(?:\.\d+)?)[Vv]", t_norm)
    if m_i_volt:
        v_num = float(f"1{m_i_volt.group(1)}")
        return {
            "text": _format_normalized_value(v_num, "V", "voltage"),
            "role": "value",
            "comp_hint": "voltage",
            "parsed_value": v_num,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"raw_unit": "V"},
        }

    # Repair targeted OCR glitches on refdes seen on real vintage GIFs (RSL->R5L, CSL->C5L, EC4L->C4L, 2C5->C5),
    # 1<->I/l confusion immediately after single-letter prefix (CI06->C106, LI02->L102, RI15->R115, QI03->Q103),
    # and trailing digit-alias letters on vintage subscript RefDes (R6S/R6s->R65, C1o/C5O->C10/C50, R5T->R57, R6g->R69)
    ref_cand = t_norm
    repaired_from: Optional[str] = None
    m_s5 = re.fullmatch(r"([RCLDQTU])S([LR])", ref_cand)
    if m_s5:
        repaired_from = ref_cand
        ref_cand = f"{m_s5.group(1)}5{m_s5.group(2)}"
    else:
        m_i1_ref = re.fullmatch(r"([RCLQDT])([Il])(\d{1,2}[A-Za-z]?)", ref_cand)
        if m_i1_ref:
            repaired_from = ref_cand
            ref_cand = f"{m_i1_ref.group(1)}1{m_i1_ref.group(3)}"
        else:
            m_cap_lead = re.fullmatch(r"(?:[ES2A])(C\d{1,2}[LR]?)", ref_cand)
            if m_cap_lead:
                repaired_from = ref_cand
                ref_cand = m_cap_lead.group(1)
            else:
                # Repair trailing digit-lookalike letter on passive/discrete RefDes (preserve A/B/C/D/L/R/K/M/P/N/U/V!)
                m_tail_alias = re.fullmatch(
                    r"(VR|RV|VC|TC|TR|ZD|CR|R|C|L|T|D|Q|J)([1-9]\d?)([SsOoTtIiZz]|g|q)",
                    ref_cand,
                )
                if m_tail_alias:
                    _tail_digit_map = {
                        "S": "5", "s": "5",
                        "O": "0", "o": "0",
                        "T": "7", "t": "7",
                        "I": "1", "i": "1",
                        "Z": "2", "z": "2",
                        "g": "9", "q": "9",
                    }
                    repaired_from = ref_cand
                    ref_cand = f"{m_tail_alias.group(1)}{m_tail_alias.group(2)}{_tail_digit_map[m_tail_alias.group(3)]}"

    # Repair OCR 'O' -> '0' in Toshiba 2-digit zero-padded multi-letter RefDes ('TRO9'->'TR09', 'ICO1'->'IC01', 'CFO2'->'CF02')
    m_zpad_o = re.fullmatch(r"(TR|IC|CF|VR|RV|ZD)O([1-9][A-DLR]?)", ref_cand, re.IGNORECASE)
    if m_zpad_o:
        repaired_from = repaired_from or ref_cand
        ref_cand = f"{m_zpad_o.group(1).upper()}0{m_zpad_o.group(2).upper()}"

    m_ref = _RE_REFDES.fullmatch(ref_cand)
    if m_ref:
        pref_u = m_ref.group(1).upper()
        num_u = m_ref.group(2).upper()
        # Reject voltage annotations ('I2V', 'V5V', 'Q6V' for '0.6V'), glued resistor/cap
        # values ('R220K', 'R470K', 'R1M', 'C10P'), and invalid leading-zero OCR garbage
        # ('J0Q', 'D001L', 'C0', 'C010') as RefDes — while ALLOWING valid 2-digit zero-padded
        # Japanese service-manual RefDes ('TR03', 'TR04', 'L05', 'L07', 'CF02', 'C08', 'C09', 'D05', 'F01', 'IC01')!
        is_glued_val_suffix = (
            (pref_u == "R" and num_u[-1] in ("K", "M"))
            or (pref_u == "C" and num_u[-1] in ("P", "N", "U"))
            or (pref_u == "F" and num_u[-1] in ("A", "V", "K", "M", "P", "U"))
        )
        is_lowercase_mult = (m_ref.group(1) == "x" and len(num_u) == 1 and num_u.isdigit())
        _zpad_valid_prefs = (
            "R", "C", "L", "D", "Q", "TR", "VR", "RV", "VC", "TC",
            "CF", "IC", "T", "F", "ZD", "CR", "X", "Z",
        )
        is_bad_leading_zero = num_u.startswith("0") and not (
            pref_u in _zpad_valid_prefs
            and bool(re.fullmatch(r"0[1-9][A-DLR]?", num_u))
        )
        if not (
            (pref_u in ("I", "V", "Q", "D") and num_u.endswith("V"))
            or is_bad_leading_zero
            or is_glued_val_suffix
            or is_lowercase_mult
        ):
            canon, orig, hint = _canonicalize_refdes(pref_u, m_ref.group(2))
            return {
                "text": canon,
                "role": "refdes",
                "comp_hint": hint,
                "parsed_value": None,
                "orig_refdes": orig or repaired_from,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }

    # 4. European Zener / Battery RKM voltage notation: 5v6 -> 5.6V (zener), 3v3 -> 3.3V, 1v5 -> 1.5V (voltage)
    m_vz = re.fullmatch(r"(\d{1,2})[vV](\d)", t_norm)
    if m_vz:
        v_num = float(f"{m_vz.group(1)}.{m_vz.group(2)}")
        v_hint = "voltage" if v_num < 2.2 else "zener"
        return {
            "text": f"{m_vz.group(1)}.{m_vz.group(2)}V",
            "role": "value",
            "comp_hint": v_hint,
            "parsed_value": v_num,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 5. OCR-dropped 'µ' electrolytic cap recovery: '100J', '100w', '22J', '+22W', '100/'
    m_micro_typo = re.fullmatch(r"\+?(\d{1,4}(?:\.\d+)?)[JwW/]", t_norm)
    if m_micro_typo:
        num_s = m_micro_typo.group(1)
        num_f = float(num_s)
        if num_f > 0:
            val_f = num_f * 1e-6
            return {
                "text": f"{format_si_value(val_f)}",
                "role": "value",
                "comp_hint": "polcap",
                "parsed_value": val_f,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"recovered_micro_unit": True},
            }

    # 6. Electrolytic capacitance/voltage rating pairs:
    #    '47uF/25V', '100u/16V', '47/16', '47/6', '10/25', '4.7/35', '4.7/35L', '4.7/35/L', '10/25NP', '0.1/35', '0.47/50', '47/25x2'
    cap_v_cand = re.sub(r"(?i)[x×]\d+$", "", t_norm)
    # Strip vintage low-leakage / non-polarized electrolytic suffix ('4.7/35L', '4.7/35/L', '10/25NP', '47/16BP')
    m_cap_grade = re.fullmatch(r"(.+?/(\d+(?:\.\d+)?)[Vv]?)/?(?:L|NP|BP)", cap_v_cand)
    if m_cap_grade and m_cap_grade.group(2) in _CAP_VOLT_RATINGS:
        cap_v_cand = m_cap_grade.group(1)
    # Repair common scan OCR glitches on '0.1/35' -> 'Q1/35', '0.47/10' -> '047/10', '10/35' -> '1Q/35'
    m_q_dec = re.fullmatch(r"[OQ](\d)/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
    if m_q_dec and m_q_dec.group(2) in _CAP_VOLT_RATINGS:
        cap_v_cand = f"0.{m_q_dec.group(1)}/{m_q_dec.group(2)}"
    else:
        cap_v_cand = re.sub(r"^(\d+)[QO]/", r"\g<1>0/", cap_v_cand)
        m_000 = re.fullmatch(r"0(0{1,2})/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
        if m_000 and m_000.group(2) in _CAP_VOLT_RATINGS:
            # OCR misread leading '1' as '0' in '100/6.3' -> '000/6.3' or '10/16' -> '00/16'
            cap_v_cand = f"1{m_000.group(1)}/{m_000.group(2)}"
        else:
            m_0xx = re.fullmatch(r"0(\d{2})/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
            if m_0xx and m_0xx.group(2) in _CAP_VOLT_RATINGS:
                cap_v_cand = f"0.{m_0xx.group(1)}/{m_0xx.group(2)}"

    m_cap_v = re.fullmatch(
        r"\+?(\d+(?:\.\d+)?)(u[Ff]?|n[Ff]?|p[Ff]?|[Vv])?/(\d+(?:\.\d+)?)([Vv])?",
        cap_v_cand,
    )
    if m_cap_v:
        c_num_s, c_unit, v_rat, v_trail = m_cap_v.groups()
        # Treat stray 'V' before '/' (e.g. '1V/5V' OCR glitch for '1/5V') as bare uF
        if c_unit and c_unit.upper() == "V":
            c_unit = None
        valid_volt = (v_rat in _CAP_VOLT_RATINGS) or (bool(v_trail) and v_rat in {"5", "5.5", "6", "6.3", "10", "16", "25", "35", "50"})
        if c_unit or valid_volt:
            eff_str = f"{c_num_s}{c_unit or 'u'}"
            c_val = parse_spice_value(eff_str)
            if c_val is not None and c_val > 0:
                # Bare vintage 'uF/V' rating (e.g. '0.1/35', '0.47/50', '10/25', '47/6', '1/5V') is always electrolytic (polcap)
                c_hint = "polcap" if (c_unit is None or c_val >= 1e-6) else "cap"
                return {
                    "text": format_si_value(c_val),
                    "role": "value",
                    "comp_hint": c_hint,
                    "parsed_value": c_val,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": mult,
                    "extra": {"voltage_rating": f"{v_rat}V"},
                }

    # 7. SPICE source waveforms (SINE(...), PULSE(...), AC 1)
    if re.search(r"(?i)\b(sin|sine|pulse)\b", t_raw):
        return {
            "text": t_raw,
            "role": "value",
            "comp_hint": "voltage",
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 7b. Crystal / Ceramic Filter frequency values:
    #     '10.7MHz', '10.7MM', '10.7MC', '455kHz', '455KC', '3.58MHz', '19kHz', '4.5MHz', '32.768kHz'
    #     Preserve standard C-taper potentiometer values ('10KC', '50KC', '100KC', '250KC', '500KC', '1MC')!
    m_freq = re.fullmatch(r"(\d+(?:\.\d+)?)(GHz|MHz|kHz|Hz|MM|MC|KC)", t_norm, re.IGNORECASE)
    if m_freq:
        f_num = float(m_freq.group(1))
        f_u = m_freq.group(2).lower()
        is_c_taper_pot = (
            f_u in ("kc", "mc")
            and "." not in m_freq.group(1)
            and int(f_num) in {1, 2, 5, 10, 20, 22, 25, 47, 50, 100, 200, 220, 250, 470, 500}
        )
        if f_num > 0 and not is_c_taper_pot:
            f_mult = (
                1e9 if f_u == "ghz"
                else (1e6 if f_u in ("mhz", "mm", "mc") else (1e3 if f_u in ("khz", "kc") else 1.0))
            )
            freq_hz = f_num * f_mult
            return {
                "text": _format_normalized_value(freq_hz, "Hz", "crystal"),
                "role": "value",
                "comp_hint": "crystal",
                "parsed_value": freq_hz,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"raw_unit": "Hz", "frequency_hz": freq_hz, "orig_freq_text": t_norm},
            }

    # 8. Standard & RKM Component Values (100k, 4K7, 3k3, 2u2, 47uF, 10n, 22p, 1Meg, 1M, 10mH, 100uH, 12V, 300Ω, 100R, 47)
    # Reject tolerance percentages like '5%', '48.25%' and coil turn counts like '40t', '60t'
    if t_raw.endswith("%"):
        return {
            "text": t_raw,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"percentage": True},
        }

    # Strip optional leading '+' on electrolytic value like '+22'
    val_cand = t_norm[1:] if (t_norm.startswith("+") and len(t_norm) >= 2 and t_norm[1].isdigit()) else t_norm
    had_plus = t_norm.startswith("+") and val_cand != t_norm
    val_extra: Dict[str, Any] = {}

    # Vertical/vintage OCR value repairs:
    # - 'IM' / 'Im' / 'lM' / '1IM' -> '1M' (1 Megohm resistor)
    # - Glued blurred resistor prefix + explicit E24 value: 'R220K' -> '220K', 'Rs22K' -> '22K', 'Re430K' -> '430K'
    #   (strictly 1-3 digit mantissa <= 999 so 4-digit glued RefDes+Value like 'R6430K' never becomes '6.43Meg'!)
    if re.fullmatch(r"(?:1?[IlL]|[1IlL]{2})[Mm]", val_cand):
        val_cand = "1M"
    else:
        m_glued_rval = re.fullmatch(r"[Rr][a-z]?(\d{1,3}(?:\.\d+)?[KkMm])", val_cand)
        if m_glued_rval:
            val_cand = m_glued_rval.group(1)

    # Strip potentiometer taper suffix:
    # - Hyphenated: '100-B', '10K-B', '100K-A', '50K-B1'
    # - Unhyphenated vintage taper: '10KB', '50KA', '100KB', '250KA', '100KA2', '50KB1', '10KC', '500KB', '1MB', '50KW'
    #   (Strict `(?:[Kk]|M)[ABCW]\d?` so lowercase '10mA' stays current and 'kb' never matches!)
    is_pot_taper = False
    m_pot = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRr])?)-([ABCW]\d?)", val_cand)
    if m_pot:
        val_cand = m_pot.group(1)
        is_pot_taper = True
        val_extra["pot_taper"] = m_pot.group(2).upper()
        val_extra["explicit_unit"] = True
    else:
        m_pot_uh = re.fullmatch(r"(\d+(?:\.\d+)?(?:[Kk]|M))([ABCW]\d?)", val_cand)
        if m_pot_uh:
            val_cand = m_pot_uh.group(1)
            is_pot_taper = True
            val_extra["pot_taper"] = m_pot_uh.group(2)
            val_extra["explicit_unit"] = True
        else:
            # Explicit k-ohm resistor with trailing tolerance code ('15KM', '10KJ', '47KM')
            m_res_tol = re.fullmatch(r"(\d+(?:\.\d+)?[Kk])([JM])", val_cand)
            if m_res_tol:
                val_cand = m_res_tol.group(1)
                val_extra["tolerance"] = m_res_tol.group(2)
                val_extra["explicit_unit"] = True

    # Strip power/fusible resistor wattage notations:
    # 1. Parenthetical wattage: '150(5W)', '12(1/2W)', '1.5M(1/2)'
    # 2. Toshiba fusible/solid resistors: 'S100(1)', 'SI00(I)', 'S1K(1)', 'S330(1)', 'S220(1)'
    # 3. Japanese wattage-prefixed power resistors: '5P0.47', '2P390', '2P10', '2P22', '1P4.7', '1P47', '3P100', '1/2P2.2M'
    is_power_res = False
    if not is_pot_taper:
        m_watt = re.fullmatch(
            r"(\d+(?:\.\d+)?(?:[KkMmRrΩ])?)\((\d+/\d+[Ww]?|\d+[Ww])\)",
            t_paren_cand,
        )
        if m_watt:
            val_cand = m_watt.group(1)
            is_power_res = True
            w_raw = m_watt.group(2).rstrip("Ww")
            val_extra["wattage"] = f"{w_raw}W"
            val_extra["explicit_unit"] = True
        else:
            m_tosh_s = re.fullmatch(
                r"S([0-9Il]+(?:\.[0-9Il]+)?(?:[KkMmRrΩ])?)\(([0-9Il]+(?:/[0-9Il]+)?)[Ww]?\)",
                t_paren_cand,
            )
            if m_tosh_s:
                stem_s = m_tosh_s.group(1).replace("I", "1").replace("l", "1")
                w_s = m_tosh_s.group(2).replace("I", "1").replace("l", "1")
                if re.fullmatch(r"\d+(?:\.\d+)?(?:[KkMmRrΩ])?", stem_s):
                    val_cand = stem_s
                    is_power_res = True
                    val_extra["wattage"] = f"{w_s}W"
                    val_extra["resistor_type"] = "fusible"
                    val_extra["explicit_unit"] = True
            if not is_power_res:
                # Toshiba fusible shorthand if OCR clipped '(1)' (strict: 'S1K'/'SIK' or 3-digit E24 like 'S330')
                m_tosh_bare = re.fullmatch(r"S([0-9Il]+(?:\.[0-9Il]+)?[KkMm]|\d{3})", t_norm)
                if m_tosh_bare:
                    stem_b = m_tosh_bare.group(1).replace("I", "1").replace("l", "1")
                    if stem_b.isdigit():
                        if int(stem_b) in _E24_BARE_RES_VALS:
                            val_cand = stem_b
                            is_power_res = True
                            val_extra["resistor_type"] = "fusible"
                            val_extra["explicit_unit"] = True
                    elif re.fullmatch(r"\d+(?:\.\d+)?[KkMm]", stem_b):
                        val_cand = stem_b
                        is_power_res = True
                        val_extra["resistor_type"] = "fusible"
                        val_extra["explicit_unit"] = True
            if not is_power_res:
                # Japanese power-resistor wattage prefix: '5P0.47', '2P390', '2P10', '2P22', '1P4.7', '1P47', '3P100', '1/2P2.2M'
                # Also handles OCR 'O'->'0' ('5PO.47') and dropped decimal in '5p047'/'5P047' -> '0.47'
                # while keeping 1-digit RKM picofarads ('4p7', '2P2', '3P3') as capacitors and rejecting
                # nonexistent wattages like '9P010' (9W)!
                m_jp_pwr = re.fullmatch(
                    r"([12357]|10|1/[248])(?:P([0-9O]+\.\d+[KkMmRrΩ]?|[0O]\d{2}|\d+[KkMmRrΩ]|\d{2,4})|p([0O]\.\d+|[0O]\d{2}))",
                    val_cand,
                )
                if m_jp_pwr:
                    jp_tail = (m_jp_pwr.group(2) or m_jp_pwr.group(3) or "").replace("O", "0")
                    jp_valid_tail = True
                    if re.fullmatch(r"0\d{2}", jp_tail):
                        # Only standard E24 sub-ohm dropped-decimal values (e.g. '047'->'0.47', '022'->'0.22')
                        if int(jp_tail[1:]) not in {15, 22, 27, 33, 39, 47, 56, 68, 82}:
                            jp_valid_tail = False
                        else:
                            jp_tail = f"0.{jp_tail[1:]}"
                    # Guard against test-point OCR 'TP104' -> '1P104': bare integer tails must be standard E24!
                    if jp_valid_tail and ((not jp_tail.isdigit()) or (int(jp_tail) in _E24_BARE_RES_VALS)):
                        val_cand = jp_tail
                        is_power_res = True
                        val_extra["wattage"] = f"{m_jp_pwr.group(1)}W"
                        val_extra["explicit_unit"] = True
                    else:
                        return {
                            "text": val_cand,
                            "role": "other",
                            "comp_hint": None,
                            "parsed_value": None,
                            "orig_refdes": None,
                            "spice_model": None,
                            "multiplicity": 1,
                            "extra": {},
                        }

    # Vintage decimal-uF ceramic/film capacitor notation without unit: '0.01', '0.018', '0.047', '0.001', '0.0039', '0.47'
    # Also recover comma-decimal ('0,001.', '0,022', '0,01'), O/Q-for-0 ('Q.047', 'O.022'),
    # trailing tolerance/tempco letter ('0.022D', '0.047K', '0.001J'), and wire-grazed film caps ('10.022', 'T0.0039l').
    # Reject 1-decimal BJT Vbe / DC bias callouts ('0.2', '0.3', '0.4', '0.6', '0.7', '0.8', '0.9') as dc_voltage_note!
    if not had_plus and not is_pot_taper and not is_power_res:
        dec_cap_cand: Optional[str] = None
        t_strip = t_raw.strip()
        if re.fullmatch(r"0\.\d{1,5}", val_cand):
            dec_cap_cand = val_cand
        elif re.fullmatch(r"0\.\d{2,5}[DJKMNZ]", val_cand):
            dec_cap_cand = val_cand[:-1]
        elif re.fullmatch(r"[OQ]\.(?:0\d{1,4}|[1-6]\d)[DJKMNZ]?", val_cand):
            dec_cap_cand = "0." + re.sub(r"[DJKMNZ]$", "", val_cand[2:])
        elif re.fullmatch(r"[0OQ],\d{1,5}[DJKMNZ]?\.?", t_strip):
            dec_cap_cand = "0." + re.sub(r"[DJKMNZ]$", "", t_strip.rstrip(".")[2:])
        else:
            m_grazed_cap = re.fullmatch(r"[1IlT](0\.0\d{2,3})[1Il|]?", t_strip)
            if m_grazed_cap:
                dec_cap_cand = m_grazed_cap.group(1)
        if dec_cap_cand is not None:
            # 1-decimal 0.2/0.3/0.4/0.6/0.7/0.8/0.9 are BJT/IC DC bias voltages, NOT capacitors!
            if dec_cap_cand in ("0.2", "0.3", "0.4", "0.6", "0.7", "0.8", "0.9"):
                return {
                    "text": dec_cap_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"dc_voltage_note": True},
                }
            dec_f = float(dec_cap_cand)
            if 0.0001 <= dec_f <= 0.68:
                c_val = dec_f * 1e-6
                return {
                    "text": format_si_value(c_val),
                    "role": "value",
                    "comp_hint": "cap",
                    "parsed_value": c_val,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"implied_uf": True},
                }

    # Reject coil turn-count abbreviations like '40t', '60T' (so 't' is never parsed as Tera!)
    m_turns = re.fullmatch(r"(\d{1,4})[tT]", val_cand)
    if m_turns:
        return {
            "text": val_cand,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"turns": int(m_turns.group(1))},
        }

    # Handle bare uppercase 'M' Megohm notation (e.g. '1M', '2.2M', '4.7M', '1MB' without H/V/A)
    m_meg = re.fullmatch(r"(\d+(?:\.\d+)?)M(?:Ω|ohm)?", val_cand)
    if m_meg:
        v_ohm = float(m_meg.group(1)) * 1e6
        meg_extra = dict(val_extra)
        meg_extra["explicit_unit"] = True
        return {
            "text": format_si_value(v_ohm),
            "role": "value",
            "comp_hint": "res",
            "parsed_value": v_ohm,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": meg_extra,
        }

    # Handle explicit '300Ω' / '75Ω' / '100Ω' / '470ohm'
    has_ohm_sym = ("Ω" in val_cand) or ("ohm" in val_cand.lower())
    low_v = val_cand.lower()

    # Handle RKM inductor values like '4u7H', '10mH', '100uH' and OCR-confused microhenry '560μL' / '18uI' -> '560uH' / '18uH'
    m_ind_rkm = re.fullmatch(r"(\d+)([mMuU])(\d+)[Hh]", val_cand)
    if m_ind_rkm:
        whole, u_ch, frac = m_ind_rkm.groups()
        mult_i = 1e-3 if u_ch.lower() == "m" else 1e-6
        v_ind = float(f"{whole}.{frac}") * mult_i
        return {
            "text": _format_normalized_value(v_ind, "H", "ind"),
            "role": "value",
            "comp_hint": "ind",
            "parsed_value": v_ind,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }
    m_ind_micro_ocr = re.fullmatch(r"(\d+(?:\.\d+)?)[uU][HhLlIi]", val_cand)
    if m_ind_micro_ocr:
        v_ind = float(m_ind_micro_ocr.group(1)) * 1e-6
        if v_ind > 0:
            return {
                "text": _format_normalized_value(v_ind, "H", "ind"),
                "role": "value",
                "comp_hint": "ind",
                "parsed_value": v_ind,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"explicit_unit": True},
            }

    # Repair non-E24 '55k'/'5.5k' OCR digit confusion ('6' misread as '5' on vintage 56K/5.6K resistors)
    m_55k = re.fullmatch(r"(5\.?5)([Kk])", val_cand)
    if m_55k:
        val_cand = ("5.6" if "." in m_55k.group(1) else "56") + m_55k.group(2)
        low_v = val_cand.lower()

    # Reject fused '<num>R<3-digit-refdes>' collisions (e.g. '104R404' -> NEVER 104.404Ω RKM!)
    # AND bogus concatenated multi-component tokens like '1390P01' ('390' + '0.01' -> NEVER 1.39n!)
    # where >=3 digits precede 'p'/'n'/'u' or a leading-zero fraction ('P01') follows 'p'/'n'/'u'!
    m_bad_rkm = re.fullmatch(r"(\d+)[RrKkM](\d+)", val_cand)
    if m_bad_rkm and (len(m_bad_rkm.group(2)) >= 3 or (len(m_bad_rkm.group(1)) >= 3 and "r" in val_cand.lower())):
        return {
            "text": val_cand,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }
    m_bad_cap_rkm = re.fullmatch(r"(\d+)[PpNnUu](\d+)", val_cand)
    if m_bad_cap_rkm and (
        len(m_bad_cap_rkm.group(1)) >= 3
        or len(m_bad_cap_rkm.group(2)) >= 3
        or m_bad_cap_rkm.group(2).startswith("0")
    ):
        return {
            "text": val_cand,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    val = parse_spice_value(val_cand)
    if val is not None and val > 0:
        # Reject leading-dot clipped fragments (e.g. '.6K' from clipped '5.6K', '.9K' from '3.9K',
        # or '.64'/'.25' from clipped DC bias voltages)
        if not had_plus and not is_pot_taper and not is_power_res and re.fullmatch(r"\.\d+[KkMmRrΩ]?", val_cand):
            return {
                "text": val_cand,
                "role": "other",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"dc_voltage_note": True} if val_cand[-1].isdigit() else {"clipped_value_fragment": True},
            }

        # Reject single-digit bare integers 1..9 (almost always IC/op-amp pin numbers!),
        # bare numbers > 1000 without unit (garbled part numbers / years / doc numbers),
        # bare decimals without unit (DC bias voltages like '41.2', '38.7', '133.0' or sections '2.1'),
        # and non-E24 bare integers (clipped RefDeses like '707', cap voltage ratings like '25'/'35',
        # or stray numbers like '23', '34', '38', '42', '58', '94', '600').
        # Reject clipped trailing-dot 1-2 digit DC bias voltages like '15.', '12.' (from '15.8V', '12.4V')!
        # Preserve 3-digit bare resistors with stray trailing period like '470.' / '220.'.
        if not had_plus and not is_pot_taper and not is_power_res and re.fullmatch(r"\d{1,2}\.", val_cand):
            return {
                "text": val_cand,
                "role": "other",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"dc_voltage_note": True},
            }
        if re.fullmatch(r"\d+\.", val_cand):
            val_cand = val_cand[:-1]
        is_bare_num = (
            bool(re.fullmatch(r"\d+(?:\.\d+)?", val_cand))
            and not had_plus
            and not is_pot_taper
            and not is_power_res
        )
        if is_bare_num:
            if val_cand.startswith("0") and "." not in val_cand:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {},
                }
            if val < 10.0 and val >= 1.0:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"pin_or_section_candidate": True},
                }
            if "." in val_cand:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"dc_voltage_note": True},
                }
            if val > 1000.0:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {},
                }
            iv = int(val_cand)
            if iv not in _E24_BARE_RES_VALS:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"bare_int": iv, "clipped_refdes_candidate": True},
                }
            val_extra["bare_int"] = iv
            val_extra["is_bare_e24"] = True

        raw_unit = ""
        hint: Optional[str] = None
        if low_v.endswith("h") and not low_v.endswith("ohm"):
            raw_unit = "H"
            hint = "ind"
        elif low_v.endswith("f"):
            raw_unit = "F"
            hint = "polcap" if ("u" in low_v and val >= 1e-6) else "cap"
        elif low_v.endswith("v"):
            raw_unit = "V"
            hint = "voltage"
            # Tag decimal voltage callouts ('3.1V', '2.4V', '1.9V', '5.4V', '1.5V', '5.6V', '10.5V')
            # so they are filtered out as DC bias annotations unless sitting right on a real voltage/zener symbol!
            if "." in val_cand:
                val_extra["dc_voltage_callout"] = True
        elif low_v.endswith("a"):
            raw_unit = "A"
            hint = "current"
        elif has_ohm_sym:
            raw_unit = "Ω"
            hint = "antenna" if abs(val - 300.0) < 1e-6 else "res"
            val_extra["explicit_unit"] = True
        elif (
            low_v.endswith(("k", "r"))
            or "meg" in low_v
            or re.fullmatch(r"\d+[RrKkM]\d+", val_cand)
        ):
            hint = "res"
            val_extra["explicit_unit"] = True
        elif low_v.endswith(("u", "n", "p")) or re.fullmatch(r"\d+[UuNnPp]\d+", val_cand):
            hint = "polcap" if (("u" in low_v) and val >= 1e-6) else "cap"
        elif had_plus and re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # '+22' on an electrolytic capacitor -> 22u
            val = val * 1e-6
            hint = "polcap"
        elif re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # Bare E24 integer (e.g. '47', '100', '220', '390', '470', '500') or pot/power resistor
            hint = "res" if (is_pot_taper or is_power_res) else None

        if not math.isfinite(val) or abs(val) >= 1e18:
            return {
                "text": t_raw,
                "role": "other",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }

        norm_text = _format_normalized_value(val, raw_unit, hint)
        if raw_unit:
            val_extra["raw_unit"] = raw_unit
        return {
            "text": norm_text,
            "role": "value",
            "comp_hint": hint,
            "parsed_value": val,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": val_extra,
        }

    return {
        "text": t_raw,
        "role": "other",
        "comp_hint": None,
        "parsed_value": None,
        "orig_refdes": None,
        "spice_model": None,
        "multiplicity": 1,
        "extra": {},
    }


def parse_shared_legend(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Parse 1970s service-manual shared multi-device legends such as:
      'Q1, Q2 2SK30AW'
      'Q5, Q6 2SA726 x2'
      'D1, D2 1S2473'
      'Q3,4 2SA725'
      'TR1, TR2 BC109'
      'Q1, Q2: 2SC1312'
      '0.4,25A725' (low-DPI SX-550 OCR for Q3,4 2SA725)
    Returns dict with keys: refdes_list, part_number, comp_hint, spice_model, multiplicity
    or None if not a shared legend.
    """
    s = raw_text.strip()
    if not s or not _has_ascii_alnum(s):
        return None

    # Normalize spaced multiplicity suffix like '2SA726 x2' -> '2SA726' + mult=2
    mult = 1
    m_mult = re.search(r"(?i)\s*[x×]\s*(\d)\s*$", s)
    if m_mult:
        mult = max(1, int(m_mult.group(1)))
        s = s[: m_mult.start()].strip()

    # Case A: '<refdes_seq> <part_number>' (separated by whitespace or colon)
    # Try splitting off the last token as candidate part number
    m_tail = re.match(r"^(.+?)[\s:;]+([A-Za-z0-9\-./]+)$", s)
    if m_tail:
        head_s, tail_s = m_tail.group(1).strip(), m_tail.group(2).strip()
        tail_clean = _strip_edge_noise(tail_s)
        pn = _match_part_number(tail_clean)
        if pn is not None:
            ref_list, ref_hint = _parse_refdes_sequence(head_s)
            if len(ref_list) < 2:
                ref_list, ref_hint = _repair_noisy_refdes_pair(head_s)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn[0],
                    "comp_hint": pn[1] or ref_hint,
                    "spice_model": pn[2],
                    "multiplicity": max(mult, len(ref_list)),
                }

    # Case B: No space between comma list and part number (common on Pioneer SX-550 OCR!)
    # e.g., 'Q3,4,2SA725', '0.4,25A725', '6,2SA735', 'Q1,Q2,2SK30AW', 'Ds, DeW06A'
    m_glued_pn = re.match(
        r"^(.+?)[\s,]+([QD][0-9A-Za-z]{1,2})(W[O0]6[A-C]|1[S5]\d{4}|STV\d[A-Z]|2[S5][ABCDKJ]\d{2,4}[A-Z]{0,2})$",
        s,
        re.IGNORECASE,
    )
    if m_glued_pn:
        head_g = f"{m_glued_pn.group(1).strip()}, {m_glued_pn.group(2).strip()}"
        pn_g = _match_part_number(m_glued_pn.group(3))
        if pn_g is not None:
            ref_list, ref_hint = _repair_noisy_refdes_pair(head_g)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn_g[0],
                    "comp_hint": pn_g[1] or ref_hint,
                    "spice_model": pn_g[2],
                    "multiplicity": max(mult, len(ref_list)),
                }

    m_comma_pn = re.match(r"^(.+?),([A-Za-z0-9\-]+)$", s.replace(" ", ""))
    if m_comma_pn:
        head_s, tail_s = m_comma_pn.group(1), m_comma_pn.group(2)
        pn = _match_part_number(_strip_edge_noise(tail_s))
        if pn is not None:
            ref_list, ref_hint = _parse_refdes_sequence(head_s)
            if len(ref_list) < 2:
                ref_list, ref_hint = _repair_noisy_refdes_pair(head_s)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn[0],
                    "comp_hint": pn[1] or ref_hint,
                    "spice_model": pn[2],
                    "multiplicity": max(mult, len(ref_list)),
                }
            # Low-DPI SX-550 pattern like '0.4,25A725' or 'G,2SC461' or '4,2SA735' -> still recover the part number!
            # (Single or partial refdes prefix won't falsely invent refdes numbers; handled cleanly in token extraction)

    # Case C: Standalone multi-refdes line without part number (e.g. 'Q1, Q2' or 'D1, D2')
    ref_list, ref_hint = _parse_refdes_sequence(s)
    if len(ref_list) >= 2:
        return {
            "refdes_list": ref_list,
            "part_number": None,
            "comp_hint": ref_hint,
            "spice_model": None,
            "multiplicity": len(ref_list),
        }

    return None


def _is_prose_banner(raw_txt: str) -> bool:
    """Detect descriptive multi-word titles/notes that are NOT schematic component annotations."""
    words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in re.split(r"[\s=]+", raw_txt.strip())]
    words = [w for w in words if w]
    if len(words) < 2:
        return False
    low_words = [w.lower() for w in words]
    # Never treat shared multi-device legends as prose!
    if parse_shared_legend(raw_txt) is not None:
        return False
    # Never treat SPICE SINE/PULSE specs as prose!
    if re.search(r"(?i)\b(sin|sine|pulse)\b", raw_txt):
        return False
    # Never treat '5v6 Z' or 'FM ANT' or 'BC 338' as prose!
    if re.fullmatch(r"\d{1,2}[vV]\d\s*[Zz]", raw_txt.strip()):
        return False
    if _RE_ANT_BARE.fullmatch(raw_txt.strip()):
        return False
    if len(words) == 2 and _match_part_number(words[0] + words[1]) is not None:
        return False
    # Never reject semiconductor/IC callout lines containing a known part number
    # (e.g. 'Qs HA1156W-P', 'IC2 HA1156W-P', 'Ds, D4 STV3Hx2 Ds, De WO6Ax2.') as descriptive prose!
    if (
        len(words) <= 8
        and not any(lw in _PROSE_STOPWORDS for lw in low_words)
        and any(
            _match_part_number(re.sub(r"(?i)[x×]\d+$", "", w.split(",")[-1].rstrip(".,;:"))) is not None
            for w in words
        )
    ):
        return False
    if len(words) >= 3:
        return True
    # 2-word phrase containing a clear prose stopword (e.g. 'See Text', 'To base', '50 turns', 'on-off switch')
    if any(w in _PROSE_STOPWORDS for w in low_words):
        return True
    return False


def classify_token_category(tok: AnnotatedTextToken) -> str:
    """Assign a rich semantic Text Layer category to an `AnnotatedTextToken`."""
    role = tok.role
    hint = tok.comp_hint
    txt_u = (tok.text or "").strip().upper()
    if role == "part_number":
        if hint in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            return "transistor_code"
        if hint in ("ic", "opamp", "opamp2"):
            return "ic_code"
        return "part_number"
    if role == "value":
        if hint == "voltage" or re.fullmatch(r"[+-]?\d+(?:\.\d+)?V", txt_u):
            return "voltage_point"
        return "nominal_value"
    if role in ("refdes", "multi_refdes"):
        return "refdes"
    if role == "net":
        if re.fullmatch(r"(?:VCC|VDD|VEE|VSS|B\+|\+B|\+VE|-VE|\+V|-V|[+-]\d+(?:\.\d+)?V)", txt_u):
            return "voltage_point"
        if txt_u in ("IN", "OUT", "VIN", "VOUT", "INPUT", "OUTPUT", "RF IN", "AF OUT"):
            return "external_connection"
        return "net_label"
    if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d+)?V", txt_u):
        return "voltage_point"
    if re.fullmatch(r"\d{1,2}", txt_u):
        return "external_connection"
    return "label"


def _quick_domain_bonus(raw_txt: str) -> float:
    raw = (raw_txt or "").strip()
    if not raw:
        return -0.50
    cands = [raw]
    compact = re.sub(r"\s+", "", raw)
    if compact and compact != raw:
        cands.append(compact)
    parts = [p for p in re.split(r"\s+", raw) if p]
    if len(parts) >= 2:
        cands.extend(parts)
    best = 0.0
    for c in cands:
        info = classify_text_token(c)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        if role in ("part_number", "multi_refdes"):
            best = max(best, 0.48)
        elif role == "refdes":
            best = max(best, 0.38)
        elif role == "value":
            best = max(best, 0.36 if hint is not None else 0.18)
        elif role == "net":
            best = max(best, 0.22)
        else:
            cu = c.strip().upper()
            if _RE_SHORT_NUM_OR_VOLT.fullmatch(cu):
                best = max(best, 0.14)
            elif cu in _VALID_SINGLE_SCHEMATIC_LETTERS:
                best = max(best, 0.10)
    return best
