"""Pure text classification: OCR text -> role / comp_hint / parsed value."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from ..common.part_registry import E24_BARE_RES_VALS, E24_TWO_DIGIT, match_part_number
from ..vintage_library import format_frequency_hz, format_si_value, parse_spice_value
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .common import (
    RE_CLEAN_REFDES,
    _CAP_VOLT_RATINGS,
    _PROSE_STOPWORDS,
    _RE_ANT_BARE,
    _RE_NET_LABEL,
    _RE_REFDES,
    _RE_SHORT_NUM_OR_VOLT,
    _RE_SPACE_DECIMAL_SI,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _canonicalize_refdes,
    _has_ascii_alnum,
    _load_ocr_normalizations,
    _strip_edge_noise,
)
from .repair import _parse_refdes_sequence, _repair_noisy_refdes_pair, _repair_part_number_ocr


def _build_e24_confusion_map() -> Dict[int, int]:
    """Precompute unique single-digit OCR-confusion repairs from non-E24 mantissas into IEC E24."""
    norm = _load_ocr_normalizations()
    conf: Dict[str, Any] = norm.get("e24_digit_confusions", {})
    protected = {int(v) for v in norm.get("e24_protected_mantissas", ())}
    unique_map: Dict[int, int] = {}
    for m in range(10, 100):
        if m in E24_TWO_DIGIT or m in protected:
            continue
        s = str(m)
        hits = set()
        for i, ch in enumerate(s):
            for rep in conf.get(ch, ()):
                cand = int(s[:i] + rep + s[i + 1 :])
                if cand in E24_TWO_DIGIT:
                    hits.add(cand)
        if len(hits) == 1:
            unique_map[m] = next(iter(hits))
    return unique_map


_E24_UNIQUE_OCR_MAP: Dict[int, int] = _build_e24_confusion_map()
_REFDES_PREFIX_CONFUSIONS: Dict[str, str] = dict(_load_ocr_normalizations().get("refdes_prefix_confusions", {}))
_REFDES_TAIL_DIGIT_MAP: Dict[str, str] = dict(_load_ocr_normalizations().get("refdes_tail_digit_map", {}))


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
    return match_part_number(repaired)


def _format_normalized_value(val: float, raw_unit: str, comp_hint: Optional[str]) -> str:
    """Format a parsed component value into clean SPICE/schematic notation."""
    if comp_hint == "crystal" or raw_unit == "Hz":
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


def _token_result(
    text: str,
    role: str = "other",
    comp_hint: Optional[str] = None,
    parsed_value: Optional[float] = None,
    orig_refdes: Optional[str] = None,
    spice_model: Optional[str] = None,
    multiplicity: int = 1,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the classify_text_token result dict (fixed key order; fresh empty `extra` by default)."""
    return {
        "text": text,
        "role": role,
        "comp_hint": comp_hint,
        "parsed_value": parsed_value,
        "orig_refdes": orig_refdes,
        "spice_model": spice_model,
        "multiplicity": multiplicity,
        "extra": {} if extra is None else extra,
    }


@dataclass
class _TokenCtx:
    """Normalized views of one raw OCR token shared by the classification rules."""

    t_raw: str
    t_nospace: str
    t_paren_cand: str
    t_norm: str
    mult: int


def _build_token_ctx(t_raw: str) -> _TokenCtx:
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
        .replace("Ω", "Ω")
    )
    # Preserve balanced trailing ')' for parenthetical resistor formats like 'S100(1)' or '150(5W)'
    t_paren_cand = re.sub(
        r"^[^A-Za-z0-9+\-.]+|[^A-Za-z0-9+\-.Ω/)]+$",
        "",
        t_nospace,
    )
    if t_paren_cand.endswith(")") and "(" not in t_paren_cand:
        t_paren_cand = t_paren_cand.rstrip(")")

    t_norm = _strip_edge_noise(t_raw.replace(" ", ""))
    return _TokenCtx(t_raw=t_raw, t_nospace=t_nospace, t_paren_cand=t_paren_cand, t_norm=t_norm, mult=mult)


def _rule_cap_voltage_fragment(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Split electrolytic voltage-rating denominators like '/25', '/16' (checked before edge-noise stripping)."""
    m_slash_v = re.fullmatch(r"/(\d+(?:\.\d+)?)[Vv]?", ctx.t_nospace)
    if m_slash_v and m_slash_v.group(1) in _CAP_VOLT_RATINGS:
        return _token_result(
            ctx.t_nospace,
            extra={
                "cap_voltage_rating_fragment": True,
                "voltage_rating": f"{m_slash_v.group(1)}V",
            },
        )
    return None


def _rule_empty_norm(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    if not ctx.t_norm:
        return _token_result("")
    return None


def _rule_zener_keyword(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Special keyword 'zener' -> domain hint (do not overwrite real part number)."""
    if ctx.t_norm.lower() == "zener":
        return _token_result("zener", comp_hint="zener", extra={"keyword": "zener"})
    return None


def _rule_part_number(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Semiconductor / IC / op-amp / diode part number (before refdes so J201/BC109/LM358/UF4004 win)."""
    pn_match = _match_part_number(ctx.t_norm)
    if pn_match is not None:
        pn_text, pn_hint, spice_model = pn_match
        return _token_result(
            pn_text, role="part_number", comp_hint=pn_hint, spice_model=spice_model, multiplicity=ctx.mult
        )
    return None


_GND_LABELS = ("GND", "GNO", "GMD", "GMO", "0V", "OV", "AGND", "DGND", "PGND", "EARTH", "COM")


def _rule_net_label(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Net / power rail / signal port label."""
    if not _RE_NET_LABEL.fullmatch(ctx.t_norm):
        return None
    up = ctx.t_norm.upper()
    if up in _GND_LABELS:
        return _token_result("0", role="net", comp_hint="gnd", parsed_value=0.0, orig_refdes=up if up != "0" else None)
    if up in ("+VE", "+V"):
        return _token_result("VCC", role="net", orig_refdes=up)
    if up in ("-VE", "-V"):
        return _token_result("VEE", role="net", orig_refdes=up)
    # Signed voltage rail like +12V, +15V, -15V
    m_rail_v = re.fullmatch(r"([+-]\d{1,3}(?:\.\d+)?)V", up)
    parsed_v = float(m_rail_v.group(1)) if m_rail_v else None
    return _token_result(up, role="net", parsed_value=parsed_v)


def _rule_i_volt(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Guard against 'I2V' (OCR for '12V' voltage) being misread as a current-source RefDes."""
    m_i_volt = re.fullmatch(r"[Il](\d{1,2}(?:\.\d+)?)[Vv]", ctx.t_norm)
    if m_i_volt:
        v_num = float(f"1{m_i_volt.group(1)}")
        return _token_result(
            _format_normalized_value(v_num, "V", "voltage"),
            role="value",
            comp_hint="voltage",
            parsed_value=v_num,
            extra={"raw_unit": "V"},
        )
    return None


def _repair_refdes_candidate(t_norm: str) -> Tuple[str, Optional[str]]:
    """Repair targeted RefDes OCR glitches using declarative normalization tables.

    Returns (ref_cand, repaired_from): RSL->R5L, CSL->C5L, EC4L->C4L, 2C5->C5; 1<->I/l after
    a single-letter prefix (CI06->C106); trailing digit-alias letters (R6S->R65, C1o->C10,
    R5T->R57, R6g->R69); zero-padded 'O'->'0' (TRO9->TR09, ICO1->IC01); and declarative
    multi-letter prefix OCR confusions (e.g. 'GF'->'CF').
    """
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
                    r"(VR|RV|VC|TC|TR|ZD|CR|R|C|L|T|D|Q|J)([1-9]\d?)([A-Za-z])",
                    ref_cand,
                )
                if m_tail_alias and m_tail_alias.group(3) in _REFDES_TAIL_DIGIT_MAP:
                    repaired_from = ref_cand
                    ref_cand = f"{m_tail_alias.group(1)}{m_tail_alias.group(2)}{_REFDES_TAIL_DIGIT_MAP[m_tail_alias.group(3)]}"

    m_zpad_o = re.fullmatch(r"(TR|IC|CF|VR|RV|ZD)O([1-9][A-DLR]?)", ref_cand, re.IGNORECASE)
    if m_zpad_o:
        repaired_from = repaired_from or ref_cand
        ref_cand = f"{m_zpad_o.group(1).upper()}0{m_zpad_o.group(2).upper()}"
    # Declarative 2-letter RefDes prefix OCR confusion map (from ocr_normalizations.json)
    m_pref_conf = re.fullmatch(r"([A-Z]{2})([1-9]\d{0,2}|0[1-9])", ref_cand)
    if m_pref_conf and m_pref_conf.group(1) in _REFDES_PREFIX_CONFUSIONS:
        repaired_from = repaired_from or ref_cand
        ref_cand = f"{_REFDES_PREFIX_CONFUSIONS[m_pref_conf.group(1)]}{m_pref_conf.group(2)}"
    # Strip isolated OCR speck dot after single-letter RefDes prefix ('R.225' -> 'R225')
    m_dot_ref = re.fullmatch(r"([RCLQDTZ])\.([1-9]\d{1,3}[A-Z]?)", ref_cand)
    if m_dot_ref:
        repaired_from = repaired_from or ref_cand
        ref_cand = f"{m_dot_ref.group(1)}{m_dot_ref.group(2)}"
    return ref_cand, repaired_from


_ZPAD_VALID_REFDES_PREFS = (
    "R", "C", "L", "D", "Q", "TR", "VR", "RV", "VC", "TC",
    "CF", "IC", "T", "F", "ZD", "CR", "X", "Z",
)


def _is_rejected_refdes_match(m_ref: "re.Match[str]") -> bool:
    """Reject voltage annotations ('I2V', 'V5V', 'Q6V'), glued values ('R220K', 'C10P'), invalid leading-zero
    garbage ('J0Q', 'C010') and lowercase multiplicity ('x2'), while allowing zero-padded RefDes ('TR03', 'IC01')."""
    pref_u = m_ref.group(1).upper()
    num_u = m_ref.group(2).upper()
    is_glued_val_suffix = (
        (pref_u == "R" and num_u[-1] in ("K", "M"))
        or (pref_u == "C" and num_u[-1] in ("P", "N", "U"))
        or (pref_u == "F" and num_u[-1] in ("A", "V", "K", "M", "P", "U"))
    )
    is_lowercase_mult = (m_ref.group(1) == "x" and len(num_u) == 1 and num_u.isdigit())
    is_bad_leading_zero = num_u.startswith("0") and not (
        pref_u in _ZPAD_VALID_REFDES_PREFS
        and bool(re.fullmatch(r"0[1-9][A-DLR]?", num_u))
    )
    return (
        (pref_u in ("I", "V", "Q", "D") and num_u.endswith("V"))
        or is_bad_leading_zero
        or is_glued_val_suffix
        or is_lowercase_mult
    )


def _rule_refdes(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Reference designator (R1, VR1, C1L, Q1, TR1->Q1, ZD1, IC1, U1A, ANT1, ...)."""
    ref_cand, repaired_from = _repair_refdes_candidate(ctx.t_norm)
    m_ref = _RE_REFDES.fullmatch(ref_cand)
    if m_ref and not _is_rejected_refdes_match(m_ref):
        canon, orig, hint = _canonicalize_refdes(m_ref.group(1).upper(), m_ref.group(2))
        return _token_result(canon, role="refdes", comp_hint=hint, orig_refdes=orig or repaired_from)
    return None


def _rule_rkm_voltage(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """European Zener / battery RKM voltage: 5v6 -> 5.6V (zener), 1v5 -> 1.5V (voltage)."""
    m_vz = re.fullmatch(r"(\d{1,2})[vV](\d)", ctx.t_norm)
    if m_vz:
        v_num = float(f"{m_vz.group(1)}.{m_vz.group(2)}")
        v_hint = "voltage" if v_num < 2.2 else "zener"
        return _token_result(f"{m_vz.group(1)}.{m_vz.group(2)}V", role="value", comp_hint=v_hint, parsed_value=v_num)
    return None


def _rule_dropped_micro(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """OCR-dropped 'µ' electrolytic cap recovery: '100J', '100w', '22J', '+22W', '100/'."""
    m_micro_typo = re.fullmatch(r"\+?(\d{1,4}(?:\.\d+)?)[JwW/]", ctx.t_norm)
    if m_micro_typo:
        num_s = m_micro_typo.group(1)
        num_f = float(num_s)
        if num_f > 0:
            val_f = num_f * 1e-6
            return _token_result(
                f"{format_si_value(val_f)}",
                role="value",
                comp_hint="polcap",
                parsed_value=val_f,
                extra={"recovered_micro_unit": True},
            )
    return None


def _normalize_cap_voltage_candidate(t_norm: str) -> str:
    """Strip multiplicity / low-leakage suffixes and repair O/Q/0 glitches in 'C/V' electrolytic ratings."""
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
    return cap_v_cand


def _rule_cap_voltage_pair(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Electrolytic capacitance/voltage pairs: '47uF/25V', '100u/16V', '47/16', '4.7/35L', '0.1/35', '47/25x2'."""
    cap_v_cand = _normalize_cap_voltage_candidate(ctx.t_norm)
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
                # Bare vintage 'uF/V' rating (e.g. '0.1/35', '10/25', '1/5V') is always electrolytic (polcap)
                c_hint = "polcap" if (c_unit is None or c_val >= 1e-6) else "cap"
                return _token_result(
                    format_si_value(c_val),
                    role="value",
                    comp_hint=c_hint,
                    parsed_value=c_val,
                    multiplicity=ctx.mult,
                    extra={"voltage_rating": f"{v_rat}V"},
                )
    return None


def _rule_source_waveform(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """SPICE source waveforms (SINE(...), PULSE(...))."""
    if re.search(r"(?i)\b(sin|sine|pulse)\b", ctx.t_raw):
        return _token_result(ctx.t_raw, role="value", comp_hint="voltage")
    return None


_C_TAPER_POT_VALUES = {1, 2, 5, 10, 20, 22, 25, 47, 50, 100, 200, 220, 250, 470, 500}


def _rule_crystal_frequency(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Crystal / ceramic filter frequencies ('10.7MHz', '10.7MC', '455KC'), keeping C-taper pots ('10KC', '1MC')."""
    t_norm = ctx.t_norm
    m_freq = re.fullmatch(r"(\d+(?:\.\d+)?)(GHz|MHz|kHz|Hz|MM|MC|KC)", t_norm, re.IGNORECASE)
    if m_freq:
        f_num = float(m_freq.group(1))
        f_u = m_freq.group(2).lower()
        is_c_taper_pot = (
            f_u in ("kc", "mc")
            and "." not in m_freq.group(1)
            and int(f_num) in _C_TAPER_POT_VALUES
        )
        if f_num > 0 and not is_c_taper_pot:
            f_mult = (
                1e9 if f_u == "ghz"
                else (1e6 if f_u in ("mhz", "mm", "mc") else (1e3 if f_u in ("khz", "kc") else 1.0))
            )
            freq_hz = f_num * f_mult
            return _token_result(
                _format_normalized_value(freq_hz, "Hz", "crystal"),
                role="value",
                comp_hint="crystal",
                parsed_value=freq_hz,
                extra={"raw_unit": "Hz", "frequency_hz": freq_hz, "orig_freq_text": t_norm},
            )
    return None


def _rule_percentage(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Reject tolerance percentages like '5%', '48.25%'."""
    if ctx.t_raw.endswith("%"):
        return _token_result(ctx.t_raw, extra={"percentage": True})
    return None


@dataclass
class _ValueState:
    """Mutable state of the component-value parsing stages."""

    val_cand: str
    had_plus: bool
    extra: Dict[str, Any] = field(default_factory=dict)
    is_pot_taper: bool = False
    is_power_res: bool = False

    @property
    def is_plain(self) -> bool:
        """No '+' polarity, pot taper or power-resistor decoration."""
        return not self.had_plus and not self.is_pot_taper and not self.is_power_res


def _init_value_state(t_norm: str) -> _ValueState:
    # Strip optional leading '+' on electrolytic value like '+22'
    val_cand = t_norm[1:] if (t_norm.startswith("+") and len(t_norm) >= 2 and t_norm[1].isdigit()) else t_norm
    had_plus = t_norm.startswith("+") and val_cand != t_norm
    return _ValueState(val_cand=val_cand, had_plus=had_plus)


def _repair_value_ocr(st: _ValueState) -> None:
    """'IM'/'lM'/'1IM' -> '1M'; glued blurred resistor prefix + E24 value ('R220K'/'Rs22K' -> '220K').

    The 1-3 digit mantissa limit keeps 4-digit glued RefDes+Value like 'R6430K' from becoming '6.43Meg'.
    """
    if re.fullmatch(r"(?:1?[IlL]|[1IlL]{2})[Mm]", st.val_cand):
        st.val_cand = "1M"
    else:
        m_glued_rval = re.fullmatch(r"[Rr][a-z]?(\d{1,3}(?:\.\d+)?[KkMm])", st.val_cand)
        if m_glued_rval:
            st.val_cand = m_glued_rval.group(1)


def _strip_pot_taper_or_tolerance(st: _ValueState) -> None:
    """Strip pot taper suffix ('100K-A', '50K-B1', '10KB', '100KA2', '50KW') or k-ohm tolerance code ('15KM', '10KJ')."""
    m_pot = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRr])?)-([ABCW]\d?)", st.val_cand)
    if m_pot:
        st.val_cand = m_pot.group(1)
        st.is_pot_taper = True
        st.extra["pot_taper"] = m_pot.group(2).upper()
        st.extra["explicit_unit"] = True
        return
    # Strict `(?:[Kk]|M)[ABCW]\d?` so lowercase '10mA' stays current and 'kb' never matches
    m_pot_uh = re.fullmatch(r"(\d+(?:\.\d+)?(?:[Kk]|M))([ABCW]\d?)", st.val_cand)
    if m_pot_uh:
        st.val_cand = m_pot_uh.group(1)
        st.is_pot_taper = True
        st.extra["pot_taper"] = m_pot_uh.group(2)
        st.extra["explicit_unit"] = True
        return
    m_res_tol = re.fullmatch(r"(\d+(?:\.\d+)?[Kk])([JM])", st.val_cand)
    if m_res_tol:
        st.val_cand = m_res_tol.group(1)
        st.extra["tolerance"] = m_res_tol.group(2)
        st.extra["explicit_unit"] = True


def _strip_paren_wattage(st: _ValueState, t_paren_cand: str) -> None:
    """Parenthetical wattage ('150(5W)', '12(1/2W)', '1.5M(1/2)') and fusible shorthand 'S100(1)' / 'SI00(I)'."""
    m_watt = re.fullmatch(
        r"(\d+(?:\.\d+)?(?:[KkMmRrΩ])?)\((\d+/\d+[Ww]?|\d+[Ww])\)",
        t_paren_cand,
    )
    if m_watt:
        st.val_cand = m_watt.group(1)
        st.is_power_res = True
        w_raw = m_watt.group(2).rstrip("Ww")
        st.extra["wattage"] = f"{w_raw}W"
        st.extra["explicit_unit"] = True
        return
    m_fus_s = re.fullmatch(
        r"S([0-9Il]+(?:\.[0-9Il]+)?(?:[KkMmRrΩ])?)\(([0-9Il]+(?:/[0-9Il]+)?)[Ww]?\)",
        t_paren_cand,
    )
    if m_fus_s:
        stem_s = m_fus_s.group(1).replace("I", "1").replace("l", "1")
        w_s = m_fus_s.group(2).replace("I", "1").replace("l", "1")
        if re.fullmatch(r"\d+(?:\.\d+)?(?:[KkMmRrΩ])?", stem_s):
            st.val_cand = stem_s
            st.is_power_res = True
            st.extra["wattage"] = f"{w_s}W"
            st.extra["resistor_type"] = "fusible"
            st.extra["explicit_unit"] = True


def _strip_fusible_resistor_bare(st: _ValueState, t_norm: str) -> None:
    """Fusible/solid resistor shorthand with OCR-clipped wattage (strict: 'S1K'/'SIK' or 3-digit E24 like 'S330')."""
    m_fus_bare = re.fullmatch(r"S([0-9Il]+(?:\.[0-9Il]+)?[KkMm]|\d{3})", t_norm)
    if m_fus_bare:
        stem_b = m_fus_bare.group(1).replace("I", "1").replace("l", "1")
        if stem_b.isdigit():
            if int(stem_b) in E24_BARE_RES_VALS:
                st.val_cand = stem_b
                st.is_power_res = True
                st.extra["resistor_type"] = "fusible"
                st.extra["explicit_unit"] = True
        elif re.fullmatch(r"\d+(?:\.\d+)?[KkMm]", stem_b):
            st.val_cand = stem_b
            st.is_power_res = True
            st.extra["resistor_type"] = "fusible"
            st.extra["explicit_unit"] = True


_SUBOHM_E24_DROPPED_DECIMAL = {15, 22, 27, 33, 39, 47, 56, 68, 82}


def _strip_jp_wattage_prefix(st: _ValueState) -> Optional[Dict[str, Any]]:
    """Japanese power-resistor wattage prefix: '5P0.47', '2P390', '1P4.7', '3P100', '1/2P2.2M', '5PO.47', '5p047'.

    Keeps 1-digit RKM picofarads ('4p7', '2P2') as capacitors; returns a reject result for
    invalid tails (nonexistent wattages like '9P010', test points 'TP104' -> '1P104').
    """
    m_jp_pwr = re.fullmatch(
        r"([12357]|10|1/[248])(?:P([0-9O]+\.\d+[KkMmRrΩ]?|[0O]\d{2}|\d+[KkMmRrΩ]|\d{2,4})|p([0O]\.\d+|[0O]\d{2}))",
        st.val_cand,
    )
    if not m_jp_pwr:
        return None
    jp_tail = (m_jp_pwr.group(2) or m_jp_pwr.group(3) or "").replace("O", "0")
    jp_valid_tail = True
    if re.fullmatch(r"0\d{2}", jp_tail):
        # Only standard E24 sub-ohm dropped-decimal values (e.g. '047'->'0.47', '022'->'0.22')
        if int(jp_tail[1:]) not in _SUBOHM_E24_DROPPED_DECIMAL:
            jp_valid_tail = False
        else:
            jp_tail = f"0.{jp_tail[1:]}"
    # Bare integer tails must be standard E24
    if jp_valid_tail and ((not jp_tail.isdigit()) or (int(jp_tail) in E24_BARE_RES_VALS)):
        st.val_cand = jp_tail
        st.is_power_res = True
        st.extra["wattage"] = f"{m_jp_pwr.group(1)}W"
        st.extra["explicit_unit"] = True
        return None
    return _token_result(st.val_cand)


def _strip_power_resistor_notation(st: _ValueState, ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Strip power/fusible resistor wattage notations; may return a reject result."""
    if st.is_pot_taper:
        return None
    _strip_paren_wattage(st, ctx.t_paren_cand)
    if st.is_power_res:
        return None
    _strip_fusible_resistor_bare(st, ctx.t_norm)
    if st.is_power_res:
        return None
    return _strip_jp_wattage_prefix(st)


_DC_BIAS_ONE_DECIMAL = ("0.2", "0.3", "0.4", "0.6", "0.7", "0.8", "0.9")


def _match_decimal_uf_cap(val_cand: str, t_strip: str) -> Optional[str]:
    """Extract a bare decimal-uF capacitor string ('0.047', 'Q.047', '0,022', '0.022D', 'T0.0039l')."""
    if re.fullmatch(r"0\.\d{1,5}", val_cand):
        return val_cand
    if re.fullmatch(r"0\.\d{2,5}[DJKMNZ]", val_cand):
        return val_cand[:-1]
    if re.fullmatch(r"[OQ]\.(?:0\d{1,4}|[1-6]\d)[DJKMNZ]?", val_cand):
        return "0." + re.sub(r"[DJKMNZ]$", "", val_cand[2:])
    if re.fullmatch(r"[0OQ],\d{1,5}[DJKMNZ]?\.?", t_strip):
        return "0." + re.sub(r"[DJKMNZ]$", "", t_strip.rstrip(".")[2:])
    m_grazed_cap = re.fullmatch(r"[1IlT](0\.0\d{2,3})[1Il|]?", t_strip)
    if m_grazed_cap:
        return m_grazed_cap.group(1)
    return None


def _classify_decimal_uf_cap(st: _ValueState, ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Vintage unitless decimal-uF ceramic/film caps; 1-decimal BJT bias values ('0.6', '0.7') are dc notes."""
    if not st.is_plain:
        return None
    dec_cap_cand = _match_decimal_uf_cap(st.val_cand, ctx.t_raw.strip())
    if dec_cap_cand is None:
        return None
    if dec_cap_cand in _DC_BIAS_ONE_DECIMAL:
        return _token_result(dec_cap_cand, extra={"dc_voltage_note": True})
    dec_f = float(dec_cap_cand)
    if 0.0001 <= dec_f <= 0.68:
        c_val = dec_f * 1e-6
        return _token_result(
            format_si_value(c_val), role="value", comp_hint="cap", parsed_value=c_val, extra={"implied_uf": True}
        )
    return None


def _classify_turns_meg_inductor(st: _ValueState) -> Optional[Dict[str, Any]]:
    """Coil turn counts ('40t'), bare 'M' megohm ('2.2M'), and RKM / micro inductors ('4u7H', '560uL')."""
    val_cand = st.val_cand
    # Reject coil turn-count abbreviations like '40t', '60T' (so 't' is never parsed as Tera!)
    m_turns = re.fullmatch(r"(\d{1,4})[tT]", val_cand)
    if m_turns:
        return _token_result(val_cand, extra={"turns": int(m_turns.group(1))})

    m_meg = re.fullmatch(r"(\d+(?:\.\d+)?)M(?:Ω|ohm)?", val_cand)
    if m_meg:
        v_ohm = float(m_meg.group(1)) * 1e6
        meg_extra = dict(st.extra)
        meg_extra["explicit_unit"] = True
        return _token_result(format_si_value(v_ohm), role="value", comp_hint="res", parsed_value=v_ohm, extra=meg_extra)

    m_ind_rkm = re.fullmatch(r"(\d+)([mMuU])(\d+)[Hh]", val_cand)
    if m_ind_rkm:
        whole, u_ch, frac = m_ind_rkm.groups()
        mult_i = 1e-3 if u_ch.lower() == "m" else 1e-6
        v_ind = float(f"{whole}.{frac}") * mult_i
        return _token_result(_format_normalized_value(v_ind, "H", "ind"), role="value", comp_hint="ind", parsed_value=v_ind)
    m_ind_micro_ocr = re.fullmatch(r"(\d+(?:\.\d+)?)[uU][HhLlIi]", val_cand)
    if m_ind_micro_ocr:
        v_ind = float(m_ind_micro_ocr.group(1)) * 1e-6
        if v_ind > 0:
            return _token_result(
                _format_normalized_value(v_ind, "H", "ind"),
                role="value",
                comp_hint="ind",
                parsed_value=v_ind,
                extra={"explicit_unit": True},
            )
    return None


def _reject_fused_rkm(val_cand: str) -> Optional[Dict[str, Any]]:
    """Reject fused '<num>R<3-digit-refdes>' ('104R404') and concatenated cap tokens ('1390P01')."""
    m_bad_rkm = re.fullmatch(r"(\d+)[RrKkM](\d+)", val_cand)
    if m_bad_rkm and (len(m_bad_rkm.group(2)) >= 3 or (len(m_bad_rkm.group(1)) >= 3 and "r" in val_cand.lower())):
        return _token_result(val_cand)
    m_bad_cap_rkm = re.fullmatch(r"(\d+)[PpNnUu](\d+)", val_cand)
    if m_bad_cap_rkm and (
        len(m_bad_cap_rkm.group(1)) >= 3
        or len(m_bad_cap_rkm.group(2)) >= 3
        or m_bad_cap_rkm.group(2).startswith("0")
    ):
        return _token_result(val_cand)
    return None


def _reject_parsed_fragment(st: _ValueState, val: float) -> Optional[Dict[str, Any]]:
    """Reject clipped / bare-number fragments that parse as values; tags bare E24 ints in `st.extra`.

    Leading-dot fragments ('.6K', '.64'), trailing-dot 1-2 digit bias voltages ('15.'), leading-zero ints,
    single-digit pins 1..9, bare decimals (DC bias), bare numbers > 1000 and non-E24 bare integers.
    Strips a stray trailing period ('470.' -> '470').
    """
    if st.is_plain and re.fullmatch(r"\.\d+[KkMmRrΩ]?", st.val_cand):
        return _token_result(
            st.val_cand,
            extra={"dc_voltage_note": True} if st.val_cand[-1].isdigit() else {"clipped_value_fragment": True},
        )
    if st.is_plain and re.fullmatch(r"\d{1,2}\.", st.val_cand):
        return _token_result(st.val_cand, extra={"dc_voltage_note": True})
    if re.fullmatch(r"\d+\.", st.val_cand):
        st.val_cand = st.val_cand[:-1]
    val_cand = st.val_cand
    is_bare_num = bool(re.fullmatch(r"\d+(?:\.\d+)?", val_cand)) and st.is_plain
    if not is_bare_num:
        return None
    if val_cand.startswith("0") and "." not in val_cand:
        return _token_result(val_cand)
    if val < 10.0 and val >= 1.0:
        return _token_result(val_cand, extra={"pin_or_section_candidate": True})
    if "." in val_cand:
        return _token_result(val_cand, extra={"dc_voltage_note": True})
    if val > 1000.0:
        return _token_result(val_cand)
    iv = int(val_cand)
    if iv not in E24_BARE_RES_VALS:
        return _token_result(val_cand, extra={"bare_int": iv, "clipped_refdes_candidate": True})
    st.extra["bare_int"] = iv
    st.extra["is_bare_e24"] = True
    return None


def _infer_value_unit(st: _ValueState, val: float, low_v: str, has_ohm_sym: bool) -> Tuple[str, Optional[str], float]:
    """Infer (raw_unit, comp_hint, value) from the unit suffix of the parsed value text."""
    val_cand = st.val_cand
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
        # Tag decimal voltage callouts ('3.1V', '5.6V') so they are filtered as DC bias annotations
        # unless sitting right on a real voltage/zener symbol
        if "." in val_cand:
            st.extra["dc_voltage_callout"] = True
    elif low_v.endswith("a"):
        raw_unit = "A"
        hint = "current"
    elif has_ohm_sym:
        raw_unit = "Ω"
        hint = "antenna" if abs(val - 300.0) < 1e-6 else "res"
        st.extra["explicit_unit"] = True
    elif (
        low_v.endswith(("k", "r"))
        or "meg" in low_v
        or re.fullmatch(r"\d+[RrKkM]\d+", val_cand)
    ):
        hint = "res"
        st.extra["explicit_unit"] = True
    elif low_v.endswith(("u", "n", "p")) or re.fullmatch(r"\d+[UuNnPp]\d+", val_cand):
        hint = "polcap" if (("u" in low_v) and val >= 1e-6) else "cap"
    elif st.had_plus and re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
        # '+22' on an electrolytic capacitor -> 22u
        val = val * 1e-6
        hint = "polcap"
    elif re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
        # Bare E24 integer (e.g. '47', '100', '220') or pot/power resistor
        hint = "res" if (st.is_pot_taper or st.is_power_res) else None
    return raw_unit, hint, val


def _repair_e24_digit_confusion(val_cand: str) -> str:
    """Snap non-E24 k/M resistor values whose single-digit OCR confusion neighbors uniquely hit an E24 mantissa."""
    m = re.fullmatch(r"([1-9])(\.?)([0-9])(0?)([KkMm])", val_cand)
    if not m:
        return val_cand
    d0, dot, d1, trail_zero, unit = m.groups()
    if dot and trail_zero:
        return val_cand
    mant = int(d0 + d1)
    repaired = _E24_UNIQUE_OCR_MAP.get(mant)
    if repaired is None:
        return val_cand
    rs = str(repaired)
    return f"{rs[0]}{dot}{rs[1]}{trail_zero}{unit}"


def _rule_component_value(ctx: _TokenCtx) -> Optional[Dict[str, Any]]:
    """Standard & RKM component values (100k, 4K7, 2u2, 47uF, 10n, 1Meg, 10mH, 12V, 300Ω, 100R, 47)."""
    st = _init_value_state(ctx.t_norm)
    _repair_value_ocr(st)
    _strip_pot_taper_or_tolerance(st)
    for stage_result in (
        lambda: _strip_power_resistor_notation(st, ctx),
        lambda: _classify_decimal_uf_cap(st, ctx),
    ):
        res = stage_result()
        if res is not None:
            return res

    if not st.is_pot_taper:
        st.val_cand = _repair_e24_digit_confusion(st.val_cand)

    res_tmi = _classify_turns_meg_inductor(st)
    if res_tmi is not None:
        return res_tmi

    has_ohm_sym = ("Ω" in st.val_cand) or ("ohm" in st.val_cand.lower())
    low_v = st.val_cand.lower()

    rejected = _reject_fused_rkm(st.val_cand)
    if rejected is not None:
        return rejected

    val = parse_spice_value(st.val_cand)
    if val is None or not val > 0:
        return None
    rejected = _reject_parsed_fragment(st, val)
    if rejected is not None:
        return rejected
    raw_unit, hint, val = _infer_value_unit(st, val, low_v, has_ohm_sym)
    if not math.isfinite(val) or abs(val) >= 1e18:
        return _token_result(ctx.t_raw)

    norm_text = _format_normalized_value(val, raw_unit, hint)
    if raw_unit:
        st.extra["raw_unit"] = raw_unit
    return _token_result(norm_text, role="value", comp_hint=hint, parsed_value=val, extra=st.extra)


# Ordered classification rules: first rule returning a result wins.
_CLASSIFY_RULES = (
    ("cap_voltage_fragment", _rule_cap_voltage_fragment),
    ("empty_norm", _rule_empty_norm),
    ("zener_keyword", _rule_zener_keyword),
    ("part_number", _rule_part_number),
    ("net_label", _rule_net_label),
    ("i_volt", _rule_i_volt),
    ("refdes", _rule_refdes),
    ("rkm_voltage", _rule_rkm_voltage),
    ("dropped_micro", _rule_dropped_micro),
    ("cap_voltage_pair", _rule_cap_voltage_pair),
    ("source_waveform", _rule_source_waveform),
    ("crystal_frequency", _rule_crystal_frequency),
    ("percentage", _rule_percentage),
    ("component_value", _rule_component_value),
)


def classify_text_token(raw_text: str) -> Dict[str, Any]:
    """
    Classify a single cleaned OCR token into structured electronics semantics:
    Returns a dict with keys:
      text, role, comp_hint, parsed_value, orig_refdes, spice_model, multiplicity, extra
    """
    t_raw = raw_text.strip()
    if not t_raw or not _has_ascii_alnum(t_raw):
        return _token_result("")

    # Check bare antenna words before stripping spaces
    if _RE_ANT_BARE.fullmatch(t_raw):
        return _token_result("ANT", role="refdes", comp_hint="antenna", orig_refdes=t_raw if t_raw.upper() != "ANT" else None)

    ctx = _build_token_ctx(t_raw)
    for _name, rule in _CLASSIFY_RULES:
        res = rule(ctx)
        if res is not None:
            return res
    return _token_result(t_raw)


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

    # Case B: No space between comma-separated RefDes pair and glued part number
    # (e.g. 'Ds, DeW06A', 'Q1, Q22SC1815', 'Q101, Q102BC547', 'D1, D21N4148')
    m_glued_tok = re.match(r"^(.+?)[\s,]+([A-Za-z0-9-]{6,})$", s)
    if m_glued_tok:
        prefix_head, glued_tail = m_glued_tok.group(1).strip(), m_glued_tok.group(2).strip()
        best_glued: Optional[Tuple[Tuple[int, int, int], Dict[str, Any]]] = None
        for split_k in (2, 3, 4, 5):
            if len(glued_tail) - split_k < 4:
                continue
            ref_part, pn_part = glued_tail[:split_k], glued_tail[split_k:]
            if not re.fullmatch(r"(?:TR|ZD|CR|[QD])[0-9A-Za-z]{1,3}", ref_part, re.IGNORECASE):
                continue
            pn_clean = _strip_edge_noise(pn_part)
            pn_g = _match_part_number(pn_clean)
            if pn_g is None:
                continue
            ref_list, ref_hint = _repair_noisy_refdes_pair(f"{prefix_head}, {ref_part}")
            if len(ref_list) < 2:
                continue
            # Prefer consecutive ascending RefDes pairs and exact (un-repaired) part-number boundaries
            nums = [int(m_n.group(1)) for r in ref_list if (m_n := re.search(r"(\d+)$", r))]
            is_consec = int(len(nums) >= 2 and 1 <= nums[-1] - nums[0] <= 2)
            is_exact_pn = int(pn_clean.upper() == pn_g[0].upper())
            rank = (is_consec, is_exact_pn, split_k)
            if best_glued is None or rank > best_glued[0]:
                best_glued = (
                    rank,
                    {
                        "refdes_list": ref_list,
                        "part_number": pn_g[0],
                        "comp_hint": pn_g[1] or ref_hint,
                        "spice_model": pn_g[2],
                        "multiplicity": max(mult, len(ref_list)),
                    },
                )
        if best_glued is not None:
            return best_glued[1]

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


# ---------------------------------------------------------------------------
# Single Electronics Domain-Grammar Bonus Scorer
# ---------------------------------------------------------------------------

_RE_COMPACT_NUMBER = re.compile(r"^[+-]?\d{1,4}(?:\.\d{1,3})?$")
_RE_COMPACT_PWR_OR_VI = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:V|MV|MA|UA|μA|A|W|HZ|KHZ|MHZ)$", re.IGNORECASE)
_RE_COMPACT_3SK = re.compile(r"^3SK\d+[A-Z0-9-]*$", re.IGNORECASE)
_COMPACT_NET_TAGS: FrozenSet[str] = frozenset(
    {
        "GND", "IN", "OUT", "+B", "-B", "B+", "B-", "T.P.", "TP", "NC", "COM",
        "VCC", "VEE", "VDD", "VSS", "AC", "DC", "AM", "FM", "IF", "RF", "AF",
        "CH", "AUX", "MIC", "TAPE", "PHONO", "MONO", "STEREO", "REC", "PB",
        "ANT", "OSC", "DET", "AGC", "AFC", "MPX", "SW", "SP", "PWR",
    }
)
_COMPACT_SINGLE_LETTERS: FrozenSet[str] = frozenset("BECGDSLRAKP")
_COMPACT_BAD_LEAD: FrozenSet[str] = frozenset({"/", ",", ")", ":"})
_COMPACT_BAD_TRAIL: FrozenSet[str] = frozenset({"/", ",", "("})


def electronics_domain_bonus(
    text: str,
    *,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    compact: bool = False,
) -> float:
    """Score how strongly ``text`` matches valid electronics schematic grammar.

    - ``compact=False`` (default): full-range bonus in ``[-0.50, +0.48]`` using
      ``classify_fn`` (defaulting to ``classify_text_token``) across raw,
      compacted, and whitespace-split sub-tokens.
    - ``compact=True``: lighter strict orientation/sub-view prior in ``[-0.25, +0.20]``
      using canonical ``part_registry.match_part_number`` & ``RE_CLEAN_REFDES``
      (no fuzzy repair, so clean reads strictly beat garbled ones).
    """
    raw = (text or "").strip()
    compact_raw = re.sub(r"\s+", "", raw) if raw else ""
    if not compact_raw:
        return -0.25 if compact else -0.50

    if classify_fn is None:
        classify_fn = classify_text_token

    if compact:
        cu = compact_raw.upper()
        if cu[0] in _COMPACT_BAD_LEAD or cu[-1] in _COMPACT_BAD_TRAIL:
            return -0.06 if any(ch.isalnum() for ch in cu) else -0.15
        if match_part_number(cu) is not None or _RE_COMPACT_3SK.fullmatch(cu):
            return 0.20
        if RE_CLEAN_REFDES.fullmatch(cu):
            return 0.18
        if _RE_COMPACT_PWR_OR_VI.fullmatch(cu):
            return 0.18
        if cu in _COMPACT_NET_TAGS:
            return 0.15
        info = classify_fn(compact_raw)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        extra = info.get("extra") or {}
        if role == "value" and not extra.get("recovered_micro_unit"):
            return 0.16 if hint is not None else 0.08
        if _RE_COMPACT_NUMBER.fullmatch(cu):
            return 0.08
        if len(cu) == 1 and cu in _COMPACT_SINGLE_LETTERS:
            return 0.06
        return 0.02 if any(ch.isalnum() for ch in cu) else -0.15

    cands: List[str] = [raw]
    if compact_raw != raw:
        cands.append(compact_raw)
    parts = [p for p in re.split(r"\s+", raw) if p]
    if len(parts) >= 2:
        cands.extend(parts)

    best = 0.0
    for c in cands:
        info = classify_fn(c)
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
            if _RE_SPACE_DECIMAL_SI.fullmatch(c.strip()):
                best = max(best, 0.36)
            elif _RE_SHORT_NUM_OR_VOLT.fullmatch(cu):
                best = max(best, 0.14)
            elif cu in _VALID_SINGLE_SCHEMATIC_LETTERS:
                best = max(best, 0.10)
    return best


_quick_domain_bonus = electronics_domain_bonus
