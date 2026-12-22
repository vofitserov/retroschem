"""Pure OCR-confusion repairs (part numbers, noisy RefDes pairs, glued RefDes+value)."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import List, Optional, Tuple

from .fuzzy_part import FREE, PREFIX, STRICT, fuzzy_known_part
from .parts import _KNOWN_PART_HINTS, _PART_FAMILY_RULES
from .common import (
    _CAP_VOLT_RATINGS,
    _E24_RES_INT_VALS,
    _REFDES_PREFIX_TO_HINT,
    _RE_REFDES,
    _STD_CAP_P_VALS,
    _canonicalize_refdes,
    _load_ocr_normalizations,
    _strip_edge_noise,
)

# Hyphenated known parts & stems derived directly from _KNOWN_PART_HINTS (no hardcoded prefix allowlist).
_HYPHENATED_KNOWN_PARTS: Tuple[str, ...] = tuple(k for k in _KNOWN_PART_HINTS if "-" in k)
_HYPHENATED_PART_HEADS: frozenset[str] = frozenset(k.split("-", 1)[0] for k in _HYPHENATED_KNOWN_PARTS)


def _compile_glued_tail_rules() -> Tuple[Tuple[re.Pattern[str], int, int, str], ...]:
    rules = []
    for entry in _load_ocr_normalizations().get("part_glued_tail_rules", ()):
        rules.append(
            (
                re.compile(entry["pattern"]),
                int(entry.get("min_len", 5)),
                int(entry.get("min_base", 4)),
                str(entry.get("match_mode", "known_exact")),
            )
        )
    return tuple(rules)


_PART_GLUED_TAIL_RULES: Tuple[Tuple[re.Pattern[str], int, int, str], ...] = _compile_glued_tail_rules()
_SUBSCRIPT_DIGIT_TRANS = str.maketrans(_load_ocr_normalizations()["subscript_digit_confusions"])


def _pn_is_family_shaped(up: str) -> bool:
    return any(pat.fullmatch(up) for pat, _ in _PART_FAMILY_RULES)


def _is_protected_hyphen_part(up: str) -> bool:
    """True when a hyphenated token belongs to a known hyphenated part family (exact, stem, or clipped prefix)."""
    if up in _KNOWN_PART_HINTS:
        return True
    if "-" not in up:
        return False
    head = up.rsplit("-", 1)[0]
    if head in _HYPHENATED_PART_HEADS:
        return True
    return any(k.startswith(up) for k in _HYPHENATED_KNOWN_PARTS)


def _pn_strip_suffixes(up: str) -> str:
    """Strip multiplicity / hFE-rank-list / sub-unit suffixes using lexicon-derived hyphen preservation."""
    # Always strip trailing multiplicity suffix ('x2', '×2', 'x4').
    up = re.sub(r"[X×]\d+$", "", up)
    # Strip trailing single-digit sub-unit suffix ('-1', '-2') ONLY when the hyphen is NOT part of a
    # known hyphenated part family (derived from _KNOWN_PART_HINTS) and the stripped base is a valid part.
    if re.search(r"-\d$", up) and not _is_protected_hyphen_part(up):
        base = up[:-2]
        if base in _KNOWN_PART_HINTS or _pn_is_family_shaped(base):
            up = base
    # Strip comma-separated JIS hFE rank lists (e.g. '2SC458C,D' -> '2SC458C', '2SC1815-Y,GR' -> '2SC1815'),
    # while PRESERVING clean single hyphenated hFE gain-rank suffixes ('2SC1923-O', '2SC1815-GR', '2SA733-P')!
    m_jis_rank_list = re.fullmatch(
        r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)(?:,(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B)(?:,[A-Z]{1,2})?|-(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B),[A-Z]{1,2})",
        up,
    )
    if m_jis_rank_list:
        up = m_jis_rank_list.group(1)
    up = up.rstrip("-")
    return up


def _pn_strip_glued_tails(up: str) -> str:
    """Strip declarative glued tails (alternate-part 'OR'/'0R', half-package '/1'/'/2', clipped multiplicity)
    only when the resulting base resolves to a verified known or family-shaped part."""
    if up in _KNOWN_PART_HINTS:
        return up
    for pat, min_len, min_base, match_mode in _PART_GLUED_TAIL_RULES:
        if len(up) < min_len:
            continue
        m = pat.search(up)
        if not m:
            continue
        base = up[: m.start()]
        if len(base) < min_base:
            continue
        if match_mode == "known_exact":
            if base in _KNOWN_PART_HINTS:
                return base
        elif match_mode == "known_or_family":
            if base in _KNOWN_PART_HINTS or _pn_is_family_shaped(base):
                return base
        elif match_mode == "strict_fuzzy":
            if base in _KNOWN_PART_HINTS:
                return base
            hit = fuzzy_known_part(base, STRICT)
            if hit:
                return hit
    return up


def _pn_normalize_glyphs(up: str) -> str:
    """Map stylized/foreign glyphs OCR emits for Latin ones (NEC italic mu prefix -> 'U')."""
    return re.sub("^[\u039c\u03bc\u00b5\u4ece]", "U", up)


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
        # Recover glued RefDes + known part number (e.g. 'DeW06A' -> 'W06A', 'D11S2473' -> '1S2473')
        if up[:1] in ("Q", "D"):
            for k in range(1, 5):
                if len(up) - k >= 4 and up[k:] in _KNOWN_PART_HINTS:
                    up = up[k:]
                    break
    return up


_JIS_RANK = r"(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B)"


def _pn_normalize_structure(up: str) -> str:
    """Generic JIS family-shape normalizations: '25x' -> '2Sx', '15xxxx'/'ISxxxx' -> '1Sxxxx'."""
    if re.match(r"^25[ABCDKJ][0-9A-Z]{2,5}(?:-[A-Z]{1,2})?$", up):
        up = "2S" + up[2:]
    elif re.fullmatch(r"(?:15|[IL][S5])\d{4}[A-Z]{0,2}", up):
        up = "1S" + up[2:]
    return up


def _pn_fuzzy_lexicon(up: str) -> str:
    """Snap an unknown token to the unique known part within OCR-weighted edit distance (see fuzzy_part)."""
    if up in _KNOWN_PART_HINTS or len(up) < 4 or not any(ch.isdigit() for ch in up):
        return up
    if (_RE_REFDES.fullmatch(up) and not (len(up) >= 5 and up[-1] in "HFGKMNPQSTW")) or (
        not any(ch.isalpha() for ch in up) and ("/" in up or "." in up)
    ):
        return up  # well-formed RefDes (excl. IC package suffixes like C577H->UPC577H), or value-like tokens
    m_rank = re.fullmatch(r"(2S[ABCDKJ][0-9A-Z]{2,5})(-" + _JIS_RANK + r")", up)
    base, rank = (m_rank.group(1), m_rank.group(2)) if m_rank else (up, "")
    # A valid (possibly uncatalogued) part only takes glyph-confusion repairs; a short bare number (a value /
    # pin candidate) only a clipped prefix ('2473' -> '1S2473'); 6+ digit runs are never values ('602950' -> 'IG02950')
    mode = PREFIX if (base.isdigit() and len(base) < 6) else (STRICT if _pn_is_family_shaped(up) else FREE)
    hit = fuzzy_known_part(base, mode)
    return hit + rank if hit else up


# Ordered repair pipeline: generic structural normalizations, declarative glued-tail stripping,
# then one lexicon-constrained fuzzy snap.
_PART_NUMBER_REPAIR_STEPS = (
    _pn_normalize_glyphs,
    _pn_strip_suffixes,
    _pn_strip_leading_noise,
    _pn_strip_glued_tails,
    _pn_normalize_structure,
    _pn_fuzzy_lexicon,
)


@lru_cache(maxsize=8192)
def _repair_part_number_ocr(cand: str) -> str:
    """
    Repair low-DPI OCR confusions in semiconductor/IC part numbers:
    - generic suffix stripping (multiplicity 'x2', hFE rank lists, half-package '/2'), glued RefDes/noise prefixes,
      JIS '25C' -> '2SC', zener hyphenation;
    - then a lexicon-constrained fuzzy match (backend/ocr/fuzzy_part.py): OCR glyph-confusion weighted edit
      distance against _KNOWN_PART_HINTS, accepted only for a unique best match within a length-dependent bound
      (e.g. 'QPA2134' -> 'OPA2134', 'HAJI3T' -> 'HA1137', 'ERCO1-02' -> 'ERC01-02', 'C1312' -> '2SC1312').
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
    if len(exact) >= 2 and all(
        ref[-1].isdigit() or ref[-1] in ("A", "B", "C", "D", "L", "R")
        for ref in exact
    ):
        return exact, hint

    m = re.fullmatch(
        r"(TR|ZD|CR|[QD])([0-9A-Za-z.:?]{1,3})\s*([,~.-])\s*\1([0-9A-Za-z.:?]{1,3})",
        s,
        re.IGNORECASE,
    )
    if not m:
        return [], None
    pref = m.group(1).upper()
    raw_a, sep, raw_b = m.group(2), m.group(3), m.group(4)

    def _to_int_clean(tok: str) -> Optional[int]:
        c = re.sub(r"[^0-9]", "", tok)
        if c and c == re.sub(r"[.:?]", "", tok) and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 999 else None
        return None

    def _to_int_rep(tok: str) -> Optional[int]:
        c = re.sub(r"[.:?]", "", tok).translate(_SUBSCRIPT_DIGIT_TRANS)
        if c.isdigit() and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 999 else None
        return None

    ca, cb = _to_int_clean(raw_a), _to_int_clean(raw_b)
    ra, rb = _to_int_rep(raw_a), _to_int_rep(raw_b)

    def _emit_refs(lo: int, hi: int) -> Tuple[List[str], Optional[str]]:
        out: List[str] = []
        ref_hint: Optional[str] = None
        for k in range(lo, hi + 1):
            c_ref, _, h = _canonicalize_refdes(pref, str(k))
            out.append(c_ref)
            ref_hint = h
        return out, ref_hint or _REFDES_PREFIX_TO_HINT.get(pref)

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
            return _emit_refs(a, b)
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
        c_a, _, h_a = _canonicalize_refdes(pref, str(a))
        c_b, _, _ = _canonicalize_refdes(pref, str(b))
        return [c_a, c_b], h_a or _REFDES_PREFIX_TO_HINT.get(pref)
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
