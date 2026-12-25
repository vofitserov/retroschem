"""Pure OCR-confusion repairs for part numbers, noisy RefDes sequences, and glued RefDes+value tokens.

Stage: Stage 2 & Stage 7 (OCR Token Repair — Confusable-Char, Glued RefDes/Value & Part-Number Normalization).

Provides deterministic and lexicon-constrained normalization pipelines used during Stage 2
raw-box/split-token extraction and Stage 7 component-value/part-number association:
- Part-number repair (`_repair_part_number_ocr`) combining glyph cleanup, suffix/tail stripping,
  JIS structural fixes, and `fuzzy_part.fuzzy_known_part`.
- Shared-legend RefDes range/list parsing and subscript-digit pair repair (`_parse_refdes_sequence`,
  `_repair_noisy_refdes_pair`).
- Fused `<RefDes><Value>` token splitting (`_split_glued_refdes_value`).
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import AbstractSet, List, NamedTuple, Optional, Tuple

from ..common.part_registry import (
    KNOWN_PART_HINTS as _KNOWN_PART_HINTS,
    PART_FAMILY_RULES as _PART_FAMILY_RULES,
)
from .fuzzy_part import FREE, PREFIX, STRICT, fuzzy_known_part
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
    """Load and compile declarative `part_glued_tail_rules` patterns from `ocr_normalizations.json`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization, module initialization).
    Inputs: None (reads `part_glued_tail_rules` via `_load_ocr_normalizations()`).
    Outputs: `Tuple[Tuple[re.Pattern[str], int, int, str], ...]` of `(pattern, min_len, min_base, match_mode)` tuples.
    """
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
    """Check whether uppercase token `up` matches any semiconductor/IC part-family regex.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase candidate part-number token.
    Outputs: `bool` `True` if any pattern in `_PART_FAMILY_RULES` full-matches `up`.
    """
    return any(pat.fullmatch(up) for pat, _ in _PART_FAMILY_RULES)


def _is_protected_hyphen_part(up: str) -> bool:
    """Check whether a hyphenated token belongs to a known hyphenated part family.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase candidate part-number token.
    Outputs: `bool` `True` when `up` is in `_KNOWN_PART_HINTS`, its pre-hyphen head is in `_HYPHENATED_PART_HEADS`, or it prefixes any entry in `_HYPHENATED_KNOWN_PARTS`.
    """
    if up in _KNOWN_PART_HINTS:
        return True
    if "-" not in up:
        return False
    head = up.rsplit("-", 1)[0]
    if head in _HYPHENATED_PART_HEADS:
        return True
    return any(k.startswith(up) for k in _HYPHENATED_KNOWN_PARTS)


def _pn_strip_suffixes(up: str) -> str:
    """Strip multiplicity, non-protected sub-unit, and comma-separated JIS hFE rank-list suffixes.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase part-number token.
    Outputs: `str` token with trailing `X<n>`/`×<n>`, non-protected `-<digit>` (when base is known/family-shaped), comma JIS hFE rank lists, and trailing hyphens removed while preserving single hyphenated JIS hFE ranks (e.g. `'2SC1815-GR'`).
    """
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
    """Strip declarative glued tails (`OR`/`0R`, `/1`, `/2`, clipped multiplicity) when the base validates.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase part-number candidate.
    Outputs: `str` stripped or strictly fuzzy-repaired base part number matching `_PART_GLUED_TAIL_RULES`, or `up` unchanged (short-circuits if already in `_KNOWN_PART_HINTS`).
    """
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
    """Normalize leading stylized Greek mu or CJK glyphs (`Μ`/`μ`/`µ`/`从`) to Latin `'U'`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase part-number candidate.
    Outputs: `str` candidate with a leading NEC italic mu / CJK glyph replaced by `'U'`.
    """
    return re.sub("^[\u039c\u03bc\u00b5\u4ece]", "U", up)


def _pn_strip_leading_noise(up: str) -> str:
    """Recover JIS or known diode/transistor part numbers glued to leading scan or RefDes noise.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase part-number candidate.
    Outputs: `str` trailing JIS `2S...`/`25...` substring or `Q`/`D`-stripped known part from `_KNOWN_PART_HINTS`, or `up` unchanged.
    """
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
    """Apply generic JIS family-prefix OCR repairs (`25x` -> `2Sx`, `15xxxx`/`ISxxxx`/`LSxxxx` -> `1Sxxxx`).

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase part-number candidate.
    Outputs: `str` structurally normalized JIS part number, or `up` unchanged.
    """
    if re.match(r"^25[ABCDKJ][0-9A-Z]{2,5}(?:-[A-Z]{1,2})?$", up):
        up = "2S" + up[2:]
    elif re.fullmatch(r"(?:15|[IL][S5])\d{4}[A-Z]{0,2}", up):
        up = "1S" + up[2:]
    return up


def _pn_fuzzy_lexicon(up: str) -> str:
    """Snap an unknown part candidate to a unique lexicon entry via OCR-weighted fuzzy matching.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization).
    Inputs: `up` (`str`) uppercase candidate token after deterministic cleanup steps.
    Outputs: `str` matched canonical part (preserving any `-<JIS_RANK>` suffix) using `PREFIX`, `STRICT`, or `FREE` mode in `fuzzy_known_part`, or `up` unchanged when already known, RefDes/value-guarded, or unmatched.
    """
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
    """Repair low-DPI OCR confusions in a candidate semiconductor/IC part number.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Part-Number Normalization; also called in Stage 2 split-token merging).
    Inputs: `cand` (`str`) raw or edge-cleaned OCR token string.
    Outputs: `str` uppercased token after running `_PART_NUMBER_REPAIR_STEPS` (glyph normalization, suffix/leading-noise/glued-tail stripping, JIS prefix repair, and lexicon-constrained fuzzy snapping); cached via `@lru_cache(maxsize=8192)`.
    """
    up = cand.upper().strip()
    for step in _PART_NUMBER_REPAIR_STEPS:
        up = step(up)
    return up


def _parse_refdes_sequence(seq_str: str) -> Tuple[List[str], Optional[str]]:
    """Parse a multi-RefDes range (`Q1-Q3`, `Q1~Q3`) or list (`Q1, Q2`, `Q3,4`, `Q1/Q2`) into canonical designators.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Shared-Legend RefDes Parsing).
    Inputs: `seq_str` (`str`) raw RefDes sequence header string.
    Outputs: `Tuple[List[str], Optional[str]]` `(canonical_refdes_list, comp_hint)` when >=2 valid RefDes entries are parsed (rejecting electrolytic `C/V` ratios such as `'C24/50'` and leading-zero numbers), else `([], None)`.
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
    """Recover shared `Q`/`D`/`TR`/`ZD`/`CR` RefDes pairs or tilde ranges with corrupted subscript digits.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Shared-Legend RefDes Parsing).
    Inputs: `seq_str` (`str`) raw multi-RefDes legend header (e.g. `'Qs, Q6'`, `'Q14, Qt5'`, `'Dr~ D10'`).
    Outputs: `Tuple[List[str], Optional[str]]` `(canonical_refdes_list, comp_hint)` for an exact sequence, a same-prefix tilde range with `1 <= a < b <= a + 4`, or a comma/dot/dash pair with `1 <= a < b <= a + 2`, else `([], None)`.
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
        """Parse an uncorrupted positive RefDes subscript integer without glyph substitution.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Shared-Legend RefDes Parsing).
        Inputs: `tok` (`str`) raw subscript fragment following the RefDes prefix.
        Outputs: `Optional[int]` integer in `[1, 999]` when all non-punctuation chars are digits without leading `'0'`, else `None`.
        """
        c = re.sub(r"[^0-9]", "", tok)
        if c and c == re.sub(r"[.:?]", "", tok) and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 999 else None
        return None

    def _to_int_rep(tok: str) -> Optional[int]:
        """Parse a corrupted RefDes subscript integer after mapping confusable chars via `_SUBSCRIPT_DIGIT_TRANS`.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Shared-Legend RefDes Parsing).
        Inputs: `tok` (`str`) raw subscript fragment following the RefDes prefix.
        Outputs: `Optional[int]` repaired integer in `[1, 999]` without leading `'0'`, else `None`.
        """
        c = re.sub(r"[.:?]", "", tok).translate(_SUBSCRIPT_DIGIT_TRANS)
        if c.isdigit() and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 999 else None
        return None

    ca, cb = _to_int_clean(raw_a), _to_int_clean(raw_b)
    ra, rb = _to_int_rep(raw_a), _to_int_rep(raw_b)

    def _emit_refs(lo: int, hi: int) -> Tuple[List[str], Optional[str]]:
        """Expand inclusive integer bounds `[lo, hi]` with outer prefix `pref` into canonical RefDes strings.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Shared-Legend RefDes Parsing).
        Inputs: `lo` (`int`) start index; `hi` (`int`) inclusive end index.
        Outputs: `Tuple[List[str], Optional[str]]` `(canonical_refdes_list, comp_hint)`.
        """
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


class _GluedSpec(NamedTuple):
    """Per-component-family regex and value-table spec for splitting fused `<RefDes><Value>` tokens.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Glued RefDes+Value Splitting).
    """

    prefixes: AbstractSet[str]
    dec_re: re.Pattern[str]
    int_re: re.Pattern[str]
    valid: AbstractSet[int]
    pre_max_len: Optional[int]
    pure_min_d: int
    pure_lens: Tuple[int, ...]
    pure_max_head: int
    pre_any: bool = False


_GLUED_FAMILY_SPECS: Tuple[_GluedSpec, ...] = (
    _GluedSpec(frozenset({"R", "VR"}), re.compile(r"(\d\.\d+[KkMm])$"), re.compile(r"(\d+)([KkMm])$"), _E24_RES_INT_VALS, 3, 2, (3, 2, 1), 3),
    _GluedSpec(frozenset({"C", "VC", "TC"}), re.compile(r"(0\.\d{1,5})$"), re.compile(r"(\d+)([PpNn])$"), _STD_CAP_P_VALS, None, 3, (4, 3, 2, 1), 3),
    _GluedSpec(frozenset({"L"}), re.compile(r"(\d+\.\d+[uµμm][Hh])$"), re.compile(r"(\d+)([uµμm][Hh])$"), _E24_RES_INT_VALS, None, 3, (2, 3, 1), 2, True),
)
_BARE_GLUED_RES_OHMS: AbstractSet[int] = frozenset({10, 22, 33, 47, 56, 68, 100, 120, 150, 180, 220, 270, 300, 330, 470, 510, 560, 680})
_STD_ELEC_TRIM: AbstractSet[int] = frozenset({1, 2, 3, 4, 10, 22, 33, 47, 100, 220, 330, 470})


def _clean_glued_ref(pref: str, head: str) -> Optional[str]:
    r"""Assemble an uppercase RefDes from prefix `pref` and numeric/letter suffix `head` if well-formed.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Glued RefDes+Value Splitting).
    Inputs: `pref` (`str`) uppercase RefDes prefix; `head` (`str`) candidate designator digits plus optional single letter.
    Outputs: `Optional[str]` `f"{pref}{head.upper()}"` when `head` matches `\d{1,3}[A-Za-z]?`, else `None`.
    """
    return f"{pref}{head.upper()}" if re.fullmatch(r"\d{1,3}[A-Za-z]?", head) else None


def _split_suffix_int_unit(pref: str, rest: str, spec: _GluedSpec) -> Optional[Tuple[Optional[str], str]]:
    """Split a fused `<RefDes><int><unit>` remainder using family rules and standard-value tables in `spec`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Glued RefDes+Value Splitting).
    Inputs: `pref` (`str`) uppercase RefDes prefix; `rest` (`str`) token substring after `pref`; `spec` (`_GluedSpec`) family patterns and valid integer set.
    Outputs: `Optional[Tuple[Optional[str], str]]` `(refdes_or_None, value_str)` when a valid suffix value is isolated (returning `None` for the RefDes if leading garbage precedes the digits), else `None`.
    """
    m = spec.int_re.search(rest)
    if not m:
        return None
    digits, unit = m.group(1), m.group(2)
    if rest[: m.start()]:
        if spec.pre_any:
            return (None, f"{digits}{unit}")
        for k in range(len(digits)):
            cand = digits[k:]
            if (spec.pre_max_len is None or len(cand) <= spec.pre_max_len) and int(cand) in spec.valid:
                return (None, f"{cand}{unit}")
        return None
    if len(digits) < spec.pure_min_d:
        return None
    for vlen in spec.pure_lens:
        head_len = len(digits) - vlen
        if 1 <= head_len <= spec.pure_max_head and int(digits[head_len:]) in spec.valid:
            return (_clean_glued_ref(pref, digits[:head_len]), f"{digits[head_len:]}{unit}")
    return None


def _split_electrolytic_tail(pref: str, rest: str) -> Optional[Tuple[Optional[str], str]]:
    """Split a capacitor remainder ending in an electrolytic `<uF>/<V>` rating into optional RefDes and value.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Glued RefDes+Value Splitting).
    Inputs: `pref` (`str`) uppercase capacitor RefDes prefix (`C`/`VC`/`TC`); `rest` (`str`) substring after `pref`.
    Outputs: `Optional[Tuple[Optional[str], str]]` `(refdes_or_None, cap_volt_str)` when the denominator is in `_CAP_VOLT_RATINGS` (trimming fused leading digits onto `_STD_ELEC_TRIM` when `head` is non-numeric), else `None`.
    """
    m_el = re.search(r"((?:0\.\d+|\d+(?:\.\d+)?)/\d+(?:\.\d+)?[Vv]?)$", rest)
    if not m_el or m_el.start() < 1:
        return None
    tail, head = m_el.group(1), rest[: m_el.start()]
    num_part, volt_part = tail.split("/", 1)
    if volt_part.rstrip("Vv") not in _CAP_VOLT_RATINGS:
        return None
    if "." not in num_part and len(num_part) >= 3 and not head.isdigit() and int(num_part) not in (_STD_ELEC_TRIM | {1000}):
        for vlen in (3, 2, 1):
            if len(num_part) > vlen and int(num_part[-vlen:]) in _STD_ELEC_TRIM:
                return (None, f"{num_part[-vlen:]}/{volt_part}")
    return (_clean_glued_ref(pref, head), tail)


def _split_glued_refdes_value(tok_str: str) -> Optional[Tuple[Optional[str], str]]:
    """Split a single fused `<RefDes><Value>` OCR token into optional RefDes and passive value text.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Glued RefDes+Value Splitting; called by Stage 2 `raw_box._split_glued_sub_part`).
    Inputs: `tok_str` (`str`) raw single-chunk OCR token (e.g. `'R603.6K'`, `'Cios10/25'`, `'L918uH'`).
    Outputs: `Optional[Tuple[Optional[str], str]]` `(canonical_refdes_or_None, value_str)` across electrolytic `C/V`, decimal-unit, integer-unit, and bare E24 resistor patterns, or `None` if not fused.
    """
    s = _strip_edge_noise(tok_str)
    m_pref = re.match(r"^(VR|VC|TC|ZD|R|C|L)(.+)$", s, re.IGNORECASE) if len(s) >= 4 else None
    if not m_pref or len(m_pref.group(2)) < 3:
        return None
    pref, rest = m_pref.group(1).upper(), m_pref.group(2)
    spec = next((sp for sp in _GLUED_FAMILY_SPECS if pref in sp.prefixes), None)
    if spec is None:
        return None
    if "C" in spec.prefixes and (hit := _split_electrolytic_tail(pref, rest)) is not None:
        return hit
    if (m_dec := spec.dec_re.search(rest)) and m_dec.start() >= 1:
        return (_clean_glued_ref(pref, rest[: m_dec.start()]), m_dec.group(1))
    if (hit := _split_suffix_int_unit(pref, rest, spec)) is not None:
        return hit
    if "R" in spec.prefixes and (m_bare := re.fullmatch(r"([A-Za-z0-9]{1,3}?)(\d{2,3})", rest)):
        head_b, tail_b = m_bare.group(1), m_bare.group(2)
        if int(tail_b) in _BARE_GLUED_RES_OHMS:
            return (_clean_glued_ref(pref, head_b), tail_b) if re.fullmatch(r"\d{1,2}", head_b) else (
                (None, tail_b) if re.fullmatch(r"[A-Za-z]{1,2}", head_b) else None
            )
    return None
