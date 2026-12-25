"""Lexicon-constrained fuzzy vintage part-number matcher (Stage 2 & Stage 7 OCR Token Repair).

Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).

Provides `fuzzy_known_part(cand, mode)` and `fuzzy_known_part_scored(cand, mode)`, which map
a corrupted low-DPI OCR candidate to the unique known part in `_KNOWN_PART_HINTS` whose
OCR-weighted edit distance falls within a length-dependent bound and uniqueness margin.

Edit costs model low-DPI OCR glyph confusions:
- substitution of visually confusable glyphs (5/S, 1/I/L/J/'/', 0/O/D/Q, 0/O/C, 7/T, 4/A, 8/B/3, 2/Z, 6/G, U/V) is cheap;
- inserting/deleting punctuation ('-', '.', ',', '/') is nearly free (hyphenation / stray dots);
- a clipped leading run (tile edge / glued wire), one leading noise glyph, or one trailing grazed-junction
  digit is edge-priced; any other substitution/deletion costs 1; mid/end insertions are not allowed.
mode=STRICT (tokens that already look like a valid part) allows only digit<->letter (and I/L/J)
confusable substitutions, punctuation and a trailing noise digit; mode=PREFIX (short digit-only tokens) allows
only a clipped leading run ('2473' -> '1S2473'), so a real uncatalogued part is never rewritten
into a different catalogued one (e.g. '2SC1816' stays, '2SC4580' -> '2SC458C').
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from ..common.part_registry import KNOWN_PART_HINTS as _KNOWN_PART_HINTS

_CONFUSABLE_GROUPS = ("5S", "1ILJ/", "0ODQ", "0OC", "7T", "4A", "8B3", "2Z", "6G", "UV")
_CONF_PAIRS = {(a, b) for g in _CONFUSABLE_GROUPS for a in g for b in g if a != b}
_PUNCT = "-.,/"
_TRAIL_NOISE = "0123456789I"

SUB_CONFUSABLE = 0.35
EDGE_INDEL = 0.6
CLIPPED_PREFIX = 0.5
PUNCT_INDEL = 0.15
MARGIN = 0.3
_INF = 99.0


FREE, STRICT, PREFIX = "free", "strict", "prefix"


def _sub(a: str, b: str, mode: str) -> float:
    """Compute single-character substitution cost from OCR glyph `a` to lexicon glyph `b`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `a` (`str`) source OCR character; `b` (`str`) target lexicon character; `mode` (`str`: `FREE`, `STRICT`, or `PREFIX`).
    Outputs: `float` cost (`0.0` exact match, `SUB_CONFUSABLE` for allowed confusable pair, `1.0` generic substitution in `FREE` mode, or `_INF` when disallowed; `STRICT` permits only digit<->letter and `I`/`L`/`J` confusions).
    """
    if a == b:
        return 0.0
    if mode == PREFIX:
        return _INF
    if (a, b) in _CONF_PAIRS:
        # A token that already reads as a valid part only takes digit<->letter fixes (plus I/L/J),
        # so one valid part is never swapped for another ('2SC1624' must not become '2SD1624').
        if mode == STRICT and a.isdigit() == b.isdigit() and not (a in "ILJ" and b in "ILJ"):
            return _INF
        return SUB_CONFUSABLE
    return 1.0 if mode == FREE else _INF


def ocr_edit_distance(src: str, dst: str, cap: float = 9.0, mode: str = FREE) -> float:
    """Compute OCR-weighted edit distance turning raw OCR `src` into lexicon entry `dst`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `src` (`str`) uppercase OCR candidate; `dst` (`str`) canonical lexicon part number; `cap` (`float`, default `9.0`) early-abort row minimum; `mode` (`str`, default `FREE`: `FREE`, `STRICT`, or `PREFIX`).
    Outputs: `float` minimum weighted edit distance (or the first row minimum exceeding `cap`); missing glyphs may only be restored as a clipped leading run (non-`STRICT`), extra glyphs may be dropped at edges/trailing noise, and punctuation indels are cheap everywhere.
    """
    n, m = len(src), len(dst)
    other = 1.0 if mode == FREE else _INF

    def ins(j: int) -> float:  # dst[j] missing from src (not at the start)
        """Return insertion cost for missing non-leading lexicon glyph `dst[j]`.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
        Inputs: `j` (`int`) 0-based index into outer target string `dst`.
        Outputs: `float` cost (`PUNCT_INDEL` if `dst[j]` is in `_PUNCT`, else `_INF`).
        """
        return PUNCT_INDEL if dst[j] in _PUNCT else _INF

    def dele(i: int) -> float:  # src[i] is extra
        """Return deletion cost for extra OCR glyph `src[i]` under the outer `mode`.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
        Inputs: `i` (`int`) 0-based index into outer source string `src`.
        Outputs: `float` cost (`PUNCT_INDEL` for punctuation, `EDGE_INDEL` for trailing `_TRAIL_NOISE`—restricted to `'1'`/`'I'` in `STRICT` mode—or leading char in `FREE` mode, else `1.0` in `FREE` or `_INF`).
        """
        c = src[i]
        if c in _PUNCT:
            return PUNCT_INDEL
        if i == n - 1 and c in _TRAIL_NOISE:
            # In STRICT mode (already matches a part family, e.g. 'HA12010'), only strip a stray
            # trailing '1'/'I' line-graze artifact ('TA7136P1' -> 'TA7136P', '2SD7341' -> '2SD734').
            if mode == STRICT and c not in ("1", "I"):
                return _INF
            return EDGE_INDEL
        return EDGE_INDEL if (i == 0 and mode == FREE) else other

    prefix_cost = _INF if mode == STRICT else CLIPPED_PREFIX
    prev = [0.0] * (m + 1)
    for j in range(1, m + 1):  # clipped leading run: every missing prefix glyph is edge-priced
        prev[j] = prev[j - 1] + (PUNCT_INDEL if dst[j - 1] in _PUNCT else prefix_cost)
    for i in range(1, n + 1):
        cur = [prev[0] + dele(i - 1)] + [0.0] * m
        row_min = cur[0]
        for j in range(1, m + 1):
            v = min(prev[j - 1] + _sub(src[i - 1], dst[j - 1], mode), prev[j] + dele(i - 1), cur[j - 1] + ins(j - 1))
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > cap:
            return row_min
        prev = cur
    return prev[m]


def max_cost(n_alnum: int) -> float:
    """Return length-dependent edit-cost acceptance ceiling for a lexicon part number.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `n_alnum` (`int`) alphanumeric character count of the candidate lexicon entry.
    Outputs: `float` maximum accepted edit distance (`0.6` for `<=4`, `0.75` for `5`, `1.1` for `6`, `1.25` for `>=7`).
    """
    if n_alnum <= 4:
        return 0.6
    if n_alnum == 5:
        return 0.75
    if n_alnum == 6:
        return 1.1
    return 1.25


def _alnum_len(s: str) -> int:
    """Count alphanumeric characters in part-number string `s`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `s` (`str`) part-number string (may contain punctuation such as hyphens).
    Outputs: `int` count of characters in `s` satisfying `ch.isalnum()`.
    """
    return sum(ch.isalnum() for ch in s)


def _compatible(best: str, other: str, d_best: float, d_other: float) -> bool:
    """Check whether close runner-up `other` is compatible with `best` rather than ambiguous.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `best` (`str`) top lexicon match; `other` (`str`) runner-up within `MARGIN`; `d_best` (`float`) distance to `best`; `d_other` (`float`) distance to `other`.
    Outputs: `bool` `True` if both share the same `_KNOWN_PART_HINTS` component kind and either one hyphen-stripped string prefixes the other (grade/package variant) or `d_other == d_best` (tie resolved by lexicon order).
    """
    if _KNOWN_PART_HINTS.get(best) != _KNOWN_PART_HINTS.get(other):
        return False
    a, b = best.replace("-", ""), other.replace("-", "")
    short, long_ = sorted((a, b), key=len)
    return long_.startswith(short) or d_other == d_best


_ORDER: Dict[str, int] = {p: i for i, p in enumerate(_KNOWN_PART_HINTS)}
_BY_LEN: Dict[int, List[str]] = {}
for _p in _KNOWN_PART_HINTS:
    _BY_LEN.setdefault(len(_p), []).append(_p)


def _build_confusable_class_map() -> Dict[str, str]:
    """Merge overlapping `_CONFUSABLE_GROUPS` into union-find equivalence classes for prefiltering.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher, module initialization).
    Inputs: None (reads module constant `_CONFUSABLE_GROUPS`).
    Outputs: `Dict[str, str]` mapping each confusable glyph character to its canonical class root.
    """
    parent: Dict[str, str] = {}

    def _find(ch: str) -> str:
        """Follow union-find parent pointers to locate the class root of glyph `ch`.

        Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher, module initialization).
        Inputs: `ch` (`str`) single glyph character.
        Outputs: `str` canonical root character in the outer `parent` dict.
        """
        while parent.get(ch, ch) != ch:
            ch = parent[ch]
        return ch

    for grp in _CONFUSABLE_GROUPS:
        root = _find(grp[0])
        for ch in grp[1:]:
            parent[_find(ch)] = root
    return {ch: _find(ch) for grp in _CONFUSABLE_GROUPS for ch in grp}


_CONF_CLASS: Dict[str, str] = _build_confusable_class_map()
_PART_PREFILTER: Dict[str, Tuple[Tuple[str, ...], int]] = {}
for _p in _KNOWN_PART_HINTS:
    _np_cls = tuple(_CONF_CLASS.get(c, c) for c in _p if c not in _PUNCT)
    _PART_PREFILTER[_p] = (_np_cls, len(_np_cls))


@lru_cache(maxsize=8192)
def fuzzy_known_part_scored(cand: str, mode: str = FREE) -> Tuple[Optional[str], float]:
    """Find the unique closest known part in `_KNOWN_PART_HINTS` within cost and margin bounds.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `cand` (`str`) uppercase OCR part-number candidate; `mode` (`str`, default `FREE`: `FREE`, `STRICT`, or `PREFIX`).
    Outputs: `Tuple[Optional[str], float]` `(best_part, best_cost)` when an unambiguous match within `max_cost(_alnum_len(best))` and `MARGIN` exists, else `(None, best_cost)` or `(None, _INF)`; memoized via `@lru_cache(maxsize=8192)`.
    """
    if cand in _KNOWN_PART_HINTS:
        return cand, 0.0
    n = len(cand)
    cand_np = tuple(_CONF_CLASS.get(c, c) for c in cand if c not in _PUNCT)
    cand_set = frozenset(cand_np)
    cand_npl = len(cand_np)
    scored: List[Tuple[float, str]] = []
    for ln in range(max(3, n - 3), n + 4):
        for p in _BY_LEN.get(ln, ()):
            if mode == PREFIX and not p.startswith("1S"):
                continue  # short bare numbers only recover clipped '1S' JIS diode prefixes ('2473' -> '1S2473')
            p_cls, p_npl = _PART_PREFILTER[p]
            if mode == STRICT:
                if not (cand_npl == p_npl or (cand_npl == p_npl + 1 and cand[-1] in ("1", "I"))):
                    continue
                if cand_np and p_cls and cand_np[0] != p_cls[0]:
                    continue
            elif mode == PREFIX:
                if cand_npl > p_npl + 1:
                    continue
            elif p_npl > 3:
                miss = 0
                for ch in p_cls[3:]:
                    if ch not in cand_set:
                        miss += 1
                        if miss >= 2:
                            break
                if miss >= 2:
                    continue
            d = ocr_edit_distance(cand, p, cap=1.6, mode=mode)
            if d <= 1.6:
                scored.append((d, p))
    if not scored:
        return None, _INF
    scored.sort(key=lambda t: (t[0], _ORDER[t[1]]))
    best_d, best = scored[0]
    if best_d > max_cost(_alnum_len(best)):
        return None, best_d
    for d, p in scored[1:]:
        if d >= best_d + MARGIN:
            break
        if not _compatible(best, p, best_d, d):
            return None, best_d  # ambiguous (e.g. 'A1201' -> HA1201 / LA1201)
    return best, best_d


def fuzzy_known_part(cand: str, mode: str = FREE) -> Optional[str]:
    """Return the unique fuzzy-matched canonical part number for `cand`, or `None`.

    Stage: Stage 2 & Stage 7 (OCR Token Repair — Fuzzy Vintage Part-Number Matcher).
    Inputs: `cand` (`str`) uppercase OCR part-number candidate; `mode` (`str`, default `FREE`: `FREE`, `STRICT`, or `PREFIX`).
    Outputs: `Optional[str]` matched canonical lexicon entry from `_KNOWN_PART_HINTS`, or `None` if unmatched/ambiguous.
    """
    return fuzzy_known_part_scored(cand, mode)[0]
