"""Shared OCR constants, regex patterns, token-extra accessors, and spatial geometry helpers.

Stage: Stage 2 & Stage 7 (Shared OCR Schemas, Normalization Tables, RefDes/Family Rules &
Token-to-Element Distance Metrics; also used in Stage 3 component reconciliation).
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, Optional, Sequence, Set, Tuple

import numpy as np

from ..common.part_registry import (
    E24_BARE_RES_VALS as _E24_BARE_RES_VALS,
    E24_RES_INT_VALS as _E24_RES_INT_VALS,
    E24_TWO_DIGIT as _E24_BASE_MANTISSAS,
    KNOWN_PART_HINTS as _KNOWN_PART_HINTS,
    PART_FAMILY_RULES as _PART_FAMILY_RULES,
    REFDES_PREFIX_TO_TYPE as _REFDES_PREFIX_TO_HINT,
)
from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken

_OCR_NORMALIZATIONS_JSON = Path(__file__).with_name("ocr_normalizations.json")


@lru_cache(maxsize=1)
def _load_ocr_normalizations() -> Dict[str, Any]:
    """Load declarative OCR normalization and cross-family compatibility tables once.

    Stage: Stage 2 & Stage 7 (Shared OCR Configuration Loading).
    Inputs: None (reads `backend/ocr/ocr_normalizations.json`, memoized via `lru_cache`).
    Outputs: Parsed `Dict[str, Any]` containing normalization and compatibility lookup tables.
    """
    return json.loads(_OCR_NORMALIZATIONS_JSON.read_text(encoding="utf-8"))


_RE_REFDES = re.compile(
    r"^(XTAL|ANT|FET|VR|RV|VC|TC|TR|ZD|CR|IC|CF|R|C|L|T|D|Q|J|M|U|V|B|I|X|Y|Z|F)(\d{1,3}[A-Za-z]?)$",
    re.IGNORECASE,
)

# Canonical RefDes prefix sets & regexes derived from part_registry (single source of truth)
_NON_COMPONENT_TWO_LETTER_PREFS: FrozenSet[str] = frozenset({"CF", "SW", "TP"})
REFDES_TWO_LETTER_PREFIXES: FrozenSet[str] = frozenset(
    p for p in _REFDES_PREFIX_TO_HINT if len(p) == 2 and p not in _NON_COMPONENT_TWO_LETTER_PREFS
)
_VALID_SINGLE_REFDES_TYPES: FrozenSet[str] = frozenset(
    {"res", "cap", "npn", "ind", "diode", "transformer", "opamp", "njf"}
)
_TWO_LETTER_ALT: str = "|".join(
    [p for p in ("FET",) if p in _REFDES_PREFIX_TO_HINT]
    + [p for p in _REFDES_PREFIX_TO_HINT if p in REFDES_TWO_LETTER_PREFIXES]
)
_VALID_SINGLE_PREFS: str = "".join(
    p for p, t in _REFDES_PREFIX_TO_HINT.items() if len(p) == 1 and t in _VALID_SINGLE_REFDES_TYPES
)
_CLEAN_EXTRA_PREFS: str = "".join(p for p in ("X", "Z", "S") if p in _REFDES_PREFIX_TO_HINT)

RE_VALID_REFDES: re.Pattern[str] = re.compile(
    rf"^({_TWO_LETTER_ALT}|[{_VALID_SINGLE_PREFS}])([1-9]\d{{0,2}})([A-DLR])?$"
)
RE_CLEAN_REFDES: re.Pattern[str] = re.compile(
    rf"^(?:{_TWO_LETTER_ALT}|[{_VALID_SINGLE_PREFS}{_CLEAN_EXTRA_PREFS}])[1-9]\d{{0,3}}[A-DLR]?$",
    re.IGNORECASE,
)
_RE_SPACE_DECIMAL_SI: re.Pattern[str] = re.compile(r"^([1-9])\s+([0-9])([KkMmUuPpNn])$")


def _build_part_family_prefix_pattern() -> str:
    """Build a regex alternation of non-RefDes vintage part-family stems from `part_registry`.

    Stage: Stage 2 & Stage 7 (Shared Part-Number Pattern Compilation).
    Inputs: None (reads module-level `_KNOWN_PART_HINTS`, `_PART_FAMILY_RULES`, and `_REFDES_PREFIX_TO_HINT`).
    Outputs: Regex alternation `str` matching known part prefixes plus `3SK\\d{2,}`, longest prefix first.
    """
    pref_min_digs: Dict[str, int] = {}
    for key in _KNOWN_PART_HINTS:
        m = re.match(r"^([0-9]*[A-Z]{1,4})-?(\d+)", key)
        if not m:
            continue
        pref, digs = m.group(1), m.group(2)
        if len(pref) == 1 or pref in _REFDES_PREFIX_TO_HINT:
            continue
        min_d = max(2, len(digs)) if (len(pref) == 2 and pref.isalpha()) else len(digs)
        pref_min_digs[pref] = min(pref_min_digs.get(pref, 99), min_d)
    for pat, _ in _PART_FAMILY_RULES:
        m_rule = re.match(r"^\^([0-9]*[A-Z]{2,4})-?\\d\{(\d+)", pat.pattern)
        if m_rule:
            pref, dmin = m_rule.group(1), int(m_rule.group(2))
            if pref not in _REFDES_PREFIX_TO_HINT:
                pref_min_digs[pref] = min(pref_min_digs.get(pref, 99), dmin)
        m_jis = re.match(r"^\^2\[S5\](?:\[([A-Z]+)\]|([A-Z]))\\d\{(\d+)", pat.pattern)
        if m_jis:
            chars = m_jis.group(1) or m_jis.group(2)
            dmin = int(m_jis.group(3))
            for ch in chars:
                pref_min_digs[f"2S{ch}"] = min(pref_min_digs.get(f"2S{ch}", 99), dmin)
    alts = [
        rf"{re.escape(pref)}-?\d{{{pref_min_digs[pref]},}}"
        for pref in sorted(pref_min_digs, key=lambda p: (-len(p), p))
    ]
    alts.append(r"3SK\d{2,}")
    return "|".join(alts)


PART_FAMILY_PREFIX_PATTERN: str = _build_part_family_prefix_pattern()


_RE_ANT_BARE = re.compile(r"^(?:(?:FM|AM|RF)\s*)?(ANT(?:ENNA)?\.?)$", re.IGNORECASE)


# Net / power rail / signal port regex
_RE_NET_LABEL = re.compile(
    r"^(?:GND|GNO|GMD|GMO|0V|OV|AGND|DGND|PGND|EARTH|COM|VCC|VDD|VEE|VSS|"
    r"B\+|\+B|\+VE|-VE|\+V|-V|[+-]\d{1,3}(?:\.\d+)?V|"
    r"VIN|VOUT|IN|OUT|INPUT|OUTPUT|SIG|SIGN?AL|AF\s*OUT|RF\s*IN)$",
    re.IGNORECASE,
)


# Common prose words found in schematic title banners / footnotes (not component tokens)
_PROSE_STOPWORDS: Set[str] = {
    "the", "and", "also", "can", "see", "text", "circuit", "details", "improves",
    "material", "wire", "turns", "tolerance", "unless", "noted", "otherwise",
    "schematic", "diagram", "model", "channel", "switch", "bright", "super",
    "positive", "negative", "output", "input", "set", "use", "core", "fast",
    "ultra", "utra", "speakers", "monitor", "tape", "function", "phono",
    "stereo", "mono", "resistors", "capacitors", "voltage", "selector", "to",
}


# Standard electrolytic working voltages for "47/16", "47/6", "10/25" notation
_CAP_VOLT_RATINGS: Set[str] = {
    "6", "6.3", "10", "16", "25", "35", "50", "63", "80", "100", "160", "200", "250", "350", "400", "450"
}


# Common electrolytic voltage ratings that collide with bare resistor integers when split from '/V' or 'uF'
_ELECTROLYTIC_VOLT_GUARD_INTS: Set[int] = {16, 25, 35, 50, 63}


# ---------------------------------------------------------------------------
# Text Repair, Part Number Recognition, Value Normalization, Legend Parsing
# ---------------------------------------------------------------------------

def _has_ascii_alnum(s: str) -> bool:
    """Return True if a string contains at least one ASCII letter or digit.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Text Sanity Check).
    Inputs: `s` (`str`, raw or cleaned OCR text).
    Outputs: `bool` indicating presence of an ASCII `[0-9A-Za-z]` character.
    """
    return any(("0" <= c <= "9") or ("A" <= c <= "Z") or ("a" <= c <= "z") for c in (s or ""))


def _strip_edge_noise(s: str) -> str:
    """Normalize mu/ohm symbols and trim stray leading/trailing punctuation artifacts.

    Stage: Stage 2 & Stage 7 (OCR Token Text Normalization).
    Inputs: `s` (`str`, raw OCR string).
    Outputs: Cleaned `str` with `μ`/`µ` -> `u`, `Ω` -> `Ω`, and outer noise stripped while preserving `+`, `-`, `.`, `Ω`, `/`.
    """
    t = s.strip().replace("μ", "u").replace("µ", "u").replace("Ω", "Ω")
    t = re.sub(r"^[^A-Za-z0-9+\-.]+|[^A-Za-z0-9+\-.Ω/]+$", "", t)
    return t


def _canonicalize_refdes(pref: str, num: str) -> Tuple[str, Optional[str], str]:
    """Canonicalize a schematic reference designator prefix and infer its component hint.

    Stage: Stage 2 & Stage 7 (OCR Token Classification & RefDes Normalization).
    Inputs: `pref` (`str`, RefDes letter prefix), `num` (`str`, numeric/section suffix).
    Outputs: `(canonical_refdes, orig_refdes_if_changed, comp_hint)` mapping `TR*` -> `Q*`, `CR*` -> `D*`, and preserving other prefixes.
    """
    p_up = pref.upper()
    n_up = num.upper()
    orig = f"{p_up}{n_up}"
    hint = _REFDES_PREFIX_TO_HINT.get(p_up, "res")
    if p_up == "TR":
        return f"Q{n_up}", orig, hint
    if p_up == "CR":
        return f"D{n_up}", orig, hint
    return orig, None, hint


_STD_CAP_P_VALS: Set[int] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 24, 27, 30, 33, 39, 47, 50, 56, 68, 82,
    100, 120, 150, 180, 220, 270, 330, 390, 470, 560, 680, 820,
    1000, 1200, 1500, 2200, 3300, 4700, 5600, 6800, 8200, 9100,
}


def _is_coil_loop_gibberish(raw_txt: str) -> bool:
    """Detect looped-helix coil OCR hallucinations that must be neither emitted nor erased.

    Stage: Stage 2 (Offline OCR & Text Removal — Coil-Artifact Rejection Guard).
    Inputs: `raw_txt` (`str`, raw recognized text from a candidate box).
    Outputs: `True` for zero/eight/loop strings (`00`, `0000`, `88888`, `1000000`, `0Q`) without `.` or `/`; `False` otherwise.
    """
    s = raw_txt.strip()
    if not s or "." in s or "/" in s:
        return False
    compact = re.sub(r"[^A-Za-z0-9]", "", s)
    if len(compact) < 2:
        return False
    return bool(re.fullmatch(r"(?:0[0Oo8Qq1Il]+|[0Oo8Qq]{2,}|[1Il][0Oo8Qq]{4,})", compact))


_RE_NUM_OR_VOLT_LIKE = re.compile(
    r"^[(\[]?[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:m?[Vv])?[)\]]?$"
)


def _get_token_extra(tok: AnnotatedTextToken) -> Dict[str, Any]:
    """Safely read the optional semantic metadata dictionary attached to a token.

    Stage: Stage 2 & Stage 7 (Shared Token Metadata Accessor).
    Inputs: `tok` (`AnnotatedTextToken`).
    Outputs: Existing `tok.extra` `Dict[str, Any]` if present and dict-typed, else an empty dict `{}`.
    """
    ext = getattr(tok, "extra", None)
    return ext if isinstance(ext, dict) else {}


def _set_token_extra(
    tok: AnnotatedTextToken,
    extra: Optional[Dict[str, Any]],
) -> AnnotatedTextToken:
    """Attach or merge optional semantic metadata onto an `AnnotatedTextToken` in place.

    Stage: Stage 2 & Stage 7 (Shared Token Metadata Mutator).
    Inputs: `tok` (`AnnotatedTextToken`), `extra` (`Optional[Dict[str, Any]]` key-value pairs to merge).
    Outputs: The mutated `tok` instance with `tok.extra` initialized and updated in place.
    """
    if extra:
        cur = getattr(tok, "extra", None)
        if isinstance(cur, dict):
            cur.update(extra)
        else:
            setattr(tok, "extra", dict(extra))
    elif not hasattr(tok, "extra"):
        setattr(tok, "extra", {})
    return tok


def _is_numeric_or_voltage_like(raw_str: str) -> bool:
    """Check whether a string matches a numeric or DC bias voltage callout pattern.

    Stage: Stage 2 & Stage 7 (Chromatic Voltage Filtering & Value Classification).
    Inputs: `raw_str` (`str`, raw OCR string).
    Outputs: `True` if trimmed text matches `_RE_NUM_OR_VOLT_LIKE` (e.g., `41.2`, `-2.9`, `(30V)`, `0V`), else `False`.
    """
    s = re.sub(r"^[,:;\s]+|[,:;\s]+$", "", (raw_str or "").strip())
    if not s:
        return False
    return bool(_RE_NUM_OR_VOLT_LIKE.fullmatch(s))


# ---------------------------------------------------------------------------
# High-Recall OCR Detection, Electronics-OCR Rescue & CC Residual Proposals
# ---------------------------------------------------------------------------

_VALID_SINGLE_SCHEMATIC_LETTERS: Set[str] = {
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "T", "P", "N", "X", "Y", "M", "H", "V",
}


_STRICT_SINGLE_SCHEMATIC_LETTERS: Set[str] = {"I", "O"}


_RE_SHORT_NUM_OR_VOLT = re.compile(
    r"^(?:[+-]?\d{1,3}(?:\.\d+)?V?|\d{1,2}|[+-][BV]|T\.?P\.?\d*|IN|OUT|GND|AM|FM|IF|RF|AF|NC)$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Public API 2: Component-Type-Compatible Weighted Global Annotation
# ---------------------------------------------------------------------------

_TRANSISTOR_TYPES: Set[str] = {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"}


_RES_TYPES: Set[str] = {"res", "varres"}


_CAP_TYPES: Set[str] = {"cap", "polcap", "varcap"}


_DIODE_TYPES: Set[str] = {"diode", "zener"}


_OPAMP_TYPES: Set[str] = {"opamp", "opamp2"}


_MAG_TYPES: Set[str] = {"ind", "transformer"}


_SOURCE_TYPES: Set[str] = {"voltage", "current"}


def _family_of(comp_type: Optional[str]) -> Optional[str]:
    """Map a granular component type name to its coarse semantic compatibility family.

    Stage: Stage 7 (Semantic Labeling — Component Family Compatibility).
    Inputs: `comp_type` (`Optional[str]`, e.g. `res`, `polcap`, `npn`, `zener`, `opamp2`).
    Outputs: Canonical family key (`res`, `cap`, `transistor`, `diode`, `opamp`, `ic`, `mag`, `crystal`, `antenna`, `source`, `gnd`, `ext_port`) or `None`.
    """
    if not comp_type:
        return None
    if comp_type in _RES_TYPES:
        return "res"
    if comp_type in _CAP_TYPES:
        return "cap"
    if comp_type in _TRANSISTOR_TYPES:
        return "transistor"
    if comp_type in _DIODE_TYPES:
        return "diode"
    if comp_type in _OPAMP_TYPES:
        return "opamp"
    if comp_type == "ic":
        return "ic"
    if comp_type in _MAG_TYPES:
        return "mag"
    if comp_type == "crystal":
        return "crystal"
    if comp_type == "antenna":
        return "antenna"
    if comp_type in _SOURCE_TYPES:
        return "source"
    if comp_type in ("gnd", "ext_port"):
        return comp_type
    return None


def _hints_same_family(h1: Optional[str], h2: Optional[str]) -> bool:
    """Test whether two optional component-type hints belong to compatible families.

    Stage: Stage 7 (Semantic Labeling — Component Hint Compatibility).
    Inputs: `h1`, `h2` (`Optional[str]`, component type names or hints).
    Outputs: `True` if either resolves to `None`, both share a family, or they form an `{opamp, ic}` pair; else `False`.
    """
    f1, f2 = _family_of(h1), _family_of(h2)
    if f1 is None or f2 is None:
        return True
    if f1 == f2:
        return True
    if {f1, f2} == {"opamp", "ic"}:
        return True
    return False


_SUBOHM_RKM_VALS: FrozenSet[int] = _E24_BASE_MANTISSAS | {25, 50}


_RE_RES_REFDES_NUM = re.compile(r"^(?:VR|RV|R)([1-9]\d{0,2})[A-Za-z]?$", re.IGNORECASE)


def _extract_res_refdes_num(ref_str: Optional[str]) -> Optional[int]:
    """Parse the numeric index from a resistor reference designator (`R*`, `VR*`, `RV*`).

    Stage: Stage 7 (Semantic Labeling — Resistor Series Numbering Analysis).
    Inputs: `ref_str` (`Optional[str]`, RefDes text such as `R104` or `VR2A`).
    Outputs: Parsed positive `int` index (`1..999`) if matched, else `None`.
    """
    if not ref_str:
        return None
    m = _RE_RES_REFDES_NUM.fullmatch(ref_str.strip())
    return int(m.group(1)) if m else None


def _extract_clipped_refdes_candidate_int(tok: AnnotatedTextToken) -> Optional[int]:
    """Extract a candidate 2-to-3-digit integer for clipped-RefDes rescue from a bare-number token.

    Stage: Stage 7 (Semantic Labeling — Clipped-RefDes Candidate Extraction).
    Inputs: `tok` (`AnnotatedTextToken` with role `'other'` or un-hinted `'value'`).
    Outputs: Candidate `int` in `10..999` if eligible (excluding DC voltage notes, cap ratings, and E24 bare resistor values for `'other'`), else `None`.
    """
    ext = _get_token_extra(tok)
    if ext.get("dc_voltage_note") or ext.get("is_red_ink") or ext.get("cap_voltage_rating_fragment"):
        return None
    if tok.role == "other":
        if ext.get("clipped_refdes_candidate") and isinstance(ext.get("bare_int"), int):
            iv = int(ext["bare_int"])
            return iv if 10 <= iv <= 999 else None
        # Fallback for manually constructed AnnotatedTextToken('707', '707', ..., role='other')
        txt = (tok.text or "").strip()
        raw = (tok.raw_text or txt).strip()
        if re.fullmatch(r"[1-9]\d{1,2}", txt) and re.fullmatch(r"[1-9]\d{1,2}", raw):
            iv = int(txt)
            if 10 <= iv <= 999 and iv not in _E24_BARE_RES_VALS:
                return iv
    elif tok.role == "value" and tok.comp_hint is None:
        txt = (tok.text or "").strip()
        raw = (tok.raw_text or txt).strip()
        if re.fullmatch(r"[1-9]\d{1,2}", txt) and not raw.startswith(("/", "+", ".")):
            iv = int(txt)
            if 10 <= iv <= 999:
                return iv
    return None


def _tokens_bbox_overlap_ratio(t1: AnnotatedTextToken, t2: AnnotatedTextToken) -> float:
    """Compute intersection-over-minimum-area overlap between two OCR token bounding boxes.

    Stage: Stage 2 & Stage 7 (OCR Token Deduplication & Spatial Overlap Check).
    Inputs: `t1`, `t2` (`AnnotatedTextToken` instances with `(x, y, w, h)` bboxes in `work_px`).
    Outputs: `float` overlap ratio in `[0.0, 1.0]` normalized by `min(area1, area2)`.
    """
    x0, y0, w1, h1 = t1.bbox
    kx0, ky0, w2, h2 = t2.bbox
    iw = max(0, min(x0 + w1, kx0 + w2) - max(x0, kx0))
    ih = max(0, min(y0 + h1, ky0 + h2) - max(y0, ky0))
    inter = float(iw * ih)
    return inter / max(1.0, float(min(max(1, w1 * h1), max(1, w2 * h2))))


def _token_element_distance(
    tok: AnnotatedTextToken,
    el: Element,
) -> Tuple[float, float, bool]:
    """Compute edge distance, axis-weighted geometric distance, and containment between a token and element.

    Stage: Stage 3 & Stage 7 (Component-Anchored Reconciliation & Global Semantic Association).
    Inputs: `tok` (`AnnotatedTextToken` in `work_px`), `el` (`Element` with `(x, y, w, h)` bbox in `work_px`).
    Outputs: `(d_ce, geom_d, is_inside)` tuple where `geom_d` blends box gap, center-to-box, center-to-center, and cardinal off-axis penalty (0.55x when inside).
    """
    bx, by, bw, bh = el.bbox
    tx, ty, tw, th = tok.bbox

    # Box-to-box gap distance
    dx_b = max(bx - (tx + tw), 0.0, tx - (bx + bw))
    dy_b = max(by - (ty + th), 0.0, ty - (by + bh))
    d_box = math.hypot(dx_b, dy_b)

    # Token-center to element-bbox distance
    dx_c = max(bx - tok.cx, 0.0, tok.cx - (bx + bw))
    dy_c = max(by - tok.cy, 0.0, tok.cy - (by + bh))
    d_ce = math.hypot(dx_c, dy_c)

    d_centers = math.hypot(tok.cx - el.cx, tok.cy - el.cy)
    is_inside = (d_ce == 0.0)

    off_axis = 0.45 * min(dx_b, dy_b) + 0.35 * min(dx_c, dy_c)
    geom_d = 0.68 * d_box + 0.32 * d_ce + 0.08 * d_centers + off_axis
    if is_inside:
        geom_d *= 0.55

    return d_ce, geom_d, is_inside


def _median_element_span(elements: Sequence[Element]) -> float:
    """Estimate the typical component symbol span in pixels for scale-adaptive search radii.

    Stage: Stage 7 (Semantic Labeling — Scale-Adaptive Association Radius Estimation).
    Inputs: `elements` (`Sequence[Element]` with `(x, y, w, h)` bboxes in `work_px`).
    Outputs: Median `max(w, h)` `float` in pixels (preferring >=3 passives, else non-`gnd`, else all elements, defaulting to `50.0`).
    """
    passive_spans = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type in ("res", "varres", "cap", "polcap", "varcap", "diode", "zener")
        and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if len(passive_spans) >= 3:
        return float(np.median(passive_spans))
    non_gnd = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type != "gnd" and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if non_gnd:
        return float(np.median(non_gnd))
    all_spans = [float(max(el.bbox[2], el.bbox[3])) for el in elements if max(el.bbox[2], el.bbox[3]) > 0]
    return float(np.median(all_spans)) if all_spans else 50.0
