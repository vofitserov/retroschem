"""Shared red/pink chromatic (highlighter / red-ink) colour masks.

Before this module the same idea was re-implemented at 8 call sites with 6
different threshold sets. Every call site now uses a named preset that reproduces
its exact former expression (operators and thresholds), so masks are
bit-identical. Thresholds are exposed as `ScaleParams` in group "color"
(never scaled) so a tuner can move or merge them.

A preset is an OR of clauses; a clause is an AND of terms `(feature, op, param)`.
Features (computed in int16 from a BGR array, any leading shape `(..., 3)`):

    "r-g", "r-b", "r-maxgb" (= R - max(G, B)), "r", "g", "b", "gray"

`"gray"` needs the caller's grayscale image (or is derived with cv2.cvtColor).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .scale import param

Term = Tuple[str, str, str]  # (feature, op, param name)
Clause = List[Term]

PRESETS: Dict[str, List[Clause]] = {
    # diode_verifier._clean_ink_mask + vertical_ocr red/pink highlighter strip:
    #   (R-G >= 18 & R >= 95) | (R-B >= 22 & R >= 135 & G >= 85)
    "highlight_loose": [
        [("r-g", ">=", "color_hl_red_min_rg"), ("r", ">=", "color_hl_red_min_r")],
        [("r-b", ">=", "color_hl_pink_min_rb"), ("r", ">=", "color_hl_pink_min_r"), ("g", ">=", "color_hl_pink_min_g")],
    ],
    # ic_pin_extractor._strip_chromatic_red_pink: R-G >= 24 & R-B >= 20 & R >= 105
    "ic_red_pink": [
        [("r-g", ">=", "color_ic_min_rg"), ("r-b", ">=", "color_ic_min_rb"), ("r", ">=", "color_ic_min_r")],
    ],
    # graph_tracer._build_dot_ink_mask: R-B > 35 & R-G > 25 & gray > 62
    "dot_chromatic": [
        [("r-b", ">", "color_dot_min_rb"), ("r-g", ">", "color_dot_min_rg"), ("gray", ">", "color_dot_min_gray")],
    ],
    # text_remover._compute_local_red_ink_mask: R-max(G,B) >= 30 & R >= 100
    "red_ink_text": [
        [("r-maxgb", ">=", "color_txt_min_r_maxgb"), ("r", ">=", "color_txt_min_r")],
    ],
    # large_sheet.ic_stage._inner_pink_fraction: R-G >= 12
    "ic_pink_halftone": [
        [("r-g", ">=", "color_ic_halftone_min_rg")],
    ],
    # ocr.preprocess red-ink DC-voltage callout test: R-max(G,B) >= 35 & R >= 110
    "red_ink_dc_voltage": [
        [("r-maxgb", ">=", "color_dcv_min_r_maxgb"), ("r", ">=", "color_dcv_min_r")],
    ],
    # ocr.extract._cc_strip_pale_highlighter: R-B >= 24 & R >= 165 & G >= 115
    "pale_highlighter": [
        [("r-b", ">=", "color_pale_min_rb"), ("r", ">=", "color_pale_min_r"), ("g", ">=", "color_pale_min_g")],
    ],
}


def _feature(name: str, bgr: np.ndarray, cache: Dict[str, np.ndarray], gray: Optional[np.ndarray]) -> np.ndarray:
    hit = cache.get(name)
    if hit is not None:
        return hit
    if name in ("b", "g", "r"):
        out = bgr[..., {"b": 0, "g": 1, "r": 2}[name]].astype(np.int16)
    elif name == "r-g":
        out = _feature("r", bgr, cache, gray) - _feature("g", bgr, cache, gray)
    elif name == "r-b":
        out = _feature("r", bgr, cache, gray) - _feature("b", bgr, cache, gray)
    elif name == "r-maxgb":
        out = _feature("r", bgr, cache, gray) - np.maximum(_feature("g", bgr, cache, gray), _feature("b", bgr, cache, gray))
    elif name == "gray":
        if gray is not None and gray.shape[:2] == bgr.shape[:2]:
            out = gray
        else:
            import cv2

            out = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise KeyError(f"unknown colour feature {name!r}")
    cache[name] = out
    return out


def _cmp(a: np.ndarray, op: str, t: float) -> np.ndarray:
    if op == ">=":
        return a >= t
    if op == ">":
        return a > t
    if op == "<":
        return a < t
    if op == "<=":
        return a <= t
    raise KeyError(op)


def chromatic_mask(bgr: np.ndarray, preset: str, *, gray: Optional[np.ndarray] = None) -> np.ndarray:
    """Boolean mask of pixels matching the named red/pink preset (shape `bgr.shape[:-1]`)."""
    cache: Dict[str, np.ndarray] = {}
    result: Optional[np.ndarray] = None
    for clause in PRESETS[preset]:
        cm: Optional[np.ndarray] = None
        for feat, op, pname in clause:
            term = _cmp(_feature(feat, bgr, cache, gray), op, param(pname))
            cm = term if cm is None else (cm & term)
        assert cm is not None
        result = cm if result is None else (result | cm)
    assert result is not None
    return result


def dark_ink_mask(bgr: np.ndarray) -> np.ndarray:
    """Genuinely dark (near-black) ink: R, G and B all `< color_dark_ink_max` (re-admitted inside red bands)."""
    t = param("color_dark_ink_max")
    return (bgr[..., 2].astype(np.int16) < t) & (bgr[..., 1].astype(np.int16) < t) & (bgr[..., 0].astype(np.int16) < t)


__all__ = ["PRESETS", "chromatic_mask", "dark_ink_mask"]
