"""Generic HSV/chroma non-neutral-ink detection for color-annotated schematics.

Separates ANY colored annotation, shading, or highlighter ink (red, pink, blue,
green, orange, yellow, cyan, magenta) from neutral black/gray schematic ink and
white/slightly-aged paper using hue-agnostic HSV chroma, saturation, and value
thresholds.

Provides three sensitivity levels (`"strict"`, `"default"`, `"loose"`) via
`non_neutral_ink_mask(...)` and preserves backwards-compatible preset name
mapping in `chromatic_mask(bgr, preset=...)` for existing callers.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .scale import param

# Sensitivity -> (min_chroma, min_saturation, min_value)
#   chroma     = max(R, G, B) - min(R, G, B)    in [0, 255]
#   saturation = chroma / max(1, max(R, G, B))  in [0.0, 1.0]
#   value      = max(R, G, B)                   in [0, 255]
SENSITIVITY_LEVELS: Dict[str, Tuple[int, float, int]] = {
    "loose": (26, 0.14, 95),
    "default": (34, 0.18, 100),
    "strict": (42, 0.22, 105),
}

# Backwards-compatible mapping from legacy red/pink preset names to generic
# non-neutral-ink sensitivity levels (keeps existing call sites untouched).
PRESET_TO_SENSITIVITY: Dict[str, str] = {
    "highlight_loose": "loose",
    "pale_highlighter": "loose",
    "ic_red_pink": "default",
    "red_ink_text": "default",
    "dot_chromatic": "strict",
    "red_ink_dc_voltage": "strict",
}

# Retained alias for callers/tests inspecting supported preset names.
PRESETS: Dict[str, str] = PRESET_TO_SENSITIVITY


def non_neutral_ink_mask(
    bgr: np.ndarray,
    sensitivity: str = "default",
    *,
    gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Boolean mask of non-neutral (colored) pixels across ANY hue.

    Accepts any BGR array of shape `(..., 3)` (full 2D images, patches, or
    `(N, 3)` foreground pixel lists) and returns a boolean mask of shape
    `bgr.shape[:-1]`.

    Neutral black ink, gray anti-aliased strokes, white paper, and mild
    warm/sepia scan tinting are excluded; red, pink, blue, green, orange,
    cyan, yellow, and purple highlights or annotations are detected.
    """
    if sensitivity not in SENSITIVITY_LEVELS:
        raise KeyError(
            f"unknown sensitivity {sensitivity!r}; expected one of {tuple(SENSITIVITY_LEVELS)}"
        )
    if bgr.size == 0:
        return np.zeros(bgr.shape[:-1], dtype=np.bool_)

    min_chroma, min_sat, min_val = SENSITIVITY_LEVELS[sensitivity]

    b = bgr[..., 0].astype(np.int16)
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)

    v = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = v - mn

    # HSV saturation S = chroma / max(1, V) >= min_sat expressed without division
    # in int32 for speed and exactness on arbitrary (..., 3) shapes.
    sat_scale = 1000
    min_sat_scaled = int(round(min_sat * sat_scale))
    mask = (
        (chroma >= min_chroma)
        & (v >= min_val)
        & (chroma.astype(np.int32) * sat_scale >= min_sat_scaled * v.astype(np.int32))
    )

    if gray is not None and gray.shape == mask.shape:
        # Optional luminance floor (e.g. dot-vs-crossing ink): never strip very dark ink.
        mask = mask & (gray > 62)

    return mask


def chromatic_mask(
    bgr: np.ndarray,
    preset: str = "default",
    *,
    gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Boolean mask of chromatic (non-neutral) pixels.

    Accepts either a generic sensitivity level (`"strict"`, `"default"`, `"loose"`)
    or any legacy preset name (`"highlight_loose"`, `"ic_red_pink"`, `"dot_chromatic"`,
    `"red_ink_text"`, `"red_ink_dc_voltage"`, `"pale_highlighter"`).
    """
    if preset in SENSITIVITY_LEVELS:
        sens = preset
    elif preset in PRESET_TO_SENSITIVITY:
        sens = PRESET_TO_SENSITIVITY[preset]
    else:
        raise KeyError(f"unknown chromatic preset {preset!r}")
    return non_neutral_ink_mask(bgr, sensitivity=sens, gray=gray)


def dark_ink_mask(bgr: np.ndarray) -> np.ndarray:
    """Genuinely dark (near-black) ink: R, G and B all `< color_dark_ink_max`."""
    t = param("color_dark_ink_max")
    return (
        (bgr[..., 2].astype(np.int16) < t)
        & (bgr[..., 1].astype(np.int16) < t)
        & (bgr[..., 0].astype(np.int16) < t)
    )


def extract_clean_black_ink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray] = None,
    *,
    sensitivity: str = "loose",
) -> np.ndarray:
    """Return a clean `{0, 1}` uint8 neutral-ink mask.

    When a color `bgr` image matching `binary.shape[:2]` is supplied, strips
    non-neutral highlight/annotation ink of ANY hue while re-admitting genuinely
    dark black strokes (`dark_ink_mask`) inside highlighted regions.
    """
    mask = (binary > 0).astype(np.uint8)
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != binary.shape[:2]:
        return mask
    is_colored = non_neutral_ink_mask(bgr, sensitivity=sensitivity)
    if np.any(is_colored):
        mask = mask.copy()
        mask[is_colored] = 0
        mask[dark_ink_mask(bgr)] = 1
    return mask


__all__ = [
    "PRESETS",
    "PRESET_TO_SENSITIVITY",
    "SENSITIVITY_LEVELS",
    "chromatic_mask",
    "dark_ink_mask",
    "extract_clean_black_ink",
    "non_neutral_ink_mask",
]
