"""Generic HSV/chroma non-neutral-ink detection for color-annotated schematics.

Algorithm stage: Shared Common Infrastructure (HSV chromatic ink filtering).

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
    """Compute a hue-agnostic boolean mask of colored (non-neutral) pixels.

    Algorithm stage: Shared Common Infrastructure (HSV chromatic ink filtering).
    Inputs: `bgr` array of shape `(..., 3)`, `sensitivity` level (`"loose"`, `"default"`,
        or `"strict"`), and optional matching-shape `gray` luminance array (enforcing `gray > 62`).
    Outputs: Boolean `np.ndarray` of shape `bgr.shape[:-1]` marking chromatic pixels; raises
        `KeyError` for unknown sensitivity names.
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
    """Compute a chromatic pixel mask from a sensitivity level or legacy preset name.

    Algorithm stage: Shared Common Infrastructure (HSV chromatic ink filtering).
    Inputs: `bgr` array of shape `(..., 3)`, `preset` name in `SENSITIVITY_LEVELS` or
        `PRESET_TO_SENSITIVITY`, and optional matching-shape `gray` luminance array.
    Outputs: Boolean `np.ndarray` of shape `bgr.shape[:-1]` from `non_neutral_ink_mask`;
        raises `KeyError` if `preset` is unrecognized.
    """
    if preset in SENSITIVITY_LEVELS:
        sens = preset
    elif preset in PRESET_TO_SENSITIVITY:
        sens = PRESET_TO_SENSITIVITY[preset]
    else:
        raise KeyError(f"unknown chromatic preset {preset!r}")
    return non_neutral_ink_mask(bgr, sensitivity=sens, gray=gray)


def dark_ink_mask(bgr: np.ndarray) -> np.ndarray:
    """Identify genuinely dark near-black ink pixels across all BGR channels.

    Algorithm stage: Shared Common Infrastructure (HSV chromatic ink filtering).
    Inputs: `bgr` image or pixel array of shape `(..., 3)`.
    Outputs: Boolean `np.ndarray` of shape `bgr.shape[:-1]` where R, G, and B are all
        strictly less than `param("color_dark_ink_max")`.
    """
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
    """Strip colored highlight/annotation pixels from a binary mask while preserving dark ink.

    Algorithm stage: Shared Common Infrastructure (HSV chromatic ink filtering).
    Inputs: 2D `binary` foreground array, optional matching 3-channel `bgr` image, and
        chromatic `sensitivity` level (default `"loose"`).
    Outputs: Clean `{0, 1}` `np.uint8` mask with non-neutral colored ink zeroed out and
        genuinely dark strokes (`dark_ink_mask`) restored.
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
