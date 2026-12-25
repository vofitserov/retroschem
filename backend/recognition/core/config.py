"""Frozen pipeline configuration and verifier feature flags for recognition.

Stage: Core Shared Types/Frames (Pipeline Configuration).
Defines validated, immutable option dataclasses and environment-variable parsers
shared across Stages 0–8.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import logging
import os
from typing import Any, Dict, Mapping, Optional

from backend.models import CVOptions
from backend.vintage_library import GRID_SIZE

_log = logging.getLogger(__name__)

# Default orchestrator & tiling constants (matching cv_pipeline / layers / tiled_layered)
DEFAULT_LARGE_SHEET_MIN_PX: int = 2200
DEFAULT_GRID_OFFSET: int = 48
DEFAULT_GRID_STEP: int = GRID_SIZE
DEFAULT_REF_SYM_PX: float = 80.0
DEFAULT_TILE_MIN_PX: int = 1024
DEFAULT_TILE_MAX_PX: int = 1344
DEFAULT_TILE_OVERLAP: float = 0.28

_TRUTHY_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSY_STRINGS = frozenset({"0", "false", "no", "off", "none", ""})
_VALID_WIRE_FIELD_MODES = frozenset({"auto", "on", "off"})
_VALID_TILED_OCR_MODES = frozenset({"full", "fill", "off"})


def _parse_bool_env(raw: str, name: str) -> bool:
    """Parse a boolean string from a `RETROSCHEM_*` environment variable.

    Stage: Core Shared Types/Frames (Pipeline Configuration).
    Inputs: `raw` raw env-var string and `name` variable name for error messages.
    Outputs: Parsed `bool`; raises `ValueError` for unrecognized tokens.
    """
    norm = raw.strip().lower()
    if norm in _TRUTHY_STRINGS:
        return True
    if norm in _FALSY_STRINGS:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int_env(raw: str, name: str, default: int) -> int:
    """Parse an integer string from an environment variable with empty-string fallback.

    Stage: Core Shared Types/Frames (Pipeline Configuration).
    Inputs: `raw` raw env-var string, `name` variable name, and `default` fallback int.
    Outputs: Parsed `int` (or `default` if blank); raises `ValueError` if non-integer.
    """
    stripped = raw.strip()
    if not stripped:
        return default
    try:
        return int(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc


def _normalize_tristate_mode(raw: str, name: str, default: str = "auto") -> str:
    """Normalize a tri-state feature flag string to `"auto"`, `"on"`, or `"off"`.

    Stage: Core Shared Types/Frames (Pipeline Configuration).
    Inputs: `raw` env-var value, `name` variable label, and `default` mode on blank input.
    Outputs: Normalized mode string in `{"auto", "on", "off"}`; raises `ValueError` otherwise.
    """
    norm = raw.strip().lower()
    if not norm:
        return default
    if norm in ("off", "0", "false", "none", "no"):
        return "off"
    if norm in ("on", "1", "true", "force", "yes"):
        return "on"
    if norm == "auto":
        return "auto"
    raise ValueError(f"Invalid mode for {name}: {raw!r} (expected 'auto', 'on', or 'off')")


def _normalize_tiled_ocr_mode(raw: str, name: str = "RETROSCHEM_TILED_OCR") -> str:
    """Normalize the legacy tiled-OCR mode string to `"full"`, `"fill"`, or `"off"`.

    Stage: Core Shared Types/Frames (Pipeline Configuration).
    Inputs: `raw` env-var string and `name` variable label for error context.
    Outputs: Normalized mode string in `{"full", "fill", "off"}`; raises `ValueError` if invalid.
    """
    norm = raw.strip().lower()
    if not norm:
        return "full"
    if norm in ("off", "0", "false", "none"):
        return "off"
    if norm in _VALID_TILED_OCR_MODES:
        return norm
    raise ValueError(f"Invalid mode for {name}: {raw!r} (expected 'full', 'fill', or 'off')")


@dataclass(frozen=True)
class VerifierFlags:
    """Feature flags toggling pixel-level and post-OCR verification stages."""

    diode_pixel: bool = True
    polcap_plus: bool = True
    bjt_polarity_tta: bool = True
    junction_dot_vs_tee: bool = True
    ind_tap_sides: bool = True
    ocr_type_reconcile: bool = True

    def to_dict(self) -> Dict[str, bool]:
        """Serialize all verifier toggle flags to a plain boolean dictionary.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs: `self` frozen `VerifierFlags` instance.
        Outputs: `Dict[str, bool]` mapping each verifier flag name to its enabled state.
        """
        return asdict(self)


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable, validated recognition pipeline configuration.

    Consolidates all `CVOptions` fields, `RETROSCHEM_*` environment overrides,
    strict-mode failure handling, orchestrator constants, and verifier flags.
    """

    # ---- CVOptions fields ----
    threshold_offset: int = 12
    denoise_strength: int = 1
    min_wire_length: int = 22
    gap_bridge: int = 6
    auto_deskew: bool = True
    enable_ocr: bool = True
    use_vision_model: bool = True
    grid_scale: float = 1.0
    crop_x: Optional[float] = None
    crop_y: Optional[float] = None
    crop_w: Optional[float] = None
    crop_h: Optional[float] = None
    normalize_symbol_scale: Optional[bool] = None
    unified_tiling: bool = True

    # ---- RETROSCHEM_* environment controls ----
    wire_field_mode: str = "auto"           # RETROSCHEM_WIRE_FIELD: auto | on | off
    neural_outlines_mode: str = "auto"      # RETROSCHEM_NEURAL_OUTLINES: auto | on | off
    tile_min_px: int = DEFAULT_TILE_MIN_PX  # RETROSCHEM_TILED_MIN
    tile_max_px: int = DEFAULT_TILE_MAX_PX  # RETROSCHEM_TILED_MAX
    tiled_workers: int = 0                  # RETROSCHEM_TILED_WORKERS (0 = auto)
    tiled_ocr_mode: str = "full"            # RETROSCHEM_TILED_OCR: full | fill | off
    strict: bool = False                    # RETROSCHEM_STRICT or option

    # ---- Orchestrator constants ----
    large_sheet_min_px: int = DEFAULT_LARGE_SHEET_MIN_PX
    grid_offset: int = DEFAULT_GRID_OFFSET
    grid_step: int = DEFAULT_GRID_STEP
    ref_sym_px: float = DEFAULT_REF_SYM_PX
    tile_overlap: float = DEFAULT_TILE_OVERLAP

    # ---- Verifier toggles ----
    verifiers: VerifierFlags = field(default_factory=VerifierFlags)

    def __post_init__(self) -> None:
        """Validate numeric bounds and enumerated mode invariants after initialization.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs: `self` newly constructed `PipelineConfig` instance.
        Outputs: None; raises `ValueError` if any scale, tile bound, or mode is invalid.
        """
        if self.grid_scale <= 0.0:
            raise ValueError(f"grid_scale must be positive, got {self.grid_scale}")
        if self.grid_step <= 0:
            raise ValueError(f"grid_step must be positive, got {self.grid_step}")
        if self.large_sheet_min_px <= 0:
            raise ValueError(f"large_sheet_min_px must be positive, got {self.large_sheet_min_px}")
        if self.ref_sym_px <= 0.0:
            raise ValueError(f"ref_sym_px must be positive, got {self.ref_sym_px}")
        if self.tile_min_px <= 0:
            raise ValueError(f"tile_min_px must be positive, got {self.tile_min_px}")
        if self.tile_max_px < self.tile_min_px:
            raise ValueError(
                f"tile_max_px ({self.tile_max_px}) must be >= tile_min_px ({self.tile_min_px})"
            )
        if self.tiled_workers < 0:
            raise ValueError(f"tiled_workers must be >= 0, got {self.tiled_workers}")
        if not (0.0 <= self.tile_overlap < 1.0):
            raise ValueError(f"tile_overlap must be in [0, 1), got {self.tile_overlap}")
        if self.wire_field_mode not in _VALID_WIRE_FIELD_MODES:
            raise ValueError(f"Invalid wire_field_mode: {self.wire_field_mode!r}")
        if self.neural_outlines_mode not in _VALID_WIRE_FIELD_MODES:
            raise ValueError(f"Invalid neural_outlines_mode: {self.neural_outlines_mode!r}")
        if self.tiled_ocr_mode not in _VALID_TILED_OCR_MODES:
            raise ValueError(f"Invalid tiled_ocr_mode: {self.tiled_ocr_mode!r}")

    @classmethod
    def from_options(
        cls,
        options: Optional[CVOptions] = None,
        env: Optional[Mapping[str, str]] = None,
        *,
        strict: Optional[bool] = None,
        verifiers: Optional[VerifierFlags] = None,
    ) -> "PipelineConfig":
        """Build a frozen `PipelineConfig` from `CVOptions` and environment overrides.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs:
            options: Optional `CVOptions` request model (defaults to `CVOptions()`).
            env: Optional `Mapping[str, str]` override (`None` reads `os.environ`).
            strict: Optional explicit strict-mode override.
            verifiers: Optional `VerifierFlags` bundle.
        Outputs:
            Validated immutable `PipelineConfig` instance.
        """
        opts = options if options is not None else CVOptions()
        environ: Mapping[str, str] = os.environ if env is None else env

        wire_field_mode = (
            _normalize_tristate_mode(environ["RETROSCHEM_WIRE_FIELD"], "RETROSCHEM_WIRE_FIELD")
            if "RETROSCHEM_WIRE_FIELD" in environ
            else "auto"
        )
        neural_outlines_mode = (
            _normalize_tristate_mode(environ["RETROSCHEM_NEURAL_OUTLINES"], "RETROSCHEM_NEURAL_OUTLINES")
            if "RETROSCHEM_NEURAL_OUTLINES" in environ
            else "auto"
        )

        has_min_env = "RETROSCHEM_TILED_MIN" in environ and bool(environ["RETROSCHEM_TILED_MIN"].strip())
        has_max_env = "RETROSCHEM_TILED_MAX" in environ and bool(environ["RETROSCHEM_TILED_MAX"].strip())
        tile_min_px = (
            _parse_int_env(environ["RETROSCHEM_TILED_MIN"], "RETROSCHEM_TILED_MIN", DEFAULT_TILE_MIN_PX)
            if has_min_env
            else DEFAULT_TILE_MIN_PX
        )
        tile_max_px = (
            _parse_int_env(environ["RETROSCHEM_TILED_MAX"], "RETROSCHEM_TILED_MAX", DEFAULT_TILE_MAX_PX)
            if has_max_env
            else DEFAULT_TILE_MAX_PX
        )
        # If only one bound was overridden past the opposite default, keep them coherent.
        if has_min_env and not has_max_env and tile_min_px > tile_max_px:
            tile_max_px = tile_min_px
        elif has_max_env and not has_min_env and tile_max_px < tile_min_px:
            tile_min_px = tile_max_px

        tiled_workers = (
            _parse_int_env(environ["RETROSCHEM_TILED_WORKERS"], "RETROSCHEM_TILED_WORKERS", 0)
            if "RETROSCHEM_TILED_WORKERS" in environ
            else 0
        )
        if "RETROSCHEM_TILED_OCR" in environ:
            raw_tiled_ocr = environ["RETROSCHEM_TILED_OCR"]
            tiled_ocr_mode = _normalize_tiled_ocr_mode(raw_tiled_ocr)
            if raw_tiled_ocr.strip():
                _log.warning(
                    "RETROSCHEM_TILED_OCR=%r is deprecated; recognition now always uses "
                    "the unified global OCR labeling pass.",
                    raw_tiled_ocr,
                )
        else:
            tiled_ocr_mode = "full"

        if strict is not None:
            resolved_strict = bool(strict)
        elif "RETROSCHEM_STRICT" in environ and environ["RETROSCHEM_STRICT"].strip() != "":
            resolved_strict = _parse_bool_env(environ["RETROSCHEM_STRICT"], "RETROSCHEM_STRICT")
        else:
            resolved_strict = bool(getattr(opts, "strict", False))

        return cls(
            threshold_offset=int(opts.threshold_offset),
            denoise_strength=int(opts.denoise_strength),
            min_wire_length=int(opts.min_wire_length),
            gap_bridge=int(opts.gap_bridge),
            auto_deskew=bool(opts.auto_deskew),
            enable_ocr=bool(opts.enable_ocr),
            use_vision_model=bool(opts.use_vision_model),
            grid_scale=float(opts.grid_scale),
            crop_x=None if opts.crop_x is None else float(opts.crop_x),
            crop_y=None if opts.crop_y is None else float(opts.crop_y),
            crop_w=None if opts.crop_w is None else float(opts.crop_w),
            crop_h=None if opts.crop_h is None else float(opts.crop_h),
            normalize_symbol_scale=(
                None if opts.normalize_symbol_scale is None else bool(opts.normalize_symbol_scale)
            ),
            unified_tiling=bool(opts.unified_tiling),
            wire_field_mode=wire_field_mode,
            neural_outlines_mode=neural_outlines_mode,
            tile_min_px=tile_min_px,
            tile_max_px=tile_max_px,
            tiled_workers=tiled_workers,
            tiled_ocr_mode=tiled_ocr_mode,
            strict=resolved_strict,
            verifiers=verifiers if verifiers is not None else VerifierFlags(),
        )

    @property
    def has_crop(self) -> bool:
        """Check whether a valid normalized ROI crop (> 2% width and height) is set.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs: `self` `PipelineConfig` with normalized `crop_x/y/w/h` fractions.
        Outputs: `True` iff all four crop fields are set and `crop_w, crop_h > 0.02`.
        """
        return (
            self.crop_x is not None
            and self.crop_y is not None
            and self.crop_w is not None
            and self.crop_h is not None
            and self.crop_w > 0.02
            and self.crop_h > 0.02
        )

    @property
    def wire_field_enabled(self) -> bool:
        """Check whether neural `wire_field` inference is allowed by config.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs: `self` `PipelineConfig` (`use_vision_model`, `wire_field_mode`).
        Outputs: `True` iff vision model is enabled and `wire_field_mode != "off"`.
        """
        return bool(self.use_vision_model and self.wire_field_mode != "off")

    @property
    def neural_outlines_enabled(self) -> bool:
        """Check whether 6-channel neural outline inference is allowed by config.

        Stage: Core Shared Types/Frames (Pipeline Configuration).
        Inputs: `self` `PipelineConfig` (`wire_field_enabled`, `neural_outlines_mode`).
        Outputs: `True` iff `wire_field_enabled` is `True` and `neural_outlines_mode != "off"`.
        """
        return bool(self.wire_field_enabled and self.neural_outlines_mode != "off")

    def for_tile(self) -> "PipelineConfig":
        """Derive a per-tile config with re-tiling, deskew, crop, and symbol norm disabled.

        Stage: Stage 0 (Tiling — Per-Tile Configuration).
        Inputs: `self` sheet-level `PipelineConfig`.
        Outputs: Copy of `PipelineConfig` safe for running Stages 1–4 on an individual tile.
        """
        return replace(
            self,
            unified_tiling=False,
            auto_deskew=False,
            crop_x=None,
            crop_y=None,
            crop_w=None,
            crop_h=None,
            normalize_symbol_scale=False,
        )

    def to_meta_dict(self) -> Dict[str, Any]:
        """Serialize all configuration fields and verifier flags for report metadata.

        Stage: Stage 8 (Reporting — Metadata Serialization).
        Inputs: `self` `PipelineConfig`.
        Outputs: JSON-serializable `Dict[str, Any]` stored under `meta["config"]`.
        """
        return {
            "threshold_offset": self.threshold_offset,
            "denoise_strength": self.denoise_strength,
            "min_wire_length": self.min_wire_length,
            "gap_bridge": self.gap_bridge,
            "auto_deskew": self.auto_deskew,
            "enable_ocr": self.enable_ocr,
            "use_vision_model": self.use_vision_model,
            "grid_scale": self.grid_scale,
            "crop_x": self.crop_x,
            "crop_y": self.crop_y,
            "crop_w": self.crop_w,
            "crop_h": self.crop_h,
            "normalize_symbol_scale": self.normalize_symbol_scale,
            "unified_tiling": self.unified_tiling,
            "wire_field_mode": self.wire_field_mode,
            "neural_outlines_mode": self.neural_outlines_mode,
            "tile_min_px": self.tile_min_px,
            "tile_max_px": self.tile_max_px,
            "tiled_workers": self.tiled_workers,
            "tiled_ocr_mode": self.tiled_ocr_mode,
            "strict": self.strict,
            "large_sheet_min_px": self.large_sheet_min_px,
            "grid_offset": self.grid_offset,
            "grid_step": self.grid_step,
            "ref_sym_px": self.ref_sym_px,
            "tile_overlap": self.tile_overlap,
            "verifiers": self.verifiers.to_dict(),
        }


__all__ = [
    "DEFAULT_GRID_OFFSET",
    "DEFAULT_GRID_STEP",
    "DEFAULT_LARGE_SHEET_MIN_PX",
    "DEFAULT_REF_SYM_PX",
    "DEFAULT_TILE_MAX_PX",
    "DEFAULT_TILE_MIN_PX",
    "DEFAULT_TILE_OVERLAP",
    "PipelineConfig",
    "VerifierFlags",
]
