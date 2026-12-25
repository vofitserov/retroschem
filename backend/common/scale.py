"""Scale-relative, tunable thresholds (`ScaleContext` + `ScaleParams`).

Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).

Two pieces:

* `ScaleContext` - the measured drawing scale of the image being processed
  (wire stroke width, median 2-terminal symbol span, median text height) plus the
  reference values at which the legacy pixel literals were hand-tuned. It flows
  through a `contextvars.ContextVar` (`use_scale(ctx)` / `current_scale()` /
  `update_scale(...)`) so deep code can read it without threading a parameter
  through every signature. Thread pools must wrap their callables with
  `propagate(fn)` so worker threads see the caller's context (large-sheet tiles
  share the sheet-level context this way).

* `ScaleParams` - named thresholds loaded once from `scale_params.json` (next to
  this module). Each entry has a default (== the legacy literal), a group, a kind
  and a description. Values can be overridden in-process with
  `override_params({...})` (for tuners / tests). Resolution order:
  active overrides (innermost wins) > tuned overlay `scale_params_tuned.json` (only when it
  says `"enabled": true` or env `RETROSCHEM_SCALE_TUNED=1`) > JSON default.

Scaling rule (per group `g` with basis `b` in {stroke, symbol, text}):

    value(L) = L * (s_b / s_ref_b) ** (alpha_g * power)

`power` is 1 for lengths and 2 for areas. With `alpha_g == 0.0` (the shipped
default) the literal is returned UNCHANGED (same object/type), so outputs are
bit-identical to the hard-coded code.
"""

from __future__ import annotations

import contextvars
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, TypeVar, Union

import numpy as np

PARAMS_PATH: Path = Path(__file__).resolve().parent / "scale_params.json"
TUNED_PATH: Path = Path(__file__).resolve().parent / "scale_params_tuned.json"
TUNED_ENV = "RETROSCHEM_SCALE_TUNED"

_BASES = ("stroke", "symbol", "text")
Number = Union[int, float]
T = TypeVar("T")


# ---------------------------------------------------------------------------
# ScaleParams
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """Static metadata specification for one named tunable scale parameter.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    """

    name: str
    default: Any
    group: str
    kind: str  # "px" (length, power 1) | "area" (power 2) | "k" | "conf" | "ratio" | "color" | "alpha" | "ref"
    description: str
    where: str = ""

    @property
    def power(self) -> int:
        """Return the geometric scaling exponent associated with this parameter's `kind`.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: None (reads `self.kind`).
        Outputs: Integer exponent `2` for `"area"`, `1` for `"px"`, or `0` for dimensionless kinds.
        """
        return 2 if self.kind == "area" else (1 if self.kind == "px" else 0)


class ScaleParams:
    """Registry of named tunable parameters, group bases, and optional tuned overlay loaded from JSON.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    """

    def __init__(self, specs: Dict[str, ParamSpec], groups: Dict[str, Dict[str, Any]], tuned: Optional[Dict[str, Any]] = None):
        """Construct a validated `ScaleParams` registry from specs, groups, and tuned overrides.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: `specs` mapping parameter names to `ParamSpec`, `groups` metadata map,
            and optional `tuned` override dictionary.
        Outputs: None (stores attributes; raises `ValueError` on unknown tuned param keys).
        """
        self.specs = specs
        self.groups = groups
        self.tuned: Dict[str, Any] = dict(tuned or {})
        unknown = [k for k in self.tuned if k not in specs]
        if unknown:
            raise ValueError(f"tuned overlay has unknown scale params: {unknown}")

    @classmethod
    def load(cls, path: Path = PARAMS_PATH, tuned_path: Optional[Path] = TUNED_PATH) -> "ScaleParams":
        """Load and validate a `ScaleParams` registry from JSON definition and overlay files.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: `path` to base `scale_params.json` and optional `tuned_path` overlay file.
        Outputs: Validated `ScaleParams` instance; raises `ValueError` on duplicate names,
            unknown groups/bases, or missing `alpha_<group>` entries.
        """
        data = json.loads(Path(path).read_text())
        groups: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in (data.get("groups") or {}).items()}
        specs: Dict[str, ParamSpec] = {}
        for name, entry in (data.get("params") or {}).items():
            if name in specs:
                raise ValueError(f"duplicate scale param {name!r}")
            group = str(entry["group"])
            if group not in groups:
                raise ValueError(f"scale param {name!r}: unknown group {group!r}")
            specs[name] = ParamSpec(
                name=name,
                default=entry["default"],
                group=group,
                kind=str(entry.get("kind", "px")),
                description=str(entry.get("description", "")),
                where=str(entry.get("where", "")),
            )
        for g, gdef in groups.items():
            basis = gdef.get("basis")
            if basis is not None and basis not in _BASES:
                raise ValueError(f"group {g!r}: unknown basis {basis!r}")
            if basis is not None and f"alpha_{g}" not in specs:
                raise ValueError(f"group {g!r} has basis {basis!r} but no alpha_{g} param")
        return cls(specs, groups, load_tuned_overlay(tuned_path) if tuned_path is not None else None)

    def defaults(self) -> Dict[str, Any]:
        """Return a fresh dictionary of raw JSON default values for all registered parameters.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: None.
        Outputs: Dictionary mapping every parameter name in `self.specs` to its `default`.
        """
        return {n: s.default for n, s in self.specs.items()}

    def base_values(self) -> Dict[str, Any]:
        """Return JSON default parameter values overlaid with any enabled tuned values.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: None.
        Outputs: Dictionary of `defaults()` updated in-place with `self.tuned`.
        """
        vals = self.defaults()
        vals.update(self.tuned)
        return vals

    def basis(self, group: str) -> Optional[str]:
        """Look up the physical scaling basis configured for a parameter group.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: `group` name key in `self.groups`.
        Outputs: Basis string (`"stroke"`, `"symbol"`, `"text"`) or `None` if unscaled.
        """
        return self.groups[group].get("basis")


def load_tuned_overlay(path: Path = TUNED_PATH, *, force: Optional[bool] = None) -> Dict[str, Any]:
    """Load tuned parameter overrides from JSON when enabled by file flag, env var, or `force`.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: `path` to `scale_params_tuned.json` and optional `force` boolean overriding
        the file `"enabled"` flag and `RETROSCHEM_SCALE_TUNED` environment variable.
    Outputs: Dictionary of tuned parameter overrides, or `{}` when absent or disabled.
    """
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    if force is None:
        env = os.environ.get(TUNED_ENV, "").strip().lower()
        enabled = bool(data.get("enabled", False)) or env in ("1", "true", "yes", "on")
    else:
        enabled = force
    return dict(data.get("params") or {}) if enabled else {}


_LOCK = threading.RLock()
_REGISTRY: Optional[ScaleParams] = None
_OVERRIDES: List[Dict[str, Any]] = []
_EFFECTIVE: Dict[str, Any] = {}


def registry() -> ScaleParams:
    """Return the lazily initialized process-wide `ScaleParams` singleton.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: None.
    Outputs: Singleton `ScaleParams` instance (populating `_EFFECTIVE` on first load).
    """
    global _REGISTRY
    if _REGISTRY is None:
        with _LOCK:
            if _REGISTRY is None:
                reg = ScaleParams.load()
                _EFFECTIVE.clear()
                _EFFECTIVE.update(reg.base_values())
                _REGISTRY = reg
    return _REGISTRY


def _recompute_effective() -> None:
    """Rebuild the cached `_EFFECTIVE` parameter table from base values and override layers.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: None (reads `registry().base_values()` and `_OVERRIDES` under `_LOCK`).
    Outputs: None (mutates `_EFFECTIVE` in place).
    """
    reg = registry()
    eff = reg.base_values()
    for layer in _OVERRIDES:
        eff.update(layer)
    _EFFECTIVE.clear()
    _EFFECTIVE.update(eff)


def param(name: str) -> Any:
    """Fetch the active effective value for a registered scale parameter.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: `name` string matching a parameter defined in `scale_params.json`.
    Outputs: Current effective parameter value (override > tuned overlay > JSON default).
    """
    if _REGISTRY is None:
        registry()
    return _EFFECTIVE[name]


def current_params() -> Dict[str, Any]:
    """Return a thread-safe snapshot of all currently effective scale parameter values.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: None.
    Outputs: Shallow copy dictionary mapping every parameter name to its effective value.
    """
    registry()
    with _LOCK:
        return dict(_EFFECTIVE)


@contextmanager
def override_params(values: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    """Temporarily override named scale parameters process-wide across all threads.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: `values` mapping of known parameter names to temporary override values.
    Outputs: Context manager yielding `current_params()` and cleanly restoring prior
        effective values on exit; raises `KeyError` for unknown parameter names.
    """
    reg = registry()
    layer = dict(values or {})
    unknown = [k for k in layer if k not in reg.specs]
    if unknown:
        raise KeyError(f"unknown scale params: {unknown}")
    with _LOCK:
        _OVERRIDES.append(layer)
        _recompute_effective()
    try:
        yield current_params()
    finally:
        with _LOCK:
            # Remove this exact layer (robust to out-of-order exits)
            for i in range(len(_OVERRIDES) - 1, -1, -1):
                if _OVERRIDES[i] is layer:
                    del _OVERRIDES[i]
                    break
            _recompute_effective()


# ---------------------------------------------------------------------------
# ScaleContext
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaleContext:
    """Immutable measured drawing scale context for the active schematic image or sheet.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).

    Unknown quantities (`None`) yield a scale ratio of `1.0`, preserving legacy pixel
    literals even when a group's `alpha` exponent is non-zero.
    """

    stroke_w: Optional[float] = None
    symbol_px: Optional[float] = None
    text_h: Optional[float] = None
    ref_stroke_w: Optional[float] = None
    ref_symbol_px: Optional[float] = None
    ref_text_h: Optional[float] = None

    def _pair(self, basis: str) -> "tuple[Optional[float], float]":
        """Resolve the `(measured, reference)` value pair for a scaling basis.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: `basis` string (`"stroke"`, `"symbol"`, or `"text"`).
        Outputs: Tuple `(measured_or_None, reference_float)` defaulting references to
            `param("ref_*")`; raises `KeyError` for unknown bases.
        """
        if basis == "stroke":
            return self.stroke_w, float(self.ref_stroke_w or param("ref_stroke_w"))
        if basis == "symbol":
            return self.symbol_px, float(self.ref_symbol_px or param("ref_symbol_px"))
        if basis == "text":
            return self.text_h, float(self.ref_text_h or param("ref_text_h"))
        raise KeyError(basis)

    def ratio(self, basis: str) -> float:
        """Compute the measured-to-reference scale ratio for the requested basis.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: `basis` string (`"stroke"`, `"symbol"`, or `"text"`).
        Outputs: Positive float `measured / reference`, or `1.0` when either quantity is
            `None` or non-positive.
        """
        val, ref = self._pair(basis)
        if val is None or not (val > 0.0) or not (ref > 0.0):
            return 1.0
        return float(val) / ref


_DEFAULT_CTX = ScaleContext()
_SCALE_VAR: "contextvars.ContextVar[Optional[ScaleContext]]" = contextvars.ContextVar("retroschem_scale", default=None)


def current_scale() -> ScaleContext:
    """Return the active `ScaleContext` from the contextvar or an empty fallback context.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: None.
    Outputs: Active `ScaleContext` bound in `_SCALE_VAR`, or `_DEFAULT_CTX` when unset.
    """
    ctx = _SCALE_VAR.get()
    return ctx if ctx is not None else _DEFAULT_CTX


@contextmanager
def use_scale(ctx: Optional[ScaleContext] = None) -> Iterator[ScaleContext]:
    """Activate a `ScaleContext` for the duration of a `with` block.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Optional `ctx` (`ScaleContext`; creates an empty `ScaleContext()` when `None`).
    Outputs: Context manager yielding the bound `ScaleContext` and resetting `_SCALE_VAR` on exit.
    """
    token = _SCALE_VAR.set(ctx if ctx is not None else ScaleContext())
    try:
        yield _SCALE_VAR.get()  # type: ignore[misc]
    finally:
        _SCALE_VAR.reset(token)


@contextmanager
def ensure_scale() -> Iterator[ScaleContext]:
    """Reuse an already-active `ScaleContext` scope or open a fresh `use_scale()` scope.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: None.
    Outputs: Context manager yielding the active or newly created `ScaleContext`.
    """
    if _SCALE_VAR.get() is not None:
        yield current_scale()
        return
    with use_scale() as ctx:
        yield ctx


def update_scale(**fields: Optional[float]) -> ScaleContext:
    """Update non-`None` measurements on the active `ScaleContext` in place.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Keyword scale measurements (`stroke_w`, `symbol_px`, `text_h`, or `ref_*` floats/`None`).
    Outputs: Updated `ScaleContext` bound in `_SCALE_VAR`, or the unchanged current context
        when called outside a `use_scale()` block or with no non-`None` values.
    """
    ctx = _SCALE_VAR.get()
    clean = {k: float(v) for k, v in fields.items() if v is not None}
    if ctx is None or not clean:
        return current_scale()
    new = replace(ctx, **clean)
    _SCALE_VAR.set(new)
    return new


def propagate(fn: Callable[..., T]) -> Callable[..., T]:
    """Wrap a callable so worker threads execute it with the caller's `contextvars` context.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Target callable `fn` to dispatch in a thread pool or async executor.
    Outputs: Wrapper callable running `fn` inside a fresh copy of the captured context.
    """
    captured = contextvars.copy_context()

    def _run(*args: Any, **kwargs: Any) -> T:
        """Invoke the wrapped callable inside a per-call copy of the captured `Context`.

        Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
        Inputs: Positional `*args` and keyword `**kwargs` forwarded verbatim to `fn`.
        Outputs: Return value produced by `fn(*args, **kwargs)`.
        """
        return captured.copy().run(fn, *args, **kwargs)

    return _run


# ---------------------------------------------------------------------------
# Helpers used at threshold sites
# ---------------------------------------------------------------------------


def alpha(group: str) -> float:
    """Return the active scaling exponent `alpha_<group>` for a parameter group.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: `group` name string defined in `scale_params.json`.
    Outputs: Float exponent from `param(f"alpha_{group}")`, or `0.0` if the group has no basis.
    """
    reg = registry()
    if reg.basis(group) is None:
        return 0.0
    return float(param(f"alpha_{group}"))


def scaled(literal: Number, group: str, power: int = 1) -> Number:
    """Scale a numeric threshold by `(s / s_ref) ** (alpha_group * power)`.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Numeric `literal`, parameter `group` name, and geometric exponent `power` (default `1`).
    Outputs: Scaled numeric value, or `literal` returned unchanged when `power == 0`,
        `alpha(group) == 0.0`, or the active scale ratio equals `1.0`.
    """
    if power == 0:
        return literal
    a = alpha(group)
    if a == 0.0:
        return literal
    r = current_scale().ratio(registry().basis(group))  # type: ignore[arg-type]
    if r == 1.0:
        return literal
    return literal * r ** (a * power)


def px(name_or_literal: Union[str, Number], group: Optional[str] = None, power: Optional[int] = None) -> Number:
    """Evaluate a scale-adjusted length (or custom-power) threshold by param name or literal.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Parameter name string or numeric literal `name_or_literal`, optional `group`
        (required for literals), and optional `power` override.
    Outputs: Scaled numeric threshold; raises `ValueError` if a literal omits `group`.
    """
    if isinstance(name_or_literal, str):
        spec = registry().specs[name_or_literal]
        return scaled(param(name_or_literal), group or spec.group, spec.power if power is None else power)
    if group is None:
        raise ValueError("px(literal) needs a group")
    return scaled(name_or_literal, group, 1 if power is None else power)


def area(name_or_literal: Union[str, Number], group: Optional[str] = None) -> Number:
    """Evaluate a quadratically scaled (`power=2`) area threshold by param name or literal.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Parameter name string or numeric literal `name_or_literal`, plus optional `group`.
    Outputs: Scaled numeric area threshold computed via `px(..., power=2)`.
    """
    return px(name_or_literal, group, power=2)


# ---------------------------------------------------------------------------
# Scale measurement helpers (used only to fill the context; never fed back into
# legacy stroke-width consumers)
# ---------------------------------------------------------------------------

_SYMBOL_TYPES = ("res", "varres", "ind", "npn", "pnp", "voltage")


def median_symbol_span(elements: Any) -> Optional[float]:
    """Compute the median bounding-box span of discrete 2/3-terminal schematic symbols.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Iterable `elements` whose items expose `comp_type` and `(x, y, w, h)` `bbox`.
    Outputs: Float median `max(w, h)` over `_SYMBOL_TYPES` elements, or `None` if empty.
    """
    spans = [max(el.bbox[2], el.bbox[3]) for el in (elements or ()) if getattr(el, "comp_type", None) in _SYMBOL_TYPES]
    return float(np.median(spans)) if spans else None


def median_text_height(tokens: Any) -> Optional[float]:
    """Compute the median bounding-box height of horizontal OCR text tokens.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Iterable `tokens` whose items expose `direction` and `(x, y, w, h)` `bbox`.
    Outputs: Float median height of horizontal tokens with `h > 0`, or `None` if none match.
    """
    hs = [float(t.bbox[3]) for t in (tokens or ()) if getattr(t, "direction", "H") == "H" and t.bbox and t.bbox[3] > 0]
    return float(np.median(hs)) if hs else None


def _area_perimeter(binary: np.ndarray) -> "tuple[float, float]":
    """Measure foreground pixel count and total closed-contour perimeter of a binary mask.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: 2D `binary` foreground mask array.
    Outputs: Tuple `(foreground_area_px, total_contour_perimeter)` as floats.
    """
    import cv2

    b = np.where(binary > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    return float(np.count_nonzero(b)), perim


def context_stroke_width(binary: Optional[np.ndarray]) -> Optional[float]:
    """Compute the continuous scale-equivariant stroke-thickness proxy `2 * area / perimeter`.

    Algorithm stage: Shared Common Infrastructure (scale-relative parameter registry and context).
    Inputs: Optional 2D `binary` foreground ink mask (`np.ndarray`).
    Outputs: Positive float stroke-thickness ratio used solely against `ref_stroke_w` in
        `ScaleContext`, or `None` when `binary` is empty or has zero contour perimeter.
    """
    if binary is None or binary.size == 0 or not np.any(binary):
        return None
    area_px, perim = _area_perimeter(binary)
    return (2.0 * area_px / perim) if perim > 0 else None


__all__ = [
    "PARAMS_PATH",
    "TUNED_PATH",
    "load_tuned_overlay",
    "ParamSpec",
    "ScaleParams",
    "ScaleContext",
    "registry",
    "param",
    "current_params",
    "override_params",
    "current_scale",
    "use_scale",
    "ensure_scale",
    "update_scale",
    "propagate",
    "alpha",
    "scaled",
    "px",
    "area",
    "median_symbol_span",
    "median_text_height",
    "context_stroke_width",
]
