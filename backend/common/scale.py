"""Scale-relative, tunable thresholds (`ScaleContext` + `ScaleParams`).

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
    """Static description of one tunable parameter."""

    name: str
    default: Any
    group: str
    kind: str  # "px" (length, power 1) | "area" (power 2) | "k" | "conf" | "ratio" | "color" | "alpha" | "ref"
    description: str
    where: str = ""

    @property
    def power(self) -> int:
        return 2 if self.kind == "area" else (1 if self.kind == "px" else 0)


class ScaleParams:
    """Registry of named parameters + group definitions loaded from JSON."""

    def __init__(self, specs: Dict[str, ParamSpec], groups: Dict[str, Dict[str, Any]], tuned: Optional[Dict[str, Any]] = None):
        self.specs = specs
        self.groups = groups
        self.tuned: Dict[str, Any] = dict(tuned or {})
        unknown = [k for k in self.tuned if k not in specs]
        if unknown:
            raise ValueError(f"tuned overlay has unknown scale params: {unknown}")

    @classmethod
    def load(cls, path: Path = PARAMS_PATH, tuned_path: Optional[Path] = TUNED_PATH) -> "ScaleParams":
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
        return {n: s.default for n, s in self.specs.items()}

    def base_values(self) -> Dict[str, Any]:
        """JSON defaults with the tuned overlay applied (when enabled)."""
        vals = self.defaults()
        vals.update(self.tuned)
        return vals

    def basis(self, group: str) -> Optional[str]:
        return self.groups[group].get("basis")


def load_tuned_overlay(path: Path = TUNED_PATH, *, force: Optional[bool] = None) -> Dict[str, Any]:
    """Tuned parameter overlay from `scale_params_tuned.json`.

    Applied only when the file says `"enabled": true` or env `RETROSCHEM_SCALE_TUNED=1`
    (`force` overrides both). Disabled by default so shipped behaviour == JSON defaults.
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
    """The process-wide parameter registry (loaded lazily, once)."""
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
    reg = registry()
    eff = reg.base_values()
    for layer in _OVERRIDES:
        eff.update(layer)
    _EFFECTIVE.clear()
    _EFFECTIVE.update(eff)


def param(name: str) -> Any:
    """Current value of a named parameter (override > JSON default)."""
    if _REGISTRY is None:
        registry()
    return _EFFECTIVE[name]


def current_params() -> Dict[str, Any]:
    """Snapshot of every effective parameter value."""
    registry()
    with _LOCK:
        return dict(_EFFECTIVE)


@contextmanager
def override_params(values: Mapping[str, Any]) -> Iterator[Dict[str, Any]]:
    """Temporarily override named parameters process-wide (visible to all threads).

    Unknown names raise `KeyError` so tuner typos cannot silently do nothing.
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
    """Measured drawing scale of the current image / sheet.

    Unknown quantities (`None`) give a ratio of 1.0, i.e. legacy behaviour even when
    an alpha is non-zero. Reference values default to the `ref_*` params.
    """

    stroke_w: Optional[float] = None
    symbol_px: Optional[float] = None
    text_h: Optional[float] = None
    ref_stroke_w: Optional[float] = None
    ref_symbol_px: Optional[float] = None
    ref_text_h: Optional[float] = None

    def _pair(self, basis: str) -> "tuple[Optional[float], float]":
        if basis == "stroke":
            return self.stroke_w, float(self.ref_stroke_w or param("ref_stroke_w"))
        if basis == "symbol":
            return self.symbol_px, float(self.ref_symbol_px or param("ref_symbol_px"))
        if basis == "text":
            return self.text_h, float(self.ref_text_h or param("ref_text_h"))
        raise KeyError(basis)

    def ratio(self, basis: str) -> float:
        val, ref = self._pair(basis)
        if val is None or not (val > 0.0) or not (ref > 0.0):
            return 1.0
        return float(val) / ref


_DEFAULT_CTX = ScaleContext()
_SCALE_VAR: "contextvars.ContextVar[Optional[ScaleContext]]" = contextvars.ContextVar("retroschem_scale", default=None)


def current_scale() -> ScaleContext:
    """The active `ScaleContext` (an all-unknown context when none is active)."""
    ctx = _SCALE_VAR.get()
    return ctx if ctx is not None else _DEFAULT_CTX


def scale_active() -> bool:
    return _SCALE_VAR.get() is not None


@contextmanager
def use_scale(ctx: Optional[ScaleContext] = None) -> Iterator[ScaleContext]:
    """Activate `ctx` (or a fresh all-unknown context) for the enclosed block."""
    token = _SCALE_VAR.set(ctx if ctx is not None else ScaleContext())
    try:
        yield _SCALE_VAR.get()  # type: ignore[misc]
    finally:
        _SCALE_VAR.reset(token)


@contextmanager
def ensure_scale() -> Iterator[ScaleContext]:
    """Reuse the active scope (e.g. the per-image scope opened by `cv_pipeline`), or open a fresh one."""
    if _SCALE_VAR.get() is not None:
        yield current_scale()
        return
    with use_scale() as ctx:
        yield ctx


def update_scale(**fields: Optional[float]) -> ScaleContext:
    """Refine the active context with newly measured quantities (`None` values are ignored).

    No-op outside a `use_scale` block so direct calls to pipeline stages (tests) never
    leak state into later calls.
    """
    ctx = _SCALE_VAR.get()
    clean = {k: float(v) for k, v in fields.items() if v is not None}
    if ctx is None or not clean:
        return current_scale()
    new = replace(ctx, **clean)
    _SCALE_VAR.set(new)
    return new


def propagate(fn: Callable[..., T]) -> Callable[..., T]:
    """Wrap `fn` so each call runs in a copy of the caller's contextvars (for thread pools)."""
    captured = contextvars.copy_context()

    def _run(*args: Any, **kwargs: Any) -> T:
        return captured.copy().run(fn, *args, **kwargs)

    return _run


# ---------------------------------------------------------------------------
# Helpers used at threshold sites
# ---------------------------------------------------------------------------


def alpha(group: str) -> float:
    reg = registry()
    if reg.basis(group) is None:
        return 0.0
    return float(param(f"alpha_{group}"))


def scaled(literal: Number, group: str, power: int = 1) -> Number:
    """`literal * (s/s_ref) ** (alpha_group * power)`; returns `literal` unchanged at alpha 0."""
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
    """Scaled value of a named parameter (its own group/kind) or of a literal in `group`."""
    if isinstance(name_or_literal, str):
        spec = registry().specs[name_or_literal]
        return scaled(param(name_or_literal), group or spec.group, spec.power if power is None else power)
    if group is None:
        raise ValueError("px(literal) needs a group")
    return scaled(name_or_literal, group, 1 if power is None else power)


def area(name_or_literal: Union[str, Number], group: Optional[str] = None) -> Number:
    """Area threshold: scales with power 2."""
    return px(name_or_literal, group, power=2)


# ---------------------------------------------------------------------------
# Scale measurement helpers (used only to fill the context; never fed back into
# legacy stroke-width consumers)
# ---------------------------------------------------------------------------

_SYMBOL_TYPES = ("res", "varres", "ind", "npn", "pnp", "voltage")


def median_symbol_span(elements: Any) -> Optional[float]:
    """Median `max(w, h)` of discrete 2/3-terminal symbols (same set as the Layer-4 grid scale)."""
    spans = [max(el.bbox[2], el.bbox[3]) for el in (elements or ()) if getattr(el, "comp_type", None) in _SYMBOL_TYPES]
    return float(np.median(spans)) if spans else None


def median_text_height(tokens: Any) -> Optional[float]:
    """Median bbox height of horizontal OCR tokens."""
    hs = [float(t.bbox[3]) for t in (tokens or ()) if getattr(t, "direction", "H") == "H" and t.bbox and t.bbox[3] > 0]
    return float(np.median(hs)) if hs else None


def _area_perimeter(binary: np.ndarray) -> "tuple[float, float]":
    import cv2

    b = np.where(binary > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    return float(np.count_nonzero(b)), perim


def context_stroke_width(binary: Optional[np.ndarray]) -> Optional[float]:
    """Scale-equivariant ink-thickness measure for the context: `2 * ink_area / ink_perimeter`.

    For long thin strokes this approaches the stroke width; text/blobs inflate it, so it is NOT
    a drop-in stroke width - it is only ever used as a ratio against `ref_stroke_w`, which is
    measured with this same estimator. Unlike the DT-median estimators (quantised to a handful of
    distance-transform values), it varies continuously and scales linearly with resolution.
    """
    if binary is None or binary.size == 0 or not np.any(binary):
        return None
    area_px, perim = _area_perimeter(binary)
    return (2.0 * area_px / perim) if perim > 0 else None


def sheet_stroke_width(gray: np.ndarray, *, win: int = 1024, n: int = 3) -> Optional[float]:
    """`context_stroke_width` for huge sheets: pooled over an `n x n` grid of Otsu-binarised
    windows, so all tiles share one sheet-level value without a full-sheet pass."""
    import cv2

    if gray is None or gray.size == 0:
        return None
    h, w = gray.shape[:2]
    tot_a = tot_p = 0.0
    for iy in range(n):
        for ix in range(n):
            cy = int((iy + 0.5) * h / n)
            cx = int((ix + 0.5) * w / n)
            y0, x0 = max(0, cy - win // 2), max(0, cx - win // 2)
            crop = gray[y0 : min(h, y0 + win), x0 : min(w, x0 + win)]
            if crop.size == 0:
                continue
            _, b = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if not np.any(b):
                continue
            a, p = _area_perimeter(b)
            tot_a += a
            tot_p += p
    return (2.0 * tot_a / tot_p) if tot_p > 0 else None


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
    "scale_active",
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
    "sheet_stroke_width",
]
