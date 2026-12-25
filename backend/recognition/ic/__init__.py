"""Modular NN-primary IC & multi-pin op-amp pin recognition and grid geometry package.

Stage: Stage 3 (IC Pins — Package Facade).

Acyclic intra-package DAG:
  - ``frame_snap`` (Rank 0): IC frame wall measurement, snapping, and triangle geometry
  - ``pin_binding`` (Rank 0): IC wire-port synthesis and traced-net pin binding
  - ``geometry`` (Rank 1): grid-aligned IC/op-amp synthesis and wire obstacle clipping
  - ``pin_ocr`` (Rank 1): pin-number parsing, isolated crop/strip OCR, DIP sequence fitting
  - ``hybrid_pins`` (Rank 2): ablation-proven hybrid perimeter/glyph completion helpers
  - ``nn_pins`` (Rank 3): NN class-24 ``ic_pin`` primary pipeline & top-level API

Uses PEP 562 lazy attribute loading so importing ``backend.recognition.ic.geometry``
(e.g. from ``backend.recognition.layout``) does not eagerly pull ``pin_ocr`` / ``backend.ocr``.
"""

from __future__ import annotations

import importlib
from typing import Any, List

_LAZY_SUBMODULES = frozenset(
    {"frame_snap", "geometry", "hybrid_pins", "nn_pins", "pin_binding", "pin_ocr"}
)
_LAZY_ATTRS = {
    "IcObstacle": ("backend.recognition.ic.geometry", "IcObstacle"),
    "bind_traced_nets_to_ic_pins": ("backend.recognition.ic.pin_binding", "bind_traced_nets_to_ic_pins"),
    "build_grid_aligned_ic_geometry": ("backend.recognition.ic.geometry", "build_grid_aligned_ic_geometry"),
    "enrich_ic_elements_with_pins": ("backend.recognition.ic.nn_pins", "enrich_ic_elements_with_pins"),
    "extract_ic_pins_and_numbers": ("backend.recognition.ic.nn_pins", "extract_ic_pins_and_numbers"),
    "has_valid_ic_frame": ("backend.recognition.ic.frame_snap", "has_valid_ic_frame"),
    "measure_ic_frame_walls": ("backend.recognition.ic.frame_snap", "measure_ic_frame_walls"),
    "resolve_opamp_apex_dir": ("backend.recognition.ic.frame_snap", "resolve_opamp_apex_dir"),
    "snap_ic_bbox_to_frame": ("backend.recognition.ic.frame_snap", "snap_ic_bbox_to_frame"),
}


def __getattr__(name: str) -> Any:
    """Lazily load and cache an exported submodule or symbol on first attribute access.

    Stage: Stage 3 (IC Pins — Package Facade).
    Inputs: `name` attribute name requested from `backend.recognition.ic`.
    Outputs: Resolved submodule or attribute object (also cached in module globals); raises `AttributeError` if unknown.
    """
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    spec = _LAZY_ATTRS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    """Return sorted public and loaded attribute names for package introspection.

    Stage: Stage 3 (IC Pins — Package Facade).
    Inputs: None (reads module `globals()` and `__all__`).
    Outputs: Sorted list of exported and already-loaded attribute names.
    """
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "IcObstacle",
    "bind_traced_nets_to_ic_pins",
    "build_grid_aligned_ic_geometry",
    "enrich_ic_elements_with_pins",
    "extract_ic_pins_and_numbers",
    "frame_snap",
    "geometry",
    "has_valid_ic_frame",
    "hybrid_pins",
    "measure_ic_frame_walls",
    "nn_pins",
    "pin_binding",
    "pin_ocr",
    "resolve_opamp_apex_dir",
    "snap_ic_bbox_to_frame",
]
