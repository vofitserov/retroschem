"""Modular NN-primary IC & multi-pin op-amp pin recognition package.

Acyclic intra-package DAG:
  - ``frame_snap`` (Rank 0): IC frame wall measurement, snapping, and triangle geometry
  - ``pin_binding`` (Rank 0): IC wire-port synthesis and traced-net pin binding
  - ``pin_ocr`` (Rank 1): pin-number parsing, isolated crop/strip OCR, DIP sequence fitting
  - ``legacy_pins`` (Rank 2): ablation-proven legacy perimeter/glyph fallbacks only
  - ``nn_pins`` (Rank 3): NN class-24 ``ic_pin`` primary pipeline & top-level API
"""

from __future__ import annotations

from . import frame_snap, legacy_pins, nn_pins, pin_binding, pin_ocr
from .frame_snap import (
    has_valid_ic_frame,
    measure_ic_frame_walls,
    snap_ic_bbox_to_frame,
)
from .nn_pins import (
    enrich_ic_elements_with_pins,
    extract_ic_pins_and_numbers,
)
from .pin_binding import bind_traced_nets_to_ic_pins

__all__ = [
    "bind_traced_nets_to_ic_pins",
    "enrich_ic_elements_with_pins",
    "extract_ic_pins_and_numbers",
    "frame_snap",
    "has_valid_ic_frame",
    "legacy_pins",
    "measure_ic_frame_walls",
    "nn_pins",
    "pin_binding",
    "pin_ocr",
    "snap_ic_bbox_to_frame",
]
