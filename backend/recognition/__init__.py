"""Typed recognition pipeline package (core, stages, tiling, orchestrator, report).

Uses PEP 562 lazy attribute loading so importing `backend.recognition.core` or
`backend.recognition.report` stays strictly isolated from CV / OCR / vision modules.
"""

from __future__ import annotations

import importlib
from typing import Any, List

from . import core

_LAZY_SUBMODULES = frozenset(
    {"coils", "ic", "layout", "pipeline", "ports", "report", "stages", "tiling", "verifiers", "wires"}
)
_LAZY_ATTRS = {
    "recognize": ("backend.recognition.pipeline", "recognize"),
    "recognize_sheet_bgr": ("backend.recognition.pipeline", "recognize_sheet_bgr"),
}


def __getattr__(name: str) -> Any:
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
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "coils",
    "core",
    "ic",
    "layout",
    "pipeline",
    "ports",
    "recognize",
    "recognize_sheet_bgr",
    "report",
    "stages",
    "tiling",
    "verifiers",
    "wires",
]
