"""Compatibility facade over ``backend.common.part_registry``.

All canonical part-number tables live in ``backend/common/parts.json`` and
``backend/common/part_registry.py``. This module preserves every legacy
``backend.ocr.parts`` export so existing OCR submodules and tests stay intact.
"""

from __future__ import annotations

from ..common.part_registry import (
    DISPLAY_CASE_PARTS,
    DUAL_TRANSISTOR_PARTS,
    KNOWN_PART_HINTS,
    PARTS_JSON,
    PART_FAMILY_RULES,
    _load_part_tables,
)

_PARTS_JSON = PARTS_JSON
_KNOWN_PART_HINTS = KNOWN_PART_HINTS
_DUAL_TRANSISTOR_PARTS = DUAL_TRANSISTOR_PARTS
_DISPLAY_CASE_PARTS = DISPLAY_CASE_PARTS
_PART_FAMILY_RULES = PART_FAMILY_RULES

__all__ = [
    "PARTS_JSON",
    "KNOWN_PART_HINTS",
    "DUAL_TRANSISTOR_PARTS",
    "DISPLAY_CASE_PARTS",
    "PART_FAMILY_RULES",
    "_PARTS_JSON",
    "_KNOWN_PART_HINTS",
    "_DUAL_TRANSISTOR_PARTS",
    "_DISPLAY_CASE_PARTS",
    "_PART_FAMILY_RULES",
    "_load_part_tables",
]
