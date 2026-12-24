"""Backward-compatible facade for external edge-pin / board-terminal port detection.

Canonical implementations live under ``backend/recognition/ports/``:
  - ``port_labels.py``: port label grammar, normalization, local OCR, and Voronoi matching
  - ``legacy_ports.py``: circular ring metrics and ablation-proven legacy pixel fallbacks
  - ``nn_ports.py``: ``ExternalPort``, exclusion geometry, wire probing, NN-primary detection,
    and ``detect_external_edge_ports``

Contains zero ``vision_model`` or ``cv_pipeline`` imports.
"""

from __future__ import annotations

from ..recognition.ports.legacy_ports import (
    _detect_circled_number_posts,
    _detect_terminal_post_candidates,
    _verify_circled_number_ring,
    _verify_hollow_ring,
    measure_circular_interior_hollowness,
    sample_circular_ring_coverage,
)
from ..recognition.ports.nn_ports import (
    ExternalPort,
    _dist_to_border_tracks,
    _element_exclusion_boxes,
    _gnd_exclusion_boxes,
    _is_solid_dot_not_hollow_post,
    _near_ic_perimeter_or_badge,
    _point_in_boxes,
    _point_near_gnd_box,
    _probe_terminal_wires,
    _resolve_symbol_px,
    detect_external_edge_ports,
)
from ..recognition.ports.port_labels import (
    _is_global_port_name,
    _is_rejected_component_token,
    _is_valid_signal_tag,
    _match_label_for_terminal,
    _normalize_port_label,
    _run_local_port_ocr,
    _sanitize_spice_label,
)

__all__ = [
    "ExternalPort",
    "detect_external_edge_ports",
    "measure_circular_interior_hollowness",
    "sample_circular_ring_coverage",
    "_detect_circled_number_posts",
    "_detect_terminal_post_candidates",
    "_dist_to_border_tracks",
    "_element_exclusion_boxes",
    "_gnd_exclusion_boxes",
    "_is_global_port_name",
    "_is_rejected_component_token",
    "_is_solid_dot_not_hollow_post",
    "_is_valid_signal_tag",
    "_match_label_for_terminal",
    "_near_ic_perimeter_or_badge",
    "_normalize_port_label",
    "_point_in_boxes",
    "_point_near_gnd_box",
    "_probe_terminal_wires",
    "_resolve_symbol_px",
    "_run_local_port_ocr",
    "_sanitize_spice_label",
    "_verify_circled_number_ring",
    "_verify_hollow_ring",
]
