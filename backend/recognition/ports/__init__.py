"""Modular external edge-port recognition package.

Acyclic intra-package DAG:
  - ``port_labels``: signal tag validation, port label normalization, local OCR, Voronoi matching
  - ``legacy_ports``: circular ring metrics and ablation-proven legacy pixel fallback detectors
  - ``nn_ports``: ``ExternalPort`` schema, exclusion checks, wire probing, NN-primary detection,
    and top-level ``detect_external_edge_ports`` orchestrator
"""

from __future__ import annotations

from .legacy_ports import measure_circular_interior_hollowness, sample_circular_ring_coverage
from .nn_ports import ExternalPort, detect_external_edge_ports

__all__ = [
    "ExternalPort",
    "detect_external_edge_ports",
    "measure_circular_interior_hollowness",
    "sample_circular_ring_coverage",
]
