"""Backward-compatible re-export facade for ``backend.recognition.wires`` tracing modules."""

from __future__ import annotations

from ..recognition.wires.body_masks import _build_comp_owner_image
from ..recognition.wires.net_naming import (
    _coalesce_net_segments,
    _emit_junctions_and_crossings,
    _extract_component_free_segments,
    _path_to_orthogonal_segments,
    _promote_border_exiting_leads,
    _promote_boundary_ports,
    _snap_run_centerline,
)
from ..recognition.wires.path_verifier import (
    _has_collinear_wire_support,
    _orig_gray_line_continuity,
    _verify_candidate_path,
)
from ..recognition.wires.schema import _DirectBridge, _LatticeGraph, _Terminal
from ..recognition.wires.terminal_seeding import (
    _port_probe_directions,
    _probe_port_exit_cells,
    _seed_all_terminals,
    _transistor_control_side,
    _transistor_max_step_out,
)
from ..recognition.wires.tracer import trace_pin_connectivity
from ..recognition.wires.voronoi_kruskal import (
    _build_two_layer_csr_graphs,
    _extract_voronoi_boundary_edges,
    _nodes_to_rcl,
    _reconstruct_node_path,
    _run_voronoi_kruskal_and_rescue,
)

__all__ = [
    "_DirectBridge",
    "_LatticeGraph",
    "_Terminal",
    "_build_comp_owner_image",
    "_build_two_layer_csr_graphs",
    "_coalesce_net_segments",
    "_emit_junctions_and_crossings",
    "_extract_component_free_segments",
    "_extract_voronoi_boundary_edges",
    "_has_collinear_wire_support",
    "_nodes_to_rcl",
    "_orig_gray_line_continuity",
    "_path_to_orthogonal_segments",
    "_port_probe_directions",
    "_probe_port_exit_cells",
    "_promote_border_exiting_leads",
    "_promote_boundary_ports",
    "_reconstruct_node_path",
    "_run_voronoi_kruskal_and_rescue",
    "_seed_all_terminals",
    "_snap_run_centerline",
    "_transistor_control_side",
    "_transistor_max_step_out",
    "_verify_candidate_path",
    "trace_pin_connectivity",
]
