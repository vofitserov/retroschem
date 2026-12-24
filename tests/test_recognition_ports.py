"""Unit and architecture tests for the modular ``backend/recognition/ports/`` package (Phase 3).

Covers:
  1. Strict acyclic intra-package DAG (``port_labels`` < ``legacy_ports`` < ``nn_ports`` < ``__init__``),
     zero forbidden legacy/pipeline imports, zero ``vision_model`` import inside
     ``backend/vector_decomp/external_ports.py``, and fresh-subprocess isolation (no eager
     ``onnxruntime`` / ``vision_model`` / ``pipeline`` loading).
  2. Backward-compatible facade parity & slimness for ``backend/vector_decomp/external_ports.py``.
  3. NN-primary external port detection, solid-dot/body exclusions, pre-OCR pruning of
     unconfirmed legacy rotary-switch / interior square-pad / near-edge FPs when NN is active,
     and preservation of ablation-proven rescues (border hollow ring, explicit ``TP`` test point,
     circled-number posts, and NN-zero fallback).
  4. Port label grammar, SPICE sanitization, and unique label disambiguation.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

import backend.recognition.ports as ports_pkg
from backend.recognition.ports import (
    ExternalPort,
    detect_external_edge_ports,
    legacy_ports,
    nn_ports,
    port_labels,
)
from backend.vector_decomp import external_ports as facade_mod
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vision_model.schema import EXT_PORT_CLASS_ID, VisionDetection, VisionKeypoint

REPO_ROOT = Path(__file__).resolve().parents[1]
PORTS_DIR = REPO_ROOT / "backend" / "recognition" / "ports"
FACADE_PATH = REPO_ROOT / "backend" / "vector_decomp" / "external_ports.py"


def _parse_imports(path: Path) -> List[Tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: List[Tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level
            mod = node.module or ""
            found.append((f"{prefix}{mod}", node.lineno))
            for alias in node.names:
                found.append((f"{prefix}{mod}.{alias.name}" if mod else f"{prefix}{alias.name}", node.lineno))
    return found


# ---------------------------------------------------------------------------
# 1. Strict Acyclic DAG, Zero vision_model in Facade, Subprocess Isolation
# ---------------------------------------------------------------------------


def test_ports_package_acyclic_dag_and_forbidden_imports() -> None:
    """Verify strict rank order ``port_labels < legacy_ports < nn_ports < __init__`` and clean boundaries."""
    rank = {
        "port_labels": 1,
        "legacy_ports": 2,
        "nn_ports": 3,
        "__init__": 4,
    }
    py_files = sorted(PORTS_DIR.glob("*.py"))
    assert {p.stem for p in py_files} == set(rank.keys())

    forbidden_always = (
        "cv_pipeline",
        "vector_decomp.layers",
        "vector_decomp.tiled_layered",
        "vector_decomp.ocr_annotator",
        "vector_decomp.electronics_ocr",
        "vector_decomp.external_ports",
        "vector_decomp.wire_repair",
        "recognition.pipeline",
        "recognition.stages",
        "recognition.tiling",
    )

    deps: Dict[str, Set[str]] = {k: set() for k in rank}
    for path in py_files:
        stem = path.stem
        imports = _parse_imports(path)
        for imp_str, lineno in imports:
            for bad in forbidden_always:
                assert bad not in imp_str, f"Forbidden import {imp_str!r} in ports/{path.name}:{lineno}"
            if stem != "nn_ports":
                assert "vision_model" not in imp_str, (
                    f"Only nn_ports.py may lazily import vision_model; found {imp_str!r} in {path.name}:{lineno}"
                )
            for other in rank:
                if other != stem and other != "__init__" and (
                    imp_str == f".{other}"
                    or imp_str.startswith(f".{other}.")
                    or imp_str.endswith(f".ports.{other}")
                ):
                    deps[stem].add(other)
                    assert rank[other] < rank[stem], (
                        f"Backwards DAG edge: {stem} (rank {rank[stem]}) -> {other} (rank {rank[other]})"
                    )

    assert deps["port_labels"] == set()
    assert deps["legacy_ports"] == {"port_labels"}
    assert deps["nn_ports"] == {"legacy_ports", "port_labels"}

    # Deferred in-function imports strictly limited to lazy OCR / neural-outline ML boundaries
    allowed_deferred = {
        ("port_labels", "_run_local_port_ocr", "backend.ocr.engine"),
        ("port_labels", "_run_local_port_ocr", "backend.ocr.electronics_ocr"),
        ("nn_ports", "_resolve_outline_tracks", "backend.vision_model.wire_field"),
    }
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        mod_target = (
                            sub.module
                            if isinstance(sub, ast.ImportFrom)
                            else ",".join(a.name for a in sub.names)
                        )
                        assert (path.stem, node.name, mod_target) in allowed_deferred, (
                            f"Unexpected deferred import {mod_target!r} in {path.name}:{node.name}"
                        )


def test_ports_import_is_isolated_in_fresh_subprocess() -> None:
    """Importing ``backend.recognition.ports`` must not eagerly pull onnxruntime, vision_model, or pipeline."""
    code = (
        "import sys; "
        "import backend.recognition.ports as p; "
        "bad = [m for m in sys.modules if any(k in m for k in ("
        "'onnxruntime', 'backend.vision_model', 'backend.cv_pipeline', "
        "'backend.vector_decomp.layers', 'backend.vector_decomp.tiled_layered', "
        "'backend.recognition.pipeline', 'backend.ocr.engine', 'backend.ocr.electronics_ocr'))]; "
        "assert not bad, f'Unexpected eagerly loaded modules: {bad}'; "
        "assert hasattr(p, 'ExternalPort') and hasattr(p, 'detect_external_edge_ports')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Backward-Compat Facade Slimness, Zero vision_model Import & Exact Identity
# ---------------------------------------------------------------------------


def test_external_ports_facade_slimness_zero_vision_import_and_parity() -> None:
    """``backend/vector_decomp/external_ports.py`` must stay slim, vision_model-free, and identity-exact."""
    facade_lines = FACADE_PATH.read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 95, f"external_ports.py facade should be slim (<=95 LOC), got {len(facade_lines)}"

    facade_imports = _parse_imports(FACADE_PATH)
    for imp_str, lineno in facade_imports:
        assert "vision_model" not in imp_str, f"vision_model import leaked into external_ports.py:{lineno}: {imp_str}"
        assert "cv_pipeline" not in imp_str, f"cv_pipeline import leaked into external_ports.py:{lineno}: {imp_str}"

    # Package public re-exports
    assert ports_pkg.ExternalPort is nn_ports.ExternalPort
    assert ports_pkg.detect_external_edge_ports is nn_ports.detect_external_edge_ports
    assert ports_pkg.sample_circular_ring_coverage is legacy_ports.sample_circular_ring_coverage
    assert ports_pkg.measure_circular_interior_hollowness is legacy_ports.measure_circular_interior_hollowness

    # Exact identity across facade -> canonical modules
    expected_map = {
        "ExternalPort": nn_ports.ExternalPort,
        "detect_external_edge_ports": nn_ports.detect_external_edge_ports,
        "_dist_to_border_tracks": nn_ports._dist_to_border_tracks,
        "_element_exclusion_boxes": nn_ports._element_exclusion_boxes,
        "_gnd_exclusion_boxes": nn_ports._gnd_exclusion_boxes,
        "_is_solid_dot_not_hollow_post": nn_ports._is_solid_dot_not_hollow_post,
        "_near_ic_perimeter_or_badge": nn_ports._near_ic_perimeter_or_badge,
        "_point_in_boxes": nn_ports._point_in_boxes,
        "_point_near_gnd_box": nn_ports._point_near_gnd_box,
        "_probe_terminal_wires": nn_ports._probe_terminal_wires,
        "_resolve_symbol_px": nn_ports._resolve_symbol_px,
        "sample_circular_ring_coverage": legacy_ports.sample_circular_ring_coverage,
        "measure_circular_interior_hollowness": legacy_ports.measure_circular_interior_hollowness,
        "_verify_hollow_ring": legacy_ports._verify_hollow_ring,
        "_verify_circled_number_ring": legacy_ports._verify_circled_number_ring,
        "_detect_terminal_post_candidates": legacy_ports._detect_terminal_post_candidates,
        "_detect_circled_number_posts": legacy_ports._detect_circled_number_posts,
        "_is_global_port_name": port_labels._is_global_port_name,
        "_is_rejected_component_token": port_labels._is_rejected_component_token,
        "_is_valid_signal_tag": port_labels._is_valid_signal_tag,
        "_match_label_for_terminal": port_labels._match_label_for_terminal,
        "_normalize_port_label": port_labels._normalize_port_label,
        "_run_local_port_ocr": port_labels._run_local_port_ocr,
        "_sanitize_spice_label": port_labels._sanitize_spice_label,
    }
    for sym, target in expected_map.items():
        assert getattr(facade_mod, sym) is target, f"Facade identity mismatch for {sym}"


# ---------------------------------------------------------------------------
# 3. NN-Primary Detection, Legacy Pruning, and Ablation-Proven Rescues
# ---------------------------------------------------------------------------


def _make_nn_ext_port(cx: float, cy: float, r: float = 12.0, conf: float = 0.88) -> VisionDetection:
    bx = int(round(cx - r))
    by = int(round(cy - r))
    bsz = max(8, int(round(2.0 * r)))
    return VisionDetection(
        class_id=EXT_PORT_CLASS_ID,
        comp_type="ext_port",
        bbox=(bx, by, bsz, bsz),
        cx=cx,
        cy=cy,
        confidence=conf,
        rotation="R0",
        keypoints=[VisionKeypoint("pin", cx, cy, 0.95)],
    )


def test_nn_primary_prunes_legacy_rotary_column_and_square_pad_while_keeping_rescues() -> None:
    """When NN ``vision_ext_ports`` is active:
      - NN port ``14`` fuses cleanly (``source="fused"``),
      - Missed hollow post ``25`` sitting on the module border is rescued,
      - Missed 1-wire hollow test point explicitly labeled ``TP`` is rescued,
      - Missed circled-number post ``8`` is rescued,
      - Unconfirmed interior rotary-switch column (3 hollow rings) and interior hollow
        ``square_pad`` are PRUNED (0 FPs!).
    """
    h, w = 640, 720
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Vertical border track at x=120 (supplied via border_tracks)
    # 1. NN-detected border post '14' at (120, 120)
    cv2.circle(gray, (120, 120), 10, 0, 2)
    cv2.line(gray, (130, 120), (260, 120), 0, 2)

    # 2. Missed border post '25' at (120, 240) -> rescued because on_border=True
    cv2.circle(gray, (120, 240), 10, 0, 2)
    cv2.line(gray, (130, 240), (260, 240), 0, 2)

    # 3. Missed 1-wire interior test point labeled 'TP' at (340, 160) -> rescued
    cv2.circle(gray, (340, 160), 10, 0, 2)
    cv2.line(gray, (350, 160), (450, 160), 0, 2)

    # 4. Missed circled-number post '8' at (340, 320) -> rescued via legacy circled-number detector
    cv2.circle(gray, (340, 320), 15, 0, 2)
    cv2.putText(gray, "8", (332, 327), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2, cv2.LINE_AA)
    cv2.line(gray, (355, 320), (460, 320), 0, 2)

    # 5. Unconfirmed legacy rotary-switch column (3 hollow circles at x=540, y=140/210/280) -> MUST BE PRUNED!
    for ry in (140, 210, 280):
        cv2.circle(gray, (540, ry), 10, 0, 2)
        cv2.line(gray, (550, ry), (660, ry), 0, 2)

    # 6. Unconfirmed interior hollow square pad at (540, 440) -> MUST BE PRUNED when NN is active!
    cv2.rectangle(gray, (530, 430), (550, 450), 0, 2)
    cv2.line(gray, (550, 440), (660, 440), 0, 2)

    # 7. Solid black wire junction dot at (240, 480) falsely proposed by NN -> MUST BE REJECTED!
    cv2.circle(gray, (240, 480), 10, 0, -1)
    cv2.line(gray, (160, 480), (320, 480), 0, 2)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)
    dotted_mask = np.zeros_like(binary)
    border_tracks = [("V", 120.0, 40.0, 560.0)]

    toks = [
        AnnotatedTextToken("14", "14", 82.0, 120.0, (70, 110, 24, 20), 0.96, "other"),
        AnnotatedTextToken("25", "25", 82.0, 240.0, (70, 230, 24, 20), 0.96, "other"),
        AnnotatedTextToken("TP", "TP", 302.0, 160.0, (290, 150, 24, 20), 0.96, "other"),
        AnnotatedTextToken("8", "8", 340.0, 320.0, (331, 310, 18, 20), 0.95, "other"),
        AnnotatedTextToken("2", "2", 506.0, 140.0, (498, 130, 16, 20), 0.95, "other"),
        AnnotatedTextToken("3", "3", 506.0, 210.0, (498, 200, 16, 20), 0.95, "other"),
        AnnotatedTextToken("4", "4", 506.0, 280.0, (498, 270, 16, 20), 0.95, "other"),
        AnnotatedTextToken("LO", "LO", 504.0, 440.0, (490, 430, 28, 20), 0.95, "other"),
    ]
    vision_dets = [
        _make_nn_ext_port(120.0, 120.0, r=12.0, conf=0.91),
        _make_nn_ext_port(240.0, 480.0, r=12.0, conf=0.85),  # solid dot FP -> rejected
    ]

    ports = detect_external_edge_ports(
        gray,
        binary,
        elements=[],
        ocr_tokens=toks,
        dotted_mask=dotted_mask,
        border_tracks=border_tracks,
        vision_ext_ports=vision_dets,
        enable_local_ocr=False,
    )

    by_label = {p.label_name: p for p in ports}
    assert "PIN_14" in by_label and by_label["PIN_14"].source == "fused"
    assert "PIN_25" in by_label and by_label["PIN_25"].source == "deterministic"
    assert "TP" in by_label and by_label["TP"].source == "deterministic"
    assert "PIN_8" in by_label and by_label["PIN_8"].pin_number == "8"

    # Rotary switch column (x=540, y=140/210/280), interior square pad (540, 440), and solid dot (240, 480) pruned!
    for p in ports:
        assert not (abs(p.center_x - 540.0) <= 20.0), f"Legacy FP leaked in NN-primary mode: {p}"
        assert math.hypot(p.center_x - 240.0, p.center_y - 480.0) > 20.0, f"Solid dot leaked: {p}"
    assert len(ports) == 4, f"Expected exactly 4 ports, got {ports}"


def test_nn_zero_fallback_recovers_legacy_strip_and_square_pad() -> None:
    """When ``vision_ext_ports`` is empty/None, isolated legacy fallback recovers 1-wire strips and square pads."""
    h, w = 420, 480
    gray = np.full((h, w), 255, dtype=np.uint8)

    # 2-post collinear 1-wire strip at x=160 (y=120, 220) + square pad at (160, 320)
    for py in (120, 220):
        cv2.circle(gray, (160, py), 12, 0, 2)
        cv2.line(gray, (172, py), (320, py), 0, 2)
    cv2.rectangle(gray, (150, 310), (170, 330), 0, 2)
    cv2.line(gray, (170, 320), (320, 320), 0, 2)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)
    toks = [
        AnnotatedTextToken("300", "300", 110.0, 120.0, (92, 110, 36, 20), 0.96, "other"),
        AnnotatedTextToken("G", "G", 115.0, 220.0, (105, 210, 20, 20), 0.96, "other"),
        AnnotatedTextToken("N901", "N901", 96.0, 320.0, (70, 310, 52, 20), 0.96, "other"),
    ]
    ports = detect_external_edge_ports(
        gray,
        binary,
        elements=[],
        ocr_tokens=toks,
        dotted_mask=np.zeros_like(binary),
        border_tracks=[("V", 160.0, 60.0, 380.0)],
        vision_ext_ports=[],
        enable_local_ocr=False,
    )
    labels = {p.label_name for p in ports}
    assert {"ANT_300", "G", "N901"}.issubset(labels), f"Legacy fallback missed ports: {ports}"
    sq = next(p for p in ports if p.label_name == "N901")
    assert sq.kind == "square_pad"


def test_nn_primary_rejects_ports_inside_component_or_ic_boxes() -> None:
    """NN ``ext_port`` detections overlapping component bodies or IC perimeters are rejected."""
    gray = np.full((320, 400), 255, dtype=np.uint8)
    cv2.circle(gray, (150, 160), 10, 0, 2)
    cv2.line(gray, (160, 160), (260, 160), 0, 2)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    ic_el = DetectedElement(
        id="ic1", comp_type="ic", bbox=(120, 120, 80, 80), cx=160.0, cy=160.0, rotation="R0"
    )
    ports = detect_external_edge_ports(
        gray,
        binary,
        elements=[ic_el],
        ocr_tokens=[],
        dotted_mask=np.zeros_like(binary),
        border_tracks=[],
        vision_ext_ports=[_make_nn_ext_port(150.0, 160.0)],
        enable_local_ocr=False,
    )
    assert ports == []


# ---------------------------------------------------------------------------
# 4. Port Labels & SPICE Disambiguation
# ---------------------------------------------------------------------------


def test_port_labels_helpers_and_spice_disambiguation() -> None:
    """Verify ``port_labels`` helpers and ``ExternalPort`` element/net-flag conversion."""
    assert port_labels._is_tp_token_text("TP") is True
    assert port_labels._is_tp_token_text("T.P. 31") is True
    assert port_labels._is_tp_token_text("TP4") is True
    assert port_labels._is_tp_token_text("PIN_10") is False
    assert port_labels._sanitize_spice_label("AM-EXT") == "AM_EXT"
    assert port_labels._sanitize_spice_label("+B1") == "+B1"
    assert port_labels._is_valid_signal_tag("S.MET") is True
    assert port_labels._is_valid_signal_tag("OHM") is False
    assert port_labels._is_global_port_name("+B1") is True
    assert port_labels._is_global_port_name("FM") is False

    ep = ExternalPort(
        x=130.0,
        y=120.0,
        pin_number="25",
        label_name="PIN_25",
        base_label="PIN_25",
        edge_side="L",
        wire_dir="R",
        confidence=0.94,
        center_x=120.0,
        center_y=120.0,
        radius=10.0,
        source="fused",
    )
    el = ep.to_detected_element(idx=3)
    assert el.id == "ext_port_3" and el.comp_type == "ext_port" and el.refdes == "PIN_25"
    assert len(el.ports) == 1 and el.ports[0]["name"] == "1"
    nf = ep.to_net_flag_dict()
    assert nf["name"] == "PIN_25" and nf["is_external_port"] is True and nf["is_ground"] is False
