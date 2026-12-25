"""Unit and parity tests for `backend/recognition/report/` (Phase 1a).

Verifies:
  1. Strict read-only DAG boundary (AST + fresh-subprocess import isolation).
  2. Byte-for-byte / exact deep-equality parity against legacy reporting functions in
     `layers.py`, `cv_pipeline.py`, and `tiled_layered.py` so Wave 1b delegation is
     guaranteed drop-in safe.
  3. Unified `build_recognition_meta`, `build_tiling_stats` placeholder audit
     (preserving the 6 test-asserted zero invariants and omitting the 7 dead
     seam-stitching placeholders), Phase 1 observability slots (`config`, `degraded`,
     `stage_timings_s`), and `build_schematic_model` / `build_detected_modules`.
"""

from __future__ import annotations

import ast
import copy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest

from backend.common.geometry import encode_png_b64 as common_encode_png_b64
from backend.recognition.report import (
    build_diagnostic_previews as legacy_build_diagnostic_previews,
    encode_png_b64 as cv_encode_png_b64,
)
from backend.fullres_previews import _parse_vector_svg
from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from backend.ocr.classify import classify_token_category as legacy_classify_token_category
from backend.recognition.report import (
    OMITTED_DEAD_TILING_PLACEHOLDERS,
    PIPELINE_ORDER,
    PRESERVED_ZERO_TILING_FIELDS,
    RecognitionMetaInputs,
    TilingStatsInputs,
    build_background_items,
    build_compact_vector_svg,
    build_detected_modules,
    build_diagnostic_previews,
    build_layered_decomposition_meta,
    build_layers_catalog,
    build_layers_meta,
    build_quality_warning,
    build_recognition_meta,
    build_schematic_model,
    build_sheet_previews,
    build_tiled_layers_meta,
    build_tiling_stats,
    build_vector_summary,
    classify_token_category,
    encode_png_b64,
    format_schematic_title,
    net_sort_key,
    populate_diagnostic_vector_graph,
    render_layer_previews,
    serialize_external_ports,
    serialize_ocr_tokens,
)
from backend.recognition.ports.nn_ports import ExternalPort
from backend.recognition.report import (
    net_sort_key as legacy_net_sort_key,
    populate_diagnostic_vector_graph as legacy_populate_diagnostic_vector_graph,
    build_layers_catalog as legacy_build_layers_catalog,
    render_layer_previews as legacy_render_layer_previews,
)
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s3_components import ComponentsLayer, JunctionPoint
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import LineLayer
from backend.recognition.core.vector_graph import (
    AnnotatedTextToken,
    VecSegment,
    VectorGraph,
)
from backend.recognition.core import (
    DEFAULT_GRID_OFFSET as TILED_OFFSET,
    Element,
    IcInfo,
    Pin,
    PolarityInfo,
)
from backend.recognition.report import (
    build_compact_vector_svg as legacy_build_compact_vector_svg,
    build_detected_modules as legacy_build_detected_modules,
    build_tiled_layers_meta as legacy_build_layers_meta,
    build_sheet_previews as legacy_build_sheet_previews,
)
from backend.recognition.wires.schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
)
from backend.vintage_library import snap_to_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = REPO_ROOT / "backend" / "recognition" / "report"


# ---------------------------------------------------------------------------
# Synthetic Fixtures
# ---------------------------------------------------------------------------


def _make_synthetic_scene() -> Dict[str, Any]:
    """Build a rich, deterministic synthetic schematic fixture covering all visual/catalog paths."""
    h, w = 240, 320
    bgr = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.line(bgr, (20, 60), (280, 60), (0, 0, 0), 2)
    cv2.line(bgr, (140, 20), (140, 200), (0, 0, 0), 2)
    cv2.rectangle(bgr, (60, 46), (110, 74), (0, 0, 0), 2)
    cv2.rectangle(bgr, (180, 42), (240, 88), (0, 0, 0), 2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    dotted_mask = np.zeros((h, w), dtype=np.uint8)
    dotted_mask[180:184, 30:270] = 255

    text_mask = np.zeros((h, w), dtype=np.uint8)
    text_mask[24:38, 62:98] = 255
    no_text_binary = binary.copy()
    no_text_binary[text_mask > 0] = 0
    no_text_gray = gray.copy()
    no_text_gray[text_mask > 0] = 255

    tokens = [
        AnnotatedTextToken(
            text="R1",
            raw_text="R1",
            cx=78.0,
            cy=30.0,
            bbox=(62, 22, 32, 16),
            score=0.96,
            role="refdes",
            comp_hint="res",
            assigned_element_id="el_r1",
            direction="H",
            angle_deg=0.0,
            category="refdes",
        ),
        AnnotatedTextToken(
            text="10k",
            raw_text="10K",
            cx=78.0,
            cy=90.0,
            bbox=(64, 82, 30, 14),
            score=0.91,
            role="value",
            comp_hint="res",
            assigned_element_id="el_r1",
            direction="V",
            angle_deg=90.0,
            category="nominal_value",
        ),
        AnnotatedTextToken(
            text="2SC945",
            raw_text="2SC945",
            cx=210.0,
            cy=110.0,
            bbox=(185, 102, 50, 14),
            score=0.88,
            role="part_number",
            comp_hint="npn",
            assigned_element_id=None,
            direction="V_DOWN",
            angle_deg=270.0,
            category="transistor_code",
        ),
        AnnotatedTextToken(
            text="VCC",
            raw_text="VCC",
            cx=150.0,
            cy=24.0,
            bbox=(136, 16, 28, 14),
            score=0.94,
            role="net",
            comp_hint=None,
            assigned_element_id=None,
            direction="H",
            angle_deg=0.0,
            category="voltage_point",
        ),
    ]

    el_r1 = Element(
        id="el_r1",
        comp_type="res",
        bbox=(60, 46, 50, 28),
        cx=85.0,
        cy=60.0,
        rotation="R90",
        confidence=0.93,
        pins=[
            Pin(name="p0", x=60.0, y=60.0, source="vision"),
            Pin(name="p1", x=110.0, y=60.0, source="vision"),
        ],
        vector_evidence={"source": "vision"},
        refdes="R1",
        value="10k",
    )
    el_c1 = Element(
        id="el_c1",
        comp_type="polcap",
        bbox=(120, 110, 32, 44),
        cx=136.0,
        cy=132.0,
        rotation="R0",
        confidence=0.89,
        pins=[
            Pin(name="+", x=136.0, y=110.0, source="vector"),
            Pin(name="-", x=136.0, y=154.0, source="vector"),
        ],
        refdes="C1",
        value="47u",
        polarity=PolarityInfo(
            plus_mark={"x": 124.0, "y": 114.0, "side": "T", "bbox": [118, 108, 12, 12], "confidence": 0.92},
            positive_terminal_side="T",
        ),
    )
    el_ic1 = Element(
        id="el_ic1",
        comp_type="ic",
        bbox=(180, 42, 60, 46),
        cx=210.0,
        cy=65.0,
        rotation="R0",
        confidence=0.95,
        pins=[],
        refdes="IC1",
        part_number="HA1137",
        ic=IcInfo(
            ic_pins=[
                Pin(pin="1", x=180.0, y=54.0, side="L", connected=True, net="N1"),
                Pin(pin="2", x=240.0, y=54.0, side="R", connected=True, net="OUT"),
                Pin(pin="3", x=210.0, y=42.0, side="T", connected=True, net="VCC"),
                Pin(pin="4", x=210.0, y=88.0, side="B", connected=False, net="0"),
            ]
        ),
    )
    el_vr1 = Element(
        id="el_vr1",
        comp_type="varres",
        bbox=(20, 120, 34, 40),
        cx=37.0,
        cy=140.0,
        rotation="R0",
        confidence=0.81,
        pins=[Pin(name="p0", x=37.0, y=120.0), Pin(name="p1", x=37.0, y=160.0)],
        refdes="VR1",
        value="50k",
        variable_symbol=True,
    )
    el_vc1 = Element(
        id="el_vc1",
        comp_type="varcap",
        bbox=(62, 125, 30, 34),
        cx=77.0,
        cy=142.0,
        rotation="R0",
        confidence=0.72,
        pins=[Pin(name="p0", x=77.0, y=125.0)],
    )
    el_xt1 = Element(
        id="el_xt1",
        comp_type="crystal",
        bbox=(250, 120, 32, 30),
        cx=266.0,
        cy=135.0,
        rotation="R0",
        confidence=0.86,
        pins=[],
        refdes="X1",
    )
    el_ant = Element(
        id="el_ant",
        comp_type="antenna",
        bbox=(12, 18, 22, 24),
        cx=23.0,
        cy=30.0,
        rotation="R0",
        confidence=0.84,
        pins=[],
    )
    el_ind = Element(
        id="el_ind",
        comp_type="ind",
        bbox=(252, 46, 26, 36),
        cx=265.0,
        cy=64.0,
        rotation="R0",
        confidence=0.82,
        pins=[],
    )
    el_d1 = Element(
        id="el_d1",
        comp_type="diode",
        bbox=(184, 130, 36, 22),
        cx=202.0,
        cy=141.0,
        rotation="R0",
        confidence=0.68,
        pins=[],
    )
    el_gnd = Element(
        id="el_gnd",
        comp_type="gnd",
        bbox=(126, 190, 28, 18),
        cx=140.0,
        cy=199.0,
        rotation="R0",
        confidence=0.91,
        pins=[Pin(name="1", x=140.0, y=190.0)],
    )

    elements = [el_r1, el_c1, el_ic1, el_vr1, el_vc1, el_xt1, el_ant, el_ind, el_d1]
    grounds = [el_gnd]

    trace_result = GraphTraceResult(
        element_pin_nets={"el_r1": {"1": "IN", "2": "N1"}, "el_c1": {"+": "N1", "-": "0"}},
        comp_touches={
            0: [PinTouch(x=60.0, y=60.0, net_name="IN", port_name="1")],
            1: [PinTouch(x=136.0, y=154.0, net_name="0", side="B")],
        },
        traced_segments=[
            TraceSegment(id=0, orient="H", x1=20.0, y1=60.0, x2=60.0, y2=60.0, hw=1.2, net_name="IN"),
            TraceSegment(id=1, orient="H", x1=110.0, y1=60.0, x2=180.0, y2=60.0, hw=1.5, net_name="N1"),
            TraceSegment(id=2, orient="V", x1=140.0, y1=60.0, x2=140.0, y2=190.0, hw=1.1, net_name="0"),
            TraceSegment(id=3, orient="H", x1=240.0, y1=54.0, x2=290.0, y2=54.0, hw=1.0, net_name="OUT"),
        ],
        traced_junctions=[
            TracedJunction(x=140.0, y=60.0, degree=3, net_name="N1", source="dot_img"),
            TracedJunction(x=140.0, y=140.0, degree=3, net_name="0", source="tee"),
        ],
        traced_crossings=[
            TracedCrossing(x=200.0, y=100.0, h_net="N1", v_net="VCC", source="yolo_crossing"),
        ],
        valid_gnd_elements=[el_gnd],
        comp_elements=elements,
        net_to_comp_indices={"IN": {0}, "N1": {0, 1, 2}, "0": {1, 2}, "OUT": {2}, "N10": {3}},
        repair_stats={"dangling_tips_remaining": 0, "floating_segments_dropped": 1},
        dotted_counts={"dotted": 0, "dashed": 0, "dash_dot": 0, "neural_outline": 2},
    )

    components = [
        ComponentModel(
            id="c_r1",
            refdes="R1",
            type="res",
            value="10k",
            x=128,
            y=112,
            rotation="R90",
            confidence=0.93,
            source_bbox=[60, 46, 50, 28],
            annotations={"refdes_source": "ocr", "ports": [p.to_dict() for p in el_r1.pins]},
        ),
        ComponentModel(
            id="c_c1",
            refdes="C1",
            type="polcap",
            value="47u",
            x=176,
            y=176,
            rotation="R0",
            confidence=0.89,
            source_bbox=[120, 110, 32, 44],
            annotations={
                "refdes_source": "ocr",
                "plus_mark": copy.deepcopy(el_c1.polarity.plus_mark) if el_c1.polarity else None,
                "positive_terminal_side": "T",
            },
        ),
        ComponentModel(
            id="c_ic1",
            refdes="IC1",
            type="ic",
            value="HA1137",
            model="HA1137",
            part_number="HA1137",
            x=256,
            y=112,
            rotation="R0",
            confidence=0.95,
            source_bbox=[180, 42, 60, 46],
            annotations={
                "refdes_source": "ocr",
                "ic_pins": [p.to_dict() for p in (el_ic1.ic.ic_pins or [])] if el_ic1.ic else [],
            },
        ),
        ComponentModel(
            id="c_vr1",
            refdes="",
            type="varres",
            value="50k",
            x=80,
            y=192,
            rotation="R0",
            confidence=0.81,
            source_bbox=[20, 120, 34, 40],
            annotations={"refdes_source": "none", "variable_symbol": True},
        ),
        ComponentModel(
            id="c_ep1",
            refdes="PIN_14",
            type="ext_port",
            value="14",
            x=64,
            y=112,
            rotation="R0",
            confidence=0.9,
            source_bbox=[10, 50, 20, 20],
            annotations={"pin_number": "14", "edge_side": "L", "kind": "terminal_post", "port_label": "PIN_14"},
        ),
    ]
    wires = [
        WireModel(id="w1", x1=64, y1=112, x2=128, y2=112),
        WireModel(id="w2", x1=128, y1=112, x2=256, y2=112),
        WireModel(id="w3", x1=176, y1=112, x2=176, y2=240),
    ]
    junctions = [JunctionModel(x=176, y=112)]
    labels = [NetLabelModel(id="l1", name="0", x=176, y=240)]
    notes = [TextNoteModel(id="n1", text="2SC945", x=256, y=160, is_spice=False)]

    ext_ports = [
        ExternalPort(
            x=20.0,
            y=60.0,
            pin_number="14",
            label_name="PIN_14",
            edge_side="L",
            wire_dir="R",
            confidence=0.9,
            kind="terminal_post",
            center_x=18.0,
            center_y=60.0,
            radius=9.0,
        )
    ]
    plus_marks = [
        {"element_id": "el_c1", "x": 124.0, "y": 114.0, "bbox": [118, 108, 12, 12], "side": "T", "confidence": 0.92},
        # Standalone plus mark further than 8px away
        {"element_id": "el_other", "comp_id": "c_other", "refdes": "C99", "x": 260.0, "y": 170.0, "side": "L", "confidence": 0.87},
    ]

    border_segs = [
        VecSegment(id=0, x1=30.0, y1=182.0, x2=270.0, y2=182.0, length=240.0, angle_deg=0.0, orient="H", role="border"),
    ]
    bg_layer = BackgroundLayer(
        orig_gray=gray,
        orig_binary=binary,
        orig_bgr=bgr,
        dotted_mask=dotted_mask,
        dotted_tracks=[("H", 182.0, 30.0, 270.0), ("V", 290.0, 40.0, 180.0)],
        border_segments=border_segs,
        counts_by_kind={"dotted": 0, "dashed": 0, "dash_dot": 0, "neural_outline": 2},
        healed_intersections=1,
        stroke_width=2.1,
        neural_outlines_used=True,
    )
    text_layer = TextLayer(
        tokens=tokens,
        text_mask=text_mask,
        no_text_binary=no_text_binary,
        no_text_gray=no_text_gray,
        no_text_bgr=bgr,
        healed_intersections=2,
        counts_by_category={"refdes": 1, "nominal_value": 1, "transistor_code": 1, "voltage_point": 1},
        counts_by_direction={"H": 2, "V": 1, "V_DOWN": 1},
    )
    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.1)
    comp_layer = ComponentsLayer(
        vector_graph=vg,
        elements=elements,
        grounds=grounds,
        dot_junctions=[JunctionPoint(x=140.0, y=60.0, kind="dot", confidence=0.95, source="fused")],
        t_junctions=[JunctionPoint(x=140.0, y=140.0, kind="tee", confidence=0.82, source="vector")],
        plain_crossings=[JunctionPoint(x=200.0, y=100.0, kind="crossing", confidence=0.90, source="vision")],
        external_ports=ext_ports,
        plus_marks=plus_marks,
        plus_junctions_suppressed=1,
        fusion_stats={"vision_active": True, "text_ghosts_suppressed": 2},
    )
    line_layer = LineLayer(
        components=components,
        comp_elements=elements[: len(components)],
        wires=wires,
        junctions=junctions,
        labels=labels,
        trace_result=trace_result,
        grid_scale=1.0,
        offset_x=48.0,
        offset_y=48.0,
        px_to_sch=lambda px, py: (snap_to_grid(px + 48.0), snap_to_grid(py + 48.0)),
    )
    decomp = SimpleNamespace(
        background=bg_layer,
        text=text_layer,
        components=comp_layer,
        lines=line_layer,
        labeled_components=components,
        labels=labels,
        notes=notes,
        labeling_stats={
            "refdes_assigned": 3,
            "labeled_refdes": 3,
            "unlabeled_refdes": 1,
            "values_assigned": 3,
            "part_numbers_assigned": 1,
            "types_refined": 1,
            "tokens_used": 2,
            "tokens_total": 4,
            "notes_emitted": 1,
        },
    )
    return {
        "bgr": bgr,
        "gray": gray,
        "binary": binary,
        "dotted_mask": dotted_mask,
        "tokens": tokens,
        "elements": elements,
        "grounds": grounds,
        "trace_result": trace_result,
        "components": components,
        "wires": wires,
        "junctions": junctions,
        "labels": labels,
        "notes": notes,
        "ext_ports": ext_ports,
        "plus_marks": plus_marks,
        "vg": vg,
        "decomp": decomp,
    }


# ---------------------------------------------------------------------------
# 1. Strict DAG & Isolation Tests
# ---------------------------------------------------------------------------


def test_report_package_obeys_strict_dag_ast():
    """No file in `backend/recognition/report/` may import pipeline/stage/OCR/vision algorithm modules."""
    forbidden_substrings = (
        "cv_pipeline",
        "vector_decomp",
        "layers",
        "tiled_layered",
        "stages",
        "pipeline",
        "backend.ocr",
        "vision_model",
        "external_ports",
        "graph_tracer",
        "wire_tracer",
        "grid_router",
        "ocr_annotator",
    )
    py_files = sorted(REPORT_DIR.glob("*.py"))
    assert [p.name for p in py_files] == [
        "__init__.py",
        "catalog.py",
        "meta.py",
        "modules.py",
        "overlay_draw.py",
        "previews.py",
        "schematic.py",
        "vectorizer.py",
    ]

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_substrings:
                        assert bad not in alias.name, f"{path.name} imports forbidden module {alias.name!r}"
                    if path.name == "overlay_draw.py":
                        assert not alias.name.startswith("backend"), (
                            f"overlay_draw.py must not depend on backend.* ({alias.name!r})"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_substrings:
                    assert bad not in mod, f"{path.name} imports from forbidden module {mod!r}"
                if path.name == "overlay_draw.py":
                    assert not mod.startswith("backend") and node.level == 0, (
                        f"overlay_draw.py must not depend on backend.* ({mod!r})"
                    )

        # Strict report DAG: zero deferred in-function imports in overlay_draw, previews, modules & vectorizer
        if path.name in ("overlay_draw.py", "previews.py", "modules.py", "vectorizer.py"):
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for inner in ast.walk(fn):
                        assert not isinstance(inner, (ast.Import, ast.ImportFrom)), (
                            f"{path.name}:{fn.name} contains a forbidden deferred in-function import"
                        )


def test_fullres_previews_cold_import_skips_overlay_draw_and_cv():
    """Importing `backend.fullres_previews` must never eagerly load cv2/numpy/PIL/report/overlay_draw."""
    code = (
        "import sys; "
        "import backend.fullres_previews as fp; "
        "forbidden = ('cv2', 'numpy', 'PIL', 'backend.recognition.report', "
        "'backend.recognition.report.overlay_draw', 'backend.recognition.pipeline', 'backend.vision_model'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Cold import of fullres_previews eagerly loaded: {loaded}'; "
        "assert len(fp.VALID_LAYERS) == 10"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_report_import_is_isolated_in_fresh_subprocess():
    """Importing `backend.recognition.report` in a clean interpreter must not pull in pipeline/OCR/vision."""
    code = (
        "import sys; "
        "import backend.recognition.report as r; "
        "loaded = [m for m in sys.modules if any(b in m for b in ("
        "'backend.cv_pipeline', 'backend.vector_decomp', "
        "'backend.ocr', 'backend.vision_model'))]; "
        "assert not loaded, f'Unexpected imports loaded: {loaded}'; "
        "assert len(r.__all__) >= 20"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Previews & Vector SVG Parity Tests
# ---------------------------------------------------------------------------


def test_encode_png_b64_identity_and_parity():
    assert encode_png_b64 is common_encode_png_b64
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[8:24, 12:36] = (45, 145, 255)
    got = encode_png_b64(img)
    assert got.startswith("data:image/png;base64,")
    assert got == cv_encode_png_b64(img)


def test_populate_diagnostic_vector_graph_parity():
    scene = _make_synthetic_scene()
    all_els = list(scene["elements"]) + list(scene["grounds"])

    vg_new = VectorGraph(width=320, height=240, avg_stroke_width=2.1)
    vg_old = VectorGraph(width=320, height=240, avg_stroke_width=2.1)

    ret = populate_diagnostic_vector_graph(vg_new, scene["trace_result"], all_els)
    legacy_populate_diagnostic_vector_graph(vg_old, scene["trace_result"], all_els)

    assert ret is vg_new
    assert vg_new.wire_segments == vg_old.wire_segments
    assert vg_new.segments == vg_old.segments
    assert vg_new.junctions == vg_old.junctions
    assert vg_new.rects == vg_old.rects
    assert vg_new.to_summary_dict() == vg_old.to_summary_dict()
    assert vg_new.to_svg() == vg_old.to_svg()


def test_render_layer_previews_exact_parity_decomp_and_explicit_kwargs():
    scene = _make_synthetic_scene()
    decomp = scene["decomp"]

    expected = legacy_render_layer_previews(decomp)
    got_from_decomp = render_layer_previews(decomp)
    assert got_from_decomp == expected
    assert set(got_from_decomp.keys()) == {
        "layer_background",
        "layer_text",
        "layer_text_removed",
        "layer_components",
        "layer_lines",
    }

    # Explicit read-only kwargs (without a LayeredDecomposition object) must produce identical PNG bytes
    got_from_kwargs = render_layer_previews(
        orig_gray=decomp.background.orig_gray,
        orig_binary=decomp.background.orig_binary,
        dotted_mask=decomp.background.dotted_mask,
        text_mask=decomp.text.text_mask,
        no_text_gray=decomp.text.no_text_gray,
        no_text_binary=decomp.text.no_text_binary,
        ocr_tokens=decomp.text.tokens,
        elements=decomp.components.all_elements,
        plus_marks=decomp.components.plus_marks,
        dot_junctions=decomp.components.dot_junctions,
        t_junctions=decomp.components.t_junctions,
        plain_crossings=decomp.components.plain_crossings,
        external_ports=decomp.components.external_ports,
        trace_result=decomp.lines.trace_result,
    )
    assert got_from_kwargs == expected

    # Duck-typed dicts/tuples for junctions & external ports must also produce identical PNGs
    got_from_dicts = render_layer_previews(
        orig_gray=decomp.background.orig_gray,
        orig_binary=decomp.background.orig_binary,
        dotted_mask=decomp.background.dotted_mask,
        text_mask=decomp.text.text_mask,
        no_text_gray=decomp.text.no_text_gray,
        no_text_binary=decomp.text.no_text_binary,
        ocr_tokens=decomp.text.tokens,
        elements=decomp.components.all_elements,
        plus_marks=decomp.components.plus_marks,
        dot_junctions=[(j.x, j.y) for j in decomp.components.dot_junctions],
        t_junctions=[j.to_dict() for j in decomp.components.t_junctions],
        plain_crossings=[c.to_dict() for c in decomp.components.plain_crossings],
        external_ports=[
            {
                "x": ep.x,
                "y": ep.y,
                "center_x": ep.center_x,
                "center_y": ep.center_y,
                "radius": ep.radius,
                "label_name": ep.label_name,
            }
            for ep in decomp.components.external_ports
        ],
        trace_result=decomp.lines.trace_result,
    )
    assert got_from_dicts == expected

    with pytest.raises(ValueError):
        render_layer_previews()

    # Also verify `lines=None` (skip_layer4=True path) matches legacy exactly
    decomp_no_lines = copy.copy(decomp)
    decomp_no_lines.lines = None
    assert render_layer_previews(decomp_no_lines) == legacy_render_layer_previews(decomp_no_lines)


def test_build_diagnostic_previews_exact_parity():
    scene = _make_synthetic_scene()
    all_els = list(scene["elements"]) + list(scene["grounds"])
    populate_diagnostic_vector_graph(scene["vg"], scene["trace_result"], all_els)

    yolo_juncs = [(142.0, 62.0, 0.91)]
    yolo_cross = [(202.0, 102.0, 0.88)]

    expected = legacy_build_diagnostic_previews(
        scene["bgr"],
        scene["gray"],
        scene["binary"],
        scene["vg"],
        all_els,
        scene["tokens"],
        trace_result=scene["trace_result"],
        yolo_junctions=yolo_juncs,
        yolo_crossings=yolo_cross,
        plus_marks=scene["plus_marks"],
    )
    got = build_diagnostic_previews(
        scene["bgr"],
        scene["gray"],
        scene["binary"],
        scene["vg"],
        all_els,
        scene["tokens"],
        trace_result=scene["trace_result"],
        yolo_junctions=yolo_juncs,
        yolo_crossings=yolo_cross,
        plus_marks=scene["plus_marks"],
    )
    assert got == expected
    assert set(got.keys()) == {"original", "preprocessed", "vectors", "wires", "detections"}

    # Fallback path with trace_result=None (uses vg.wire_segments and vg.junctions)
    expected_no_tr = legacy_build_diagnostic_previews(
        scene["bgr"], scene["gray"], scene["binary"], scene["vg"], all_els, scene["tokens"]
    )
    got_no_tr = build_diagnostic_previews(
        scene["bgr"], scene["gray"], scene["binary"], scene["vg"], all_els, scene["tokens"]
    )
    assert got_no_tr == expected_no_tr


def test_build_sheet_previews_exact_parity():
    scene = _make_synthetic_scene()
    ncb = [(10, 10, 40, 40)]

    for mask in (None, scene["dotted_mask"]):
        expected = legacy_build_sheet_previews(
            scene["bgr"],
            scene["components"],
            scene["wires"],
            scene["junctions"],
            scene["tokens"],
            ncb,
            RS=1.25,
            max_side=200,
            dotted_preview_mask=mask,
        )
        got = build_sheet_previews(
            scene["bgr"],
            scene["components"],
            scene["wires"],
            scene["junctions"],
            scene["tokens"],
            ncb,
            RS=1.25,
            max_side=200,
            dotted_preview_mask=mask,
        )
        assert got == expected
        assert len(got) == 10


def test_build_compact_vector_svg_exact_parity_and_parseable():
    scene = _make_synthetic_scene()
    expected = legacy_build_compact_vector_svg(
        320, 240, scene["wires"], scene["components"], scene["junctions"], RS=1.25
    )
    got = build_compact_vector_svg(
        320, 240, scene["wires"], scene["components"], scene["junctions"], RS=1.25
    )
    assert got == expected
    assert got.startswith("<svg ") and got.endswith("</svg>")

    parsed = _parse_vector_svg(got, 320, 240)
    assert len(parsed.wire_lines) == len(scene["wires"])
    assert len(parsed.rects) == len(scene["components"])
    assert len(parsed.junctions) == len(scene["junctions"])


# ---------------------------------------------------------------------------
# 3. Catalog & Layers Meta Parity Tests
# ---------------------------------------------------------------------------


def test_net_sort_key_and_classify_token_category_parity():
    names = ["N12", "N2", "VCC", "0", "GND", "EARTH", "IN", "N1", "OUT", "N100", "BIAS"]
    assert sorted(names, key=net_sort_key) == sorted(names, key=legacy_net_sort_key)

    samples = [
        ("2SC945A", "part_number", "npn"),
        ("HA1138", "part_number", "ic"),
        ("OPA2134", "part_number", "opamp"),
        ("1S2473", "part_number", "diode"),
        ("4.7k", "value", "res"),
        ("+12V", "value", "voltage"),
        ("R105", "refdes", "res"),
        ("Q1, Q2", "multi_refdes", "npn"),
        ("+B", "net", None),
        ("VIN", "net", None),
        ("GND", "net", "gnd"),
        ("-30V", "other", None),
        ("14", "other", None),
        ("POWER AMP", "other", None),
    ]
    for txt, role, hint in samples:
        tok = AnnotatedTextToken(
            text=txt, raw_text=txt, cx=10.0, cy=10.0, bbox=(0, 0, 20, 10), score=0.9, role=role, comp_hint=hint
        )
        assert classify_token_category(tok) == legacy_classify_token_category(tok)


def test_build_layers_catalog_and_single_tile_meta_exact_parity():
    scene = _make_synthetic_scene()
    decomp = scene["decomp"]

    # 1. Direct `build_layers_catalog` parity
    bg_items = build_background_items(
        border_segments=decomp.background.border_segments,
        dotted_tracks=decomp.background.dotted_tracks,
        neural_outlines_used=decomp.background.neural_outlines_used,
    )
    common_kwargs = dict(
        bg_summary=decomp.background.to_summary_dict(),
        bg_items=bg_items,
        text_summary=decomp.text.to_summary_dict(),
        ocr_tokens=decomp.text.tokens,
        comp_summary=decomp.components.to_summary_dict(),
        components=decomp.labeled_components,
        comp_elements=decomp.lines.comp_elements,
        plus_marks=decomp.components.plus_marks,
        dot_junctions=[j.to_dict() for j in decomp.components.dot_junctions],
        t_junctions=[j.to_dict() for j in decomp.components.t_junctions],
        plain_crossings=[c.to_dict() for c in decomp.components.plain_crossings],
        external_ports=decomp.components.external_ports,
        lines_summary=decomp.lines.to_summary_dict(),
        trace_result=decomp.lines.trace_result,
        labeling_summary=dict(decomp.labeling_stats),
        notes=decomp.notes,
    )
    assert build_layers_catalog(**common_kwargs) == legacy_build_layers_catalog(**common_kwargs)

    # Also verify duck-typed `JunctionPoint` objects and dict `external_ports` match legacy catalog
    duck_kwargs = dict(common_kwargs)
    duck_kwargs["dot_junctions"] = decomp.components.dot_junctions
    duck_kwargs["t_junctions"] = decomp.components.t_junctions
    duck_kwargs["plain_crossings"] = decomp.components.plain_crossings
    duck_kwargs["external_ports"] = [
        {
            "name": ep.label_name,
            "pin_number": ep.pin_number,
            "edge_side": ep.edge_side,
            "kind": ep.kind,
            "x": ep.x,
            "y": ep.y,
            "confidence": ep.confidence,
        }
        for ep in decomp.components.external_ports
    ]
    assert build_layers_catalog(**duck_kwargs) == legacy_build_layers_catalog(**common_kwargs)

    # 2. `build_layered_decomposition_meta` both with `border_segments` and with `dotted_tracks` fallback
    meta_full = build_layered_decomposition_meta(decomp)
    assert meta_full["architecture"] == "5_stage_layered_v1"
    assert len(meta_full["catalog"]) == 5

    decomp_tracks_only = copy.deepcopy(decomp)
    decomp_tracks_only.background.border_segments = []
    decomp_tracks_only.background.neural_outlines_used = False
    decomp_tracks_only.background.counts_by_kind = {"dotted": 2, "dashed": 0, "dash_dot": 0}
    meta_tracks = build_layered_decomposition_meta(decomp_tracks_only)
    assert meta_tracks["background"]["dotted_tracks"] >= 1

    # 3. `lines=None` fallback
    decomp_no_lines = copy.deepcopy(decomp)
    decomp_no_lines.lines = None
    meta_no_lines = build_layered_decomposition_meta(decomp_no_lines)
    assert meta_no_lines["lines"]["wire_count"] == 0


def test_build_tiled_layers_meta_exact_parity_and_readonly():
    scene = _make_synthetic_scene()
    outs = [
        {
            "dotted_counts": {"neural_outline": 2},
            "dotted_tracks": [("H", 180.0, 20.0, 260.0)],
            "plus_marks": list(scene["plus_marks"]),
            "neural_outlines_used": True,
            "stroke_width": 2.4,
            "bg_healed": 1,
            "text_pixels_masked": 320,
            "text_healed": 2,
            "plus_junctions_suppressed": 1,
        },
        {
            "dotted_counts": {"neural_outline": 1},
            "dotted_tracks": [("V", 120.0, 40.0, 200.0)],
            "plus_marks": [],
            "neural_outlines_used": True,
            "stroke_width": 2.0,
            "bg_healed": 0,
            "text_pixels_masked": 180,
            "text_healed": 1,
            "plus_junctions_suppressed": 0,
        },
    ]
    topo_final = SimpleNamespace(
        point_to_net={(64, 112): "IN", (128, 112): "N1", (176, 112): "0"},
        nets=[SimpleNamespace(name="0"), SimpleNamespace(name="IN"), SimpleNamespace(name="N1")],
    )
    ncb = [(10, 10, 60, 50)]

    # Include an unnormalized token (blank direction & blank category) to verify BOTH parity and read-only safety!
    raw_tokens = list(scene["tokens"]) + [
        AnnotatedTextToken(
            text="2SA733",
            raw_text="2SA733",
            cx=15.0,
            cy=80.0,
            bbox=(10, 40, 12, 60),
            score=0.92,
            role="part_number",
            comp_hint="pnp",
            direction="",
            angle_deg=0.0,
            category="",
        )
    ]
    tokens_for_new = copy.deepcopy(raw_tokens)
    tokens_for_legacy = copy.deepcopy(raw_tokens)

    got = build_tiled_layers_meta(
        outs,
        scene["components"],
        scene["wires"],
        scene["junctions"],
        tokens_for_new,
        scene["notes"],
        ncb,
        topo_final,
        scene["trace_result"],
        RS=1.25,
        R_eff=1.0,
        dotted_pixels_total=960,
        global_dotted_tracks_native=[("H", 180.0, 20.0, 260.0)],
        global_border_segments_count=1,
        global_dotted_counts_override={"dotted": 0, "dashed": 0, "dash_dot": 0, "neural_outline": 1},
    )
    expected = legacy_build_layers_meta(
        outs,
        scene["components"],
        scene["wires"],
        scene["junctions"],
        tokens_for_legacy,
        scene["notes"],
        ncb,
        topo_final,
        scene["trace_result"],
        RS=1.25,
        R_eff=1.0,
        dotted_pixels_total=960,
        global_dotted_tracks_native=[("H", 180.0, 20.0, 260.0)],
        global_border_segments_count=1,
        global_dotted_counts_override={"dotted": 0, "dashed": 0, "dash_dot": 0, "neural_outline": 1},
    )
    assert got == expected
    assert got["pipeline_order"] == list(PIPELINE_ORDER)

    # Pure read-only guarantee: `build_tiled_layers_meta` must NOT mutate caller's token objects
    assert tokens_for_new[-1].direction == ""
    assert tokens_for_new[-1].category == ""
    assert tokens_for_new[-1].angle_deg == 0.0
    # Yet the emitted catalog item DOES contain the normalized values!
    stage2_last = got["catalog"][1]["items"][-1]
    assert stage2_last["direction"] == "V"
    assert stage2_last["angle_deg"] == 90.0
    assert stage2_last["category"] == "transistor_code"


def test_build_layers_meta_unified_structure():
    scene = _make_synthetic_scene()
    decomp = scene["decomp"]
    meta_layers = build_layers_meta(
        architecture="5_stage_layered_v1",
        bg_summary=decomp.background.to_summary_dict(),
        bg_items=[],
        text_summary=decomp.text.to_summary_dict(),
        ocr_tokens=decomp.text.tokens,
        comp_summary=decomp.components.to_summary_dict(),
        components=decomp.labeled_components,
        comp_elements=decomp.lines.comp_elements,
        plus_marks=decomp.components.plus_marks,
        dot_junctions=[],
        t_junctions=[],
        plain_crossings=[],
        external_ports=[],
        lines_summary=decomp.lines.to_summary_dict(),
        trace_result=decomp.lines.trace_result,
        labeling_summary=dict(decomp.labeling_stats),
        notes=decomp.notes,
    )
    assert meta_layers["architecture"] == "5_stage_layered_v1"
    assert meta_layers["pipeline_order"] == list(PIPELINE_ORDER)
    assert len(meta_layers["catalog"]) == 5


# ---------------------------------------------------------------------------
# 4. Schematic & Detected Modules Parity Tests
# ---------------------------------------------------------------------------


def test_build_detected_modules_exact_parity():
    comps = [
        ComponentModel(id="c1", refdes="Q1", type="npn", part_number="2SC945", x=100, y=100, source_bbox=[100, 100, 50, 50]),
        ComponentModel(id="c2", refdes="R1", type="res", value="10k", x=180, y=100, source_bbox=[180, 100, 40, 20]),
        ComponentModel(id="c3", refdes="C1", type="cap", value="100n", x=140, y=170, source_bbox=[140, 170, 30, 30]),
        ComponentModel(id="c4", refdes="IC1", type="ic", part_number="HA1137", x=1600, y=100, source_bbox=[1600, 100, 120, 80]),
        ComponentModel(id="c5", refdes="R2", type="res", value="1k", x=1760, y=120, source_bbox=[1760, 120, 40, 20]),
        ComponentModel(id="c6", refdes="C2", type="polcap", value="10u", x=1680, y=220, source_bbox=[1680, 220, 30, 40]),
        ComponentModel(id="ep1", refdes="PIN_1", type="ext_port", value="1", x=20, y=100, source_bbox=[10, 90, 20, 20]),
    ]
    expected = legacy_build_detected_modules(comps, 2400, 1200, 60.0)
    got = build_detected_modules(comps, 2400, 1200, 60.0)
    assert got == expected
    assert len(got) == 2

    # Also accepts Element inputs directly (filtering out ext_port)
    els = [
        Element(
            id=c.id,
            comp_type=c.type,
            bbox=tuple(c.source_bbox),  # type: ignore[arg-type]
            cx=c.source_bbox[0] + 0.5 * c.source_bbox[2],
            cy=c.source_bbox[1] + 0.5 * c.source_bbox[3],
            rotation=c.rotation,
            confidence=c.confidence,
            refdes=c.refdes or None,
            part_number=c.part_number,
            value=c.value or None,
        )
        for c in comps
        if c.source_bbox
    ]
    assert build_detected_modules(els, 2400, 1200, 60.0) == expected


def test_build_schematic_model_single_and_tiled_parity():
    scene = _make_synthetic_scene()

    # Single-tile parity (`cv_pipeline.py`)
    w, h, grid_scale, resize_scale = 320, 240, 1.25, 2.0
    offset_x, offset_y = 48.0, 48.0
    expected_single = SchematicModel(
        title="Pioneer Sx 550",
        sheet_width=max(880, snap_to_grid(w * grid_scale + offset_x * 2 + 80)),
        sheet_height=max(680, snap_to_grid(h * grid_scale + offset_y * 2 + 80)),
        components=scene["components"],
        wires=scene["wires"],
        junctions=scene["junctions"],
        labels=scene["labels"],
        notes=scene["notes"],
        image_transform={
            "scale": round(grid_scale * resize_scale, 4),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "img_width": 160,
            "img_height": 120,
        },
    )
    got_single = build_schematic_model(
        filename="pioneer_sx-550.gif",
        components=scene["components"],
        wires=scene["wires"],
        junctions=scene["junctions"],
        labels=scene["labels"],
        notes=scene["notes"],
        canvas_width=w,
        canvas_height=h,
        grid_scale=grid_scale,
        resize_scale=resize_scale,
        offset_x=offset_x,
        offset_y=offset_y,
        orig_width=160,
        orig_height=120,
    )
    assert got_single.model_dump() == expected_single.model_dump()

    # Multi-tile parity (`tiled_layered.py`)
    W, H, RS = 4000, 3000, 0.85
    expected_tiled = SchematicModel(
        title="Toshiba Sa 725",
        sheet_width=max(880, snap_to_grid(W * RS + TILED_OFFSET * 2 + 80)),
        sheet_height=max(680, snap_to_grid(H * RS + TILED_OFFSET * 2 + 80)),
        components=scene["components"],
        wires=scene["wires"],
        junctions=scene["junctions"],
        labels=scene["labels"],
        notes=scene["notes"],
        image_transform={
            "scale": round(RS, 4),
            "offset_x": TILED_OFFSET,
            "offset_y": TILED_OFFSET,
            "img_width": W,
            "img_height": H,
        },
    )
    got_tiled = build_schematic_model(
        filename="toshiba_sa-725.jpg",
        components=scene["components"],
        wires=scene["wires"],
        junctions=scene["junctions"],
        labels=scene["labels"],
        notes=scene["notes"],
        canvas_width=W,
        canvas_height=H,
        grid_scale=RS,
        resize_scale=1.0,
        offset_x=TILED_OFFSET,
        offset_y=TILED_OFFSET,
        orig_width=W,
        orig_height=H,
    )
    assert got_tiled.model_dump() == expected_tiled.model_dump()
    assert format_schematic_title("") == "Vintage Circuit Diagram"
    assert format_schematic_title(".gif") == "Vintage Circuit Diagram"
    assert format_schematic_title("___") == "Vintage Circuit Diagram"
    assert build_schematic_model(
        title="Custom Amp",
        components=[],
        wires=[],
        junctions=[],
        labels=[],
        canvas_width=200,
        canvas_height=150,
        grid_scale=1.0,
    ).title == "Custom Amp"


# ---------------------------------------------------------------------------
# 5. Unified Meta, Tiling Stats Placeholder Audit & Observability Slots
# ---------------------------------------------------------------------------


def test_build_tiling_stats_preserves_tested_invariants_and_omits_dead_placeholders():
    tstats = build_tiling_stats(
        TilingStatsInputs(
            native_width=9527,
            native_height=6806,
            tile_size=1024,
            overlap=0.28,
            estimated_symbol_px=72.4,
            rows=9,
            cols=12,
            total_tiles=108,
            active_tiles=64,
            skipped_tiles=44,
            skipped_ncb_tiles=2,
            ic_tiles=3,
            traced_tiles=65,
            non_circuit_blocks_count=2,
            stitched_nets=180,
            resize_scale=1.0,
            grid_scale=1.105,
            dense_tile_frac=0.0,
            workers=4,
            sheet_ocr_mode="full",
            t_plan=1.2,
            t_tiles=8.4,
            t_assemble=0.6,
            t_global_trace=2.14,
            t_global_route=0.76,
            t_post=0.5,
            runtime_total=13.6,
            tile_stats=[{"tile": "tile_r00_c00", "kept": 5}],
        )
    )
    assert tstats["global_wire_tracing"] is True
    assert tstats["native_size"] == [9527, 6806]
    assert tstats["stitched_nets"] == 180
    assert tstats["global_trace_s"] == 2.14
    assert tstats["global_route_s"] == 0.76
    assert tstats["elapsed_ms"] == 13600.0
    assert tstats["runtime_s"]["stitch"] == round(0.6 + 2.14 + 0.76, 1)

    for kept_key in PRESERVED_ZERO_TILING_FIELDS:
        assert kept_key in tstats and tstats[kept_key] == 0

    for dead_key in OMITTED_DEAD_TILING_PLACEHOLDERS:
        assert dead_key not in tstats


def test_build_recognition_meta_single_tiled_and_observability_slots():
    scene = _make_synthetic_scene()
    layers_meta = build_layered_decomposition_meta(scene["decomp"])

    # Single-tile meta
    warn = build_quality_warning(1024, 644, is_dense_sheet=True, cropped=False)
    assert warn is not None and "Dense multi-stage" in warn
    warn_crop = build_quality_warning(200, 150, cropped=True, resize_scale=3.0)
    assert warn_crop is not None and "low-DPI" in warn_crop
    assert build_quality_warning(800, 600) is None

    single_meta = build_recognition_meta(
        RecognitionMetaInputs(
            img_meta={"format": "PNG", "orig_width": 320, "orig_height": 240, "page_rotation_deg": 0},
            work_width=320,
            work_height=240,
            skew_corrected_deg=1.234,
            dense_sheet_mode=False,
            wire_segments_detected=4,
            junctions_detected=2,
            components_detected=5,
            ocr_tokens_detected=4,
            vector_primitives_detected=14,
            vision_model_active=True,
            vision_model_name="yolov11n-pose",
            vision_detections=9,
            vision_junctions=1,
            vision_crossings=1,
            traced_junctions=2,
            traced_crossings=1,
            external_ports=scene["ext_ports"],
            wire_repair_stats=scene["trace_result"].repair_stats,
            dotted_outlines_suppressed=scene["trace_result"].dotted_counts,
            layers=layers_meta,
            quality_warning=None,
        )
    )
    assert single_meta["skew_corrected_deg"] == 1.23
    assert single_meta["external_ports_detected"] == 1
    assert single_meta["external_ports"][0]["name"] == "PIN_14"
    assert single_meta["wire_repair_stats"] == scene["trace_result"].repair_stats
    assert single_meta["dotted_outlines_suppressed"] == scene["trace_result"].dotted_counts
    assert "large_sheet_tiled" not in single_meta
    assert "config" not in single_meta
    assert "degraded" not in single_meta
    assert "stage_timings_s" not in single_meta

    # Multi-tile meta with Phase 1 observability slots (`config`, `degraded`, `stage_timings_s`)
    class _FakeConfig:
        def to_meta_dict(self) -> Dict[str, Any]:
            return {"strict": False, "large_sheet_min_px": 2200}

    @dataclass
    class _FakeDegradation:
        stage: str
        reason: str
        exception_type: str
        message: str

    tiled_meta = build_recognition_meta(
        RecognitionMetaInputs(
            img_meta={"format": "JPEG", "orig_width": 4000, "orig_height": 3000, "page_rotation_deg": 90},
            work_width=4000,
            work_height=3000,
            large_sheet_tiled=True,
            tiling_stats={"global_wire_tracing": True, "cut_ends": 0},
            detected_modules=[{"id": "mod_1", "name": "IC Stage", "bbox_norm": [0.1, 0.1, 0.2, 0.2], "component_count": 3}],
            non_circuit_blocks=[(0, 0, 100, 100)],
            wire_segments_detected=3,
            junctions_detected=1,
            components_detected=5,
            ocr_tokens_detected=4,
            vector_primitives_detected=8,
            vision_model_active=True,
            vision_model_name="yolov11n-pose",
            external_ports=scene["components"],
            layers=layers_meta,
            config=_FakeConfig(),
            degraded=[_FakeDegradation("wire_field", "onnx_unavailable", "RuntimeError", "fallback analytical")],
            stage_timings_s={"ocr": 0.41239, "wire_trace": 1.23456},
        )
    )
    assert tiled_meta["large_sheet_tiled"] is True
    assert tiled_meta["unified_tiling"] is True
    assert tiled_meta["non_circuit_blocks"] == [[0, 0, 100, 100]]
    assert tiled_meta["external_ports_detected"] == 1
    assert tiled_meta["external_ports"][0]["x"] == 20
    assert tiled_meta["config"] == {"strict": False, "large_sheet_min_px": 2200}
    assert tiled_meta["degraded"] == [
        {"stage": "wire_field", "reason": "onnx_unavailable", "exception_type": "RuntimeError", "message": "fallback analytical"}
    ]
    assert tiled_meta["stage_timings_s"] == {"ocr": 0.4124, "wire_trace": 1.2346}


def test_serialize_ocr_tokens_and_vector_summary():
    scene = _make_synthetic_scene()
    unnorm = AnnotatedTextToken(
        text="2SA733",
        raw_text="2SA733",
        cx=10.0,
        cy=50.0,
        bbox=(5, 20, 10, 60),
        score=0.924,
        role="part_number",
        comp_hint="pnp",
        direction="",
        angle_deg=0.0,
        category="",
    )
    raw_out = serialize_ocr_tokens([unnorm], normalize_missing=False)
    assert raw_out[0]["direction"] == ""
    assert raw_out[0]["category"] == ""
    assert raw_out[0]["score"] == 0.92

    norm_out = serialize_ocr_tokens([unnorm], normalize_missing=True)
    assert norm_out[0]["direction"] == "V"
    assert norm_out[0]["angle_deg"] == 90.0
    assert norm_out[0]["category"] == "transistor_code"
    # Verify read-only: source token untouched
    assert unnorm.direction == ""
    assert unnorm.category == ""

    # External ports serializer accepts dicts, ComponentModels, and ExternalPort objects
    dict_ports = serialize_external_ports([{"name": "IN", "pin_number": "1", "edge_side": "L", "kind": "ext_port", "x": 5, "y": 6, "confidence": 0.9}])
    assert dict_ports[0]["name"] == "IN"

    # Vector summary for both VectorGraph and tiled counts
    vs_vg = build_vector_summary(vg=scene["vg"])
    assert vs_vg == scene["vg"].to_summary_dict()
    vs_tiled = build_vector_summary(
        width=4000,
        height=3000,
        wire_count=120,
        component_count=45,
        junction_count=18,
        avg_stroke_width=2.3,
        large_sheet_tiled=True,
    )
    assert vs_tiled == {
        "width": 4000,
        "height": 3000,
        "total_segments": 120,
        "wire_segments": 120,
        "symbol_segments": 0,
        "polylines": 0,
        "arcs": 0,
        "circles": 0,
        "rects": 45,
        "triangles": 0,
        "junctions": 18,
        "avg_stroke_width": 2.3,
        "is_dense_sheet": False,
        "large_sheet_tiled": True,
    }


# ---------------------------------------------------------------------------
# 6. Shared Pure OpenCV Overlay Primitives (`overlay_draw.py`) & Fullres Parity
# ---------------------------------------------------------------------------


def test_overlay_draw_palettes_colors_and_geometry_extractors():
    from backend.recognition.report import overlay_draw as od

    assert od.component_layer_color("varres") == (55, 205, 195)
    assert od.component_layer_color("polcap") == (35, 165, 245)
    assert od.component_layer_color("unknown_part") == od.COMPONENT_LAYER_DEFAULT_COLOR

    assert od.detection_component_color("crystal") == (120, 225, 85)
    assert od.detection_component_color("res", is_vision=True) == (235, 130, 30)
    assert od.detection_component_color("res", is_vision=False, confidence=0.85) == (40, 195, 110)
    assert od.detection_component_color("res", is_vision=False, confidence=0.50) == (30, 170, 240)

    assert od.direction_badge("H") == "H"
    assert od.direction_badge("V") == "V"
    assert od.direction_badge("V_DOWN") == "V↓"
    assert od.compute_fullres_scale(1200, 800) == 1.0
    assert od.compute_fullres_scale(4800, 2400) == 2.0
    assert od.compute_coord_scale({"work_width": 200, "work_height": 100}, 400, 300) == (2.0, 3.0)
    assert od.compute_coord_scale({}, 400, 300) == (1.0, 1.0)

    assert od.extract_xy({"x": 12.5, "y": 34.0}) == (12.5, 34.0)
    assert od.extract_xy((7, 9)) == (7.0, 9.0)
    assert od.extract_xy(SimpleNamespace(x=3, y=4)) == (3.0, 4.0)
    assert od._extract_xy is od.extract_xy

    assert od.extract_port_geom({"x": 10, "y": 20, "center_x": 8, "center_y": 20, "radius": 9, "name": "IN"}) == (
        10.0, 20.0, 8.0, 20.0, 9.0, "IN",
    )
    assert od.extract_port_geom(
        SimpleNamespace(x=5, y=6, center_x=4, center_y=6, radius=7, label_name="OUT")
    ) == (5.0, 6.0, 4.0, 6.0, 7.0, "OUT")
    assert od._extract_port_geom is od.extract_port_geom
    assert od._draw_plus_badge is od.draw_plus_badge


def test_overlay_draw_label_pill_halo_text_and_plus_badge_dedup():
    from backend.recognition.report import overlay_draw as od

    canvas = np.full((120, 200, 3), 240, dtype=np.uint8)
    pill_box = od.draw_label_pill(canvas, "R101", (20, 30), bg_color=(40, 100, 200))
    x0, y0, x1, y1 = pill_box
    assert 0 <= x0 < x1 < 200 and 0 <= y0 < y1 < 120
    assert np.any(np.all(canvas[y0:y1, x0:x1] == np.array([40, 100, 200], dtype=np.uint8), axis=2))

    od.draw_halo_text(canvas, "C12", (20, 60), color=(35, 165, 245), halo=True)
    od.draw_halo_text(canvas, "", (20, 80), color=(35, 165, 245), halo=True)

    seen: List[tuple[int, int]] = []
    assert od.draw_plus_badge(canvas, seen, 100.0, 60.0, "T", dedup_radius_px=8) is True
    assert od.draw_plus_badge(canvas, seen, 104.0, 62.0, "T", dedup_radius_px=8) is False
    assert od.draw_plus_badge(canvas, seen, 140.0, 60.0, "L", dedup_radius_px=8) is True
    assert len(seen) == 2

    od.draw_plus_marks(
        canvas,
        [{"x": 70.0, "y": 30.0, "side": "R"}, {"x": 100.0, "y": 60.0}],
        drawn_plus=seen,
        sx=1.0,
        sy=1.0,
    )
    assert len(seen) == 3


def test_overlay_draw_blueprints_outlines_ocr_and_topology():
    from backend.recognition.report import overlay_draw as od

    gray = np.full((160, 220), 255, dtype=np.uint8)
    cv2.line(gray, (20, 40), (180, 40), 0, 2)
    idx = od.binarize_to_index(gray)
    assert idx.dtype == np.uint8 and set(np.unique(idx).tolist()) <= {0, 1}
    assert int(np.count_nonzero(idx == 1)) > 100

    # Dashed/outline tracks + excluded blocks on index canvas
    excl = od.draw_dashed_outline_tracks_index(
        idx,
        [
            {"kind": "neural_outline", "bbox": [10, 80, 120, 4]},
            {"kind": "neural_outline", "bbox": [150, 20, 4, 90]},
            {"kind": "excluded_block", "bbox": [160, 100, 50, 50]},
        ],
    )
    assert len(excl) == 1
    assert int(np.count_nonzero(idx == 2)) > 100
    od.draw_excluded_blocks_index(idx, excl, thickness=2, hatch_step=12)
    assert int(np.count_nonzero(idx == 4)) > 50

    # Blueprint canvas + outline mask overlay + dashed BGR track
    binary = (idx == 1).astype(np.uint8) * 255
    bp = od.draw_blueprint_canvas(binary)
    assert np.all(bp[0, 0] == np.array(od.PREPROCESSED_BGR_BG, dtype=np.uint8))
    mask_small = np.zeros((80, 110), dtype=np.uint8)
    mask_small[20:25, 10:60] = 255
    bp_copy = od.draw_outline_mask_overlay(bp, mask_small, copy_on_draw=True)
    assert bp_copy is not bp
    assert int(np.count_nonzero(np.all(bp_copy == np.array(od.BACKGROUND_BGR_OUTLINE, dtype=np.uint8), axis=2))) > 200
    od.draw_dashed_track_bgr(bp_copy, 10, 140, 190, 140, dash_len=8, gap_len=6)
    od.draw_excluded_blocks_bgr(bp_copy, [(5, 5, 30, 30)], scale=1.0)

    # Text tint, text masking & OCR overlay
    txt_canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    tmask = np.zeros((160, 220), dtype=np.uint8)
    tmask[10:25, 20:60] = 255
    od.apply_text_mask_tint(txt_canvas, tmask)
    assert not np.all(txt_canvas[15, 30] == np.array([255, 255, 255], dtype=np.uint8))

    dict_tokens = [{"bbox": [20, 10, 40, 15], "text": "R1", "category": "refdes", "direction": "V_DOWN"}]
    od.draw_ocr_token_overlay(txt_canvas, dict_tokens, halo=True)
    clean_canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    od.mask_text_boxes(clean_canvas, dict_tokens)
    assert np.all(clean_canvas[12, 25] == np.array(od.TEXT_REMOVED_FILL_BGR, dtype=np.uint8))

    # Components, junctions (auto dot/tee), crossings, external ports, net wires & index topology
    scene = _make_synthetic_scene()
    comp_canvas = cv2.cvtColor(scene["gray"], cv2.COLOR_GRAY2BGR)
    seen_p, deferred_p = od.draw_component_layer_elements(
        comp_canvas,
        [c.model_dump() for c in scene["components"]],
        draw_plus_inline=False,
        halo=True,
    )
    assert len(deferred_p) == 1 and seen_p == []
    od.draw_junctions(comp_canvas, [{"x": 50, "y": 50, "kind": "dot"}, {"x": 80, "y": 50, "kind": "tee"}], kind="auto")
    od.draw_crossings(comp_canvas, [(100, 60)], circle_radius=6)
    od.draw_external_ports(comp_canvas, scene["ext_ports"], style="square", halo=True)
    od.draw_module_frames(comp_canvas, [{"name": "PSU", "component_count": 4, "bbox_norm": [0.1, 0.1, 0.4, 0.4]}])

    net_canvas = np.zeros_like(comp_canvas)
    cmap = od.draw_net_colored_segments(net_canvas, scene["trace_result"].traced_segments)
    assert cmap["0"] == (90, 235, 110)
    assert set(cmap.keys()) == {"IN", "N1", "0", "OUT"}

    idx_lines = od.binarize_to_index(scene["gray"])
    od.draw_wires_and_topology_index(
        idx_lines,
        [(20.0, 60.0, 180.0, 60.0)],
        [(140.0, 60.0)],
        [(100, 60)],
        wire_t=2,
        junc_r=5,
        cross_sz=10,
        cross_t=2,
        external_ports=[{"x": 20, "y": 60}],
    )
    for ci in (2, 3, 4, 5):
        assert int(np.count_nonzero(idx_lines == ci)) > 0


def test_fullres_previews_all_layers_render_cleanly_via_overlay_draw():
    from backend.fullres_previews import VALID_LAYERS, parse_png_dimensions, render_fullres_layer

    scene = _make_synthetic_scene()
    ok, png_buf = cv2.imencode(".png", scene["bgr"])
    assert ok
    raw_png = png_buf.tobytes()
    h, w = scene["bgr"].shape[:2]

    layers_meta = build_layered_decomposition_meta(scene["decomp"])
    meta: Dict[str, Any] = {
        "orig_width": w,
        "orig_height": h,
        "work_width": w,
        "work_height": h,
        "large_sheet_tiled": True,
        "non_circuit_blocks": [[10, 190, 80, 230]],
        "detected_modules": [{"id": "m1", "name": "Amp Stage", "component_count": 3, "bbox_norm": [0.1, 0.1, 0.5, 0.5]}],
        "external_ports": serialize_external_ports(scene["ext_ports"]),
        "layers": layers_meta,
    }
    schematic_dict = {
        "components": [c.model_dump() for c in scene["components"]],
    }
    svg = build_compact_vector_svg(w, h, scene["wires"], scene["components"], scene["junctions"], RS=1.0)
    ocr_dicts = serialize_ocr_tokens(scene["tokens"])

    for layer in VALID_LAYERS:
        img_bytes, mime, out_w, out_h = render_fullres_layer(
            layer,
            raw_bytes=raw_png,
            filename="synthetic_sheet.png",
            content_type="image/png",
            schematic=schematic_dict,
            meta=meta,
            vector_svg=svg,
            previews={},
            ocr_tokens=ocr_dicts,
        )
        assert mime == "image/png", f"layer={layer}"
        assert (out_w, out_h) == (w, h), f"layer={layer} wrong dims {(out_w, out_h)}"
        assert parse_png_dimensions(img_bytes) == (w, h), f"layer={layer} invalid PNG header"
        decoded = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (h, w, 3)
