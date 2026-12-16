"""
Comprehensive unit & real-schematic integration tests for:
  1. Strict Zero-Dangling / Component-Anchored Connected Wire Graph Enforcement
     (`enforce_strictly_connected_wires`, layout-following grid gap healing, and
     component-connected boundary edge-port promotion).
  2. First-Class Triangular Integrated Circuits (Op-Amps):
     - 4-orientation (`R`, `L`, `U`, `D`) wire-immune hollow-triangle detection
       (`detect_triangular_opamps`, `has_valid_opamp_triangle`) + `+`/`-` polarity detection,
     - Rescue of triangular op-amps misclassified as rectangular `ic`,
     - Low-DPI & hi-res real Pioneer `TA7136P` / `NE5532` triangular op-amp extraction,
     - Triangular LTspice `.asy` symbol export (triangle `LINE Normal` walls + sloped pin stubs),
     - Frontend `symbols.js` triangular custom multi-pin op-amp canvas rendering.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
from backend.models import (
    CVOptions,
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    WireModel,
)
from backend.netlist import extract_topology
from backend.sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from backend.vector_decomp.graph_tracer import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    enforce_strictly_connected_wires,
    project_trace_to_schematic_grid,
)
from backend.vector_decomp.ic_pin_extractor import (
    detect_triangular_opamps,
    enrich_ic_elements_with_pins,
    has_valid_opamp_triangle,
)
from backend.vector_decomp.schema import DetectedElement
from backend.vintage_library import get_world_pins, snap_to_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = REPO_ROOT / "schematics"
PIONEER_HIRES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
PIONEER_LOWRES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550"
PIONEER_ICS_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_ics"
SYMBOLS_JS = REPO_ROOT / "frontend" / "js" / "symbols.js"


# ---------------------------------------------------------------------------
# Graph Audit Helper (exact planar verification of every wire endpoint & net)
# ---------------------------------------------------------------------------

def audit_strict_wire_connectivity(sch: SchematicModel) -> Dict[str, object]:
    """
    Build the exact per-net planarized wire graph for `sch` and verify:
      - `dangling_tips`: ANY degree-1 wire endpoint of ANY length NOT sitting on
        a component pin or external/rail/ground label.
      - `zero_pin_wire_components`: ANY connected wire subgraph touching 0 component pins.
      - `single_anchor_wire_components`: ANY connected wire subgraph touching <2 distinct anchors.
      - `bogus_junctions`: ANY JunctionModel at planar degree <= 2.
    """
    topo = extract_topology(sch)
    comp_pins: Set[Tuple[int, int]] = set()
    for c in sch.components:
        for wp in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins):
            if wp.get("connected", True) is not False:
                comp_pins.add((int(wp["x"]), int(wp["y"])))
    label_pts: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in sch.labels}
    anchors = comp_pins | label_pts
    junc_pts = {(int(j.x), int(j.y)) for j in sch.junctions}

    by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for w in sch.wires:
        net = topo.point_to_net.get((int(w.x1), int(w.y1)), "__none__")
        by_net[net].append((int(w.x1), int(w.y1), int(w.x2), int(w.y2)))

    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in anchors:
        anc_by_y[py].append(px)
        anc_by_x[px].append(py)

    dangling_tips: List[Tuple[Tuple[int, int], str]] = []
    zero_pin_ccs: List[Tuple[str, int]] = []
    single_anchor_ccs: List[Tuple[str, int]] = []
    bogus_junctions: List[Tuple[int, int]] = []

    for net, segs in by_net.items():
        h_segs = [(min(x1, x2), max(x1, x2), y1) for x1, y1, x2, y2 in segs if y1 == y2 and x1 != x2]
        v_segs = [(x1, min(y1, y2), max(y1, y2)) for x1, y1, x2, y2 in segs if x1 == x2 and y1 != y2]

        v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for vi, (vx, vy0, vy1) in enumerate(v_segs):
            v_by_x[vx].append((vy0, vy1, vi))
        sorted_vx = sorted(v_by_x.keys())

        h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in h_segs]
        v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in v_segs]

        for hi, (x0, x1, y) in enumerate(h_segs):
            for vx in sorted_vx[bisect_left(sorted_vx, x0) : bisect_right(sorted_vx, x1)]:
                for vy0, vy1, vi in v_by_x[vx]:
                    if vy0 <= y <= vy1:
                        h_splits[hi].add(vx)
                        v_splits[vi].add(y)
            for px in anc_by_y.get(y, ()):
                if x0 <= px <= x1:
                    h_splits[hi].add(px)
            for hj, (ox0, ox1, oy) in enumerate(h_segs):
                if hj != hi and oy == y:
                    if x0 <= ox0 <= x1:
                        h_splits[hi].add(ox0)
                    if x0 <= ox1 <= x1:
                        h_splits[hi].add(ox1)

        for vi, (x, y0, y1) in enumerate(v_segs):
            for py in anc_by_x.get(x, ()):
                if y0 <= py <= y1:
                    v_splits[vi].add(py)
            for vj, (ox, oy0, oy1) in enumerate(v_segs):
                if vj != vi and ox == x:
                    if y0 <= oy0 <= y1:
                        v_splits[vi].add(oy0)
                    if y0 <= oy1 <= y1:
                        v_splits[vi].add(oy1)

        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for hi, (_, _, y) in enumerate(h_segs):
            xs = sorted(h_splits[hi])
            for a, b in zip(xs, xs[1:]):
                if a != b:
                    adj[(a, y)].add((b, y))
                    adj[(b, y)].add((a, y))
        for vi, (x, _, _) in enumerate(v_segs):
            ys = sorted(v_splits[vi])
            for a, b in zip(ys, ys[1:]):
                if a != b:
                    adj[(x, a)].add((x, b))
                    adj[(x, b)].add((x, a))

        for pt, nbrs in adj.items():
            if len(nbrs) == 1 and pt not in anchors:
                dangling_tips.append((pt, net))
            if pt in junc_pts and len(nbrs) <= 2:
                bogus_junctions.append(pt)

        seen: Set[Tuple[int, int]] = set()
        for start in adj:
            if start in seen:
                continue
            cc: List[Tuple[int, int]] = []
            q: deque[Tuple[int, int]] = deque([start])
            seen.add(start)
            while q:
                u = q.popleft()
                cc.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            cc_pins = [p for p in cc if p in comp_pins]
            cc_ancs = [p for p in cc if p in anchors]
            if len(cc_pins) < 1:
                zero_pin_ccs.append((net, len(cc)))
            if len(cc_ancs) < 2:
                single_anchor_ccs.append((net, len(cc)))

    return {
        "dangling_tips": dangling_tips,
        "zero_pin_wire_components": zero_pin_ccs,
        "single_anchor_wire_components": single_anchor_ccs,
        "bogus_junctions": bogus_junctions,
        "wire_count": len(sch.wires),
    }


# ---------------------------------------------------------------------------
# 1. Unit Tests: Strict Zero-Dangling Wire Graph & Layout-Following Reconnection
# ---------------------------------------------------------------------------

def test_enforce_strictly_connected_wires_eliminates_all_dangling_and_floating():
    """
    Verify `enforce_strictly_connected_wires`:
      - peels arbitrarily long dead-end tails & L-hooks back to T-junctions/corners,
      - drops 0-pin floating segments, 0-pin closed boxes, label-only wires, and 1-pin self-loops,
      - preserves valid component-to-component and component-to-external-port paths intact,
      - prunes orphan floating labels!
    """
    pin_a = (128, 128)
    pin_b = (256, 128)
    pin_c = (192, 224)
    pin_ext_comp = (128, 320)
    pin_self = (512, 320)
    comp_pins = {pin_a, pin_b, pin_c, pin_ext_comp, pin_self}

    labels = [
        NetLabelModel(id="l1", name="EXT_L1", x=32, y=320),     # Valid external edge connection!
        NetLabelModel(id="l2", name="STRAY_A", x=400, y=48),    # Floating label on 0-pin wire -> pruned
        NetLabelModel(id="l3", name="STRAY_B", x=560, y=48),    # Floating label on 0-pin wire -> pruned
        NetLabelModel(id="l4", name="ORPHAN", x=700, y=700),    # Mid-air label -> pruned
    ]

    raw_wires = [
        # Net N1: connects pin_a -- (192,128) -- pin_b + T-branch to pin_c, PLUS 300u dangling tail & L-hook!
        (128, 128, 560, 128, "N1"),
        (192, 128, 192, 224, "N1"),
        (560, 128, 560, 288, "N1"),
        (560, 288, 640, 288, "N1"),
        # Net N_EXT: L-shaped layout wire from component pin (128,320) to external edge port EXT_L1 (32,320)
        (128, 320, 128, 368, "N_EXT"),
        (128, 368, 32, 368, "N_EXT"),
        (32, 368, 32, 320, "N_EXT"),
        # Net N_FLOAT_LINE: 0-pin floating wire
        (32, 48, 224, 48, "N_FLOAT_LINE"),
        # Net N_FLOAT_BOX: 0-pin closed rectangle (e.g. voltage box or legend frame)
        (600, 32, 720, 32, "N_FLOAT_BOX"),
        (720, 32, 720, 96, "N_FLOAT_BOX"),
        (720, 96, 600, 96, "N_FLOAT_BOX"),
        (600, 96, 600, 32, "N_FLOAT_BOX"),
        # Net N_LABEL_ONLY: connects 2 labels with 0 component pins -> must be dropped!
        (400, 48, 560, 48, "N_LABEL_ONLY"),
        # Net N_SELF_LOOP: closed rectangle touching only ONE component pin -> must be dropped!
        (512, 320, 576, 320, "N_SELF_LOOP"),
        (576, 320, 576, 384, "N_SELF_LOOP"),
        (576, 384, 512, 384, "N_SELF_LOOP"),
        (512, 384, 512, 320, "N_SELF_LOOP"),
    ]

    clean_wires, clean_labels = enforce_strictly_connected_wires(
        raw_wires,
        comp_pin_points=comp_pins,
        labels=labels,
        require_component_anchor=True,
    )

    nets_kept = {n for _, _, _, _, n in clean_wires}
    assert nets_kept == {"N1", "N_EXT"}, f"Unexpected surviving nets: {nets_kept}"
    # N1 trimmed cleanly right to pin_b (256, 128) — entire 300u tail & L-hook gone!
    n1_segs = sorted((x1, y1, x2, y2) for x1, y1, x2, y2, n in clean_wires if n == "N1")
    assert n1_segs == [(128, 128, 256, 128), (192, 128, 192, 224)]
    # N_EXT kept all 3 layout segments intact!
    next_segs = sorted((x1, y1, x2, y2) for x1, y1, x2, y2, n in clean_wires if n == "N_EXT")
    assert next_segs == [(32, 320, 32, 368), (32, 368, 128, 368), (128, 320, 128, 368)]
    # Only the connected external port label survives!
    assert [(l.name, l.x, l.y) for l in clean_labels] == [("EXT_L1", 32, 320)]


def test_project_trace_heals_grid_gap_and_drops_unconnected_lines():
    """
    When a same-net wire connecting R1 and R2 has a 32u grid quantization gap in the middle,
    `project_trace_to_schematic_grid` heals the gap along the layout AND drops stray 0-pin lines.
    """
    comps = [
        ComponentModel(id="c1", refdes="R1", type="res", value="10k", x=112, y=64, rotation="R0"),
        ComponentModel(id="c2", refdes="R2", type="res", value="10k", x=304, y=64, rotation="R0"),
    ]
    els = [
        DetectedElement(id="e1", comp_type="res", bbox=(116, 80, 24, 80), cx=128.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e2", comp_type="res", bbox=(308, 80, 24, 80), cx=320.0, cy=120.0, rotation="R0"),
    ]
    segs = [
        # Top wire N001 with a 32u break between x=208 and x=240 + a 128u dead overhang past x=320!
        TraceSegment(id=1, orient="H", x1=128.0, y1=80.0, x2=208.0, y2=80.0, hw=2.0, net_name="N001"),
        TraceSegment(id=2, orient="H", x1=240.0, y1=80.0, x2=448.0, y2=80.0, hw=2.0, net_name="N001"),
        # Bottom wire N002 directly linking pins
        TraceSegment(id=3, orient="H", x1=128.0, y1=160.0, x2=320.0, y2=160.0, hw=2.0, net_name="N002"),
        # Stray floating 0-pin box / underline
        TraceSegment(id=4, orient="H", x1=64.0, y1=320.0, x2=256.0, y2=320.0, hw=2.0, net_name="N_STRAY"),
    ]
    trace = GraphTraceResult(
        element_pin_nets={"e1": {"1": "N001", "2": "N002"}, "e2": {"1": "N001", "2": "N002"}},
        comp_touches={
            0: [PinTouch(128.0, 80.0, "N001"), PinTouch(128.0, 160.0, "N002")],
            1: [PinTouch(320.0, 80.0, "N001"), PinTouch(320.0, 160.0, "N002")],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"N001": {0, 1}, "N002": {0, 1}},
        two_pin_is_horiz={0: False, 1: False},
    )

    sch_wires, sch_juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=els,
        components=comps,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )
    sch = SchematicModel(components=comps, wires=sch_wires, junctions=sch_juncs, labels=labels)
    audit = audit_strict_wire_connectivity(sch)
    assert audit["dangling_tips"] == []
    assert audit["zero_pin_wire_components"] == []
    assert audit["single_anchor_wire_components"] == []

    # Top rail must be continuously bridged from (128, 80) to (320, 80) with NO split-net fallback label needed!
    topo = extract_topology(sch)
    assert topo.component_pin_nets["c1"]["1"] == topo.component_pin_nets["c2"]["1"]
    assert len(labels) == 0
    assert any(w.y1 == w.y2 == 80 and min(w.x1, w.x2) == 128 and max(w.x1, w.x2) == 320 for w in sch_wires)


# ---------------------------------------------------------------------------
# 2. Unit & Synthetic Tests: First-Class Triangular Op-Amp ICs (4 Directions)
# ---------------------------------------------------------------------------

def _draw_synthetic_opamp_canvas(apex_dir: str = "R", flipped_pol: bool = False) -> np.ndarray:
    """Draw a crisp 360x280 white canvas containing a 5-pin triangular op-amp with +/- glyphs."""
    img = np.full((280, 360), 255, dtype=np.uint8)
    if apex_dir == "R":
        pts = np.array([[110, 70], [110, 210], [250, 140]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 0, 3)
        cv2.line(img, (40, 105), (110, 105), 0, 2)   # base top input
        cv2.line(img, (40, 175), (110, 175), 0, 2)   # base bot input
        cv2.line(img, (250, 140), (320, 140), 0, 2)  # apex output
        cv2.line(img, (170, 40), (170, 100), 0, 2)   # top V+ rail
        cv2.line(img, (170, 180), (170, 240), 0, 2)  # bot V- rail
        # Draw '-' and '+' inside base
        top_plus = flipped_pol
        for gy, is_p in ((105, top_plus), (175, not top_plus)):
            cv2.line(img, (122, gy), (134, gy), 0, 2)
            if is_p:
                cv2.line(img, (128, gy - 6), (128, gy + 6), 0, 2)
    elif apex_dir == "L":
        pts = np.array([[250, 70], [250, 210], [110, 140]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 0, 3)
        cv2.line(img, (250, 105), (320, 105), 0, 2)
        cv2.line(img, (250, 175), (320, 175), 0, 2)
        cv2.line(img, (40, 140), (110, 140), 0, 2)
        cv2.line(img, (190, 40), (190, 100), 0, 2)
        cv2.line(img, (190, 180), (190, 240), 0, 2)
        top_plus = flipped_pol
        for gy, is_p in ((105, top_plus), (175, not top_plus)):
            cv2.line(img, (226, gy), (238, gy), 0, 2)
            if is_p:
                cv2.line(img, (232, gy - 6), (232, gy + 6), 0, 2)
    elif apex_dir == "D":
        pts = np.array([[110, 70], [250, 70], [180, 210]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 0, 3)
        cv2.line(img, (145, 20), (145, 70), 0, 2)
        cv2.line(img, (215, 20), (215, 70), 0, 2)
        cv2.line(img, (180, 210), (180, 260), 0, 2)
        cv2.line(img, (80, 130), (140, 130), 0, 2)
        cv2.line(img, (220, 130), (280, 130), 0, 2)
    else:  # "U"
        pts = np.array([[110, 210], [250, 210], [180, 70]], dtype=np.int32)
        cv2.polylines(img, [pts], True, 0, 3)
        cv2.line(img, (145, 210), (145, 260), 0, 2)
        cv2.line(img, (215, 210), (215, 260), 0, 2)
        cv2.line(img, (180, 20), (180, 70), 0, 2)
        cv2.line(img, (80, 150), (140, 150), 0, 2)
        cv2.line(img, (220, 150), (280, 150), 0, 2)
    return img


@pytest.mark.parametrize("apex_dir", ["R", "L", "U", "D"])
def test_detect_triangular_opamps_all_four_orientations(apex_dir: str):
    """Triangular op-amp detector recognizes right, left, upward, and downward op-amps + 5 leads."""
    gray = _draw_synthetic_opamp_canvas(apex_dir=apex_dir, flipped_pol=False)
    binary = (gray < 180).astype(np.uint8) * 255

    found = detect_triangular_opamps(binary)
    assert len(found) == 1, f"apex_dir={apex_dir}: expected 1 triangular opamp, got {found}"
    op = found[0]
    assert op.comp_type in ("opamp", "opamp2")
    assert op.annotations.get("ic_shape") == "triangle"
    assert op.annotations.get("apex_dir") == apex_dir
    assert len(op.ports) >= 5
    if apex_dir in ("R", "L"):
        assert op.annotations.get("invert_polarity_flipped") is False


def test_triangular_opamp_polarity_flip_and_ic_misclassification_rescue():
    """Verify flipped +/- polarity detection AND rescuing a YOLO 'ic' box on a triangle to 'opamp'."""
    gray = _draw_synthetic_opamp_canvas(apex_dir="R", flipped_pol=True)
    binary = (gray < 180).astype(np.uint8) * 255

    is_tri, adir, _ = has_valid_opamp_triangle(binary, (108, 68, 144, 144))
    assert is_tri is True and adir == "R"

    # Simulate YOLO misclassifying the triangular op-amp as a rectangular 'ic'
    misclassified = [
        DetectedElement(
            id="vis_1",
            comp_type="ic",
            bbox=(108, 68, 144, 144),
            cx=180.0,
            cy=140.0,
            confidence=0.88,
        )
    ]
    enriched = enrich_ic_elements_with_pins(gray, binary, misclassified)
    assert enriched == 1
    assert len(misclassified) == 1
    assert misclassified[0].comp_type == "opamp"
    assert misclassified[0].annotations.get("ic_shape") == "triangle"
    assert misclassified[0].annotations.get("apex_dir") == "R"
    assert misclassified[0].annotations.get("invert_polarity_flipped") is True
    assert len(misclassified[0].annotations.get("ic_pins", [])) == 5


def test_triangular_opamp_asy_export_and_frontend_canvas_triangle_rendering():
    """
    Verify multi-pin triangular op-amp:
      1. Exports authentic LTspice triangular `.asy` (`LINE Normal` walls + sloped pin stubs, NO `RECTANGLE`),
      2. Renders as a 3-vertex polygon triangle (NOT a DIP rectangle) in `frontend/js/symbols.js`.
    """
    op_pins = [
        {"name": "1", "dx": -96, "dy": -48, "order": 1, "side": "L", "connected": True},
        {"name": "2", "dx": -96, "dy": 48, "order": 2, "side": "L", "connected": True},
        {"name": "3", "dx": 16, "dy": 64, "order": 3, "side": "B", "connected": True},
        {"name": "4", "dx": -48, "dy": 64, "order": 4, "side": "B", "connected": True},
        {"name": "5", "dx": 16, "dy": -64, "order": 5, "side": "T", "connected": True},
        {"name": "6", "dx": 96, "dy": 0, "order": 6, "side": "R", "connected": True},
        {"name": "7", "dx": -48, "dy": -64, "order": 7, "side": "T", "connected": True},
    ]
    op_comp = ComponentModel(
        id="u1",
        refdes="U1",
        type="opamp",
        value="TA7136P",
        part_number="TA7136P",
        x=320,
        y=256,
        rotation="R0",
        custom_pins=op_pins,
        custom_bbox=[-96, -64, 96, 64],
        annotations={"ic_shape": "triangle", "apex_dir": "R"},
    )
    sch = SchematicModel(title="Triangular OpAmp ASY Test", components=[op_comp])
    asy_files = export_ltspice_asy_files(sch)
    assert "TA7136P.asy" in asy_files
    asy = asy_files["TA7136P.asy"]
    assert "RECTANGLE Normal" not in asy, f"Triangular op-amp should emit triangle LINEs, not RECTANGLE:\n{asy}"
    assert "LINE Normal -96 -64 -96 64" in asy
    assert "LINE Normal -96 -64 96 0" in asy
    assert "LINE Normal -96 64 96 0" in asy
    assert "PIN 96 0 RIGHT 8" in asy

    # Execute symbols.js drawComponent on a mock canvas context via JavaScriptCore if available
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
    runner = str(jsc) if jsc.is_file() else shutil.which("node")
    if runner and runner.endswith("jsc"):
        js_code = """
        let src = read(arguments[0]);
        src = src.replace(/^\\s*import\\s+[\\s\\S]*?from\\s+["'][^"']+["']\\s*;?/gm, "");
        src = src.replace(/^\\s*export\\s+(default\\s+)?(?=(function|async\\s+function|class|const|let|var)\\b)/gm, "");
        src = src.replace(/^\\s*export\\s+\\{[^}]*\\}\\s*;?/gm, "");
        eval(src);
        let closedPolys = [];
        let curPoly = [];
        const ctx = {
          save(){}, restore(){}, setLineDash(){}, roundRect(){}, strokeRect(){},
          beginPath(){ curPoly = []; },
          moveTo(x,y){ curPoly.push([x,y]); },
          lineTo(x,y){ curPoly.push([x,y]); },
          closePath(){ closedPolys.push(curPoly.slice()); },
          arc(){}, fill(){}, stroke(){}, fillText(){},
          measureText(s){ return { width: s.length * 6 }; },
        };
        const comp = {
          id: "u1", refdes: "U1", type: "opamp", part_number: "TA7136P",
          x: 320, y: 256, rotation: "R0",
          custom_bbox: [-96, -64, 96, 64],
          annotations: { ic_shape: "triangle", apex_dir: "R" },
          custom_pins: [
            { name: "1", dx: -96, dy: -48, order: 1, side: "L", connected: true },
            { name: "2", dx: -96, dy: 48, order: 2, side: "L", connected: true },
            { name: "5", dx: 16, dy: -64, order: 5, side: "T", connected: true },
            { name: "6", dx: 96, dy: 0, order: 6, side: "R", connected: true },
            { name: "7", dx: -48, dy: -64, order: 7, side: "T", connected: true }
          ]
        };
        drawComponent(ctx, comp, {}, {});
        const triFound = closedPolys.some(p => p.length === 3);
        const rectFound = closedPolys.some(p => p.length === 4);
        if (!triFound || rectFound) {
          throw new Error("Expected 3-vertex triangle (not 4-vertex rect), got: " + JSON.stringify(closedPolys));
        }
        print("TRI_RENDER_OK");
        """
        proc = subprocess.run([runner, "-e", js_code, "--", str(SYMBOLS_JS)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0 and "TRI_RENDER_OK" in proc.stdout, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 3. Real-Schematic End-to-End Zero-Dangling & Triangular Op-Amp Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "fixture_path",
    [
        REAL_DIR / "te_PhaseShiftOsc-2.gif",
        REAL_DIR / "esp_p06-f1.gif",
        REAL_DIR / "te_BuckRegulator.gif",
        PIONEER_HIRES_DIR / "tile_01_mic_preamp.png",
        PIONEER_HIRES_DIR / "tile_08_af_muting.png",
        PIONEER_HIRES_DIR / "tile_09_phono_eq_rch.png",
        PIONEER_ICS_DIR / "ic_01_fm_if_ha1137.png",
        PIONEER_ICS_DIR / "ic_04_phono_ta7136p.png",
    ],
)
def test_real_schematics_strict_zero_dangling_and_zero_unconnected_wires(fixture_path: Path):
    """Every extracted wire on real vintage GIFs & Pioneer tiles must be 100% component-anchored with ZERO dangling tips!"""
    if not fixture_path.is_file():
        pytest.skip(f"Fixture not found: {fixture_path}")

    res = extract_schematic_from_gif(fixture_path.read_bytes(), filename=fixture_path.name, options=CVOptions())
    sch: SchematicModel = res["schematic"]

    audit = audit_strict_wire_connectivity(sch)
    assert audit["wire_count"] >= 15, f"{fixture_path.name}: too few wires ({audit['wire_count']})"
    assert audit["dangling_tips"] == [], (
        f"{fixture_path.name}: found {len(audit['dangling_tips'])} dangling wire tips: {audit['dangling_tips'][:5]}"
    )
    assert audit["zero_pin_wire_components"] == [], (
        f"{fixture_path.name}: found 0-component floating wire components: {audit['zero_pin_wire_components']}"
    )
    assert audit["single_anchor_wire_components"] == [], (
        f"{fixture_path.name}: found 1-anchor dead wire components: {audit['single_anchor_wire_components']}"
    )
    assert audit["bogus_junctions"] == [], (
        f"{fixture_path.name}: found bogus degree<=2 junctions: {audit['bogus_junctions']}"
    )


def test_lowres_phono_tile_recovers_triangular_opamp_with_zero_dangling_wires():
    """Previously missed low-DPI Pioneer Phono EQ L-ch tile now detects its triangular op-amp + 0 dangling wires!"""
    tile_path = PIONEER_LOWRES_DIR / "tile_08_phono_eq_lch.png"
    if not tile_path.is_file():
        pytest.skip(f"Fixture not found: {tile_path}")

    res = extract_schematic_from_gif(tile_path.read_bytes(), filename=tile_path.name, options=CVOptions())
    sch: SchematicModel = res["schematic"]
    opamps = [c for c in sch.components if c.type in ("opamp", "opamp2")]
    assert len(opamps) >= 1, "Expected triangular op-amp recovered on tile_08_phono_eq_lch.png"
    assert (opamps[0].annotations or {}).get("ic_shape") == "triangle"
    assert (opamps[0].annotations or {}).get("apex_dir") == "R"

    audit = audit_strict_wire_connectivity(sch)
    assert audit["dangling_tips"] == []
    assert audit["zero_pin_wire_components"] == []
    assert audit["single_anchor_wire_components"] == []


def test_sample_ce_preamp_strict_zero_dangling_wires():
    """Rendered 1974 CE Preamp sample GIF satisfies 0 dangling tips & 0 floating wire nets."""
    ref_sch = SAMPLE_CIRCUITS["ce_preamp"]["builder"]()
    res = extract_schematic_from_gif(render_vintage_schematic_gif(ref_sch), filename="ce_preamp.gif")
    sch: SchematicModel = res["schematic"]
    audit = audit_strict_wire_connectivity(sch)
    assert audit["dangling_tips"] == []
    assert audit["zero_pin_wire_components"] == []
    assert audit["single_anchor_wire_components"] == []
    assert audit["bogus_junctions"] == []
