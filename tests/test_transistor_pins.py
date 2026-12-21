"""Transistor pin identity, orientation and polarity rules."""
from types import SimpleNamespace

import pytest

from backend.ocr.associate import _refine_comp_type_from_evidence
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.transistor_pins import (
    best_rotation,
    resolve_transistor_pins,
    rotation_preserving_roles,
    stock_role_dirs,
)


def _t(x, y, net, port=None):
    return SimpleNamespace(x=x, y=y, net_name=net, port_name=port, from_keypoint=port is not None)


def _kps(touches, conf=0.9):
    return [{"name": t.port_name, "x": t.x, "y": t.y, "conf": conf} for t in touches if t.port_name]


@pytest.mark.parametrize("rot", ["R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270"])
def test_polarity_change_keeps_roles_on_their_sides(rot):
    new_rot = rotation_preserving_roles("npn", rot, "pnp")
    old, new = stock_role_dirs("npn", rot), stock_role_dirs("pnp", new_rot)
    for role in ("B", "C", "E"):
        assert new[role] == pytest.approx(old[role])


def test_sideways_collector_binds_by_identity_and_keeps_stock_orientation():
    # B left, collector leaves RIGHT from the top-right, emitter leaves down from the bottom-right
    touches = [_t(10, 50, "NB", "B"), _t(85, 20, "NC", "C"), _t(70, 95, "NE", "E")]
    pins, rot = resolve_transistor_pins("npn", (50, 50), 100, touches, _kps(touches), lambda n: True, "R0")
    assert pins == {"B": "NB", "C": "NC", "E": "NE"}
    assert rot == "R0"


def test_emitter_on_top_selects_mirrored_orientation():
    touches = [_t(10, 50, "NB", "B"), _t(80, 15, "NE", "E"), _t(80, 85, "NC", "C")]
    pins, rot = resolve_transistor_pins("npn", (50, 50), 100, touches, _kps(touches), lambda n: True, "R0")
    assert pins == {"B": "NB", "C": "NC", "E": "NE"}
    assert rot == "M180"
    # weak keypoints do not name roles: the lead geometry decides (here: stock C up / E down)
    pins, rot = resolve_transistor_pins("npn", (50, 50), 100, touches, _kps(touches, 0.3), lambda n: True, "R0")
    assert pins == {"B": "NB", "C": "NE", "E": "NC"} and rot == "R0"


def test_unnamed_rim_leads_fit_orientation_and_assignment():
    # no keypoints: leads left, top-right, bottom-right; detector rotation was a wrong R90
    touches = [_t(0, 50, "N1"), _t(85, 15, "N2"), _t(85, 85, "N3")]
    pins, rot = resolve_transistor_pins("npn", (50, 50), 100, touches, [], lambda n: True, "R90")
    assert pins["B"] == "N1" and {pins["C"], pins["E"]} == {"N2", "N3"}
    assert best_rotation("npn", {"B": (-1, 0)})[0] in ("R0", "M180")


def test_keypoint_without_touch_names_nearest_lead():
    touches = [_t(10, 50, "NB", "B"), _t(82, 12, "NX"), _t(82, 88, "NY")]
    ports = _kps(touches) + [{"name": "E", "x": 78, "y": 18, "conf": 0.9}, {"name": "C", "x": 78, "y": 84, "conf": 0.9}]
    pins, rot = resolve_transistor_pins("npn", (50, 50), 100, touches, ports, lambda n: True, "R0")
    assert pins == {"B": "NB", "E": "NX", "C": "NY"}
    assert rot == "M180"


def _el(ctype, arrow=None, votes=None):
    ann = {"arrow_polarity": arrow} if arrow else {}
    if votes:
        ann["polarity_votes"] = votes
    return DetectedElement(id="q", comp_type=ctype, bbox=(0, 0, 10, 10), cx=5.0, cy=5.0, annotations=ann)


def test_part_number_polarity_weighed_against_pixel_evidence():
    el = _el("npn")
    _refine_comp_type_from_evidence(el, "pnp", source="part_number")
    assert el.comp_type == "pnp"
    el = _el("npn", arrow="npn")
    _refine_comp_type_from_evidence(el, "pnp", source="part_number")
    assert el.comp_type == "npn"
    el = _el("npn", arrow="pnp")
    _refine_comp_type_from_evidence(el, "pnp", source="part_number")
    assert el.comp_type == "pnp"
    el = _el("npn", votes={"npn": 5.0, "pnp": 0.5})  # near-unanimous pixel views keep the polarity
    _refine_comp_type_from_evidence(el, "pnp", source="part_number")
    assert el.comp_type == "npn"
    el = _el("npn", votes={"npn": 3.0, "pnp": 0.5})  # weaker views: the part number wins
    _refine_comp_type_from_evidence(el, "pnp", source="part_number")
    assert el.comp_type == "pnp"
    el = _el("npn")
    _refine_comp_type_from_evidence(el, "njf", source="part_number")
    assert el.comp_type == "njf"


def test_body_circle_ignores_wires_grazing_the_bbox_corner():
    # SA-725 Q101-like: big circled npn, no keypoints; B left, C leaves right from the top-right,
    # E down, plus a wire touching the top-left bbox corner (outside the circle)
    ring = (5179.0, 1722.0, 123.0, 6.0)
    touches = [
        _t(5266, 1628, "N120"), _t(5279, 1641, "N120"),
        _t(5051, 1716, "N133"), _t(5051, 1727, "N133"),
        _t(5197, 1838, "N147"),
        _t(5082, 1598, "N109"), _t(5052, 1602, "N109"),
        _t(5180, 1846, "N146"), _t(5235, 1846, "N146"),
    ]
    pins, rot = resolve_transistor_pins("npn", (5179, 1722), 246, touches, [], lambda n: True, "R0", ring=ring)
    assert pins["B"] == "N133" and pins["C"] == "N120" and pins["E"] in ("N146", "N147")
    assert rot == "R0"


def test_weak_keypoints_and_corner_touches_left_to_circle_leads():
    # SA-725 Q901-like: keypoints below 0.5 conf, corner touches on the C net; B right, C up, E down
    ring = (10258.0, 2615.0, 112.0, 6.0)
    touches = [
        _t(10190, 2673, "N107", "C"), _t(10322, 2592, "N187", "E"),
        _t(10222, 2507, "N187"), _t(10204, 2515, "N187"), _t(10159, 2504, "N187"), _t(10146, 2516, "N187"),
        _t(10372, 2623, "N251"), _t(10210, 2718, "N107"),
    ]
    ports = [{"name": "B", "x": 10219, "y": 2612, "conf": 0.42}, {"name": "C", "x": 10190, "y": 2673, "conf": 0.30},
             {"name": "E", "x": 10322, "y": 2592, "conf": 0.42}]
    pins, rot = resolve_transistor_pins("npn", (10258, 2615), 219, touches, ports, lambda n: True, "R0", ring=ring)
    assert pins == {"B": "N251", "C": "N187", "E": "N107"}
    assert rot == "M0"
