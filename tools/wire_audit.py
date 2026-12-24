#!/usr/bin/env python3
"""Wire-tracing & grid-routing audit benchmark (Stage 0 -> Stage 1/2/3).

Measures unwired / open component pins and synthetic ``NET0xx`` split-net
labels across three frozen diagnostic suites:

  eval20 : 20 held-out multi-brand tiles from ``training/sources/tile_labels/manifest.json``
  hires  : 12 SX-550 non-native hires tiles + 4 SX-550 IC tiles under
           ``tests/tile_benchmark/{tiles_sx550_hires,tiles_sx550_ics}/``
  shift  : 4 overlapping shifted Pioneer HA1137 crops under
           ``training/multi_brand_tiles/images/`` (``h01``, ``h02``, ``h03``, ``ov_01``)

Every non-``gnd`` / non-``ext_port`` unwired pin in the final ``SchematicModel``
(excluding intentional ``connected=False`` NC pins) is classified into:

  border_clipped        : pin lies within 25 px of any tile border
  bucket_a_broken_stub  : interior pin (>25 px) got a net in
                          ``trace_result.element_pin_nets``, but that net had
                          only 1 component (broken mid-path wire / pruned stub)
  bucket_b_grid_dropped : interior pin had a multi-component / GND / ``EXT_*``
                          / named-rail net in ``trace_result``, yet ended up
                          unwired in final ``schematic.wires``
  bucket_c_prober_miss  : interior pin got ``None`` in ``trace_result``
                          (also broken out by whether ``no_text_binary`` has
                          exiting ink outside the component body)
  netxxx_labels         : count of synthetic ``NET0xx`` split-net labels emitted

Usage:
  ./.venv/bin/python tools/wire_audit.py --suite all --workers 4
  ./.venv/bin/python tools/wire_audit.py --suite shift --save-overlays /tmp/wire_overlays
  ./.venv/bin/python tools/wire_audit.py --suite all --json /tmp/wire_audit.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools._common import MAIN_CHECKOUT, REPO, data_roots, resolve as resolve_path

DEFAULT_MANIFEST = "training/sources/tile_labels/manifest.json"
BORDER_MARGIN_PX = 25.0
SHIFT_TILE_NAMES: Tuple[str, ...] = (
    "pioneer_tr_h01_ha1137_left.png",
    "pioneer_tr_h02_ha1137_center.png",
    "pioneer_tr_h03_ha1137_right.png",
    "pioneer_tr_ov_01.png",
)
_NETXXX_RE = re.compile(r"^NET\d{2,}$")
_AUTO_NET_RE = re.compile(r"^N\d+$")
_SKIP_COMP_TYPES: frozenset[str] = frozenset({"gnd", "ext_port"})
_SYMMETRIC_2PIN_TYPES: frozenset[str] = frozenset({"res", "cap", "varcap", "ind", "crystal"})


# ============================================================================
# Suite discovery
# ============================================================================

def discover_suite_tiles(suite: str, tile_filter: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Return ordered tile specs: ``{suite, tile_id, image_path}``."""
    want_suites = ("eval20", "hires", "shift") if suite == "all" else (suite,)
    specs: List[Dict[str, Any]] = []

    if "eval20" in want_suites:
        mp = resolve_path(DEFAULT_MANIFEST)
        if not mp.is_file():
            raise FileNotFoundError(f"eval20 manifest not found: {mp}")
        man = json.loads(mp.read_text(encoding="utf-8"))
        eval_tiles = [
            t for t in man.get("tiles", [])
            if t.get("split") == "eval" and t.get("label_status", "ok") in ("ok", "done", "labeled", None)
        ]
        eval_tiles.sort(key=lambda t: str(t["tile_id"]))
        for t in eval_tiles:
            img_p = resolve_path(t["image_path"], base=mp.parent)
            specs.append({
                "suite": "eval20",
                "tile_id": str(t["tile_id"]),
                "image_path": str(img_p),
            })

    if "hires" in want_suites:
        hires_dir = resolve_path("tests/tile_benchmark/tiles_sx550_hires")
        ics_dir = resolve_path("tests/tile_benchmark/tiles_sx550_ics")
        hires_imgs = sorted(
            p for p in hires_dir.glob("tile_[0-9][0-9]_*.png")
            if not p.name.endswith("_native.png")
        )
        ic_imgs = sorted(ics_dir.glob("*.png"))
        for p in hires_imgs + ic_imgs:
            specs.append({
                "suite": "hires",
                "tile_id": p.stem,
                "image_path": str(p),
            })

    if "shift" in want_suites:
        shift_dir = resolve_path("training/multi_brand_tiles/images")
        for fname in SHIFT_TILE_NAMES:
            p = shift_dir / fname
            if not p.is_file():
                raise FileNotFoundError(f"shift tile not found: {p}")
            specs.append({
                "suite": "shift",
                "tile_id": p.stem,
                "image_path": str(p),
            })

    if tile_filter:
        want = set(tile_filter)
        specs = [s for s in specs if s["tile_id"] in want or Path(s["image_path"]).name in want]

    return specs


# ============================================================================
# Pin geometry, ink probing, and bucket classification
# ============================================================================

def is_synthetic_netxxx_label(name: str) -> bool:
    return bool(_NETXXX_RE.fullmatch((name or "").strip()))


def _point_touches_wire_grid(pt: Tuple[int, int], wires: Sequence[Any], tol: int = 2) -> bool:
    px, py = pt
    for w in wires:
        x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
        if y1 == y2:
            if abs(py - y1) <= tol and (min(x1, x2) - tol) <= px <= (max(x1, x2) + tol):
                return True
        elif x1 == x2:
            if abs(px - x1) <= tol and (min(y1, y2) - tol) <= py <= (max(y1, y2) + tol):
                return True
        else:
            if px < min(x1, x2) - tol or px > max(x1, x2) + tol:
                continue
            if py < min(y1, y2) - tol or py > max(y1, y2) + tol:
                continue
            dx, dy = x2 - x1, y2 - y1
            seg_sq = dx * dx + dy * dy
            if seg_sq == 0:
                if (px - x1) ** 2 + (py - y1) ** 2 <= tol * tol:
                    return True
            else:
                cross = abs((px - x1) * dy - (py - y1) * dx)
                if cross * cross <= (tol * tol) * seg_sq:
                    return True
    return False


def _has_exiting_ink(
    no_text_binary: Optional[np.ndarray],
    px: float,
    py: float,
    bbox: Optional[Tuple[int, int, int, int]],
    side: Optional[str],
    el_cx: float,
    el_cy: float,
) -> bool:
    """Return True if ``no_text_binary`` contains exiting wire ink near pin ``(px, py)``."""
    if no_text_binary is None or no_text_binary.size == 0:
        return False
    h, w = no_text_binary.shape[:2]
    ix, iy = int(round(px)), int(round(py))
    if not (0 <= ix < w and 0 <= iy < h):
        return False

    # 1. Directional outward probe strip (2..18 px outward from pin tip, ±5 px lateral)
    dx, dy = 0.0, 0.0
    if side == "L":
        dx = -1.0
    elif side == "R":
        dx = 1.0
    elif side == "T":
        dy = -1.0
    elif side == "B":
        dy = 1.0
    else:
        vx, vy = px - el_cx, py - el_cy
        vn = math.hypot(vx, vy)
        if vn > 1.0:
            dx, dy = vx / vn, vy / vn

    if abs(dx) > 0.5 or abs(dy) > 0.5:
        if abs(dx) >= abs(dy):
            x_a = ix + (2 if dx > 0 else -18)
            x_b = ix + (19 if dx > 0 else -1)
            y_a, y_b = iy - 5, iy + 6
        else:
            y_a = iy + (2 if dy > 0 else -18)
            y_b = iy + (19 if dy > 0 else -1)
            x_a, x_b = ix - 5, ix + 6
        xa, xb = max(0, min(x_a, x_b)), min(w, max(x_a, x_b))
        ya, yb = max(0, min(y_a, y_b)), min(h, max(y_a, y_b))
        if xb > xa and yb > ya:
            patch = no_text_binary[ya:yb, xa:xb]
            if int(np.count_nonzero(patch > 0)) >= 4:
                return True

    # 2. Fallback: local 14 px neighborhood around pin tip excluding shrunk component body core
    rad = 14
    x0, x1 = max(0, ix - rad), min(w, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(h, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = (no_text_binary[y0:y1, x0:x1] > 0).copy()
    if bbox is not None and len(bbox) == 4:
        bx, by, bw, bh = [int(v) for v in bbox]
        # Shrink interior body exclusion by 3 px so wire ink right on the rim counts
        pad = 3
        if bw > 2 * pad and bh > 2 * pad:
            ex0 = max(x0, bx + pad) - x0
            ex1 = min(x1, bx + bw - pad) - x0
            ey0 = max(y0, by + pad) - y0
            ey1 = min(y1, by + bh - pad) - y0
            if ex1 > ex0 and ey1 > ey0:
                sub[ey0:ey1, ex0:ex1] = False
    return int(np.count_nonzero(sub)) >= 4


def _match_world_pins_to_element_ports(
    comp: Any,
    el: Any,
    wpins: Sequence[Dict[str, Any]],
    px_to_sch: Any,
    grid_scale: float,
    offset_x: float,
    offset_y: float,
) -> Dict[str, Dict[str, Any]]:
    """Map each schematic world pin name -> ``{px, py, side, port_name}`` in working image space."""
    from backend.recognition.wires.schema import _VISION_PIN_TO_LTSPICE

    def _inv_sch(wx: float, wy: float) -> Tuple[float, float]:
        gs = max(1e-6, float(grid_scale))
        return ((float(wx) - float(offset_x)) / gs, (float(wy) - float(offset_y)) / gs)

    out: Dict[str, Dict[str, Any]] = {}
    pins = list(getattr(el, "pins", None) or ())
    el_ic = getattr(el, "ic", None)
    ic_pins = list((el_ic.ic_pins if el_ic is not None and el_ic.ic_pins else None) or ())

    # Case 1: IC / custom-pin component with `ic_pins` metadata
    if ic_pins and getattr(comp, "custom_pins", None):
        by_pin_num = {str(ip.pin if ip.pin is not None else ""): ip for ip in ic_pins}
        port_by_name = {str(p.name or ""): p for p in pins}
        for wp in wpins:
            pname = str(wp["name"])
            ip = by_pin_num.get(pname)
            ep = port_by_name.get(f"pin{pname}") or port_by_name.get(pname)
            if ip is not None and ip.x is not None and ip.y is not None:
                px_v, py_v = float(ip.x), float(ip.y)
                sd = ip.side
            elif ep is not None and ep.x is not None and ep.y is not None:
                px_v, py_v = float(ep.x), float(ep.y)
                sd = ep.side
            else:
                px_v, py_v = _inv_sch(wp["x"], wp["y"])
                sd = wp.get("side")
            out[pname] = {
                "px": px_v,
                "py": py_v,
                "side": sd,
                "port_name": str(ep.name or "") if ep is not None else f"pin{pname}",
            }
        return out

    # Pre-project element pins into schematic space for geometric matching
    port_sch: List[Tuple[int, Any, float, float]] = []
    for idx, p in enumerate(pins):
        if p.x is not None and p.y is not None:
            sx, sy = px_to_sch(float(p.x), float(p.y))
            port_sch.append((idx, p, float(sx), float(sy)))

    used_port_idxs: Set[int] = set()
    name_map = _VISION_PIN_TO_LTSPICE.get(str(comp.type), {})
    is_sym_2pin = (str(comp.type) in _SYMMETRIC_2PIN_TYPES) and len(wpins) == 2

    # Case 2: Named pin matching (non-symmetric components: transistors, polcap, diode, opamp, tapped coils, varres)
    if not is_sym_2pin and port_sch:
        for wp in wpins:
            wname = str(wp["name"])
            cands = [
                (idx, p, sx, sy)
                for idx, p, sx, sy in port_sch
                if idx not in used_port_idxs
                and (
                    str(p.name or "") == wname
                    or name_map.get(str(p.name or "")) == wname
                )
            ]
            if cands:
                idx, p, _, _ = min(
                    cands,
                    key=lambda item: (item[2] - float(wp["x"])) ** 2 + (item[3] - float(wp["y"])) ** 2,
                )
                used_port_idxs.add(idx)
                out[wname] = {
                    "px": float(p.x),
                    "py": float(p.y),
                    "side": p.side,
                    "port_name": str(p.name or ""),
                }

    # Case 3: Geometric matching (handles symmetric 2-pin under any rotation & any remaining pins)
    remaining_wpins = [wp for wp in wpins if str(wp["name"]) not in out]
    remaining_ports = [item for item in port_sch if item[0] not in used_port_idxs]

    if len(remaining_wpins) == 2 and len(remaining_ports) == 2:
        w0, w1 = remaining_wpins
        (_, p0, sx0, sy0), (_, p1, sx1, sy1) = remaining_ports
        d_same = (
            math.hypot(float(w0["x"]) - sx0, float(w0["y"]) - sy0)
            + math.hypot(float(w1["x"]) - sx1, float(w1["y"]) - sy1)
        )
        d_swap = (
            math.hypot(float(w0["x"]) - sx1, float(w0["y"]) - sy1)
            + math.hypot(float(w1["x"]) - sx0, float(w1["y"]) - sy0)
        )
        pairs = [(w0, p0), (w1, p1)] if d_same <= d_swap else [(w0, p1), (w1, p0)]
        for wp, p in pairs:
            out[str(wp["name"])] = {
                "px": float(p.x),
                "py": float(p.y),
                "side": p.side,
                "port_name": str(p.name or ""),
            }
        remaining_wpins = []
    elif remaining_wpins and remaining_ports:
        # Greedy nearest matching for any remaining pins
        avail = list(remaining_ports)
        for wp in remaining_wpins:
            if not avail:
                break
            best_i = min(
                range(len(avail)),
                key=lambda k: (avail[k][2] - float(wp["x"])) ** 2 + (avail[k][3] - float(wp["y"])) ** 2,
            )
            _, p, _, _ = avail.pop(best_i)
            out[str(wp["name"])] = {
                "px": float(p.x),
                "py": float(p.y),
                "side": p.side,
                "port_name": str(p.name or ""),
            }

    # Fallback: inverse schematic transform for any pin with no `el.pins` match
    for wp in wpins:
        wname = str(wp["name"])
        if wname not in out:
            px_v, py_v = _inv_sch(wp["x"], wp["y"])
            out[wname] = {
                "px": px_v,
                "py": py_v,
                "side": wp.get("side"),
                "port_name": None,
            }

    return out


def _is_multi_or_anchored_net(
    net_name: str,
    net_to_comp_indices: Dict[str, Any],
    flag_nets: Set[str],
) -> bool:
    """True when ``net_name`` is multi-component (>=2 comps), GND, ``EXT_*``, or a named rail/flag."""
    from backend.netlist import is_ground_label

    clean = (net_name or "").strip()
    if not clean:
        return False
    if clean == "0" or is_ground_label(clean):
        return True
    if clean.upper().startswith("EXT_"):
        return True
    if clean in flag_nets:
        return True
    if not _AUTO_NET_RE.fullmatch(clean):
        return True
    comps = net_to_comp_indices.get(clean)
    return bool(comps is not None and len(set(comps)) >= 2)


def _index_schematic_pins_and_labels(
    components: Sequence[Any],
    labels: Sequence[Any],
) -> Tuple[
    Dict[Tuple[int, int], int],
    Dict[str, List[Dict[str, Any]]],
    Dict[Tuple[int, int], List[str]],
    int,
    Set[str],
]:
    """Index world pin coordinates per component and net labels in schematic grid space."""
    from backend.vintage_library import get_component_world_pins

    pin_coord_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    comp_wpins: Dict[str, List[Dict[str, Any]]] = {}
    for comp in components:
        wps = get_component_world_pins(comp)
        comp_wpins[comp.id] = wps
        for wp in wps:
            if wp.get("connected") is False:
                continue
            pin_coord_counts[(int(wp["x"]), int(wp["y"]))] += 1

    labels_by_pt: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    netxxx_labels_count = 0
    netxxx_unique: Set[str] = set()
    for lbl in labels:
        lname = str(lbl.name or "").strip()
        labels_by_pt[(int(lbl.x), int(lbl.y))].append(lname)
        if is_synthetic_netxxx_label(lname):
            netxxx_labels_count += 1
            netxxx_unique.add(lname)
    return pin_coord_counts, comp_wpins, labels_by_pt, netxxx_labels_count, netxxx_unique


def _resolve_traced_pin_net(
    wname: str,
    el_port_name: Optional[str],
    epn: Dict[str, Any],
    apn: Dict[str, Any],
    net_to_comp_indices: Dict[str, Any],
    flag_nets: Set[str],
) -> Optional[str]:
    """Resolve traced net for a pin from element_pin_nets and rim-touch assignment."""
    tnet_epn: Optional[str] = None
    if el_port_name and el_port_name in epn:
        tnet_epn = epn[el_port_name]
    elif wname in epn:
        tnet_epn = epn[wname]
    elif f"pin{wname}" in epn:
        tnet_epn = epn[f"pin{wname}"]

    tnet_assigned = apn.get(wname)
    if tnet_assigned and _is_multi_or_anchored_net(tnet_assigned, net_to_comp_indices, flag_nets):
        return tnet_assigned
    return tnet_epn or tnet_assigned


def _classify_unwired_pin(
    *,
    comp: Any,
    el: Any,
    ctype: str,
    wname: str,
    pt: Tuple[int, int],
    pin_status: str,
    netxxx_lbls: List[str],
    pinfo: Dict[str, Any],
    epn: Dict[str, Any],
    apn: Dict[str, Any],
    net_to_comp_indices: Dict[str, Any],
    flag_nets: Set[str],
    no_text_binary: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    grid_scale: float,
    offset_x: float,
    offset_y: float,
    border_margin_px: float,
) -> Tuple[str, Optional[bool], Dict[str, Any]]:
    """Classify one unwired pin into border_clipped or interior bucket A/B/C."""
    px = float(pinfo.get("px", (pt[0] - offset_x) / max(1e-6, grid_scale)))
    py = float(pinfo.get("py", (pt[1] - offset_y) / max(1e-6, grid_scale)))
    pside = pinfo.get("side")
    el_port_name = pinfo.get("port_name")

    is_border = (
        px <= border_margin_px
        or py <= border_margin_px
        or px >= (float(img_w) - 1.0) - border_margin_px
        or py >= (float(img_h) - 1.0) - border_margin_px
    )
    tnet = _resolve_traced_pin_net(wname, el_port_name, epn, apn, net_to_comp_indices, flag_nets)

    has_exit_ink: Optional[bool] = None
    if is_border:
        bucket = "border_clipped"
    elif not tnet:
        bucket = "bucket_c_prober_miss"
        has_exit_ink = _has_exiting_ink(
            no_text_binary,
            px,
            py,
            getattr(el, "bbox", None),
            pside,
            float(getattr(el, "cx", px)),
            float(getattr(el, "cy", py)),
        )
    elif _is_multi_or_anchored_net(tnet, net_to_comp_indices, flag_nets):
        bucket = "bucket_b_grid_dropped"
    else:
        bucket = "bucket_a_broken_stub"

    record = {
        "comp_id": comp.id,
        "refdes": comp.refdes or "",
        "comp_type": ctype,
        "value": comp.value or "",
        "part_number": comp.part_number or "",
        "pin": wname,
        "pin_status": pin_status,
        "bucket": bucket,
        "traced_net": tnet,
        "traced_net_comps": len(set(net_to_comp_indices.get(tnet, ()))) if tnet else 0,
        "netxxx_labels_at_pin": netxxx_lbls,
        "has_exit_ink": has_exit_ink,
        "px": round(px, 1),
        "py": round(py, 1),
        "sch_x": pt[0],
        "sch_y": pt[1],
    }
    return bucket, has_exit_ink, record


_OPEN_BUCKET_KEYS: Dict[str, str] = {
    "bucket_a_broken_stub": "open_bucket_a",
    "bucket_b_grid_dropped": "open_bucket_b",
    "bucket_c_prober_miss": "open_bucket_c",
}


def _tally_unwired_bucket(
    counts: Dict[str, int],
    bucket: str,
    pin_status: str,
    has_exit_ink: Optional[bool],
) -> None:
    counts[bucket] += 1
    if bucket == "border_clipped":
        return
    counts["open_interior" if pin_status == "open" else "netxxx_only_interior"] += 1
    if bucket == "bucket_c_prober_miss":
        counts["bucket_c_with_exit_ink" if has_exit_ink else "bucket_c_no_exit_ink"] += 1
    if pin_status == "open":
        counts[_OPEN_BUCKET_KEYS[bucket]] += 1


def _audit_component_pins(
    comp: Any,
    el: Any,
    *,
    wpins: Sequence[Dict[str, Any]],
    wires: Sequence[Any],
    pin_coord_counts: Dict[Tuple[int, int], int],
    labels_by_pt: Dict[Tuple[int, int], List[str]],
    epn: Dict[str, Any],
    apn: Dict[str, Any],
    net_to_comp_indices: Dict[str, Any],
    flag_nets: Set[str],
    no_text_binary: Optional[np.ndarray],
    px_to_sch: Any,
    img_w: int,
    img_h: int,
    grid_scale: float,
    offset_x: float,
    offset_y: float,
    border_margin_px: float,
    counts: Dict[str, int],
    pin_records: List[Dict[str, Any]],
) -> None:
    ctype = str(getattr(comp, "type", "") or "").lower()
    port_map = _match_world_pins_to_element_ports(comp, el, wpins, px_to_sch, grid_scale, offset_x, offset_y)
    for wp in wpins:
        wname = str(wp["name"])
        if wp.get("connected") is False:
            counts["nc_pins"] += 1
            continue
        counts["total_audited_pins"] += 1
        pt = (int(wp["x"]), int(wp["y"]))
        lbls_here = labels_by_pt.get(pt, [])
        real_lbls = [ln for ln in lbls_here if not is_synthetic_netxxx_label(ln)]
        netxxx_lbls = [ln for ln in lbls_here if is_synthetic_netxxx_label(ln)]
        if _point_touches_wire_grid(pt, wires, tol=2) or pin_coord_counts.get(pt, 0) > 1 or real_lbls:
            counts["wired_pins"] += 1
            continue

        pin_status = "netxxx_only" if netxxx_lbls else "open"
        bucket, has_exit_ink, rec = _classify_unwired_pin(
            comp=comp, el=el, ctype=ctype, wname=wname, pt=pt, pin_status=pin_status,
            netxxx_lbls=netxxx_lbls, pinfo=port_map.get(wname, {}), epn=epn, apn=apn,
            net_to_comp_indices=net_to_comp_indices, flag_nets=flag_nets,
            no_text_binary=no_text_binary, img_w=img_w, img_h=img_h,
            grid_scale=grid_scale, offset_x=offset_x, offset_y=offset_y,
            border_margin_px=border_margin_px,
        )
        _tally_unwired_bucket(counts, bucket, pin_status, has_exit_ink)
        pin_records.append(rec)


def audit_decomposition(
    *,
    tile_id: str,
    suite: str,
    image_path: str,
    img_w: int,
    img_h: int,
    components: Sequence[Any],
    comp_elements: Sequence[Any],
    wires: Sequence[Any],
    junctions: Sequence[Any],
    labels: Sequence[Any],
    trace_result: Any,
    no_text_binary: Optional[np.ndarray],
    px_to_sch: Any,
    grid_scale: float,
    offset_x: float,
    offset_y: float,
    border_margin_px: float = BORDER_MARGIN_PX,
) -> Dict[str, Any]:
    """Audit all pins on one tile and classify every unwired pin into exact buckets."""
    from backend.models import SchematicModel
    from backend.netlist import extract_topology
    from backend.recognition.layout.placement import _assign_component_pin_nets

    schematic = SchematicModel(
        components=list(components), wires=list(wires), junctions=list(junctions), labels=list(labels)
    )
    topo = extract_topology(schematic)
    pin_coord_counts, comp_wpins, labels_by_pt, netxxx_labels_count, netxxx_unique = (
        _index_schematic_pins_and_labels(components, labels)
    )

    elem_pin_nets = getattr(trace_result, "element_pin_nets", None) or {}
    net_to_comp_indices = getattr(trace_result, "net_to_comp_indices", None) or {}
    flag_nets: Set[str] = set((getattr(trace_result, "flag_to_net", None) or {}).values())
    try:
        assigned_comp_pin_nets = _assign_component_pin_nets(trace_result, comp_elements, components)
    except Exception:
        assigned_comp_pin_nets = {}

    counts: Dict[str, int] = defaultdict(int)
    pin_records: List[Dict[str, Any]] = []
    for comp, el in zip(components, comp_elements):
        ctype = str(getattr(comp, "type", "") or "").lower()
        el_type = str(getattr(el, "comp_type", "") or "").lower()
        wpins = comp_wpins.get(comp.id, [])
        if ctype in _SKIP_COMP_TYPES or el_type in _SKIP_COMP_TYPES or not wpins:
            continue
        _audit_component_pins(
            comp, el, wpins=wpins, wires=wires, pin_coord_counts=pin_coord_counts,
            labels_by_pt=labels_by_pt, epn=elem_pin_nets.get(el.id, {}) or {},
            apn=assigned_comp_pin_nets.get(comp.id, {}) or {},
            net_to_comp_indices=net_to_comp_indices, flag_nets=flag_nets,
            no_text_binary=no_text_binary, px_to_sch=px_to_sch, img_w=img_w, img_h=img_h,
            grid_scale=grid_scale, offset_x=offset_x, offset_y=offset_y,
            border_margin_px=border_margin_px, counts=counts, pin_records=pin_records,
        )

    shift_snapshot = _extract_shift_tile_snapshot(
        components=components, comp_elements=comp_elements, wires=wires,
        labels_by_pt=labels_by_pt, pin_coord_counts=pin_coord_counts, topo=topo, comp_wpins=comp_wpins,
    )
    return {
        "tile_id": tile_id, "suite": suite, "image_path": image_path,
        "work_width": int(img_w), "work_height": int(img_h),
        "total_audited_pins": counts["total_audited_pins"],
        "wired_pins": counts["wired_pins"], "nc_pins": counts["nc_pins"],
        "interior_unwired": counts["bucket_a_broken_stub"] + counts["bucket_b_grid_dropped"] + counts["bucket_c_prober_miss"],
        "open_interior": counts["open_interior"],
        "netxxx_only_interior": counts["netxxx_only_interior"],
        "bucket_a_broken_stub": counts["bucket_a_broken_stub"],
        "bucket_b_grid_dropped": counts["bucket_b_grid_dropped"],
        "bucket_c_prober_miss": counts["bucket_c_prober_miss"],
        "bucket_c_with_exit_ink": counts["bucket_c_with_exit_ink"],
        "bucket_c_no_exit_ink": counts["bucket_c_no_exit_ink"],
        "open_bucket_a": counts["open_bucket_a"],
        "open_bucket_b": counts["open_bucket_b"],
        "open_bucket_c": counts["open_bucket_c"],
        "border_clipped": counts["border_clipped"],
        "netxxx_labels": netxxx_labels_count,
        "netxxx_unique_nets": len(netxxx_unique),
        "wire_count": len(wires), "component_count": len(components),
        "unwired_pins": pin_records, "shift_snapshot": shift_snapshot,
    }


def _extract_shift_tile_snapshot(
    *,
    components: Sequence[Any],
    comp_elements: Sequence[Any],
    wires: Sequence[Any],
    labels_by_pt: Dict[Tuple[int, int], List[str]],
    pin_coord_counts: Dict[Tuple[int, int], int],
    topo: Any,
    comp_wpins: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Capture wiring details of HA1137 (Q4), L3 (18uH), C21, and C22 if present."""
    def _pin_wire_state(comp: Any, pin_name: str) -> Dict[str, Any]:
        wps = comp_wpins.get(comp.id, [])
        wp = next((p for p in wps if str(p["name"]) == str(pin_name)), None)
        net = (topo.component_pin_nets.get(comp.id) or {}).get(str(pin_name))
        if wp is None:
            return {"present": False, "wired": False, "net": net, "status": "missing"}
        pt = (int(wp["x"]), int(wp["y"]))
        touches_wire = _point_touches_wire_grid(pt, wires, tol=2)
        shared = pin_coord_counts.get(pt, 0) > 1
        lbls = labels_by_pt.get(pt, [])
        real_lbls = [ln for ln in lbls if not is_synthetic_netxxx_label(ln)]
        netxxx_lbls = [ln for ln in lbls if is_synthetic_netxxx_label(ln)]
        wired = bool(touches_wire or shared or real_lbls)
        status = "wired" if wired else ("netxxx_only" if netxxx_lbls else "open")
        return {"present": True, "wired": wired, "net": net, "status": status}

    # Locate Q4 / HA1137 IC
    ic_pair: Optional[Tuple[Any, Any]] = None
    for comp, el in zip(components, comp_elements):
        if comp.type == "ic" and (
            (comp.refdes or "").upper() == "Q4"
            or "1137" in (comp.part_number or "").upper()
        ):
            ic_pair = (comp, el)
            break
    if ic_pair is None:
        for comp, el in zip(components, comp_elements):
            if comp.type == "ic":
                ic_pair = (comp, el)
                break

    # Locate L3 (18uH), C21, C22
    l3_comp = next(
        (
            c for c in components
            if (c.refdes or "").upper() == "L3"
            or (c.type == "ind" and "18u" in (c.value or "").lower())
        ),
        None,
    )
    c21_comp = next((c for c in components if (c.refdes or "").upper() == "C21"), None)
    c22_comp = next((c for c in components if (c.refdes or "").upper() == "C22"), None)

    ha1137_info: Dict[str, Any] = {"found": False}
    if ic_pair is not None:
        ic_c, ic_el = ic_pair
        ic_pins = (ic_el.ic.ic_pins if ic_el.ic is not None and ic_el.ic.ic_pins else None) or []
        top_pins = [str(ip.pin) for ip in ic_pins if ip.side == "T"]
        bot_pins = [str(ip.pin) for ip in ic_pins if ip.side == "B"]
        top_states = {p: _pin_wire_state(ic_c, p) for p in top_pins}
        ha1137_info = {
            "found": True,
            "refdes": ic_c.refdes or "",
            "part_number": ic_c.part_number or "",
            "total_pins": len(ic_pins),
            "top_pins": top_pins,
            "bottom_pins": bot_pins,
            "top_pin_states": top_states,
            "all_8_top_wired": (
                len(ic_pins) == 16
                and top_pins == [str(k) for k in range(1, 9)]
                and all(top_states[str(k)]["wired"] for k in range(1, 9))
            ),
        }

    def _two_pin_info(comp: Any, p1: str, p2: str) -> Dict[str, Any]:
        if comp is None:
            return {"found": False}
        s1 = _pin_wire_state(comp, p1)
        s2 = _pin_wire_state(comp, p2)
        return {
            "found": True,
            "refdes": comp.refdes or "",
            "value": comp.value or "",
            "pin1": p1,
            "pin2": p2,
            "pin1_state": s1,
            "pin2_state": s2,
            "both_wired": bool(s1["wired"] and s2["wired"]),
        }

    l3_info = _two_pin_info(l3_comp, "1", "2")
    c21_info = _two_pin_info(c21_comp, "1", "2")
    c22_p1, c22_p2 = ("+", "-") if (c22_comp is not None and c22_comp.type == "polcap") else ("1", "2")
    c22_info = _two_pin_info(c22_comp, c22_p1, c22_p2)

    # Check exact physical net links to HA1137 top pins 6, 7, 8
    top_nets = {
        p: st.get("net")
        for p, st in (ha1137_info.get("top_pin_states") or {}).items()
    }
    q4_p6_net = top_nets.get("6")
    q4_p7_net = top_nets.get("7")
    q4_p8_net = top_nets.get("8")

    c21_nets = {
        (c21_info.get("pin1_state") or {}).get("net"),
        (c21_info.get("pin2_state") or {}).get("net"),
    } - {None}
    c22_nets = {
        (c22_info.get("pin1_state") or {}).get("net"),
        (c22_info.get("pin2_state") or {}).get("net"),
    } - {None}
    l3_p1_st = l3_info.get("pin1_state") or {}
    l3_p1_net = l3_p1_st.get("net")

    l3_pin1_to_q4_pin8 = bool(
        l3_info.get("found")
        and l3_p1_st.get("wired")
        and q4_p8_net is not None
        and (ha1137_info.get("top_pin_states", {}).get("8", {}).get("wired"))
        and l3_p1_net == q4_p8_net
    )
    c21_to_q4_pin6 = bool(
        c21_info.get("found")
        and c21_info.get("both_wired")
        and q4_p6_net is not None
        and q4_p6_net in c21_nets
        and "0" in c21_nets
    )
    c22_to_q4_pin7 = bool(
        c22_info.get("found")
        and c22_info.get("both_wired")
        and q4_p7_net is not None
        and q4_p7_net in c22_nets
        and "0" in c22_nets
    )

    return {
        "ha1137": ha1137_info,
        "l3": l3_info,
        "c21": c21_info,
        "c22": c22_info,
        "checks": {
            "ha1137_16pin_top8_wired": bool(ha1137_info.get("all_8_top_wired")),
            "l3_pin1_wired": bool(l3_p1_st.get("wired")),
            "l3_pin1_to_q4_pin8": l3_pin1_to_q4_pin8,
            "c21_wired_to_q4_pin6_and_gnd": c21_to_q4_pin6,
            "c22_wired_to_q4_pin7_and_gnd": c22_to_q4_pin7,
            "all_ok": bool(
                ha1137_info.get("all_8_top_wired")
                and l3_pin1_to_q4_pin8
                and c21_to_q4_pin6
                and c22_to_q4_pin7
            ),
        },
    }


def evaluate_shift_consistency(shift_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize HA1137 / L3 / C21 / C22 consistency across the 4 shifted crops."""
    per_tile: List[Dict[str, Any]] = []
    for res in shift_results:
        snap = res.get("shift_snapshot") or {}
        ha = snap.get("ha1137") or {}
        checks = snap.get("checks") or {}
        per_tile.append({
            "tile_id": res["tile_id"],
            "ha1137_pins": ha.get("total_pins", 0),
            "ha1137_top_pins": ha.get("top_pins", []),
            "ha1137_16pin_top8_wired": bool(checks.get("ha1137_16pin_top8_wired")),
            "l3_pin1_wired": bool(checks.get("l3_pin1_wired")),
            "l3_pin1_to_q4_pin8": bool(checks.get("l3_pin1_to_q4_pin8")),
            "c21_wired_to_q4_pin6_and_gnd": bool(checks.get("c21_wired_to_q4_pin6_and_gnd")),
            "c22_wired_to_q4_pin7_and_gnd": bool(checks.get("c22_wired_to_q4_pin7_and_gnd")),
            "all_ok": bool(checks.get("all_ok")),
            "interior_unwired": res.get("interior_unwired", 0),
            "netxxx_labels": res.get("netxxx_labels", 0),
        })

    n_tiles = len(per_tile)
    all_consistent = n_tiles > 0 and all(item["all_ok"] for item in per_tile)
    return {
        "n_tiles": n_tiles,
        "all_consistent": all_consistent,
        "tiles_passing": sum(1 for item in per_tile if item["all_ok"]),
        "l3_pin1_wired_count": sum(1 for item in per_tile if item["l3_pin1_wired"]),
        "l3_pin1_to_q4_pin8_count": sum(1 for item in per_tile if item["l3_pin1_to_q4_pin8"]),
        "c21_ok_count": sum(1 for item in per_tile if item["c21_wired_to_q4_pin6_and_gnd"]),
        "c22_ok_count": sum(1 for item in per_tile if item["c22_wired_to_q4_pin7_and_gnd"]),
        "ha1137_16pin_top8_wired_count": sum(1 for item in per_tile if item["ha1137_16pin_top8_wired"]),
        "per_tile": per_tile,
    }


# ============================================================================
# Visual overlay rendering
# ============================================================================

def render_audit_overlay(
    *,
    orig_bgr: Optional[np.ndarray],
    orig_gray: Optional[np.ndarray],
    wires: Sequence[Any],
    comp_elements: Sequence[Any],
    components: Sequence[Any],
    grid_scale: float,
    offset_x: float,
    offset_y: float,
    audit_result: Dict[str, Any],
) -> np.ndarray:
    """Render annotated PNG overlay: faint scan, cyan schematic wires, red OPEN circles, orange NET0xx badges."""
    if orig_bgr is not None and orig_bgr.ndim == 3:
        base = orig_bgr.copy()
    elif orig_gray is not None:
        base = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
    else:
        w = int(audit_result.get("work_width", 800))
        h = int(audit_result.get("work_height", 600))
        base = np.full((h, w, 3), 255, dtype=np.uint8)

    # Faint scan background (35% scan + 65% white)
    canvas = np.clip(base.astype(np.float32) * 0.35 + 255.0 * 0.65, 0, 255).astype(np.uint8)
    h, w = canvas.shape[:2]
    gs = max(1e-6, float(grid_scale))

    def _sch_to_px(sx: float, sy: float) -> Tuple[int, int]:
        return (int(round((sx - offset_x) / gs)), int(round((sy - offset_y) / gs)))

    # Subtle component boxes + refdes
    for comp, el in zip(components, comp_elements):
        bx, by, bw, bh = [int(v) for v in el.bbox]
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (185, 195, 205), 1)
        tag = comp.refdes or comp.type
        if tag:
            cv2.putText(
                canvas,
                tag,
                (bx, max(12, by - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (115, 125, 135),
                1,
                cv2.LINE_AA,
            )

    # Cyan final schematic wires
    for wr in wires:
        p1 = _sch_to_px(wr.x1, wr.y1)
        p2 = _sch_to_px(wr.x2, wr.y2)
        cv2.line(canvas, p1, p2, (235, 200, 0), 2, cv2.LINE_AA)

    # Mark unwired pins (with simple vertical staggering so adjacent IC pin badges don't collide)
    bucket_tag = {
        "bucket_a_broken_stub": "A",
        "bucket_b_grid_dropped": "B",
        "bucket_c_prober_miss": "C",
        "border_clipped": "BDR",
    }
    placed_boxes: List[Tuple[int, int, int, int]] = []

    def _find_free_box(bx0: int, by0: int, bw_b: int, bh_b: int) -> Tuple[int, int]:
        def _overlaps(ax0: int, ay0: int, ax1: int, ay1: int) -> bool:
            return any(
                not (ax1 < px0 or ax0 > px1 or ay1 < py0 or ay0 > py1)
                for px0, py0, px1, py1 in placed_boxes
            )

        bx0 = max(2, min(w - bw_b - 2, bx0))
        by0 = max(2, min(h - bh_b - 2, by0))
        for step in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            cand_y = max(2, min(h - bh_b - 2, by0 + step * (bh_b + 3)))
            if not _overlaps(bx0, cand_y, bx0 + bw_b, cand_y + bh_b):
                placed_boxes.append((bx0, cand_y, bx0 + bw_b, cand_y + bh_b))
                return bx0, cand_y
        placed_boxes.append((bx0, by0, bx0 + bw_b, by0 + bh_b))
        return bx0, by0

    for rec in audit_result.get("unwired_pins", []):
        px_i = max(0, min(w - 1, int(round(float(rec["px"])))))
        py_i = max(0, min(h - 1, int(round(float(rec["py"])))))
        btag = bucket_tag.get(rec["bucket"], "?")
        comp_lbl = rec.get("refdes") or rec.get("comp_id") or rec.get("comp_type")
        pin_lbl = f"{comp_lbl}.{rec['pin']}[{btag}]"

        if rec["bucket"] == "border_clipped":
            cv2.circle(canvas, (px_i, py_i), 8, (130, 130, 130), 1, cv2.LINE_AA)
            continue

        if rec["pin_status"] == "open":
            # Vivid red circle on OPEN pins
            cv2.circle(canvas, (px_i, py_i), 13, (25, 25, 235), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px_i, py_i), 4, (25, 25, 235), -1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(pin_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tx, ty_top = _find_free_box(px_i + 15, py_i - th - 4, tw + 4, th + 6)
            cv2.putText(canvas, pin_lbl, (tx, ty_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(canvas, pin_lbl, (tx, ty_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 215), 1, cv2.LINE_AA)
        else:
            # Orange badge on NET0xx-only pins
            net_s = ",".join(rec.get("netxxx_labels_at_pin") or ()) or "NET0xx"
            badge_txt = f"{pin_lbl} {net_s}"
            cv2.circle(canvas, (px_i, py_i), 11, (0, 140, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px_i, py_i), 4, (0, 140, 255), -1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            bx0, by0 = _find_free_box(px_i + 13, py_i - th - 6, tw + 8, th + 6)
            if abs((by0 + (th + 6) // 2) - py_i) > 16:
                cv2.line(canvas, (px_i, py_i), (bx0, by0 + (th + 6) // 2), (0, 140, 255), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bx0, by0), (bx0 + tw + 8, by0 + th + 6), (0, 145, 255), -1)
            cv2.rectangle(canvas, (bx0, by0), (bx0 + tw + 8, by0 + th + 6), (30, 55, 110), 1)
            cv2.putText(
                canvas,
                badge_txt,
                (bx0 + 4, by0 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    # Top header banner with counts & legend
    header_h = 34
    out = np.full((h + header_h, w, 3), (28, 32, 38), dtype=np.uint8)
    out[header_h:, :] = canvas
    hdr = (
        f"{audit_result['suite']}/{audit_result['tile_id']} | "
        f"INT_UNWIRED={audit_result['interior_unwired']} "
        f"(A={audit_result['bucket_a_broken_stub']} B={audit_result['bucket_b_grid_dropped']} C={audit_result['bucket_c_prober_miss']}) | "
        f"OPEN={audit_result['open_interior']} NET0xx_ONLY={audit_result['netxxx_only_interior']} | "
        f"NET0xx_LBL={audit_result['netxxx_labels']} BDR={audit_result['border_clipped']} | "
        f"RED=OPEN  ORANGE=NET0xx  CYAN=WIRE"
    )
    cv2.putText(out, hdr, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
    return out


# ============================================================================
# Pipeline execution per tile & multiprocessing worker
# ============================================================================

def _run_pipeline_on_tile(
    image_path: str,
    *,
    tile_id: str,
    suite: str,
    save_overlay_path: Optional[str] = None,
) -> Dict[str, Any]:
    from types import SimpleNamespace
    from backend.common.scale import (
        context_stroke_width,
        median_text_height,
        param as _sp,
        update_scale,
        use_scale,
    )
    from backend.recognition.stages.s1_scan import (
        _preprocess_vintage_image,
        compute_symbol_normalization as _symbol_normalization,
        decode_gif_bytes,
    )
    from backend.recognition.stages import s2_ocr, s3_components, s4_outlines, s6_layout, s7_values
    from backend.models import CVOptions
    from backend.recognition.wires.repair import estimate_wire_stroke_width
    from backend.vision_model.scale_norm import detector_input_rescale

    t0 = time.perf_counter()
    raw_bytes = Path(image_path).read_bytes()
    opts = CVOptions()

    with use_scale():
        bgr, _ = decode_gif_bytes(raw_bytes)
        sym_norm = _symbol_normalization(bgr, opts)
        pre_info: Dict[str, Any] = {}
        gray, binary, resize_scale, skew_deg, is_dense_sheet = _preprocess_vintage_image(
            bgr,
            opts,
            scale_override=(sym_norm["factor"] if (sym_norm and sym_norm["applied"]) else None),
            info_out=pre_info,
        )
        nn_rescale = 1.0
        if sym_norm and sym_norm["applied"] and bool(_sp("symbol_norm_nn_native")):
            nn_rescale = float(pre_info.get("policy_scale", 1.0)) / max(1e-6, float(resize_scale))
        h, w = binary.shape[:2]

        bgr_work: Optional[np.ndarray] = None
        if abs(skew_deg) < 0.05:
            if bgr.shape[:2] == binary.shape[:2]:
                bgr_work = bgr
            else:
                interp_b = cv2.INTER_CUBIC if resize_scale > 1.0 else cv2.INTER_AREA
                bgr_work = cv2.resize(bgr, (w, h), interpolation=interp_b)

        with detector_input_rescale(nn_rescale):
            update_scale(stroke_w=context_stroke_width(binary))
            bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
            sw = estimate_wire_stroke_width(bin_u8)
            text_layer = s2_ocr.extract_text_layer(
                gray,
                bin_u8,
                bgr=bgr_work,
                stroke_w=sw,
                enable_ocr=bool(opts.enable_ocr),
                is_dense_sheet=is_dense_sheet,
                min_wire_length=opts.min_wire_length,
            )
            update_scale(text_h=median_text_height(text_layer.tokens))
            bg_layer = s4_outlines.BackgroundLayer(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr_work, stroke_width=sw)
            comp_layer = s3_components.extract_components_layer(
                bg_layer,
                text_layer,
                is_dense_sheet=is_dense_sheet,
                use_vision_model=bool(opts.use_vision_model),
                enable_local_ocr=bool(opts.enable_ocr),
            )
            pre_annotated_counts = None
            if opts.enable_ocr and comp_layer.elements:
                ordered_for_ocr = sorted(
                    [el for el in comp_layer.elements if el.comp_type != "ext_port"],
                    key=lambda e: (int(e.cy // 40), int(e.cx)),
                )
                pre_annotated_counts = s3_components.reconcile_pre_wire_ocr_types(
                    bg_layer, text_layer, comp_layer, ordered_for_ocr, is_dense_sheet=is_dense_sheet
                )
            line_layer = s6_layout.extract_line_layer(
                bg_layer,
                text_layer,
                comp_layer,
                resize_scale=resize_scale,
                grid_scale_mult=float(opts.grid_scale),
            )
            labeled_components, labels, _notes, _stats = s7_values.label_circuit_from_layers(
                bg_layer,
                text_layer,
                comp_layer,
                line_layer,
                enable_ocr=bool(opts.enable_ocr),
                is_dense_sheet=is_dense_sheet,
                _pre_annotated_counts=pre_annotated_counts,
            )
            decomp = SimpleNamespace(
                background=bg_layer,
                text=text_layer,
                components=comp_layer,
                lines=line_layer,
                labeled_components=labeled_components,
                labels=labels,
            )

    res = audit_decomposition(
        tile_id=tile_id,
        suite=suite,
        image_path=image_path,
        img_w=w,
        img_h=h,
        components=decomp.labeled_components,
        comp_elements=decomp.lines.comp_elements,
        wires=decomp.lines.wires,
        junctions=decomp.lines.junctions,
        labels=decomp.labels,
        trace_result=decomp.lines.trace_result,
        no_text_binary=decomp.text.no_text_binary,
        px_to_sch=decomp.lines.px_to_sch,
        grid_scale=decomp.lines.grid_scale,
        offset_x=decomp.lines.offset_x,
        offset_y=decomp.lines.offset_y,
    )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)

    if save_overlay_path:
        # Render overlay only when the tile has unwired pins, NET0xx labels, or belongs to shift
        needs_ov = (
            int(res.get("interior_unwired", 0)) > 0
            or int(res.get("netxxx_labels", 0)) > 0
            or suite == "shift"
        )
        if needs_ov:
            ov = render_audit_overlay(
                orig_bgr=decomp.background.orig_bgr,
                orig_gray=decomp.background.orig_gray,
                wires=decomp.lines.wires,
                comp_elements=decomp.lines.comp_elements,
                components=decomp.labeled_components,
                grid_scale=decomp.lines.grid_scale,
                offset_x=decomp.lines.offset_x,
                offset_y=decomp.lines.offset_y,
                audit_result=res,
            )
            out_p = Path(save_overlay_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_p), ov)
            res["overlay_path"] = str(out_p)

    return res


def _worker_init(env_overrides: Dict[str, str]) -> None:
    for k, v in env_overrides.items():
        os.environ[k] = v


def _worker_task(spec: Dict[str, Any]) -> Dict[str, Any]:
    return _run_pipeline_on_tile(
        spec["image_path"],
        tile_id=spec["tile_id"],
        suite=spec["suite"],
        save_overlay_path=spec.get("save_overlay_path"),
    )


# ============================================================================
# Aggregation & reporting
# ============================================================================

def aggregate_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    sum_keys = (
        "total_audited_pins",
        "wired_pins",
        "nc_pins",
        "interior_unwired",
        "open_interior",
        "netxxx_only_interior",
        "bucket_a_broken_stub",
        "bucket_b_grid_dropped",
        "bucket_c_prober_miss",
        "bucket_c_with_exit_ink",
        "bucket_c_no_exit_ink",
        "open_bucket_a",
        "open_bucket_b",
        "open_bucket_c",
        "border_clipped",
        "netxxx_labels",
        "netxxx_unique_nets",
        "wire_count",
        "component_count",
    )

    def _agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"tiles": len(rows)}
        for k in sum_keys:
            out[k] = sum(int(r.get(k, 0)) for r in rows)
        tot_int_plus_wired = out["wired_pins"] + out["interior_unwired"]
        out["interior_wired_rate"] = round(
            out["wired_pins"] / float(tot_int_plus_wired), 4
        ) if tot_int_plus_wired > 0 else 1.0
        out["zero_unwired_tiles"] = sum(1 for r in rows if int(r.get("interior_unwired", 0)) == 0)
        out["mean_elapsed_s"] = round(
            sum(float(r.get("elapsed_s", 0.0)) for r in rows) / max(1, len(rows)), 3
        )
        return out

    by_suite: Dict[str, Dict[str, Any]] = {}
    for sname in ("eval20", "hires", "shift"):
        rows = [r for r in results if r.get("suite") == sname]
        if rows:
            by_suite[sname] = _agg(rows)

    summary: Dict[str, Any] = {
        "overall": _agg(results),
        "by_suite": by_suite,
    }
    shift_rows = [r for r in results if r.get("suite") == "shift"]
    if shift_rows:
        summary["shift_check"] = evaluate_shift_consistency(shift_rows)
    return summary


def format_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    cfg = payload.get("config") or {}
    lines.append(
        f"=== WIRE AUDIT (suite={cfg.get('suite')} wall={payload.get('wall_s', 0):.1f}s) ==="
    )
    hdr = (
        f"{'Suite':8s} {'Tiles':>5s} {'Pins':>5s} {'Wired%':>7s} {'IntUnw':>6s} "
        f"{'OPEN':>5s} {'NET0xP':>6s} {'BktA':>5s} {'BktB':>5s} {'BktC(ink)':>10s} "
        f"{'Border':>6s} {'NET0xx':>6s}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    def _row(label: str, agg: Dict[str, Any]) -> str:
        c_str = f"{agg['bucket_c_prober_miss']}({agg['bucket_c_with_exit_ink']})"
        return (
            f"{label:8s} {agg['tiles']:5d} {agg['total_audited_pins']:5d} "
            f"{agg['interior_wired_rate'] * 100.0:6.2f}% {agg['interior_unwired']:6d} "
            f"{agg['open_interior']:5d} {agg['netxxx_only_interior']:6d} "
            f"{agg['bucket_a_broken_stub']:5d} {agg['bucket_b_grid_dropped']:5d} "
            f"{c_str:>10s} {agg['border_clipped']:6d} {agg['netxxx_labels']:6d}"
        )

    for sname in ("eval20", "hires", "shift"):
        if sname in payload["summary"]["by_suite"]:
            lines.append(_row(sname, payload["summary"]["by_suite"][sname]))
    lines.append("-" * len(hdr))
    lines.append(_row("TOTAL", payload["summary"]["overall"]))

    # Top worst tiles
    worst = sorted(
        payload.get("tiles", []),
        key=lambda r: (
            -int(r.get("interior_unwired", 0)),
            -int(r.get("open_interior", 0)),
            -int(r.get("netxxx_labels", 0)),
            r["tile_id"],
        ),
    )
    bad = [r for r in worst if int(r.get("interior_unwired", 0)) > 0 or int(r.get("netxxx_labels", 0)) > 0]
    if bad:
        lines.append("\nTop worst tiles:")
        for r in bad[:15]:
            lines.append(
                f"  {r['suite']:6s} {r['tile_id']:34s} "
                f"int_unw={r['interior_unwired']:2d} (open={r['open_interior']:2d} net0x_only={r['netxxx_only_interior']:2d}) "
                f"[A={r['bucket_a_broken_stub']:2d} B={r['bucket_b_grid_dropped']:2d} "
                f"C={r['bucket_c_prober_miss']:2d}(ink={r['bucket_c_with_exit_ink']:2d})] "
                f"bdr={r['border_clipped']:2d} net0xx={r['netxxx_labels']:2d}"
            )

    # Shift check report
    sc = payload["summary"].get("shift_check")
    if sc:
        lines.append(
            f"\nShift Consistency Check (HA1137/Q4 + L3 18uH + C21 + C22): "
            f"{sc['tiles_passing']}/{sc['n_tiles']} PASS (consistent={sc['all_consistent']})"
        )
        for item in sc["per_tile"]:
            lines.append(
                f"  {item['tile_id']:34s} "
                f"HA1137={item['ha1137_pins']:2d}p(top8={'OK' if item['ha1137_16pin_top8_wired'] else 'FAIL'}) "
                f"L3.1={'OK' if item['l3_pin1_to_q4_pin8'] else ('WIRED_DIFF' if item['l3_pin1_wired'] else 'OPEN')} "
                f"C21={'OK' if item['c21_wired_to_q4_pin6_and_gnd'] else 'FAIL'} "
                f"C22={'OK' if item['c22_wired_to_q4_pin7_and_gnd'] else 'FAIL'} "
                f"int_unw={item['interior_unwired']} net0xx={item['netxxx_labels']}"
            )

    ov_paths = payload.get("saved_overlays") or []
    if ov_paths:
        lines.append(f"\nSaved {len(ov_paths)} overlays -> {Path(ov_paths[0]).parent}")

    return "\n".join(lines)


def run_wire_audit(
    *,
    suite: str = "all",
    workers: int = 4,
    save_overlays_dir: Optional[str] = None,
    max_overlays: int = 12,
    tile_filter: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute wire audit across selected suite(s) and return full structured payload."""
    env_overrides: Dict[str, str] = {}
    if "RETROSCHEM_DATA_ROOT" in os.environ:
        env_overrides["RETROSCHEM_DATA_ROOT"] = os.environ["RETROSCHEM_DATA_ROOT"]

    specs = discover_suite_tiles(suite, tile_filter=tile_filter)
    ov_dir: Optional[Path] = None
    if save_overlays_dir:
        ov_dir = Path(save_overlays_dir)
        ov_dir.mkdir(parents=True, exist_ok=True)
        for sp in specs:
            sp["save_overlay_path"] = str(ov_dir / f"_staging_{sp['suite']}_{sp['tile_id']}.png")

    t_start = time.perf_counter()
    results: List[Dict[str, Any]] = []

    if workers <= 1 or len(specs) <= 1:
        for idx, spec in enumerate(specs, start=1):
            r = _worker_task(spec)
            results.append(r)
            if not quiet:
                print(
                    f"[{idx}/{len(specs)}] {r['suite']:6s} {r['tile_id']:34s} "
                    f"int_unw={r['interior_unwired']:2d} [A={r['bucket_a_broken_stub']} "
                    f"B={r['bucket_b_grid_dropped']} C={r['bucket_c_prober_miss']}] "
                    f"net0xx={r['netxxx_labels']} ({r['elapsed_s']:.2f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_worker_init,
            initargs=(env_overrides,),
        ) as ex:
            futs = {ex.submit(_worker_task, spec): spec for spec in specs}
            done_n = 0
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                done_n += 1
                if not quiet:
                    print(
                        f"[{done_n}/{len(specs)}] {r['suite']:6s} {r['tile_id']:34s} "
                        f"int_unw={r['interior_unwired']:2d} [A={r['bucket_a_broken_stub']} "
                        f"B={r['bucket_b_grid_dropped']} C={r['bucket_c_prober_miss']}] "
                        f"net0xx={r['netxxx_labels']} ({r['elapsed_s']:.2f}s)",
                        flush=True,
                    )

    # Restore deterministic suite + tile_id ordering
    suite_order = {"eval20": 0, "hires": 1, "shift": 2}
    results.sort(key=lambda r: (suite_order.get(r["suite"], 99), r["tile_id"]))

    # Finalize ranked overlays for top worst unwired-pin tiles (+ failing shift tiles) in 1 pass
    saved_overlays: List[str] = []
    if ov_dir is not None:
        ranked = sorted(
            results,
            key=lambda r: (
                -int(r.get("interior_unwired", 0)),
                -int(r.get("open_interior", 0)),
                -int(r.get("netxxx_labels", 0)),
                r["tile_id"],
            ),
        )
        chosen: List[Dict[str, Any]] = [
            r for r in ranked
            if r.get("overlay_path")
            and (int(r.get("interior_unwired", 0)) > 0 or int(r.get("netxxx_labels", 0)) > 0)
        ][: max(1, int(max_overlays))]
        chosen_ids = {(r["suite"], r["tile_id"]) for r in chosen}
        for r in results:
            if r["suite"] == "shift" and r.get("overlay_path") and (r["suite"], r["tile_id"]) not in chosen_ids:
                sc_ok = bool(((r.get("shift_snapshot") or {}).get("checks") or {}).get("all_ok"))
                if not sc_ok or len(chosen) < max(1, int(max_overlays)):
                    chosen.append(r)
                    chosen_ids.add((r["suite"], r["tile_id"]))

        kept_staging: Set[str] = set()
        for rank, r in enumerate(chosen, start=1):
            src_s = r.get("overlay_path")
            if not src_s:
                continue
            src_p = Path(src_s)
            dst_p = ov_dir / f"{rank:02d}_{r['suite']}_{r['tile_id']}.png"
            if src_p.exists():
                src_p.replace(dst_p)
                r["overlay_path"] = str(dst_p)
                saved_overlays.append(str(dst_p))
                kept_staging.add(src_s)

        # Clean up any unranked staging overlays
        for r in results:
            src_s = r.get("overlay_path")
            if src_s and src_s not in kept_staging and Path(src_s).name.startswith("_staging_"):
                Path(src_s).unlink(missing_ok=True)
                r.pop("overlay_path", None)

    wall_s = round(time.perf_counter() - t_start, 2)
    payload: Dict[str, Any] = {
        "config": {
            "suite": suite,
            "workers": int(workers),
            "border_margin_px": BORDER_MARGIN_PX,
        },
        "wall_s": wall_s,
        "summary": aggregate_results(results),
        "saved_overlays": saved_overlays,
        "tiles": results,
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tools/wire_audit.py",
        description="Audit wire tracing & grid routing unwired pins across eval20, hires, and shift suites.",
    )
    p.add_argument(
        "--suite",
        choices=["eval20", "hires", "shift", "all"],
        default="all",
        help="Benchmark suite to run (default: all).",
    )
    p.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Write full structured JSON audit report to this path.",
    )
    p.add_argument(
        "--save-overlays",
        dest="save_overlays",
        default=None,
        help="Directory to save annotated PNG overlays for the top worst unwired-pin tiles.",
    )
    p.add_argument(
        "--max-overlays",
        type=int,
        default=12,
        help="Maximum number of worst-tile overlays to save when --save-overlays is set (default: 12).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4).",
    )
    p.add_argument(
        "--tiles",
        nargs="*",
        default=None,
        help="Optional subset of tile IDs or filenames to evaluate.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-tile progress lines.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_wire_audit(
        suite=args.suite,
        workers=args.workers,
        save_overlays_dir=args.save_overlays,
        max_overlays=args.max_overlays,
        tile_filter=args.tiles,
        quiet=args.quiet,
    )
    print("\n" + format_report(payload), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
