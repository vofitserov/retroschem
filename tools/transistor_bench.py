#!/usr/bin/env python3
"""Transistor orientation / pin-side benchmark against Gemini GT in training/benchmarks/transistors.

Tile mode (default): runs the layered pipeline on every GT tile (<= 2200 px), matches predicted
transistors to GT by image position and scores type, per-terminal side, full orientation, C/E swaps,
base errors and pin wiring.
Full mode (--full): runs the large-sheet path on toshiba_sa725 / yamaha_cr620 / pioneer_sx550 with
the tile GT mapped to full-sheet coordinates (deduplicated across overlapping tiles) and also
reports full-sheet detection recall.

Predicted side of a terminal = dominant axis of (world pin - world body-bbox center) in schematic
coordinates (+x right, +y down, same as the image; see vintage_library.transform_point and the
npn R0 pin table C(64,0) B(0,48) E(64,96) -> C=U, B=L, E=D).
GT side = direction the lead/wire travels as it leaves the symbol body. "lenient" also accepts the
side of the GT exit point relative to the GT center (dominant axis).

Usage:
  ./.venv/bin/python tools/transistor_bench.py                # tile mode
  ./.venv/bin/python tools/transistor_bench.py --full [--sheets toshiba_sa725 ...]
Writes tools/ablation_results/transistor_bench_<tiles|full>.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

GT_DIR = REPO / "training/benchmarks/transistors"
RESULTS = REPO / "tools/ablation_results"
TX_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
FAMILY = {"npn": "bjt", "pnp": "bjt", "njf": "jfet", "pjf": "jfet", "nmos": "mos", "pmos": "mos"}
ROLE = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}  # map FET terminals to BJT roles
ROLES = ("B", "C", "E")
SIDE_VEC = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}
ROTS = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")
FULL_SHEETS = {
    "toshiba_sa725": "schematics/toshiba_sa725.jpg",
    "yamaha_cr620": "schematics/yamaha_cr620.jpg",
    "pioneer_sx550": "schematics/pioneer_sx550.png",
}


def side_of(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "R" if dx > 0 else "L"
    return "D" if dy > 0 else "U"


# --------------------------------------------------------------------------- GT
def load_gt(name: str = "manifest.json") -> List[Dict[str, Any]]:
    man = json.loads((GT_DIR / name).read_text())
    out = []
    for e in man["tiles"]:
        g = json.loads((REPO / e["gt_path"]).read_text())
        g.update({k: e[k] for k in ("split", "source_schematic") if k in e})
        # zoomed verification rejected the symbol as a transistor -> drop
        g["transistors"] = [t for t in g["transistors"] if t.get("verify") != "zoom_says_not_transistor"]
        out.append(g)
    return out


def gt_instance(t: Dict[str, Any], w: int, h: int, ox: float = 0.0, oy: float = 0.0, s: float = 1.0) -> Dict[str, Any]:
    """GT transistor in pixel coords (tile px * s + offset)."""
    cx, cy = t["cx_norm"] * w, t["cy_norm"] * h
    sides, pos_sides, exits = {}, {}, {}
    for term in t["terminals"]:
        r = ROLE[term["name"]]
        sides[r] = term["side"]
        if term.get("exit_x_norm") is not None and term.get("exit_y_norm") is not None:
            pos_sides[r] = side_of(term["exit_x_norm"] * w - cx, term["exit_y_norm"] * h - cy)
            exits[r] = (ox + term["exit_x_norm"] * w * s, oy + term["exit_y_norm"] * h * s)
    return {
        "cx": ox + cx * s, "cy": oy + cy * s, "half": max(8.0, t["half_size_norm"] * w) * s,
        "type": t["type"], "refdes": t.get("refdes"), "part_number": t.get("part_number"),
        "sides": sides, "pos_sides": pos_sides, "exits": exits, "partial": bool(t.get("is_partial_on_border")),
        "has_circle": bool(t.get("has_circle")), "confidence": t.get("confidence", "high"),
        "edge_margin": min(cx, cy, w - cx, h - cy) * s, "verify": t.get("verify"),
    }


# ----------------------------------------------------------------------- symbol geometry
def canonical_rotations(ptype: str, gt_sides: Dict[str, str]) -> List[str]:
    """Rotations of the library symbol whose pin sides equal the GT sides (empty -> non-canonical GT)."""
    from types import SimpleNamespace

    out = []
    for rot in ROTS:
        comp = SimpleNamespace(type=ptype, x=0, y=0, rotation=rot, custom_pins=None, custom_bbox=None, value="", refdes="", params={}, annotations={})
        if pred_sides(comp) == {r: gt_sides.get(r) for r in ROLES}:
            out.append(rot)
    return out


def pred_sides(comp: Any) -> Dict[str, str]:
    from backend.vintage_library import get_component_world_bbox, get_component_world_pins

    pins = get_component_world_pins(comp)
    bb = None
    try:
        bb = get_component_world_bbox(comp)
    except Exception:
        bb = None
    if bb:
        cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
    else:
        cx = sum(p["x"] for p in pins) / max(1, len(pins))
        cy = sum(p["y"] for p in pins) / max(1, len(pins))
    out = {}
    for p in pins:
        r = ROLE.get(str(p["name"]).upper())
        if r:
            out[r] = side_of(p["x"] - cx, p["y"] - cy)
    return out


def pin_wiring(comp: Any, sch: Any, topo: Any, gt_sides: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """Per role: wired (pin touches wire/label/other pin) and wire directions leaving the pin."""
    from backend.netlist import point_on_segment as point_on_wire
    from backend.vintage_library import get_component_world_pins

    unconnected = {(c.id, n) for c, n, _ in topo.unconnected_pins}
    out = {}
    for p in get_component_world_pins(comp):
        r = ROLE.get(str(p["name"]).upper())
        if not r:
            continue
        px, py = int(p["x"]), int(p["y"])
        dirs = set()
        for w in sch.wires:
            if not point_on_wire((px, py), w, 2):
                continue
            for ex, ey in ((w.x1, w.y1), (w.x2, w.y2)):
                if abs(ex - px) + abs(ey - py) > 2:
                    dirs.add(side_of(ex - px, ey - py))
        out[r] = {
            "wired": (comp.id, p["name"]) not in unconnected,
            "wire_dirs": sorted(dirs),
            "wire_toward_gt": gt_sides.get(r) in dirs,
        }
    return out


def _seg_dist(px: float, py: float, w: Any) -> float:
    x1, y1, x2, y2 = float(w.x1), float(w.y1), float(w.x2), float(w.y2)
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def net_correctness(comp: Any, sch: Any, topo: Any, g: Dict[str, Any]) -> Dict[str, Optional[bool]]:
    """Per role: does the pin's net equal the net of the predicted wire found just outside the symbol
    along the GT lead (GT exit point pushed outward along the GT side)? None = no wire found there.
    The probe uses the schematic image_transform (image px -> schematic units)."""
    tf = getattr(sch, "image_transform", None) or {}
    sc = float(tf.get("scale") or 0.0)
    if sc <= 0:
        return {}
    ox, oy = float(tf.get("offset_x", 0.0)), float(tf.get("offset_y", 0.0))
    pin_nets = topo.component_pin_nets.get(comp.id, {})
    role_net = {ROLE.get(str(k).upper()): v for k, v in pin_nets.items()}
    unconnected = {n for c, n, _ in topo.unconnected_pins if c.id == comp.id}
    unconnected_roles = {ROLE.get(str(n).upper()) for n in unconnected}
    half_s = g["half"] * sc
    tol = max(8.0, 0.22 * half_s)
    out: Dict[str, Optional[bool]] = {}
    for r in ROLES:
        ex = g["exits"].get(r)
        side = g["sides"].get(r)
        if ex is None or side not in SIDE_VEC:
            out[r] = None
            continue
        vx, vy = SIDE_VEC[side]
        found = None
        for k in (0.35, 0.6, 0.9):
            px = (ex[0] + vx * k * g["half"]) * sc + ox
            py = (ex[1] + vy * k * g["half"]) * sc + oy
            best = None
            for w in sch.wires:
                d = _seg_dist(px, py, w)
                # prefer wires running along the lead (a perpendicular wire is usually a crossing)
                along = (w.y1 == w.y2) if vx else (w.x1 == w.x2)
                key = (0 if along else 1, d)
                if d <= tol and (best is None or key < best[0]):
                    best = (key, w)
            if best is not None:
                found = topo.point_to_net.get((int(best[1].x1), int(best[1].y1)))
                break
        if found is None:
            out[r] = None
        else:
            out[r] = (r not in unconnected_roles) and role_net.get(r) == found
    return out


# ------------------------------------------------------------------------ pipeline
def run_pipeline(img_path: Path):
    from backend.models import CVOptions
    from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif

    res = extract_schematic_from_gif(img_path.read_bytes(), filename=img_path.name, options=CVOptions())
    return res["schematic"], res.get("image_meta") or res.get("meta") or {}


def pred_list(sch: Any) -> List[Dict[str, Any]]:
    out = []
    for c in sch.components:
        if not c.source_bbox:
            continue
        x, y, bw, bh = c.source_bbox
        out.append({"comp": c, "cx": x + bw / 2.0, "cy": y + bh / 2.0, "size": max(bw, bh)})
    return out


def check_y_axis(sch: Any) -> Optional[Tuple[float, float]]:
    """Correlation of component schematic x/y with image bbox centers (both must be > 0: y grows down)."""
    pts = [(c.x, c.y, c.source_bbox[0] + c.source_bbox[2] / 2, c.source_bbox[1] + c.source_bbox[3] / 2)
           for c in sch.components if c.source_bbox]
    if len(pts) < 3:
        return None

    def corr(a, b):
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        sa = math.sqrt(sum((v - ma) ** 2 for v in a)) or 1
        sb = math.sqrt(sum((v - mb) ** 2 for v in b)) or 1
        return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)

    return corr([p[0] for p in pts], [p[2] for p in pts]), corr([p[1] for p in pts], [p[3] for p in pts])


def match_and_score(gts: List[Dict[str, Any]], preds: List[Dict[str, Any]], sch: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    from backend.netlist import extract_topology

    topo = extract_topology(sch)
    tx_preds = [p for p in preds if p["comp"].type in TX_TYPES]
    cands = []
    for gi, g in enumerate(gts):
        tol = max(20.0, 1.2 * g["half"])  # 0.6 x symbol size
        for pi, p in enumerate(tx_preds):
            d = math.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"])
            if d <= tol:
                cands.append((d, gi, pi))
    cands.sort()
    gmatch: Dict[int, int] = {}
    used = set()
    for d, gi, pi in cands:
        if gi in gmatch or pi in used:
            continue
        gmatch[gi] = pi
        used.add(pi)
    rows = []
    for gi, g in enumerate(gts):
        row = {**ctx, "gt_type": g["type"], "refdes": g["refdes"], "part_number": g["part_number"],
               "gt_cx": round(g["cx"], 1), "gt_cy": round(g["cy"], 1), "gt_half": round(g["half"], 1),
               "gt_sides": g["sides"], "gt_pos_sides": g["pos_sides"], "has_circle": g["has_circle"],
               "gt_confidence": g["confidence"], "gt_verify": g.get("verify"), "partial": g["partial"]}
        if gi not in gmatch:
            row["detected"] = False
            near = None
            for p in preds:
                d = math.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"])
                if d <= max(20.0, 1.2 * g["half"]) and (near is None or d < near[0]):
                    near = (d, p["comp"].type)
            row["nearest_other"] = near[1] if near else None
            rows.append(row)
            continue
        p = tx_preds[gmatch[gi]]
        c = p["comp"]
        ps = pred_sides(c)
        gs = g["sides"]
        row.update({
            "detected": True, "pred_type": c.type, "pred_rotation": c.rotation, "pred_refdes": c.refdes or None,
            "pred_part_number": c.part_number or None,
            "type_refined_from": (c.annotations or {}).get("type_refined_from"),
            "evidence": {k: (c.annotations or {}).get(k) for k in ("vision_type", "arrow_polarity", "arrow_emitter", "arrow_margin", "arrow_anchors", "polarity_votes")},
            "pred_cx": round(p["cx"], 1), "pred_cy": round(p["cy"], 1), "pred_custom_pins": bool(c.custom_pins),
            "type_correct": c.type == g["type"], "family_correct": FAMILY[c.type] == FAMILY[g["type"]],
            "pred_sides": ps,
        })
        side_ok = {r: ps.get(r) == gs.get(r) for r in ROLES}
        side_ok_len = {r: side_ok[r] or (ps.get(r) is not None and ps.get(r) == g["pos_sides"].get(r)) for r in ROLES}
        row["side_ok"] = side_ok
        row["side_ok_lenient"] = side_ok_len
        row["orient_ok"] = all(side_ok.values())
        row["orient_ok_lenient"] = all(side_ok_len.values())
        row["ce_swap"] = (gs.get("C") != gs.get("E") and ps.get("C") == gs.get("E") and ps.get("E") == gs.get("C"))
        row["b_wrong"] = not side_ok["B"]
        canon = canonical_rotations(c.type, gs)
        row["gt_canonical_rotations"] = canon
        row["gt_canonical"] = bool(canon)
        wiring = pin_wiring(c, sch, topo, gs)
        row["pin_wiring"] = wiring
        row["pins_wired"] = sum(1 for r in ROLES if wiring.get(r, {}).get("wired"))
        row["pins_wire_toward_gt"] = sum(1 for r in ROLES if wiring.get(r, {}).get("wire_toward_gt"))
        nc = net_correctness(c, sch, topo, g)
        row["net_ok"] = nc
        row["pins_net_probed"] = sum(1 for r in ROLES if nc.get(r) is not None)
        row["pins_net_ok"] = sum(1 for r in ROLES if nc.get(r))
        row["all3_net_ok"] = row["pins_net_probed"] == 3 and row["pins_net_ok"] == 3
        rows.append(row)
    return rows


# ------------------------------------------------------------------------- report
def pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:5.1f}%" if b else "   - "


def summarize(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    groups["TOTAL"] = list(rows)
    out = []
    for k in sorted(groups, key=lambda s: (s == "TOTAL", s)):
        rs = [r for r in groups[k] if not r["partial"]]
        det = [r for r in rs if r["detected"]]
        n, nd = len(rs), len(det)
        s = {
            key: k, "gt": n, "detected": nd,
            "type_ok": sum(r["type_correct"] for r in det),
            "B_ok": sum(r["side_ok"]["B"] for r in det), "C_ok": sum(r["side_ok"]["C"] for r in det),
            "E_ok": sum(r["side_ok"]["E"] for r in det), "orient_ok": sum(r["orient_ok"] for r in det),
            "orient_ok_lenient": sum(r["orient_ok_lenient"] for r in det),
            "ce_swap": sum(r["ce_swap"] for r in det), "b_wrong": sum(r["b_wrong"] for r in det),
            "gt_canonical": sum(r["gt_canonical"] for r in det),
            "orient_ok_canonical": sum(r["orient_ok"] for r in det if r["gt_canonical"]),
            "pins_wired": sum(r["pins_wired"] for r in det), "pins_toward": sum(r["pins_wire_toward_gt"] for r in det),
            "all3_wired": sum(r["pins_wired"] == 3 for r in det),
            "net_probed": sum(r["pins_net_probed"] for r in det), "net_ok": sum(r["pins_net_ok"] for r in det),
            "net3_n": sum(r["pins_net_probed"] == 3 for r in det), "net3_ok": sum(r["all3_net_ok"] for r in det),
        }
        out.append(s)
    return out


def print_table(summ: List[Dict[str, Any]], key: str) -> str:
    hdr = (f"{key:16s} {'GT':>4s} {'recall':>7s} {'type':>7s} {'B side':>7s} {'C side':>7s} {'E side':>7s} "
           f"{'orient':>7s} {'or.len':>7s} {'or|can':>7s} {'C/E sw':>7s} {'B wrg':>7s} {'pinsW':>7s} {'3wired':>7s} {'wire>GT':>7s} {'netOK':>7s} {'net3OK':>7s}")
    lines = [hdr, "-" * len(hdr)]
    for s in summ:
        nd = s["detected"]
        lines.append(
            f"{s[key]:16s} {s['gt']:4d} {pct(nd, s['gt']):>7s} {pct(s['type_ok'], nd):>7s} {pct(s['B_ok'], nd):>7s} "
            f"{pct(s['C_ok'], nd):>7s} {pct(s['E_ok'], nd):>7s} {pct(s['orient_ok'], nd):>7s} {pct(s['orient_ok_lenient'], nd):>7s} "
            f"{pct(s['orient_ok_canonical'], s['gt_canonical']):>7s} {pct(s['ce_swap'], nd):>7s} {pct(s['b_wrong'], nd):>7s} "
            f"{pct(s['pins_wired'], 3 * nd):>7s} {pct(s['all3_wired'], nd):>7s} {pct(s['pins_toward'], 3 * nd):>7s} "
            f"{pct(s['net_ok'], s['net_probed']):>7s} {pct(s['net3_ok'], s['net3_n']):>7s}")
    txt = "\n".join(lines)
    print(txt)
    return txt


def failure_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    det = [r for r in rows if r["detected"] and not r["partial"]]
    fs: Dict[str, Any] = {}
    fs["pred_rotation_hist"] = Counter(r["pred_rotation"] for r in det)
    fs["orient_ok_by_pred_rotation"] = {rot: f"{sum(r['orient_ok'] for r in det if r['pred_rotation'] == rot)}/{n}"
                                        for rot, n in fs["pred_rotation_hist"].items()}
    fs["gt_config_hist"] = Counter("B{B} C{C} E{E}".format(**{k: r["gt_sides"].get(k, "?") for k in ROLES}) for r in det)
    fs["orient_ok_by_gt_config"] = {cfg: f"{sum(r['orient_ok'] for r in det if 'B{B} C{C} E{E}'.format(**{k: r['gt_sides'].get(k, '?') for k in ROLES}) == cfg)}/{n}"
                                    for cfg, n in fs["gt_config_hist"].items()}
    fs["error_patterns"] = Counter(
        "gt B{B} C{C} E{E}".format(**{k: r["gt_sides"].get(k, "?") for k in ROLES})
        + " -> pred B{B} C{C} E{E}".format(**{k: r["pred_sides"].get(k, "?") for k in ROLES}) + f" ({r['pred_rotation']})"
        for r in det if not r["orient_ok"]).most_common(25)
    fs["type_confusions"] = Counter(f"{r['gt_type']}->{r['pred_type']}" for r in det if not r["type_correct"])
    fs["missed_nearest_other"] = Counter(str(r.get("nearest_other")) for r in rows if not r["detected"] and not r["partial"])
    fs["missed_has_circle"] = Counter(str(r["has_circle"]) for r in rows if not r["detected"] and not r["partial"])
    fs["recall_by_circle"] = {str(hc): f"{sum(r['detected'] for r in rows if r['has_circle'] == hc and not r['partial'])}/"
                                       f"{sum(1 for r in rows if r['has_circle'] == hc and not r['partial'])}" for hc in (True, False)}
    fs["custom_pins_used"] = sum(r["pred_custom_pins"] for r in det)
    return {k: (dict(v) if isinstance(v, Counter) else v) for k, v in fs.items()}


# --------------------------------------------------------------------------- modes
def tile_mode(args) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import cv2

    rows: List[Dict[str, Any]] = []
    yaxis = []
    tiles = load_gt()
    if args.tiles:
        tiles = [g for g in tiles if g["tile_id"] in set(args.tiles)]
    if args.limit:
        tiles = tiles[: args.limit]
    for i, g in enumerate(tiles):
        if not g["transistors"]:
            continue
        img = REPO / g["image_path"]
        h, w = cv2.imread(str(img)).shape[:2]
        assert max(h, w) <= 2200, img
        t0 = time.time()
        sch, _ = run_pipeline(img)
        ya = check_y_axis(sch)
        if ya:
            yaxis.append(ya)
        gts = [gt_instance(t, w, h) for t in g["transistors"]]
        ctx = {"tile_id": g["tile_id"], "brand": g["brand"], "schematic_id": g["schematic_id"], "bench_source": g["bench_source"]}
        r = match_and_score(gts, pred_list(sch), sch, ctx)
        rows.extend(r)
        print(f"[{i + 1}/{len(tiles)}] {g['tile_id']:40s} gt={len(gts):2d} det={sum(x['detected'] for x in r):2d} "
              f"orient_ok={sum(x.get('orient_ok', False) for x in r):2d} ({time.time() - t0:.1f}s)", flush=True)
    meta = {"y_axis_corr_mean": [round(sum(a[0] for a in yaxis) / max(1, len(yaxis)), 3),
                                 round(sum(a[1] for a in yaxis) / max(1, len(yaxis)), 3)]}
    return rows, meta


def full_gt(sheet: str, tiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """GT on the full (upright) sheet, deduplicated across overlapping tiles (keep the most-interior copy)."""
    inst = []
    for g in tiles:
        if g["schematic_id"] != sheet:
            continue
        w, h = g["image_size"]
        x0, y0, x1, y1 = g["native_xyxy"]
        s = (x1 - x0) / float(w)
        for t in g["transistors"]:
            gi = gt_instance(t, w, h, x0, y0, s)
            gi["tile_id"] = g["tile_id"]
            inst.append(gi)
    # most-interior (and non-partial) first
    inst.sort(key=lambda r: (r["partial"], -r["edge_margin"]))
    kept: List[Dict[str, Any]] = []
    for r in inst:
        dup = None
        for k in kept:
            if math.hypot(k["cx"] - r["cx"], k["cy"] - r["cy"]) <= max(30.0, 1.0 * max(k["half"], r["half"])):
                dup = k
                break
        if dup is None:
            kept.append(r)
        else:
            dup.setdefault("seen_in", [dup["tile_id"]]).append(r["tile_id"])
            if not dup.get("refdes") and r.get("refdes"):
                dup["refdes"] = r["refdes"]
    for k in kept:
        k["partial"] = False if k["edge_margin"] > k["half"] else k["partial"]
    return kept


def full_mode(args) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    man = json.loads((REPO / "training/sources/tiles/manifest.json").read_text())
    # complete-coverage grid GT (tiles_1000 only covers selected regions of each sheet)
    sheet_gt = GT_DIR / "sheet_manifest.json"
    tiles = load_gt("sheet_manifest.json") if sheet_gt.exists() else load_gt()
    meta: Dict[str, Any] = {"gt_source": sheet_gt.name if sheet_gt.exists() else "manifest.json (partial coverage!)"}
    rows: List[Dict[str, Any]] = []
    for sheet in args.sheets:
        rot_expected = int(man["schematics"][sheet].get("rotate_ccw", 0))
        gts = full_gt(sheet, tiles)
        t0 = time.time()
        img = REPO / FULL_SHEETS[sheet]
        from backend.models import CVOptions
        from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif

        res = extract_schematic_from_gif(img.read_bytes(), filename=img.name, options=CVOptions())
        sch = res["schematic"]
        rot = None
        for k in ("image_meta", "meta", "img_meta"):
            if isinstance(res.get(k), dict) and "page_rotation_deg" in res[k]:
                rot = res[k]["page_rotation_deg"]
        dt = time.time() - t0
        preds = pred_list(sch)
        ntx = sum(1 for p in preds if p["comp"].type in TX_TYPES)
        meta[sheet] = {"runtime_s": round(dt, 1), "page_rotation_deg": rot, "expected_rotate_ccw": rot_expected,
                       "pred_transistors": ntx, "gt_transistors_dedup": len(gts), "y_axis_corr": check_y_axis(sch),
                       "result_keys": sorted(res.keys())}
        if rot is not None and int(rot) != rot_expected:
            print(f"WARNING {sheet}: pipeline page rotation {rot} != tiles rotate_ccw {rot_expected}; coordinates may not align", flush=True)
        ctx = {"tile_id": None, "brand": sheet.split("_")[0], "schematic_id": sheet, "bench_source": "full_sheet"}
        r = match_and_score(gts, preds, sch, ctx)
        for row, g in zip(r, gts):
            row["tile_id"] = g["tile_id"]
        # false-positive transistors (pred transistors not matched to any GT)
        matched = {(x["pred_cx"], x["pred_cy"]) for x in r if x["detected"]}
        meta[sheet]["unmatched_pred_transistors"] = [
            {"type": p["comp"].type, "rotation": p["comp"].rotation, "refdes": p["comp"].refdes, "cx": round(p["cx"]), "cy": round(p["cy"])}
            for p in preds if p["comp"].type in TX_TYPES and (round(p["cx"], 1), round(p["cy"], 1)) not in matched]
        meta[sheet]["precision"] = f"{ntx - len(meta[sheet]['unmatched_pred_transistors'])}/{ntx}"
        rows.extend(r)
        print(f"{sheet}: gt={len(gts)} pred_tx={ntx} det={sum(x['detected'] for x in r)} precision={meta[sheet]['precision']} "
              f"orient_ok={sum(x.get('orient_ok', False) for x in r)} ({dt:.0f}s, page_rot={rot})", flush=True)
    return rows, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--sheets", nargs="*", default=list(FULL_SHEETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tiles", nargs="*", default=None, help="only these tile ids (tile mode)")
    args = ap.parse_args()
    mode = "full" if args.full else "tiles"
    rows, meta = full_mode(args) if args.full else tile_mode(args)
    key = "schematic_id" if args.full else "brand"
    summ = summarize(rows, key)
    print()
    table = print_table(summ, key)
    fs = failure_stats(rows)
    print("\nfailure stats:")
    for k, v in fs.items():
        print(f"  {k}: {v}")
    print(f"\nmeta: {json.dumps(meta, default=str)[:2000]}")
    errors = [r for r in rows if not r["partial"] and (not r["detected"] or not r["orient_ok"] or not r["type_correct"]
                                                     or r["pins_wired"] < 3 or r["pins_net_ok"] < r["pins_net_probed"])]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"transistor_bench_{mode}.json"
    out.write_text(json.dumps({"mode": mode, "summary": summ, "table": table, "failure_stats": fs, "meta": meta,
                               "n_errors": len(errors), "errors": errors, "instances": rows}, indent=1, default=str))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
