#!/usr/bin/env python3
"""Evaluation harness for the 1000-tile Gemini-labeled set (training/sources/tile_labels/).

Runs the recognition pipeline (backend.cv_pipeline.extract_schematic_from_gif) on a subset of the
labeled tiles and scores it against the labels:

  components   P/R/F1 overall (family match, golden_eval-compatible) + exact-type, and per class
  transistors  pin-net correctness (transistor_bench method: the predicted wire found just outside
               the GT lead must carry the net of the predicted pin with the same role B/C/E),
               type accuracy, pin-role (orientation) accuracy
  polarized    polcap / diode / zener / voltage pin-role accuracy
  IC pins      recall of numbered IC/opamp pins (number present, at the right place, right net)
  ext_ports    recall (position) and label match
  text         detection recall / precision of OCR tokens vs GT text boxes, exact text match by category
  attributes   refdes exact / value (semantic, golden_eval rule) / part-number exact on matched components
  nets         pin-level pairwise net F1 and component-level connection F1 (golden_eval rule)
  runtime      per-tile pipeline latency

Label formats
-------------
* native  (training/sources/tile_labels/labels/*.json from training/datagen/labeling/label_tiles.py): components with
  bbox_norm + named pins, texts, nets of "<comp_id>.<pin>" members.
* oracle_hires (check_set_v1 / golden style, centers only + component-level connections): only
  component / connection / refdes / value metrics. With --manifest training/benchmarks/regression/manifest.json
  the numbers reproduce golden_eval.evaluate_pipeline_on_golden_set (tools/ablate.py baseline).

Subsets (native manifest)
-------------------------
  default : split=='eval' tiles + a fixed stratified (brand x density) sample of up to 150 split=='val'
            tiles (selection by sha1(tile_id) order -> stable as labeling grows)
  --all   : every labeled tile;  --split eval|val|train ;  --tiles id ... ;  --limit N

Variants
--------
  --cv '{"normalize_symbol_scale": true}'       CVOptions fields
  --scale '{"symbol_norm_target_px": 48}'       backend.common.scale.override_params
  --ablation NAME [NAME ...]                    tools/ablate.py ABLATIONS entries
  --patch module:attr=module2:func              monkeypatch (replacement given as importable path)
  --setup module:func                           called once in every worker before evaluating
                                                (put arbitrary monkeypatches there)
  Python API: evaluate(tiles, cv=..., scale=..., patches=[(mod, attr, callable)], workers=1)
  (workers=1 runs in-process, so any callables / context managers work).

Output: JSON (summary + per-tile) to --out (default tools/ablation_results/eval_tiles_<name>.json)
and a one-line summary on stdout ("EVAL1000 name=... c_f1=... ...").

Data: images / labels are resolved against the repo, then $RETROSCHEM_DATA_ROOT, then the main
checkout /Users/vofitserov/CircutConverter (so worktrees without untracked data work).

Usage:
  ./.venv/bin/python tools/eval_tiles.py                         # default subset, baseline
  ./.venv/bin/python tools/eval_tiles.py --name scaleA --cv '{"normalize_symbol_scale": true}'
  ./.venv/bin/python tools/eval_tiles.py --manifest training/benchmarks/regression/manifest.json --name check
  ./.venv/bin/python tools/eval_tiles.py --compare tools/ablation_results/eval_tiles_baseline.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools._common import MAIN_CHECKOUT, REPO, data_roots, patched, resolve

DEFAULT_MANIFEST = "training/sources/tile_labels/manifest.json"
RESULTS = REPO / "tools/ablation_results"
VAL_SAMPLE = 150

TX_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
TX_ROLE = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
# GT keypoint name -> predicted library pin name (per class); identity for transistors / IC numbers
ROLE_MAP: Dict[str, Dict[str, str]] = {
    "polcap": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "voltage": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "diode": {"anode": "A", "cathode": "K", "a": "A", "k": "K"},
    "zener": {"anode": "A", "cathode": "K", "a": "A", "k": "K"},
    "opamp": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "varres": {"w": "W"},
}
POLARIZED = ("polcap", "diode", "zener", "voltage")
GT_IGNORE_REGION = {"other", "switch", "gnd", "ext_port", "junction", "crossing", "cap_plus", "ic_pin"}
SIDE_VEC = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}


# =============================================================================== GT loading
def load_manifest(path: str | Path) -> Tuple[Path, Dict[str, Any]]:
    mp = resolve(path)
    return mp, json.loads(mp.read_text())


def tile_label_kind(tile: Dict[str, Any]) -> str:
    if tile.get("label_path"):
        return "native"
    if tile.get("annotation_format") == "oracle_hires":
        return "oracle"
    if tile.get("hard_negative"):
        return "hard_negative"
    return "unknown"


def density_bucket(tile: Dict[str, Any]) -> str:
    n = tile.get("n_components") or tile.get("component_count") or tile.get("comp_count")
    if n is None:
        return "?"
    n = int(n)
    return "lo" if n < 12 else ("mid" if n < 30 else "hi")


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def select_tiles(man: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    tiles = [t for t in man.get("tiles", []) if tile_label_kind(t) != "unknown"]
    tiles = [t for t in tiles if t.get("label_status", "ok") in ("ok", "done", "labeled", None)]
    native = any(tile_label_kind(t) == "native" for t in tiles)
    if args.tiles:
        want = set(args.tiles)
        tiles = [t for t in tiles if t["tile_id"] in want]
    elif args.split:
        tiles = [t for t in tiles if t.get("split") in set(args.split)]
    elif not args.all and native:
        ev = [t for t in tiles if t.get("split") == "eval"]
        val = [t for t in tiles if t.get("split") == "val"]
        tiles = ev + stratified_sample(val, args.val_sample)
    tiles = sorted(tiles, key=lambda t: t["tile_id"])
    if args.limit:
        tiles = tiles[: args.limit]
    return tiles


def stratified_sample(tiles: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    if len(tiles) <= n:
        return list(tiles)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for t in tiles:
        strata[(str(t.get("brand")), density_bucket(t))].append(t)
    for v in strata.values():
        v.sort(key=lambda t: _h(t["tile_id"]))
    out: List[Dict[str, Any]] = []
    # proportional quotas (largest remainder), deterministic
    total = len(tiles)
    quotas = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    rest = n - sum(alloc.values())
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[:rest]:
        alloc[k] += 1
    for k, v in strata.items():
        out.extend(v[: alloc[k]])
    return out


class GTComp:
    __slots__ = ("id", "type", "eff", "family", "refdes", "value", "part_number", "cx", "cy", "bbox",
                 "pins", "partial", "ignore", "confidence", "agreed_by")

    def __init__(self, **kw: Any) -> None:
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def load_gt(tile: Dict[str, Any], manifest_dir: Path, w: int, h: int) -> Dict[str, Any]:
    """GT in tile-image pixels. Returns {comps, conns (component-level), nets (pin-level), texts, kind}."""
    from training.pipeline import golden_eval as ge

    kind = tile_label_kind(tile)
    out: Dict[str, Any] = {"kind": kind, "comps": [], "conns": [], "nets": [], "texts": []}
    if kind == "hard_negative":
        return out
    if kind == "oracle":
        els, conns = ge._load_tile_ground_truth({**tile, "annotation_path": str(resolve(tile["annotation_path"], manifest_dir))})
        for e in els:
            bb = None
            if e.bbox_norm:
                bb = (e.bbox_norm[0] * w, e.bbox_norm[1] * h, e.bbox_norm[2] * w, e.bbox_norm[3] * h)
            out["comps"].append(GTComp(id=e.id, type=e.raw_type, eff=e.effective_type, family=e.family, refdes=e.refdes,
                                       value=e.value, part_number=e.part_number, cx=e.cx_norm * w, cy=e.cy_norm * h,
                                       bbox=bb, pins={}, partial=False, ignore=False))
        out["conns"] = conns
        return out

    raw = json.loads(resolve(tile["label_path"], manifest_dir).read_text())
    for c in raw.get("components", []):
        t = str(c.get("type") or "").strip().lower()
        ref = c.get("refdes")
        eff = ge._canonical_comp_type(t, ref)
        bn = c.get("bbox_norm")
        bb = None
        if bn and len(bn) == 4:
            x1, y1, x2, y2 = float(bn[0]) * w, float(bn[1]) * h, float(bn[2]) * w, float(bn[3]) * h
            bb = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if bb is not None:
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        else:
            cx, cy = float(c.get("cx_norm", 0.5)) * w, float(c.get("cy_norm", 0.5)) * h
        pins = {}
        for p in c.get("pins") or []:
            if p.get("x_norm") is None or p.get("y_norm") is None:
                continue
            pins[str(p.get("name"))] = (float(p["x_norm"]) * w, float(p["y_norm"]) * h)
        partial = bool(c.get("is_partial_on_border"))
        out["comps"].append(GTComp(
            id=str(c["id"]), type=t, eff=eff, family=ge.TYPE_FAMILY.get(eff, eff),
            refdes=str(ref).strip() if ref else None,
            value=str(c["value"]).strip() if c.get("value") else None,
            part_number=str(c["part_number"]).strip() if c.get("part_number") else None,
            cx=cx, cy=cy, bbox=bb, pins=pins, partial=partial,
            ignore=partial or t in GT_IGNORE_REGION, confidence=c.get("confidence"), agreed_by=c.get("agreed_by"),
            label=c.get("label")))
        if t == "ext_port" and not out["comps"][-1].refdes and c.get("label"):
            out["comps"][-1].refdes = str(c.get("label")).strip()
    for n in raw.get("nets", []):
        mem = [str(m) for m in (n.get("members") or [])]
        if len(mem) >= 2:
            out["nets"].append(mem)
        # component-level connection list (golden rule)
        comps = sorted({m.split(".", 1)[0] for m in mem})
        if len(comps) >= 2:
            out["conns"].append(comps)
    for t in raw.get("texts", []):
        bn = t.get("bbox_norm")
        if not bn or len(bn) != 4 or not str(t.get("text") or "").strip():
            continue
        x1, y1, x2, y2 = float(bn[0]) * w, float(bn[1]) * h, float(bn[2]) * w, float(bn[3]) * h
        out["texts"].append({"text": str(t["text"]), "bbox": (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)),
                             "category": str(t.get("category") or "other"), "orientation": t.get("orientation"),
                             "owner": t.get("owner_component_id")})
    return out


# =============================================================================== geometry helpers
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def inter_frac(a: Sequence[float], b: Sequence[float]) -> float:
    """intersection / area(a)"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / ar


def side_of(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "R" if dx > 0 else "L"
    return "D" if dy > 0 else "U"


def seg_dist(px: float, py: float, w: Any) -> float:
    x1, y1, x2, y2 = float(w.x1), float(w.y1), float(w.x2), float(w.y2)
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def norm_text(s: Optional[str]) -> str:
    if not s:
        return ""
    s = str(s).translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")).upper()
    s = s.replace("Ω", "").replace("µ", "U").replace("μ", "U")
    return re.sub(r"[\s]+", "", s)


def norm_pn(s: Optional[str]) -> str:
    return re.sub(r"[\s\-_.]", "", norm_text(s))


def norm_port(s: Optional[str]) -> str:
    s = norm_text(s)
    s = re.sub(r"^(EXT_|PIN_|PORT_)", "", s)
    return re.sub(r"_\d+$", "", s) if s.startswith("EXT") else s


# =============================================================================== prediction view
class Pred:
    """Prediction accessors in tile-image pixel coordinates."""

    def __init__(self, cv_res: Any) -> None:
        from backend.netlist import extract_topology

        self.res = cv_res
        self.sch = cv_res.schematic
        self.w = int(cv_res.meta["orig_width"])
        self.h = int(cv_res.meta["orig_height"])
        tf = getattr(self.sch, "image_transform", None) or {}
        self.sc = float(tf.get("scale") or 0.0)
        self.ox, self.oy = float(tf.get("offset_x", 0.0)), float(tf.get("offset_y", 0.0))
        self.topo = extract_topology(self.sch)
        self.unconnected = {(c.id, n) for c, n, _ in self.topo.unconnected_pins}
        self._pins: Dict[str, List[Tuple[str, float, float]]] = {}

    def to_img(self, x: float, y: float) -> Tuple[float, float]:
        if self.sc <= 0:
            return x, y
        return (x - self.ox) / self.sc, (y - self.oy) / self.sc

    def to_sch(self, x: float, y: float) -> Tuple[float, float]:
        if self.sc <= 0:
            return x, y
        return x * self.sc + self.ox, y * self.sc + self.oy

    def pins(self, comp: Any) -> List[Tuple[str, float, float]]:
        """[(name, x_img, y_img)]"""
        if comp.id not in self._pins:
            from backend.vintage_library import get_component_world_pins

            try:
                ps = get_component_world_pins(comp)
            except Exception:
                ps = []
            self._pins[comp.id] = [(str(p["name"]), *self.to_img(float(p["x"]), float(p["y"]))) for p in ps]
        return self._pins[comp.id]

    def pin_net(self, comp: Any, name: str) -> Optional[str]:
        if (comp.id, name) in self.unconnected:
            return None
        return self.topo.component_pin_nets.get(comp.id, {}).get(name)

    def probe_net(self, gx: float, gy: float, side: str, half: float) -> Optional[str]:
        """Net of the predicted wire found at / just outside the GT pin point along the lead direction
        (transistor_bench.net_correctness method, probing from the GT lead end outward)."""
        if self.sc <= 0:
            return None
        vx, vy = SIDE_VEC[side]
        half_s = half * self.sc
        tol = max(8.0, 0.22 * half_s)
        for k in (0.1, 0.35, 0.6, 0.9):
            px, py = self.to_sch(gx + vx * k * half, gy + vy * k * half)
            best = None
            for wseg in self.sch.wires:
                d = seg_dist(px, py, wseg)
                if d > tol:
                    continue
                along = (wseg.y1 == wseg.y2) if vx else (wseg.x1 == wseg.x2)
                key = (0 if along else 1, d)
                if best is None or key < best[0]:
                    best = (key, wseg)
            if best is not None:
                return self.topo.point_to_net.get((int(best[1].x1), int(best[1].y1)))
        return None


# =============================================================================== matching
def match_components(gt: List[GTComp], preds: List[Any], geom: List[Tuple[float, float, Optional[Tuple]]],
                     w: int, h: int, golden_rule: bool) -> List[Tuple[int, int]]:
    """Hungarian matching. golden_rule=True reproduces golden_eval (normalized center distance <= 0.24
    or IoU >= 0.15, cost < 0.26). Otherwise (native labels with tight bboxes) a pred is a candidate only
    if IoU >= 0.2 or its center lies within 0.75 x the GT bbox half-diagonal (min 12 px)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from training.pipeline import golden_eval as ge

    if not gt or not preds:
        return []
    diag = math.hypot(w, h)
    cost = np.full((len(gt), len(preds)), 1e6)
    for i, g in enumerate(gt):
        gb = g.bbox
        for j, pc in enumerate(preds):
            ex, ey, eb = geom[j]
            if golden_rule:
                dist = math.hypot(g.cx / w - ex / w, g.cy / h - ey / h)
                ov = iou(gb, eb) if (gb and eb) else 0.0
                if dist > 0.24 and ov < 0.15:
                    continue
            else:
                dpx = math.hypot(g.cx - ex, g.cy - ey)
                ov = iou(gb, eb) if (gb and eb) else 0.0
                rad = max(12.0, 0.75 * 0.5 * math.hypot(gb[2] - gb[0], gb[3] - gb[1])) if gb else 0.06 * diag
                if ov < 0.2 and dpx > rad:
                    continue
                dist = dpx / diag * 2.0
            pt = ge._canonical_comp_type(pc.type)
            pf = ge.TYPE_FAMILY.get(pt, pt)
            tpen = 0.0 if pt == g.eff else (0.04 if pf == g.family else 0.14)
            if g.ignore:
                tpen = 0.1
            bonus = 0.0
            if g.refdes and pc.refdes and ge._norm_refdes(g.refdes) == ge._norm_refdes(pc.refdes):
                bonus -= 0.08
            if g.part_number and pc.part_number and g.part_number.strip().upper() == pc.part_number.strip().upper():
                bonus -= 0.08
            cost[i, j] = max(0.0, dist + tpen + bonus - 0.08 * ov)
    rows, cols = linear_sum_assignment(cost)
    lim = 0.26 if golden_rule else 0.6
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < lim]


# =============================================================================== per-tile scoring
def pred_geom(comp: Any) -> Tuple[float, float, Optional[Tuple[float, float, float, float]]]:
    if comp.source_bbox and len(comp.source_bbox) == 4:
        x, y, bw, bh = [float(v) for v in comp.source_bbox]
        return x + bw / 2, y + bh / 2, (x, y, x + bw, y + bh)
    return -1e6, -1e6, None


def touches_border(comp: Any, w: int, h: int, frac: float = 0.025) -> bool:
    if not comp.source_bbox or len(comp.source_bbox) != 4:
        return False
    x, y, bw, bh = [float(v) for v in comp.source_bbox]
    mx, my = max(2.0, w * frac), max(2.0, h * frac)
    return x <= mx or y <= my or (x + bw) >= (w - mx) or (y + bh) >= (h - my)


def gt_pin_side(g: GTComp, px: float, py: float) -> str:
    return side_of(px - g.cx, py - g.cy)


def gt_half(g: GTComp) -> float:
    if g.bbox:
        return max(8.0, 0.5 * max(g.bbox[2] - g.bbox[0], g.bbox[3] - g.bbox[1]))
    return 20.0


def role_name(gtype: str, gname: str) -> Optional[str]:
    """Predicted library pin name corresponding to a GT pin name (None -> map by position)."""
    if gtype in TX_TYPES:
        r = TX_ROLE.get(gname.upper())
        return r
    if gtype in ("ic", "opamp") and re.fullmatch(r"\d+", gname):
        return gname
    m = ROLE_MAP.get(gtype)
    if m:
        return m.get(gname) or m.get(gname.lower())
    return None


def pred_pin_by_role(gtype: str, pred: Pred, comp: Any, role: str) -> Optional[Tuple[str, float, float]]:
    for name, x, y in pred.pins(comp):
        n = name.upper()
        if gtype in TX_TYPES:
            if TX_ROLE.get(n) == role:
                return name, x, y
        elif n == role.upper():
            return name, x, y
    return None


def nearest_pin(pred: Pred, comp: Any, x: float, y: float) -> Optional[Tuple[str, float, float, float]]:
    best = None
    for name, px, py in pred.pins(comp):
        d = math.hypot(px - x, py - y)
        if best is None or d < best[3]:
            best = (name, px, py, d)
    return best


def _score_components(
    gts: List[GTComp],
    comps: List[Any],
    mg: Dict[int, int],
    mp: Dict[int, int],
    w: int,
    h: int,
    ge: Any,
) -> Tuple[Dict[str, Any], List[int]]:
    scored_gt = [i for i, g in enumerate(gts) if not g.ignore]
    ignored_pred = {j for j, i in mp.items() if gts[i].ignore}
    interior = [j for j in range(len(comps)) if j not in ignored_pred and (j in mp or not touches_border(comps[j], w, h))]
    fam_m = exact_m = 0
    cls: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    conf: Dict[str, int] = defaultdict(int)
    for i in scored_gt:
        g = gts[i]
        j = mg.get(i)
        if j is None:
            cls[g.eff]["fn"] += 1
            conf[f"{g.eff}->MISS"] += 1
            continue
        pt = ge._canonical_comp_type(comps[j].type)
        pf = ge.TYPE_FAMILY.get(pt, pt)
        if pt == g.eff:
            exact_m += 1
            fam_m += 1
            cls[g.eff]["tp"] += 1
        else:
            if pf == g.family:
                fam_m += 1
            cls[g.eff]["fn"] += 1
            cls[pt]["fp"] += 1
            conf[f"{g.eff}->{pt}"] += 1
    for j in interior:
        if j not in mp:
            pt = ge._canonical_comp_type(comps[j].type)
            cls[pt]["fp"] += 1
            conf[f"FP->{pt}"] += 1

    rare = {rc: {"tp": 0, "fp": 0, "fn": 0} for rc in ge.RARE_CLASSES}
    for i in scored_gt:
        g = gts[i]
        j = mg.get(i)
        pt = ge._canonical_comp_type(comps[j].type) if j is not None else None
        if g.eff in rare and pt == g.eff:
            rare[g.eff]["tp"] += 1
        else:
            if g.eff in rare:
                rare[g.eff]["fn"] += 1
            if pt in rare:
                rare[pt]["fp"] += 1
    for j in interior:
        if j not in mp:
            pt = ge._canonical_comp_type(comps[j].type)
            if pt in rare:
                rare[pt]["fp"] += 1

    return (
        {
            "gt": len(scored_gt),
            "pred": len(interior),
            "fam_tp": fam_m,
            "exact_tp": exact_m,
            "per_class": {k: dict(v) for k, v in cls.items()},
            "confusions": dict(conf),
            "rare": rare,
        },
        scored_gt,
    )


def _score_attributes(
    gts: List[GTComp],
    comps: List[Any],
    scored_gt: List[int],
    mg: Dict[int, int],
    ge: Any,
) -> Dict[str, int]:
    att = {"refdes_gt": 0, "refdes_ok": 0, "value_gt": 0, "value_ok": 0, "value_exact": 0, "pn_gt": 0, "pn_ok": 0}
    for i in scored_gt:
        g = gts[i]
        j = mg.get(i)
        pc = comps[j] if j is not None else None
        if g.refdes:
            att["refdes_gt"] += 1
            if pc is not None and pc.refdes and ge._norm_refdes(pc.refdes) == ge._norm_refdes(g.refdes):
                att["refdes_ok"] += 1
        if g.value:
            att["value_gt"] += 1
            if pc is not None and ge._values_match(g.value, pc.value, g.family):
                att["value_ok"] += 1
            if pc is not None and norm_text(pc.value) == norm_text(g.value):
                att["value_exact"] += 1
        if g.part_number:
            att["pn_gt"] += 1
            if pc is not None and norm_pn(pc.part_number) == norm_pn(g.part_number):
                att["pn_ok"] += 1
    return att


def _score_connections(
    gt: Dict[str, Any],
    gts: List[GTComp],
    comps: List[Any],
    matches: List[Tuple[int, int]],
    pred: Pred,
    kind: str,
    tile: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    has_conn = bool(gt["conns"]) and (kind != "oracle" or bool(tile.get("has_connection_gt")))
    if not has_conn:
        return None
    id2pred = {gts[i].id: comps[j] for i, j in matches if not gts[i].ignore}
    o_pairs = set()
    for mem in gt["conns"]:
        v = sorted({m for m in mem if m in id2pred})
        o_pairs.update((v[a], v[b]) for a in range(len(v)) for b in range(a + 1, len(v)))
    nets = {oid: set(pred.topo.component_pin_nets.get(pc.id, {}).values()) for oid, pc in id2pred.items()}
    ids = sorted(id2pred)
    e_pairs = {(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids)) if nets[ids[a]] & nets[ids[b]]}
    m = len(o_pairs & e_pairs)
    cp = m / len(e_pairs) if e_pairs else (1.0 if not o_pairs else 0.0)
    cr = m / len(o_pairs) if o_pairs else 1.0
    return {
        "oracle": len(o_pairs),
        "ext": len(e_pairs),
        "matched": m,
        "f1": round(2 * cp * cr / (cp + cr), 4) if (cp + cr) > 0 else 0.0,
    }


def _compute_pin_tol(g: GTComp, half: float) -> float:
    pts = list(g.pins.values())
    nn = []
    for a in range(len(pts)):
        ds = [math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) for b in range(len(pts)) if b != a]
        if ds:
            nn.append(min(ds))
    return max(10.0, 0.5 * statistics.median(nn)) if nn else max(12.0, 0.6 * half)


def _score_transistor_role_nets(
    g: GTComp,
    pc: Any,
    pred: Pred,
    half: float,
    tx: Dict[str, int],
) -> None:
    tp = tn = 0
    for gname, (gx, gy) in g.pins.items():
        role = TX_ROLE.get(gname.upper())
        if role is None:
            continue
        probe = pred.probe_net(gx, gy, gt_pin_side(g, gx, gy), half)
        rp = pred_pin_by_role(g.eff, pred, pc, role)
        if rp is not None and pred.pin_net(pc, rp[0]) is not None:
            tx["pins_wired"] += 1
        if probe is None:
            continue
        tn += 1
        tp += int(rp is not None and pred.pin_net(pc, rp[0]) == probe)
    tx["net_probed"] += tn
    tx["net_ok"] += tp
    if tn == 3:
        tx["net3_n"] += 1
        tx["net3_ok"] += int(tp == 3)


def _score_native_pins(
    gts: List[GTComp],
    comps: List[Any],
    mg: Dict[int, int],
    pred: Pred,
    ge: Any,
) -> Tuple[Dict[str, Optional[Tuple[Any, str]]], Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
    pin_map: Dict[str, Optional[Tuple[Any, str]]] = {}
    tx = {"gt": 0, "det": 0, "type_ok": 0, "role_ok": 0, "role_n": 0, "net_probed": 0, "net_ok": 0, "net3_n": 0, "net3_ok": 0,
          "pins_wired": 0}
    pol = {"n": 0, "det": 0, "role_ok": 0}
    icp = {"ics": 0, "ics_det": 0, "pins": 0, "num_found": 0, "pos_ok": 0, "net_probed": 0, "net_ok": 0}
    gen = {"pins": 0, "mapped": 0, "net_probed": 0, "net_ok": 0}

    for i, g in enumerate(gts):
        if g.ignore and g.type not in ("gnd", "ext_port"):
            continue
        j = mg.get(i)
        pc = comps[j] if j is not None else None
        half = gt_half(g)
        is_tx = g.eff in TX_TYPES
        is_ic = g.eff in ("ic", "opamp") and any(re.fullmatch(r"\d+", n) for n in g.pins)
        if is_tx and not g.partial:
            tx["gt"] += 1
        if g.eff in POLARIZED and not g.partial:
            pol["n"] += 1
        if is_ic and not g.partial:
            icp["ics"] += 1
            icp["pins"] += sum(1 for n in g.pins if re.fullmatch(r"\d+", n))
        if pc is None:
            for n in g.pins:
                pin_map[f"{g.id}.{n}"] = None
            continue

        ptype = ge._canonical_comp_type(pc.type)
        if is_tx and not g.partial:
            tx["det"] += int(ptype in TX_TYPES)
            tx["type_ok"] += int(ptype == g.eff)
        if is_ic and not g.partial:
            icp["ics_det"] += int(ptype in ("ic", "opamp"))

        role_ok_all = True
        pin_tol = _compute_pin_tol(g, half)
        for gname, (gx, gy) in g.pins.items():
            key = f"{g.id}.{gname}"
            same_role_space = ptype in TX_TYPES or ptype == g.eff or (g.eff in ("ic", "opamp") and ptype in ("ic", "opamp"))
            role = role_name(g.eff, gname) if same_role_space else None
            near = nearest_pin(pred, pc, gx, gy)
            chosen = None
            if role is not None:
                rp = pred_pin_by_role(g.eff if g.eff in TX_TYPES else ptype, pred, pc, role)
                if rp is not None:
                    chosen = rp[0]
                if near is not None and near[3] <= max(pin_tol, 0.9 * half):
                    ok = (TX_ROLE.get(near[0].upper()) == role) if g.eff in TX_TYPES else (near[0].upper() == role.upper())
                else:
                    ok = False
                role_ok_all &= ok
                if is_tx and not g.partial:
                    tx["role_n"] += 1
                    tx["role_ok"] += int(ok)
            if chosen is None and near is not None and near[3] <= max(pin_tol, 0.9 * half):
                chosen = near[0]
            pin_map[key] = (pc, chosen) if chosen is not None else None
            gen["pins"] += 1
            gen["mapped"] += int(chosen is not None)
            probe = pred.probe_net(gx, gy, gt_pin_side(g, gx, gy), half)
            pnet = pred.pin_net(pc, chosen) if chosen is not None else None
            if probe is not None:
                gen["net_probed"] += 1
                gen["net_ok"] += int(pnet == probe)
            if is_ic and not g.partial and re.fullmatch(r"\d+", gname):
                rp = pred_pin_by_role(ptype, pred, pc, gname) if ptype in ("ic", "opamp") else None
                if rp is not None:
                    icp["num_found"] += 1
                    if math.hypot(rp[1] - gx, rp[2] - gy) <= pin_tol:
                        icp["pos_ok"] += 1
                if probe is not None:
                    icp["net_probed"] += 1
                    icp["net_ok"] += int(rp is not None and pred.pin_net(pc, rp[0]) == probe)

        if is_tx and not g.partial and ptype in TX_TYPES:
            _score_transistor_role_nets(g, pc, pred, half, tx)
        if g.eff in POLARIZED and not g.partial and g.pins:
            pol["det"] += 1
            pol["role_ok"] += int(role_ok_all and ptype == g.eff)

    return pin_map, tx, pol, icp, gen


def _score_pin_nets(
    gt: Dict[str, Any],
    gts: List[GTComp],
    mg: Dict[int, int],
    pin_map: Dict[str, Optional[Tuple[Any, str]]],
    pred: Pred,
) -> Dict[str, int]:
    gt_pin_net: Dict[str, int] = {}
    for k, mem in enumerate(gt["nets"]):
        for m in mem:
            gt_pin_net.setdefault(m, k)
    scored_ids = {gts[i].id for i in mg if not gts[i].ignore}
    keys = sorted(k for k in gt_pin_net if k.split(".", 1)[0] in scored_ids)
    pnet = {k: (pred.pin_net(m[0], m[1]) if (m := pin_map.get(k)) else None) for k in keys}
    o = e = both = 0
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            same_gt = gt_pin_net[keys[a]] == gt_pin_net[keys[b]]
            same_pr = pnet[keys[a]] is not None and pnet[keys[a]] == pnet[keys[b]]
            o += same_gt
            e += same_pr
            both += same_gt and same_pr
    return {"oracle": o, "ext": e, "matched": both, "pins": len(keys)}


def _score_ext_ports(
    gts: List[GTComp],
    all_comps: List[Any],
    meta: Dict[str, Any],
    pred: Pred,
    w: int,
    h: int,
    sx: float,
    sy: float,
) -> Dict[str, int]:
    ports: List[Tuple[float, float, str]] = []
    for c in all_comps:
        if c.type == "ext_port" and c.source_bbox:
            x, y, bw, bh = c.source_bbox
            ports.append((x + bw / 2, y + bh / 2, c.refdes or c.value or ""))
    for p in meta.get("external_ports") or []:
        px, py = p.get("x"), p.get("y")
        if px is not None and py is not None:
            ports.append((float(px) * sx, float(py) * sy, str(p.get("name") or "")))
    for lb in getattr(pred.sch, "labels", None) or []:
        x, y = pred.to_img(float(lb.x), float(lb.y))
        ports.append((x, y, str(lb.name or "")))
    ep = {"gt": 0, "found": 0, "label_gt": 0, "label_ok": 0}
    ptol = max(25.0, 0.04 * math.hypot(w, h))
    for g in gts:
        if g.type != "ext_port" or g.partial:
            continue
        ep["gt"] += 1
        refs = [(g.cx, g.cy)] + list(g.pins.values())
        near = [p for p in ports if min(math.hypot(p[0] - rx, p[1] - ry) for rx, ry in refs) <= ptol]
        ep["found"] += int(bool(near))
        if g.refdes:
            ep["label_gt"] += 1
            ep["label_ok"] += int(any(norm_port(p[2]) == norm_port(g.refdes) for p in near))
    return ep


def _score_texts(
    gt: Dict[str, Any],
    cv_res: Any,
    sx: float,
    sy: float,
) -> Tuple[Dict[str, Dict[str, int]], int, int]:
    toks = []
    for t in cv_res.ocr_tokens or []:
        bb = t.get("bbox")
        if not bb or len(bb) != 4 or not str(t.get("text") or "").strip():
            continue
        x, y, bw, bh = [float(v) for v in bb]
        toks.append({"text": str(t["text"]), "bbox": (x * sx, y * sy, (x + bw) * sx, (y + bh) * sy), "dir": t.get("direction")})
    tx_rep: Dict[str, Dict[str, int]] = defaultdict(lambda: {"gt": 0, "det": 0, "exact": 0})
    used = set()
    for gtxt in gt["texts"]:
        cat = gtxt["category"]
        gb = gtxt["bbox"]
        hits = [k for k, t in enumerate(toks) if iou(t["bbox"], gb) >= 0.3 or inter_frac(t["bbox"], gb) >= 0.6]
        used.update(hits)
        det = exact = False
        if hits:
            ub = (
                min(toks[k]["bbox"][0] for k in hits),
                min(toks[k]["bbox"][1] for k in hits),
                max(toks[k]["bbox"][2] for k in hits),
                max(toks[k]["bbox"][3] for k in hits),
            )
            det = iou(ub, gb) >= 0.3 or inter_frac(gb, ub) >= 0.7
            vertical = (gb[3] - gb[1]) > 1.5 * (gb[2] - gb[0])
            order = sorted(
                hits,
                key=lambda k: (toks[k]["bbox"][1], toks[k]["bbox"][0]) if vertical else (toks[k]["bbox"][0], toks[k]["bbox"][1]),
            )
            gn = norm_text(gtxt["text"])
            exact = any(norm_text(toks[k]["text"]) == gn for k in hits) or norm_text("".join(toks[k]["text"] for k in order)) == gn
        for c in (cat, "_all"):
            tx_rep[c]["gt"] += 1
            tx_rep[c]["det"] += int(det)
            tx_rep[c]["exact"] += int(exact)
    unmatched = sum(
        1 for k, t in enumerate(toks)
        if k not in used and not any(inter_frac(t["bbox"], g["bbox"]) >= 0.3 for g in gt["texts"])
    )
    return {k: dict(v) for k, v in tx_rep.items()}, len(toks), unmatched


def score_tile(tile: Dict[str, Any], manifest_dir: str, cv: Dict[str, Any]) -> Dict[str, Any]:
    from backend.models import CVOptions
    from backend.recognition.pipeline import recognize
    from training.pipeline import golden_eval as ge

    tid = tile["tile_id"]
    img_p = resolve(tile.get("image_path") or tile.get("repo_image_path"), Path(manifest_dir))
    t0 = time.perf_counter()
    c0 = time.process_time()
    try:
        cv_res = recognize(img_p.read_bytes(), filename=img_p.name, options=CVOptions(**(cv or {})))
    except Exception as e:  # keep going; a crash is a result
        return {"tile_id": tid, "error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - t0, 3)}
    lat = time.perf_counter() - t0
    cpu = time.process_time() - c0
    pred = Pred(cv_res)
    w, h = pred.w, pred.h
    gt = load_gt(tile, Path(manifest_dir), w, h)
    kind = gt["kind"]
    rep: Dict[str, Any] = {
        "tile_id": tid, "brand": tile.get("brand"), "split": tile.get("split"), "kind": kind,
        "latency_s": round(lat, 3), "cpu_s": round(cpu, 3), "w": w, "h": h,
    }

    all_comps = list(pred.sch.components)
    comps = [c for c in all_comps if c.type != "ext_port"]
    if kind == "hard_negative":
        rep["hard_negative_fps"] = len(comps)
        return rep

    gts: List[GTComp] = gt["comps"]
    geom = [pred_geom(c) for c in comps]
    matches = match_components(gts, comps, geom, w, h, kind == "oracle")
    mg = {i: j for i, j in matches}
    mp = {j: i for i, j in matches}

    comp_metrics, scored_gt = _score_components(gts, comps, mg, mp, w, h, ge)
    rep.update(comp_metrics)
    rep["attr"] = _score_attributes(gts, comps, scored_gt, mg, ge)
    conn = _score_connections(gt, gts, comps, matches, pred, kind, tile)
    if conn is not None:
        rep["conn"] = conn
    if kind != "native":
        return rep

    pin_map, tx, pol, icp, gen = _score_native_pins(gts, comps, mg, pred, ge)
    rep.update({"tx": tx, "polar": pol, "ic_pins": icp, "pin_net": gen})
    rep["pin_nets"] = _score_pin_nets(gt, gts, mg, pin_map, pred)

    meta = cv_res.meta or {}
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = w / work_w if work_w > 0 else 1.0
    sy = h / work_h if work_h > 0 else 1.0

    rep["ext_ports"] = _score_ext_ports(gts, all_comps, meta, pred, w, h, sx, sy)
    rep["text"], rep["text_pred"], rep["text_pred_unmatched"] = _score_texts(gt, cv_res, sx, sy)
    return rep


# =============================================================================== aggregation
def prf(tp: int, n_pred: int, n_gt: int) -> Tuple[float, float, float]:
    p = tp / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    r = tp / n_gt if n_gt else 1.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def ratio(a: int, b: int) -> Optional[float]:
    return round(a / b, 4) if b else None


def aggregate(reps: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in reps if "error" not in r and r.get("kind") != "hard_negative"]
    S: Dict[str, Any] = {"tiles": len(reps), "errors": [r["tile_id"] for r in reps if "error" in r]}
    gt = sum(r["gt"] for r in ok)
    pr = sum(r["pred"] for r in ok)
    S["c_p"], S["c_r"], S["c_f1"] = prf(sum(r["fam_tp"] for r in ok), pr, gt)
    S["c_f1_exact"] = prf(sum(r["exact_tp"] for r in ok), pr, gt)[2]
    S["n_gt_components"] = gt
    pc: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    conf: Dict[str, int] = defaultdict(int)
    for r in ok:
        for k, v in r["per_class"].items():
            for kk in ("tp", "fp", "fn"):
                pc[k][kk] += v[kk]
        for k, v in r["confusions"].items():
            conf[k] += v
    S["per_class"] = {k: {**v, "gt": v["tp"] + v["fn"],
                          **dict(zip(("p", "r", "f1"), prf(v["tp"], v["tp"] + v["fp"], v["tp"] + v["fn"])))}
                      for k, v in sorted(pc.items())}
    S["top_confusions"] = dict(sorted(conf.items(), key=lambda kv: -kv[1])[:25])
    rt = {kk: sum(r["rare"][c][kk] for r in ok for c in r["rare"]) for kk in ("tp", "fp", "fn")}
    S["rare_f1"] = prf(rt["tp"], rt["tp"] + rt["fp"], rt["tp"] + rt["fn"])[2] if (rt["tp"] + rt["fp"] + rt["fn"]) else None
    a = defaultdict(int)
    for r in ok:
        for k, v in r["attr"].items():
            a[k] += v
    S["refdes_em"] = ratio(a["refdes_ok"], a["refdes_gt"])
    S["value_acc"] = ratio(a["value_ok"], a["value_gt"])
    S["value_exact"] = ratio(a["value_exact"], a["value_gt"])
    S["pn_em"] = ratio(a["pn_ok"], a["pn_gt"])
    S["attr_counts"] = dict(a)
    conn = [r["conn"] for r in ok if r.get("conn")]
    if conn:
        S["n_f1"] = round(sum(c["f1"] for c in conn) / len(conn), 4)
        S["n_f1_micro"] = prf(sum(c["matched"] for c in conn), sum(c["ext"] for c in conn), sum(c["oracle"] for c in conn))[2]
        S["conn_tiles"] = len(conn)
    nat = [r for r in ok if r.get("kind") == "native"]
    if nat:
        def tot(sec: str) -> Dict[str, int]:
            d: Dict[str, int] = defaultdict(int)
            for r in nat:
                for k, v in (r.get(sec) or {}).items():
                    d[k] += v
            return dict(d)
        tx = tot("tx")
        S["tx"] = {"gt": tx.get("gt", 0), "recall": ratio(tx.get("det", 0), tx.get("gt", 0)),
                   "type_acc": ratio(tx.get("type_ok", 0), tx.get("det", 0)),
                   "pin_role_acc": ratio(tx.get("role_ok", 0), tx.get("role_n", 0)),
                   "pin_net_acc": ratio(tx.get("net_ok", 0), tx.get("net_probed", 0)),
                   "all3_net_acc": ratio(tx.get("net3_ok", 0), tx.get("net3_n", 0)), "raw": tx}
        po = tot("polar")
        S["polar_role_acc"] = ratio(po.get("role_ok", 0), po.get("det", 0))
        ic = tot("ic_pins")
        S["ic_pins"] = {"ics": ic.get("ics", 0), "gt_pins": ic.get("pins", 0),
                        "number_recall": ratio(ic.get("num_found", 0), ic.get("pins", 0)),
                        "recall": ratio(ic.get("pos_ok", 0), ic.get("pins", 0)),
                        "net_acc": ratio(ic.get("net_ok", 0), ic.get("net_probed", 0)), "raw": ic}
        pn = tot("pin_net")
        S["pin_net_acc"] = ratio(pn.get("net_ok", 0), pn.get("net_probed", 0))
        S["pin_map_rate"] = ratio(pn.get("mapped", 0), pn.get("pins", 0))
        pnets = tot("pin_nets")
        S["pin_net_f1"] = prf(pnets.get("matched", 0), pnets.get("ext", 0), pnets.get("oracle", 0))[2]
        f1s = []
        for r in nat:
            q = r.get("pin_nets") or {}
            if q.get("oracle"):
                f1s.append(prf(q["matched"], q["ext"], q["oracle"])[2])
        S["pin_net_f1_macro"] = round(sum(f1s) / len(f1s), 4) if f1s else None
        ep = tot("ext_ports")
        S["ext_port"] = {"gt": ep.get("gt", 0), "recall": ratio(ep.get("found", 0), ep.get("gt", 0)),
                         "label_acc": ratio(ep.get("label_ok", 0), ep.get("label_gt", 0))}
        txt: Dict[str, Dict[str, int]] = defaultdict(lambda: {"gt": 0, "det": 0, "exact": 0})
        for r in nat:
            for c, v in (r.get("text") or {}).items():
                for k in ("gt", "det", "exact"):
                    txt[c][k] += v[k]
        S["text"] = {c: {"gt": v["gt"], "recall": ratio(v["det"], v["gt"]), "exact": ratio(v["exact"], v["gt"])}
                     for c, v in sorted(txt.items())}
        tp_ = sum(r.get("text_pred", 0) for r in nat)
        S["text_precision"] = ratio(tp_ - sum(r.get("text_pred_unmatched", 0) for r in nat), tp_)
    lats = [r["latency_s"] for r in reps if "latency_s" in r]
    S["runtime"] = {"mean_s": round(statistics.mean(lats), 3) if lats else None,
                    "median_s": round(statistics.median(lats), 3) if lats else None,
                    "p90_s": round(sorted(lats)[int(0.9 * (len(lats) - 1))], 3) if lats else None,
                    "total_s": round(sum(lats), 1),
                    "cpu_mean_s": round(statistics.mean([r["cpu_s"] for r in reps if "cpu_s" in r]), 3) if lats else None,
                    "note": "wall latency is contended when workers>1; use --workers 1 for timing"}
    # per brand component F1
    bb = defaultdict(lambda: [0, 0, 0])
    for r in ok:
        b = bb[str(r.get("brand"))]
        b[0] += r["fam_tp"]
        b[1] += r["pred"]
        b[2] += r["gt"]
    S["by_brand_c_f1"] = {k: prf(*v)[2] for k, v in sorted(bb.items())}
    return S


def one_line(name: str, S: Dict[str, Any]) -> str:
    def g(*ks: str) -> Any:
        v: Any = S
        for k in ks:
            v = (v or {}).get(k) if isinstance(v, dict) else None
        return v
    parts = [f"EVAL1000 name={name} tiles={S['tiles']} err={len(S['errors'])}",
             f"c_f1={S['c_f1']} (p={S['c_p']} r={S['c_r']} exact={S['c_f1_exact']})", f"rare={S.get('rare_f1')}",
             f"n_f1={S.get('n_f1')}", f"pin_net_f1={S.get('pin_net_f1')}",
             f"tx_net={g('tx', 'pin_net_acc')} tx_all3={g('tx', 'all3_net_acc')} tx_role={g('tx', 'pin_role_acc')}",
             f"ic_pin_r={g('ic_pins', 'recall')} ic_net={g('ic_pins', 'net_acc')}",
             f"ext_r={g('ext_port', 'recall')} ext_lbl={g('ext_port', 'label_acc')}",
             f"text_r={g('text', '_all', 'recall')} text_exact={g('text', '_all', 'exact')}",
             f"refdes={S.get('refdes_em')} value={S.get('value_acc')} pn={S.get('pn_em')}",
             f"t_mean={S['runtime']['mean_s']}s"]
    return " ".join(parts)


# =============================================================================== variants / workers
def _import_attr(path: str) -> Any:
    mod, _, attr = path.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def build_patches(cfg: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    spec: List[Tuple[str, str, Any]] = []
    for name in cfg.get("ablations") or []:
        from tools.ablate import ABLATIONS
        spec.extend(ABLATIONS[name])
    for p in cfg.get("patches") or []:
        target, _, repl = p.partition("=")
        mod, _, attr = target.partition(":")
        spec.append((mod, attr, _import_attr(repl)))
    return spec


_WORKER_STACK: Optional[ExitStack] = None


def _worker_init(cfg: Dict[str, Any]) -> None:
    global _WORKER_STACK
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg.get("threads", 2)))
    sys.path.insert(0, str(REPO))
    stack = ExitStack()
    for s in cfg.get("setup") or []:
        _import_attr(s)()
    if cfg.get("scale"):
        from backend.common.scale import override_params
        stack.enter_context(override_params(cfg["scale"]))
    stack.enter_context(patched(build_patches(cfg)))
    _WORKER_STACK = stack


def _worker_run(args: Tuple[Dict[str, Any], str, Dict[str, Any]]) -> Dict[str, Any]:
    tile, mdir, cv = args
    return score_tile(tile, mdir, cv)


def evaluate(tiles: List[Dict[str, Any]], manifest_dir: Path, *, cv: Optional[Dict[str, Any]] = None,
             scale: Optional[Dict[str, Any]] = None, patches: Optional[List[Tuple[str, str, Any]]] = None,
             cfg: Optional[Dict[str, Any]] = None, workers: int = 1, progress: bool = True) -> List[Dict[str, Any]]:
    """Score tiles. workers==1 runs in-process (any callables in `patches` work); workers>1 uses spawned
    processes configured from `cfg` (ablations / patch strings / setup hooks / scale) which must be picklable."""
    cfg = dict(cfg or {})
    if scale:
        cfg["scale"] = scale
    reps: List[Dict[str, Any]] = []
    t0 = time.time()
    jobs = [(t, str(manifest_dir), cv or {}) for t in tiles]
    if workers <= 1:
        with ExitStack() as st:
            for s in cfg.get("setup") or []:
                _import_attr(s)()
            if cfg.get("scale"):
                from backend.common.scale import override_params
                st.enter_context(override_params(cfg["scale"]))
            st.enter_context(patched(build_patches(cfg) + list(patches or [])))
            for k, j in enumerate(jobs):
                reps.append(_worker_run(j))
                if progress:
                    _prog(k + 1, len(jobs), reps[-1], t0)
    else:
        if patches:
            raise ValueError("callable patches need workers=1; use cfg patches 'mod:attr=mod2:func' or setup hooks")
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=(cfg,)) as ex:
            # biggest images first for better load balance
            order = sorted(range(len(jobs)), key=lambda k: -int(jobs[k][0].get("width", 0) or 0) * int(jobs[k][0].get("height", 0) or 0))
            futs = {ex.submit(_worker_run, jobs[k]): k for k in order}
            for n, f in enumerate(as_completed(futs)):
                reps.append(f.result())
                if progress:
                    _prog(n + 1, len(jobs), reps[-1], t0)
    reps.sort(key=lambda r: r["tile_id"])
    return reps


def _prog(n: int, tot: int, r: Dict[str, Any], t0: float) -> None:
    msg = r.get("error") or f"gt={r.get('gt')} pred={r.get('pred')} tp={r.get('fam_tp')}"
    print(f"[{n}/{tot}] {r['tile_id']:44s} {msg} ({r.get('latency_s')}s, {time.time() - t0:.0f}s)", file=sys.stderr, flush=True)


def compare(cur: Dict[str, Any], base: Dict[str, Any]) -> str:
    keys = ["c_f1", "c_p", "c_r", "rare_f1", "n_f1", "pin_net_f1", "refdes_em", "value_acc", "pn_em", "pin_net_acc", "text_precision"]
    nested = [("tx", "pin_net_acc"), ("tx", "all3_net_acc"), ("ic_pins", "recall"), ("ic_pins", "net_acc"),
              ("ext_port", "recall"), ("text", "_all", "recall"), ("text", "_all", "exact")]
    out = []

    def gv(S: Dict[str, Any], ks: Sequence[str]) -> Any:
        v: Any = S
        for k in ks:
            v = v.get(k) if isinstance(v, dict) else None
        return v
    for k in [(k,) for k in keys] + nested:
        a, b = gv(cur, k), gv(base, k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            out.append(f"{'.'.join(k)}={a - b:+.4f}")
    return "DELTA " + " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-sample", type=int, default=VAL_SAMPLE)
    ap.add_argument("--workers", type=int, default=max(1, min(7, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--threads", type=int, default=2, help="OMP threads per worker")
    ap.add_argument("--cv", default="{}", help="JSON CVOptions overrides")
    ap.add_argument("--scale", default="{}", help="JSON backend.common.scale.override_params values")
    ap.add_argument("--ablation", nargs="*", default=[])
    ap.add_argument("--patch", nargs="*", default=[], help="module:attr=module2:replacement")
    ap.add_argument("--setup", nargs="*", default=[], help="module:func called in every worker first")
    ap.add_argument("--out")
    ap.add_argument("--compare", help="previous results JSON to diff against")
    ap.add_argument("--list", action="store_true", help="print the selected tiles and exit")
    args = ap.parse_args()

    mpath, man = load_manifest(args.manifest)
    tiles = select_tiles(man, args)
    if args.list:
        for t in tiles:
            print(t["tile_id"], t.get("split"), t.get("brand"))
        print(len(tiles), "tiles")
        return 0
    if not tiles:
        raise SystemExit(f"no labeled tiles selected from {mpath}")
    cfg = {"ablations": args.ablation, "patches": args.patch, "setup": args.setup,
           "scale": json.loads(args.scale), "threads": args.threads}
    cv = json.loads(args.cv)
    print(f"evaluating {len(tiles)} tiles from {mpath} with {args.workers} workers", file=sys.stderr, flush=True)
    t0 = time.time()
    reps = evaluate(tiles, mpath.parent, cv=cv, cfg=cfg, workers=args.workers)
    S = aggregate(reps)
    S["wall_s"] = round(time.time() - t0, 1)
    out = Path(args.out) if args.out else RESULTS / f"eval_tiles_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        commit = os.popen(f"git -C {REPO} rev-parse --short HEAD").read().strip()
    except Exception:
        commit = None
    payload = {"name": args.name, "manifest": str(mpath), "commit": commit,
               "config": {**cfg, "cv": cv}, "tile_ids": [t["tile_id"] for t in tiles],
               "summary": S, "per_tile": reps}
    out.write_text(json.dumps(payload, indent=1, default=str))
    print(json.dumps({k: v for k, v in S.items() if k not in ("per_class", "top_confusions")}, default=str), file=sys.stderr)
    line = one_line(args.name, S)
    print(line)
    if args.compare:
        base = json.loads(resolve(args.compare).read_text())["summary"]
        print(compare(S, base))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
