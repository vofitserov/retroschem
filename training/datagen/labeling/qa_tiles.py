#!/usr/bin/env python3
"""QA tools for the 1000-tile Gemini labels (training/sources/tile_labels/).

  overlay  : render labels on the tile image (bboxes per class + type/refdes/value, pins with names,
             text boxes, junctions, nets as colored pin-to-pin lines) for eye review.
  agree    : inter-pass agreement from the cached raw passes (comp_a vs comp_b, text_a vs text_b) and
             final-vs-pass agreement, per class.  Dice(A,B) per class approximates the label F1 a
             single pass would get; items both passes agree on are very likely right.
  sample   : deterministic ~5% QA sample of labeled tiles (stratified by brand), for eye review.

Usage:
  ./.venv/bin/python training/datagen/labeling/qa_tiles.py overlay --tiles <id>... [--out DIR] [--no-nets]
  ./.venv/bin/python training/datagen/labeling/qa_tiles.py agree [--tiles ...] [--json out.json]
  ./.venv/bin/python training/datagen/labeling/qa_tiles.py sample --frac 0.05
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[3]
GT = REPO / "training/sources/tile_labels"
FAMILY = {"res": "res", "varres": "res", "cap": "cap", "varcap": "cap", "polcap": "cap", "ind": "ind",
          "transformer": "ind", "diode": "diode", "zener": "diode", "npn": "tx", "pnp": "tx", "njf": "tx",
          "pjf": "tx", "nmos": "tx", "pmos": "tx", "opamp": "ic", "ic": "ic"}
COLORS = {"res": (0, 140, 255), "varres": (0, 90, 200), "cap": (255, 120, 0), "varcap": (200, 80, 0),
          "polcap": (255, 0, 160), "ind": (120, 60, 0), "transformer": (90, 40, 0), "crystal": (0, 200, 200),
          "diode": (0, 0, 255), "zener": (0, 0, 160), "npn": (0, 170, 0), "pnp": (0, 110, 0),
          "njf": (60, 170, 60), "pjf": (60, 110, 60), "nmos": (80, 200, 80), "pmos": (80, 140, 80),
          "opamp": (200, 0, 200), "ic": (140, 0, 140), "gnd": (128, 128, 128), "voltage": (0, 128, 128),
          "ext_port": (0, 200, 255), "other": (100, 100, 100), "antenna": (50, 50, 200)}


def fam(t: str) -> str:
    return FAMILY.get(t, t)


def load_manifest() -> List[Dict[str, Any]]:
    p = GT / "manifest.json"
    return json.loads(p.read_text()).get("tiles", []) if p.exists() else []


def label_path(tid: str) -> Path:
    return GT / "labels" / f"{tid}.json"


def image_path(tid: str, lab: Optional[Dict[str, Any]] = None) -> Path:
    if lab and lab.get("image_path"):
        p = REPO / lab["image_path"]
        if p.exists():
            return p
    return REPO / "training/sources/tiles/images" / f"{tid}.png"


# ------------------------------------------------------------------------------- overlay
def overlay(tid: str, out: Path, nets: bool = True, scale: float = 1.0) -> Path:
    import cv2

    lab = json.loads(label_path(tid).read_text())
    img = cv2.imread(str(image_path(tid, lab)))
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    base = img.copy()
    pinpos: Dict[str, Tuple[int, int]] = {}

    def P(x: float, y: float) -> Tuple[int, int]:
        return int(round(x * w)), int(round(y * h))
    fs = max(0.35, min(0.6, w / 2200))
    for t in lab.get("texts", []):
        b = t["bbox_norm"]
        cv2.rectangle(img, P(b[0], b[1]), P(b[2], b[3]), (230, 180, 60), 1)
        cv2.putText(img, str(t["text"]), (P(b[0], b[3])[0], P(b[0], b[3])[1] + int(11 * fs / 0.4)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (200, 120, 0), 1, cv2.LINE_AA)
    for c in lab.get("components", []):
        col = COLORS.get(c["type"], (0, 0, 0))
        b = c["bbox_norm"]
        th = 1 if c.get("is_partial_on_border") else 2
        cv2.rectangle(img, P(b[0], b[1]), P(b[2], b[3]), col, th)
        tag = f"{c['id']}:{c['type']}"
        for k in ("refdes", "label", "value", "part_number"):
            if c.get(k):
                tag += f" {c[k]}"
        if c.get("agreed_by") not in (None, "both"):
            tag += f" [{c['agreed_by']}]"
        x0, y0 = P(b[0], b[1])
        cv2.putText(img, tag, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, tag, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
        for p in c.get("pins", []):
            q = P(p["x_norm"], p["y_norm"])
            pinpos[f"{c['id']}.{p['name']}"] = q
            cv2.circle(img, q, 4, col, -1)
            cv2.putText(img, str(p["name"]), (q[0] + 4, q[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85, (0, 0, 0), 1, cv2.LINE_AA)
        if c.get("plus_mark"):
            q = P(c["plus_mark"]["x_norm"], c["plus_mark"]["y_norm"])
            cv2.drawMarker(img, q, (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
    for j in lab.get("junctions", []):
        cv2.circle(img, P(j["x_norm"], j["y_norm"]), 6, (0, 0, 255), 1)
    for j in lab.get("crossings", []):
        cv2.drawMarker(img, P(j["x_norm"], j["y_norm"]), (0, 160, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    if nets:
        for k, n in enumerate(lab.get("nets", [])):
            hsh = int(hashlib.md5(str(k).encode()).hexdigest()[:6], 16)
            col = (hsh & 255, (hsh >> 8) & 255, (hsh >> 16) & 200)
            pts = [pinpos[m] for m in n["members"] if m in pinpos]
            for a in range(1, len(pts)):
                cv2.line(img, pts[0], pts[a], col, 1, cv2.LINE_AA)
            missing = [m for m in n["members"] if m not in pinpos]
            if missing and pts:
                cv2.putText(img, "?" + ",".join(missing), pts[0], cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), 1)
    img = cv2.addWeighted(img, 0.85, base, 0.15, 0)
    out.mkdir(parents=True, exist_ok=True)
    op = out / f"{tid}.png"
    cv2.imwrite(str(op), img)
    return op


# ------------------------------------------------------------------------------- agreement
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def g2box(b: Sequence[int]) -> List[float]:
    y1, x1, y2, x2 = [v / 1000.0 for v in b]
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def raw_comps(r: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for c in r.get("components", []):
        if not c.get("box_2d") or len(c["box_2d"]) != 4:
            continue
        out.append({"id": c["id"], "type": c["type"], "bbox": g2box(c["box_2d"]), "refdes": c.get("refdes"),
                    "value": c.get("value"), "part_number": c.get("part_number"), "label": c.get("label"),
                    "partial": c.get("is_partial_on_border", False),
                    "pins": {p["name"]: (p["yx"][1] / 1000.0, p["yx"][0] / 1000.0) for p in c.get("pins", []) if len(p.get("yx") or []) == 2}})
    return out


def final_comps(lab: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"id": c["id"], "type": c["type"], "bbox": c["bbox_norm"], "refdes": c.get("refdes"), "value": c.get("value"),
             "part_number": c.get("part_number"), "label": c.get("label"), "partial": c.get("is_partial_on_border", False),
             "pins": {p["name"]: (p["x_norm"], p["y_norm"]) for p in c.get("pins", [])}} for c in lab.get("components", [])]


def match(a: List[Dict[str, Any]], b: List[Dict[str, Any]], key: str = "bbox", same_fam: bool = False) -> List[Tuple[int, int]]:
    cands = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if same_fam and fam(x["type"]) != fam(y["type"]):
                continue
            ov = iou(x[key], y[key])
            cx = ((x[key][0] + x[key][2]) / 2 - (y[key][0] + y[key][2]) / 2)
            cy = ((x[key][1] + x[key][3]) / 2 - (y[key][1] + y[key][3]) / 2)
            d = math.hypot(cx, cy)
            sz = max(x[key][2] - x[key][0], x[key][3] - x[key][1], y[key][2] - y[key][0], y[key][3] - y[key][1], 0.01)
            if ov >= 0.3 or d <= 0.35 * sz:
                cands.append((-(ov - d), i, j))
    cands.sort()
    ua, ub, out = set(), set(), []
    for _, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        out.append((i, j))
    return out


def nt(s: Optional[str]) -> str:
    return "".join(str(s or "").upper().split())


def pins_agree(x: Dict[str, Any], y: Dict[str, Any], tol: float = 0.02) -> bool:
    if set(x["pins"]) != set(y["pins"]):
        return False
    return all(math.hypot(x["pins"][k][0] - y["pins"][k][0], x["pins"][k][1] - y["pins"][k][1]) <= tol for k in x["pins"])


def compare_sets(a: List[Dict[str, Any]], b: List[Dict[str, Any]], acc: Dict[str, Dict[str, int]]) -> None:
    m = match(a, b)
    ma = {i for i, _ in m}
    mb = {j for _, j in m}
    for i, j in m:
        x, y = a[i], b[j]
        if x["partial"] or y["partial"]:
            continue
        t = x["type"]
        s = acc[t]
        s["matched"] += 1
        s["type_same"] += int(x["type"] == y["type"])
        s["fam_same"] += int(fam(x["type"]) == fam(y["type"]))
        if x["type"] != y["type"]:
            acc["_confusions"][f"{x['type']}~{y['type']}"] += 1
        for k in ("refdes", "value", "part_number", "label"):
            if x.get(k) or y.get(k):
                s[f"{k}_n"] += 1
                s[f"{k}_same"] += int(nt(x.get(k)) == nt(y.get(k)))
        if x["type"] == y["type"]:
            s["pins_n"] += 1
            s["pins_same"] += int(pins_agree(x, y))
    for i, x in enumerate(a):
        if i not in ma and not x["partial"]:
            acc[x["type"]]["only_a"] += 1
    for j, y in enumerate(b):
        if j not in mb and not y["partial"]:
            acc[y["type"]]["only_b"] += 1


def text_items(r: Dict[str, Any], final: bool = False) -> List[Dict[str, Any]]:
    out = []
    for t in r.get("texts", []):
        bb = t.get("bbox_norm") if final else (g2box(t["box_2d"]) if len(t.get("box_2d") or []) == 4 else None)
        if bb:
            out.append({"type": t.get("category", "other"), "bbox": bb, "text": t.get("text"), "partial": False})
    return out


def compare_texts(a: List[Dict[str, Any]], b: List[Dict[str, Any]], acc: Dict[str, Dict[str, int]]) -> None:
    m = match(a, b)
    ma = {i for i, _ in m}
    mb = {j for _, j in m}
    for i, j in m:
        s = acc[a[i]["type"]]
        s["matched"] += 1
        s["text_same"] += int(nt(a[i]["text"]) == nt(b[j]["text"]))
        s["cat_same"] += int(a[i]["type"] == b[j]["type"])
    for i, x in enumerate(a):
        if i not in ma:
            acc[x["type"]]["only_a"] += 1
    for j, y in enumerate(b):
        if j not in mb:
            acc[y["type"]]["only_b"] += 1


def summarize(acc: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    out = {}
    tot = defaultdict(int)
    for t, s in sorted(acc.items()):
        if t.startswith("_"):
            continue
        n_a = s["matched"] + s["only_a"]
        n_b = s["matched"] + s.get("only_b", 0)
        r = {"n_a": n_a, "n_b": n_b, "matched": s["matched"],
             "dice_detect": round(2 * s["matched"] / (n_a + n_b), 3) if (n_a + n_b) else None}
        for k in ("type", "fam", "refdes", "value", "part_number", "label", "pins", "text", "cat"):
            n = s.get(f"{k}_n", s["matched"]) if k in ("refdes", "value", "part_number", "label", "pins") else s["matched"]
            if f"{k}_same" in s and n:
                r[f"{k}_agree"] = round(s[f"{k}_same"] / n, 3)
        out[t] = r
        for k, v in s.items():
            tot[k] += v
    return out


def agree(tids: List[str]) -> Dict[str, Any]:
    ab = defaultdict(lambda: defaultdict(int))
    fa = defaultdict(lambda: defaultdict(int))
    fb = defaultdict(lambda: defaultdict(int))
    tab = defaultdict(lambda: defaultdict(int))
    audits = defaultdict(list)
    n = 0
    for tid in tids:
        raw = GT / "raw" / tid
        lp = label_path(tid)
        if not (raw / "comp_a.json").exists() or not (raw / "comp_b.json").exists() or not lp.exists():
            continue
        n += 1
        def _latest_pass(prefix: str) -> Path:
            cands = [raw / f"{prefix}{s}.json" for s in ("_fix3", "_fix2", "_fix1", "_r2", "_r1", "")]
            cands = [p for p in cands if p.exists()]
            return max(cands, key=lambda p: p.stat().st_mtime) if cands else raw / f"{prefix}.json"

        A = raw_comps(json.loads(_latest_pass("comp_a").read_text()))
        B = raw_comps(json.loads(_latest_pass("comp_b").read_text()))
        lab = json.loads(lp.read_text())
        F = final_comps(lab)
        compare_sets(A, B, ab)
        compare_sets(F, A, fa)
        compare_sets(F, B, fb)
        if (raw / "text_a.json").exists() and (raw / "text_b.json").exists():
            compare_texts(text_items(json.loads((raw / "text_a.json").read_text())),
                          text_items(json.loads((raw / "text_b.json").read_text())), tab)
        for k, v in (lab.get("audit") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                audits[k].append(v)
    return {"tiles": n, "comp_A_vs_B": summarize(ab), "comp_confusions_A_vs_B": dict(sorted(ab["_confusions"].items(), key=lambda kv: -kv[1])),
            "final_vs_A": summarize(fa), "final_vs_B": summarize(fb), "text_A_vs_B": summarize(tab),
            "audit_means": {k: round(sum(v) / len(v), 3) for k, v in audits.items()}}


def qa_sample(frac: float) -> List[str]:
    tiles = [t for t in load_manifest() if label_path(t["tile_id"]).exists()]
    by = defaultdict(list)
    for t in tiles:
        by[t.get("brand")].append(t["tile_id"])
    out = []
    for b, ids in sorted(by.items()):
        ids.sort(key=lambda s: hashlib.sha1(("qa" + s).encode()).hexdigest())
        out.extend(ids[: max(1, round(frac * len(ids)))])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["overlay", "agree", "sample"])
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--out", default=str(GT / "qa_overlays"))
    ap.add_argument("--no-nets", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "sample":
        print(" ".join(qa_sample(a.frac)))
        return 0
    tids = a.tiles or sorted(p.stem for p in (GT / "labels").glob("*.json"))
    if a.cmd == "overlay":
        for t in tids:
            print(overlay(t, Path(a.out), nets=not a.no_nets, scale=a.scale))
        return 0
    res = agree(tids)
    s = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(s)
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
