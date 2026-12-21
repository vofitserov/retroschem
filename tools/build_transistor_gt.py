#!/usr/bin/env python3
"""Build Gemini ground truth for transistor orientation / pin sides (training/transistor_bench).

For each selected tiles_1000 tile, Gemini lists EVERY transistor symbol with its type, refdes,
center, half-size and, per terminal (B/C/E or G/D/S), the side (L/R/U/D) in which the lead runs
as it leaves the symbol body. Two independent passes; an adjudication pass resolves disagreements.

Tile selection:
  * every tile of the three full-sheet benchmark schematics (toshiba_sa725, yamaha_cr620,
    pioneer_sx550) so `tools/transistor_bench.py --full` can measure full-sheet recall,
  * all check_set_v1 tiles, all other val tiles with transistors,
  * the 2 most transistor-rich train tiles of every other schematic.

Usage:
  ./.venv/bin/python tools/build_transistor_gt.py [--force] [--workers 8] [--only TILE_ID ...]
  ./.venv/bin/python tools/build_transistor_gt.py --overlays   # render overlays only
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "training/transistor_bench"
TILES_MANIFEST = REPO / "training/tiles_1000/manifest.json"
CHECK_MANIFEST = REPO / "training/check_set_v1/manifest.json"
MODEL = "gemini-4-neon"
PROJECT = "vofitserov-retroschem-test"
FULL_SHEETS = ("toshiba_sa725", "yamaha_cr620", "pioneer_sx550")
TX_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")

Side = Literal["L", "R", "U", "D"]


class Terminal(BaseModel):
    name: Literal["B", "C", "E", "G", "D", "S"]
    side: Side = Field(description="Direction the terminal's lead/wire travels as it LEAVES the transistor symbol body (circle if drawn): L=left, R=right, U=up, D=down in the image.")
    exit_x_norm: Optional[float] = Field(default=None, description="Normalized X of the point where this lead leaves the circle/body.")
    exit_y_norm: Optional[float] = Field(default=None, description="Normalized Y of the point where this lead leaves the circle/body.")


class Transistor(BaseModel):
    id: str = Field(description="Local id Q1, Q2, ... (NOT the printed refdes)")
    type: Literal["npn", "pnp", "njf", "pjf", "nmos", "pmos"]
    refdes: Optional[str] = Field(default=None, description="Printed reference designator next to this transistor, e.g. Q102, TR5. Null if not legible. Never invent.")
    part_number: Optional[str] = Field(default=None, description="Printed part number, e.g. 2SC941-Y, 2SA733. Null if not legible.")
    cx_norm: float = Field(description="Normalized X of the transistor SYMBOL center (circle center, or center of base bar + C/E leads).")
    cy_norm: float = Field(description="Normalized Y of the transistor symbol center.")
    half_size_norm: float = Field(description="Half of the symbol's size (circle radius, or half the body extent) as a fraction of the tile WIDTH.")
    has_circle: bool = Field(default=False, description="True if the transistor is drawn with an envelope circle.")
    is_partial_on_border: bool = Field(default=False, description="True if the symbol itself is cut off by the tile edge.")
    terminals: List[Terminal] = Field(description="Exactly 3 terminals: B,C,E for bipolar; G,D,S for FETs.")
    confidence: Literal["high", "medium", "low"] = "high"


class TLabels(BaseModel):
    tile_summary: str
    transistors: List[Transistor]


BASE_PROMPT = """You are an expert analog electronics engineer reading a cropped tile ({w}x{h} px) from a 1970s {model} stereo receiver service-manual schematic.
List EVERY transistor symbol in the tile (bipolar npn/pnp, JFET njf/pjf, MOSFET nmos/pmos). Transistors may or may not be drawn inside a circle. Do NOT list diodes, ICs, op-amps or other parts. Include transistors cut by the tile edge (set is_partial_on_border) only if the body (base bar and at least part of C/E leads) is visible.

For each transistor:
- type: bipolar arrow on the emitter pointing OUT of the base = npn, pointing IN toward the base = pnp. JFET: gate arrow pointing in = njf, out = pjf.
- refdes / part_number: copy ONLY printed text belonging to this transistor (e.g. Q102, TR3, 2SC941-Y). Never guess.
- cx_norm, cy_norm: center of the symbol (circle center, or center of the base bar + C/E lead group), normalized by tile width/height. half_size_norm: circle radius (or half body extent) / tile width.
- terminals: exactly three: B, C, E (bipolar) or G, D, S (FET). The emitter is the lead with the arrow. For each terminal give `side` = the direction (L, R, U, D in image coordinates; U = toward the top of the image) in which that terminal's lead/wire travels at the moment it LEAVES the transistor symbol body: find where the lead crosses the circle (or, without a circle, where the short angled C/E stub or base stub ends and the external wire begins) and look at the direction the connecting wire continues right beyond that point.
  Examples: a classic upright npn with base wire coming from the left and C/E wires running vertically -> B=L, C=U, E=D. If the collector stub ends at the top-right of the symbol and the wire then runs horizontally to the right -> C=R. A transistor rotated so its base comes from below -> B=D.
  Also give exit_x_norm, exit_y_norm: the normalized point where the lead leaves the circle/body.
- C and E are DIFFERENT leads; never assign both to the same lead. Check which angled lead carries the arrow.
Return JSON matching the schema."""

ADJUDICATE_PROMPT = """You are adjudicating transistor ground truth for this schematic tile ({w}x{h} px, {model}). Two independent expert labelings A and B disagree somewhere (missing transistor, type, or terminal sides).
Produce the FINAL, corrected list by looking carefully at the image:
- Keep a transistor only if you see its symbol; add any transistor both missed; merge duplicates.
- type: emitter arrow pointing out = npn, in = pnp (JFET gate arrow in = njf, out = pjf).
- For each terminal, `side` (L/R/U/D, image coordinates, U = up) is the direction its lead/wire travels at the moment it LEAVES the symbol body (circle boundary, or the end of the short angled C/E / base stub). Example: upright npn, base from the left, C/E wires vertical -> B=L, C=U, E=D; collector stub ending top-right with the wire continuing to the right -> C=R. The emitter is the lead carrying the arrow - verify C vs E carefully.
- refdes/part_number only if printed. Use precise centers and exit points. Set confidence low if unsure.

A = {a}

B = {b}

Return JSON matching the schema."""


_CLIENT = None


def _client():
    """One shared client (a temporary client gets closed when garbage-collected mid-request)."""
    global _CLIENT
    if _CLIENT is None:
        import certifi
        from google import genai

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        _CLIENT = genai.Client(enterprise=True, project=PROJECT, location="global")
    return _CLIENT


def _ask(prompt: str, img: Path, thinking: str = "medium") -> TLabels:
    data = base64.b64encode(img.read_bytes()).decode("ascii")
    last: Optional[Exception] = None
    client = _client()
    for level in [thinking, thinking, "low"]:
        try:
            r = client.interactions.create(
                model=MODEL,
                input=[{"type": "text", "text": prompt}, {"type": "image", "data": data, "mime_type": "image/png"}],
                generation_config={"thinking_level": level},
                response_format={"type": "text", "mime_type": "application/json", "schema": TLabels.model_json_schema()},
                store=False,
            )
            return TLabels.model_validate_json(r.output_text)
        except Exception as e:  # retry transient API / JSON errors
            last = e
    raise RuntimeError(f"Gemini labeling failed for {img.name}: {last}")


def _sides(t: Transistor) -> Dict[str, str]:
    return {term.name: term.side for term in t.terminals}


def _match(a: List[Transistor], b: List[Transistor], tol: float = 0.05) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    pairs, used = [], set()
    for i, ta in enumerate(a):
        best = None
        for j, tb in enumerate(b):
            if j in used:
                continue
            d = math.hypot(ta.cx_norm - tb.cx_norm, ta.cy_norm - tb.cy_norm)
            if d <= max(tol, 1.2 * ta.half_size_norm) and (best is None or d < best[0]):
                best = (d, j)
        if best:
            used.add(best[1])
            pairs.append((i, best[1]))
    ua = [i for i in range(len(a)) if i not in {p[0] for p in pairs}]
    ub = [j for j in range(len(b)) if j not in used]
    return pairs, ua, ub


def _agree(a: TLabels, b: TLabels) -> bool:
    pairs, ua, ub = _match(a.transistors, b.transistors)
    if ua or ub:
        return False
    for i, j in pairs:
        ta, tb = a.transistors[i], b.transistors[j]
        if ta.type != tb.type or _sides(ta) != _sides(tb) or len(ta.terminals) != 3:
            return False
    return True


def _compact(lab: TLabels) -> str:
    return json.dumps([t.model_dump(exclude_none=True) for t in lab.transistors], separators=(",", ":"))


def select_tiles() -> List[Dict[str, Any]]:
    man = json.loads(TILES_MANIFEST.read_text())
    tiles = man["tiles"]
    cs = {x["tile_id"] for x in json.loads(CHECK_MANIFEST.read_text())["tiles"]}

    def ntx(x):
        return sum((x.get("class_counts") or {}).get(k, 0) for k in TX_TYPES)

    sel: Dict[str, str] = {}
    for x in tiles:
        if x["schematic_id"] in FULL_SHEETS:
            sel[x["tile_id"]] = "full_sheet"
        elif x["tile_id"] in cs:
            sel[x["tile_id"]] = "check_set"
        elif x["split"] == "val" and ntx(x) > 0:
            sel[x["tile_id"]] = "val"
    for sid in man["schematics"]:
        if sid in FULL_SHEETS:
            continue
        tr = sorted([x for x in tiles if x["schematic_id"] == sid and x["split"] == "train"], key=lambda x: -ntx(x))[:2]
        for x in tr:
            sel.setdefault(x["tile_id"], "train")
    out = []
    for x in tiles:
        if x["tile_id"] in sel:
            out.append({**x, "bench_source": sel[x["tile_id"]]})
    return out


SHEET_TILE = 1400
SHEET_STRIDE = 1000
SHEET_MODEL_NAMES = {"toshiba_sa725": "Toshiba SA-725", "yamaha_cr620": "Yamaha CR-620", "pioneer_sx550": "Pioneer SX-550"}


def sheet_grid_tiles() -> List[Dict[str, Any]]:
    """Complete-coverage grid (1400 px tiles, 1000 px stride) over the upright full sheets, for full-sheet recall.

    tiles_1000 only covers selected regions of each sheet, so --full GT comes from this grid instead.
    Tile PNGs are regenerable (gitignored) under training/transistor_bench/sheet_tiles/.
    """
    import cv2
    from backend.cv_pipeline import rotate_image_ccw

    man = json.loads(TILES_MANIFEST.read_text())
    out = []
    td = OUT / "sheet_tiles"
    td.mkdir(parents=True, exist_ok=True)
    for sid in FULL_SHEETS:
        sc = man["schematics"][sid]
        img = None
        W, H = sc["native_size"]
        xs = list(range(0, max(1, W - SHEET_TILE) + 1, SHEET_STRIDE))
        ys = list(range(0, max(1, H - SHEET_TILE) + 1, SHEET_STRIDE))
        if xs[-1] + SHEET_TILE < W:
            xs.append(W - SHEET_TILE)
        if ys[-1] + SHEET_TILE < H:
            ys.append(H - SHEET_TILE)
        for r, y0 in enumerate(ys):
            for c, x0 in enumerate(xs):
                tid = f"{sid}_grid_r{r:02d}c{c:02d}"
                p = td / f"{tid}.png"
                if not p.exists():
                    if img is None:
                        img = cv2.imread(str(REPO / sc["source_schematic"]), cv2.IMREAD_COLOR)
                        if sc.get("rotate_ccw"):
                            img = rotate_image_ccw(img, int(sc["rotate_ccw"]))
                        assert img.shape[1] == W and img.shape[0] == H, (sid, img.shape, W, H)
                    cv2.imwrite(str(p), img[y0:y0 + SHEET_TILE, x0:x0 + SHEET_TILE])
                ink = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                dark = float((ink < 128).mean())
                out.append({
                    "tile_id": tid, "brand": sid.split("_")[0], "schematic_id": sid, "split": "sheet_grid",
                    "repo_image_path": str(p.relative_to(REPO)), "width": ink.shape[1], "height": ink.shape[0],
                    "native_xyxy": [x0, y0, x0 + ink.shape[1], y0 + ink.shape[0]], "work_scale": 1.0,
                    "model_name": SHEET_MODEL_NAMES[sid], "source_schematic": sc["source_schematic"],
                    "bench_source": "sheet_grid", "dark_frac": round(dark, 4),
                })
    return out


def label_tile(tile: Dict[str, Any], force: bool, gt_dir: str = "gt", raw_dir: str = "raw") -> Dict[str, Any]:
    tid = tile["tile_id"]
    img = REPO / tile["repo_image_path"]
    raw = OUT / raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    final_p = OUT / gt_dir / f"{tid}.json"
    if tile.get("dark_frac", 1.0) < 0.004:  # blank margin tile: no symbols
        final_p.parent.mkdir(parents=True, exist_ok=True)
        if not final_p.exists():
            final_p.write_text(json.dumps({
                "tile_id": tid, "brand": tile["brand"], "schematic_id": tile["schematic_id"],
                "image_path": tile["repo_image_path"], "image_size": [tile["width"], tile["height"]],
                "native_xyxy": tile["native_xyxy"], "work_scale": 1.0, "bench_source": tile["bench_source"],
                "adjudicated": False, "blank": True, "n_pass1": 0, "n_pass2": 0, "transistors": []}, indent=1))
        return {"tile_id": tid, "blank": True}
    if final_p.exists() and not force:
        return {"tile_id": tid, "cached": True}
    fmt = dict(w=tile.get("width"), h=tile.get("height"), model=tile.get("model_name", "vintage"))
    passes = []
    for i in (1, 2):
        cp = raw / f"{tid}.pass{i}.json"
        if cp.exists() and not force:
            passes.append(TLabels.model_validate_json(cp.read_text()))
        else:
            lab = _ask(BASE_PROMPT.format(**fmt), img)
            cp.write_text(lab.model_dump_json(indent=1))
            passes.append(lab)
    adjudicated = False
    if _agree(passes[0], passes[1]):
        final = passes[0]
    else:
        ap = raw / f"{tid}.adjudicated.json"
        if ap.exists() and not force:
            final = TLabels.model_validate_json(ap.read_text())
        else:
            final = _ask(ADJUDICATE_PROMPT.format(a=_compact(passes[0]), b=_compact(passes[1]), **fmt), img)
            ap.write_text(final.model_dump_json(indent=1))
        adjudicated = True
    rec = {
        "tile_id": tid, "brand": tile["brand"], "schematic_id": tile["schematic_id"],
        "image_path": tile["repo_image_path"], "image_size": [tile.get("width"), tile.get("height")],
        "native_xyxy": tile.get("native_xyxy"), "work_scale": tile.get("work_scale"),
        "bench_source": tile["bench_source"], "adjudicated": adjudicated,
        "n_pass1": len(passes[0].transistors), "n_pass2": len(passes[1].transistors),
        "transistors": [t.model_dump() for t in final.transistors],
    }
    final_p.parent.mkdir(parents=True, exist_ok=True)
    final_p.write_text(json.dumps(rec, indent=1))
    return {"tile_id": tid, "cached": False, "adjudicated": adjudicated, "n": len(final.transistors),
            "n1": rec["n_pass1"], "n2": rec["n_pass2"]}


class ZoomTerminal(BaseModel):
    name: Literal["B", "C", "E", "G", "D", "S"]
    side: Side


class ZoomLabel(BaseModel):
    arrow_observation: str = Field(description="Which lead carries the arrowhead (upper/lower/left/right) and whether it points toward the base/gate bar (IN) or away from it (OUT).")
    type: Literal["npn", "pnp", "njf", "pjf", "nmos", "pmos", "not_a_transistor"]
    terminals: List[ZoomTerminal]


ZOOM_PROMPT = """This is an enlarged crop of ONE transistor symbol (centered in the crop) from a 1970s {model} service-manual schematic. Neighbouring parts may be partly visible at the edges - describe ONLY the centered transistor.
1. arrow_observation: find the arrowhead. For a bipolar transistor it sits on one of the two angled leads (that lead is the EMITTER); say which lead (e.g. upper-right / lower-right) and whether the arrow points toward the base bar (IN) or away from it (OUT).
2. type: arrow OUT = npn, arrow IN = pnp. JFET (gate line touching a channel bar, arrow on the gate): arrow IN = njf, OUT = pjf. MOSFET: nmos/pmos. If the centered symbol is not a transistor, answer not_a_transistor.
3. terminals: B, C, E (or G, D, S). The emitter is the lead with the arrow; the collector is the other angled lead. For each terminal give side = the direction (L, R, U, D; U = up in the crop) in which its lead/wire travels at the moment it leaves the symbol body (circle boundary, or the end of the short angled stub / base stub), judged by where the wire continues right beyond that point.
Return JSON matching the schema."""


def _ask_zoom(prompt: str, png: bytes) -> ZoomLabel:
    data = base64.b64encode(png).decode("ascii")
    last: Optional[Exception] = None
    for level in ["medium", "medium", "low"]:
        try:
            r = _client().interactions.create(
                model=MODEL,
                input=[{"type": "text", "text": prompt}, {"type": "image", "data": data, "mime_type": "image/png"}],
                generation_config={"thinking_level": level},
                response_format={"type": "text", "mime_type": "application/json", "schema": ZoomLabel.model_json_schema()},
                store=False,
            )
            return ZoomLabel.model_validate_json(r.output_text)
        except Exception as e:
            last = e
    raise RuntimeError(f"zoom failed: {last}")


ZOOM_CROPS = OUT / "overlays" / "zoom_crops"  # gitignored, regenerable


def make_zoom_crops(gt_paths: List[Path]) -> None:
    """Crop every GT transistor (2.4x half-size radius) from the NATIVE-resolution sheet when the tile was
    downscaled (work_scale < 1), else from the tile; upscale to >= 640 px. Serial, one sheet in memory at a time."""
    import cv2

    man = json.loads(TILES_MANIFEST.read_text())
    ZOOM_CROPS.mkdir(parents=True, exist_ok=True)
    by_sheet: Dict[str, List[Path]] = {}
    for p in gt_paths:
        by_sheet.setdefault(json.loads(p.read_text())["schematic_id"], []).append(p)
    for sid, paths in sorted(by_sheet.items()):
        sheet = None
        for p in paths:
            g = json.loads(p.read_text())
            tw, th = g["image_size"]
            nx0, ny0, nx1, ny1 = g["native_xyxy"]
            s = (nx1 - nx0) / float(tw)
            todo = [k for k in range(len(g["transistors"])) if not (ZOOM_CROPS / f"{g['tile_id']}__{k}.png").exists()]
            if not todo:
                continue
            if s > 1.05 and sheet is None:
                sc = man["schematics"][sid]
                sheet = cv2.imread(str(REPO / sc["source_schematic"]), cv2.IMREAD_COLOR)
                if sc.get("rotate_ccw"):
                    from backend.cv_pipeline import rotate_image_ccw
                    sheet = rotate_image_ccw(sheet, int(sc["rotate_ccw"]))
            src, ox, oy, f = (sheet, nx0, ny0, s) if s > 1.05 else (cv2.imread(str(REPO / g["image_path"])), 0, 0, 1.0)
            H, W = src.shape[:2]
            for k in todo:
                t = g["transistors"][k]
                cx, cy = ox + t["cx_norm"] * tw * f, oy + t["cy_norm"] * th * f
                R = max(48 * f, 2.4 * t["half_size_norm"] * tw * f)
                x0, y0, x1, y1 = max(0, int(cx - R)), max(0, int(cy - R)), min(W, int(cx + R)), min(H, int(cy + R))
                crop = src[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                z = max(1.0, 640.0 / max(crop.shape[:2]))
                crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) if z > 1 else crop
                cv2.imwrite(str(ZOOM_CROPS / f"{g['tile_id']}__{k}.png"), crop)
        del sheet
        print(f"crops ready: {sid}", flush=True)


def verify_tile(gt_path: Path, raw_dir: str, model_name: str) -> Dict[str, Any]:
    """Zoomed per-transistor verification: two independent zoomed reads; when both agree they override the
    tile-level type / terminal sides (tile-level reads miss small emitter arrows); otherwise keep the tile read."""
    g = json.loads(gt_path.read_text())
    raw = OUT / raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    for k, t in enumerate(g["transistors"]):
        if "tile_read" not in t:
            t["tile_read"] = {"type": t["type"], "terminals": [dict(x) for x in t["terminals"]]}
        cp_img = ZOOM_CROPS / f"{g['tile_id']}__{k}.png"
        if not cp_img.exists():
            continue
        png = cp_img.read_bytes()
        zs = []
        for i in (1, 2):
            cp = raw / f"{g['tile_id']}__{k}.zoom{i}.json"
            if cp.exists():
                zs.append(ZoomLabel.model_validate_json(cp.read_text()))
            else:
                z = _ask_zoom(ZOOM_PROMPT.format(model=model_name), png)
                cp.write_text(z.model_dump_json(indent=1))
                zs.append(z)
        zsides = [{ROLE_OF[x.name]: x.side for x in z.terminals} for z in zs]
        tsides = {ROLE_OF[x["name"]]: x["side"] for x in t["tile_read"]["terminals"]}
        t["zoom_reads"] = [{"type": z.type, "sides": s, "arrow": z.arrow_observation} for z, s in zip(zs, zsides)]
        zoom_agree = zs[0].type == zs[1].type and zsides[0] == zsides[1] and len(zsides[0]) == 3
        if zoom_agree and zs[0].type == "not_a_transistor":
            t["verify"] = "zoom_says_not_transistor"
            t["confidence"] = "low"
        elif zoom_agree:
            same = zs[0].type == t["tile_read"]["type"] and zsides[0] == tsides
            t["verify"] = "agree" if same else "corrected_by_zoom"
            t["type"] = zs[0].type
            names = {"B": "G", "C": "D", "E": "S"} if FAMILY_OF[zs[0].type] != "bjt" else {"B": "B", "C": "C", "E": "E"}
            exits = {ROLE_OF[x["name"]]: x for x in t["tile_read"]["terminals"]}
            new_terms = []
            for role, side in zsides[0].items():
                e = exits.get(role, {})
                new_terms.append({"name": names[role], "side": side,
                                  "exit_x_norm": e.get("exit_x_norm") if e.get("side") == side else None,
                                  "exit_y_norm": e.get("exit_y_norm") if e.get("side") == side else None})
            t["terminals"] = new_terms
        else:
            t["verify"] = "zoom_disagree_kept_tile_read"
            t["confidence"] = "low" if t.get("confidence") == "low" else "medium"
        stats[t["verify"]] += 1
    gt_path.write_text(json.dumps(g, indent=1))
    return {"tile_id": g["tile_id"], **stats}


ROLE_OF = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
FAMILY_OF = {"npn": "bjt", "pnp": "bjt", "njf": "jfet", "pjf": "jfet", "nmos": "mos", "pmos": "mos", "not_a_transistor": "none"}


def write_manifest(tiles: List[Dict[str, Any]], gt_dir: str = "gt", name: str = "manifest.json") -> None:
    entries = []
    for t in tiles:
        p = OUT / gt_dir / f"{t['tile_id']}.json"
        if not p.exists():
            continue
        g = json.loads(p.read_text())
        entries.append({
            "tile_id": t["tile_id"], "brand": t["brand"], "schematic_id": t["schematic_id"],
            "bench_source": t["bench_source"], "split": t["split"],
            "image_path": t["repo_image_path"], "gt_path": str(p.relative_to(REPO)),
            "image_size": [t.get("width"), t.get("height")], "native_xyxy": t.get("native_xyxy"),
            "source_schematic": t.get("source_schematic"), "n_transistors": len(g["transistors"]),
            "adjudicated": g["adjudicated"],
        })
    man = {
        "version": "1.0.0", "model": MODEL,
        "description": "Transistor orientation / pin-side GT (Gemini 2 passes + adjudication on disagreement). "
                       "Terminal side = direction the lead/wire travels as it leaves the symbol body (image coords, U = up).",
        "full_sheets": list(FULL_SHEETS),
        "summary": {"tiles": len(entries), "transistors": sum(e["n_transistors"] for e in entries),
                    "adjudicated_tiles": sum(1 for e in entries if e["adjudicated"])},
        "tiles": entries,
    }
    if gt_dir != "gt":
        man["description"] += f" Complete {SHEET_TILE}px/{SHEET_STRIDE}px-stride grid over the upright full sheets (native coords) for full-sheet recall."
    (OUT / name).write_text(json.dumps(man, indent=1))


SIDE_VEC = {"L": (-1, 0), "R": (1, 0), "U": (0, -1), "D": (0, 1)}
TERM_COL = {"B": (255, 0, 0), "G": (255, 0, 0), "C": (0, 160, 0), "D": (0, 160, 0), "E": (0, 0, 255), "S": (0, 0, 255)}


def render_overlays(tile_ids: Optional[List[str]] = None, gt_dir: str = "gt") -> None:
    import cv2

    od = OUT / "overlays"
    od.mkdir(parents=True, exist_ok=True)
    for p in sorted((OUT / gt_dir).glob("*.json")):
        g = json.loads(p.read_text())
        if tile_ids and g["tile_id"] not in tile_ids:
            continue
        if not g["transistors"]:
            continue
        img = cv2.imread(str(REPO / g["image_path"]))
        h, w = img.shape[:2]
        for t in g["transistors"]:
            cx, cy = int(t["cx_norm"] * w), int(t["cy_norm"] * h)
            r = max(10, int(t["half_size_norm"] * w))
            cv2.circle(img, (cx, cy), r, (200, 0, 200), 2)
            for term in t["terminals"]:
                col = TERM_COL[term["name"]]
                if term.get("exit_x_norm") is not None and term.get("exit_y_norm") is not None:
                    ex, ey = int(term["exit_x_norm"] * w), int(term["exit_y_norm"] * h)
                else:
                    ex, ey = cx, cy
                vx, vy = SIDE_VEC[term["side"]]
                cv2.circle(img, (ex, ey), 5, col, -1)
                cv2.arrowedLine(img, (ex, ey), (ex + vx * 40, ey + vy * 40), col, 3, tipLength=0.35)
                cv2.putText(img, term["name"], (ex + vx * 44 - 6, ey + vy * 44 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            txt = f"{t['type']} {t.get('refdes') or ''}"
            cv2.putText(img, txt, (cx - r, cy - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 200), 2)
        cv2.imwrite(str(od / f"{g['tile_id']}.png"), img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--overlays", action="store_true", help="only render overlays")
    ap.add_argument("--sheet-grid", action="store_true", help="label the complete full-sheet grid (sheet_manifest.json)")
    ap.add_argument("--verify", action="store_true", help="zoomed per-transistor verification pass (2 zoom reads)")
    args = ap.parse_args()
    if args.verify:
        gt_dir, raw_dir, manifest = ("sheet_gt", "raw_sheet_zoom", "sheet_manifest.json") if args.sheet_grid else ("gt", "raw_zoom", "manifest.json")
        man = json.loads((OUT / manifest).read_text())
        names = {t["schematic_id"]: t.get("model_name") for t in json.loads(TILES_MANIFEST.read_text())["tiles"]}
        paths = [REPO / e["gt_path"] for e in man["tiles"] if e["n_transistors"] and (not args.only or e["tile_id"] in args.only)]
        make_zoom_crops(paths)

        def vjob(p):
            try:
                sid = json.loads(p.read_text())["schematic_id"]
                return verify_tile(p, raw_dir, names.get(sid) or "vintage")
            except Exception as e:
                return {"path": p.name, "error": str(e)[:300]}

        tot = Counter()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(vjob, paths):
                print(res, flush=True)
                tot.update({k: v for k, v in res.items() if isinstance(v, int)})
        print("verify totals:", dict(tot))
        if args.sheet_grid:
            write_manifest(sheet_grid_tiles(), gt_dir="sheet_gt", name="sheet_manifest.json")
        else:
            write_manifest(select_tiles())
        return 0
    if args.sheet_grid:
        tiles = sheet_grid_tiles()
        if args.only:
            tiles = [t for t in tiles if t["tile_id"] in set(args.only)]
        if not args.overlays:
            print(f"labeling {len(tiles)} sheet-grid tiles ({sum(t['dark_frac'] < 0.004 for t in tiles)} blank)", flush=True)

            def gjob(t):
                try:
                    return label_tile(t, args.force, gt_dir="sheet_gt", raw_dir="raw_sheet")
                except Exception as e:
                    return {"tile_id": t["tile_id"], "error": str(e)[:300]}

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for res in ex.map(gjob, tiles):
                    print(res, flush=True)
            if not args.only:
                write_manifest(tiles, gt_dir="sheet_gt", name="sheet_manifest.json")
        render_overlays([t["tile_id"] for t in tiles], gt_dir="sheet_gt")
        print("done", flush=True)
        return 0
    tiles = select_tiles()
    if args.only:
        tiles = [t for t in tiles if t["tile_id"] in set(args.only)]
    if not args.overlays:
        print(f"labeling {len(tiles)} tiles", flush=True)

        def job(t):
            try:
                return label_tile(t, args.force)
            except Exception as e:
                return {"tile_id": t["tile_id"], "error": str(e)[:300]}

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(job, tiles):
                print(res, flush=True)
        if not args.only:
            write_manifest(tiles)
    render_overlays([t["tile_id"] for t in tiles] if args.only else None)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
