#!/usr/bin/env python3
"""Audited Gemini ground truth for all 1000 tiles of training/tiles_1000.

Per tile (every Gemini response cached under training/tiles_1000_gt/raw/<tile>/):
  1. comp_a / comp_b : two independent full labelings - components (tight box, named pin points,
                       refdes/value/part_number), junction dots, non-connecting crossings, pin-level nets.
  2. text_a / text_b : two independent OCR passes - every text string, box, orientation, category.
  3. merge           : programmatic matching of A vs B (type family + IoU / center distance).
  4. adj_comp        : adjudication call only when A and B disagree (unmatched items, type / text /
                       pin-set conflicts); sees the image and both versions of each disputed item.
  5. zoom_<k>        : zoomed per-item verification (transistors, ICs/op-amps, polcaps, diodes,
                       crystals, low-confidence / adjudicated items). Zoom pins/box replace the tile
                       read when the zoom agrees on type; a type disagreement triggers a second zoom
                       read and is only applied when both zoom reads agree.
  6. adj_text        : adjudication of texts read differently / seen in one pass only.
  7. nets            : A and B nets are mapped onto the final components by pin position; when the
                       two connectivity partitions differ an adjudication call produces the final nets.

Outputs (training/tiles_1000_gt/):
  labels/<tile>.json       full audited label (see LABEL FORMAT below)
  oracle/<tile>.json       golden_eval `oracle_hires` conversion (elements + connections)
  manifest.json            tiles + splits (train / val / eval) - also loadable by
                           backend.self_improve.golden_eval.evaluate_pipeline_on_golden_set(manifest_path=...)
  yolo/                    YOLO-pose labels (26-class schema, kpt_shape [4,3]) + data.yaml
  ocr/                     OCR crops (gitignored) + ocr/<split>.jsonl crop list
  overlays/                review overlays (gitignored)

LABEL FORMAT (all coordinates normalized to the tile image, 0..1):
  {tile_id, image_w, image_h, split, components:[{id, type, bbox_norm:[x1,y1,x2,y2],
   pins:[{name, x_norm, y_norm}], refdes, value, part_number, label, is_partial_on_border,
   plus_mark:{x_norm,y_norm}|null, confidence, agreed_by, verify}],
   texts:[{id, text, bbox_norm, orientation H|V-up|V-down, category, owner_component_id, confidence, agreed_by}],
   junctions:[{x_norm,y_norm}], crossings:[{x_norm,y_norm}],
   nets:[{net_id, members:["<comp_id>.<pin>", ...]}], audit:{...}}

Usage:
  ./.venv/bin/python tools/label_tiles_1000.py --pilot 30          # pilot subset
  ./.venv/bin/python tools/label_tiles_1000.py                     # all 1000 (resumable)
  ./.venv/bin/python tools/label_tiles_1000.py --rebuild           # re-merge from cache, no new calls unless missing
  ./.venv/bin/python tools/label_tiles_1000.py --export-only       # manifest + oracle + yolo + ocr + overlays
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from backend.vision_model.schema import CLASS_PIN_NAMES, CLASS_TO_ID, NUM_KEYPOINTS  # noqa: E402

OUT = REPO / "training/tiles_1000_gt"
TILES_MANIFEST = REPO / "training/tiles_1000/manifest.json"
CHECK_MANIFEST = REPO / "training/check_set_v1/manifest.json"
GOLDEN_MANIFEST = REPO / "training/golden_eval/manifest.json"
MODEL = "gemini-4-neon"
PROJECT = "vofitserov-retroschem-test"
LABEL_VERSION = "1.0"

CompType = Literal[
    "res", "varres", "cap", "varcap", "polcap", "ind", "transformer", "crystal", "antenna",
    "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic",
    "gnd", "voltage", "ext_port", "other",
]
TX_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
FAMILY = {
    "res": "res", "varres": "res", "cap": "cap", "varcap": "cap", "polcap": "cap",
    "ind": "ind", "transformer": "ind", "diode": "diode", "zener": "diode",
    "npn": "tx", "pnp": "tx", "njf": "tx", "pjf": "tx", "nmos": "tx", "pmos": "tx",
    "opamp": "ic", "ic": "ic",
}


def fam(t: str) -> str:
    return FAMILY.get(t, t)


# ---------------------------------------------------------------------------
# Gemini response schemas (coordinates in Gemini's native 0..1000 grid, [y, x] order)
# ---------------------------------------------------------------------------

class GPin(BaseModel):
    name: str = Field(description="Pin name per the PIN NAMES table (e.g. p0, p1, pos, neg, anode, cathode, B, C, E, G, D, S, in_pos, in_neg, out, pri1, gnd, pin) or, for ICs, the printed pin number as a string.")
    yx: List[int] = Field(description="[y, x] in 0..1000: the END of this lead where it joins the wire (for IC pins: where the wire touches the IC body / pin badge center).")


class ZoomPin(BaseModel):
    name: str = Field(description="Pin name per the PIN NAMES table or printed pin number.")
    yx: List[int] = Field(description="[y, x] in 0..1000 IN THIS CROP.")
    role: Optional[str] = Field(default=None, description="opamp only: functional role 'in_pos', 'in_neg', or 'out' when pin is named by number.")


class GComp(BaseModel):
    id: str = Field(description="Local id E1, E2, ... (NOT the printed refdes)")
    type: CompType
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] in 0..1000: TIGHT box around the symbol drawing only (body + its short lead stubs), NOT its text labels.")
    pins: List[GPin] = Field(default_factory=list)
    refdes: Optional[str] = Field(default=None, description="Printed reference designator exactly as printed (R104, C21, Q3, IC101, T103, VR1, TR5). Null if not printed/legible. NEVER invent.")
    value: Optional[str] = Field(default=None, description="Printed value exactly as printed (4.7K, 0.01, 47/16, 100P, 10.7MHz). Null if none.")
    part_number: Optional[str] = Field(default=None, description="Printed part number (2SC1815, 1S1555, HA1137, STK-0050). Null if none.")
    label: Optional[str] = Field(default=None, description="ext_port only: terminal label text printed at the post (e.g. 'A', '12', 'L-IN', 'B+'). Null otherwise.")
    plus_mark_yx: Optional[List[int]] = Field(default=None, description="polcap only: [y, x] of the printed '+' polarity mark, if drawn.")
    is_partial_on_border: bool = Field(default=False, description="True only if the symbol itself is cut off by the tile edge.")
    confidence: Literal["high", "medium", "low"] = "high"


class GNet(BaseModel):
    members: List[str] = Field(description="Pin refs '<id>.<pin name>' (e.g. 'E3.p1', 'E7.B', 'E12.5') that are electrically joined inside the tile. >= 2 members.")


class CompLabels(BaseModel):
    components: List[GComp]
    junction_dots_yx: List[List[int]] = Field(default_factory=list, description="[y, x] of every solid junction dot.")
    crossings_yx: List[List[int]] = Field(default_factory=list, description="[y, x] of every 4-way wire crossing WITHOUT a dot (not connected).")
    nets: List[GNet] = Field(default_factory=list)


class GText(BaseModel):
    text: str = Field(description="The string exactly as printed (keep case, '.', '/', '-', 'μ', 'Ω', spaces between words).")
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] 0..1000 tight around the characters.")
    orientation: Literal["H", "V-up", "V-down"] = Field(description="H = normal horizontal; V-up = rotated, reads bottom-to-top; V-down = rotated, reads top-to-bottom.")
    category: Literal["refdes", "value", "part_number", "voltage", "net-label", "other"]


class TextLabels(BaseModel):
    texts: List[GText]


class AdjItem(BaseModel):
    item_id: str = Field(description="The disputed item id (D1, D2, ...) or NEW1, NEW2 ... for a missed component.")
    keep: bool = Field(description="True if this is a real, separate component symbol.")
    component: Optional[GComp] = Field(default=None, description="Final corrected component when keep=true.")


class AdjLabels(BaseModel):
    decisions: List[AdjItem]


class AdjText(BaseModel):
    item_id: str
    keep: bool
    text: Optional[GText] = None


class AdjTexts(BaseModel):
    decisions: List[AdjText]


class ZoomRead(BaseModel):
    observation: str = Field(description="One short sentence: what you see (e.g. 'arrow on emitter points out of the circle').")
    type: Literal[
        "res", "varres", "cap", "varcap", "polcap", "ind", "transformer", "crystal", "antenna",
        "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic",
        "gnd", "voltage", "ext_port", "other", "not_a_component",
    ]
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] 0..1000 of the target symbol IN THIS CROP.")
    pins: List[ZoomPin] = Field(default_factory=list, description="Pin points IN THIS CROP (0..1000).")
    refdes: Optional[str] = None
    value: Optional[str] = None
    part_number: Optional[str] = None
    plus_mark_yx: Optional[List[int]] = None


class NetsOut(BaseModel):
    nets: List[GNet]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PIN_TABLE = """PIN NAMES (use exactly these names):
- res, cap, varcap, ind: p0, p1 (p0 = the left end for horizontal parts, top end for vertical parts)
- varres (pot/trimmer): p0, p1 (track ends, same rule) and W (wiper/arrow lead)
- polcap: pos (the '+' / straight-plate side), neg
- diode, zener: anode (triangle base side), cathode (bar side)
- npn, pnp: B, C, E   (emitter = the lead with the arrow)
- njf, pjf, nmos, pmos: G, D, S
- opamp (ANY triangular amplifier / triangular IC body, even with numbered pins and no +/- marks): name every lead by its printed pin number when printed, else in_pos / in_neg / out / u1...
- ic (rectangle / hybrid / multi-pin block): every lead by its printed pin number ("1", "2", ...); unnumbered leads "u1", "u2", ...
- transformer / IF can: pri1, pri2 = the two ends of the primary (input / left / upper) winding, pri1 being the top (or left) end; sec1, sec2 = the ends of the secondary winding, sec1 top (or left); extra taps / center taps / more windings: t1, t2, ...
- crystal / ceramic filter: p0, p1 (and gnd for 3-terminal filters)
- antenna: p0; gnd symbol: gnd (top of the symbol where the wire attaches); voltage source / battery: pos, neg
- ext_port (board terminal post / connector pin): pin = the point where the circuit wire meets the terminal circle / post outline (not its center)
- other (lamp, fuse, switch, jack, meter, relay, speaker ...): t1, t2, ...
A pin point is the END of the component's own lead where it joins the circuit wire (for a resistor: the two ends of the zig-zag/box lead stubs)."""

COMP_PROMPT = """You are an expert analog electronics engineer creating exhaustive, precise ground truth for a cropped tile ({w}x{h} px) of a 1970s {model} stereo receiver service-manual schematic. Coordinates are integers 0..1000 normalized to the tile ([y, x] order; box_2d = [ymin, xmin, ymax, xmax]).

COMPONENTS - list EVERY electronic component symbol, including ones cut by the tile edge (set is_partial_on_border=true for those):
- Types: res, varres (potentiometer/trimmer: arrow or wiper), cap, varcap (variable/trimmer cap with arrow), polcap (electrolytic: '+' mark or one curved/hollow plate), ind (single coil), transformer (2+ coupled windings, IF can - ONE element), crystal (quartz crystal or ceramic filter/resonator, e.g. X1, CF101, Z101, F1), antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp (triangle amplifier symbol, INCLUDING large triangular multi-pin IC blocks such as TH-9015P, HA1201, RC4558 halves), ic (rectangular IC / hybrid module; its refdes and part number are often printed inside the body), gnd (ground symbol, one per symbol), voltage (battery/source), ext_port (board-edge terminal post/connector pin where a wire leaves the board, usually a small circle or square with a label), other (lamp, fuse, switch, jack, meter, relay, speaker, ...).
- Transistor polarity: arrow on the emitter pointing OUT of the base = npn, pointing IN = pnp. Look closely at every transistor.
- box_2d: TIGHT around the drawn symbol (body plus its short lead stubs). Never include its refdes/value text in the box.
- pins: every terminal of the component with its point (see PIN NAMES). Every component must have all its visible pins.
- refdes / value / part_number / label: copy ONLY text printed next to that component, exactly as printed. Never guess or auto-number.
- NOT components: text, voltage callouts, junction dots, wire crossings, block outlines, dashed shield boxes, arrows showing signal flow.

{pin_table}

JUNCTIONS: [y, x] of every solid junction dot. CROSSINGS: [y, x] of every place two wires cross WITHOUT a dot (not connected).

NETS: every electrical node inside the tile that joins 2+ component pins, as pin refs '<id>.<pin>'. Follow the wires: a T-junction or a dot connects; a plain crossing does NOT. Include gnd symbols (E9.gnd) and ext_ports. Ignore wires that only leave the tile.

Return JSON matching the schema."""

TEXT_PROMPT = """You are building OCR ground truth from a cropped tile ({w}x{h} px) of a 1970s {model} stereo receiver service-manual schematic. Coordinates are integers 0..1000 normalized to the tile; box_2d = [ymin, xmin, ymax, xmax].

List EVERY printed text string in the tile - one entry per separate label/word group (a refdes like 'R104', a value like '4.7K' or '47/16', a part number like '2SC1815', a voltage callout like '12.5V' or '-0.6', net/terminal labels like 'B+', 'L-CH', 'TO MUTING', pin numbers next to ICs, block titles, notes).
- text: exactly as printed, character by character. Do not normalize ('4.7K' stays '4.7K', '0.01' stays '0.01', 'μ' stays 'μ'). Strings partly cut by the tile edge: give only the visible characters.
- box_2d: TIGHT around the characters of that one string.
- orientation: H (normal), V-up (rotated 90 deg, reads bottom-to-top), V-down (reads top-to-bottom).
- category: refdes (component reference: R12, C3, Q101, TR5, IC1, VR2, D4, L1, T1, X1, CF1, S1, J1, P1 ...), value (resistance / capacitance / inductance / rating like 4.7K, 0.01, 100P, 47/16, 10μ/25V, 1/2W), part_number (semiconductor / IC type, e.g. 2SC1815, 1S1555, HA1137W, STK-0050), voltage (DC voltage callouts like 12.5V, 0.6, -14V), net-label (signal/terminal/connector labels, pin numbers, arrows text), other (titles, notes, anything else).
Do not skip small text. Do not list the same string twice.
Return JSON matching the schema."""

ADJ_PROMPT = """You are adjudicating ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic. Coordinates are 0..1000 normalized, [y, x] order; box_2d = [ymin, xmin, ymax, xmax].
Two independent expert labelings (A and B) agreed on the components listed under AGREED (context only, already final). They DISAGREED on the items under DISPUTED: an item seen by only one labeler, or seen by both with a different type / text / pins.

For EVERY disputed item look at the image and decide:
- keep=false if there is no real component symbol there, or it is a duplicate of an AGREED component or of another kept disputed item.
- keep=true and give the final corrected `component` (exact type, tight box_2d, all pins with names, refdes/value/part_number exactly as printed, label for ext_ports, plus_mark_yx for polcaps, confidence).
Check transistor arrow direction (out = npn, in = pnp), '+' marks (polcap), arrows (varres/varcap), crystal vs cap.
If you see a real component that neither A nor B listed, add it with item_id NEW1, NEW2, ...

{pin_table}

AGREED = {agreed}

DISPUTED = {disputed}

Return JSON matching the schema."""

ZOOM_PROMPT = """This is an enlarged crop from a 1970s {model} service-manual schematic. The TARGET component is approximately inside box_2d {hint} of this crop (0..1000, [ymin, xmin, ymax, xmax]); a previous reader labeled it '{prior_type}'. Neighbouring parts may be visible - describe ONLY the target.
Look very carefully and report: its exact type (for a bipolar transistor find the small filled arrowhead on the emitter lead: if its pointed TIP points toward the outer end of the lead / away from the vertical base bar it is npn, if the tip points toward the base bar it is pnp; JFET: arrow on the gate; polcap has a '+' mark or curved plate; zener has a bent bar; varres/varcap have an arrow), its tight box_2d in this crop, every pin point in this crop with the PIN NAMES below (IC: every lead by printed pin number), its printed refdes / value / part_number exactly as printed, and the '+' mark position for polcaps. Convention: ANY triangular amplifier / triangular IC body is type opamp (even with numbered pins and no +/- marks; for numbered opamp leads also set role to 'in_pos', 'in_neg', or 'out'); rectangular IC bodies are ic. Use type not_a_component if there is no component symbol at the target.

{pin_table}

Return JSON matching the schema."""

TEXT_ADJ_PROMPT = """You are adjudicating OCR ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic (0..1000 normalized coordinates, box_2d = [ymin, xmin, ymax, xmax]).
Two independent readers disagreed on the text items below (different reading, or seen by only one reader). For each item look closely at that spot in the image:
- keep=false if there is no printed text there or it duplicates another item.
- keep=true with the final `text` entry: the string exactly as printed, tight box_2d, orientation (H / V-up / V-down), category (refdes / value / part_number / voltage / net-label / other).

ITEMS = {items}

Return JSON matching the schema."""

NET_ADJ_PROMPT = """You are adjudicating the connectivity (netlist) ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic (0..1000 normalized, [y, x]).
FINAL COMPONENTS (id, type, refdes, box_2d, pins with [y, x]) = {comps}

Two readers traced nets differently:
A = {a}
B = {b}

Trace the wires in the image yourself and return the FINAL nets: every electrical node inside the tile joining 2+ pins, as pin refs '<id>.<pin>' using ONLY the component ids and pin names above. A dot or a T-junction connects; a plain crossing without a dot does NOT. Ignore wires that only leave the tile.
Return JSON matching the schema."""


# ---------------------------------------------------------------------------
# Gemini client + cached calls
# ---------------------------------------------------------------------------

_CLIENT = None
_CLIENT_LOCK = threading.Lock()
_API_SEM = threading.Semaphore(8)
_STATS = Counter()
_STATS_LOCK = threading.Lock()


def _client():
    """One shared client (a temporary client gets closed when garbage-collected mid-request)."""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            import certifi
            from google import genai

            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            _CLIENT = genai.Client(enterprise=True, project=PROJECT, location="global")
    return _CLIENT


def _stat(k: str, n: int = 1) -> None:
    with _STATS_LOCK:
        _STATS[k] += n


def _ask(prompt: str, png: bytes, schema: type, thinking: str = "high", resolution: str = "ultra_high") -> BaseModel:
    data = base64.b64encode(png).decode("ascii")
    last: Optional[Exception] = None
    # Dense tiles sometimes return empty/truncated output at high thinking; fall back to lower levels.
    levels = {"high": ["high", "high", "medium", "medium", "low"], "medium": ["medium", "medium", "low", "low"]}.get(thinking, [thinking] * 4)
    for attempt, level in enumerate(levels):
        try:
            with _API_SEM:
                r = _client().interactions.create(
                    model=MODEL,
                    input=[{"type": "text", "text": prompt},
                           {"type": "image", "data": data, "mime_type": "image/png", "resolution": resolution}],
                    generation_config={"thinking_level": level},
                    response_format={"type": "text", "mime_type": "application/json", "schema": schema.model_json_schema()},
                    store=False,
                )
            _stat("calls")
            try:
                u = r.usage
                _stat("in_tok", int(u.total_input_tokens or 0))
                _stat("out_tok", int((u.total_output_tokens or 0) + (u.total_thought_tokens or 0)))
            except Exception:
                pass
            out = schema.model_validate_json(r.output_text)
            if level != thinking:
                _stat("fallback_used")
            return out
        except Exception as e:  # transient API / quota / JSON errors
            last = e
            _stat("retries")
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                time.sleep(min(90, 10 * (2 ** attempt)) + random.random() * 5)
            else:
                time.sleep(2 + random.random() * 2)
    raise RuntimeError(f"Gemini call failed after {len(levels)} attempts: {str(last)[:300]}")


def _h(s: str) -> str:
    """Short content hash: cache keys of prompt-dependent calls change when their inputs change."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def cached(path: Path, schema: type, fn, force: bool = False, legacy: Optional[Path] = None) -> BaseModel:
    if legacy is not None and not path.exists() and legacy.exists() and not force:
        legacy.replace(path)  # pilot-era cache name (before prompt hashes)
    if path.exists() and not force:
        try:
            return schema.model_validate_json(path.read_text())
        except Exception:
            pass
    res = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(res.model_dump_json(indent=1))
    tmp.replace(path)
    return res


# ---------------------------------------------------------------------------
# Geometry helpers (internal: normalized floats, xyxy)
# ---------------------------------------------------------------------------

def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def box_from_g(b: Sequence[int]) -> Optional[List[float]]:
    if not b or len(b) != 4:
        return None
    y0, x0, y1, x1 = [float(v) / 1000.0 for v in b]
    x0, x1 = sorted((clamp01(x0), clamp01(x1)))
    y0, y1 = sorted((clamp01(y0), clamp01(y1)))
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return [x0, y0, x1, y1]


def pt_from_g(p: Optional[Sequence[int]]) -> Optional[Tuple[float, float]]:
    if not p or len(p) != 2:
        return None
    return clamp01(p[1] / 1000.0), clamp01(p[0] / 1000.0)


def to_g_box(b: Sequence[float]) -> List[int]:
    return [round(b[1] * 1000), round(b[0] * 1000), round(b[3] * 1000), round(b[2] * 1000)]


def to_g_pt(x: float, y: float) -> List[int]:
    return [round(y * 1000), round(x * 1000)]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center(b: Sequence[float]) -> Tuple[float, float]:
    return 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])


def center_close(a: Sequence[float], b: Sequence[float], aspect: float) -> bool:
    (ax, ay), (bx, by) = center(a), center(b)
    s = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 0.02)
    return math.hypot((ax - bx) * aspect, ay - by) <= 0.5 * s * max(aspect, 1.0)


def norm_txt(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[\s]+", "", s).upper().replace("Μ", "U").replace("µ", "U").replace("Ω", "")


# ---------------------------------------------------------------------------
# Internal component representation
# ---------------------------------------------------------------------------

def _clean_str(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = re.split(r"(?:','|\",\"|part_number_placeholder|plus_mark_yx)", s, maxsplit=1)[0]
    s = s.strip().strip("'\"")
    return s or None


def comp_from_g(c: GComp, src: str) -> Optional[Dict[str, Any]]:
    b = box_from_g(c.box_2d)
    if b is None:
        return None
    pins = []
    seen = set()
    for p in c.pins:
        pt = pt_from_g(p.yx)
        name = str(p.name).strip()
        if pt is None or not name or name in seen:
            continue
        seen.add(name)
        pins.append({"name": name, "x_norm": round(pt[0], 4), "y_norm": round(pt[1], 4), **({"role": p.role} if getattr(p, "role", None) else {})})
    pm = pt_from_g(c.plus_mark_yx) if c.type == "polcap" else None
    return {
        "src_id": c.id, "type": c.type, "bbox_norm": [round(v, 4) for v in b], "pins": pins,
        "refdes": _clean_str(c.refdes), "value": _clean_str(c.value),
        "part_number": _clean_str(c.part_number), "label": _clean_str(c.label),
        "plus_mark": {"x_norm": round(pm[0], 4), "y_norm": round(pm[1], 4)} if pm else None,
        "is_partial_on_border": bool(c.is_partial_on_border), "confidence": c.confidence, "src": src,
    }


def comp_to_g(c: Dict[str, Any], cid: str) -> Dict[str, Any]:
    d: Dict[str, Any] = {"id": cid, "type": c["type"], "box_2d": to_g_box(c["bbox_norm"]),
                         "pins": [{"name": p["name"], "yx": to_g_pt(p["x_norm"], p["y_norm"])} for p in c["pins"]]}
    for k in ("refdes", "value", "part_number", "label"):
        if c.get(k):
            d[k] = c[k]
    if c.get("is_partial_on_border"):
        d["is_partial_on_border"] = True
    return d


def match_items(a: List[Dict[str, Any]], b: List[Dict[str, Any]], aspect: float, same_family_only: bool = False) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy matching by score (IoU, family agreement, center proximity)."""
    cands = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            ov = iou(x["bbox_norm"], y["bbox_norm"])
            close = center_close(x["bbox_norm"], y["bbox_norm"], aspect)
            if ov < 0.15 and not close:
                continue
            same = fam(x["type"]) == fam(y["type"])
            if same_family_only and not same:
                continue
            if not same and ov < 0.35:
                continue
            score = ov + (0.5 if same else 0.0) + (0.3 if x["type"] == y["type"] else 0.0) + (0.1 if close else 0.0)
            cands.append((score, i, j))
    cands.sort(reverse=True)
    ua, ub, pairs = set(range(len(a))), set(range(len(b))), []
    for _, i, j in cands:
        if i in ua and j in ub:
            pairs.append((i, j))
            ua.discard(i)
            ub.discard(j)
    return pairs, sorted(ua), sorted(ub)


def avg_comp(x: Dict[str, Any], y: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(x)
    out["bbox_norm"] = [round(0.5 * (p + q), 4) for p, q in zip(x["bbox_norm"], y["bbox_norm"])]
    yp = {p["name"]: p for p in y["pins"]}
    pins = []
    for p in x["pins"]:
        q = yp.get(p["name"])
        if q:
            pins.append({"name": p["name"], "x_norm": round(0.5 * (p["x_norm"] + q["x_norm"]), 4), "y_norm": round(0.5 * (p["y_norm"] + q["y_norm"]), 4)})
        else:
            pins.append(p)
    xn = {p["name"] for p in x["pins"]}
    pins += [q for q in y["pins"] if q["name"] not in xn]
    out["pins"] = pins
    for k in ("refdes", "value", "part_number", "label", "plus_mark"):
        out[k] = x.get(k) or y.get(k)
    out["is_partial_on_border"] = bool(x["is_partial_on_border"] or y["is_partial_on_border"])
    return out


def pin_set_ok(t: str, pins: List[Dict[str, Any]]) -> bool:
    names = {p["name"] for p in pins}
    need = {
        "npn": {"B", "C", "E"}, "pnp": {"B", "C", "E"}, "njf": {"G", "D", "S"}, "pjf": {"G", "D", "S"},
        "nmos": {"G", "D", "S"}, "pmos": {"G", "D", "S"}, "polcap": {"pos", "neg"},
        "diode": {"anode", "cathode"}, "zener": {"anode", "cathode"},
    }.get(t)
    return need is None or need <= names


def disagreement(x: Dict[str, Any], y: Dict[str, Any]) -> List[str]:
    why = []
    if x["type"] != y["type"]:
        why.append(f"type {x['type']}/{y['type']}")
    for k in ("refdes", "value", "part_number", "label"):
        if x.get(k) and y.get(k) and norm_txt(x[k]) != norm_txt(y[k]):
            why.append(f"{k} {x[k]}/{y[k]}")
    if x["type"] == y["type"] and x["type"] in TX_TYPES + ("polcap", "diode", "zener"):
        # same names but swapped positions (e.g. C/E or anode/cathode swapped)
        yp = {p["name"]: p for p in y["pins"]}
        size = max(x["bbox_norm"][2] - x["bbox_norm"][0], x["bbox_norm"][3] - x["bbox_norm"][1], 0.01)
        for p in x["pins"]:
            q = yp.get(p["name"])
            if q and math.hypot(p["x_norm"] - q["x_norm"], p["y_norm"] - q["y_norm"]) > 0.45 * size:
                why.append(f"pin {p['name']} position")
                break
    return why


# ---------------------------------------------------------------------------
# Tile labeling
# ---------------------------------------------------------------------------

def _tile_png(tile: Dict[str, Any]) -> bytes:
    return (REPO / tile["repo_image_path"]).read_bytes()


def zoom_crop(img, box: Sequence[float], min_px: int = 110, target: int = 640) -> Tuple[bytes, Tuple[int, int, int, int]]:
    import cv2

    h, w = img.shape[:2]
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    bw, bh = x1 - x0, y1 - y0
    side = max(min_px, 1.8 * max(bw, bh))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    X0, Y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    X1, Y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = img[Y0:Y1, X0:X1]
    z = target / max(crop.shape[:2])
    if z > 1:
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    ok, enc = cv2.imencode(".png", crop)
    return enc.tobytes(), (X0, Y0, X1, Y1)


def needs_zoom(c: Dict[str, Any]) -> bool:
    if not c.get("pins"):
        return True
    if c["type"] in TX_TYPES + ("polcap", "opamp", "ic", "diode", "zener", "crystal", "varres", "varcap"):
        return True
    return c["confidence"] != "high" or c["agreed_by"] in ("A", "B", "adjudicated")


def zoom_verify(tile: Dict[str, Any], img, c: Dict[str, Any], k: int, raw: Path, force: bool) -> None:
    h, w = img.shape[:2]
    png, (X0, Y0, X1, Y1) = zoom_crop(img, c["bbox_norm"])
    cw, ch = X1 - X0, Y1 - Y0
    if cw < 8 or ch < 8:
        return

    def to_crop(x: float, y: float) -> Tuple[float, float]:
        return (x * w - X0) / cw, (y * h - Y0) / ch

    def from_crop(gx: float, gy: float) -> Tuple[float, float]:
        return clamp01((gx * cw + X0) / w), clamp01((gy * ch + Y0) / h)

    b = c["bbox_norm"]
    p0, p1 = to_crop(b[0], b[1]), to_crop(b[2], b[3])
    hint = [round(clamp01(p0[1]) * 1000), round(clamp01(p0[0]) * 1000), round(clamp01(p1[1]) * 1000), round(clamp01(p1[0]) * 1000)]
    model = tile.get("model_name", "vintage")
    prompt = ZOOM_PROMPT.format(model=model, hint=hint, prior_type=c["type"], pin_table=PIN_TABLE)
    thinking = "high" if c["type"] in ("ic", "opamp") else "medium"
    z1 = cached(raw / f"zoom_{k}_{_h(prompt)}.json", ZoomRead, lambda: _ask(prompt, png, ZoomRead, thinking=thinking), force,
               legacy=raw / f"zoom_{k}.json")
    if z1.type != "not_a_component" and not z1.pins:
        _stat("zoom_empty_pins_retry")
        z1 = cached(raw / f"zoom_{k}_{_h(prompt)}_r1.json", ZoomRead, lambda: _ask(prompt, png, ZoomRead, thinking="medium" if thinking == "high" else "low"), force)
    if c["type"] == "opamp" and z1.type == "ic":
        z1.type = "opamp"  # triangle convention: triangular IC bodies are opamp
    reads = [z1]
    c["verify"] = {"zoom_reads": [{"type": z1.type, "obs": z1.observation[:160]}]}
    if z1.type != c["type"]:
        # second, independent zoom read at a slightly larger context
        png2, (X0b, Y0b, X1b, Y1b) = zoom_crop(img, c["bbox_norm"], min_px=150, target=768)
        cw2, ch2 = X1b - X0b, Y1b - Y0b
        p0b = ((b[0] * w - X0b) / cw2, (b[1] * h - Y0b) / ch2)
        p1b = ((b[2] * w - X0b) / cw2, (b[3] * h - Y0b) / ch2)
        hint2 = [round(clamp01(p0b[1]) * 1000), round(clamp01(p0b[0]) * 1000), round(clamp01(p1b[1]) * 1000), round(clamp01(p1b[0]) * 1000)]
        prompt2 = ZOOM_PROMPT.format(model=model, hint=hint2, prior_type="unknown", pin_table=PIN_TABLE)
        z2 = cached(raw / f"zoom_{k}_b_{_h(prompt2)}.json", ZoomRead, lambda: _ask(prompt2, png2, ZoomRead, thinking="high"), force,
                    legacy=raw / f"zoom_{k}_b.json")
        if c["type"] == "opamp" and z2.type == "ic":
            z2.type = "opamp"
        c["verify"]["zoom_reads"].append({"type": z2.type, "obs": z2.observation[:160]})
        if z2.type == z1.type:
            if z1.type == "not_a_component":
                c["verify"]["result"] = "zoom_rejected"
                c["_drop"] = True
                return
            c["verify"]["result"] = f"corrected_by_zoom {c['type']}->{z1.type}"
            c["type"] = z1.type
            c["confidence"] = "medium"
        elif z2.type == c["type"]:
            c["verify"]["result"] = "confirmed_by_second_zoom"
            reads = [z2]
            cw, ch, X0, Y0 = cw2, ch2, X0b, Y0b
        else:
            c["verify"]["result"] = "zoom_disagree_kept"
            c["confidence"] = "low"
            return
    else:
        c["verify"]["result"] = "zoom_confirmed"
    z = reads[0]
    if z.type != c["type"]:
        return
    # adopt the higher-resolution geometry when it is consistent with the tile read
    zb = box_from_g(z.box_2d)
    if zb:
        nb0 = from_crop(zb[0], zb[1])
        nb1 = from_crop(zb[2], zb[3])
        nb = [round(nb0[0], 4), round(nb0[1], 4), round(nb1[0], 4), round(nb1[1], 4)]
        if iou(nb, c["bbox_norm"]) >= 0.3:
            c["bbox_norm"] = nb
    zp = []
    for p in z.pins:
        pt = pt_from_g(p.yx)
        if pt is not None:
            x, y = from_crop(*pt)
            role = p.role if p.role in ROLE_NAMES else None
            zp.append({"name": str(p.name).strip(), "x_norm": round(x, 4), "y_norm": round(y, 4), **({"role": role} if role else {})})
    if zp and pin_set_ok(c["type"], zp) and (c["type"] not in ("ic", "opamp") or len(zp) >= len(c["pins"])):
        if c["type"] in TX_TYPES:
            old = {p["name"]: p for p in c["pins"]}
            size = max(c["bbox_norm"][2] - c["bbox_norm"][0], c["bbox_norm"][3] - c["bbox_norm"][1], 0.01)
            moved = [p["name"] for p in zp if p["name"] in old and math.hypot(p["x_norm"] - old[p["name"]]["x_norm"], p["y_norm"] - old[p["name"]]["y_norm"]) > 0.45 * size]
            if moved:
                c["verify"]["pins_reassigned"] = moved
        c["pins"] = zp
    for k2 in ("refdes", "value", "part_number"):
        zv = getattr(z, k2)
        if zv and not c.get(k2):
            c[k2] = zv.strip()
    if c["type"] == "polcap" and z.plus_mark_yx:
        pm = pt_from_g(z.plus_mark_yx)
        if pm:
            x, y = from_crop(*pm)
            c["plus_mark"] = {"x_norm": round(x, 4), "y_norm": round(y, 4)}


ROLE_NAMES = ("in_pos", "in_neg", "out")


def dedupe_pins(pins: List[Dict[str, Any]], tol: float = 0.01) -> List[Dict[str, Any]]:
    """Merge pins at (nearly) the same point: keep the printed number, carry over a functional role name."""
    out: List[Dict[str, Any]] = []
    for p in pins:
        q = next((o for o in out if math.hypot(o["x_norm"] - p["x_norm"], o["y_norm"] - p["y_norm"]) < tol), None)
        if q is None:
            out.append(dict(p))
            continue
        pn, qn = p["name"], q["name"]
        role = q.get("role") or p.get("role") or (qn if qn in ROLE_NAMES else None) or (pn if pn in ROLE_NAMES else None)
        if pn.isdigit() and not qn.isdigit():
            q["name"] = pn
        if role and q["name"] != role:
            q["role"] = role
    return out


def pin_partition(nets: List[List[str]]) -> set:
    pairs = set()
    for m in nets:
        s = sorted(set(m))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                pairs.add((s[i], s[j]))
    return pairs


def map_nets(nets: List[GNet], src_comps: Dict[str, Dict[str, Any]], id_map: Dict[str, str], finals: Dict[str, Dict[str, Any]]) -> List[List[str]]:
    """Map a pass's nets ('E3.p1' local refs) to final component ids/pin names by pin position."""
    out = []
    for n in nets:
        mem = []
        for ref in n.members:
            if "." not in ref:
                continue
            lid, pname = ref.split(".", 1)
            fid = id_map.get(lid)
            if not fid or fid not in finals:
                continue
            fc = finals[fid]
            if not fc["pins"]:
                continue
            sc = src_comps.get(lid)
            sp = next((p for p in (sc or {}).get("pins", []) if p["name"] == pname), None)
            if sp is None:
                fp = next((p for p in fc["pins"] if p["name"] == pname), None)
            else:
                fp = min(fc["pins"], key=lambda p: (p["x_norm"] - sp["x_norm"]) ** 2 + (p["y_norm"] - sp["y_norm"]) ** 2)
            if fp is None:
                continue
            mem.append(f"{fid}.{fp['name']}")
        mem = sorted(set(mem))
        if len({m.split('.')[0] for m in mem}) >= 2 or len(mem) >= 2:
            out.append(mem)
    return merge_overlapping(out)


def merge_overlapping(nets: List[List[str]]) -> List[List[str]]:
    sets: List[set] = []
    for n in nets:
        s = set(n)
        merged = [x for x in sets if x & s]
        for x in merged:
            s |= x
            sets.remove(x)
        sets.append(s)
    return [sorted(s) for s in sets if len(s) >= 2]


def _comp_pass_bad(r: CompLabels, tile: Dict[str, Any], n_texts: int) -> Optional[str]:
    """Detect collapsed / truncated / empty-pin component passes so we retry at medium/low thinking."""
    cs = r.components
    n_c = len(cs)
    n_ep = sum(1 for c in cs if not c.pins)
    if n_c >= 3 and n_ep > 0.2 * n_c:
        return f"empty_pins({n_ep}/{n_c})"
    if n_c >= 1 and n_ep == n_c and not all(c.is_partial_on_border for c in cs):
        return f"all_empty_pins({n_c})"
    cc = int(tile.get("comp_count") or 0)
    if cc >= 6 and n_c < 0.5 * cc:
        return f"low_comp({n_c}<0.5*{cc})"
    if n_c < 4 and n_texts >= 15 and not any(c.type in ("ic", "opamp") for c in cs):
        return f"low_comp_vs_text({n_c},t={n_texts})"
    if n_c >= 6 and len(r.nets) == 0:
        return f"zero_nets({n_c})"
    if any("plus_mark_yx" in (c.value or "") or "box_2d" in (c.value or "") for c in cs):
        return "schema_leak"
    return None


def label_tile(tile: Dict[str, Any], force: bool = False, rebuild: bool = False) -> Dict[str, Any]:
    import cv2

    tid = tile["tile_id"]
    final_p = OUT / "labels" / f"{tid}.json"
    if final_p.exists() and not force and not rebuild:
        return {"tile_id": tid, "cached": True}
    raw = OUT / "raw" / tid
    raw.mkdir(parents=True, exist_ok=True)
    png = _tile_png(tile)
    img = cv2.imread(str(REPO / tile["repo_image_path"]))
    h, w = img.shape[:2]
    aspect = w / h
    model = tile.get("model_name", "vintage")
    t0 = time.time()

    cp = COMP_PROMPT.format(w=w, h=h, model=model, pin_table=PIN_TABLE)
    tp = TEXT_PROMPT.format(w=w, h=h, model=model)
    jobs = {
        "comp_a": (cp, CompLabels, "high"), "comp_b": (cp, CompLabels, "medium"),
        "text_a": (tp, TextLabels, "medium"), "text_b": (tp, TextLabels, "medium"),
    }
    res: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(cached, raw / f"{k}.json", sch, (lambda p=p, sch=sch, th=th: _ask(p, png, sch, thinking=th)), force): k
                for k, (p, sch, th) in jobs.items()}
        for f in as_completed(futs):
            res[futs[f]] = f.result()
    n_texts = max(len(res["text_a"].texts), len(res["text_b"].texts))
    # Validate each component pass individually (catches simultaneous A+B collapse and empty-pins collapse).
    for k in ("comp_a", "comp_b"):
        for attempt, retry_th in enumerate(("medium", "medium", "low"), start=1):
            reason = _comp_pass_bad(res[k], tile, n_texts)
            if reason is None:
                break
            _stat("collapse_pass_retry")
            res[k] = cached(raw / f"{k}_fix{attempt}.json", CompLabels, lambda retry_th=retry_th: _ask(cp, png, CompLabels, thinking=retry_th), force)
    # A relatively truncated pass (e.g. 2 parts vs 39) is re-asked at medium thinking instead of being adjudicated.
    for pair, cnt in ((("comp_a", "comp_b"), lambda r: len(r.components)), (("text_a", "text_b"), lambda r: len(r.texts))):
        for attempt in range(2):
            na_, nb_ = cnt(res[pair[0]]), cnt(res[pair[1]])
            if max(na_, nb_) < 5 or min(na_, nb_) >= 0.6 * max(na_, nb_):
                break
            small = pair[0] if na_ < nb_ else pair[1]
            p, sch, _ = jobs[small]
            _stat("degenerate_pass_retry")
            res[small] = cached(raw / f"{small}_r{attempt + 1}.json", sch, lambda p=p, sch=sch: _ask(p, png, sch, thinking="medium"), force)
    A: CompLabels = res["comp_a"]
    B: CompLabels = res["comp_b"]

    ca = [x for x in (comp_from_g(c, "A") for c in A.components) if x]
    cb = [x for x in (comp_from_g(c, "B") for c in B.components) if x]
    pairs, ua, ub = match_items(ca, cb, aspect)
    finals: List[Dict[str, Any]] = []
    disputed: List[Dict[str, Any]] = []  # {did, a, b, why}
    for i, j in pairs:
        why = disagreement(ca[i], cb[j])
        if why:
            disputed.append({"a": ca[i], "b": cb[j], "why": why})
        else:
            m = avg_comp(ca[i], cb[j])
            m["agreed_by"] = "both"
            m["confidence"] = "high" if ca[i]["confidence"] == cb[j]["confidence"] == "high" else "medium"
            m["_src_ids"] = {"A": ca[i]["src_id"], "B": cb[j]["src_id"]}
            finals.append(m)
    for i in ua:
        disputed.append({"a": ca[i], "b": None, "why": ["only A"]})
    for j in ub:
        disputed.append({"a": None, "b": cb[j], "why": ["only B"]})

    adj_used = False
    if disputed:
        adj_used = True
        for k, d in enumerate(disputed):
            d["did"] = f"D{k + 1}"
        agreed_g = [comp_to_g(c, f"F{k + 1}") for k, c in enumerate(finals)]
        disp_g = []
        for d in disputed:
            e: Dict[str, Any] = {"item_id": d["did"], "why": d["why"]}
            if d["a"]:
                e["A"] = comp_to_g(d["a"], "A")
            if d["b"]:
                e["B"] = comp_to_g(d["b"], "B")
            disp_g.append(e)
        # chunks of <= 20 disputed items; a reply that skips items is re-asked once
        decisions: List[AdjItem] = []
        CH = 20
        for c0 in range(0, len(disp_g), CH):
            chunk = disp_g[c0:c0 + CH]
            ids = {e["item_id"] for e in chunk}
            prompt = ADJ_PROMPT.format(w=w, h=h, model=model, pin_table=PIN_TABLE,
                                       agreed=json.dumps(agreed_g, separators=(",", ":")),
                                       disputed=json.dumps(chunk, separators=(",", ":")))
            got: List[AdjItem] = []
            for attempt, adj_th in enumerate(("high", "medium")):
                adj: AdjLabels = cached(raw / f"adj_comp_{_h(prompt)}{'_r' + str(attempt) if attempt else ''}.json", AdjLabels,
                                        lambda prompt=prompt, adj_th=adj_th: _ask(prompt, png, AdjLabels, thinking=adj_th), force)
                got = adj.decisions
                kept = [x.component for x in got if x.keep and x.component]
                bad_pins = len(kept) >= 2 and sum(not c.pins for c in kept) > 0.3 * len(kept)
                if len(ids & {x.item_id for x in got}) >= 0.8 * len(ids) and not bad_pins:
                    break
                _stat("adj_incomplete_retry")
            decisions += got
        dec = {x.item_id: x for x in decisions}
        for d in disputed:
            x = dec.get(d["did"])
            if x is None:
                # no decision: keep (low confidence) - both passes saw it, or a single pass with a high-confidence read
                src = d["a"] or d["b"]
                m = avg_comp(d["a"], d["b"]) if (d["a"] and d["b"]) else dict(src)
                m["agreed_by"] = "both_unresolved" if (d["a"] and d["b"]) else ("A" if d["a"] else "B") + "_unadjudicated"
                m["confidence"] = "low"
                m["_src_ids"] = {k2: d[k2.lower()]["src_id"] for k2 in ("A", "B") if d[k2.lower()]}
                finals.append(m)
                continue
            if not x.keep or x.component is None:
                continue
            m = comp_from_g(x.component, "adj")
            if m is None:
                continue
            m["agreed_by"] = "adjudicated" if (d["a"] and d["b"]) else ("A" if d["a"] else "B")
            m["adjudication"] = {"why": d["why"]}
            m["_src_ids"] = {k2: d[k2.lower()]["src_id"] for k2 in ("A", "B") if d[k2.lower()]}
            if m["agreed_by"] in ("A", "B") and m["confidence"] == "high":
                m["confidence"] = "medium"
            finals.append(m)
        for x in decisions:
            if x.item_id.upper().startswith("NEW") and x.keep and x.component:
                m = comp_from_g(x.component, "adj")
                if m:
                    m["agreed_by"] = "adjudicator_added"
                    m["confidence"] = "low" if m["confidence"] == "low" else "medium"
                    m["_src_ids"] = {}
                    finals.append(m)
        # remove adjudicator-created duplicates of agreed parts
        dedup: List[Dict[str, Any]] = []
        for c in finals:
            if any(iou(c["bbox_norm"], o["bbox_norm"]) > 0.6 and fam(c["type"]) == fam(o["type"]) for o in dedup):
                continue
            dedup.append(c)
        finals = dedup

    # zoomed verification
    for k, c in enumerate(finals):
        c.setdefault("verify", None)
    zoom_list = [(k, c) for k, c in enumerate(finals) if needs_zoom(c) and (not c.get("pins") or not (c["is_partial_on_border"] and c["type"] not in TX_TYPES))]
    if zoom_list:
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(lambda kc: zoom_verify(tile, img, kc[1], _zoom_key(kc[1]), raw, force), zoom_list))
    finals = [c for c in finals if not c.get("_drop")]
    for c in finals:
        c["pins"] = dedupe_pins(c["pins"])

    # stable final ids (reading order)
    finals.sort(key=lambda c: (round(center(c["bbox_norm"])[1] * 20), center(c["bbox_norm"])[0]))
    by_id: Dict[str, Dict[str, Any]] = {}
    map_a: Dict[str, str] = {}
    map_b: Dict[str, str] = {}
    for k, c in enumerate(finals):
        c["id"] = f"E{k + 1}"
        by_id[c["id"]] = c
        s = c.pop("_src_ids", {}) or {}
        if "A" in s:
            map_a[s["A"]] = c["id"]
        if "B" in s:
            map_b[s["B"]] = c["id"]
    # map pass items that were adjudicated away/new by geometry (best IoU same family)
    for src, comps_src, mp in (("A", ca, map_a), ("B", cb, map_b)):
        for x in comps_src:
            if x["src_id"] in mp:
                continue
            best = max(finals, key=lambda c: iou(c["bbox_norm"], x["bbox_norm"]), default=None)
            if best is not None and iou(best["bbox_norm"], x["bbox_norm"]) > 0.4:
                mp[x["src_id"]] = best["id"]

    # nets
    na = map_nets(A.nets, {x["src_id"]: x for x in ca}, map_a, by_id)
    nb = map_nets(B.nets, {x["src_id"]: x for x in cb}, map_b, by_id)
    pa, pb = pin_partition(na), pin_partition(nb)
    added_new = len(finals) > max(len(ca), len(cb)) + 1 or any(c.get("agreed_by") == "adjudicator_added" for c in finals)
    net_agree = (pa == pb) and not (len(pa) == 0 and len(finals) >= 3) and not added_new
    jacc = len(pa & pb) / max(1, len(pa | pb))
    if net_agree:
        nets, net_src = na, "both"
    else:
        comps_g = [comp_to_g(c, c["id"]) for c in finals]
        prompt = NET_ADJ_PROMPT.format(w=w, h=h, model=model, comps=json.dumps(comps_g, separators=(",", ":")),
                                       a=json.dumps(na, separators=(",", ":")), b=json.dumps(nb, separators=(",", ":")))
        valid = {f"{c['id']}.{p['name']}" for c in finals for p in c["pins"]}
        nets = []
        for attempt, net_th in enumerate(("high", "medium")):
            no: NetsOut = cached(raw / f"adj_nets_{_h(prompt)}{'_r' + str(attempt) if attempt else ''}.json", NetsOut,
                                 lambda net_th=net_th: _ask(prompt, png, NetsOut, thinking=net_th), force)
            nets = merge_overlapping([sorted({m for m in n.members if m in valid}) for n in no.nets])
            if nets or len(finals) < 4:
                break
            _stat("adj_nets_empty_retry")
        net_src = "adjudicated"
    nets_out = [{"net_id": f"N{k + 1}", "members": n} for k, n in enumerate(nets)]

    # texts
    ta = [_text_from_g(t, "A") for t in res["text_a"].texts]
    tb = [_text_from_g(t, "B") for t in res["text_b"].texts]
    ta, tb = [t for t in ta if t], [t for t in tb if t]
    tpairs, tua, tub = match_items(ta, tb, aspect, same_family_only=False)
    texts: List[Dict[str, Any]] = []
    tdisp: List[Dict[str, Any]] = []
    for i, j in tpairs:
        x, y = ta[i], tb[j]
        if norm_txt(x["text"]) == norm_txt(y["text"]):
            t = dict(x)
            t["bbox_norm"] = [round(0.5 * (p + q), 4) for p, q in zip(x["bbox_norm"], y["bbox_norm"])]
            t["agreed_by"] = "both"
            t["confidence"] = "high" if x["orientation"] == y["orientation"] else "medium"
            if x["category"] != y["category"]:
                t["category_alt"] = y["category"]
            texts.append(t)
        else:
            tdisp.append({"a": x, "b": y})
    for i in tua:
        tdisp.append({"a": ta[i], "b": None})
    for j in tub:
        tdisp.append({"a": None, "b": tb[j]})
    if tdisp:
        items = []
        for k, d in enumerate(tdisp):
            d["tid"] = f"T{k + 1}"
            e: Dict[str, Any] = {"item_id": d["tid"]}
            for s in ("a", "b"):
                if d[s]:
                    e[s.upper()] = {"text": d[s]["text"], "box_2d": to_g_box(d[s]["bbox_norm"]), "orientation": d[s]["orientation"], "category": d[s]["category"]}
            items.append(e)
        decisions_t: List[AdjText] = []
        CHT = 40
        for c0 in range(0, len(items), CHT):
            chunk = items[c0:c0 + CHT]
            ids = {e["item_id"] for e in chunk}
            prompt = TEXT_ADJ_PROMPT.format(w=w, h=h, model=model, items=json.dumps(chunk, ensure_ascii=False, separators=(",", ":")))
            got_t: List[AdjText] = []
            for attempt in range(2):
                tadj: AdjTexts = cached(raw / f"adj_text_{_h(prompt)}{'_r' + str(attempt) if attempt else ''}.json", AdjTexts,
                                        lambda prompt=prompt: _ask(prompt, png, AdjTexts, thinking="medium"), force)
                got_t = tadj.decisions
                if len(ids & {x.item_id for x in got_t}) >= 0.8 * len(ids):
                    break
                _stat("adj_text_incomplete_retry")
            decisions_t += got_t
        dec = {x.item_id: x for x in decisions_t}
        for d in tdisp:
            x = dec.get(d["tid"])
            if x is None:
                src = d["a"] or d["b"]
                t = dict(src)
                t["agreed_by"] = ("A" if d["a"] else "B") + "_unadjudicated"
                t["confidence"] = "low"
                if d["a"] and d["b"]:
                    t["readings"] = [d["a"]["text"], d["b"]["text"]]
                texts.append(t)
                continue
            if not x.keep or x.text is None:
                continue
            t = _text_from_g(x.text, "adj")
            if not t:
                continue
            both = d["a"] is not None and d["b"] is not None
            t["agreed_by"] = "adjudicated" if both else ("A" if d["a"] else "B")
            agree_one = any(d[s] and norm_txt(d[s]["text"]) == norm_txt(t["text"]) for s in ("a", "b"))
            t["confidence"] = "medium" if agree_one else "low"
            if both:
                t["readings"] = [d["a"]["text"], d["b"]["text"]]
            texts.append(t)
    dedup_t: List[Dict[str, Any]] = []
    for t in texts:
        if any(iou(t["bbox_norm"], o["bbox_norm"]) > 0.6 and norm_txt(t["text"]) == norm_txt(o["text"]) for o in dedup_t):
            continue
        dedup_t.append(t)
    texts = sorted(dedup_t, key=lambda t: (round(center(t["bbox_norm"])[1] * 30), center(t["bbox_norm"])[0]))
    for k, t in enumerate(texts):
        t["id"] = f"T{k + 1}"
        t.pop("src", None)
    link_texts(texts, finals, aspect)

    # junctions / crossings: keep A∪B with dedup; confidence by agreement
    junctions = merge_points(A.junction_dots_yx, B.junction_dots_yx, aspect)
    crossings = merge_points(A.crossings_yx, B.crossings_yx, aspect)

    comps_out = []
    for c in finals:
        o = {k: c.get(k) for k in ("id", "type", "bbox_norm", "pins", "refdes", "value", "part_number", "label",
                                   "is_partial_on_border", "plus_mark", "confidence", "agreed_by", "verify")}
        if c.get("adjudication"):
            o["adjudication"] = c["adjudication"]
        comps_out.append(o)

    label = {
        "label_version": LABEL_VERSION, "tile_id": tid, "image_path": tile["repo_image_path"],
        "image_w": w, "image_h": h, "brand": tile["brand"], "schematic_id": tile["schematic_id"],
        "model_name": model, "components": comps_out, "texts": texts,
        "junctions": junctions, "crossings": crossings, "nets": nets_out,
        "audit": {
            "n_comp_a": len(ca), "n_comp_b": len(cb), "n_comp_agreed": sum(1 for c in finals if c["agreed_by"] == "both"),
            "n_comp_disputed": len(disputed), "comp_adjudicated": adj_used,
            "n_zoom": len(zoom_list),
            "zoom_corrected": sum(1 for c in finals if (c.get("verify") or {}).get("result", "").startswith("corrected")),
            "zoom_rejected": sum(1 for c in zoom_list if c[1].get("_drop")),
            "n_text_a": len(ta), "n_text_b": len(tb), "n_text_agreed": sum(1 for t in texts if t["agreed_by"] == "both"),
            "n_text_disputed": len(tdisp), "net_source": net_src, "net_pair_jaccard_ab": round(jacc, 3),
            "seconds": round(time.time() - t0, 1),
        },
    }
    final_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(label, indent=1, ensure_ascii=False))
    tmp.replace(final_p)
    return {"tile_id": tid, "cached": False, "n_comp": len(finals), "n_text": len(texts), "n_nets": len(nets_out),
            "disputed": len(disputed), "zoom": len(zoom_list), "net_src": net_src, "sec": label["audit"]["seconds"]}


def _zoom_key(c: Dict[str, Any]) -> str:
    b = c["bbox_norm"]
    return f"{c['type']}_{round(b[0]*1000)}_{round(b[1]*1000)}"


def _text_from_g(t: GText, src: str) -> Optional[Dict[str, Any]]:
    b = box_from_g(t.box_2d)
    s = (t.text or "").strip()
    if b is None or not s:
        return None
    return {"text": s, "bbox_norm": [round(v, 4) for v in b], "orientation": t.orientation, "category": t.category,
            "type": "text", "src": src, "owner_component_id": None}


def merge_points(a: List[List[int]], b: List[List[int]], aspect: float, tol: float = 0.015) -> List[Dict[str, Any]]:
    pa = [p for p in (pt_from_g(x) for x in a) if p]
    pb = [p for p in (pt_from_g(x) for x in b) if p]
    out, used = [], set()
    for p in pa:
        best, bd = None, tol
        for j, q in enumerate(pb):
            if j in used:
                continue
            d = math.hypot((p[0] - q[0]) * aspect, p[1] - q[1])
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            q = pb[best]
            out.append({"x_norm": round(0.5 * (p[0] + q[0]), 4), "y_norm": round(0.5 * (p[1] + q[1]), 4), "agreed_by": "both"})
        else:
            out.append({"x_norm": round(p[0], 4), "y_norm": round(p[1], 4), "agreed_by": "A"})
    for j, q in enumerate(pb):
        if j not in used:
            out.append({"x_norm": round(q[0], 4), "y_norm": round(q[1], 4), "agreed_by": "B"})
    return out


def link_texts(texts: List[Dict[str, Any]], comps: List[Dict[str, Any]], aspect: float) -> None:
    """owner_component_id: the nearest component whose refdes/value/part_number/label equals the text."""
    for t in texts:
        nt = norm_txt(t["text"])
        tx, ty = center(t["bbox_norm"])
        best, bd = None, 1e9
        for c in comps:
            if any(c.get(k) and norm_txt(c[k]) == nt for k in ("refdes", "value", "part_number", "label")):
                cx, cy = center(c["bbox_norm"])
                d = math.hypot((tx - cx) * aspect, ty - cy)
                if d < bd:
                    best, bd = c, d
        if best is not None and bd < 0.35:
            t["owner_component_id"] = best["id"]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def held_out_ids(tiles: List[Dict[str, Any]]) -> Dict[str, str]:
    """tile_id -> reason for every tile that must stay eval-only."""
    out: Dict[str, str] = {}
    for t in tiles:
        if t.get("in_gemini_eval_subset"):
            out[t["tile_id"]] = "gemini_eval_subset"
    if CHECK_MANIFEST.exists():
        for t in json.loads(CHECK_MANIFEST.read_text())["tiles"]:
            out.setdefault(t["tile_id"], "check_set_v1")
    g = json.loads(GOLDEN_MANIFEST.read_text())
    excl = g.get("exclusions", {})
    rects = excl.get("exclusion_rects_by_schematic") or {}
    shas = set((excl.get("excluded_image_sha256s") or {}).keys())
    for t in tiles:
        if t.get("image_sha256") in shas:
            out.setdefault(t["tile_id"], "golden_sha")
        for r in rects.get(t.get("source_schematic"), []):
            x, y, bw, bh = r["pixel_bbox"]
            nx0, ny0, nx1, ny1 = t["native_xyxy"]
            if min(nx1, x + bw) > max(nx0, x) and min(ny1, y + bh) > max(ny0, y):
                out.setdefault(t["tile_id"], f"overlaps_golden:{r['tile_id']}")
                break
    return out


# ---------------------------------------------------------------------------
# Exporters
# ---------------------------------------------------------------------------

def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def to_oracle(label: Dict[str, Any]) -> Dict[str, Any]:
    els = []
    for c in label["components"]:
        b = c["bbox_norm"]
        els.append({
            "id": c["id"], "type": c["type"], "refdes": c.get("refdes"), "value": c.get("value"),
            "part_number": c.get("part_number"), "cx_norm": round(0.5 * (b[0] + b[2]), 4), "cy_norm": round(0.5 * (b[1] + b[3]), 4),
            "bbox_norm": b, "is_partial_on_border": bool(c.get("is_partial_on_border")),
            "winding_count": None, "confidence": c.get("confidence"),
        })
    conns = []
    for n in label["nets"]:
        mem = sorted({m.split(".")[0] for m in n["members"]})
        if len(mem) >= 2:
            conns.append({"net_id": n["net_id"], "members": mem, "pin_details": n["members"]})
    return {"tile_summary": f"tiles_1000 Gemini audited label v{LABEL_VERSION}", "elements": els, "connections": conns}


def yolo_lines(label: Dict[str, Any]) -> List[str]:
    W, H = label["image_w"], label["image_h"]
    lines: List[str] = []

    def emit(cls: str, box: Sequence[float], kpts: List[Optional[Tuple[float, float]]]) -> None:
        x0, y0, x1, y1 = [clamp01(v) for v in box]
        if x1 - x0 <= 0.002 or y1 - y0 <= 0.002:
            return
        vals = [CLASS_TO_ID[cls], 0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0]
        ks = list(kpts) + [None] * (NUM_KEYPOINTS - len(kpts))
        for k in ks[:NUM_KEYPOINTS]:
            if k is None:
                vals += [0.0, 0.0, 0]
            else:
                vals += [clamp01(k[0]), clamp01(k[1]), 2]
        lines.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals))

    def sq(x: float, y: float, px: float) -> List[float]:
        return [x - px / W, y - px / H, x + px / W, y + px / H]

    for c in label["components"]:
        t = c["type"]
        if t == "other" or t not in CLASS_TO_ID:
            continue
        pins = {p["name"]: (p["x_norm"], p["y_norm"]) for p in c["pins"]}
        b = list(c["bbox_norm"])
        if t == "ic":
            # schema keypoints p0..p3 for ic = inset corners (as dataset_v7); pins exported as ic_pin
            x0, y0, x1, y1 = b
            bw = x1 - x0
            kp = [(x0 + 0.12 * bw, y0), (x1 - 0.12 * bw, y0), (x1 - 0.12 * bw, y1), (x0 + 0.12 * bw, y1)]
        elif t == "opamp":
            roles = {(p.get("role") or p["name"]): (p["x_norm"], p["y_norm"]) for p in c["pins"]}
            kp = [roles.get(n) for n in CLASS_PIN_NAMES["opamp"]]
        else:
            kp = [pins.get(n) for n in CLASS_PIN_NAMES.get(t, ())]
        # bbox must contain its keypoints
        for k in kp:
            if k:
                b = [min(b[0], k[0]), min(b[1], k[1]), max(b[2], k[0]), max(b[3], k[1])]
        emit(t, b, kp)
        if t in ("ic", "opamp"):
            cx, cy = center(c["bbox_norm"])
            for p in c["pins"]:
                px, py = p["x_norm"], p["y_norm"]
                dx, dy = (px - cx) * W, (py - cy) * H
                dn = max(1.0, math.hypot(dx, dy))
                ex, ey = px + 12.0 * dx / dn / W, py + 12.0 * dy / dn / H
                half = 14.0
                emit("ic_pin", [min(px, ex) - half / W, min(py, ey) - half / H, max(px, ex) + half / W, max(py, ey) + half / H], [(px, py), (ex, ey)])
        if t == "polcap" and c.get("plus_mark"):
            pm = c["plus_mark"]
            emit("cap_plus", sq(pm["x_norm"], pm["y_norm"], 7), [(pm["x_norm"], pm["y_norm"])])
    for j in label["junctions"]:
        emit("junction", sq(j["x_norm"], j["y_norm"], 7), [(j["x_norm"], j["y_norm"])])
    for j in label["crossings"]:
        emit("crossing", sq(j["x_norm"], j["y_norm"], 9), [(j["x_norm"], j["y_norm"])])
    return lines


def export_all(tiles: List[Dict[str, Any]], render: bool = True) -> Dict[str, Any]:
    import cv2

    held = held_out_ids(json.loads(TILES_MANIFEST.read_text())["tiles"])
    entries, missing = [], []
    ocr_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    (OUT / "oracle").mkdir(parents=True, exist_ok=True)
    for t in tiles:
        tid = t["tile_id"]
        lp = OUT / "labels" / f"{tid}.json"
        if not lp.exists():
            missing.append(tid)
            continue
        try:
            label = json.loads(lp.read_text())
        except Exception:  # being written by a concurrent labeling run
            missing.append(tid)
            continue
        split = "eval" if tid in held else t["split"]
        if label.get("split") != split:
            label["split"] = split
            label["held_out_reason"] = held.get(tid)
            lp.write_text(json.dumps(label, indent=1, ensure_ascii=False))
        op = OUT / "oracle" / f"{tid}.json"
        op.write_text(json.dumps(to_oracle(label), indent=1, ensure_ascii=False))
        img_p = REPO / t["repo_image_path"]
        # YOLO
        yd = OUT / "yolo" / split
        (yd / "labels").mkdir(parents=True, exist_ok=True)
        (yd / "images").mkdir(parents=True, exist_ok=True)
        (yd / "labels" / f"{tid}.txt").write_text("\n".join(yolo_lines(label)) + "\n")
        link = yd / "images" / f"{tid}.png"
        if not link.exists():
            os.symlink(os.path.relpath(img_p, link.parent), link)
        # OCR crops
        img = cv2.imread(str(img_p))
        H, W = img.shape[:2]
        od = OUT / "ocr" / "crops" / split
        od.mkdir(parents=True, exist_ok=True)
        for x in label["texts"]:
            b = x["bbox_norm"]
            pad = 2
            X0, Y0 = max(0, int(b[0] * W) - pad), max(0, int(b[1] * H) - pad)
            X1, Y1 = min(W, int(math.ceil(b[2] * W)) + pad), min(H, int(math.ceil(b[3] * H)) + pad)
            if X1 - X0 < 3 or Y1 - Y0 < 3:
                continue
            crop = img[Y0:Y1, X0:X1]
            if x["orientation"] == "V-up":
                crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
            elif x["orientation"] == "V-down":
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            cpath = od / f"{tid}__{x['id']}.png"
            cv2.imwrite(str(cpath), crop)
            ocr_rows[split].append({"image": str(cpath.relative_to(REPO)), "text": x["text"], "category": x["category"],
                                    "orientation": x["orientation"], "confidence": x.get("confidence"), "agreed_by": x.get("agreed_by"),
                                    "tile_id": tid, "rotated_to_horizontal": x["orientation"] != "H",
                                    "src_xyxy_px": [X0, Y0, X1, Y1]})
        entries.append({
            "tile_id": tid, "brand": t["brand"], "schematic_id": t["schematic_id"], "split": split,
            "held_out_reason": held.get(tid), "source_schematic": t.get("source_schematic"),
            "native_xyxy": t.get("native_xyxy"), "hard_negative": False, "has_connection_gt": True,
            "annotation_format": "oracle_hires", "image_path": t["repo_image_path"],
            "label_path": str(lp.relative_to(REPO)), "annotation_path": str(op.relative_to(REPO)),
            "image_size": [label["image_w"], label["image_h"]], "image_sha256": _sha(img_p),
            "annotation_sha256": _sha(op), "in_gemini_eval_subset": bool(t.get("in_gemini_eval_subset")),
            "n_components": len(label["components"]), "n_texts": len(label["texts"]), "n_nets": len(label["nets"]),
            "tags": [t["brand"], "circuit", "connection_gt", "gemini_audited_v1"],
        })
    (OUT / "ocr").mkdir(parents=True, exist_ok=True)
    for s, rows in ocr_rows.items():
        with open(OUT / "ocr" / f"{s}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    names = json.loads(json.dumps(CLASS_TO_ID))
    yaml = [f"path: {OUT / 'yolo'}", "train: train/images", "val: val/images", "test: eval/images", "",
            f"nc: {len(names)}", f"kpt_shape: [{NUM_KEYPOINTS}, 3]", "flip_idx: [0, 1, 2, 3]", "", "names:"]
    yaml += [f"  {i}: {n}" for n, i in sorted(names.items(), key=lambda kv: kv[1])]
    (OUT / "yolo" / "data.yaml").write_text("\n".join(yaml) + "\n")
    split_counts = Counter(e["split"] for e in entries)
    man = {
        "version": LABEL_VERSION, "frozen": False, "dataset": "tiles_1000_gt",
        "description": "Gemini-audited labels for training/tiles_1000 (2 passes + adjudication + zoom verification). split='eval' tiles (gemini eval subset, check_set_v1, tiles overlapping the frozen golden set) are HELD-OUT: never train on them.",
        "label_format": "see tools/label_tiles_1000.py docstring", "model": MODEL,
        "summary": {"total_tiles": len(entries), "circuit_tiles": len(entries), "hard_negative_tiles": 0,
                    "connection_gt_tiles": len(entries), "splits": dict(split_counts), "missing": len(missing),
                    "ocr_crops": {s: len(r) for s, r in ocr_rows.items()}},
        "missing_tile_ids": missing,
        "tiles": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    if render:
        render_overlays([e["tile_id"] for e in entries])
    return man["summary"]


def render_overlays(tile_ids: List[str]) -> None:
    import cv2

    od = OUT / "overlays"
    od.mkdir(parents=True, exist_ok=True)
    col_c = {"both": (0, 160, 0), "adjudicated": (0, 140, 255), "A": (200, 0, 200), "B": (200, 0, 200),
             "adjudicator_added": (0, 0, 255), "both_unresolved": (0, 0, 255)}
    for tid in tile_ids:
        label = json.loads((OUT / "labels" / f"{tid}.json").read_text())
        img = cv2.imread(str(REPO / label["image_path"]))
        H, W = img.shape[:2]
        z = 2 if max(H, W) <= 1100 else 1
        img = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        H2, W2 = img.shape[:2]
        txt_layer = img.copy()
        for t in label["texts"]:
            b = t["bbox_norm"]
            cv2.rectangle(txt_layer, (int(b[0] * W2), int(b[1] * H2)), (int(b[2] * W2), int(b[3] * H2)), (255, 160, 0), 1)
            cv2.putText(txt_layer, t["text"] + ("" if t["orientation"] == "H" else f"[{t['orientation']}]"),
                        (int(b[0] * W2), int(b[3] * H2) + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 110, 0), 1)
        img = txt_layer
        for j in label["junctions"]:
            cv2.circle(img, (int(j["x_norm"] * W2), int(j["y_norm"] * H2)), 5, (0, 200, 255), 2)
        for j in label["crossings"]:
            x, y = int(j["x_norm"] * W2), int(j["y_norm"] * H2)
            cv2.drawMarker(img, (x, y), (180, 180, 0), cv2.MARKER_TILTED_CROSS, 10, 1)
        for c in label["components"]:
            b = c["bbox_norm"]
            col = col_c.get(c["agreed_by"], (0, 0, 255))
            if c["confidence"] == "low":
                col = (0, 0, 255)
            p0, p1 = (int(b[0] * W2), int(b[1] * H2)), (int(b[2] * W2), int(b[3] * H2))
            cv2.rectangle(img, p0, p1, col, 2)
            v = (c.get("verify") or {}).get("result", "")
            tag = f"{c['id']}:{c['type']}" + (f" {c['refdes']}" if c.get("refdes") else "") + (f" {c['value']}" if c.get("value") else "") + (" Z" if v.startswith("corrected") else "")
            cv2.putText(img, tag, (p0[0], max(10, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
            for p in c["pins"]:
                x, y = int(p["x_norm"] * W2), int(p["y_norm"] * H2)
                cv2.circle(img, (x, y), 4, (255, 0, 0), -1)
                cv2.putText(img, p["name"], (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 0), 1)
            if c.get("plus_mark"):
                pm = c["plus_mark"]
                cv2.drawMarker(img, (int(pm["x_norm"] * W2), int(pm["y_norm"] * H2)), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        cv2.imwrite(str(od / f"{tid}.png"), img)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def pilot_tiles(tiles: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """Stratified: per brand, IC/opamp, crystal, dense, plain; deterministic; excludes nothing."""
    rnd = random.Random(1234)
    pool = sorted(tiles, key=lambda t: t["tile_id"])
    picks: List[Dict[str, Any]] = []

    def take(pred, k):
        c = [t for t in pool if pred(t) and t not in picks]
        rnd.shuffle(c)
        picks.extend(c[:k])

    for b in ("pioneer", "toshiba", "yamaha"):
        take(lambda t, b=b: t["brand"] == b and t.get("has_ic"), 2)
        take(lambda t, b=b: t["brand"] == b and t.get("has_opamp"), 1)
        take(lambda t, b=b: t["brand"] == b and t.get("is_crystal_candidate"), 1)
        take(lambda t, b=b: t["brand"] == b and t.get("transistor_count", 0) >= 4, 2)
        take(lambda t, b=b: t["brand"] == b, 4)
    return picks[:n]


def label_stats(tile_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Aggregate audit statistics over finished labels."""
    paths = sorted((OUT / "labels").glob("*.json"))
    if tile_ids is not None:
        want = set(tile_ids)
        paths = [p for p in paths if p.stem in want]
    S: Counter = Counter()
    cls: Counter = Counter()
    agreed: Counter = Counter()
    conf: Counter = Counter()
    zres: Counter = Counter()
    tagree: Counter = Counter()
    tcat: Counter = Counter()
    netsrc: Counter = Counter()
    jac = []
    for p in paths:
        L = json.loads(p.read_text())
        S["tiles"] += 1
        for c in L["components"]:
            cls[c["type"]] += 1
            agreed[c["agreed_by"]] += 1
            conf[c["confidence"]] += 1
            r = (c.get("verify") or {}).get("result")
            if r:
                zres[r.split(" ")[0]] += 1
        for t in L["texts"]:
            tagree[t["agreed_by"]] += 1
            tcat[t["category"]] += 1
        S["components"] += len(L["components"])
        S["texts"] += len(L["texts"])
        S["nets"] += len(L["nets"])
        S["junctions"] += len(L["junctions"])
        a = L["audit"]
        netsrc[a["net_source"]] += 1
        jac.append(a["net_pair_jaccard_ab"])
        S["tiles_with_comp_dispute"] += int(a["n_comp_disputed"] > 0)
    n = max(1, S["components"])
    return {
        **S, "comp_agreed_by": dict(agreed), "comp_agree_rate": round(agreed.get("both", 0) / n, 3),
        "comp_confidence": dict(conf), "zoom_results": dict(zres), "class_counts": dict(cls.most_common()),
        "text_agreed_by": dict(tagree), "text_agree_rate": round(tagree.get("both", 0) / max(1, S["texts"]), 3),
        "text_categories": dict(tcat), "net_source": dict(netsrc),
        "net_pair_jaccard_ab_mean": round(sum(jac) / max(1, len(jac)), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="label only a stratified pilot subset of N tiles")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="ignore all caches (new Gemini calls)")
    ap.add_argument("--rebuild", action="store_true", help="re-merge labels from cached responses")
    ap.add_argument("--workers", type=int, default=4, help="tiles in flight")
    ap.add_argument("--api-concurrency", type=int, default=8)
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--no-overlays", action="store_true")
    ap.add_argument("--stats", action="store_true", help="print audit statistics of finished labels and exit")
    args = ap.parse_args()
    if args.stats:
        print(json.dumps(label_stats(), indent=1))
        return 0

    global _API_SEM
    _API_SEM = threading.Semaphore(args.api_concurrency)
    all_tiles = json.loads(TILES_MANIFEST.read_text())["tiles"]
    if args.only:
        tiles = [t for t in all_tiles if t["tile_id"] in set(args.only)]
    elif args.pilot:
        tiles = pilot_tiles(all_tiles, args.pilot)
    else:
        # held-out tiles first so evaluation can start early
        held = held_out_ids(all_tiles)
        tiles = sorted(all_tiles, key=lambda t: (t["tile_id"] not in held, t["split"] != "val", t["tile_id"]))
    if not args.export_only:
        OUT.mkdir(parents=True, exist_ok=True)
        log = open(OUT / "run_log.jsonl", "a")
        done = fails = 0
        t_start = time.time()
        failures: Dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(label_tile, t, args.force, args.rebuild): t["tile_id"] for t in tiles}
            for f in as_completed(futs):
                tid = futs[f]
                try:
                    r = f.result()
                    done += 1
                except Exception as e:
                    fails += 1
                    failures[tid] = f"{type(e).__name__}: {str(e)[:300]}"
                    r = {"tile_id": tid, "error": failures[tid], "trace": traceback.format_exc()[-800:]}
                log.write(json.dumps(r) + "\n")
                log.flush()
                n = done + fails
                el = time.time() - t_start
                eta = el / n * (len(tiles) - n) if n else 0
                prog = {"done": done, "failed": fails, "total": len(tiles), "elapsed_min": round(el / 60, 1),
                        "eta_min": round(eta / 60, 1), "stats": dict(_STATS), "failures": failures}
                (OUT / "progress.json").write_text(json.dumps(prog, indent=1))
                print(f"[{n}/{len(tiles)}] fail={fails} eta={eta/60:.0f}m {json.dumps(r)[:240]}", flush=True)
        print("stats", dict(_STATS), "failures", failures, flush=True)
    summ = export_all(tiles if (args.pilot or args.only) else all_tiles, render=not args.no_overlays)
    print("export", json.dumps(summ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
