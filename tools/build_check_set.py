#!/usr/bin/env python3
"""Build a component-level ground-truth check set for the 20 held-out Gemini-eval tiles.

Labels each tile with Gemini in three passes:
  1. two independent full labelings (elements + nets),
  2. an adjudication pass that sees both labelings plus the current pipeline's detections
     (marked UNVERIFIED) and must confirm every element against the image.

Writes golden-eval compatible annotations (`oracle_hires` format) and a manifest so the
existing `evaluate_pipeline_on_golden_set(manifest_path=...)` can score the pipeline.

Usage:
  ./.venv/bin/python tools/build_check_set.py            # label (cached) + manifest + overlays
  ./.venv/bin/python tools/build_check_set.py --force    # relabel everything
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "training/check_set_v1"
TILES_MANIFEST = REPO / "training/tiles_1000/manifest.json"
MODEL = "gemini-4-neon"
PROJECT = "vofitserov-retroschem-test"

ElementType = Literal[
    "res", "varres", "cap", "varcap", "polcap", "ind", "transformer", "crystal", "antenna",
    "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "opamp2", "ic",
    "voltage", "current", "gnd", "switch", "ext_port", "other",
]


class Element(BaseModel):
    id: str = Field(description="Unique local id: E1, E2, ...")
    type: ElementType
    refdes: Optional[str] = Field(default=None, description="Printed schematic number, e.g. R104, C21, Q3, IC101, T103, Z101. Null if not printed/legible. NEVER invent.")
    value: Optional[str] = Field(default=None, description="Printed value, e.g. 4.7K, 0.01, 47/16, 10.7MHz. Null if not legible.")
    part_number: Optional[str] = Field(default=None, description="Printed part number for semiconductors/ICs, e.g. 2SC1815, 1S1555, HA1137. Null if not legible.")
    cx_norm: float = Field(description="Normalized X of the component SYMBOL center in [0,1].")
    cy_norm: float = Field(description="Normalized Y of the component SYMBOL center in [0,1].")
    is_partial_on_border: bool = Field(default=False, description="True only if the symbol itself is cut off by the tile edge.")
    winding_count: Optional[int] = Field(default=None, description="Transformers: number of windings grouped in this element.")
    confidence: Literal["high", "medium", "low"] = Field(default="high")


class Net(BaseModel):
    net_id: str
    members: List[str] = Field(description="Element ids (>= 2) electrically joined on this node inside the tile.")
    pin_details: List[str] = Field(default_factory=list, description="Optional pin refs like 'Q1.C', 'R3.2', 'C2.+'.")


class Labels(BaseModel):
    tile_summary: str
    elements: List[Element]
    connections: List[Net]


BASE_PROMPT = """You are an expert analog electronics engineer reading a cropped tile from a 1970s {model} stereo receiver service-manual schematic. Produce exhaustive, careful ground truth.

ELEMENTS - list EVERY complete electronic component symbol in the tile:
- Types: res, varres (potentiometer/trimmer, arrow or wiper), cap, varcap (trimmer/variable cap with arrow), polcap (electrolytic, has + mark or curved plate), ind (single coil), transformer (2+ coupled windings / IF can grouped as ONE element, set winding_count), crystal (quartz crystal or ceramic filter/resonator, e.g. T103, Z101, CF101, X1), antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp (triangle amplifier), opamp2 (dual op-amp package drawn as one), ic (rectangular IC/hybrid), voltage (battery/source), current, gnd (ground symbol), switch, ext_port (board-edge terminal post / connector pin where a wire leaves the board), other (lamps, fuses, meters, jacks, VFD tubes...).
- Transistor polarity: arrow on the emitter pointing OUT = npn, pointing IN = pnp.
- Do NOT list text, voltage callouts (e.g. red '12.5V'), junction dots, wire crossings, block outlines, or dotted boundary lines as components.
- refdes / value / part_number: copy ONLY text printed next to that component. Never guess or auto-number.
- Coordinates: center of the symbol itself (not its label), normalized to the tile width/height.
- is_partial_on_border: true if the symbol is cut by the tile edge.

CONNECTIONS - every electrical net inside the tile that joins 2+ listed elements:
- Wires crossing without a junction dot are NOT connected (unless drawn as a T).
- Ignore wires leaving the tile. Include gnd symbols as members when wired.
Return JSON matching the schema."""

ADJUDICATE_PROMPT = """You are adjudicating ground truth for this schematic tile ({model}). Below are THREE candidate element lists:
  A and B: two independent expert labelings (usually right, sometimes miss small parts).
  P: an automatic recognizer's detections (UNVERIFIED - contains both real parts other labelers missed AND false positives).

Produce the FINAL, corrected labeling:
- Look at the image for EVERY candidate. Keep an element only if you can see its symbol. Add any real element all three missed.
- Merge duplicates (same symbol at nearly the same location). Use the precise symbol-center coordinates.
- Resolve type disagreements by looking closely (npn vs pnp arrow direction, cap vs polcap '+' mark, res vs varres arrow, crystal vs cap).
- refdes/value/part_number: only printed text, never invented. Set confidence low for anything uncertain.
- Then trace the FINAL connections between your final element ids (crossing without a dot = not connected).

A = {a}

B = {b}

P = {p}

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


def _ask(prompt: str, img: Path, thinking: str = "high") -> Labels:
    data = base64.b64encode(img.read_bytes()).decode("ascii")
    last: Optional[Exception] = None
    client = _client()
    # Dense tiles sometimes return empty output at high thinking; fall back to lower levels.
    levels = [thinking, "medium", "medium", "low"] if thinking == "high" else [thinking] * 3
    for level in levels:
        try:
            r = client.interactions.create(
                model=MODEL,
                input=[{"type": "text", "text": prompt}, {"type": "image", "data": data, "mime_type": "image/png"}],
                generation_config={"thinking_level": level},
                response_format={"type": "text", "mime_type": "application/json", "schema": Labels.model_json_schema()},
                store=False,
            )
            return Labels.model_validate_json(r.output_text)
        except Exception as e:  # retry transient API / JSON errors
            last = e
    raise RuntimeError(f"Gemini labeling failed for {img.name}: {last}")


def _pipeline_candidates(img: Path) -> List[Dict[str, Any]]:
    import cv2
    from backend.cv_pipeline import CVOptions, extract_schematic_from_gif

    h, w = cv2.imread(str(img)).shape[:2]
    sch = extract_schematic_from_gif(img.read_bytes(), filename=img.name, options=CVOptions())["schematic"]
    out = []
    for c in sch.components:
        if not c.source_bbox:
            continue
        x, y, bw, bh = c.source_bbox
        out.append({
            "type": c.type, "refdes": c.refdes or None, "value": c.value or None, "part_number": c.part_number or None,
            "cx_norm": round((x + bw / 2) / w, 3), "cy_norm": round((y + bh / 2) / h, 3),
        })
    return out


def _compact(labels: Labels) -> str:
    return json.dumps([
        {k: v for k, v in e.model_dump().items() if v not in (None, False) and k not in ("confidence",)}
        for e in labels.elements
    ], separators=(",", ":"))


def label_tile(tile: Dict[str, Any], force: bool) -> Dict[str, Any]:
    tid = tile["tile_id"]
    img = REPO / tile["repo_image_path"]
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    final_p = OUT / "annotations" / f"{tid}.json"
    if final_p.exists() and not force:
        return {"tile_id": tid, "cached": True}

    prompt = BASE_PROMPT.format(model=tile.get("model_name", "vintage"))
    passes = []
    for i in (1, 2):
        cp = raw / f"{tid}.pass{i}.json"
        if cp.exists() and not force:
            passes.append(Labels.model_validate_json(cp.read_text()))
        else:
            lab = _ask(prompt, img)
            cp.write_text(lab.model_dump_json(indent=1))
            passes.append(lab)

    cand_p = raw / f"{tid}.pipeline.json"
    if cand_p.exists() and not force:
        cands = json.loads(cand_p.read_text())
    else:
        cands = _pipeline_candidates(img)
        cand_p.write_text(json.dumps(cands, indent=1))

    adj = _ask(
        ADJUDICATE_PROMPT.format(
            model=tile.get("model_name", "vintage"), a=_compact(passes[0]), b=_compact(passes[1]),
            p=json.dumps(cands, separators=(",", ":")),
        ),
        img,
    )
    final_p.parent.mkdir(parents=True, exist_ok=True)
    final_p.write_text(adj.model_dump_json(indent=1))
    return {
        "tile_id": tid, "cached": False,
        "n_pass1": len(passes[0].elements), "n_pass2": len(passes[1].elements),
        "n_pipeline": len(cands), "n_final": len(adj.elements), "n_nets": len(adj.connections),
    }


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_manifest(tiles: List[Dict[str, Any]]) -> None:
    entries = []
    for t in tiles:
        img = REPO / t["repo_image_path"]
        ann = OUT / "annotations" / f"{t['tile_id']}.json"
        entries.append({
            "tile_id": t["tile_id"], "brand": t["brand"], "split": "check_set",
            "source_schematic": t.get("source_schematic"), "hard_negative": False,
            "has_connection_gt": True, "annotation_format": "oracle_hires",
            "image_path": str(img.relative_to(REPO)), "annotation_path": str(ann.relative_to(REPO)),
            "image_size": [t.get("width"), t.get("height")],
            "image_sha256": _sha(img), "annotation_sha256": _sha(ann),
            "tags": [t["brand"], "circuit", "connection_gt", "gemini_adjudicated"],
        })
    man = {
        "version": "1.0.0", "frozen": False,
        "description": "Check set: 20 held-out tiles_1000 Gemini-eval tiles with Gemini 2-pass + adjudicated component-level GT. Used to gate behaviour-changing simplifications; NEVER train on these tiles.",
        "summary": {"total_tiles": len(entries), "circuit_tiles": len(entries), "hard_negative_tiles": 0, "connection_gt_tiles": len(entries)},
        "tiles": entries,
    }
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


def render_overlays(tiles: List[Dict[str, Any]]) -> None:
    import cv2

    od = OUT / "overlays"
    od.mkdir(parents=True, exist_ok=True)
    for t in tiles:
        img = cv2.imread(str(REPO / t["repo_image_path"]))
        h, w = img.shape[:2]
        lab = Labels.model_validate_json((OUT / "annotations" / f"{t['tile_id']}.json").read_text())
        for e in lab.elements:
            x, y = int(e.cx_norm * w), int(e.cy_norm * h)
            col = {"high": (0, 160, 0), "medium": (0, 140, 255), "low": (0, 0, 255)}[e.confidence]
            cv2.circle(img, (x, y), 14, col, 3)
            txt = f"{e.id}:{e.type}" + (f" {e.refdes}" if e.refdes else "")
            cv2.putText(img, txt, (x + 16, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        cv2.imwrite(str(od / f"{t['tile_id']}.png"), img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    man = json.loads(TILES_MANIFEST.read_text())
    tiles = [t for t in man["tiles"] if t.get("in_gemini_eval_subset")]
    # Pipeline candidates use the local CV stack; compute them serially first (not thread-safe to warm up in parallel).
    for t in tiles:
        cp = OUT / "raw" / f"{t['tile_id']}.pipeline.json"
        if args.force or not cp.exists():
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(_pipeline_candidates(REPO / t["repo_image_path"]), indent=1))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(lambda t: label_tile(t, args.force), tiles):
            print(res, flush=True)
    write_manifest(tiles)
    render_overlays(tiles)
    print(f"wrote {OUT / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
