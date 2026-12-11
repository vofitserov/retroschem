#!/usr/bin/env python3
"""
Generate diverse vintage analog integrated-circuit (IC) schematic training tiles using
the Gemini API (`gemini-3.1-flash-image` for image generation + `gemini-4-neon` for
structured bounding-box, class, and pin-number auto-annotation) and convert them into
YOLOv11n-pose training format (`class cx cy w h kp0..kp3`).

Uses GOOGLE_CLOUD_PROJECT (Vertex AI ADC) or GEMINI_API_KEY via `google-genai`.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import CLASS_TO_ID, NUM_KEYPOINTS


def _ensure_ssl_certs() -> None:
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def _build_client(project: Optional[str] = None, location: str = "global"):
    _ensure_ssl_certs()
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if gcp_project and not api_key:
        return genai.Client(enterprise=True, project=gcp_project, location=location)
    if api_key:
        return genai.Client(api_key=api_key)
    raise RuntimeError("Set GOOGLE_CLOUD_PROJECT (with ADC) or GEMINI_API_KEY to run Gemini tile generation.")


# 12 diverse vintage schematic prompts covering wide horizontal DIP-14/16/18/20 ICs,
# vertical DIP-8/14 ICs, SIP audio power ICs, dual op-amp ICs, and multi-IC stages.
GEMINI_IC_PROMPTS: List[Tuple[str, str]] = [
    (
        "gem_ic_01_dip16_fm_if",
        "Crisp monochrome black-ink-on-white-paper 1970s Japanese stereo receiver service manual schematic diagram (Pioneer / Sansui drafting style, pure 2D flat technical line art, no photo perspective, no borders, white background). Center features ONE wide horizontal 16-pin rectangular DIP integrated circuit box (aspect ratio 4.5:1) labeled 'IC1 LA1235' centered inside, with pin numbers '1 2 3 4 5 6 7 8' printed clearly inside the top edge and '16 15 14 13 12 11 10 9' printed inside the bottom edge, and DC bias voltages like '1.9V', '5.6V', '12.4V' printed right outside the pins. Vertical wires exit every pin into surrounding zig-zag resistors (R1..R6), parallel-plate capacitors (C1..C8), two electrolytic capacitors with '+' marks, an IF coil transformer on the right, black junction dots, and chassis ground symbols.",
    ),
    (
        "gem_ic_02_dip16_am_inverted",
        "Crisp black-and-white 1970s vintage hi-fi service manual circuit schematic (flat 2D technical vector-style drawing on clean white background, no shading, no frame). Center shows ONE wide horizontal 16-pin rectangular integrated circuit box labeled 'Q2 HA1138' inside, with descending top pin numbers '16 15 14 13 12 11 10 9' inside the upper border and ascending bottom pin numbers '1 2 3 4 5 6 7 8' inside the lower border, and small voltage notes ('2.6V', '10.6V', '4.7V') beside the exiting vertical wires. Connected to zigzag resistors, ceramic capacitors, electrolytic capacitors, two solid-triangle diodes (1S2473), and a shielded IF transformer coil with vertical tuning arrow.",
    ),
    (
        "gem_ic_03_dip14_mpx_decoder",
        "Crisp monochrome black-line-on-white-background 1970s Japanese FM stereo multiplex decoder service manual schematic (flat 2D technical drawing, crisp ink lines). Center contains ONE wide horizontal 14-pin rectangular DIP IC labeled 'Q5 MC1310P' inside, with pin numbers '14 13 12 11 10 9 8' inside the top edge and '1 2 3 4 5 6 7' inside the bottom edge, plus DC voltage labels ('3.2V', '2.3V', '11.2V') next to the exiting wires. Surrounded by resistors, a trimmer potentiometer (VR1 4.7K), ceramic and electrolytic capacitors, a circled NPN transistor (2SC945) on the right, solid junction dots, and ground rake symbols.",
    ),
    (
        "gem_ic_04_dip18_dolby_nr",
        "Clean 2D black-on-white vintage electronics schematic diagram from a 1970s cassette deck service manual (flat technical ink drafting, pure white background). Center features ONE wide horizontal 18-pin rectangular integrated circuit labeled 'IC3 NE645B' inside, with pin numbers '1 2 3 4 5 6 7 8 9' printed cleanly inside the top edge and '18 17 16 15 14 13 12 11 10' inside the bottom edge. Orthogonal wires connect the pins to zig-zag resistors, film capacitors, electrolytic capacitors with '+' polarity signs, black junction dots, and earth ground symbols.",
    ),
    (
        "gem_ic_05_dip14_vertical_quad",
        "Clean 2D black-and-white vintage American/European electronics magazine schematic diagram (flat technical ink drawing on white background). Center has ONE tall vertical 14-pin rectangular DIP IC labeled 'U1 LM324' inside, with pins '1 2 3 4 5 6 7' along the left vertical edge and pins '14 13 12 11 10 9 8' along the right vertical edge (pin numbers printed clearly just outside each lead). Horizontal wires connect to US zigzag resistors, parallel-plate capacitors, a diode, solid junction dots, and 3-bar ground symbols.",
    ),
    (
        "gem_ic_06_dip8_timer_555",
        "Clean flat 2D black-ink-on-white vintage electronics schematic diagram (1980s textbook style, crisp thin black lines, no shading). Center features ONE rectangular 8-pin DIP IC labeled 'IC1 NE555' inside with clear pin numbers '1 2 3 4' on the left edge and '8 7 6 5' on the right edge (and pin names GND, TRIG, OUT, RST, VCC, DIS, THR, CV). Wired orthogonally to 3 zigzag resistors, 2 capacitors, 1 electrolytic capacitor, 1 diode, black junction dots, and 3-bar earth ground.",
    ),
    (
        "gem_ic_07_dip16_pll_synth",
        "Crisp monochrome black-ink-on-white 1980s vintage tuner service manual schematic (flat 2D line art). Center features ONE wide horizontal 16-pin DIP IC labeled 'IC4 TC9122P' inside, with pin numbers '1 2 3 4 5 6 7 8' inside the top border and '16 15 14 13 12 11 10 9' inside the bottom border. Connected to vertical and horizontal wires, zigzag resistors, capacitors, an inductor coil, a circled NPN transistor, junction dots, and crossing wires without dots.",
    ),
    (
        "gem_ic_08_dual_opamp_7pin",
        "Crisp black-on-white 1970s Japanese stereo phono equalizer schematic diagram (Pioneer service manual 2D line drafting, pure white background). Contains TWO large triangular 7-pin op-amp integrated circuits stacked vertically, labeled 'Q10' and 'Q11' inside the triangles, with legend 'TA7136P x2' below. Every wire entering each triangle has a clear pin number printed just outside the triangle border: pins '1', '2' on the left vertical side, '7', '5' on the top slanted edge, '6' at the right output apex, and '4', '3' on the bottom slanted edge. Surrounded by RIAA feedback zigzag resistors, parallel-plate capacitors, and electrolytic capacitors.",
    ),
    (
        "gem_ic_09_sip12_audio_amp",
        "Crisp 2D black-on-white 1970s vintage audio amplifier service manual schematic (flat line drawing, white background). Center shows ONE wide rectangular 12-pin single-inline integrated circuit labeled 'IC2 LA4440' inside, with pins '1 2 3 4 5 6 7 8 9 10 11 12' evenly spaced along the bottom edge (pin numbers printed clearly inside the lower border) and power/bootstrap pins exiting vertically into electrolytic capacitors (470uF, 100uF), zigzag resistors, a loudspeaker load, junction dots, and chassis ground symbols.",
    ),
    (
        "gem_ic_10_dip14_opamp_audio",
        "Clean flat 2D black-and-white electronics schematic (vintage hi-fi technical diagram on white background). Center features ONE medium-wide horizontal 14-pin rectangular IC labeled 'IC1 uPC1028H' with pins '1 2 3 4 5 6 7' along the top border and '14 13 12 11 10 9 8' along the bottom border, connected via clean orthogonal wires with junction dots to zigzag resistors, ceramic and electrolytic capacitors, a Zener diode, and ground symbols.",
    ),
    (
        "gem_ic_11_two_dip_ics_stage",
        "Crisp monochrome black-ink-on-white vintage radio receiver schematic snippet (flat 2D technical line art). Shows TWO rectangular horizontal DIP integrated circuits side by side: on the left an 8-pin IC labeled 'IC1 uPC577H' with pins '1 2 3 4' top and '8 7 6 5' bottom, coupled via a capacitor and resistor to a 14-pin IC on the right labeled 'IC2 LA1201' with pins '1 2 3 4 5 6 7' top and '14 13 12 11 10 9 8' bottom. Include surrounding resistors, capacitors, junction dots, and ground symbols.",
    ),
    (
        "gem_ic_12_dip20_logic_tuner",
        "Crisp 2D black-on-white vintage digital tuner control schematic diagram (flat service manual technical line art on white background). Center has ONE wide horizontal 20-pin rectangular DIP IC labeled 'IC5 uPD1703C' inside, with pin numbers '1 2 3 4 5 6 7 8 9 10' printed clearly inside the top edge and '20 19 18 17 16 15 14 13 12 11' printed inside the bottom edge. Orthogonal wires connect pins to pull-up zigzag resistors, bypass capacitors, a diode, a circled NPN transistor, black junction dots, and ground symbols.",
    ),
]


AnnoClass = Literal[
    "res",
    "cap",
    "polcap",
    "ind",
    "transformer",
    "antenna",
    "diode",
    "zener",
    "npn",
    "pnp",
    "njf",
    "pjf",
    "nmos",
    "pmos",
    "opamp",
    "ic",
    "voltage",
    "gnd",
    "junction",
    "crossing",
]


class AnnotatedPin(BaseModel):
    pin_number: str = Field(description="Exact printed pin number on the schematic, e.g. '1', '2', ..., '16'.")
    side: Literal["T", "B", "L", "R"] = Field(description="Edge of the IC where this pin exits.")
    x_norm: float = Field(description="Normalized X [0..1] where the wire meets the IC border.")
    y_norm: float = Field(description="Normalized Y [0..1] where the wire meets the IC border.")
    voltage: Optional[str] = Field(default=None, description="DC voltage note near this pin if printed, e.g. '5.6V'.")


class AnnotatedObject(BaseModel):
    cls: AnnoClass = Field(description="Exact YOLO class name.")
    x0: float = Field(description="Normalized left X of tight bounding box [0..1].")
    y0: float = Field(description="Normalized top Y of tight bounding box [0..1].")
    x1: float = Field(description="Normalized right X of tight bounding box [0..1].")
    y1: float = Field(description="Normalized bottom Y of tight bounding box [0..1].")
    refdes: Optional[str] = Field(default=None)
    part_number: Optional[str] = Field(default=None)
    pins: List[AnnotatedPin] = Field(
        default_factory=list,
        description="For 'ic' and 'opamp' objects, list EVERY numbered pin with its exact pin_number and border exit point.",
    )


class GeminiTileAnnotation(BaseModel):
    summary: str
    objects: List[AnnotatedObject] = Field(
        description="Every electronic component (especially the full bounding box of every IC and op-amp — NEVER split one IC into multiple boxes!), plus key solid-dot junctions and dotless + wire crossings."
    )


_ANNOTATE_PROMPT = """You are an expert electronics computer-vision annotator labeling a schematic tile for YOLOv11n-pose object detection.

Task:
1. Locate EVERY electronic component, solid-dot/T junction (`junction`), and insulated dotless `+` wire crossing (`crossing`) in this schematic image.
2. CRITICAL FOR INTEGRATED CIRCUITS (`ic`) AND OP-AMPS (`opamp`):
   - Draw ONE single tight bounding box `[x0, y0, x1, y1]` (normalized 0.0 to 1.0) covering the ENTIRE rectangular IC body (or triangular op-amp body). NEVER split a wide 14-, 16-, 18-, or 20-pin DIP IC into multiple boxes!
   - Populate `part_number` (e.g. `LA1235`, `HA1138`, `MC1310P`, `TA7136P`, `NE555`) and `refdes` (`IC1`, `Q4`, `Q10`, etc.).
   - Populate `pins` with EVERY visible numbered pin (`pin_number`, `side` in T/B/L/R, exact normalized border exit coordinates `x_norm`, `y_norm`, and optional DC `voltage` callout).
3. Also locate every surrounding `res`, `cap`, `polcap`, `ind`, `transformer`, `diode`, `zener`, `npn`, `pnp`, `njf`, `gnd`, `junction` (tight ~0.025 box centered on each solid dot / T-junction), and `crossing` (tight ~0.03 box centered on each dotless 4-way `+` crossing).

Return strictly valid JSON matching the schema."""


def _generate_one_tile(
    tile_id: str,
    prompt: str,
    out_dir: Path,
    project: Optional[str],
    image_model: str = "gemini-3.1-flash-image",
    anno_model: str = "gemini-4-neon",
    force: bool = False,
) -> dict:
    from google.genai import types

    img_path = out_dir / "images" / f"{tile_id}.png"
    anno_path = out_dir / "annotations" / f"{tile_id}.json"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    anno_path.parent.mkdir(parents=True, exist_ok=True)

    client = _build_client(project=project)
    t0 = time.time()

    # 1. Generate crisp vintage IC schematic tile via Gemini 3.1 Flash Image
    if force or not img_path.exists():
        resp = client.models.generate_content(
            model=image_model,
            contents=prompt,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        raw_png = None
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content else []) or []:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw_png = inline.data if isinstance(inline.data, bytes) else base64.b64decode(inline.data)
                    break
            if raw_png:
                break
        if not raw_png:
            raise RuntimeError(f"Gemini {image_model} returned no inline image for {tile_id}")
        arr = np.frombuffer(raw_png, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode generated image for {tile_id}")
        # Clean grayscale -> RGB so background is pure crisp vintage schematic white
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        p95 = float(np.percentile(gray, 95))
        if p95 > 180:
            gray = np.clip((gray.astype(np.float32) * (255.0 / max(200.0, p95))), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        Image.fromarray(rgb).save(img_path, format="PNG")
        gen_s = time.time() - t0
    else:
        gen_s = 0.0

    # 2. Auto-annotate exact IC bbox + pin numbers + surrounding parts via Gemini 4 Neon
    t1 = time.time()
    if force or not anno_path.exists():
        b64_img = base64.b64encode(img_path.read_bytes()).decode("ascii")
        inter_a = client.interactions.create(
            model=anno_model,
            input=[
                {"type": "text", "text": _ANNOTATE_PROMPT},
                {"type": "image", "data": b64_img, "mime_type": "image/png"},
            ],
            generation_config={"thinking_level": "medium"},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": GeminiTileAnnotation.model_json_schema(),
            },
            store=False,
        )
        anno = GeminiTileAnnotation.model_validate_json(inter_a.output_text)
        anno_path.write_text(anno.model_dump_json(indent=2), encoding="utf-8")
        ann_s = time.time() - t1
    else:
        anno = GeminiTileAnnotation.model_validate_json(anno_path.read_text(encoding="utf-8"))
        ann_s = 0.0

    # 3. Convert to YOLOv11n-pose label file (class cx cy w h kp0x kp0y v0 .. kp3x kp3y v3)
    lbl_path = out_dir / "labels" / f"{tile_id}.txt"
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(img_path)
    iw, ih = im.size
    yolo_lines: List[str] = []
    ic_count = 0
    pin_count = 0
    for obj in anno.objects:
        cls_id = CLASS_TO_ID.get(obj.cls)
        if cls_id is None:
            continue
        x0 = max(0.0, min(1.0, float(obj.x0)))
        y0 = max(0.0, min(1.0, float(obj.y0)))
        x1 = max(0.0, min(1.0, float(obj.x1)))
        y1 = max(0.0, min(1.0, float(obj.y1)))
        if x1 <= x0 + 0.004 or y1 <= y0 + 0.004:
            continue
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        bw = x1 - x0
        bh = y1 - y0
        if obj.cls in ("ic", "opamp"):
            ic_count += 1
            pin_count += len(obj.pins)

        # Build 4 pose keypoints matching backend/vision_model/schema.py conventions
        kpts: List[Tuple[float, float, int]] = []
        if obj.cls in ("junction", "crossing"):
            kpts.append((cx, cy, 2))
        elif obj.cls == "gnd":
            kpts.append((cx, y0, 2))
        elif obj.cls == "ic":
            # 4 corner/edge anchor keypoints (matches synth_dataset.py DIP IC convention)
            kpts = [(x0, y0, 2), (x1, y0, 2), (x0, y1, 2), (x1, y1, 2)]
        elif obj.cls == "opamp":
            kpts = [(x0, y0 + 0.3 * bh, 2), (x0, y0 + 0.7 * bh, 2), (x1, cy, 2)]
        elif obj.cls == "transformer":
            kpts = [
                (x0, y0 + 0.2 * bh, 2),
                (x0, y1 - 0.2 * bh, 2),
                (x1, y0 + 0.2 * bh, 2),
                (x1, y1 - 0.2 * bh, 2),
            ]
        elif obj.cls in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            kpts = [(x0, cy, 2), (cx, y0, 2), (cx, y1, 2)]
        else:
            # 2-pin passive/diode/source along major axis
            if bw >= bh:
                kpts = [(x0, cy, 2), (x1, cy, 2)]
            else:
                kpts = [(cx, y0, 2), (cx, y1, 2)]
        while len(kpts) < NUM_KEYPOINTS:
            kpts.append((0.0, 0.0, 0))
        kp_str = " ".join(f"{kx:.6f} {ky:.6f} {vis}" for kx, ky, vis in kpts[:NUM_KEYPOINTS])
        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}")

    lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
    return {
        "tile_id": tile_id,
        "size": [iw, ih],
        "objects": len(yolo_lines),
        "ics": ic_count,
        "ic_pins": pin_count,
        "gen_s": round(gen_s, 1),
        "ann_s": round(ann_s, 1),
        "image_path": str(img_path),
        "label_path": str(lbl_path),
    }


def render_mosaic(out_dir: Path, limit: int = 6) -> Path:
    """Render visual QC grid of Gemini-generated IC tiles with annotated IC boxes & pins."""
    imgs = sorted((out_dir / "images").glob("*.png"))[:limit]
    if not imgs:
        return out_dir / "mosaic.png"
    cols = 3 if len(imgs) >= 3 else len(imgs)
    rows = (len(imgs) + cols - 1) // cols
    cell_w, cell_h = 560, 400
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
    for idx, p in enumerate(imgs):
        r, c = divmod(idx, cols)
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        anno_p = out_dir / "annotations" / f"{p.stem}.json"
        if anno_p.exists():
            anno = GeminiTileAnnotation.model_validate_json(anno_p.read_text(encoding="utf-8"))
            h, w = bgr.shape[:2]
            for obj in anno.objects:
                x0, y0 = int(obj.x0 * w), int(obj.y0 * h)
                x1, y1 = int(obj.x1 * w), int(obj.y1 * h)
                col = (220, 40, 180) if obj.cls in ("ic", "opamp") else ((30, 180, 60) if obj.cls == "junction" else ((0, 50, 230) if obj.cls == "crossing" else (220, 110, 20)))
                thick = 3 if obj.cls in ("ic", "opamp") else 1
                cv2.rectangle(bgr, (x0, y0), (x1, y1), col, thick)
                if obj.cls in ("ic", "opamp"):
                    tag = f"{obj.cls.upper()} {obj.part_number or ''} ({len(obj.pins)}p)"
                    cv2.putText(bgr, tag, (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
                    for pin in obj.pins:
                        px, py = int(pin.x_norm * w), int(pin.y_norm * h)
                        cv2.circle(bgr, (px, py), 5, (0, 165, 255), -1)
        resized = cv2.resize(bgr, (cell_w - 12, cell_h - 32), interpolation=cv2.INTER_AREA)
        oy, ox = r * cell_h + 26, c * cell_w + 6
        canvas[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
        cv2.putText(canvas, p.stem, (ox, oy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    out_p = out_dir / "mosaic.png"
    cv2.imwrite(str(out_p), canvas)
    return out_p


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "training" / "gemini_ic_tiles"))
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--limit", type=int, default=len(GEMINI_IC_PROMPTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    tasks = GEMINI_IC_PROMPTS[: args.limit]
    print(f"Generating & annotating {len(tasks)} Gemini IC training tiles -> {out_dir}")

    def _run(item: Tuple[str, str]) -> dict:
        tid, prompt = item
        try:
            res = _generate_one_tile(tid, prompt, out_dir, project=args.project, force=args.force)
            print(f"  [OK] {tid:30s} {res['size'][0]}x{res['size'][1]} objs={res['objects']} ics={res['ics']} pins={res['ic_pins']} (gen={res['gen_s']}s ann={res['ann_s']}s)")
            return res
        except Exception as exc:
            print(f"  [ERR] {tid}: {type(exc).__name__}: {exc}")
            return {"tile_id": tid, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(tasks)))) as pool:
        results = list(pool.map(_run, tasks))

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    mosaic_p = render_mosaic(out_dir, limit=min(9, len(tasks)))
    ok_cnt = sum(1 for r in results if "error" not in r)
    print(f"Done: {ok_cnt}/{len(tasks)} tiles succeeded. Mosaic: {mosaic_p}")


if __name__ == "__main__":
    main()
