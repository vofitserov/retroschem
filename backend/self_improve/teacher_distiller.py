"""
Selective, Budget-Capped, SHA-256-Cached Gemini Teacher-Student Distiller &
Strict Multi-Signal Zero-HITL Consensus Gate.

Responsibilities:
  1. `TeacherDistiller`:
     - Lazily initializes Gemini via `training.generate_yamaha_tiles._build_client()`
       (supporting Vertex AI ADC & `GEMINI_API_KEY`) or accepts an injected
       `teacher_fn` for deterministic testing / custom backends.
     - SHA-256 disk cache (`cache_dir/<sha256>.json`) so identical crops/tiles
       NEVER trigger duplicate API calls.
     - Hard per-run API budget (`max_calls_per_run`, default 12).
     - Graceful offline fallback: if `dry_run=True` or no credentials/network
       are available, returns `"teacher_status": "offline_skipped"` cleanly
       without ever crashing, while still running deterministic local
       Physics + Pixel-Verifier + OCR Self-Consensus.
     - `verify_hard_crop(...)`: verifies a zoomed 160x160 component/OCR crop ->
       `{comp_type, refdes, value, part_number, has_plus_mark, plus_side,
       is_variable, confidence}`.
     - `audit_hard_tile(...)`: audits a flagged high-anomaly tile -> structured
       object list with 0..1000 normalized bounding boxes.
     - `distill_mined_tiles(...)`: end-to-end selective distillation + consensus
       gating over `staging_root/mined_tiles/`.

  2. `apply_consensus_gate(...)`:
     - Accepts a tile/crop into `staging_root/accepted/` (23-class YOLO-pose
       `.txt` + image + meta) and `staging_root/accepted_ocr/` (`.png` + `.json`
       + `manifest.jsonl`) ONLY when strict multi-signal consensus holds:
         (a) Teacher + Student agree on class family (`IoU >= 0.45`), OR
         (b) Teacher is independently corroborated by local pixel verifiers
             (`variable_passive_detector`, `cap_polarity_detector`,
             `diode_verifier`) OR Layer-2 OCR (`VR*`/`VC*`/`TC*`/`ZD*`/known
             part number), OR
         (c) Offline high-certainty Physics + OCR Self-Consensus (`ERC errors
             == 0`, `unconnected_pins == 0`, YOLO conf `>= 0.72` + verified OCR
             RefDes & value or verified `cap_plus` / `variable_symbol`).
     - Automatically converts any YOLO `junction` (18) or `crossing` (19)
       overlapping a verified `cap_plus` mark into a `cap_plus` (22) positive
       AND removes the false junction/crossing (junction hard negative!).
     - Quarantines disputed/ambiguous examples into `staging_root/quarantine/`
       — NEVER injects unverified noisy labels into training!
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import logging
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from pydantic import BaseModel, Field

from .upload_harvester import (
    DEFAULT_STAGING_ROOT,
    YOLO_23_CLASS_TO_ID,
    _detect_lowered_subscript,
    _format_yolo_pose_line,
    _get_class_to_id,
    _is_valid_ocr_label,
    _write_json_atomic,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL: str = "gemini-4-neon"
DEFAULT_GEMINI_PROJECT: str = "vofitserov-retroschem-test"


# ---------------------------------------------------------------------------
# Class Families, OCR Corroboration Patterns & Structured Gemini Schemas
# ---------------------------------------------------------------------------

TYPE_FAMILY: Dict[str, str] = {
    "res": "res",
    "varres": "res",
    "cap": "cap",
    "polcap": "cap",
    "varcap": "cap",
    "ind": "mag",
    "transformer": "mag",
    "antenna": "antenna",
    "diode": "diode",
    "zener": "diode",
    "npn": "transistor",
    "pnp": "transistor",
    "njf": "transistor",
    "pjf": "transistor",
    "nmos": "transistor",
    "pmos": "transistor",
    "opamp": "ic",
    "opamp2": "ic",
    "ic": "ic",
    "voltage": "source",
    "current": "source",
    "gnd": "gnd",
    "cap_plus": "cap_plus",
}

_OCR_PREFIX_TO_CLASSES: Dict[str, Set[str]] = {
    "VR": {"varres"},
    "RV": {"varres"},
    "POT": {"varres"},
    "VC": {"varcap"},
    "TC": {"varcap"},
    "CT": {"varcap"},
    "CV": {"varcap"},
    "ZD": {"zener"},
    "DZ": {"zener"},
    "R": {"res", "varres"},
    "C": {"cap", "polcap", "varcap"},
    "D": {"diode", "zener"},
    "CR": {"diode", "zener"},
    "L": {"ind", "transformer"},
    "T": {"transformer", "ind"},
    "Q": {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "ic", "opamp"},
    "TR": {"npn", "pnp", "njf", "pjf", "nmos", "pmos"},
    "IC": {"ic", "opamp"},
    "U": {"ic", "opamp"},
    "ANT": {"antenna"},
}

_PART_NUM_CLASS_PATTERNS: Tuple[Tuple[re.Pattern, Set[str]], ...] = (
    (re.compile(r"^(2SC|2SD|BC1\d\d|BC2\d\d|BC54\d|2N2222|2N3904)", re.I), {"npn", "pnp"}),
    (re.compile(r"^(2SA|2SB|BC55\d|2N3906)", re.I), {"pnp", "npn"}),
    (re.compile(r"^(2SK|2SJ|MPF102|J310|BF245)", re.I), {"njf", "pjf", "nmos", "pmos"}),
    (re.compile(r"^(HA11\d\d|TA7\d\d\d|UPC\d\d\d|LA\d\d\d\d|IG0\d\d\d|AN\d\d\d|STK-?\d)", re.I), {"ic", "opamp"}),
    (re.compile(r"^(NE5532|TL07\d|RC4558|LM\d\d\d|UA741|OP07|NJM4558)", re.I), {"opamp", "ic"}),
    (re.compile(r"^(WZ-?\d|HZ\d|02Z\d|1N47\d\d|RD\d)", re.I), {"zener", "diode"}),
    (re.compile(r"^(1S\d\d\d\d|1N4148|1N400\d|1N914|1N34|OA\d\d|W0[36])", re.I), {"diode", "zener"}),
)


class HardCropVerificationSchema(BaseModel):
    comp_type: str = Field(
        default="none",
        description=(
            "Exact component class: res, varres, cap, polcap, varcap, ind, transformer, "
            "antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, ic, voltage, gnd, cap_plus, or none."
        ),
    )
    refdes: str = Field(default="", description="Printed reference designator if visibly legible (e.g. R57, VR701, C43, ZD1), else empty string.")
    value: str = Field(default="", description="Printed nominal value if legible (e.g. 47k, 100/25, 0.01), else empty string.")
    part_number: str = Field(default="", description="Printed semiconductor/IC part number if legible (e.g. 2SC1312, HA1137, 1S2473), else empty string.")
    has_plus_mark: bool = Field(default=False, description="True if a capacitor '+' polarity symbol is visibly printed next to one plate.")
    plus_side: str = Field(default="", description="Side of capacitor with '+' mark: T, B, L, R, or empty string.")
    is_variable: bool = Field(default=False, description="True if resistor/capacitor has a wiper arrow or diagonal tuning arrow.")
    confidence: float = Field(default=0.0, description="Verification confidence in [0.0, 1.0].")


class AuditedTileObjectSchema(BaseModel):
    cls: str = Field(description="Exact YOLO 23-class name (res, varres, cap, polcap, varcap, ind, transformer, antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, ic, voltage, gnd, cap_plus).")
    ymin: int = Field(description="Tight box top Y in [0..1000].")
    xmin: int = Field(description="Tight box left X in [0..1000].")
    ymax: int = Field(description="Tight box bottom Y in [0..1000].")
    xmax: int = Field(description="Tight box right X in [0..1000].")
    refdes: str = Field(default="", description="Visible printed RefDes if legible.")
    value: str = Field(default="", description="Visible nominal value if legible.")
    part_number: str = Field(default="", description="Visible part number if legible.")
    has_plus_mark: bool = Field(default=False, description="True if polarized cap has a visible '+' polarity mark.")
    plus_side: str = Field(default="", description="Side of '+' mark: T, B, L, R, or empty.")
    confidence: float = Field(default=0.85, description="Confidence in [0.0, 1.0].")


class HardTileAuditSchema(BaseModel):
    summary: str = Field(default="", description="Brief circuit-stage summary of the tile.")
    objects: List[AuditedTileObjectSchema] = Field(default_factory=list, description="All visible electronic symbols in the tile.")


class HardNegativeAuditSchema(BaseModel):
    is_non_circuit: bool = Field(
        default=False,
        description=(
            "True ONLY if the image contains ZERO actual wired electronic schematic circuit symbols "
            "(e.g. only title blocks, text notes, switch/parts/ratings tables, 3D semiconductor/IC package "
            "pinout drawings, connector terminal strips, or sheet borders)."
        ),
    )
    region_type: str = Field(
        default="unknown",
        description=(
            "Category: 3d_package_legend, switch_table, ratings_table, text_notes, "
            "title_banner, connector_block, sheet_border_margin, real_circuit, or mixed."
        ),
    )
    real_circuit_component_count: int = Field(
        default=0,
        description="Count of genuine wired schematic symbols (resistors, caps, transistors, ICs, diodes, coils) visible in the image (0 for a valid hard negative).",
    )
    reason: str = Field(default="", description="Short factual justification.")


# ---------------------------------------------------------------------------
# Geometry & Normalization Helpers
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_cls(cls_name: Optional[str]) -> str:
    s = str(cls_name or "").strip().lower()
    if s == "opamp2":
        return "opamp"
    return s


def _cls_family(cls_name: Optional[str]) -> str:
    return TYPE_FAMILY.get(_norm_cls(cls_name), "")


def _bbox_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)


def _bbox_edge_dist_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    dx = max(0.0, max(bx0 - (ax0 + aw), ax0 - (bx0 + bw)))
    dy = max(0.0, max(by0 - (ay0 + ah), ay0 - (by0 + bh)))
    return math.hypot(dx, dy)


def _norm1000_to_xywh(obj: Dict[str, Any], img_w: int, img_h: int) -> Optional[List[int]]:
    try:
        ymin = max(0, min(1000, int(round(float(obj["ymin"])))))
        xmin = max(0, min(1000, int(round(float(obj["xmin"])))))
        ymax = max(0, min(1000, int(round(float(obj["ymax"])))))
        xmax = max(0, min(1000, int(round(float(obj["xmax"])))))
    except (KeyError, TypeError, ValueError):
        return None
    if xmax <= xmin or ymax <= ymin:
        return None
    x0 = max(0, min(img_w - 1, int(round(xmin * img_w / 1000.0))))
    y0 = max(0, min(img_h - 1, int(round(ymin * img_h / 1000.0))))
    x1 = max(x0 + 2, min(img_w, int(round(xmax * img_w / 1000.0))))
    y1 = max(y0 + 2, min(img_h, int(round(ymax * img_h / 1000.0))))
    return [x0, y0, x1 - x0, y1 - y0]


def _load_image_bgr(image_or_path: Union[np.ndarray, Path, str]) -> np.ndarray:
    if isinstance(image_or_path, (Path, str)):
        bgr = cv2.imread(str(image_or_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise FileNotFoundError(f"Could not load image: {image_or_path}")
        return bgr
    arr = np.asarray(image_or_path)
    if arr.size == 0:
        raise ValueError("Empty image array")
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def _prepare_crop_160_png(image_or_path: Union[np.ndarray, Path, str], target_size: int = 160) -> bytes:
    """Letterbox/resize a crop cleanly to `160x160` PNG for compact Teacher verification."""
    bgr = _load_image_bgr(image_or_path)
    ih, iw = bgr.shape[:2]
    scale = float(target_size) / float(max(1, max(ih, iw)))
    nw = max(1, min(target_size, int(round(iw * scale))))
    nh = max(1, min(target_size, int(round(ih * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to PNG-encode 160x160 crop")
    return buf.tobytes()


def _encode_png_bytes(image_or_path: Union[np.ndarray, Path, str]) -> bytes:
    if isinstance(image_or_path, (Path, str)):
        p = Path(image_or_path)
        if p.suffix.lower() == ".png" and p.is_file():
            return p.read_bytes()
    bgr = _load_image_bgr(image_or_path)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to PNG-encode tile image")
    return buf.tobytes()


def _is_known_part_number_for_class(part_number: str, comp_cls: str) -> bool:
    pn = str(part_number or "").strip()
    if not pn:
        return False
    norm_c = _norm_cls(comp_cls)
    fam = _cls_family(norm_c)
    try:
        from backend.vintage_library import VINTAGE_MODELS
        if pn in VINTAGE_MODELS or pn.upper() in VINTAGE_MODELS:
            return True
    except Exception:
        pass
    for pat, classes in _PART_NUM_CLASS_PATTERNS:
        if pat.match(pn):
            if norm_c in classes or any(_cls_family(c) == fam for c in classes):
                return True
    return False


def _ocr_corroborates_class(
    bbox: Sequence[float],
    target_cls: str,
    ocr_tokens: Sequence[Dict[str, Any]],
    *,
    max_dist_px: float = 90.0,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Check if any Layer-2 OCR token near `bbox` independently corroborates
    `target_cls` (e.g. `VR*` -> `varres`, `VC*`/`TC*` -> `varcap`, `ZD*` ->
    `zener`, known semiconductor/IC part number, or matching RefDes prefix).
    """
    norm_c = _norm_cls(target_cls)
    fam = _cls_family(norm_c)
    best_tok: Optional[Dict[str, Any]] = None
    best_dist = max_dist_px + 1.0

    for tok in ocr_tokens or ():
        if not isinstance(tok, dict):
            continue
        tbb = tok.get("bbox")
        if not isinstance(tbb, (list, tuple)) or len(tbb) != 4:
            continue
        d = _bbox_edge_dist_xywh(bbox, tbb)
        if d > max_dist_px:
            continue
        text = str(tok.get("text") or "").strip()
        if not text:
            continue

        # Check specific RefDes prefix corroboration
        m = re.match(r"^([A-Za-z]{1,3})\d", text)
        matched = False
        if m:
            pref = m.group(1).upper()
            allowed = _OCR_PREFIX_TO_CLASSES.get(pref)
            if allowed and (norm_c in allowed or (pref not in ("VR", "RV", "VC", "TC", "ZD") and any(_cls_family(a) == fam for a in allowed))):
                matched = True
        if not matched and _is_known_part_number_for_class(text, norm_c):
            matched = True

        if matched and d < best_dist:
            best_dist = d
            best_tok = tok

    return (best_tok is not None), best_tok


# ---------------------------------------------------------------------------
# Deterministic Local Pixel Verifiers (100% Offline)
# ---------------------------------------------------------------------------

def run_pixel_verifiers_on_tile(
    tile_bgr: np.ndarray,
    components: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Run deterministic local pixel verifiers (`variable_passive_detector`,
    `cap_polarity_detector`, `diode_verifier`) on `tile_bgr` for `components`.

    Returns:
      {
        "by_comp_id": {comp_id: {"verified_varres": bool, "verified_varcap": bool,
                                  "verified_plus_mark": dict|None, "diode_verdict": str|None,
                                  "updated_ports": list}},
        "plus_marks": [...],
      }
    """
    if tile_bgr is None or tile_bgr.size == 0 or not components:
        return {"by_comp_id": {}, "plus_marks": []}

    from backend.vector_decomp.cap_polarity_detector import detect_capacitor_plus_marks
    from backend.vector_decomp.diode_verifier import classify_diode_or_polcap
    from backend.vector_decomp.schema import DetectedElement
    from backend.vector_decomp.variable_passive_detector import detect_variable_passives

    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY) if tile_bgr.ndim == 3 else tile_bgr
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )

    elements: List[DetectedElement] = []
    by_comp_id: Dict[str, Dict[str, Any]] = {}
    for idx, comp in enumerate(components, start=1):
        cid = str(comp.get("id") or f"c{idx}")
        bb = comp.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        bx, by, bw, bh = [int(round(float(v))) for v in bb]
        if bw <= 2 or bh <= 2:
            continue
        ctype = _norm_cls(comp.get("type"))
        ports = [dict(p) for p in (comp.get("ports") or ()) if isinstance(p, dict)]
        el = DetectedElement(
            id=cid,
            comp_type=ctype,
            bbox=(bx, by, bw, bh),
            cx=bx + 0.5 * bw,
            cy=by + 0.5 * bh,
            rotation=str(comp.get("rotation") or "R0"),
            confidence=float(comp.get("confidence", 0.75) or 0.75),
            ports=ports,
            annotations={},
        )
        elements.append(el)
        by_comp_id[cid] = {
            "verified_varres": False,
            "verified_varcap": False,
            "verified_plus_mark": None,
            "diode_verdict": None,
            "diode_score": 0.0,
            "updated_ports": ports,
        }

    # 1. Variable passive pixel verifier (varres / varcap)
    # Run on copies where varres/varcap start as res/cap so even already-classified symbols are re-verified!
    vp_elems: List[DetectedElement] = []
    for el in elements:
        if el.comp_type in ("res", "varres", "cap", "polcap", "varcap"):
            base_t = "res" if el.comp_type in ("res", "varres") else ("polcap" if el.comp_type == "polcap" else "cap")
            vp_elems.append(
                DetectedElement(
                    id=el.id,
                    comp_type=base_t,
                    bbox=el.bbox,
                    cx=el.cx,
                    cy=el.cy,
                    rotation=el.rotation,
                    confidence=el.confidence,
                    ports=[dict(p) for p in el.ports],
                    annotations={},
                )
            )
    if vp_elems:
        try:
            vp_res = detect_variable_passives(binary, vp_elems, gray=gray, bgr=tile_bgr)
            for det in vp_res.get("detections") or ():
                eid = str(det.get("element_id") or "")
                if eid in by_comp_id:
                    if det.get("comp_type") == "varres":
                        by_comp_id[eid]["verified_varres"] = True
                    elif det.get("comp_type") == "varcap":
                        by_comp_id[eid]["verified_varcap"] = True
            for vel in vp_elems:
                if vel.id in by_comp_id and vel.comp_type in ("varres", "varcap"):
                    by_comp_id[vel.id]["updated_ports"] = list(vel.ports)
        except Exception as exc:
            logger.debug("variable_passive_detector skipped: %s", exc)

    # 2. Capacitor `+` polarity mark pixel verifier
    verified_plus_marks: List[Dict[str, Any]] = []
    cap_elems = [el for el in elements if el.comp_type in ("cap", "polcap")]
    if cap_elems:
        try:
            pm_res = detect_capacitor_plus_marks(binary, cap_elems, gray=gray, bgr=tile_bgr)
            for pm in pm_res.get("plus_marks") or ():
                if not isinstance(pm, dict):
                    continue
                eid = str(pm.get("element_id") or "")
                pm_clean = {
                    "component_id": eid,
                    "x": float(pm.get("x", 0.0)),
                    "y": float(pm.get("y", 0.0)),
                    "bbox": [int(round(float(v))) for v in pm.get("bbox", [0, 0, 14, 14])],
                    "side": str(pm.get("side") or ""),
                    "confidence": float(pm.get("confidence", 0.9) or 0.9),
                    "source": "cap_polarity_detector",
                }
                verified_plus_marks.append(pm_clean)
                if eid in by_comp_id:
                    by_comp_id[eid]["verified_plus_mark"] = pm_clean
        except Exception as exc:
            logger.debug("cap_polarity_detector skipped: %s", exc)

    # 3. Diode / Zener / Polcap pixel verifier
    for el in elements:
        if el.comp_type in ("diode", "zener", "polcap", "cap"):
            try:
                analysis = classify_diode_or_polcap(binary, el.bbox, gray=gray, bgr=tile_bgr)
                if el.id in by_comp_id:
                    by_comp_id[el.id]["diode_verdict"] = str(analysis.verdict)
                    by_comp_id[el.id]["diode_score"] = round(float(analysis.score), 3)
            except Exception as exc:
                logger.debug("diode_verifier skipped on %s: %s", el.id, exc)

    return {
        "by_comp_id": by_comp_id,
        "plus_marks": verified_plus_marks,
    }


# ---------------------------------------------------------------------------
# TeacherDistiller: Selective, Budget-Capped, SHA-256-Cached Gemini Teacher
# ---------------------------------------------------------------------------

class TeacherDistiller:
    """
    Selective, budget-capped, SHA-256-cached Gemini Teacher-Student Distiller.

    Gracefully degrades to `"teacher_status": "offline_skipped"` when `dry_run=True`
    or when Gemini credentials/network are unavailable, while still enabling
    deterministic local Physics + Pixel-Verifier + OCR Self-Consensus.
    """

    def __init__(
        self,
        cache_dir: Path,
        max_calls_per_run: int = 12,
        dry_run: bool = False,
        teacher_fn: Optional[Callable[..., Any]] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        project: Optional[str] = None,
        thinking_level: str = "low",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_calls_per_run = max(0, int(max_calls_per_run))
        self.dry_run = bool(dry_run)
        self.teacher_fn = teacher_fn
        self.model = str(model)
        self.project = str(project or os.environ.get("GOOGLE_CLOUD_PROJECT") or DEFAULT_GEMINI_PROJECT)
        self.thinking_level = str(thinking_level or "low")

        self.calls_used: int = 0
        self.cache_hits: int = 0
        self.teacher_status: str = "offline_skipped" if self.dry_run else "ready"
        self._client: Any = None
        self._client_init_attempted: bool = False

    def _get_client(self) -> Any:
        if self.dry_run or self.teacher_fn is not None:
            return None
        if self._client_init_attempted:
            return self._client
        self._client_init_attempted = True
        try:
            from training.generate_yamaha_tiles import _build_client

            sig = inspect.signature(_build_client)
            if "project" in sig.parameters:
                self._client = _build_client(project=self.project)
            else:
                self._client = _build_client()
            self.teacher_status = "ready"
        except Exception as exc:
            logger.info("Gemini teacher unavailable (offline_skipped): %s", exc)
            self._client = None
            self.teacher_status = "offline_skipped"
        return self._client

    def _compute_cache_key(self, mode: str, png_bytes: bytes, context: Dict[str, Any]) -> str:
        h = hashlib.sha256()
        h.update(mode.encode("utf-8"))
        h.update(b"\x00")
        h.update(self.model.encode("utf-8"))
        h.update(b"\x00")
        h.update(png_bytes)
        h.update(b"\x00")
        h.update(json.dumps(context, sort_keys=True, default=str).encode("utf-8"))
        return h.hexdigest()

    def _read_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        p = self.cache_dir / f"{cache_key}.json"
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.cache_hits += 1
                out = dict(data)
                out["cached"] = True
                return out
        except Exception:
            return None
        return None

    def _write_cache(self, cache_key: str, payload: Dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        to_store = dict(payload)
        to_store["cached_at"] = _utc_now_iso()
        _write_json_atomic(self.cache_dir / f"{cache_key}.json", to_store)

    def _invoke_teacher_fn(self, mode: str, png_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Any]:
        assert self.teacher_fn is not None
        try:
            res = self.teacher_fn(mode, png_bytes, meta)
        except TypeError:
            # Support 2-arg custom callables `(png_bytes, meta)`
            res = self.teacher_fn(png_bytes, meta)
        if hasattr(res, "model_dump"):
            return dict(res.model_dump())
        if isinstance(res, dict):
            return dict(res)
        raise TypeError(f"teacher_fn returned unsupported type: {type(res).__name__}")

    def _call_gemini_structured(
        self,
        prompt_text: str,
        png_bytes: bytes,
        schema_cls: Any,
    ) -> Optional[Dict[str, Any]]:
        client = self._get_client()
        if client is None:
            return None

        b64 = base64.b64encode(png_bytes).decode("ascii")

        # Try interactions API (matches training/generate_yamaha_tiles.py) first,
        # then fall back to standard google-genai `client.models.generate_content`.
        for attempt in range(2):
            try:
                if hasattr(client, "interactions"):
                    inter = client.interactions.create(
                        model=self.model,
                        input=[
                            {"type": "text", "text": prompt_text},
                            {"type": "image", "data": b64, "mime_type": "image/png"},
                        ],
                        generation_config={"thinking_level": self.thinking_level},
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema_cls.model_json_schema(),
                        },
                        store=False,
                    )
                    parsed = schema_cls.model_validate_json(inter.output_text)
                    return dict(parsed.model_dump())
                break
            except Exception as exc:
                logger.debug("Gemini interactions call attempt %d failed: %s", attempt + 1, exc)
                if attempt == 0:
                    time.sleep(1.5)

        try:
            from google.genai import types

            resp = client.models.generate_content(
                model=self.model,
                contents=[
                    prompt_text,
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.0,
                ),
            )
            parsed = schema_cls.model_validate_json(resp.text)
            return dict(parsed.model_dump())
        except Exception as exc:
            logger.warning("Gemini teacher call failed (offline_skipped): %s", exc)
            self.teacher_status = "offline_skipped"
            return None

    def verify_hard_crop(
        self,
        crop_image: Union[np.ndarray, Path, str],
        crop_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Verify a zoomed 160x160 hard component/OCR crop via SHA-256-cached
        Gemini Teacher (or injected `teacher_fn`).

        Returns structured JSON:
          `{comp_type, refdes, value, part_number, has_plus_mark, plus_side,
            is_variable, confidence, teacher_status, cached}`
        """
        meta = dict(crop_meta or {})
        png_bytes = _prepare_crop_160_png(crop_image, target_size=160)
        cache_ctx = {
            "kind": meta.get("kind", ""),
            "comp_type": meta.get("comp_type", ""),
            "predicted_refdes": meta.get("predicted_refdes", ""),
            "predicted_value": meta.get("predicted_value", ""),
        }
        cache_key = self._compute_cache_key("verify_hard_crop", png_bytes, cache_ctx)

        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        offline_default: Dict[str, Any] = {
            "teacher_status": "offline_skipped",
            "cached": False,
            "cache_key": cache_key,
            "comp_type": None,
            "refdes": "",
            "value": "",
            "part_number": "",
            "has_plus_mark": False,
            "plus_side": "",
            "is_variable": False,
            "confidence": 0.0,
        }

        if self.dry_run:
            self.teacher_status = "offline_skipped"
            return offline_default

        if self.calls_used >= self.max_calls_per_run:
            self.teacher_status = "budget_exhausted"
            out = dict(offline_default)
            out["teacher_status"] = "budget_exhausted"
            return out

        raw_result: Optional[Dict[str, Any]] = None
        if self.teacher_fn is not None:
            try:
                self.calls_used += 1
                raw_result = self._invoke_teacher_fn("verify_hard_crop", png_bytes, meta)
            except Exception as exc:
                logger.warning("Custom teacher_fn failed on verify_hard_crop: %s", exc)
                self.teacher_status = "offline_skipped"
                return offline_default
        else:
            client = self._get_client()
            if client is None:
                return offline_default
            prompt = (
                "You are auditing a zoomed 160x160 crop from a vintage electronics schematic.\n"
                f"Context hint: kind={meta.get('kind', '')}, student_type={meta.get('comp_type', '')}, "
                f"student_refdes={meta.get('predicted_refdes', '')}, student_value={meta.get('predicted_value', '')}.\n"
                "Identify the centered component's exact class (`comp_type`), any clearly printed RefDes "
                "(do NOT guess or invent unprinted numbers), nominal value, semiconductor/IC part number, "
                "whether a capacitor '+' polarity mark is printed and on which side (T/B/L/R), and whether "
                "it is a variable resistor (`varres`) or variable capacitor (`varcap`). Return strict JSON."
            )
            self.calls_used += 1
            raw_result = self._call_gemini_structured(prompt, png_bytes, HardCropVerificationSchema)
            if raw_result is None:
                return offline_default

        ctype = _norm_cls(raw_result.get("comp_type"))
        if ctype in ("", "none", "null"):
            ctype_out: Optional[str] = None
        else:
            ctype_out = ctype

        is_var = bool(raw_result.get("is_variable", False)) or ctype_out in ("varres", "varcap")
        if is_var and ctype_out == "res":
            ctype_out = "varres"
        elif is_var and ctype_out in ("cap", "polcap"):
            ctype_out = "varcap"

        normalized: Dict[str, Any] = {
            "teacher_status": "ok",
            "cached": False,
            "cache_key": cache_key,
            "comp_type": ctype_out,
            "refdes": str(raw_result.get("refdes") or "").strip(),
            "value": str(raw_result.get("value") or "").strip(),
            "part_number": str(raw_result.get("part_number") or "").strip(),
            "has_plus_mark": bool(raw_result.get("has_plus_mark", False)),
            "plus_side": str(raw_result.get("plus_side") or "").strip().upper()[:1],
            "is_variable": is_var,
            "confidence": round(max(0.0, min(1.0, float(raw_result.get("confidence", 0.85) or 0.0))), 4),
        }
        self.teacher_status = "ok"
        self._write_cache(cache_key, normalized)
        return normalized

    def audit_hard_tile(
        self,
        tile_image: Union[np.ndarray, Path, str],
        tile_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Audit a flagged high-anomaly tile via SHA-256-cached Gemini Teacher
        (or injected `teacher_fn`), returning a structured object list with
        0..1000 normalized bounding boxes.
        """
        meta = dict(tile_meta or {})
        png_bytes = _encode_png_bytes(tile_image)
        cache_ctx = {"tile_id": meta.get("tile_id", "")}
        cache_key = self._compute_cache_key("audit_hard_tile", png_bytes, cache_ctx)

        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        offline_default: Dict[str, Any] = {
            "teacher_status": "offline_skipped",
            "cached": False,
            "cache_key": cache_key,
            "summary": "",
            "objects": [],
        }

        if self.dry_run:
            self.teacher_status = "offline_skipped"
            return offline_default

        if self.calls_used >= self.max_calls_per_run:
            self.teacher_status = "budget_exhausted"
            out = dict(offline_default)
            out["teacher_status"] = "budget_exhausted"
            return out

        raw_result: Optional[Dict[str, Any]] = None
        if self.teacher_fn is not None:
            try:
                self.calls_used += 1
                raw_result = self._invoke_teacher_fn("audit_hard_tile", png_bytes, meta)
            except Exception as exc:
                logger.warning("Custom teacher_fn failed on audit_hard_tile: %s", exc)
                self.teacher_status = "offline_skipped"
                return offline_default
        else:
            client = self._get_client()
            if client is None:
                return offline_default
            prompt = (
                "You are auditing a vintage analog schematic tile. Detect EVERY visible electronic "
                "component symbol with tight 0..1000 normalized bounding boxes [ymin, xmin, ymax, xmax].\n"
                "Use exact classes: res, varres, cap, polcap, varcap, ind, transformer, antenna, "
                "diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, ic, voltage, gnd, cap_plus.\n"
                "Record visible printed refdes (never invent unprinted numbers), nominal value, "
                "part_number, and has_plus_mark/plus_side for polarized capacitors. Return strict JSON."
            )
            self.calls_used += 1
            raw_result = self._call_gemini_structured(prompt, png_bytes, HardTileAuditSchema)
            if raw_result is None:
                return offline_default

        clean_objs: List[Dict[str, Any]] = []
        for obj in raw_result.get("objects") or ():
            if not isinstance(obj, dict):
                continue
            cls_name = _norm_cls(obj.get("cls") or obj.get("comp_type"))
            if not cls_name:
                continue
            try:
                ymin = int(round(float(obj["ymin"])))
                xmin = int(round(float(obj["xmin"])))
                ymax = int(round(float(obj["ymax"])))
                xmax = int(round(float(obj["xmax"])))
            except (KeyError, TypeError, ValueError):
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            clean_objs.append({
                "cls": cls_name,
                "ymin": max(0, min(1000, ymin)),
                "xmin": max(0, min(1000, xmin)),
                "ymax": max(0, min(1000, ymax)),
                "xmax": max(0, min(1000, xmax)),
                "refdes": str(obj.get("refdes") or "").strip(),
                "value": str(obj.get("value") or "").strip(),
                "part_number": str(obj.get("part_number") or "").strip(),
                "has_plus_mark": bool(obj.get("has_plus_mark", False)),
                "plus_side": str(obj.get("plus_side") or "").strip().upper()[:1],
                "confidence": round(max(0.0, min(1.0, float(obj.get("confidence", 0.85) or 0.0))), 4),
            })

        normalized = {
            "teacher_status": "ok",
            "cached": False,
            "cache_key": cache_key,
            "summary": str(raw_result.get("summary") or "").strip(),
            "objects": clean_objs,
        }
        self.teacher_status = "ok"
        self._write_cache(cache_key, normalized)
        return normalized

    def verify_hard_negative_tile(
        self,
        tile_image: Union[np.ndarray, Path, str],
        tile_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Confirm whether a candidate margin/table/legend/3D-package tile is a
        TRUE non-circuit hard negative (`is_non_circuit=True` and
        `real_circuit_component_count == 0`), using SHA-256 disk caching and
        the per-run API budget.
        """
        meta = dict(tile_meta or {})
        png_bytes = _encode_png_bytes(tile_image)
        cache_ctx = {
            "brand": meta.get("brand", ""),
            "region_type": meta.get("region_type", ""),
            "pixel_bbox": meta.get("pixel_bbox"),
        }
        cache_key = self._compute_cache_key("verify_hard_negative_tile", png_bytes, cache_ctx)

        cached = self._read_cache(cache_key)
        if cached is not None:
            return cached

        offline_default: Dict[str, Any] = {
            "teacher_status": "offline_skipped",
            "cached": False,
            "cache_key": cache_key,
            "is_non_circuit": False,
            "region_type": "unknown",
            "real_circuit_component_count": -1,
            "reason": "",
        }

        if self.dry_run:
            self.teacher_status = "offline_skipped"
            return offline_default

        if self.calls_used >= self.max_calls_per_run:
            self.teacher_status = "budget_exhausted"
            out = dict(offline_default)
            out["teacher_status"] = "budget_exhausted"
            return out

        raw_result: Optional[Dict[str, Any]] = None
        if self.teacher_fn is not None:
            try:
                self.calls_used += 1
                raw_result = self._invoke_teacher_fn("verify_hard_negative_tile", png_bytes, meta)
            except Exception as exc:
                logger.warning("Custom teacher_fn failed on verify_hard_negative_tile: %s", exc)
                self.teacher_status = "offline_skipped"
                return offline_default
        else:
            client = self._get_client()
            if client is None:
                return offline_default
            prompt = (
                "You are auditing a candidate HARD-NEGATIVE training tile cropped from a vintage electronics "
                "service manual schematic.\n"
                "Determine strictly whether this tile contains ZERO real wired schematic circuit components "
                "(resistors, capacitors, diodes, transistors, ICs, coils, transformers wired in a circuit).\n"
                "Valid non-circuit hard negatives include: title banners, text notes blocks, switch position tables, "
                "fuse/resistor/capacitor legend tables, 3D semiconductor/IC package pinout drawings (e.g. TO-92 / DIP "
                "outline illustrations), wire color legends, speaker/terminal connector blocks, and sheet border frames.\n"
                "Note: 3D physical package pinout drawings and legend symbol tables are NOT real wired circuit components "
                "(set is_non_circuit=true, real_circuit_component_count=0). If ANY real wired schematic resistor/capacitor/"
                "transistor/IC/diode/coil appears in a circuit diagram, set is_non_circuit=false and report its count.\n"
                "Return strict JSON."
            )
            self.calls_used += 1
            raw_result = self._call_gemini_structured(prompt, png_bytes, HardNegativeAuditSchema)
            if raw_result is None:
                return offline_default

        normalized = {
            "teacher_status": "ok",
            "cached": False,
            "cache_key": cache_key,
            "is_non_circuit": bool(raw_result.get("is_non_circuit", False)),
            "region_type": str(raw_result.get("region_type") or "unknown").strip().lower(),
            "real_circuit_component_count": int(raw_result.get("real_circuit_component_count", 0) or 0),
            "reason": str(raw_result.get("reason") or "").strip(),
        }
        self.teacher_status = "ok"
        self._write_cache(cache_key, normalized)
        return normalized

    def distill_mined_tiles(
        self,
        staging_root: Optional[Path] = None,
        *,
        max_tiles: int = 24,
        max_crops_per_tile: int = 2,
        run_pixel_verifiers: bool = True,
        max_teacher_tiles: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run selective budget-capped Teacher distillation + strict multi-signal
        Consensus Gate over ranked tiles in `staging_root/mined_tiles/`.

        Prioritizes live Gemini Teacher calls for tiles containing rare classes
        (`varres`/`varcap`/`zener`/`transformer`/`opamp`), `cap_plus` marks,
        unlabeled components near OCR tokens, and highest anomaly scores, while
        running deterministic offline Physics + Pixel-Verifier + OCR
        Self-Consensus on all remaining mined tiles.
        """
        stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
        mined_dir = stage_dir / "mined_tiles"
        ranking_path = mined_dir / "ranking.json"

        tile_entries: List[Dict[str, Any]] = []
        if ranking_path.is_file():
            try:
                ranking = json.loads(ranking_path.read_text(encoding="utf-8"))
                tile_entries = list(ranking.get("tiles") or [])
            except Exception:
                tile_entries = []
        if not tile_entries and mined_dir.is_dir():
            for mp in sorted(mined_dir.glob("*.meta.json")):
                tile_entries.append({"meta_path": str(mp)})

        # Prioritize tiles with rare classes, cap_plus, unlabeled_near_ocr, and high anomaly score
        def _teacher_priority(entry: Dict[str, Any]) -> Tuple[float, str]:
            score = float(entry.get("anomaly_score", 0.0) or 0.0)
            rare = int(entry.get("rare_class_count", 0) or 0)
            cplus = int(entry.get("cap_plus_marks", 0) or 0)
            unlab = int(entry.get("unlabeled_near_ocr", 0) or 0)
            prio = score + 0.12 * min(rare, 4) + 0.08 * min(cplus, 4) + 0.10 * min(unlab, 3)
            return (-prio, str(entry.get("tile_id") or entry.get("meta_path") or ""))

        tile_entries.sort(key=_teacher_priority)

        accepted_tiles: List[str] = []
        quarantined_tiles: List[str] = []
        total_ocr_crops_accepted = 0
        total_cap_plus_converted = 0
        teacher_audited_tiles = 0
        per_tile_results: List[Dict[str, Any]] = []

        for entry in tile_entries[: max(1, int(max_tiles))]:
            mp = Path(str(entry.get("meta_path") or ""))
            if not mp.is_file():
                continue
            try:
                tm = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue

            tile_id = str(tm.get("tile_id") or mp.stem.replace(".meta", ""))
            img_path = Path(str(tm.get("image_path") or ""))
            if not img_path.is_file():
                img_path = mined_dir / f"{tile_id}.png"
            if not img_path.is_file():
                continue

            needs_teacher = bool(tm.get("needs_teacher", False))
            teacher_audit: Optional[Dict[str, Any]] = None
            crop_verifs: List[Dict[str, Any]] = []

            allow_teacher_for_tile = (
                needs_teacher
                and not self.dry_run
                and self.teacher_status not in ("offline_skipped", "budget_exhausted")
                and (max_teacher_tiles is None or teacher_audited_tiles < int(max_teacher_tiles))
            )

            if allow_teacher_for_tile:
                # Prioritize ocr_refdes (unlabeled near OCR / low-conf), symbol_ambiguous, cap_plus_neg
                def _crop_prio(hc: Dict[str, Any]) -> Tuple[int, float]:
                    k = str(hc.get("kind") or "")
                    rank = {"ocr_refdes": 0, "symbol_ambiguous": 1, "cap_plus_neg": 2, "unconnected_pin": 3}.get(k, 4)
                    return (rank, -float(hc.get("severity", 0.0) or 0.0))

                hard_crops = [
                    hc for hc in (tm.get("hard_crop_records") or [])
                    if isinstance(hc, dict) and hc.get("kind") != "rare_class"
                ]
                hard_crops.sort(key=_crop_prio)

                # 1. Verify top critical hard crops first (cheaper, zoomed 160x160)
                for hc in hard_crops[: max(0, int(max_crops_per_tile))]:
                    cpath = Path(str(hc.get("crop_path") or ""))
                    if not cpath.is_file():
                        continue
                    ver = self.verify_hard_crop(cpath, hc)
                    crop_verifs.append({
                        **ver,
                        "crop_id": hc.get("crop_id"),
                        "component_id": hc.get("component_id"),
                        "bbox": hc.get("bbox"),
                        "kind": hc.get("kind"),
                        "nearby_ocr_bbox": hc.get("nearby_ocr_bbox"),
                        "nearby_ocr_text": hc.get("nearby_ocr_text"),
                    })
                    if ver.get("teacher_status") in ("offline_skipped", "budget_exhausted"):
                        break

                # 2. Full tile audit if teacher is active and budget remains
                if self.teacher_status not in ("offline_skipped", "budget_exhausted"):
                    teacher_audit = self.audit_hard_tile(img_path, {"tile_id": tile_id})
                    if teacher_audit.get("teacher_status") == "ok":
                        teacher_audited_tiles += 1

            source_meta = {
                "brand": tm.get("brand"),
                "source_filename": tm.get("source_filename"),
                "source_schematic": tm.get("source_schematic"),
                "source_sha256": tm.get("source_sha256"),
                "tile_image_sha256": tm.get("tile_image_sha256"),
                "tile_bbox": tm.get("tile_bbox"),
                "pixel_bbox": tm.get("pixel_bbox"),
            }

            gate_res = apply_consensus_gate(
                tile_id=tile_id,
                tile_image=img_path,
                student_components=tm.get("components") or [],
                staging_root=stage_dir,
                teacher_audit=teacher_audit,
                crop_verifications=crop_verifs,
                erc_summary=tm.get("erc_summary"),
                ocr_tokens=tm.get("ocr_tokens") or [],
                plus_marks=tm.get("plus_marks") or [],
                junctions=tm.get("junctions") or [],
                crossings=tm.get("crossings") or [],
                anomaly_report=tm.get("anomaly_report"),
                source_meta=source_meta,
                run_pixel_verifiers=run_pixel_verifiers,
            )

            if gate_res["accepted"]:
                accepted_tiles.append(tile_id)
            else:
                quarantined_tiles.append(tile_id)
            total_ocr_crops_accepted += int(gate_res.get("accepted_ocr_crops", 0))
            total_cap_plus_converted += int(gate_res.get("cap_plus_junctions_converted", 0))
            per_tile_results.append({
                "tile_id": tile_id,
                "brand": tm.get("brand", "unknown"),
                "status": gate_res["status"],
                "accepted": gate_res["accepted"],
                "consensus_mode": gate_res["consensus_mode"],
                "accepted_components": gate_res["counts"]["accepted_components"],
                "disputed_components": gate_res["counts"]["disputed_components"],
                "cap_plus_junctions_converted": gate_res["cap_plus_junctions_converted"],
                "accepted_ocr_crops": gate_res["accepted_ocr_crops"],
                "quarantine_reasons": gate_res.get("quarantine_reasons", []),
            })

        return {
            "staging_root": str(stage_dir),
            "teacher_status": self.teacher_status,
            "calls_used": self.calls_used,
            "max_calls_per_run": self.max_calls_per_run,
            "cache_hits": self.cache_hits,
            "teacher_audited_tiles": teacher_audited_tiles,
            "tiles_processed": len(per_tile_results),
            "accepted_tiles_count": len(accepted_tiles),
            "quarantined_tiles_count": len(quarantined_tiles),
            "accepted_tiles": accepted_tiles,
            "quarantined_tiles": quarantined_tiles,
            "total_ocr_crops_accepted": total_ocr_crops_accepted,
            "total_cap_plus_junctions_converted": total_cap_plus_converted,
            "results": per_tile_results,
        }


# ---------------------------------------------------------------------------
# Strict Zero-HITL Multi-Signal Consensus Gate
# ---------------------------------------------------------------------------

def _pixel_verifier_supports(
    cls_name: str,
    pv_entry: Optional[Dict[str, Any]],
    comp: Optional[Dict[str, Any]] = None,
) -> bool:
    norm_c = _norm_cls(cls_name)
    pv = pv_entry or {}
    c = comp or {}
    if norm_c == "varres":
        return bool(pv.get("verified_varres")) or bool(c.get("variable_symbol"))
    if norm_c == "varcap":
        return bool(pv.get("verified_varcap")) or bool(c.get("variable_symbol"))
    if norm_c in ("polcap", "cap_plus"):
        return bool(pv.get("verified_plus_mark")) or bool(c.get("plus_mark")) or pv.get("diode_verdict") == "polcap"
    if norm_c == "diode":
        return pv.get("diode_verdict") in ("diode", "zener") or str(c.get("pixel_diode_verdict") or "") == "diode"
    if norm_c == "zener":
        return pv.get("diode_verdict") == "zener" or str(c.get("pixel_diode_verdict") or "") == "zener"
    return False


def _token_similar_to_teacher(ocr_text: str, teacher_text: str, kind: str) -> bool:
    """Check if a low-conf/misread OCR token bbox plausibly corresponds to Teacher's verified reading."""
    o = re.sub(r"[^A-Za-z0-9./+-]+", "", str(ocr_text or "").upper())
    t = re.sub(r"[^A-Za-z0-9./+-]+", "", str(teacher_text or "").upper())
    if not o or not t:
        return False
    if o == t:
        return True
    if kind == "refdes":
        # Same leading RefDes letter(s) or digits overlap (e.g. OCR 'R5' vs Teacher 'R57', or '57' vs 'R57')
        if o[0] == t[0] and (o in t or t in o):
            return True
        o_digs = re.sub(r"\D+", "", o)
        t_digs = re.sub(r"\D+", "", t)
        if o_digs and t_digs and (o_digs == t_digs or (len(o_digs) >= 2 and o_digs in t_digs)):
            return True
        return False
    # For value/part_number, require substantial character overlap
    if len(o) >= 2 and (o in t or t in o):
        return True
    common = sum(1 for ch in set(o) if ch in set(t))
    return common >= max(2, int(round(0.60 * min(len(set(o)), len(set(t))))))


def _save_consensus_ocr_crops(
    *,
    tile_id: str,
    tile_gray: np.ndarray,
    accepted_comps: Sequence[Dict[str, Any]],
    ocr_tokens: Sequence[Dict[str, Any]],
    staging_root: Path,
    source_meta: Optional[Dict[str, Any]] = None,
) -> int:
    """Save consensus-verified & Teacher-corroborated OCR crops into `staging_root/accepted_ocr/`."""
    out_dir = staging_root / "accepted_ocr"
    manifest_path = out_dir / "manifest.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ih, iw = tile_gray.shape[:2]
    smeta = dict(source_meta or {})
    brand = str(smeta.get("brand") or "staged").lower()
    src_sch = str(smeta.get("source_schematic") or smeta.get("source_filename") or "")
    parent_pbb = smeta.get("pixel_bbox")

    existing: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if rec.get("crop_id"):
                    existing[str(rec["crop_id"])] = rec
            except Exception:
                continue

    added = 0
    for c_idx, comp in enumerate(accepted_comps, start=1):
        cbb = comp.get("bbox")
        if not isinstance(cbb, (list, tuple)) or len(cbb) != 4:
            continue
        reason = str(comp.get("consensus_reason") or "")
        is_teacher_verified = "teacher" in reason.lower()
        for field_name, kind in (("refdes", "refdes"), ("part_number", "part_number"), ("value", "value")):
            target_text = str(comp.get(field_name) or "").strip()
            if not target_text or not _is_valid_ocr_label(target_text, kind):
                continue
            # Avoid duplicating semiconductor/IC part_number under both part_number and value
            if kind == "value" and comp.get("part_number") and target_text.upper() == str(comp.get("part_number")).strip().upper():
                continue

            # 1. Exact verbatim OCR token match near component (guaranteed printed text == label!)
            best_tok: Optional[Dict[str, Any]] = None
            best_d = 110.0
            matched_via_rescue = False
            for tok in ocr_tokens or ():
                if not isinstance(tok, dict):
                    continue
                tbb = tok.get("bbox")
                if not isinstance(tbb, (list, tuple)) or len(tbb) != 4:
                    continue
                ttext = str(tok.get("text") or "").strip()
                if ttext.upper() != target_text.upper():
                    continue
                d = _bbox_edge_dist_xywh(cbb, tbb)
                if d < best_d:
                    best_d = d
                    best_tok = tok

            # 2. High-value Teacher rescue for refdes/part_number ONLY when Teacher directly
            # read the printed label from image pixels (never use SPICE-normalized comp['value']!).
            teacher_raw_text = str(comp.get(f"teacher_{field_name}") or "").strip()
            if (
                best_tok is None
                and is_teacher_verified
                and kind in ("refdes", "part_number")
                and teacher_raw_text
                and _is_valid_ocr_label(teacher_raw_text, kind)
                and float(comp.get("confidence", 0.0) or 0.0) >= 0.72
            ):
                best_d = 68.0
                for tok in ocr_tokens or ():
                    if not isinstance(tok, dict):
                        continue
                    tbb = tok.get("bbox")
                    if not isinstance(tbb, (list, tuple)) or len(tbb) != 4:
                        continue
                    ttext = str(tok.get("text") or "").strip()
                    if not _token_similar_to_teacher(ttext, teacher_raw_text, kind):
                        continue
                    d = _bbox_edge_dist_xywh(cbb, tbb)
                    if d < best_d:
                        best_d = d
                        best_tok = tok
                        target_text = teacher_raw_text
                        matched_via_rescue = True

            if best_tok is None:
                continue

            tx, ty, tw, th = [int(round(float(v))) for v in best_tok["bbox"]]
            if tw < 6 or th < 6:
                continue
            pad = 4
            x0, y0 = max(0, tx - pad), max(0, ty - pad)
            x1, y1 = min(iw, tx + tw + pad), min(ih, ty + th + pad)
            patch = tile_gray[y0:y1, x0:x1]
            if patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
                continue

            direction = str(best_tok.get("direction") or "H").upper()
            raw_text = str(best_tok.get("raw_text") or best_tok.get("text") or target_text)
            has_sub = (kind == "refdes") and _detect_lowered_subscript(patch, target_text, raw_text, direction)

            if direction == "V" and patch.shape[0] > patch.shape[1] * 1.15:
                patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
            elif direction == "V_DOWN" and patch.shape[0] > patch.shape[1] * 1.15:
                patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)

            crop_id = f"{tile_id}_cons_{kind}_{c_idx:03d}"
            png_file = out_dir / f"{crop_id}.png"
            json_file = out_dir / f"{crop_id}.json"
            if not cv2.imwrite(str(png_file), patch):
                continue

            norm_text = target_text.upper() if kind in ("refdes", "part_number") else target_text
            rec = {
                "crop_id": crop_id,
                "text": norm_text,
                "label": norm_text,
                "kind": kind,
                "category": kind,
                "brand": brand,
                "tile_id": tile_id,
                "source_id": tile_id,
                "source_schematic": src_sch,
                "parent_pixel_bbox": parent_pbb,
                "comp_type": comp["type"],
                "component_id": comp.get("id"),
                "image_path": str(png_file),
                "bbox": [tx, ty, tw, th],
                "direction": direction,
                "orientation": direction,
                "has_subscript": has_sub,
                "ocr_score": round(float(best_tok.get("score", 0.0) or 0.0), 4),
                "confidence": round(float(comp.get("confidence", 0.85)), 4),
                "teacher_verified": is_teacher_verified,
                "consensus_reason": (f"teacher_ocr_rescue:{reason}" if matched_via_rescue else reason),
                "created_at": _utc_now_iso(),
            }
            _write_json_atomic(json_file, rec)
            if crop_id not in existing:
                added += 1
            existing[crop_id] = rec

    tmp_m = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for cid in sorted(existing.keys()):
            f.write(json.dumps(existing[cid]) + "\n")
    os.replace(tmp_m, manifest_path)
    return added


def apply_consensus_gate(
    *,
    tile_id: str,
    tile_image: Union[np.ndarray, Path, str],
    student_components: Sequence[Dict[str, Any]],
    staging_root: Optional[Path] = None,
    teacher_audit: Optional[Dict[str, Any]] = None,
    crop_verifications: Optional[Sequence[Dict[str, Any]]] = None,
    erc_summary: Optional[Dict[str, Any]] = None,
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
    plus_marks: Optional[Sequence[Dict[str, Any]]] = None,
    junctions: Optional[Sequence[Dict[str, Any]]] = None,
    crossings: Optional[Sequence[Dict[str, Any]]] = None,
    anomaly_report: Optional[Dict[str, Any]] = None,
    source_meta: Optional[Dict[str, Any]] = None,
    run_pixel_verifiers: bool = True,
    iou_threshold: float = 0.45,
    offline_min_conf: float = 0.72,
) -> Dict[str, Any]:
    """
    Strict Zero-HITL Multi-Signal Consensus Gate.

    Accepts a tile/crop into `staging_root/accepted/` (YOLO 23-class `.txt` +
    image + meta) and `staging_root/accepted_ocr/` ONLY when multi-signal
    consensus holds:
      1. Teacher + Student agree on class family (`IoU >= 0.45`), OR
      2. Teacher is independently corroborated by local pixel verifiers
         (`variable_passive_detector`, `cap_polarity_detector`, `diode_verifier`)
         or Layer-2 OCR (`VR*`/`VC*`/`TC*`/`ZD*`/known part number), OR
      3. Offline high-certainty Physics + OCR Self-Consensus (`ERC errors == 0`,
         `unconnected_pins == 0`, `confidence >= 0.72` + verified OCR RefDes &
         value or verified `cap_plus` / `variable_symbol`).

    Automatically converts any YOLO `junction`/`crossing` overlapping a verified
    `cap_plus` into a `cap_plus` (class 22) positive + junction hard negative!

    Quarantines disputed/ambiguous examples into `staging_root/quarantine/` —
    NEVER injects unverified noisy labels into training!
    """
    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    acc_img_dir = stage_dir / "accepted" / "images"
    acc_lbl_dir = stage_dir / "accepted" / "labels"
    acc_meta_dir = stage_dir / "accepted" / "meta"
    quarantine_dir = stage_dir / "quarantine"

    tile_bgr = _load_image_bgr(tile_image)
    tile_gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    ih, iw = tile_bgr.shape[:2]

    # Normalize student components
    s_comps: List[Dict[str, Any]] = []
    for idx, c in enumerate(student_components or (), start=1):
        if not isinstance(c, dict):
            continue
        bb = c.get("bbox") or c.get("source_bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        s_comps.append({
            **c,
            "id": str(c.get("id") or f"c{idx}"),
            "type": _norm_cls(c.get("type") or c.get("comp_type")),
            "bbox": [int(round(float(v))) for v in bb],
            "confidence": float(c.get("confidence", 0.0) or 0.0),
            "refdes": str(c.get("refdes") or "").strip(),
            "value": str(c.get("value") or "").strip(),
            "part_number": str(c.get("part_number") or "").strip(),
            "ports": list(c.get("ports") or []),
        })

    # Run deterministic local pixel verifiers (works 100% offline!)
    pv_bundle = (
        run_pixel_verifiers_on_tile(tile_bgr, s_comps)
        if run_pixel_verifiers and s_comps
        else {"by_comp_id": {}, "plus_marks": []}
    )
    pv_by_id: Dict[str, Dict[str, Any]] = pv_bundle["by_comp_id"]

    # Determine ERC cleanliness (with border-cut awareness for cropped sub-tiles)
    erc = dict(erc_summary or {})
    anom_counts = (anomaly_report or {}).get("counts") or {}
    erc_errors = int(erc.get("error_count", anom_counts.get("erc_errors", 0)) or 0)
    unconnected_pins = int(
        (erc.get("issue_codes") or {}).get("UNCONNECTED_PIN", anom_counts.get("unconnected_pins", 0)) or 0
    )
    shorted_comps = int(
        (erc.get("issue_codes") or {}).get("SHORTED_COMPONENT", anom_counts.get("shorted_components", 0)) or 0
    )
    erc_bad_ids = set(str(x) for x in (erc.get("unconnected_comp_ids") or ()) if x)
    comp_by_id = {c["id"]: c for c in s_comps}
    smeta = dict(source_meta or {})

    def _is_near_tile_edge(bb: Sequence[int], margin: int = 26) -> bool:
        bx, by, bw, bh = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
        return bx <= margin or by <= margin or (bx + bw) >= (iw - margin) or (by + bh) >= (ih - margin)

    only_border_unconnected = (
        shorted_comps == 0
        and bool(smeta.get("tile_bbox"))
        and bool(erc_bad_ids)
        and all(cid in comp_by_id and _is_near_tile_edge(comp_by_id[cid]["bbox"]) for cid in erc_bad_ids)
    )
    physics_clean = (erc_errors == 0 and unconnected_pins == 0 and shorted_comps == 0) or only_border_unconnected

    # Index crop verifications by component_id and bbox
    crop_ver_by_comp: Dict[str, Dict[str, Any]] = {}
    crop_ver_list: List[Dict[str, Any]] = []
    for cv_item in crop_verifications or ():
        if not isinstance(cv_item, dict) or cv_item.get("teacher_status") != "ok":
            continue
        crop_ver_list.append(cv_item)
        if cv_item.get("component_id"):
            crop_ver_by_comp[str(cv_item["component_id"])] = cv_item

    # Parse Teacher tile audit objects into pixel bboxes
    teacher_active = bool(teacher_audit and teacher_audit.get("teacher_status") == "ok")
    t_objs: List[Dict[str, Any]] = []
    if teacher_active:
        for t_idx, obj in enumerate(teacher_audit.get("objects") or (), start=1):  # type: ignore[union-attr]
            if not isinstance(obj, dict):
                continue
            bb = _norm1000_to_xywh(obj, iw, ih)
            if bb is None:
                continue
            t_objs.append({
                "idx": t_idx,
                "cls": _norm_cls(obj.get("cls")),
                "bbox": bb,
                "refdes": str(obj.get("refdes") or "").strip(),
                "value": str(obj.get("value") or "").strip(),
                "part_number": str(obj.get("part_number") or "").strip(),
                "has_plus_mark": bool(obj.get("has_plus_mark", False)),
                "plus_side": str(obj.get("plus_side") or "").strip().upper()[:1],
                "confidence": float(obj.get("confidence", 0.85) or 0.85),
                "matched": False,
            })

    accepted_comps: List[Dict[str, Any]] = []
    disputed_items: List[Dict[str, Any]] = []
    unverified_items: List[Dict[str, Any]] = []
    verified_plus_marks: List[Dict[str, Any]] = []
    seen_plus_pts: List[Tuple[float, float]] = []

    def _register_plus_mark(pm_dict: Dict[str, Any]) -> None:
        pbb = pm_dict.get("bbox")
        if not isinstance(pbb, (list, tuple)) or len(pbb) != 4:
            if "x" in pm_dict and "y" in pm_dict:
                px, py = float(pm_dict["x"]), float(pm_dict["y"])
                pbb = [int(round(px - 8)), int(round(py - 8)), 16, 16]
            else:
                return
        px = float(pm_dict.get("x", float(pbb[0]) + 0.5 * float(pbb[2])))
        py = float(pm_dict.get("y", float(pbb[1]) + 0.5 * float(pbb[3])))
        if any(math.hypot(px - ox, py - oy) <= 10.0 for ox, oy in seen_plus_pts):
            return
        seen_plus_pts.append((px, py))
        verified_plus_marks.append({
            "x": round(px, 2),
            "y": round(py, 2),
            "bbox": [int(round(float(v))) for v in pbb],
            "side": str(pm_dict.get("side") or ""),
            "confidence": round(float(pm_dict.get("confidence", 0.9) or 0.9), 3),
            "source": str(pm_dict.get("source") or "consensus"),
        })

    # Seed verified plus marks from pixel verifier and input plus_marks
    for pm in pv_bundle.get("plus_marks") or ():
        _register_plus_mark(pm)
    for pm in plus_marks or ():
        if isinstance(pm, dict):
            _register_plus_mark(pm)

    # ------------------------------------------------------------------
    # Evaluate each Student component against Consensus Rules 1, 2, 3
    # ------------------------------------------------------------------
    for comp in s_comps:
        cid = comp["id"]
        s_cls = comp["type"]
        s_fam = _cls_family(s_cls)
        s_bb = comp["bbox"]
        pv = pv_by_id.get(cid) or {}

        # Match best Teacher tile object:
        #   - Primary: IoU >= iou_threshold (any class, so conflicts are caught cleanly)
        #   - Secondary (same class family ONLY): IoU >= 0.25 with close center or high
        #     intersection-over-min-area >= 0.55 (handles tight vs padded Gemini 0..1000 boxes)
        best_t: Optional[Dict[str, Any]] = None
        best_iou = 0.0
        for tobj in t_objs:
            if tobj["matched"]:
                continue
            iou = _bbox_iou_xywh(s_bb, tobj["bbox"])
            matched_box = iou >= iou_threshold
            if not matched_box and _cls_family(tobj["cls"]) == s_fam and s_fam:
                scx, scy = s_bb[0] + 0.5 * s_bb[2], s_bb[1] + 0.5 * s_bb[3]
                tbb = tobj["bbox"]
                tcx, tcy = tbb[0] + 0.5 * tbb[2], tbb[1] + 0.5 * tbb[3]
                cdist = math.hypot(scx - tcx, scy - tcy)
                max_dim = max(float(s_bb[2]), float(s_bb[3]), float(tbb[2]), float(tbb[3]), 1.0)
                ix0 = max(s_bb[0], tbb[0])
                iy0 = max(s_bb[1], tbb[1])
                ix1 = min(s_bb[0] + s_bb[2], tbb[0] + tbb[2])
                iy1 = min(s_bb[1] + s_bb[3], tbb[1] + tbb[3])
                inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                min_area = max(1, min(s_bb[2] * s_bb[3], tbb[2] * tbb[3]))
                iom = float(inter) / float(min_area)
                if (iou >= 0.24 and cdist <= 0.38 * max_dim) or (iom >= 0.55 and cdist <= 0.45 * max_dim):
                    matched_box = True
            if matched_box and iou > best_iou:
                best_iou = iou
                best_t = tobj

        # Also check crop-level Teacher verification if no tile match
        c_ver = crop_ver_by_comp.get(cid)
        if c_ver is None:
            for cv_item in crop_ver_list:
                cbb = cv_item.get("bbox")
                if isinstance(cbb, (list, tuple)) and len(cbb) == 4 and _bbox_iou_xywh(s_bb, cbb) >= iou_threshold:
                    c_ver = cv_item
                    break

        t_cls: Optional[str] = None
        t_ref = ""
        t_val = ""
        t_pn = ""
        t_plus = False
        t_plus_side = ""
        if best_t is not None:
            best_t["matched"] = True
            t_cls = best_t["cls"]
            t_ref = best_t["refdes"]
            t_val = best_t["value"]
            t_pn = best_t["part_number"]
            t_plus = best_t["has_plus_mark"]
            t_plus_side = best_t["plus_side"]
        elif c_ver is not None and c_ver.get("comp_type"):
            t_cls = _norm_cls(c_ver.get("comp_type"))
            t_ref = str(c_ver.get("refdes") or "")
            t_val = str(c_ver.get("value") or "")
            t_pn = str(c_ver.get("part_number") or "")
            t_plus = bool(c_ver.get("has_plus_mark", False))
            t_plus_side = str(c_ver.get("plus_side") or "")

        # --- Case 1 & 2: Teacher evaluated this component ---
        if t_cls is not None:
            t_fam = _cls_family(t_cls)
            if t_fam and t_fam == s_fam:
                # Path 1: Teacher + Student agree on class family
                final_cls = s_cls
                if t_cls == s_cls:
                    final_cls = s_cls
                elif s_cls in ("varres", "varcap") and t_cls in ("res", "cap"):
                    # Prevent Student varres/varcap false positives on plain res/cap:
                    # keep varres/varcap ONLY if local pixel verifier OR VR*/VC*/TC* OCR confirms it!
                    if _pixel_verifier_supports(s_cls, pv, comp) or _ocr_corroborates_class(s_bb, s_cls, ocr_tokens or ())[0]:
                        final_cls = s_cls
                    else:
                        final_cls = t_cls
                elif t_cls == "varres" and s_cls == "res":
                    # Upgrade res -> varres ONLY if corroborated by pixel verifier OR VR*/RV* OCR (never on plain R* refdes!)
                    if _pixel_verifier_supports("varres", pv, comp) or _ocr_corroborates_class(s_bb, "varres", ocr_tokens or ())[0]:
                        final_cls = "varres"
                    else:
                        final_cls = "res"
                elif t_cls == "varcap" and s_cls in ("cap", "polcap"):
                    # Upgrade cap -> varcap ONLY if corroborated by pixel verifier OR VC*/TC* OCR!
                    if _pixel_verifier_supports("varcap", pv, comp) or _ocr_corroborates_class(s_bb, "varcap", ocr_tokens or ())[0]:
                        final_cls = "varcap"
                    else:
                        final_cls = s_cls
                elif _pixel_verifier_supports(t_cls, pv, comp):
                    final_cls = t_cls
                elif _ocr_corroborates_class(s_bb, t_cls, ocr_tokens or ())[0]:
                    final_cls = t_cls
                elif _pixel_verifier_supports(s_cls, pv, comp):
                    final_cls = s_cls
                else:
                    # Prefer more specific subclass when Teacher is confident (>=0.80)
                    final_cls = t_cls if (best_t and best_t["confidence"] >= 0.80) or (c_ver and float(c_ver.get("confidence", 0)) >= 0.80) else s_cls

                final_ports = list(pv.get("updated_ports") or comp["ports"])
                # Merge OCR/Teacher text only when corroborated or consistent (NEVER invent auto-numbers!)
                t_conf = float(best_t["confidence"] if best_t else (c_ver.get("confidence", 0.0) if c_ver else 0.0))
                final_ref = comp["refdes"]
                if not final_ref and t_ref and _is_valid_ocr_label(t_ref, "refdes"):
                    if _ocr_corroborates_class(s_bb, final_cls, ocr_tokens or ())[0] or t_conf >= 0.86:
                        final_ref = t_ref
                if t_ref and comp["refdes"] and t_ref.upper() == comp["refdes"].upper():
                    final_ref = comp["refdes"]
                final_val = comp["value"] or (t_val if _is_valid_ocr_label(t_val, "value") else "")
                final_pn = comp["part_number"] or (t_pn if _is_valid_ocr_label(t_pn, "part_number") else "")

                if t_plus and pv.get("verified_plus_mark"):
                    _register_plus_mark(pv["verified_plus_mark"])

                accepted_comps.append({
                    **comp,
                    "type": final_cls,
                    "refdes": final_ref,
                    "value": final_val,
                    "part_number": final_pn,
                    "teacher_refdes": t_ref,
                    "teacher_value": t_val,
                    "teacher_part_number": t_pn,
                    "ports": final_ports,
                    "consensus_reason": f"teacher_student_family_agreement (iou={best_iou:.2f}, {s_cls}->{final_cls})",
                })
                continue

            # Teacher & Student DISAGREE on class family — accept ONLY if Teacher is
            # independently corroborated by local pixel verifier OR Layer-2 OCR!
            pv_ok = _pixel_verifier_supports(t_cls, pv, comp)
            ocr_ok, ocr_tok = _ocr_corroborates_class(s_bb, t_cls, ocr_tokens or ())
            if pv_ok or ocr_ok:
                corrob = "pixel_verifier" if pv_ok else f"layer2_ocr({ocr_tok.get('text', '') if ocr_tok else ''})"
                accepted_comps.append({
                    **comp,
                    "type": t_cls,
                    "refdes": t_ref or comp["refdes"],
                    "value": t_val or comp["value"],
                    "part_number": t_pn or comp["part_number"],
                    "ports": list(pv.get("updated_ports") or comp["ports"]),
                    "consensus_reason": f"teacher_corroborated_by_{corrob} ({s_cls}->{t_cls})",
                })
                continue

            # Uncorroborated Teacher vs Student disagreement => DISPUTED (quarantine!)
            disputed_items.append({
                "component_id": cid,
                "bbox": s_bb,
                "student_class": s_cls,
                "teacher_class": t_cls,
                "iou": round(best_iou, 3),
                "reason": f"Teacher ({t_cls}) and Student ({s_cls}) disagree on class family with no independent pixel/OCR corroboration",
            })
            continue

        # --- Case 3: No Teacher judgment on this component -> Offline High-Certainty Self-Consensus ---
        has_alt_conflict = bool(comp.get("vision_alt_class"))
        conf = float(comp["confidence"])
        comp_erc_clean = cid not in erc_bad_ids

        # Apply pixel-verifier upgrades when verified, and guard against unverified varres/varcap FPs
        resolved_cls = s_cls
        if pv.get("verified_varres") and s_cls in ("res", "varres"):
            resolved_cls = "varres"
        elif pv.get("verified_varcap") and s_cls in ("cap", "polcap", "varcap"):
            resolved_cls = "varcap"
        elif pv.get("verified_plus_mark") and s_cls in ("cap", "polcap"):
            resolved_cls = "polcap"
            _register_plus_mark(pv["verified_plus_mark"])
        elif s_cls in ("varres", "varcap"):
            # Offline guard: do NOT propagate Student varres/varcap unless corroborated by pixel verifier or VR*/VC*/TC* OCR
            if not _ocr_corroborates_class(s_bb, s_cls, ocr_tokens or ())[0]:
                resolved_cls = "res" if s_cls == "varres" else "cap"

        has_ref_and_val = bool(comp["refdes"]) and bool(comp["value"] or comp["part_number"])
        has_verified_ref_or_pn = bool(comp["refdes"] or comp["part_number"])
        ocr_match, _ = _ocr_corroborates_class(s_bb, resolved_cls, ocr_tokens or ())
        pv_support = _pixel_verifier_supports(resolved_cls, pv, comp)
        is_clean_gnd = resolved_cls == "gnd" and conf >= 0.80

        if (
            physics_clean
            and comp_erc_clean
            and not has_alt_conflict
            and conf >= float(offline_min_conf)
            and (
                (has_ref_and_val and (ocr_match or not ocr_tokens))
                or (has_verified_ref_or_pn and ocr_match and conf >= 0.82)
                or pv_support
                or is_clean_gnd
            )
        ):
            why = (
                "offline_physics_plus_ocr_consensus"
                if has_ref_and_val
                else ("offline_physics_plus_pixel_verifier" if pv_support else "offline_physics_clean_gnd")
            )
            accepted_comps.append({
                **comp,
                "type": resolved_cls,
                "ports": list(pv.get("updated_ports") or comp["ports"]),
                "consensus_reason": why,
            })
        else:
            unverified_items.append({
                "component_id": cid,
                "bbox": s_bb,
                "student_class": s_cls,
                "confidence": round(conf, 4),
                "physics_clean": physics_clean,
                "has_alt_conflict": has_alt_conflict,
                "reason": (
                    "failed_offline_self_consensus "
                    f"(physics_clean={physics_clean}, conf={conf:.2f}, refdes='{comp['refdes']}', value='{comp['value']}')"
                ),
            })

    # ------------------------------------------------------------------
    # Evaluate unmatched Teacher-only proposals (Path 2 or Dispute)
    # ------------------------------------------------------------------
    for tobj in t_objs:
        if tobj["matched"]:
            continue
        t_cls = tobj["cls"]
        t_bb = tobj["bbox"]
        if t_cls == "cap_plus":
            # Only accept Teacher cap_plus if near a verified polcap/cap
            near_cap = any(
                c["type"] in ("cap", "polcap") and _bbox_edge_dist_xywh(t_bb, c["bbox"]) <= 42.0
                for c in accepted_comps
            )
            if near_cap:
                _register_plus_mark({
                    "bbox": t_bb,
                    "side": tobj["plus_side"],
                    "confidence": tobj["confidence"],
                    "source": "teacher_near_accepted_cap",
                })
            continue

        ocr_ok, ocr_tok = _ocr_corroborates_class(t_bb, t_cls, ocr_tokens or ())
        # Check pixel verifier directly on Teacher-only box if diode/polcap/varres/varcap
        pv_ok = False
        if run_pixel_verifiers and t_cls in ("varres", "varcap", "polcap", "diode", "zener"):
            probe = run_pixel_verifiers_on_tile(
                tile_bgr,
                [{"id": f"t_{tobj['idx']}", "type": t_cls, "bbox": t_bb, "confidence": tobj["confidence"]}],
            )
            pv_ok = _pixel_verifier_supports(t_cls, probe["by_comp_id"].get(f"t_{tobj['idx']}"))

        if pv_ok or ocr_ok:
            corrob = "pixel_verifier" if pv_ok else f"layer2_ocr({ocr_tok.get('text', '') if ocr_tok else ''})"
            accepted_comps.append({
                "id": f"t_{tobj['idx']}",
                "type": t_cls,
                "bbox": t_bb,
                "confidence": tobj["confidence"],
                "refdes": tobj["refdes"],
                "value": tobj["value"],
                "part_number": tobj["part_number"],
                "ports": [],
                "consensus_reason": f"teacher_only_corroborated_by_{corrob}",
            })
        elif t_cls == "gnd" and tobj["confidence"] >= 0.80 and len(accepted_comps) >= 3:
            # Ground symbols never carry OCR labels; verify real ink exists inside Teacher's box
            gx, gy, gw, gh = [int(v) for v in t_bb]
            g_patch = tile_gray[max(0, gy) : min(ih, gy + gh), max(0, gx) : min(iw, gx + gw)]
            g_ink = int(np.count_nonzero(g_patch < 195)) if g_patch.size > 0 else 0
            g_ratio = float(g_ink) / float(max(1, g_patch.size))
            if g_ink >= 20 and 0.03 <= g_ratio <= 0.70:
                accepted_comps.append({
                    "id": f"t_{tobj['idx']}",
                    "type": "gnd",
                    "bbox": t_bb,
                    "confidence": tobj["confidence"],
                    "refdes": "",
                    "value": "",
                    "part_number": "",
                    "ports": [{"name": "p0", "x": round(gx + 0.5 * gw, 2), "y": round(float(gy), 2), "side": "T", "source": "teacher_gnd"}],
                    "consensus_reason": "teacher_only_corroborated_by_gnd_pixel_ink",
                })
            else:
                disputed_items.append({
                    "component_id": None,
                    "bbox": t_bb,
                    "student_class": None,
                    "teacher_class": t_cls,
                    "iou": 0.0,
                    "reason": "Teacher-only gnd failed ink verification",
                })
        else:
            # Skip heavily border-clipped Teacher-only stubs on multi-component cropped tiles
            # so a half-visible edge fragment never rejects an otherwise clean consensus tile.
            if len(accepted_comps) >= 4 and _is_near_tile_edge(t_bb, margin=14):
                continue
            disputed_items.append({
                "component_id": None,
                "bbox": t_bb,
                "student_class": None,
                "teacher_class": t_cls,
                "iou": 0.0,
                "reason": f"Teacher-only detection ({t_cls}) not matched by Student and not corroborated by pixel verifier or Layer-2 OCR",
            })

    # ------------------------------------------------------------------
    # Automatic cap_plus Positive + Junction/Crossing Hard Negative Conversion
    # ------------------------------------------------------------------
    converted_negatives: List[Dict[str, Any]] = []
    clean_junctions: List[Dict[str, Any]] = []
    clean_crossings: List[Dict[str, Any]] = []

    def _overlaps_cap_plus(pt_x: float, pt_y: float) -> Optional[Dict[str, Any]]:
        for pm in verified_plus_marks:
            px, py = float(pm["x"]), float(pm["y"])
            pbb = pm["bbox"]
            rad = max(16.0, 0.85 * max(float(pbb[2]), float(pbb[3])))
            if math.hypot(pt_x - px, pt_y - py) <= rad:
                return pm
        return None

    for j in junctions or ():
        if not isinstance(j, dict) or "x" not in j or "y" not in j:
            continue
        jx, jy = float(j["x"]), float(j["y"])
        hit_pm = _overlaps_cap_plus(jx, jy)
        if hit_pm is not None:
            converted_negatives.append({
                "removed_kind": "junction",
                "x": round(jx, 2),
                "y": round(jy, 2),
                "replaced_by_cap_plus": hit_pm["bbox"],
            })
        else:
            clean_junctions.append(j)

    for cr in crossings or ():
        if not isinstance(cr, dict) or "x" not in cr or "y" not in cr:
            continue
        cx_p, cy_p = float(cr["x"]), float(cr["y"])
        hit_pm = _overlaps_cap_plus(cx_p, cy_p)
        if hit_pm is not None:
            converted_negatives.append({
                "removed_kind": "crossing",
                "x": round(cx_p, 2),
                "y": round(cy_p, 2),
                "replaced_by_cap_plus": hit_pm["bbox"],
            })
        else:
            clean_crossings.append(cr)

    # ------------------------------------------------------------------
    # Tile-Level Accept vs Quarantine Decision
    # ------------------------------------------------------------------
    quarantine_reasons: List[str] = []
    if disputed_items:
        quarantine_reasons.append(f"{len(disputed_items)}_disputed_teacher_student_conflicts")
    if not accepted_comps:
        quarantine_reasons.append("zero_consensus_accepted_components")
    if s_comps:
        coverage = float(len(accepted_comps)) / float(len(s_comps))
        if coverage < 0.65:
            quarantine_reasons.append(
                f"low_consensus_coverage ({len(accepted_comps)}/{len(s_comps)} = {coverage:.0%} < 65%)"
            )
    if not teacher_active and not crop_ver_list and not physics_clean:
        quarantine_reasons.append(
            f"offline_tile_not_physics_clean (erc_errors={erc_errors}, unconnected_pins={unconnected_pins}, shorted={shorted_comps})"
        )

    accepted = len(quarantine_reasons) == 0
    consensus_mode = (
        "teacher_student_consensus"
        if (teacher_active or crop_ver_list)
        else "offline_physics_ocr_self_consensus"
    )

    counts = {
        "student_components": len(s_comps),
        "teacher_objects": len(t_objs),
        "accepted_components": len(accepted_comps),
        "disputed_components": len(disputed_items),
        "unverified_components": len(unverified_items),
        "verified_cap_plus": len(verified_plus_marks),
        "clean_junctions": len(clean_junctions),
        "clean_crossings": len(clean_crossings),
        "cap_plus_junctions_converted": len(converted_negatives),
    }

    if not accepted:
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        q_path = quarantine_dir / f"{tile_id}.json"
        q_payload = {
            "tile_id": tile_id,
            "status": "quarantined",
            "accepted": False,
            "consensus_mode": consensus_mode,
            "quarantine_reasons": quarantine_reasons,
            "counts": counts,
            "disputed_items": disputed_items,
            "unverified_items": unverified_items,
            "converted_cap_plus_negatives": converted_negatives,
            "quarantined_at": _utc_now_iso(),
        }
        _write_json_atomic(q_path, q_payload)
        return {
            "tile_id": tile_id,
            "status": "quarantined",
            "accepted": False,
            "consensus_mode": consensus_mode,
            "quarantine_path": str(q_path),
            "quarantine_reasons": quarantine_reasons,
            "counts": counts,
            "cap_plus_junctions_converted": len(converted_negatives),
            "accepted_ocr_crops": 0,
            "disputed_items": disputed_items,
        }

    # Write ACCEPTED 23-class YOLO-pose labels + image + metadata + consensus OCR crops
    acc_img_dir.mkdir(parents=True, exist_ok=True)
    acc_lbl_dir.mkdir(parents=True, exist_ok=True)
    acc_meta_dir.mkdir(parents=True, exist_ok=True)

    cls_map = _get_class_to_id()
    yolo_lines: List[str] = []
    class_counts: Counter = Counter()

    for comp in accepted_comps:
        cid_num = cls_map.get(comp["type"])
        if cid_num is None:
            continue
        kpts: List[Tuple[float, float, int]] = [
            (float(p["x"]), float(p["y"]), 2)
            for p in (comp.get("ports") or [])[:4]
            if isinstance(p, dict) and "x" in p and "y" in p
        ]
        line = _format_yolo_pose_line(cid_num, comp["bbox"], kpts, iw, ih)
        if line:
            yolo_lines.append(line)
            class_counts[comp["type"]] += 1

    # Emit verified cap_plus (class 22) positives
    cap_plus_id = cls_map.get("cap_plus", 22)
    for pm in verified_plus_marks:
        pline = _format_yolo_pose_line(cap_plus_id, pm["bbox"], [(pm["x"], pm["y"], 2)], iw, ih)
        if pline:
            yolo_lines.append(pline)
            class_counts["cap_plus"] += 1

    # Emit ONLY clean junctions (18) & crossings (19) (false junctions on `+` already removed!)
    j_id = cls_map.get("junction", 18)
    for j in clean_junctions:
        jx, jy = float(j["x"]), float(j["y"])
        jline = _format_yolo_pose_line(j_id, [jx - 7.0, jy - 7.0, 14.0, 14.0], [(jx, jy, 2)], iw, ih)
        if jline:
            yolo_lines.append(jline)
            class_counts["junction"] += 1

    c_id = cls_map.get("crossing", 19)
    for cr in clean_crossings:
        cx_p, cy_p = float(cr["x"]), float(cr["y"])
        cline = _format_yolo_pose_line(c_id, [cx_p - 9.0, cy_p - 9.0, 18.0, 18.0], [(cx_p, cy_p, 2)], iw, ih)
        if cline:
            yolo_lines.append(cline)
            class_counts["crossing"] += 1

    out_img_path = acc_img_dir / f"{tile_id}.png"
    out_lbl_path = acc_lbl_dir / f"{tile_id}.txt"
    out_meta_path = acc_meta_dir / f"{tile_id}.json"

    cv2.imwrite(str(out_img_path), tile_bgr)
    out_lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    ocr_added = _save_consensus_ocr_crops(
        tile_id=tile_id,
        tile_gray=tile_gray,
        accepted_comps=accepted_comps,
        ocr_tokens=ocr_tokens or (),
        staging_root=stage_dir,
        source_meta=smeta,
    )

    out_sha = hashlib.sha256(out_img_path.read_bytes()).hexdigest() if out_img_path.is_file() else ""
    meta_payload = {
        "tile_id": tile_id,
        "status": "accepted",
        "accepted": True,
        "consensus_mode": consensus_mode,
        "brand": smeta.get("brand"),
        "source_filename": smeta.get("source_filename"),
        "source_schematic": smeta.get("source_schematic"),
        "source_sha256": smeta.get("source_sha256"),
        "tile_image_sha256": out_sha,
        "tile_bbox": smeta.get("tile_bbox"),
        "pixel_bbox": smeta.get("pixel_bbox"),
        "image_path": str(out_img_path),
        "label_path": str(out_lbl_path),
        "image_size": [int(iw), int(ih)],
        "counts": counts,
        "class_counts": dict(class_counts),
        "accepted_components": accepted_comps,
        "verified_plus_marks": verified_plus_marks,
        "converted_cap_plus_negatives": converted_negatives,
        "accepted_ocr_crops": ocr_added,
        "accepted_at": _utc_now_iso(),
    }
    _write_json_atomic(out_meta_path, meta_payload)

    return {
        "tile_id": tile_id,
        "status": "accepted",
        "accepted": True,
        "consensus_mode": consensus_mode,
        "image_path": str(out_img_path),
        "label_path": str(out_lbl_path),
        "meta_path": str(out_meta_path),
        "counts": counts,
        "class_counts": dict(class_counts),
        "cap_plus_junctions_converted": len(converted_negatives),
        "accepted_ocr_crops": ocr_added,
        "quarantine_reasons": [],
    }
