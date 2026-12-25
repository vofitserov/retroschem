"""Stage 4 — 6-Channel Neural Wire-Field Outlines & Post-Component Outline Refinement.

Stage: Stage 4 (Outlines — Neural Non-Wire Outline Detection & Stitching).
Single source of truth for:
  - `BackgroundLayer` container (scan + cached 6-ch `neural_probs_u8` + outline masks/tracks)
  - Per-tile 6-ch `wire_field` outline extraction (`extract_tile_outlines`) cached for `s5_wires`
  - Multi-tile stitched 6-ch `wire_field` outline extraction (`stitch_sheet_outlines`) cached for `s5_wires`
  - Post-component exclusion mask & outline refinement helpers (`build_post_component_exclude_mask`,
    `refine_dotted_outlines_post_components`) used by offline teachers & datagen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core import Element, StageContext
from backend.recognition.stages.s2_ocr import TextLayer, heal_wire_intersections_across_mask
from backend.recognition.wires.body_masks import (
    _build_component_body_masks,
    _fill_small_pinholes,
    _is_valid_gnd_element,
)
from backend.recognition.wires.schema import compute_lattice_stride
from backend.recognition.core.vector_graph import AnnotatedTextToken, VecSegment, VectorGraph
from backend.recognition.verifiers.transistor_pins import TRANSISTOR_TYPES
from backend.recognition.wires.repair import (
    DottedDashedResult,
    empty_dotted_dashed_result,
    estimate_wire_stroke_width,
)

_log = logging.getLogger(__name__)


@dataclass
class BackgroundLayer:
    """Scan container + post-YOLO 6-channel neural non-wire outline outputs (cached for wire tracing)."""

    orig_gray: np.ndarray
    orig_binary: np.ndarray
    orig_bgr: Optional[np.ndarray] = None
    dotted_mask: Optional[np.ndarray] = None
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    border_segments: List[VecSegment] = field(default_factory=list)
    counts_by_kind: Dict[str, int] = field(
        default_factory=lambda: {"dotted": 0, "dashed": 0, "dash_dot": 0}
    )
    healed_intersections: int = 0
    stroke_width: float = 2.0
    # Cached 6-channel neural `wire_field` predictions from Stage 4 -> reused in Stage 5
    # with zero redundant ONNX forward passes.
    neural_probs_u8: Optional[np.ndarray] = None
    neural_probs_stride: int = 0
    neural_outlines_used: bool = False

    def __post_init__(self) -> None:
        """Initialize an empty uint8 `dotted_mask` matching `orig_binary` if not supplied.

        Stage: Stage 4 (Outlines — Background Layer Container).
        Inputs: `self` `BackgroundLayer`.
        Outputs: None; populates `self.dotted_mask` in place when `None`.
        """
        if self.dotted_mask is None:
            h, w = self.orig_binary.shape[:2] if self.orig_binary is not None else (0, 0)
            self.dotted_mask = np.zeros((h, w), dtype=np.uint8)

    @classmethod
    def from_scan(
        cls,
        gray: np.ndarray,
        binary: np.ndarray,
        *,
        bgr: Optional[np.ndarray] = None,
        stroke_w: Optional[float] = None,
    ) -> "BackgroundLayer":
        """Wrap an untouched preprocessed scan with estimated stroke width and empty outline state.

        Stage: Stage 4 (Outlines — Background Layer Constructor).
        Inputs: `gray`, `binary` `(H, W)` arrays in `work_px`, optional `bgr`, and optional `stroke_w`.
        Outputs: Initialized `BackgroundLayer` ready for downstream component/outline stages.
        """
        bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
        sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)
        return cls(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr, stroke_width=sw)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Summarize outline pixel counts, track counts, stroke width, and neural-outline usage.

        Stage: Stage 8 (Reporting — Stage 4 Summary).
        Inputs: `self` `BackgroundLayer`.
        Outputs: JSON-serializable summary dict for stage reporting.
        """
        return {
            "dotted_pixels_masked": int(np.count_nonzero(self.dotted_mask)),
            "dotted_tracks": len(self.dotted_tracks),
            "border_segments": len(self.border_segments),
            "counts_by_kind": dict(self.counts_by_kind),
            "healed_intersections": int(self.healed_intersections),
            "stroke_width": round(float(self.stroke_width), 2),
            "neural_outlines_used": bool(self.neural_outlines_used),
        }


@dataclass
class SheetOutlinesResult:
    """Outputs of multi-tile stitched 6-ch neural outline assembly (consumed by `s5_wires` & `report`)."""

    dotted_mask: np.ndarray
    has_dotted_mask: bool
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    dotted_tracks_native: Optional[List[Tuple[str, float, float, float]]] = None
    border_segments_count: int = 0
    dotted_counts_override: Optional[Dict[str, int]] = None
    dotted_pixels_total: int = 0
    dotted_preview_mask: Optional[np.ndarray] = None
    # Cached stitched 6-ch lattice probs + component masks for `s5_wires.build_cached_neural_cost_field`
    probs_u8: Optional[np.ndarray] = None
    comp_body_mask: Optional[np.ndarray] = None
    el_masks: Optional[Any] = None


def _protect_crossing_wires_and_heal_outlines(
    bin_u8: np.ndarray,
    dd: DottedDashedResult,
    *,
    stroke_w: float,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Protect perpendicular solid wires crossing outline tracks, subtract outlines, and heal wire breaks.

    Stage: Stage 4 (Outlines — Wire-Safe Outline Refinement).
    Inputs: `bin_u8` `(H, W)` binary ink in `work_px`, `dd` (`DottedDashedResult`), `stroke_w`, and optional `exclude_mask`.
    Outputs: Tuple `(final_dotted_mask, clean_binary, healed_count)`.
    """
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w)
    dotted_mask = dd.mask.copy() if dd.mask is not None else np.zeros((h, w), dtype=np.uint8)
    if exclude_mask is not None and exclude_mask.shape[:2] == (h, w):
        dotted_mask[exclude_mask > 0] = 0

    k_perp = max(14, int(round(sw * 6.5)))
    if np.any(dotted_mask > 0):
        long_h = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_perp, 1)))
        long_v = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_perp)))
        h_tracks = [t for t in dd.tracks if t[0] == "H"]
        v_tracks = [t for t in dd.tracks if t[0] == "V"]
        band = max(4, int(round(sw * 2.2)))
        for _, y_t, x0_t, x1_t in h_tracks:
            ya = max(0, int(round(y_t)) - band)
            yb = min(h, int(round(y_t)) + band + 1)
            xa = max(0, int(math.floor(x0_t)) - 2)
            xb = min(w, int(math.ceil(x1_t)) + 3)
            if yb > ya and xb > xa:
                dotted_mask[ya:yb, xa:xb][long_v[ya:yb, xa:xb] > 0] = 0
        for _, x_t, y0_t, y1_t in v_tracks:
            xa = max(0, int(round(x_t)) - band)
            xb = min(w, int(round(x_t)) + band + 1)
            ya = max(0, int(math.floor(y0_t)) - 2)
            yb = min(h, int(math.ceil(y1_t)) + 3)
            if yb > ya and xb > xa:
                dotted_mask[ya:yb, xa:xb][long_h[ya:yb, xa:xb] > 0] = 0

    clean_binary = bin_u8.copy()
    clean_binary[dotted_mask > 0] = 0

    clean_binary, healed_cnt = heal_wire_intersections_across_mask(
        bin_u8,
        dotted_mask,
        clean_binary,
        stroke_w=sw,
        max_bridge_gap=max(20, int(round(sw * 8.0))),
    )
    final_dotted_mask = ((bin_u8 > 0) & (clean_binary == 0)).astype(np.uint8) * 255
    if exclude_mask is not None and exclude_mask.shape[:2] == (h, w):
        final_dotted_mask[exclude_mask > 0] = 0
        clean_binary = bin_u8.copy()
        clean_binary[final_dotted_mask > 0] = 0
    return final_dotted_mask, clean_binary, healed_cnt


def build_post_component_exclude_mask(
    shape: Tuple[int, int],
    *,
    elements: Sequence[Element] = (),
    grounds: Sequence[Element] = (),
    ocr_tokens: Sequence[AnnotatedTextToken] = (),
    text_mask: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
) -> np.ndarray:
    """Build a binary exclusion mask protecting detected components, grounds, and OCR text from outline erasure.

    Stage: Stage 4 (Outlines — Post-Component Protection Mask).
    Inputs: Canvas `shape` `(h, w)` in `work_px`, `elements`, `grounds`, `ocr_tokens`, optional `text_mask`, and `stroke_w`.
    Outputs: `(h, w)` uint8 mask (`255` = protected symbol/GND/text pixels).
    """
    h, w = int(shape[0]), int(shape[1])
    excl = np.zeros((h, w), dtype=np.uint8)
    if h <= 0 or w <= 0:
        return excl

    sw = max(1.0, float(stroke_w))
    gnd_pad = max(2, int(round(sw * 0.8)))
    tx_pad = max(2, int(round(sw * 0.6)))
    xfmr_inset = max(4, int(round(sw * 2.0)))

    def _fill_box(bx: int, by: int, bw: int, bh: int, pad_x: int = 0, pad_y: int = 0) -> None:
        """Mark a padded rectangle `(bx, by, bw, bh)` as protected (`255`) inside `excl`.

        Stage: Stage 4 (Outlines — Post-Component Protection Mask).
        Inputs: Box `(bx, by, bw, bh)` and padding `(pad_x, pad_y)` in `work_px`.
        Outputs: None; paints clamped region in closure mask `excl` in place.
        """
        x0 = max(0, int(bx) - pad_x)
        y0 = max(0, int(by) - pad_y)
        x1 = min(w, int(bx + bw) + pad_x)
        y1 = min(h, int(by + bh) + pad_y)
        if x1 > x0 and y1 > y0:
            excl[y0:y1, x0:x1] = 255

    for el in elements:
        ctype = (el.comp_type or "").strip().lower()
        if ctype == "ext_port":
            continue
        bx, by, bw, bh = el.bbox
        if bw <= 0 or bh <= 0:
            continue
        if ctype == "gnd":
            _fill_box(bx, by, bw, bh, pad_x=gnd_pad, pad_y=gnd_pad)
        elif ctype in TRANSISTOR_TYPES:
            _fill_box(bx, by, bw, bh, pad_x=tx_pad, pad_y=tx_pad)
        elif ctype == "transformer":
            ix = min(xfmr_inset, max(0, (bw - 8) // 4))
            iy = min(xfmr_inset, max(0, (bh - 8) // 4))
            _fill_box(bx + ix, by + iy, bw - 2 * ix, bh - 2 * iy)
        else:
            _fill_box(bx, by, bw, bh)

    for g in grounds:
        bx, by, bw, bh = g.bbox
        if bw > 0 and bh > 0:
            _fill_box(bx, by, bw, bh, pad_x=gnd_pad, pad_y=gnd_pad)

    for tok in ocr_tokens:
        txt = (tok.text or "").strip()
        if not txt:
            continue
        if len(txt) < 2 and tok.role not in ("refdes", "value", "part_number", "multi_refdes", "net"):
            continue
        if tok.role == "other" and float(getattr(tok, "score", 0.0)) < 0.55 and len(txt) <= 2:
            continue
        bx, by, bw, bh = tok.bbox
        if bw <= 0 or bh <= 0:
            continue
        ix = max(1, min(5, int(round(bw * 0.08)))) if bw >= 12 else 0
        iy = max(2, min(6, int(round(bh * 0.14)))) if bh >= 12 else 0
        _fill_box(bx + ix, by + iy, max(1, bw - 2 * ix), max(1, bh - 2 * iy))

    if text_mask is not None and text_mask.shape[:2] == (h, w) and np.any(text_mask > 0):
        for tok in ocr_tokens:
            txt = (tok.text or "").strip()
            if len(txt) < 2 and tok.role not in ("refdes", "value", "part_number", "multi_refdes", "net"):
                continue
            bx, by, bw, bh = tok.bbox
            x0, y0 = max(0, int(bx) + 1), max(0, int(by) + 1)
            x1, y1 = min(w, int(bx + bw) - 1), min(h, int(by + bh) - 1)
            if x1 > x0 and y1 > y0:
                excl[y0:y1, x0:x1][text_mask[y0:y1, x0:x1] > 0] = 255

    return excl


def refine_dotted_outlines_post_components(
    orig_binary: np.ndarray,
    *,
    elements: Sequence[Element] = (),
    grounds: Sequence[Element] = (),
    ocr_tokens: Sequence[AnnotatedTextToken] = (),
    stroke_w: Optional[float] = None,
    vg: Optional[VectorGraph] = None,
    text_mask: Optional[np.ndarray] = None,
    extra_exclude_mask: Optional[np.ndarray] = None,
    protect_crossing_wires: bool = True,
    detect_fn: Optional[Callable[..., DottedDashedResult]] = None,
) -> Tuple[DottedDashedResult, np.ndarray, int]:
    """Run pluggable outline detection with post-component exclusion and optional crossing-wire healing.

    Stage: Stage 4 (Outlines — Post-Component Teacher Refinement Hook).
    Inputs: `orig_binary` in `work_px`, `elements`, `grounds`, `ocr_tokens`, optional `stroke_w`/`vg`/`text_mask`/`extra_exclude_mask`, `protect_crossing_wires`, and `detect_fn`.
    Outputs: Tuple `(refined_dd, clean_binary, healed_count)` (empty result when `detect_fn` is `None`).
    """
    if orig_binary is None or orig_binary.size == 0:
        empty = np.zeros((0, 0), dtype=np.uint8)
        return DottedDashedResult(mask=empty), empty, 0

    bin_u8 = np.where(orig_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if detect_fn is None:
        return empty_dotted_dashed_result((h, w)), bin_u8.copy(), 0
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)

    exclude_mask = build_post_component_exclude_mask(
        (h, w),
        elements=elements,
        grounds=grounds,
        ocr_tokens=ocr_tokens,
        text_mask=text_mask,
        stroke_w=sw,
    )
    if extra_exclude_mask is not None and extra_exclude_mask.shape[:2] == (h, w):
        exclude_mask = cv2.bitwise_or(exclude_mask, np.where(extra_exclude_mask > 0, 255, 0).astype(np.uint8))

    dd = detect_fn(bin_u8, stroke_w=sw, vg=vg, exclude_mask=exclude_mask)
    if protect_crossing_wires:
        final_mask, clean_binary, healed_cnt = _protect_crossing_wires_and_heal_outlines(
            bin_u8, dd, stroke_w=sw, exclude_mask=exclude_mask
        )
    else:
        final_mask = dd.mask.copy() if dd.mask is not None else np.zeros((h, w), dtype=np.uint8)
        final_mask[exclude_mask > 0] = 0
        clean_binary = bin_u8.copy()
        clean_binary[final_mask > 0] = 0
        healed_cnt = 0

    refined_dd = DottedDashedResult(
        mask=final_mask,
        border_segments=list(dd.border_segments),
        tracks=list(dd.tracks),
        counts_by_kind=dict(dd.counts_by_kind),
    )
    return refined_dd, clean_binary, healed_cnt


def extract_tile_outlines(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    detected_elements: Sequence[Element],
    vg: Optional[VectorGraph] = None,
    *,
    allow_neural: bool = True,
    ctx: Optional[StageContext] = None,
) -> None:
    """Run 6-channel `wire_field` inference once per tile to extract neural outlines and cache probs for Stage 5.

    Stage: Stage 4 (Outlines — Per-Tile Neural Outline Extraction).
    Inputs:
        bg_layer: Mutable `BackgroundLayer` holding tile scan rasters in `work_px`/`tile_px`.
        text_layer: `TextLayer` supplying `no_text_binary` for component body mask construction.
        detected_elements: Stage 3 `Element` sequence (regular + grounds).
        vg, allow_neural, ctx: Optional `VectorGraph`, neural toggle, and `StageContext`.
    Outputs:
        None; populates `bg_layer` (`neural_probs_u8`, `dotted_mask`, `dotted_tracks`, `border_segments`) and `vg.border_segments` in place.
    """
    bin_u8 = bg_layer.orig_binary
    if bin_u8 is None or bin_u8.size == 0:
        return
    h, w = bin_u8.shape[:2]

    if ctx is not None:
        allow_neural = bool(allow_neural and ctx.config.neural_outlines_enabled)

    if not (allow_neural and (bg_layer.orig_bgr is not None or bg_layer.orig_gray is not None)):
        return

    pred = None
    use_neural = False
    try:
        from backend.vision_model import wire_field_infer as _wfi

        pred = _wfi.get_wire_field_predictor()
        if ctx is not None:
            use_neural = bool(
                ctx.config.neural_outlines_enabled and pred.is_available() and pred.has_outline_channel
            )
        else:
            use_neural = _wfi.is_neural_outlines_enabled(pred)
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s4_outlines", "neural outline availability check failed", exc=exc)
        else:
            _log.warning("s4_outlines.extract_tile_outlines: neural outline check failed", exc_info=True)
        use_neural = False

    if not (use_neural and pred is not None):
        return

    try:
        from backend.recognition.wires.neural_outlines import extract_neural_outline_tracks_and_mask

        non_gnd = [el for el in detected_elements if el.comp_type != "gnd"]
        raw_gnds = [el for el in detected_elements if el.comp_type == "gnd"]
        sw_vg = max(
            1.0,
            float(getattr(vg, "avg_stroke_width", 0.0) or 0.0)
            if vg is not None
            else float(bg_layer.stroke_width or 1.8),
        )
        lat_stride = compute_lattice_stride(sw_vg)
        if bg_layer.neural_probs_u8 is None or bg_layer.neural_probs_u8.shape[0] < 6:
            solid_l3 = _fill_small_pinholes(
                text_layer.no_text_binary
                if (text_layer.no_text_binary is not None and text_layer.no_text_binary.shape[:2] == (h, w))
                else bin_u8,
                max_area=10,
            )
            valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_l3, non_gnd)]
            comp_body_mask, _, _ = _build_component_body_masks(
                h, w, non_gnd, valid_gnds, solid_l3, sw_vg
            )
            bgr_in = (
                bg_layer.orig_bgr
                if (bg_layer.orig_bgr is not None and bg_layer.orig_bgr.ndim == 3 and bg_layer.orig_bgr.shape[:2] == (h, w))
                else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
            )
            probs_u8 = pred.predict_full_image(bgr_in, comp_body_mask, out_stride=lat_stride)
            bg_layer.neural_probs_u8 = probs_u8
            bg_layer.neural_probs_stride = lat_stride
        else:
            probs_u8 = bg_layer.neural_probs_u8
            lat_stride = bg_layer.neural_probs_stride or lat_stride

        p_h_lat, p_v_lat, p_wmax_lat, p_out_lat = _unpack_outline_prob_channels(probs_u8)

        neural_mask, neural_tracks, neural_borders = extract_neural_outline_tracks_and_mask(
            p_out_lat,
            bin_u8,
            stride=lat_stride,
            stroke_w=bg_layer.stroke_width,
            p_wire_max_lat=p_wmax_lat,
            p_h_lat=p_h_lat,
            p_v_lat=p_v_lat,
        )

        bg_layer.neural_outlines_used = True
        bg_layer.dotted_mask = neural_mask
        bg_layer.dotted_tracks = list(neural_tracks)
        bg_layer.border_segments = list(neural_borders)
        bg_layer.counts_by_kind = {
            "dotted": 0,
            "dashed": 0,
            "dash_dot": 0,
            "neural_outline": len(neural_tracks),
        }
        bg_layer.healed_intersections = 0
        if vg is not None:
            vg.border_segments = list(bg_layer.border_segments)
    except Exception as exc:
        bg_layer.neural_probs_u8 = None
        bg_layer.neural_probs_stride = 0
        bg_layer.neural_outlines_used = False
        if ctx is not None:
            ctx.degrade("s4_outlines", "6-ch neural outline pass failed", exc=exc)
        else:
            _log.warning(
                "s4_outlines.extract_tile_outlines: 6-ch neural outline pass failed; skipping outline refinement",
                exc_info=True,
            )


def _tile_probs_core(item: Any) -> Optional[np.ndarray]:
    """Read a tile result's core 6-channel probability slice from either a dict or `TileResult`.

    Stage: Stage 4 (Outlines — Multi-Tile Adapter).
    Inputs: `item` dict or `TileResult` object.
    Outputs: `(C, H_l, W_l)` uint8 probability array or `None`.
    """
    return item.get("probs_core") if isinstance(item, dict) else item.masks.probs_core


def _clear_tile_probs_core(item: Any) -> None:
    """Release a tile result's `probs_core` buffer to free RAM after stitching or fallback.

    Stage: Stage 4 (Outlines — Multi-Tile Memory Lifecycle).
    Inputs: `item` dict or `TileResult` object.
    Outputs: None; sets `probs_core` to `None` in place.
    """
    if isinstance(item, dict):
        item["probs_core"] = None
    else:
        item.masks.probs_core = None


def _tile_paste_xywh(item: Any) -> Tuple[int, int, int, int]:
    """Read the global `(gx0, gy0, cw, ch)` paste rectangle from a tile dict or `TileResult`.

    Stage: Stage 4 (Outlines — Multi-Tile Adapter).
    Inputs: `item` dict or `TileResult` object.
    Outputs: 4-tuple `(gx0, gy0, cw, ch)` in global `work_px`.
    """
    return item["core_paste_xywh"] if isinstance(item, dict) else item.masks.core_paste_xywh


def _unpack_outline_prob_channels(
    probs_u8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode float32 `(p_h, p_v, p_wmax, p_out)` lattice probability channels from uint8 6-ch predictions.

    Stage: Stage 4 (Outlines — Probability Unpacking).
    Inputs: `probs_u8` `(6, H_l, W_l)` uint8 `wire_field` tensor on the `wire_lattice`.
    Outputs: 4-tuple `(p_h, p_v, p_wmax, p_out)` of float32 arrays in `[0, 1]`.
    """
    p_h = probs_u8[0].astype(np.float32) * (1.0 / 255.0)
    p_v = probs_u8[1].astype(np.float32) * (1.0 / 255.0)
    p_d = probs_u8[2].astype(np.float32) * (1.0 / 255.0)
    p_wmax = np.maximum(np.maximum(p_h, p_v), p_d)
    p_out = probs_u8[5].astype(np.float32) * (1.0 / 255.0)
    return p_h, p_v, p_wmax, p_out


def _should_use_sheet_neural_outlines(
    tile_results: Sequence[Any],
    *,
    use_vision_model: bool,
    ctx: Optional[StageContext],
) -> bool:
    """Check whether global 6-channel neural outline stitching should execute for the sheet.

    Stage: Stage 4 (Outlines — Sheet Stitching Gate).
    Inputs: `tile_results` sequence, `use_vision_model` flag, and optional `ctx` (`StageContext`).
    Outputs: `True` iff config/model allow neural outlines and either tiles produced 6-ch probs or predictor is ready.
    """
    if not (use_vision_model and (ctx is None or ctx.config.neural_outlines_enabled)):
        return False
    try:
        from backend.vision_model import wire_field_infer as _wfi

        any_tile_6ch = any(
            (pc := _tile_probs_core(o)) is not None and pc.ndim == 3 and pc.shape[0] >= 6
            for o in tile_results
        )
        if ctx is not None:
            return bool(
                any_tile_6ch
                or (
                    ctx.config.neural_outlines_enabled
                    and (pred_chk := _wfi.get_wire_field_predictor()).is_available()
                    and pred_chk.has_outline_channel
                )
            )
        return bool(any_tile_6ch or _wfi.is_neural_outlines_enabled())
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s4_outlines", "sheet neural outline check failed", exc=exc)
        else:
            _log.warning("s4_outlines.stitch_sheet_outlines: neural outline check failed", exc_info=True)
        return False


def _stitch_tile_probs_to_lattice(
    paste_order: Sequence[Any],
    *,
    h_work: int,
    w_work: int,
    lat_stride_glob: int,
    work_bgr: np.ndarray,
    cb_glob: np.ndarray,
    wf_mod: Any,
) -> Optional[np.ndarray]:
    """Stitch per-tile 6-ch `probs_core` onto a global wire lattice, or run full-image fallback inference.

    Stage: Stage 4 (Outlines — Global Lattice Stitching).
    Inputs: `paste_order` tile results, global `(h_work, w_work)` in `work_px`, `lat_stride_glob`, `work_bgr`, component body mask `cb_glob`, and `wf_mod`.
    Outputs: Stitched `(6, lh_glob, lw_glob)` uint8 array on the global `wire_lattice`, or `None` if unavailable.
    """
    lh_glob = (h_work + lat_stride_glob - 1) // lat_stride_glob
    lw_glob = (w_work + lat_stride_glob - 1) // lat_stride_glob
    nonempty_tiles = [o for o in paste_order if _tile_paste_xywh(o)[2] > 0 and _tile_paste_xywh(o)[3] > 0]
    all_have_6ch = bool(nonempty_tiles) and all(
        (pc := _tile_probs_core(o)) is not None and pc.ndim == 3 and pc.shape[0] >= 6
        for o in nonempty_tiles
    )
    if all_have_6ch:
        global_probs_u8 = np.zeros((6, lh_glob, lw_glob), dtype=np.uint8)
        for o in nonempty_tiles:
            gx0, gy0, cw, ch = _tile_paste_xywh(o)
            pc = _tile_probs_core(o)
            assert pc is not None
            gy0_l = max(0, min(lh_glob - 1, int(round(gy0 * (float(lh_glob) / float(h_work))))))
            gy1_l = max(gy0_l + 1, min(lh_glob, int(round((gy0 + ch) * (float(lh_glob) / float(h_work))))))
            gx0_l = max(0, min(lw_glob - 1, int(round(gx0 * (float(lw_glob) / float(w_work))))))
            gx1_l = max(gx0_l + 1, min(lw_glob, int(round((gx0 + cw) * (float(lw_glob) / float(w_work))))))
            th_l = gy1_l - gy0_l
            tw_l = gx1_l - gx0_l
            if pc.shape[1] == th_l and pc.shape[2] == tw_l:
                global_probs_u8[:, gy0_l:gy1_l, gx0_l:gx1_l] = pc[:6]
            else:
                interp_p = cv2.INTER_AREA if (th_l < pc.shape[1] or tw_l < pc.shape[2]) else cv2.INTER_LINEAR
                for ch_i in range(6):
                    global_probs_u8[ch_i, gy0_l:gy1_l, gx0_l:gx1_l] = cv2.resize(
                        pc[ch_i], (tw_l, th_l), interpolation=interp_p
                    )
        return global_probs_u8

    pred_glob = wf_mod.get_wire_field_predictor()
    if pred_glob.is_available() and pred_glob.has_outline_channel:
        return pred_glob.predict_full_image(work_bgr, cb_glob, out_stride=lat_stride_glob)
    return None


def _extract_sheet_neural_outlines(
    global_probs_u8: np.ndarray,
    global_no_text_bin: np.ndarray,
    *,
    lat_stride_glob: int,
    median_stroke_w: float,
    R_eff: float,
    global_vg: VectorGraph,
    no_mod: Any,
) -> Tuple[
    np.ndarray,
    bool,
    List[Tuple[str, float, float, float]],
    List[Tuple[str, float, float, float]],
    int,
    Dict[str, int],
]:
    """Decode full-sheet neural outline mask, work/native tracks, and counts from stitched 6-ch probs.

    Stage: Stage 4 (Outlines — Global Track Extraction).
    Inputs: `global_probs_u8` on `wire_lattice`, `global_no_text_bin` in `work_px`, `lat_stride_glob`, `median_stroke_w`, scale `R_eff`, `global_vg`, and `no_mod`.
    Outputs: 6-tuple `(dotted_mask, has_mask, dotted_tracks, tracks_native, border_count, counts_override)`; updates `global_vg.border_segments` in place.
    """
    p_h_g, p_v_g, p_wmax_g, p_out_g = _unpack_outline_prob_channels(global_probs_u8)
    dotted_mask, dotted_tracks, border_segments = no_mod.extract_neural_outline_tracks_and_mask(
        p_out_g,
        global_no_text_bin,
        stride=lat_stride_glob,
        stroke_w=median_stroke_w,
        p_wire_max_lat=p_wmax_g,
        p_h_lat=p_h_g,
        p_v_lat=p_v_g,
    )
    global_vg.border_segments = list(border_segments)
    counts_override = {
        "dotted": 0,
        "dashed": 0,
        "dash_dot": 0,
        "neural_outline": len(dotted_tracks),
    }
    inv_r_tr = 1.0 / max(1e-6, R_eff)
    tracks_native = [
        (orient_t, coord_t * inv_r_tr, s0_t * inv_r_tr, s1_t * inv_r_tr)
        for orient_t, coord_t, s0_t, s1_t in dotted_tracks
    ]
    return (
        dotted_mask,
        bool(np.any(dotted_mask)),
        list(dotted_tracks),
        tracks_native,
        len(border_segments),
        counts_override,
    )


def _build_dotted_preview_mask(
    global_dotted_mask: np.ndarray,
    has_dotted_mask: bool,
    native_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Downscale the full-sheet outline mask to a compact preview resolution (max side 1600 px).

    Stage: Stage 8 (Reporting — Stage 4 Outline Preview).
    Inputs: `global_dotted_mask` in `work_px`, `has_dotted_mask` flag, and sheet `native_hw` `(h_nat, w_nat)` in `orig_px`.
    Outputs: Nearest-neighbor resized uint8 preview mask, or `None` when `has_dotted_mask` is `False`.
    """
    if not has_dotted_mask:
        return None
    h_nat, w_nat = int(native_hw[0]), int(native_hw[1])
    sc_prev = min(1.0, 1600.0 / max(1, max(h_nat, w_nat)))
    pw_p = max(1, int(round(w_nat * sc_prev)))
    ph_p = max(1, int(round(h_nat * sc_prev)))
    return cv2.resize(global_dotted_mask, (pw_p, ph_p), interpolation=cv2.INTER_NEAREST)


def _assemble_sheet_neural_outlines(
    *,
    paste_order: Sequence[Any],
    tile_results: Sequence[Any],
    global_no_text_bin: np.ndarray,
    global_dotted_mask: np.ndarray,
    has_dotted_mask: bool,
    work_bgr: np.ndarray,
    comp_elements: Sequence[Element],
    global_grounds: Sequence[Element],
    global_vg: VectorGraph,
    median_stroke_w: float,
    median_vg_stroke_w: float,
    R_eff: float,
    native_hw: Tuple[int, int],
) -> SheetOutlinesResult:
    """Stitch per-tile 6-ch neural predictions onto the full-sheet lattice, free tile buffers, and extract outlines.

    Stage: Stage 4 (Outlines — Full-Sheet Assembly).
    Inputs: `paste_order`, `tile_results`, global `work_px` rasters (`global_no_text_bin`, `global_dotted_mask`, `work_bgr`), components/grounds, `global_vg`, stroke widths, `R_eff`, and `native_hw`.
    Outputs: `SheetOutlinesResult` caching `probs_u8`, `comp_body_mask`, and `el_masks` for Stage 5; clears tile `probs_core` in place.
    """
    from backend.recognition.wires import neural_outlines as _no
    from backend.vision_model import wire_field_infer as _wfi

    h_work, w_work = global_no_text_bin.shape[:2]
    lat_stride_glob = compute_lattice_stride(median_vg_stroke_w)
    solid_glob = _fill_small_pinholes(global_no_text_bin, max_area=10)
    valid_gnds_glob = [g for g in global_grounds if _is_valid_gnd_element(g, solid_glob, comp_elements)]
    cb_glob, el_masks_glob, _ = _build_component_body_masks(
        h_work, w_work, comp_elements, valid_gnds_glob, solid_glob, median_vg_stroke_w
    )
    global_probs_u8 = _stitch_tile_probs_to_lattice(
        paste_order,
        h_work=h_work,
        w_work=w_work,
        lat_stride_glob=lat_stride_glob,
        work_bgr=work_bgr,
        cb_glob=cb_glob,
        wf_mod=_wfi,
    )
    for o in tile_results:
        _clear_tile_probs_core(o)

    dotted_tracks: List[Tuple[str, float, float, float]] = []
    dotted_tracks_native: Optional[List[Tuple[str, float, float, float]]] = None
    border_segments_count = 0
    dotted_counts_override: Optional[Dict[str, int]] = None
    if global_probs_u8 is not None and global_probs_u8.shape[0] >= 6:
        (
            global_dotted_mask,
            has_dotted_mask,
            dotted_tracks,
            dotted_tracks_native,
            border_segments_count,
            dotted_counts_override,
        ) = _extract_sheet_neural_outlines(
            global_probs_u8,
            global_no_text_bin,
            lat_stride_glob=lat_stride_glob,
            median_stroke_w=median_stroke_w,
            R_eff=R_eff,
            global_vg=global_vg,
            no_mod=_no,
        )

    return SheetOutlinesResult(
        dotted_mask=global_dotted_mask,
        has_dotted_mask=has_dotted_mask,
        dotted_tracks=dotted_tracks,
        dotted_tracks_native=dotted_tracks_native,
        border_segments_count=border_segments_count,
        dotted_counts_override=dotted_counts_override,
        dotted_pixels_total=int(np.count_nonzero(global_dotted_mask)) if has_dotted_mask else 0,
        dotted_preview_mask=_build_dotted_preview_mask(global_dotted_mask, has_dotted_mask, native_hw),
        probs_u8=global_probs_u8,
        comp_body_mask=cb_glob,
        el_masks=el_masks_glob,
    )


def stitch_sheet_outlines(
    *,
    paste_order: Sequence[Any],
    tile_results: Sequence[Any],
    global_no_text_bin: np.ndarray,
    global_dotted_mask: np.ndarray,
    has_dotted_mask: bool,
    work_bgr: np.ndarray,
    comp_elements: Sequence[Element],
    global_grounds: Sequence[Element],
    global_vg: VectorGraph,
    median_stroke_w: float,
    median_vg_stroke_w: float,
    R_eff: float,
    native_hw: Tuple[int, int],
    use_vision_model: bool = True,
    ctx: Optional[StageContext] = None,
) -> SheetOutlinesResult:
    """Assemble full-sheet 6-channel neural outlines and cache lattice tensors for Stage 5 wire tracing.

    Stage: Stage 4 (Outlines — Multi-Tile Stitching Entrypoint).
    Inputs:
        paste_order, tile_results: Ordered per-tile perception outputs with optional `probs_core`.
        global_no_text_bin, global_dotted_mask, has_dotted_mask, work_bgr: Global `work_px` rasters.
        comp_elements, global_grounds, global_vg: Stitched components and sheet `VectorGraph`.
        median_stroke_w, median_vg_stroke_w, R_eff, native_hw, use_vision_model, ctx: Scale, vision toggle, and context.
    Outputs:
        `SheetOutlinesResult` (always clearing per-tile `probs_core` buffers and degrading cleanly on error).
    """
    if _should_use_sheet_neural_outlines(tile_results, use_vision_model=use_vision_model, ctx=ctx):
        try:
            return _assemble_sheet_neural_outlines(
                paste_order=paste_order,
                tile_results=tile_results,
                global_no_text_bin=global_no_text_bin,
                global_dotted_mask=global_dotted_mask,
                has_dotted_mask=has_dotted_mask,
                work_bgr=work_bgr,
                comp_elements=comp_elements,
                global_grounds=global_grounds,
                global_vg=global_vg,
                median_stroke_w=median_stroke_w,
                median_vg_stroke_w=median_vg_stroke_w,
                R_eff=R_eff,
                native_hw=native_hw,
            )
        except Exception as exc:
            for o in tile_results:
                _clear_tile_probs_core(o)
            if ctx is not None:
                ctx.degrade("s4_outlines", "global 6-ch neural outline assembly failed", exc=exc)
            else:
                _log.warning(
                    "s4_outlines.stitch_sheet_outlines: global 6-ch neural outline assembly failed; falling back cleanly",
                    exc_info=True,
                )
    else:
        for o in tile_results:
            _clear_tile_probs_core(o)

    return SheetOutlinesResult(
        dotted_mask=global_dotted_mask,
        has_dotted_mask=has_dotted_mask,
        dotted_pixels_total=int(np.count_nonzero(global_dotted_mask)) if has_dotted_mask else 0,
        dotted_preview_mask=_build_dotted_preview_mask(global_dotted_mask, has_dotted_mask, native_hw),
    )


__all__ = [
    "BackgroundLayer",
    "SheetOutlinesResult",
    "_protect_crossing_wires_and_heal_outlines",
    "build_post_component_exclude_mask",
    "extract_tile_outlines",
    "refine_dotted_outlines_post_components",
    "stitch_sheet_outlines",
]
