"""Stage 3 — Per-Tile Component Detection, Fusion, IC Pins, External Ports & Pre-Wire OCR Reconciliation.

Executes YOLOv11n-pose detection on the text-masked grayscale canvas, fuses
detections with the configurable verifier pipeline (`fuse_vision_and_vector_geometry`
gated by `VerifierFlags`), extracts IC perimeter pins on the original scan,
delegates post-YOLO 6-ch neural outline extraction to `s4_outlines` (strictly
before external-port detection so `detect_external_edge_ports` receives
`dotted_mask` and `border_tracks`), runs component-anchored OCR token rescues
(`rescue_component_anchored_tokens`), and exposes the lightweight pre-wire
type-reconciliation verifier (`ocr_type_reconcile`, gated by
`VerifierFlags.ocr_type_reconcile`) that updates ONLY ambiguous component types
ahead of wire tracing without running full multi-pass OCR association.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.geometry import iou_cover_xywh, stroke_width
from backend.common.part_registry import KNOWN_PART_HINTS
from backend.common.scale import median_symbol_span, update_scale
from backend.ocr import classify as _ocr_classify
from backend.ocr import common as _ocr_common
from backend.ocr import electronics_ocr as _electronics_ocr
from backend.ocr import engine as _ocr_engine
from backend.ocr import raw_box as _ocr_raw_box
from backend.ocr import subscript_refdes as _ocr_subscript
from backend.ocr import vertical_ocr as _ocr_vertical
from backend.ocr.associate import _refine_comp_type_from_evidence, apply_comp_type_transition
from backend.recognition.core import Element, StageContext, VerifierFlags
from backend.recognition.ic import enrich_ic_elements_with_pins
from backend.recognition.ports import ExternalPort, detect_external_edge_ports
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s4_outlines import BackgroundLayer, extract_tile_outlines
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.recognition.verifiers.transistor_pins import TRANSISTOR_TYPES

_log = logging.getLogger(__name__)
_DIODE_TYPES = frozenset({"diode", "zener"})
_STRONG_PROTECTED_ROLES = frozenset({"refdes", "value", "part_number", "net", "multi_refdes"})


@dataclass
class JunctionPoint:
    """Explicit wire-connection junction or crossing point in `ComponentsLayer`."""

    x: float
    y: float
    kind: str  # "dot" | "tee" | "crossing"
    confidence: float = 0.85
    source: str = "fused"  # "vision" | "vector" | "fused"

    def to_tuple(self) -> Tuple[float, float, float]:
        return (round(float(self.x), 2), round(float(self.y), 2), round(float(self.confidence), 4))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "kind": self.kind,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }


@dataclass
class ComponentsLayer:
    """Layer 3: Geometry-only components, pin connection points, dot/T junctions, crossings & external ports."""

    vector_graph: VectorGraph
    elements: List[Element]
    grounds: List[Element]
    dot_junctions: List[JunctionPoint] = field(default_factory=list)
    t_junctions: List[JunctionPoint] = field(default_factory=list)
    plain_crossings: List[JunctionPoint] = field(default_factory=list)
    external_ports: List[ExternalPort] = field(default_factory=list)
    plus_marks: List[Dict[str, Any]] = field(default_factory=list)
    plus_junctions_suppressed: int = 0
    plus_mask: Optional[np.ndarray] = None
    variable_passive_stats: Dict[str, Any] = field(default_factory=dict)
    vision_res: Optional[Any] = None
    fusion_stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_elements(self) -> List[Element]:
        return list(self.elements) + list(self.grounds)

    @property
    def junction_tuples(self) -> List[Tuple[float, float, float]]:
        return [j.to_tuple() for j in self.dot_junctions] + [j.to_tuple() for j in self.t_junctions]

    @property
    def crossing_tuples(self) -> List[Tuple[float, float, float]]:
        return [c.to_tuple() for c in self.plain_crossings]

    def to_summary_dict(self) -> Dict[str, Any]:
        type_counts = Counter(el.comp_type for el in self.elements)
        return {
            "component_count": len(self.elements),
            "ground_count": len(self.grounds),
            "components_by_type": dict(type_counts),
            "varres": int(type_counts.get("varres", 0)),
            "varcap": int(type_counts.get("varcap", 0)),
            "crystal": int(type_counts.get("crystal", 0)),
            "cap_plus_marks": len(self.plus_marks),
            "plus_junctions_suppressed": int(self.plus_junctions_suppressed),
            "dot_junctions": len(self.dot_junctions),
            "t_junctions": len(self.t_junctions),
            "plain_crossings": len(self.plain_crossings),
            "external_ports": len(self.external_ports),
            "vision_active": bool(self.fusion_stats.get("vision_active", False)),
            "text_ghosts_suppressed": int(self.fusion_stats.get("text_ghosts_suppressed", 0)),
        }


def _run_tile_vision_detection(
    no_text_gray: np.ndarray,
    *,
    is_tiled_crop: bool,
    get_detector_fn: Optional[Callable[[], Any]],
    ctx: Optional[StageContext],
    log: Optional[logging.Logger],
) -> Tuple[Optional[Any], Optional[Any]]:
    """Run YOLOv11n-pose detection on text-free grayscale, returning `(vision_res, detector)`."""
    active_log = log if log is not None else _log
    try:
        if get_detector_fn is not None:
            detector = get_detector_fn()
        else:
            import backend.vision_model.detector as _det_mod

            detector = _det_mod.get_detector()

        if detector is None or not detector.is_available:
            return None, detector

        base_conf = float(getattr(detector, "conf_threshold", 0.25))
        t_trig = int(getattr(detector, "tile_trigger_px", 1100))

        def _run_detector(img: np.ndarray) -> Any:
            im_h, im_w = img.shape[:2]
            if is_tiled_crop:
                if base_conf > 0.18:
                    return detector.detect(
                        img, conf_threshold=0.18, force_tiling=False, auto_scale_tiling=False
                    )
                return detector.detect(img, force_tiling=False, auto_scale_tiling=False)
            if max(im_h, im_w) <= t_trig and base_conf > 0.18:
                return detector.detect(img, conf_threshold=0.18)
            return detector.detect(img)

        from backend.vision_model.scale_norm import detect_scale_normalized

        vision_res = detect_scale_normalized(no_text_gray, _run_detector)
        if vision_res is not None and getattr(vision_res, "detections", None):
            vision_res.detections = [
                det
                for det in vision_res.detections
                if float(getattr(det, "confidence", 0.0)) >= base_conf
            ]
        return vision_res, detector
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s3_components", "vision detector failed", exc=exc)
            if log is not None:
                active_log.warning("s3_components.extract_components_layer: vision detector failed", exc_info=True)
        else:
            active_log.warning("layers.extract_components_layer: vision detector failed", exc_info=True)
        return None, None


def _build_components_layer_result(
    vg: VectorGraph,
    geom: Any,
    external_ports: List[ExternalPort],
    vision_res: Optional[Any],
) -> ComponentsLayer:
    """Partition fused elements into non-ground/ground lists and assemble `ComponentsLayer`."""
    non_gnd: List[Element] = []
    grounds: List[Element] = []
    for el in geom.elements:
        if el.comp_type == "gnd":
            grounds.append(el)
        else:
            non_gnd.append(el)

    j_src = "fused" if geom.vision_active else "vector"
    return ComponentsLayer(
        vector_graph=vg,
        elements=non_gnd,
        grounds=grounds,
        dot_junctions=[
            JunctionPoint(x=jx, y=jy, kind="dot", confidence=jc, source=j_src)
            for jx, jy, jc in geom.dot_junctions
        ],
        t_junctions=[
            JunctionPoint(x=jx, y=jy, kind="tee", confidence=jc, source=j_src)
            for jx, jy, jc in geom.t_junctions
        ],
        plain_crossings=[
            JunctionPoint(x=cx_p, y=cy_p, kind="crossing", confidence=cc, source=j_src)
            for cx_p, cy_p, cc in geom.crossings
        ],
        external_ports=external_ports,
        vision_res=vision_res,
        fusion_stats=dict(geom.stats),
    )


def _run_post_fusion_enrichment(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    vg: VectorGraph,
    elements: List[Element],
    vision_res: Optional[Any],
    *,
    use_vision_model: bool,
    enable_local_ocr: bool,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]],
    ctx: Optional[StageContext],
) -> List[ExternalPort]:
    """Execute Steps 4–6 in strict order: IC pin enrichment, post-YOLO outlines, and external edge ports."""
    update_scale(symbol_px=median_symbol_span(elements))
    vision_ic_pins = (
        list(vision_res.ic_pins)
        if (vision_res is not None and hasattr(vision_res, "ic_pins") and vision_res.ic_pins)
        else None
    )
    enrich_ic_elements_with_pins(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        elements,
        ocr_tokens=text_layer.tokens,
        bgr=bg_layer.orig_bgr,
        vision_ic_pins=vision_ic_pins,
    )

    if ctx is not None:
        with ctx.stage("s4_outlines"):
            extract_tile_outlines(
                bg_layer, text_layer, elements, vg=vg, allow_neural=use_vision_model, ctx=ctx
            )
    else:
        extract_tile_outlines(
            bg_layer, text_layer, elements, vg=vg, allow_neural=use_vision_model, ctx=None
        )

    vision_ext_ports = (
        list(vision_res.ext_ports)
        if (vision_res is not None and hasattr(vision_res, "ext_ports"))
        else []
    )
    return detect_external_edge_ports(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        elements,
        text_layer.tokens,
        vg=vg,
        dotted_mask=bg_layer.dotted_mask,
        border_tracks=bg_layer.dotted_tracks,
        vision_ext_ports=vision_ext_ports,
        enable_local_ocr=enable_local_ocr,
        seam_edges=seam_edges,
    )


def extract_components_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    *,
    is_dense_sheet: bool = False,
    use_vision_model: bool = True,
    enable_local_ocr: bool = True,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
    verifiers: Optional[VerifierFlags] = None,
    ctx: Optional[StageContext] = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
    log: Optional[logging.Logger] = None,
    **_deprecated_kwargs: Any,
) -> ComponentsLayer:
    """
    Stage 3 — Components, IC Pins, Post-YOLO Outlines, and External Ports.

    Preserves exact execution ordering:
      1. Lightweight `VectorGraph` (stroke width & borders)
      2. YOLOv11n-pose detection on `text_layer.no_text_gray`
      3. `fuse_vision_and_vector_geometry`
      4. `enrich_ic_elements_with_pins` on untouched `bg_layer.orig_gray` / `orig_binary`
      5. `s4_outlines.extract_tile_outlines` (caches 6-ch `neural_probs_u8` onto `bg_layer`
         and populates `bg_layer.dotted_mask` & `bg_layer.dotted_tracks`)
      6. `detect_external_edge_ports` consuming `bg_layer.dotted_mask` & `bg_layer.dotted_tracks`
    """
    _unexpected = set(_deprecated_kwargs) - {"min_wire_length", "gap_bridge"}
    if _unexpected:
        raise TypeError(
            f"extract_components_layer() got unexpected keyword argument(s): {', '.join(sorted(_unexpected))}"
        )
    from backend.vision_model.fusion import fuse_vision_and_vector_geometry

    sym_bin = text_layer.no_text_binary
    h_sym, w_sym = (sym_bin.shape[:2] if sym_bin is not None and sym_bin.size else text_layer.no_text_gray.shape[:2])
    vg = VectorGraph(
        width=int(w_sym),
        height=int(h_sym),
        avg_stroke_width=round(float(stroke_width(sym_bin)), 2) if (sym_bin is not None and sym_bin.size) else 1.8,
        border_segments=list(bg_layer.border_segments or ()),
        is_dense_sheet=bool(is_dense_sheet),
    )

    vision_res, detector = (
        _run_tile_vision_detection(
            text_layer.no_text_gray,
            is_tiled_crop=is_tiled_crop,
            get_detector_fn=get_detector_fn,
            ctx=ctx,
            log=log,
        )
        if use_vision_model
        else (None, None)
    )

    active_verifiers = verifiers if verifiers is not None else (ctx.config.verifiers if ctx is not None else None)
    geom = fuse_vision_and_vector_geometry(
        vision_res=vision_res,
        vg=vg,
        binary=sym_bin,
        gray=text_layer.no_text_gray,
        bgr=text_layer.no_text_bgr,
        verifiers=active_verifiers,
        detector=detector,
    )
    external_ports = _run_post_fusion_enrichment(
        bg_layer,
        text_layer,
        vg,
        geom.elements,
        vision_res,
        use_vision_model=use_vision_model,
        enable_local_ocr=enable_local_ocr,
        seam_edges=seam_edges,
        ctx=ctx,
    )
    return _build_components_layer_result(vg, geom, external_ports, vision_res)


# ---------------------------------------------------------------------------
# Phase-1 Named Step: Component-Anchored OCR Rescues & Pre-Wire Type Reconciliation
# (Preserves Experiment 4a behavior cleanly with zero metric drift; Phase 2 will
#  collapse redundant OCR passes under its own regression gate.)
# ---------------------------------------------------------------------------


def ocr_oversized_ic_tokens(
    gray: np.ndarray,
    bgr: Optional[np.ndarray],
    ic_bboxes: Sequence[Tuple[int, int, int, int]],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    ctx: Optional[StageContext] = None,
) -> List[AnnotatedTextToken]:
    """
    Downscaled interior OCR for huge shaded ICs/op-amps (`max(bw, bh) >= 350`) whose
    display part numbers exceed native single-scale YOLO-Text receptive fields.
    """
    if not ic_bboxes:
        return []
    eng = _ocr_engine._get_ocr_engine()
    if eng is None:
        return []
    h, w = gray.shape[:2]
    added: List[AnnotatedTextToken] = []
    known_parts = KNOWN_PART_HINTS
    for bx, by, bw, bh in ic_bboxes:
        if max(bw, bh) < 350 or min(bw, bh) < 80:
            continue
        x0, y0 = max(0, int(bx)), max(0, int(by))
        x1, y1 = min(w, int(bx + bw)), min(h, int(by + bh))
        if x1 - x0 < 80 or y1 - y0 < 80:
            continue
        has_interior_pn = any(
            t.role == "part_number"
            and t.score >= 0.70
            and t.text.strip().upper() in known_parts
            and x0 - 16 <= t.cx <= x1 + 16
            and y0 - 16 <= t.cy <= y1 + 16
            for t in existing_tokens
        )
        if has_interior_pn:
            continue
        inner_ch = (
            bgr[y0:y1, x0:x1, 2]
            if (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
            else gray[y0:y1, x0:x1]
        )
        if inner_ch.size == 0:
            continue
        sc_ic = min(0.50, 480.0 / float(max(x1 - x0, y1 - y0)))
        sm_ch = cv2.resize(inner_ch, (0, 0), fx=sc_ic, fy=sc_ic, interpolation=cv2.INTER_AREA)
        try:
            raw_res, _ = eng(cv2.cvtColor(sm_ch, cv2.COLOR_GRAY2BGR))
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s3_components", "oversized IC OCR engine call failed", exc=exc)
            else:
                _log.warning("s3_components.ocr_oversized_ic_tokens: OCR engine call failed", exc_info=True)
            continue
        for item in raw_res or []:
            if len(item) < 3:
                continue
            poly_i, txt_i, sc_raw = item[0], str(item[1] or ""), float(item[2] or 0.0)
            if not txt_i.strip() or sc_raw < 0.40:
                continue
            xs_p = [float(pt[0]) / sc_ic for pt in poly_i]
            ys_p = [float(pt[1]) / sc_ic for pt in poly_i]
            tx0 = int(round(x0 + min(xs_p)))
            ty0 = int(round(y0 + min(ys_p)))
            tw_i = max(4, int(round(max(xs_p) - min(xs_p))))
            th_i = max(4, int(round(max(ys_p) - min(ys_p))))
            for sub_t in _ocr_raw_box._extract_tokens_from_raw_box(txt_i, tx0, ty0, tw_i, th_i, sc_raw):
                if sub_t.role in ("part_number", "refdes", "multi_refdes"):
                    if not sub_t.category:
                        sub_t.category = _ocr_classify.classify_token_category(sub_t)
                    added.append(sub_t)
    return added


def _refresh_text_layer_counts(text_layer: TextLayer) -> None:
    cat_c: Counter[str] = Counter()
    dir_c: Counter[str] = Counter()
    for t in text_layer.tokens:
        if not t.category:
            t.category = _ocr_classify.classify_token_category(t)
        cat_c[t.category] += 1
        dir_c[t.direction] += 1
    text_layer.counts_by_category = dict(cat_c)
    text_layer.counts_by_direction = dict(dir_c)


def _classify_rescue_overlap(
    rtok: AnnotatedTextToken,
    ot: AnnotatedTextToken,
    *,
    role_mode: str,
) -> str:
    """Return 'keep', 'drop', or 'skip_new' for an existing token `ot` overlapping rescued `rtok`."""
    _, cov_r, cov_o = iou_cover_xywh(rtok.bbox, ot.bbox)
    cov = max(cov_r, cov_o)
    if cov <= 0.0:
        return "keep"
    if role_mode == "refdes":
        if cov >= 0.45 and ot.role == "refdes":
            return "skip_new" if ot.score >= rtok.score - 0.04 else "drop"
        if cov >= 0.40 and ot.role in _STRONG_PROTECTED_ROLES and ot.role != "refdes" and ot.score >= 0.70:
            return "skip_new"
        if cov >= 0.55 and ot.role == "other":
            return "drop"
        return "keep"
    if cov >= 0.40 and ot.role == rtok.role:
        longer_ot = len(ot.text) > len(rtok.text)
        if (
            (longer_ot and ot.text.upper().startswith(rtok.text.upper()))
            or ot.score >= rtok.score + 0.03
            or (longer_ot and ot.score >= rtok.score - 0.08)
        ):
            return "skip_new"
        if rtok.score > ot.score + 0.04 or len(rtok.text) > len(ot.text):
            return "drop"
        return "keep"
    if cov >= 0.40 and ot.role in _STRONG_PROTECTED_ROLES and ot.score >= 0.70:
        return "skip_new"
    if cov >= 0.55 and ot.role == "other" and ot.score < rtok.score + 0.10:
        return "drop"
    return "keep"


def _merge_rescued_tokens(
    tokens: List[AnnotatedTextToken],
    rescued: Sequence[AnnotatedTextToken],
    *,
    role_mode: str,
) -> Tuple[List[AnnotatedTextToken], int]:
    """Merge rescued tokens into `tokens`, dropping weak overlaps or skipping covered candidates."""
    work = list(tokens)
    added = 0
    for rtok in rescued:
        if not rtok.category:
            rtok.category = _ocr_classify.classify_token_category(rtok)
        actions = [_classify_rescue_overlap(rtok, ot, role_mode=role_mode) for ot in work]
        if "skip_new" in actions:
            continue
        work = [ot for ot, act in zip(work, actions) if act != "drop"]
        work.append(rtok)
        added += 1
    return work, added


def _run_guarded_rescue(
    fn: Callable[[], Any],
    label: str,
    ctx: Optional[StageContext],
    default: Any = None,
) -> Any:
    try:
        return fn()
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s3_components", f"{label} failed", exc=exc)
        else:
            _log.warning("s3_components.rescue_component_anchored_tokens: %s failed", label, exc_info=True)
        return [] if default is None else default


def _run_batched_component_rescues(
    bg_layer: BackgroundLayer,
    rescue_elements: Sequence[Element],
    tokens_work: List[AnnotatedTextToken],
    *,
    ctx: Optional[StageContext],
) -> Tuple[List[AnnotatedTextToken], int]:
    """Run vertical flanking-strip and missing-RefDes rescues sharing ONE wire-cleaned image and ONE CRNN batch."""
    if not _electronics_ocr.is_electronics_ocr_available():
        return tokens_work, 0

    has_v_targets = any(_ocr_vertical._needs_vertical_rescue(el, tokens_work) for el in rescue_elements)
    r_targets, r_tok_grid = _ocr_subscript._find_missing_refdes_targets(rescue_elements, tokens_work)
    if not has_v_targets and not r_targets:
        return tokens_work, 0

    src_rgb = (
        bg_layer.orig_gray
        if bg_layer.orig_gray.ndim == 3
        else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
    )
    ic_types = ("ic", "opamp", "opamp2")
    non_ic_bboxes = [el.bbox for el in rescue_elements if el.comp_type != "gnd" and el.comp_type not in ic_types]
    ic_bboxes = [el.bbox for el in rescue_elements if el.comp_type in ic_types]
    clean_no_ic_bgr = _ocr_vertical.clean_image_for_vertical_ocr(
        src_rgb, None, bgr=bg_layer.orig_bgr, component_bboxes=non_ic_bboxes, min_wire_len=38
    )

    v_boxes: List[Tuple[int, int, int, int]] = []
    v_tight: List[np.ndarray] = []
    v_crops: List[np.ndarray] = []
    if has_v_targets:
        clean_v_bgr = (
            _ocr_vertical.mask_component_bodies(clean_no_ic_bgr, ic_bboxes, inplace=False)
            if ic_bboxes
            else clean_no_ic_bgr
        )
        v_boxes, v_tight, v_crops = _run_guarded_rescue(
            lambda: _ocr_vertical.prepare_component_anchored_vertical_candidates(
                src_rgb, bg_layer.orig_binary, rescue_elements, tokens_work, bgr=bg_layer.orig_bgr, clean_img=clean_v_bgr
            ),
            "vertical flanking-strip OCR rescue",
            ctx,
            default=([], [], []),
        )

    r_meta: List[Tuple[int, int, int, int, str, str]] = []
    r_crops: List[np.ndarray] = []
    if r_targets:
        clean_no_ic_gray = cv2.cvtColor(clean_no_ic_bgr, cv2.COLOR_BGR2GRAY)
        r_meta, r_crops = _run_guarded_rescue(
            lambda: _ocr_subscript.prepare_missing_component_refdes_candidates(
                bg_layer.orig_gray,
                rescue_elements,
                tokens_work,
                bgr=bg_layer.orig_bgr,
                clean_no_ic_gray=clean_no_ic_gray,
                precomputed_targets=(r_targets, r_tok_grid),
            ),
            "subscript RefDes OCR rescue",
            ctx,
            default=([], []),
        )

    combined_crops = v_crops + r_crops
    if not combined_crops:
        return tokens_work, 0

    all_probs, elec_meta = _electronics_ocr._infer_probs_batched(combined_crops, strip_borders=False)
    if elec_meta is None or len(all_probs) != len(combined_crops):
        return tokens_work, 0

    vocab, c2i, blank_idx = elec_meta["vocab"], elec_meta["c2i"], int(elec_meta.get("blank_idx", 0))
    n_v, added = len(v_crops), 0

    if n_v:
        rescued_v = _ocr_vertical.decode_component_anchored_vertical_candidates(
            v_boxes, v_tight, all_probs[:n_v], vocab, blank_idx=blank_idx
        )
        tokens_work, add_v = _merge_rescued_tokens(tokens_work, rescued_v, role_mode="vertical")
        added += add_v

    if r_meta:
        rescued_ref = _ocr_subscript.decode_missing_component_refdes_candidates(
            r_meta, all_probs[n_v:], vocab, c2i, blank_idx
        )
        tokens_work, add_r = _merge_rescued_tokens(tokens_work, rescued_ref, role_mode="refdes")
        added += add_r

    return tokens_work, added


def rescue_component_anchored_tokens(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    circuit_elements: Sequence[Element],
    *,
    is_dense_sheet: bool = False,
    core_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    ctx: Optional[StageContext] = None,
) -> int:
    """
    Run pixel-level component-anchored OCR rescues (oversized IC interior OCR,
    vertical flanking-strip OCR, and subscript RefDes rescue) on the untouched
    tile scan and append rescued tokens onto `text_layer.tokens`.

    Performs pure token extraction ONLY — never stamps `refdes`/`value`/`part_number`
    on elements and never sets `tok.assigned_element_id`.
    """
    if not circuit_elements:
        text_layer._anchored_rescues_done = True  # type: ignore[attr-defined]
        return 0

    tokens_work = list(text_layer.tokens)
    rescued_count = 0
    vision_active = bool(comp_layer.fusion_stats.get("vision_active", False))

    if core_bbox_px is not None:
        cx0_p, cy0_p, cx1_p, cy1_p = core_bbox_px
        rescue_elements = [
            el for el in circuit_elements
            if (cx0_p - 24) <= el.cx <= (cx1_p + 24) and (cy0_p - 24) <= el.cy <= (cy1_p + 24)
        ]
    else:
        rescue_elements = list(circuit_elements)

    # 1. Downscaled interior display OCR for oversized shaded ICs / op-amps (>=350px)
    big_ic_boxes = [
        el.bbox for el in rescue_elements
        if el.comp_type in ("ic", "opamp", "opamp2") and max(el.bbox[2], el.bbox[3]) >= 350
    ]
    if big_ic_boxes:
        tokens_work.extend(
            _run_guarded_rescue(
                lambda: ocr_oversized_ic_tokens(bg_layer.orig_gray, bg_layer.orig_bgr, big_ic_boxes, tokens_work, ctx=ctx),
                "oversized IC OCR",
                ctx,
            )
        )

    # 2 & 3. Component-anchored vertical flanking-strip & missing-RefDes rescues
    # (share ONE wire-cleaned image per tile and ONE batched CRNN forward pass)
    if vision_active and not is_dense_sheet and tokens_work and rescue_elements:
        tokens_work, add_batched = _run_batched_component_rescues(
            bg_layer, rescue_elements, tokens_work, ctx=ctx
        )
        rescued_count += add_batched

    text_layer.tokens = tokens_work
    _refresh_text_layer_counts(text_layer)
    text_layer._anchored_rescues_done = True  # type: ignore[attr-defined]
    return rescued_count


def _closest_element_dist(
    tok: AnnotatedTextToken,
    pool: Sequence[Element],
    *,
    exclude: Optional[Element] = None,
) -> float:
    best = 1e9
    for other in pool:
        if other is exclude:
            continue
        d = _ocr_common._token_element_distance(tok, other)[0]
        if d < best:
            best = d
    return best


def ocr_type_reconcile(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    verifiers: Optional[VerifierFlags] = None,
    ctx: Optional[StageContext] = None,
    search_radius: float = 95.0,
) -> int:
    """
    Lightweight, explicit pre-wire OCR type-reconciliation verifier (gated by
    `VerifierFlags.ocr_type_reconcile`).

    Inspects nearby OCR tokens strictly to disambiguate visual component classes
    before wire tracing (`cap <-> polcap`, `polcap <-> diode`, `diode <-> zener`,
    `res -> varres`, `cap -> varcap`, tight cross-family `res`/`ind`, and
    `npn <-> pnp`/`njf`/`nmos`), preserving pin roles and orientations.

    Does NOT assign `refdes`, `value`, `part_number`, or `tok.assigned_element_id`
    — full global OCR labeling runs ONCE in Stage 7 (`s7_values`).
    Returns the number of component types refined.
    """
    flags = verifiers if verifiers is not None else (ctx.config.verifiers if ctx is not None else VerifierFlags())
    if not flags.ocr_type_reconcile:
        return 0

    circuit_els = [el for el in elements if el.comp_type not in ("gnd", "ext_port")]
    if not circuit_els or not tokens:
        return 0

    try:
        return _run_ocr_type_reconcile(circuit_els, tokens, search_radius=search_radius)
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s3_components", "ocr_type_reconcile failed", exc=exc)
        else:
            _log.warning("s3_components.ocr_type_reconcile: failed", exc_info=True)
        return 0


def _el_tok_bbox_dist(el: Element, tok: AnnotatedTextToken) -> float:
    ex, ey, ew, eh = el.bbox
    tx, ty, tw, th = tok.bbox
    dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
    dy = max(0.0, ey - (ty + th), ty - (ey + eh))
    return math.hypot(dx, dy)


def _grid_nearby(grid: Dict[Tuple[int, int], List[Any]], x: float, y: float, cell: int) -> List[Any]:
    gx, gy = int(x // cell), int(y // cell)
    return [item for dy in (-1, 0, 1) for dx in (-1, 0, 1) for item in grid.get((gx + dx, gy + dy), ())]


def _build_polcap_diode_grids(
    elements: Sequence[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
    cell: int,
) -> Tuple[
    Dict[Tuple[int, int], List[AnnotatedTextToken]],
    Dict[Tuple[int, int], List[AnnotatedTextToken]],
    Dict[Tuple[int, int], List[int]],
    Dict[Tuple[int, int], List[int]],
]:
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tok in ocr_tokens:
        if tok.score < 0.45:
            continue
        extra = (_ocr_classify.classify_text_token(tok.raw_text or tok.text).get("extra") or {})
        key = (int(tok.cx // cell), int(tok.cy // cell))
        is_polcap_tok = (
            tok.role == "value"
            and (tok.comp_hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit"))
        ) or (tok.role == "refdes" and tok.comp_hint == "cap")
        if is_polcap_tok:
            polcap_grid[key].append(tok)
        elif tok.comp_hint in _DIODE_TYPES and tok.role in ("refdes", "part_number"):
            diode_grid[key].append(tok)

    cap_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    dio_el_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, el in enumerate(elements):
        k = (int(el.cx // cell), int(el.cy // cell))
        if el.comp_type in ("cap", "polcap"):
            cap_grid[k].append(idx)
        elif el.comp_type in _DIODE_TYPES:
            dio_el_grid[k].append(idx)
    return polcap_grid, diode_grid, cap_grid, dio_el_grid


def _reconcile_diode_as_polcap(
    idx: int,
    el: Element,
    elements: Sequence[Element],
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    cap_grid: Dict[Tuple[int, int], List[int]],
    cell: int,
) -> None:
    if el.polarity is not None and el.polarity.pixel_verified_diode:
        return
    if min((_el_tok_bbox_dist(el, t) for t in _grid_nearby(diode_grid, el.cx, el.cy, cell)), default=1e9) <= 52.0:
        return
    near_caps = [ci for ci in _grid_nearby(cap_grid, el.cx, el.cy, cell) if ci != idx]
    best_pol, best_d = None, 64.0
    for t in _grid_nearby(polcap_grid, el.cx, el.cy, cell):
        d = _el_tok_bbox_dist(el, t)
        if d < best_d and d + 6.0 < min((_el_tok_bbox_dist(elements[ci], t) for ci in near_caps), default=1e9):
            best_d, best_pol = d, t
    if best_pol is not None and apply_comp_type_transition(el, "polcap"):
        cap_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)


def _reconcile_polcap_as_diode(
    idx: int,
    el: Element,
    vis_conf: float,
    elements: Sequence[Element],
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    dio_el_grid: Dict[Tuple[int, int], List[int]],
    cell: int,
) -> None:
    if el.polarity is not None and el.polarity.pixel_diode_verdict == "polcap":
        return
    if min((_el_tok_bbox_dist(el, t) for t in _grid_nearby(polcap_grid, el.cx, el.cy, cell)), default=1e9) <= 48.0:
        return
    near_dios = [di for di in _grid_nearby(dio_el_grid, el.cx, el.cy, cell) if di != idx]
    best_dt, best_d = None, (95.0 if vis_conf < 0.72 else 88.0)
    for t in _grid_nearby(diode_grid, el.cx, el.cy, cell):
        d = _el_tok_bbox_dist(el, t)
        if (t.role != "part_number" and d >= 72.0) or d >= best_d:
            continue
        if d + 6.0 < min((_el_tok_bbox_dist(elements[di], t) for di in near_dios), default=1e9):
            best_d, best_dt = d, t
    if best_dt is not None and apply_comp_type_transition(el, "zener" if best_dt.comp_hint == "zener" else "diode"):
        dio_el_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)


def reconcile_polcap_diode_spatial(
    elements: List[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> None:
    """
    Spatially indexed O(N) disambiguation between compact hatched polcaps and solid
    diodes using nearby OCR tokens (e.g. electrolytic 'uF/V' vs diode '1S...'/D-RefDes).
    """
    if not elements or not ocr_tokens:
        return
    cell = 128
    polcap_grid, diode_grid, cap_grid, dio_el_grid = _build_polcap_diode_grids(elements, ocr_tokens, cell)
    for idx, el in enumerate(elements):
        vis_conf = float(el.vision_conf if el.vision_conf is not None else el.confidence)
        if vis_conf >= 0.90:
            continue
        if el.comp_type in _DIODE_TYPES:
            _reconcile_diode_as_polcap(idx, el, elements, polcap_grid, diode_grid, cap_grid, cell)
        elif el.comp_type == "polcap":
            _reconcile_polcap_as_diode(idx, el, vis_conf, elements, polcap_grid, diode_grid, dio_el_grid, cell)


@dataclass
class _ReconcilePools:
    """Pre-filtered token lists, mutable family element pools, and search radii for type reconciliation."""

    local_r: float
    pn_r: float
    ref_toks: List[AnnotatedTextToken]
    val_toks: List[AnnotatedTextToken]
    cap_val_toks: List[AnnotatedTextToken]
    res_ref_toks: List[AnnotatedTextToken]
    res_val_toks: List[AnnotatedTextToken]
    ind_val_toks: List[AnnotatedTextToken]
    cap_ref_toks: List[AnnotatedTextToken]
    diode_pn_toks: List[AnnotatedTextToken]
    diode_ref_toks: List[AnnotatedTextToken]
    zener_kw_toks: List[AnnotatedTextToken]
    tx_pn_toks: List[AnnotatedTextToken]
    tx_ref_toks: List[AnnotatedTextToken]
    cap_pool: List[Element]
    polcap_pool: List[Element]
    res_pool: List[Element]
    diode_pool: List[Element]
    ind_pool: List[Element]
    tx_pool: List[Element]


def _nearest_reconcile_tok(
    el: Element,
    pool: Sequence[AnnotatedTextToken],
    *,
    max_d: float,
) -> Optional[Tuple[float, AnnotatedTextToken]]:
    best: Optional[Tuple[float, AnnotatedTextToken]] = None
    for t in pool:
        d = _ocr_common._token_element_distance(t, el)[0]
        if d <= max_d and (best is None or d < best[0]):
            best = (d, t)
    return best


def _build_reconcile_pools(
    circuit_els: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    local_r: float,
    pn_r: float,
) -> _ReconcilePools:
    ref_toks = [t for t in tokens if t.role == "refdes" and t.score >= 0.40]
    val_toks = [t for t in tokens if t.role == "value" and t.score >= 0.40]
    pn_toks = [
        t
        for t in tokens
        if t.role == "part_number" and t.score >= 0.45 and len(t.refdes_list or ()) < 2
    ]
    return _ReconcilePools(
        local_r=local_r,
        pn_r=pn_r,
        ref_toks=ref_toks,
        val_toks=val_toks,
        cap_val_toks=[
            t
            for t in val_toks
            if t.comp_hint in ("cap", "polcap", "varcap")
            or (t.parsed_value is not None and 1e-6 <= float(t.parsed_value) < 0.1 and "u" in (t.text or "").lower())
        ],
        res_ref_toks=[t for t in ref_toks if t.comp_hint in ("res", "varres")],
        res_val_toks=[t for t in val_toks if t.comp_hint in ("res", "varres")],
        ind_val_toks=[t for t in val_toks if t.comp_hint == "ind"],
        cap_ref_toks=[t for t in ref_toks if t.comp_hint in ("cap", "polcap", "varcap")],
        diode_pn_toks=[t for t in pn_toks if t.comp_hint in _DIODE_TYPES],
        diode_ref_toks=[t for t in ref_toks if t.comp_hint in _DIODE_TYPES],
        zener_kw_toks=[t for t in tokens if t.role == "other" and t.comp_hint == "zener"],
        tx_pn_toks=[t for t in pn_toks if t.comp_hint in TRANSISTOR_TYPES],
        tx_ref_toks=[t for t in ref_toks if t.comp_hint in TRANSISTOR_TYPES],
        cap_pool=[e for e in circuit_els if e.comp_type in ("cap", "polcap", "varcap")],
        polcap_pool=[e for e in circuit_els if e.comp_type == "polcap"],
        res_pool=[e for e in circuit_els if e.comp_type in ("res", "varres")],
        diode_pool=[e for e in circuit_els if e.comp_type in _DIODE_TYPES],
        ind_pool=[e for e in circuit_els if e.comp_type == "ind"],
        tx_pool=[e for e in circuit_els if e.comp_type in TRANSISTOR_TYPES],
    )


def _reconcile_cap_and_var_passive(el: Element, rctx: _ReconcilePools) -> None:
    """Reconcile `cap`/`voltage -> polcap` and `res -> varres` / `cap -> varcap` on mutual-nearest tokens."""
    if el.comp_type == "cap":
        hit = _nearest_reconcile_tok(el, rctx.cap_val_toks, max_d=min(rctx.local_r, 52.0))
        if hit is not None:
            d_val, tok = hit
            is_elec = tok.comp_hint == "polcap" or (
                tok.parsed_value is not None
                and 1e-6 <= float(tok.parsed_value) < 0.1
                and "u" in (tok.text or "").lower()
            )
            if (
                is_elec
                and d_val + 4.0 <= _closest_element_dist(tok, rctx.cap_pool, exclude=el)
                and _closest_element_dist(tok, rctx.polcap_pool, exclude=el) > max(d_val + 35.0, 75.0)
                and _refine_comp_type_from_evidence(el, "polcap", source="value")
            ):
                rctx.polcap_pool.append(el)
    elif el.comp_type == "voltage":
        for tok in rctx.val_toks:
            if tok.comp_hint != "polcap" or "/" not in (tok.raw_text or ""):
                continue
            d = _ocr_common._token_element_distance(tok, el)[0]
            if (
                d <= 42.0
                and d + 4.0 <= _closest_element_dist(tok, rctx.cap_pool, exclude=el)
                and _refine_comp_type_from_evidence(el, "polcap", source="value")
            ):
                rctx.cap_pool.append(el)
                rctx.polcap_pool.append(el)
                break

    if el.comp_type == "res":
        hit_r = _nearest_reconcile_tok(el, rctx.res_ref_toks, max_d=rctx.local_r)
        if hit_r is not None and hit_r[0] + 4.0 <= _closest_element_dist(hit_r[1], rctx.res_pool, exclude=el):
            _refine_comp_type_from_evidence(el, hit_r[1].comp_hint, source="refdes")
    elif el.comp_type == "cap":
        hit_c = _nearest_reconcile_tok(el, rctx.cap_ref_toks, max_d=rctx.local_r)
        if hit_c is not None and hit_c[0] + 4.0 <= _closest_element_dist(hit_c[1], rctx.cap_pool, exclude=el):
            _refine_comp_type_from_evidence(el, hit_c[1].comp_hint, source="refdes")


def _reconcile_diode_subtype(el: Element, rctx: _ReconcilePools) -> None:
    """Reconcile `diode <-> zener` via mutual-nearest part number, ZD* RefDes, or zener keyword."""
    if el.comp_type not in _DIODE_TYPES:
        return
    for pool, max_d, source in (
        (rctx.diode_pn_toks, rctx.pn_r, "part_number"),
        (rctx.diode_ref_toks, rctx.local_r, "refdes"),
        (rctx.zener_kw_toks, 55.0, "value"),
    ):
        hit = _nearest_reconcile_tok(el, pool, max_d=max_d)
        if hit is None or hit[0] + 4.0 > _closest_element_dist(hit[1], rctx.diode_pool, exclude=el):
            continue
        if _refine_comp_type_from_evidence(el, hit[1].comp_hint, source=source):
            return
        if source == "part_number" and hit[1].comp_hint == el.comp_type:
            return


def _reconcile_cross_family_passive(el: Element, rctx: _ReconcilePools) -> None:
    """Tight cross-family passive rescue (`cap`/`polcap`/`voltage`/`ind` -> `res`/`varres`/`ind`)."""
    ct = el.comp_type
    if ct not in ("cap", "polcap", "voltage", "ind"):
        return
    efam = _ocr_common._family_of(ct)
    has_own_tok = any(
        _ocr_common._family_of(t.comp_hint) == efam
        and _ocr_common._token_element_distance(t, el)[0] <= 55.0
        for t in (*rctx.ref_toks, *rctx.val_toks)
        if t.comp_hint
    )
    if has_own_tok:
        return
    hit_rr = _nearest_reconcile_tok(el, rctx.res_ref_toks, max_d=32.0)
    hit_rv = _nearest_reconcile_tok(el, rctx.res_val_toks, max_d=32.0)
    if (
        hit_rr is not None
        and hit_rv is not None
        and _closest_element_dist(hit_rr[1], rctx.res_pool, exclude=el) > 55.0
        and _closest_element_dist(hit_rv[1], rctx.res_pool, exclude=el) > 55.0
        and _refine_comp_type_from_evidence(el, hit_rr[1].comp_hint or "res", source="cross_family")
    ):
        rctx.res_pool.append(el)
    elif ct == "cap":
        hit_lv = _nearest_reconcile_tok(el, rctx.ind_val_toks, max_d=32.0)
        if (
            hit_lv is not None
            and _closest_element_dist(hit_lv[1], rctx.ind_pool, exclude=el) > 55.0
            and _refine_comp_type_from_evidence(el, "ind", source="cross_family")
        ):
            rctx.ind_pool.append(el)


def _reconcile_transistor_subtype(el: Element, rctx: _ReconcilePools) -> None:
    """Reconcile transistor subtype / BJT polarity on mutual-nearest part number or FET RefDes."""
    if el.comp_type not in TRANSISTOR_TYPES:
        return
    hit_tpn = _nearest_reconcile_tok(el, rctx.tx_pn_toks, max_d=rctx.pn_r)
    if hit_tpn is not None and hit_tpn[0] + 4.0 <= _closest_element_dist(hit_tpn[1], rctx.tx_pool, exclude=el):
        _refine_comp_type_from_evidence(
            el, hit_tpn[1].comp_hint, source="part_number", preserve_transistor_roles=True
        )
        return
    hit_tref = _nearest_reconcile_tok(el, rctx.tx_ref_toks, max_d=rctx.local_r)
    if hit_tref is not None and hit_tref[0] + 4.0 <= _closest_element_dist(hit_tref[1], rctx.tx_pool, exclude=el):
        _refine_comp_type_from_evidence(
            el, hit_tref[1].comp_hint, source="refdes", preserve_transistor_roles=True
        )


def _run_ocr_type_reconcile(
    circuit_els: List[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float = 95.0,
) -> int:
    """
    Strictly local mutual-nearest-neighbor pre-wire type reconciliation.

    A token `tok` only reconciles `el.comp_type` when:
      1. `tok` sits within a tight local radius of `el`
      2. `tok` is the closest same-role/family token to `el` (never overrides a closer
         same-family label such as `R3` at 16px vs `VR2A` at 88px, or `47n` vs `47u`)
      3. `el` is strictly the closest compatible element to `tok`
    """
    non_ic_spans = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in circuit_els
        if el.comp_type not in ("ic", "transformer", "gnd", "opamp", "opamp2")
        and max(el.bbox[2], el.bbox[3]) > 0
    ]
    med_span = float(np.median(non_ic_spans)) if len(non_ic_spans) >= 4 else 40.0
    local_r = min(float(search_radius), max(55.0, 1.85 * med_span))
    pn_r = min(float(search_radius) * 1.10, max(75.0, 2.15 * med_span))

    before_types = [el.comp_type for el in circuit_els]
    reconcile_polcap_diode_spatial(circuit_els, tokens)
    rctx = _build_reconcile_pools(circuit_els, tokens, local_r=local_r, pn_r=pn_r)

    for el in circuit_els:
        _reconcile_cap_and_var_passive(el, rctx)
        _reconcile_diode_subtype(el, rctx)
        _reconcile_cross_family_passive(el, rctx)
        _reconcile_transistor_subtype(el, rctx)

    return sum(1 for old_t, el in zip(before_types, circuit_els) if el.comp_type != old_t)


def reconcile_pre_wire_ocr_types(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    circuit_elements: List[Element],
    *,
    is_dense_sheet: bool = False,
    search_radius: float = 95.0,
    core_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    skip_global_assign: bool = False,
    verifiers: Optional[VerifierFlags] = None,
    ctx: Optional[StageContext] = None,
) -> Tuple[int, int]:
    """
    Stage-3 pre-wire OCR step: runs pixel-anchored token rescues
    (`rescue_component_anchored_tokens`) followed by lightweight type-only
    reconciliation (`ocr_type_reconcile`, gated by `VerifierFlags.ocr_type_reconcile`).

    Does NOT perform full multi-pass value/RefDes association — global labeling runs
    ONCE in Stage 7 (`s7_values`). Returns `(rescued_token_count, types_refined)`.
    """
    if not circuit_elements:
        return 0, 0

    rescued_count = rescue_component_anchored_tokens(
        bg_layer,
        text_layer,
        comp_layer,
        circuit_elements,
        is_dense_sheet=is_dense_sheet,
        core_bbox_px=core_bbox_px,
        ctx=ctx,
    )
    if skip_global_assign:
        return rescued_count, 0

    types_refined = ocr_type_reconcile(
        circuit_elements,
        text_layer.tokens,
        verifiers=verifiers,
        ctx=ctx,
        search_radius=search_radius,
    )
    return rescued_count, types_refined


__all__ = [
    "ComponentsLayer",
    "JunctionPoint",
    "extract_components_layer",
    "ocr_oversized_ic_tokens",
    "ocr_type_reconcile",
    "reconcile_polcap_diode_spatial",
    "reconcile_pre_wire_ocr_types",
    "rescue_component_anchored_tokens",
]
