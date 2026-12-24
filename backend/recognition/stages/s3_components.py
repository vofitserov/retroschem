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

from collections import Counter
from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.geometry import iou_cover_xywh, stroke_width
from backend.common.scale import median_symbol_span, update_scale
from backend.ocr import classify as _ocr_classify
from backend.ocr import common as _ocr_common
from backend.ocr import engine as _ocr_engine
from backend.ocr import large_sheet as _ocr_large_sheet
from backend.ocr import parts as _ocr_parts
from backend.ocr import raw_box as _ocr_raw_box
from backend.ocr import subscript_refdes as _ocr_subscript
from backend.ocr import vertical_ocr as _ocr_vertical
from backend.recognition.core import StageContext, VerifierFlags
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s4_outlines import BackgroundLayer, extract_tile_outlines
from backend.vector_decomp.diode_verifier import sync_diode_zener_rotation
from backend.vector_decomp.external_ports import ExternalPort, detect_external_edge_ports
from backend.vector_decomp.ic_pin_extractor import enrich_ic_elements_with_pins
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from backend.vector_decomp.transistor_pins import TRANSISTOR_TYPES, rotation_preserving_roles
from backend.vision_model.polarity_tta import part_number_overrides_polarity

_log = logging.getLogger(__name__)
_DIODE_TYPES = frozenset({"diode", "zener"})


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
    elements: List[DetectedElement]
    grounds: List[DetectedElement]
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
    def all_elements(self) -> List[DetectedElement]:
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

    active_log = log if log is not None else _log

    # 1. Lightweight VectorGraph (stroke width + any supplied borders)
    sym_bin = text_layer.no_text_binary
    h_sym, w_sym = (sym_bin.shape[:2] if sym_bin is not None and sym_bin.size else text_layer.no_text_gray.shape[:2])
    vg = VectorGraph(
        width=int(w_sym),
        height=int(h_sym),
        avg_stroke_width=round(float(stroke_width(sym_bin)), 2) if (sym_bin is not None and sym_bin.size) else 1.8,
        border_segments=list(bg_layer.border_segments or ()),
        is_dense_sheet=bool(is_dense_sheet),
    )

    # 2. YOLOv11n-pose detection strictly on text-free grayscale!
    vision_res: Optional[Any] = None
    detector: Optional[Any] = None
    if use_vision_model:
        try:
            if get_detector_fn is not None:
                detector = get_detector_fn()
            else:
                import backend.vision_model.detector as _det_mod

                detector = _det_mod.get_detector()

            if detector is not None and detector.is_available:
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

                vision_res = detect_scale_normalized(text_layer.no_text_gray, _run_detector)
                if vision_res is not None and getattr(vision_res, "detections", None):
                    vision_res.detections = [
                        det
                        for det in vision_res.detections
                        if float(getattr(det, "confidence", 0.0)) >= base_conf
                    ]
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s3_components", "vision detector failed", exc=exc)
                if log is not None:
                    active_log.warning("s3_components.extract_components_layer: vision detector failed", exc_info=True)
            else:
                active_log.warning("layers.extract_components_layer: vision detector failed", exc_info=True)
            vision_res = None
            detector = None

    # 3. Geometry-only fusion + configurable verifier pipeline (`VerifierFlags`)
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

    # 4. Enrich rectangular DIP ICs & multi-pin op-amps with exact numbered pin coordinates.
    update_scale(symbol_px=median_symbol_span(geom.elements))

    vision_ic_pins = (
        list(vision_res.ic_pins)
        if (vision_res is not None and hasattr(vision_res, "ic_pins") and vision_res.ic_pins)
        else None
    )
    enrich_ic_elements_with_pins(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        geom.elements,
        ocr_tokens=text_layer.tokens,
        bgr=bg_layer.orig_bgr,
        vision_ic_pins=vision_ic_pins,
    )

    # 5. Stage 4 — Post-YOLO 6-ch neural non-wire outline segmentation (runs ONCE per tile,
    #    cached in `bg_layer.neural_probs_u8` for Stage 5 wire tracing).
    if ctx is not None:
        with ctx.stage("s4_outlines"):
            extract_tile_outlines(
                bg_layer, text_layer, geom.elements, vg=vg, allow_neural=use_vision_model, ctx=ctx
            )
    else:
        extract_tile_outlines(
            bg_layer, text_layer, geom.elements, vg=vg, allow_neural=use_vision_model, ctx=None
        )

    # 6. Identify external connection posts & boundary-exiting wire ports with connection points.
    vision_ext_ports = (
        list(vision_res.ext_ports)
        if (vision_res is not None and hasattr(vision_res, "ext_ports"))
        else []
    )
    external_ports = detect_external_edge_ports(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        geom.elements,
        text_layer.tokens,
        vg=vg,
        dotted_mask=bg_layer.dotted_mask,
        border_tracks=bg_layer.dotted_tracks,
        vision_ext_ports=vision_ext_ports,
        enable_local_ocr=enable_local_ocr,
        seam_edges=seam_edges,
    )

    non_gnd: List[DetectedElement] = []
    grounds: List[DetectedElement] = []
    for el in geom.elements:
        if el.comp_type == "gnd":
            grounds.append(el)
        else:
            non_gnd.append(el)

    j_src = "fused" if geom.vision_active else "vector"
    dot_juncs = [
        JunctionPoint(x=jx, y=jy, kind="dot", confidence=jc, source=j_src)
        for jx, jy, jc in geom.dot_junctions
    ]
    tee_juncs = [
        JunctionPoint(x=jx, y=jy, kind="tee", confidence=jc, source=j_src)
        for jx, jy, jc in geom.t_junctions
    ]
    plain_cross = [
        JunctionPoint(x=cx_p, y=cy_p, kind="crossing", confidence=cc, source=j_src)
        for cx_p, cy_p, cc in geom.crossings
    ]

    return ComponentsLayer(
        vector_graph=vg,
        elements=non_gnd,
        grounds=grounds,
        dot_junctions=dot_juncs,
        t_junctions=tee_juncs,
        plain_crossings=plain_cross,
        external_ports=external_ports,
        vision_res=vision_res,
        fusion_stats=dict(geom.stats),
    )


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
    known_parts = _ocr_parts._KNOWN_PART_HINTS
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


def rescue_component_anchored_tokens(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    circuit_elements: Sequence[DetectedElement],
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
            el
            for el in circuit_elements
            if (cx0_p - 24) <= el.cx <= (cx1_p + 24) and (cy0_p - 24) <= el.cy <= (cy1_p + 24)
        ]
    else:
        rescue_elements = list(circuit_elements)

    # 1. Downscaled interior display OCR for oversized shaded ICs / op-amps (>=350px)
    big_ic_boxes = [
        el.bbox
        for el in rescue_elements
        if el.comp_type in ("ic", "opamp", "opamp2") and max(el.bbox[2], el.bbox[3]) >= 350
    ]
    if big_ic_boxes:
        try:
            ic_toks = ocr_oversized_ic_tokens(
                bg_layer.orig_gray, bg_layer.orig_bgr, big_ic_boxes, tokens_work, ctx=ctx
            )
            if ic_toks:
                tokens_work.extend(ic_toks)
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s3_components", "oversized IC OCR failed", exc=exc)
            else:
                _log.warning("s3_components.rescue_component_anchored_tokens: oversized IC OCR failed", exc_info=True)

    # 2. Component-anchored vertical flanking-strip OCR rescue on crisp bg_layer.orig_gray
    if vision_active and not is_dense_sheet and tokens_work and rescue_elements:
        try:
            src_rgb = (
                bg_layer.orig_gray
                if bg_layer.orig_gray.ndim == 3
                else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
            )
            rescued_v = _ocr_vertical.extract_component_anchored_vertical_tokens(
                src_rgb,
                bg_layer.orig_binary,
                rescue_elements,
                tokens_work,
                bgr=bg_layer.orig_bgr,
                eng=_ocr_engine._get_ocr_engine(),
            )
            if rescued_v:
                for rtok in rescued_v:
                    if not rtok.category:
                        rtok.category = _ocr_classify.classify_token_category(rtok)
                    skip_new = False
                    filtered_toks: List[AnnotatedTextToken] = []
                    for ot in tokens_work:
                        _, cov_r, cov_o = iou_cover_xywh(rtok.bbox, ot.bbox)
                        cov = max(cov_r, cov_o)
                        if cov > 0.0:
                            if cov >= 0.40 and ot.role == rtok.role:
                                if (
                                    (len(ot.text) > len(rtok.text) and ot.text.upper().startswith(rtok.text.upper()))
                                    or ot.score >= rtok.score + 0.03
                                    or (len(ot.text) > len(rtok.text) and ot.score >= rtok.score - 0.08)
                                ):
                                    skip_new = True
                                elif rtok.score > ot.score + 0.04 or len(rtok.text) > len(ot.text):
                                    continue
                            elif (
                                cov >= 0.40
                                and ot.role in ("refdes", "value", "part_number", "net", "multi_refdes")
                                and ot.score >= 0.70
                            ):
                                skip_new = True
                            elif cov >= 0.55 and ot.role == "other" and ot.score < rtok.score + 0.10:
                                continue
                        filtered_toks.append(ot)
                    if not skip_new:
                        filtered_toks.append(rtok)
                        tokens_work = filtered_toks
                        rescued_count += 1
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s3_components", "vertical flanking-strip OCR rescue failed", exc=exc)
            else:
                _log.warning("s3_components.rescue_component_anchored_tokens: vertical OCR failed", exc_info=True)

        # 3. Component-anchored subscript & constrained-CTC RefDes rescue
        try:
            rescued_ref_toks = _ocr_subscript.rescue_missing_component_refdes(
                bg_layer.orig_gray,
                bg_layer.orig_binary,
                rescue_elements,
                tokens_work,
                bgr=bg_layer.orig_bgr,
                eng=_ocr_engine._get_ocr_engine(),
            )
            for rtok in rescued_ref_toks:
                if not rtok.category:
                    rtok.category = _ocr_classify.classify_token_category(rtok)
                skip_new = False
                filtered_toks_r: List[AnnotatedTextToken] = []
                for ot in tokens_work:
                    _, cov_r, cov_o = iou_cover_xywh(rtok.bbox, ot.bbox)
                    cov = max(cov_r, cov_o)
                    if cov > 0.0:
                        if cov >= 0.45 and ot.role == "refdes":
                            if ot.score >= rtok.score - 0.04:
                                skip_new = True
                            else:
                                continue
                        elif (
                            cov >= 0.40
                            and ot.role in ("value", "part_number", "net", "multi_refdes")
                            and ot.score >= 0.70
                        ):
                            skip_new = True
                        elif cov >= 0.55 and ot.role == "other":
                            continue
                    filtered_toks_r.append(ot)
                if not skip_new:
                    filtered_toks_r.append(rtok)
                    tokens_work = filtered_toks_r
                    rescued_count += 1
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s3_components", "subscript RefDes OCR rescue failed", exc=exc)
            else:
                _log.warning("s3_components.rescue_component_anchored_tokens: subscript rescue failed", exc_info=True)

    text_layer.tokens = tokens_work
    _refresh_text_layer_counts(text_layer)
    text_layer._anchored_rescues_done = True  # type: ignore[attr-defined]
    return rescued_count


def _closest_element_dist(
    tok: AnnotatedTextToken,
    pool: Sequence[DetectedElement],
    *,
    exclude: Optional[DetectedElement] = None,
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
    elements: Sequence[DetectedElement],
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


def _run_ocr_type_reconcile(
    circuit_els: List[DetectedElement],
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

    # 1. Spatially indexed compact polcap <-> diode disambiguation (borderline visual conf < 0.90)
    _ocr_large_sheet.reconcile_polcap_diode_spatial(circuit_els, tokens)

    ref_toks = [t for t in tokens if t.role == "refdes" and t.score >= 0.40]
    val_toks = [t for t in tokens if t.role == "value" and t.score >= 0.40]
    pn_toks = [
        t
        for t in tokens
        if t.role == "part_number"
        and t.score >= 0.45
        and len(t.refdes_list or ()) < 2
    ]
    zener_kw_toks = [t for t in tokens if t.role == "other" and t.comp_hint == "zener"]

    cap_pool = [e for e in circuit_els if e.comp_type in ("cap", "polcap", "varcap")]
    polcap_pool = [e for e in circuit_els if e.comp_type == "polcap"]
    res_pool = [e for e in circuit_els if e.comp_type in ("res", "varres")]
    diode_pool = [e for e in circuit_els if e.comp_type in _DIODE_TYPES]
    ind_pool = [e for e in circuit_els if e.comp_type == "ind"]
    tx_pool = [e for e in circuit_els if e.comp_type in TRANSISTOR_TYPES]

    def _nearest_tok(
        el: DetectedElement,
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

    cap_val_toks = [
        t
        for t in val_toks
        if t.comp_hint in ("cap", "polcap", "varcap")
        or (t.parsed_value is not None and 1e-6 <= float(t.parsed_value) < 0.1 and "u" in (t.text or "").lower())
    ]
    res_ref_toks = [t for t in ref_toks if t.comp_hint in ("res", "varres")]
    cap_ref_toks = [t for t in ref_toks if t.comp_hint in ("cap", "polcap", "varcap")]
    diode_pn_toks = [t for t in pn_toks if t.comp_hint in _DIODE_TYPES]
    diode_ref_toks = [t for t in ref_toks if t.comp_hint in _DIODE_TYPES]
    tx_pn_toks = [t for t in pn_toks if t.comp_hint in TRANSISTOR_TYPES]
    tx_ref_toks = [t for t in ref_toks if t.comp_hint in TRANSISTOR_TYPES]

    for el in circuit_els:
        ct = el.comp_type

        # 2. cap / voltage -> polcap ONLY on tight mutual-nearest electrolytic value
        #    (never override a closer non-electrolytic cap value or steal from an existing polcap!)
        if ct == "cap":
            hit = _nearest_tok(el, cap_val_toks, max_d=min(local_r, 52.0))
            if hit is not None:
                d_val, tok = hit
                is_elec = tok.comp_hint == "polcap" or (
                    tok.parsed_value is not None
                    and 1e-6 <= float(tok.parsed_value) < 0.1
                    and "u" in (tok.text or "").lower()
                )
                if is_elec:
                    nearest_other_cap = _closest_element_dist(tok, cap_pool, exclude=el)
                    nearest_polcap = _closest_element_dist(tok, polcap_pool, exclude=el)
                    if d_val + 4.0 <= nearest_other_cap and nearest_polcap > max(d_val + 35.0, 75.0):
                        el.annotations.setdefault("type_refined_from", ct)
                        el.comp_type = "polcap"
                        ct = "polcap"
                        polcap_pool.append(el)

        elif ct == "voltage":
            for tok in val_toks:
                if tok.comp_hint != "polcap" or "/" not in (tok.raw_text or ""):
                    continue
                d = _ocr_common._token_element_distance(tok, el)[0]
                if d <= 42.0 and d + 4.0 <= _closest_element_dist(tok, cap_pool, exclude=el):
                    el.annotations.setdefault("type_refined_from", ct)
                    el.comp_type = "polcap"
                    ct = "polcap"
                    cap_pool.append(el)
                    polcap_pool.append(el)
                    break

        # 3. res -> varres and cap -> varcap ONLY when VR*/VC* is the closest RefDes of that family!
        if ct == "res":
            hit_r = _nearest_tok(el, res_ref_toks, max_d=local_r)
            if (
                hit_r is not None
                and hit_r[1].comp_hint == "varres"
                and hit_r[0] + 4.0 <= _closest_element_dist(hit_r[1], res_pool, exclude=el)
            ):
                el.annotations.setdefault("type_refined_from", ct)
                el.comp_type = "varres"
                ct = "varres"
        elif ct == "cap":
            hit_c = _nearest_tok(el, cap_ref_toks, max_d=local_r)
            if (
                hit_c is not None
                and hit_c[1].comp_hint == "varcap"
                and hit_c[0] + 4.0 <= _closest_element_dist(hit_c[1], cap_pool, exclude=el)
            ):
                el.annotations.setdefault("type_refined_from", ct)
                el.comp_type = "varcap"
                ct = "varcap"

        # 4. diode <-> zener ONLY on mutual-nearest diode/zener part_number, ZD* refdes, or "zener" keyword
        if ct in _DIODE_TYPES:
            best_hint: Optional[str] = None
            hit_dpn = _nearest_tok(el, diode_pn_toks, max_d=pn_r)
            if (
                hit_dpn is not None
                and hit_dpn[0] + 4.0 <= _closest_element_dist(hit_dpn[1], diode_pool, exclude=el)
            ):
                best_hint = hit_dpn[1].comp_hint
            if best_hint is None and ct == "diode":
                hit_dref = _nearest_tok(el, diode_ref_toks, max_d=local_r)
                if (
                    hit_dref is not None
                    and hit_dref[1].comp_hint == "zener"
                    and hit_dref[0] + 4.0 <= _closest_element_dist(hit_dref[1], diode_pool, exclude=el)
                ):
                    best_hint = "zener"
            if best_hint is None and ct == "diode":
                hit_zkw = _nearest_tok(el, zener_kw_toks, max_d=55.0)
                if (
                    hit_zkw is not None
                    and hit_zkw[0] + 4.0 <= _closest_element_dist(hit_zkw[1], diode_pool, exclude=el)
                ):
                    best_hint = "zener"
            if best_hint and best_hint != ct:
                el.annotations.setdefault("type_refined_from", ct)
                sync_diode_zener_rotation(el, best_hint)
                ct = el.comp_type

        # 5. Tight cross-family passive rescue ONLY when strictly closer than any existing resistor/inductor
        #    and el has NO nearby same-family token (borderline cases stay for Stage 7 global Hungarian!)
        if ct in ("cap", "polcap", "voltage", "ind"):
            efam = _ocr_common._family_of(ct)
            has_own_tok = any(
                _ocr_common._family_of(t.comp_hint) == efam
                and _ocr_common._token_element_distance(t, el)[0] <= 55.0
                for t in (*ref_toks, *val_toks)
                if t.comp_hint
            )
            if not has_own_tok:
                hit_rr = _nearest_tok(el, res_ref_toks, max_d=32.0)
                hit_rv = _nearest_tok(
                    el, [t for t in val_toks if t.comp_hint in ("res", "varres")], max_d=32.0
                )
                if (
                    hit_rr is not None
                    and hit_rv is not None
                    and _closest_element_dist(hit_rr[1], res_pool, exclude=el) > 55.0
                    and _closest_element_dist(hit_rv[1], res_pool, exclude=el) > 55.0
                ):
                    target_t = hit_rr[1].comp_hint or "res"
                    el.annotations.setdefault("type_refined_from", ct)
                    el.comp_type = target_t
                    ct = target_t
                    res_pool.append(el)
                elif ct == "cap":
                    hit_lv = _nearest_tok(
                        el, [t for t in val_toks if t.comp_hint == "ind"], max_d=32.0
                    )
                    if hit_lv is not None and _closest_element_dist(hit_lv[1], ind_pool, exclude=el) > 55.0:
                        el.annotations.setdefault("type_refined_from", ct)
                        el.comp_type = "ind"
                        ct = "ind"
                        ind_pool.append(el)

        # 6. Transistor subtype / polarity reconciliation ONLY on mutual-nearest semiconductor PN / J* RefDes
        if ct in TRANSISTOR_TYPES:
            best_tx_hint: Optional[str] = None
            hit_tpn = _nearest_tok(el, tx_pn_toks, max_d=pn_r)
            if (
                hit_tpn is not None
                and hit_tpn[0] + 4.0 <= _closest_element_dist(hit_tpn[1], tx_pool, exclude=el)
            ):
                best_tx_hint = hit_tpn[1].comp_hint
            if best_tx_hint is None and ct in ("npn", "pnp"):
                hit_tref = _nearest_tok(el, tx_ref_toks, max_d=local_r)
                if (
                    hit_tref is not None
                    and hit_tref[1].comp_hint in ("njf", "nmos")
                    and hit_tref[0] + 4.0 <= _closest_element_dist(hit_tref[1], tx_pool, exclude=el)
                ):
                    best_tx_hint = hit_tref[1].comp_hint
            if best_tx_hint and best_tx_hint != ct:
                allowed = True
                if {ct, best_tx_hint} == {"npn", "pnp"}:
                    allowed = part_number_overrides_polarity(el.annotations, ct, best_tx_hint)
                if allowed:
                    old_rot = el.rotation
                    el.annotations.setdefault("type_refined_from", ct)
                    el.comp_type = best_tx_hint
                    el.rotation = rotation_preserving_roles(ct, old_rot, best_tx_hint)

    return sum(1 for old_t, el in zip(before_types, circuit_els) if el.comp_type != old_t)


def reconcile_pre_wire_ocr_types(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    circuit_elements: List[DetectedElement],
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
    "reconcile_pre_wire_ocr_types",
    "rescue_component_anchored_tokens",
]
