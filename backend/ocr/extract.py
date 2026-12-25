"""Primary multi-pass offline schematic OCR extraction, token post-processing, and Pass-1 text-removal orchestration.

Stage: Stage 2 (Offline OCR & Text Removal — Multi-Pass Native/Scaled/CC-Residual OCR & Pass-1 Erasure).
Runs `YOLOv11n-Text` + `electronics_ocr` native passes, adaptive tiny-font upscaling, text-height normalization,
CC residual rescue, token classification/merging/clipping rescue, and wire-safe Pass-1 text erasure.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from ..common.part_registry import E24_MANTISSAS, KNOWN_PART_HINTS as _KNOWN_PART_HINTS
from ..common.scale import param as _sp
from backend.recognition.core.vector_graph import AnnotatedTextToken
from . import electronics_ocr as _electronics_ocr
from . import engine as _ocr_engine_mod
from .associate import _link_stacked_multi_refdes
from .cc_residual import _extract_cc_residual_raw_items
from .classify import (
    _match_part_number,
    classify_text_token,
    classify_token_category,
    electronics_domain_bonus,
    parse_shared_legend,
)
from .common import (
    _get_token_extra,
    _has_ascii_alnum,
    _is_coil_loop_gibberish,
    _set_token_extra,
    _strip_edge_noise,
)
from .ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from .preprocess import (
    _apply_red_ink_dc_voltage_filter,
    _clean_stipple_for_ocr,
    _is_red_ink_bbox,
    _resolve_color_bgr,
)
from .primitives import (
    direction_to_angle,
    recover_missing_decimal_dot,
)
from .raw_box import (
    _dedup_raw_ocr_boxes,
    _extract_tokens_from_raw_box,
    _should_accept_raw_box_text,
    _should_keep_bare_value_token,
)
from .repair import _repair_part_number_ocr
from .subscript_refdes import rescue_subscript_refdes_tokens
from .text_remover import TextRemovalBox, remove_text_from_schematic

_log = logging.getLogger(__name__)

_RE_DECIMAL_RECOVERY_CAND = re.compile(
    r"^(?:[1-9]\s?[0-9][KkMmUuPpNn]|[RrCcLl]\d{1,2}[1-9][0-9][KkMm]|[1-9][0-9]/\d{1,3}V?)$"
)

_RE_SHORT_PORT_PROSE_KEEP = re.compile(
    r"^(?:AM|FM|ANT|EXT|GND|AUX|TAPE|PHONO|PRE|MAIN|OUT|IN|MIC|SPK?|REC|PB|MON|MUT|MET|"
    r"S\.?MET|IND|IF|RF|AF|OSC|DET|B[+-]|[+-]B|VCC|VDD|VSS|AM-?EXT|FM-?ANT|AM-?ANT)$"
)

_NativeRec = Tuple[Any, str, float, str]
_RawOcrItem = Tuple[List[List[float]], str, float, str, Dict[str, Any]]
_E24_DECADE_VALUES = frozenset(E24_MANTISSAS)


def _build_edge_clipped_pn_indexes() -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Precompute left-clipped suffix and right-clipped prefix lookup tables from `_KNOWN_PART_HINTS`.

    Stage: Stage 2 (Offline OCR & Text Removal — Clipped Part-Number Index Setup).
    Inputs: None (reads module-level `_KNOWN_PART_HINTS` registry).
    Outputs: `(edge_suffix_to_parts, edge_prefix_to_parts)` dicts mapping clipped fragments to matching known part numbers.
    """
    edge_suffix_to_parts: Dict[str, List[str]] = {}
    edge_prefix_to_parts: Dict[str, List[str]] = {}
    for part in _KNOWN_PART_HINTS:
        n = len(part)
        for drop in (1, 2):
            if n - drop >= 4:
                suf = part[drop:]
                if any(c.isalpha() for c in suf) and sum(c.isdigit() for c in suf) >= 3:
                    edge_suffix_to_parts.setdefault(suf, []).append(part)
        for drop in (1, 2, 3):
            if n - drop >= 4:
                pref = part[: n - drop]
                if any(c.isalpha() for c in pref) and any(c.isdigit() for c in pref):
                    edge_prefix_to_parts.setdefault(pref, []).append(part)
    return edge_suffix_to_parts, edge_prefix_to_parts


_EDGE_PN_SUFFIX_MAP, _EDGE_PN_PREFIX_MAP = _build_edge_clipped_pn_indexes()


def _native_norm_semi_prefix(s: str) -> str:
    """Normalize Greek micro glyphs (`μ`, `µ`, `Μ`) to uppercase ASCII `U` for semiconductor prefix matching.

    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: `s` (raw prefix string).
    Outputs: Uppercased ASCII-normalized prefix string.
    """
    return s.replace("μ", "U").replace("µ", "U").replace("Μ", "U").upper()


def _native_fallback_engine_pass(
    eng: Any,
    img_bgr: np.ndarray,
    eff_conf: float,
    min_rec_score: float,
) -> List[_RawOcrItem]:
    """Invoke a legacy or mock callable OCR engine and normalize detections into `_RawOcrItem` tuples.

    Stage: Stage 2 (Offline OCR & Text Removal — Native OCR Pass).
    Inputs: `eng` (callable `(img_bgr, box_thresh, text_score)`), `img_bgr` (BGR image in `work_px`), `eff_conf`, `min_rec_score`.
    Outputs: List of horizontal `_RawOcrItem` tuples `(quad, text, score, "H", meta)`.
    """
    out: List[_RawOcrItem] = []
    res_fb, _ = eng(img_bgr, box_thresh=eff_conf, text_score=min_rec_score)
    if res_fb:
        for box, txt, sc in res_fb:
            pts = [[float(pt[0]), float(pt[1])] for pt in box]
            out.append(
                (
                    pts,
                    str(txt),
                    float(sc),
                    "H",
                    {
                        "source": "yolo_text",
                        "det_conf": float(sc),
                        "eocr_verified": True,
                        "eocr_score": float(sc),
                        "native_eocr": True,
                    },
                )
            )
    return out


def _native_build_output(
    recognized: List[_NativeRec],
    img_bgr: np.ndarray,
    h_img: int,
    w_img: int,
    min_rec_score: float,
) -> List[_RawOcrItem]:
    """Filter native detections, apply pixel-verified decimal-dot recovery, and emit `_RawOcrItem` tuples.

    Rotates vertical (`V`/`V_DOWN`) crops upright before checking missing decimal dots (e.g., `47M` -> `4.7M`).
    Stage: Stage 2 (Offline OCR & Text Removal — Native OCR Pass).
    Inputs: `recognized` (`(det, text, score, dir)` list), `img_bgr` (BGR image of shape `(h_img, w_img, 3)`), `h_img`, `w_img`, `min_rec_score`.
    Outputs: List of `_RawOcrItem` tuples with `quad`, repaired text, score, direction, and YOLO/eOCR metadata.
    """
    out: List[_RawOcrItem] = []
    for det, raw_txt, sc, tdir in recognized:
        txt_s = (raw_txt or "").strip()
        sc_f = float(sc)
        if not det.is_prose:
            if not txt_s or sc_f < min_rec_score:
                continue
            if "." not in txt_s and _RE_DECIMAL_RECOVERY_CAND.fullmatch(txt_s):
                bx, by, bw_b, bh_b = det.bbox
                px0 = max(0, bx - 2)
                py0 = max(0, by - 2)
                px1 = min(w_img, bx + bw_b + 2)
                py1 = min(h_img, by + bh_b + 2)
                if px1 > px0 + 4 and py1 > py0 + 4:
                    crop_d = img_bgr[py0:py1, px0:px1]
                    if tdir == "V":
                        crop_d = cv2.rotate(crop_d, cv2.ROTATE_90_CLOCKWISE)
                    elif tdir == "V_DOWN":
                        crop_d = cv2.rotate(crop_d, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    txt_s = recover_missing_decimal_dot(txt_s, crop_d)

        meta: Dict[str, Any] = {
            "source": "yolo_text",
            "class_name": det.class_name,
            "det_conf": float(det.confidence),
            "is_subscript": bool(det.is_subscript),
            "is_prose": bool(det.is_prose),
            "eocr_verified": True,
            "eocr_score": sc_f,
            "native_eocr": True,
        }
        out.append((det.quad, txt_s, sc_f, tdir, meta))
    return out


def _run_native_schematic_ocr_pass(
    eng: Any,
    img_bgr: np.ndarray,
    cfg: OCRRecallConfig,
    *,
    conf_thresh: Optional[float] = None,
) -> List[_RawOcrItem]:
    """Execute one RapidOCR-free native ONNX schematic OCR pass (`YOLOv11n-Text` + `electronics_ocr`).

    Detects all 5 text classes, recognizes H and dual-orientation V boxes, and runs decimal-dot recovery; falls back to callable mock engines when `detect_and_recognize` is absent.
    Stage: Stage 2 (Offline OCR & Text Removal — Native OCR Pass).
    Inputs: `eng` (OCR engine instance), `img_bgr` (BGR `uint8` image), `cfg` (`OCRRecallConfig`), optional `conf_thresh` override.
    Outputs: List of `_RawOcrItem` tuples in `img_bgr` pixel coordinates (empty if image is empty or no detections pass).
    """
    if img_bgr is None or img_bgr.size == 0:
        return []

    eff_conf = float(conf_thresh) if conf_thresh is not None else float(cfg.yolo_text_conf_thresh)
    min_rec_score = float(cfg.native_eocr_min_score)

    if not hasattr(eng, "detect_and_recognize"):
        return _native_fallback_engine_pass(eng, img_bgr, eff_conf, min_rec_score)

    recognized, _ = eng.detect_and_recognize(
        img_bgr,
        conf_thresh=eff_conf,
        iou_thresh=float(cfg.yolo_text_iou_thresh),
        include_prose=bool(cfg.yolo_text_include_prose),
        strip_borders=True,
    )
    if not recognized:
        return []

    h_img, w_img = img_bgr.shape[:2]
    return _native_build_output(recognized, img_bgr, h_img, w_img, min_rec_score)


def _median_horizontal_box_height(raw_ocr_items: List[_RawOcrItem]) -> float:
    """Compute the median height in pixels of non-prose horizontal raw OCR boxes.

    Stage: Stage 2 (Offline OCR & Text Removal — Adaptive Tiny-Font Detection).
    Inputs: `raw_ocr_items` (list of `_RawOcrItem` quads in `work_px`).
    Outputs: Median horizontal box height as a float in pixels (defaults to `20.0` if no horizontal boxes exist).
    """
    horiz_bhs = [
        max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0])
        for it in raw_ocr_items
        if not it[4].get("is_prose")
        and (max(pt[0] for pt in it[0]) - min(pt[0] for pt in it[0]))
        >= (max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0]))
    ]
    return float(np.median(horiz_bhs)) if horiz_bhs else 20.0


_NativeBoxSummary = Tuple[int, float, float, float, float, float, float, bool, bool, str, str]


def _summarize_native_boxes(raw_ocr_items: List[_RawOcrItem]) -> List[_NativeBoxSummary]:
    """Precompute axis-aligned bounds, domain-role flags, scores, and coil-gibberish tags for native raw boxes.

    Stage: Stage 2 (Offline OCR & Text Removal — Multi-Scale OCR Merge).
    Inputs: `raw_ocr_items` (native-pass `_RawOcrItem` sequence in `work_px`).
    Outputs: List of `_NativeBoxSummary` tuples `(idx, x0, y0, x1, y1, score, bonus, is_valid, is_coil, text, role)`.
    """
    native_boxes: List[_NativeBoxSummary] = []
    for ni, (nb, ntxt, nsc, _, nmeta) in enumerate(raw_ocr_items):
        nxs = [float(p[0]) for p in nb]
        nys = [float(p[1]) for p in nb]
        n_prose = bool(nmeta.get("is_prose") or nmeta.get("class_name") == "text_prose")
        n_role = classify_text_token(ntxt).get("role", "other") if not n_prose else "prose"
        n_valid = n_role in ("part_number", "refdes", "value", "net")
        n_coil = _is_coil_loop_gibberish(ntxt)
        native_boxes.append(
            (ni, min(nxs), min(nys), max(nxs), max(nys), float(nsc), electronics_domain_bonus(ntxt), n_valid, n_coil, str(ntxt or ""), n_role)
        )
    return native_boxes


def _upscale_beats_native(
    ov_natives: List[Tuple[int, float, float, bool, str, str]],
    txt: str,
    sc: float,
    u_role: str,
    u_valid: bool,
    ub: float,
    up_scale: float,
    domain_new_only: bool,
) -> bool:
    """Decide whether a scaled-pass read should replace its overlapping native-pass reads.

    Prefers non-domain-to-domain upgrades, higher domain bonus/confidence (`+0.04`), or clean 2x tiny-font extensions.
    Stage: Stage 2 (Offline OCR & Text Removal — Multi-Scale OCR Merge).
    Inputs: `ov_natives` (overlapping native summaries `(idx, score, bonus, valid, text, role)`), scaled-pass `txt`/`sc`/`u_role`/`u_valid`/`ub`, `up_scale`, `domain_new_only`.
    Outputs: `True` if the scaled read wins and should replace `ov_natives`; else `False`.
    """
    best_nb = max(x[2] for x in ov_natives)
    best_nsc = max(x[1] for x in ov_natives)
    any_nvalid = any(x[3] for x in ov_natives)
    tiny_2x_upgrade = False
    if (
        up_scale >= 1.8
        and not domain_new_only
        and u_valid
        and any_nvalid
        and len(ov_natives) == 1
        and ub >= best_nb - 1e-6
        and float(sc) >= 0.95
    ):
        u_cl = re.sub(r"\s+", "", str(txt or "")).upper()
        n_cl = re.sub(r"\s+", "", ov_natives[0][4]).upper()
        n_rl = ov_natives[0][5]
        if u_cl != n_cl and (
            (u_cl.startswith(n_cl) and len(u_cl) > len(n_cl))
            or (u_role == n_rl and len(u_cl) == len(n_cl) and float(sc) >= best_nsc - 0.02)
        ):
            tiny_2x_upgrade = True
    return (
        (u_valid and not any_nvalid)
        or (u_valid and any_nvalid and (ub > best_nb + 1e-6 or float(sc) > best_nsc + 0.04))
        or tiny_2x_upgrade
        or ((not u_valid) and (not any_nvalid) and float(sc) > best_nsc + 0.03)
    )


def _merge_upscale_items(
    raw_ocr_items: List[_RawOcrItem],
    up_items: List[_RawOcrItem],
    up_scale: float,
    *,
    skip_coil_native: bool = False,
    domain_new_only: bool = False,
) -> List[_RawOcrItem]:
    """Unscale and merge scaled-pass OCR items into native items by replacing inferior overlapping reads.

    Optionally blocks replacing coil-gibberish native boxes (`skip_coil_native`) and restricts new non-overlapping additions to confident domain tokens (`domain_new_only`).
    Stage: Stage 2 (Offline OCR & Text Removal — Multi-Scale OCR Merge).
    Inputs: `raw_ocr_items` (native items in `work_px`), `up_items` (items in `up_scale * work_px`), `up_scale` (float scale factor), `skip_coil_native`, `domain_new_only`.
    Outputs: Merged list of `_RawOcrItem` tuples in `work_px` with admitted scaled items tagged `source="upscale"`.
    """
    native_boxes = _summarize_native_boxes(raw_ocr_items)
    drop_native_idxs: Set[int] = set()
    added_up_items: List[_RawOcrItem] = []

    for box, txt, sc, tdir, meta in up_items:
        unscaled = [[float(pt[0]) / up_scale, float(pt[1]) / up_scale] for pt in box]
        uxs = [float(p[0]) for p in unscaled]
        uys = [float(p[1]) for p in unscaled]
        ux0, ux1, uy0, uy1 = min(uxs), max(uxs), min(uys), max(uys)
        uarea = max(1.0, (ux1 - ux0) * (uy1 - uy0))
        u_prose = bool(meta.get("is_prose") or meta.get("class_name") == "text_prose")
        u_role = classify_text_token(txt).get("role", "other") if not u_prose else "prose"
        u_valid = u_role in ("part_number", "refdes", "value", "net")
        ub = max(electronics_domain_bonus(txt), 0.30 if u_valid else 0.0)

        ov_natives: List[Tuple[int, float, float, bool, str, str]] = []
        any_coil = False
        for ni, nx0, ny0, nx1, ny1, nsc, nbonus, nvalid, ncoil, ntxt_s, nrole_s in native_boxes:
            iw = max(0.0, min(ux1, nx1) - max(ux0, nx0))
            ih = max(0.0, min(uy1, ny1) - max(uy0, ny0))
            if iw <= 0.0 or ih <= 0.0:
                continue
            inter = iw * ih
            narea = max(1.0, (nx1 - nx0) * (ny1 - ny0))
            if (inter / max(1.0, uarea + narea - inter) >= 0.25) or (inter / max(1.0, min(uarea, narea)) >= 0.50):
                ov_natives.append((ni, nsc, nbonus, nvalid, ntxt_s, nrole_s))
                if ncoil:
                    any_coil = True
        if skip_coil_native and any_coil:
            continue
        if ov_natives:
            if not _upscale_beats_native(ov_natives, txt, sc, u_role, u_valid, ub, up_scale, domain_new_only):
                continue
            for ni, _, _, _, _, _ in ov_natives:
                drop_native_idxs.add(ni)
        elif domain_new_only:
            dconf = float(meta.get("det_conf", sc))
            if u_prose or not u_valid or float(sc) < 0.72 or dconf < 0.42:
                continue

        m_up = dict(meta)
        m_up["source"] = "upscale"
        added_up_items.append((unscaled, txt, sc, tdir, m_up))

    kept = [it for ni, it in enumerate(raw_ocr_items) if ni not in drop_native_idxs] if drop_native_idxs else list(raw_ocr_items)
    kept.extend(added_up_items)
    return kept


def _domain_median_box_height(raw_ocr_items: List[_RawOcrItem], min_count: int = 8) -> Optional[float]:
    """Compute the median short-side height (px) of confident non-prose domain text boxes (H and V).

    Requires at least `min_count` qualifying boxes so non-text regions do not trigger rescaling.
    Stage: Stage 2 (Offline OCR & Text Removal — Text-Height Normalization).
    Inputs: `raw_ocr_items` (`_RawOcrItem` list in `work_px`), `min_count` (minimum qualifying box count, default `8`).
    Outputs: Median short-side pixel height as a float, or `None` if fewer than `min_count` boxes qualify.
    """
    hs: List[float] = []
    for box, txt, sc, _, meta in raw_ocr_items:
        if meta.get("is_prose") or meta.get("class_name") == "text_prose":
            continue
        if not (txt or "").strip() or float(sc) < 0.65:
            continue
        role = classify_text_token(txt).get("role", "other")
        if role not in ("refdes", "value", "part_number", "net", "voltage"):
            continue
        bw = max(pt[0] for pt in box) - min(pt[0] for pt in box)
        bh = max(pt[1] for pt in box) - min(pt[1] for pt in box)
        short = float(min(bw, bh))
        if short >= 6.0:
            hs.append(short)
    return float(np.median(hs)) if len(hs) >= min_count else None


def _text_norm_scale(med_bh: float) -> Optional[float]:
    """Compute the clamped text-height normalization scale factor for a secondary OCR pass.

    Returns `None` when `med_bh` already falls within `[ocr_norm_lo_ratio, ocr_norm_hi_ratio] * ocr_norm_target_px` or within 5% of `1.0`.
    Stage: Stage 2 (Offline OCR & Text Removal — Text-Height Normalization).
    Inputs: `med_bh` (median domain text short-side height in `work_px`).
    Outputs: Clamped resize scale factor as a float, or `None` if normalization is unnecessary.
    """
    if med_bh <= 0:
        return None
    tgt = float(_sp("ocr_norm_target_px"))
    if float(_sp("ocr_norm_lo_ratio")) * tgt <= med_bh <= float(_sp("ocr_norm_hi_ratio")) * tgt:
        return None
    f = tgt / med_bh
    f = float(min(float(_sp("ocr_norm_max_factor")), max(float(_sp("ocr_norm_min_factor")), f)))
    return None if abs(f - 1.0) <= 0.05 else f


def _run_scaled_ocr_pass(
    ocr: Any,
    ocr_rgb: np.ndarray,
    color_bgr: Optional[np.ndarray],
    cfg: OCRRecallConfig,
    w: int,
    h: int,
    up_scale: float,
) -> List[_RawOcrItem]:
    """Resize the schematic image by `up_scale` and run one native ONNX schematic OCR pass.

    Uses `INTER_CUBIC` for upscaling and `INTER_AREA` for downscaling, preferring aligned `color_bgr` when provided.
    Stage: Stage 2 (Offline OCR & Text Removal — Multi-Scale OCR Pass).
    Inputs: `ocr` (engine), `ocr_rgb`/`color_bgr` (`work_px` BGR images of size `(h, w)`), `cfg`, `w`, `h`, `up_scale`.
    Outputs: List of `_RawOcrItem` detections in scaled `(up_scale * work_px)` coordinates.
    """
    up_src = (
        color_bgr
        if (color_bgr is not None and color_bgr.ndim == 3 and color_bgr.shape[:2] == (h, w))
        else ocr_rgb
    )
    interp = cv2.INTER_CUBIC if up_scale > 1.0 else cv2.INTER_AREA
    up_rgb = cv2.resize(up_src, (int(round(w * up_scale)), int(round(h * up_scale))), interpolation=interp)
    return _run_native_schematic_ocr_pass(ocr, up_rgb, cfg)


def _apply_tiny_font_upscale_pass(
    ocr: Any,
    raw_ocr_items: List[_RawOcrItem],
    ocr_rgb: np.ndarray,
    color_bgr: Optional[np.ndarray],
    cfg: OCRRecallConfig,
    w: int,
    h: int,
    is_dense_sheet: bool,
) -> Tuple[List[_RawOcrItem], bool]:
    """Conditionally run and merge a 2.0x upscale OCR pass for tiny-font low-DPI images and overviews.

    Fires only when median horizontal text height falls below `14.5`/`14.2` px (skipped on high-DPI tiles).
    Stage: Stage 2 (Offline OCR & Text Removal — Adaptive Tiny-Font Upscale).
    Inputs: `ocr` (engine), `raw_ocr_items` (native items), `ocr_rgb`/`color_bgr`, `cfg`, `w`/`h` (`work_px`), `is_dense_sheet`.
    Outputs: `(merged_items, fired)` where `fired` is `True` if the 2.0x pass executed.
    """
    med_bh = _median_horizontal_box_height(raw_ocr_items)
    bh_limit = 14.5 if (not is_dense_sheet and max(w, h) <= 950) else 14.2
    if med_bh >= bh_limit:
        return raw_ocr_items, False
    up_items = _run_scaled_ocr_pass(ocr, ocr_rgb, color_bgr, cfg, w, h, 2.0)
    return _merge_upscale_items(raw_ocr_items, up_items, 2.0), True


def _collect_raw_ocr_items(
    ocr_rgb: np.ndarray,
    binary: np.ndarray,
    color_bgr: Optional[np.ndarray],
    cfg: OCRRecallConfig,
    w: int,
    h: int,
    is_dense_sheet: bool,
    *,
    norm_out: Optional[List[_RawOcrItem]] = None,
) -> List[_RawOcrItem]:
    """Collect multi-pass raw OCR items (native + optional 2x tiny-font upscale + CC residual + text-height norm).

    Populates `norm_out` with text-height-normalized items for token emission when enabled while returning baseline items so Pass-1 erasure masks stay invariant.
    Stage: Stage 2 (Offline OCR & Text Removal — Multi-Pass Raw OCR Collection).
    Inputs: `ocr_rgb` (stipple-cleaned BGR), `binary` (`uint8` foreground mask), optional `color_bgr`, `cfg`, `w`/`h` (`work_px`), `is_dense_sheet`, optional mutable `norm_out` list.
    Outputs: Baseline `_RawOcrItem` list (empty on error); optionally extends/clears `norm_out` in place.
    """
    raw_ocr_items: List[_RawOcrItem] = []
    try:
        ocr = _ocr_engine_mod._get_ocr_engine()

        primary_items = _run_native_schematic_ocr_pass(ocr, ocr_rgb, cfg)
        raw_ocr_items.extend(primary_items)

        tiny_fired = False
        if max(w, h) <= 2000 and raw_ocr_items:
            raw_ocr_items, tiny_fired = _apply_tiny_font_upscale_pass(
                ocr, raw_ocr_items, ocr_rgb, color_bgr, cfg, w, h, is_dense_sheet
            )

        cc_items: List[_RawOcrItem] = []
        if cfg.enable_cc_residual_pass and not (is_dense_sheet and max(w, h) > 2600):
            cc_items = _extract_cc_residual_raw_items(
                ocr_rgb,
                binary,
                raw_ocr_items,
                cfg,
                color_bgr=color_bgr,
            )
            raw_ocr_items.extend(cc_items)

        if norm_out is not None and _sp("ocr_norm_enabled") and not tiny_fired and max(w, h) <= 2000 and primary_items:
            dom_bh = _domain_median_box_height(primary_items)
            up_scale = _text_norm_scale(dom_bh) if dom_bh is not None else None
            if up_scale is not None:
                up_items = _run_scaled_ocr_pass(ocr, ocr_rgb, color_bgr, cfg, w, h, up_scale)
                merged = _merge_upscale_items(
                    primary_items, up_items, up_scale, skip_coil_native=True, domain_new_only=True
                )
                norm_out.extend(merged)
                norm_out.extend(cc_items)
    except Exception:
        raw_ocr_items = []
        if norm_out is not None:
            norm_out.clear()
    return raw_ocr_items


@dataclass
class _TokenEmitContext:
    """Mutable accumulation state shared across raw-box token emission in `extract_ocr_tokens`.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Carries `binary`, optional `color_bgr`, `cfg`, image bounds `(w, h)` in `work_px`, and output `tokens`/`removal_boxes`.
    """

    binary: np.ndarray
    color_bgr: Optional[np.ndarray]
    cfg: OCRRecallConfig
    w: int
    h: int
    tokens: List[AnnotatedTextToken] = field(default_factory=list)
    removal_boxes: List[Any] = field(default_factory=list)


def _prose_box_keeps_tokens(raw_txt: str) -> bool:
    """Check whether a `text_prose` box still contains structured electronics metadata worth emitting as tokens.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `raw_txt` (raw OCR text from a prose detection).
    Outputs: `True` if `raw_txt` parses as a shared legend, known part number, or short port/rail tag; else `False`.
    """
    return bool(
        raw_txt.strip()
        and (
            parse_shared_legend(raw_txt) is not None
            or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
            or _RE_SHORT_PORT_PROSE_KEEP.fullmatch(raw_txt.strip().upper())
        )
    )


def _is_giant_banner_box(raw_txt: str, tdir: str, bw: int, bh: int, w: int, h: int) -> bool:
    """Detect oversized title-block banners that should be erased without emitting component tokens.

    Exempts tall narrow vertical labels and wide legends, part numbers, or RefDes headers.
    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `raw_txt`, orientation `tdir`, box size `bw`/`bh` and image size `w`/`h` in `work_px`.
    Outputs: `True` if the box exceeds banner size thresholds and is not an exempted vertical/header label; else `False`.
    """
    is_vertical_label = (
        (tdir in ("V", "V_DOWN") or bh > bw * 1.35)
        and bw <= max(70, int(w * 0.11))
        and bh <= int(h * 0.48)
    )
    is_wide_part_or_legend = bool(
        bh <= h * 0.22
        and bw <= w * 0.72
        and raw_txt.strip()
        and (
            parse_shared_legend(raw_txt) is not None
            or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
            or classify_text_token(raw_txt).get("role") in ("part_number", "refdes", "multi_refdes")
        )
    )
    return (bw > w * 0.34 or (bh > h * 0.15 and not is_vertical_label)) and not is_wide_part_or_legend


def _erase_only_removal_box(
    ctx: _TokenEmitContext,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    raw_txt: str,
    score: float,
    det_conf: float,
    tdir: str,
    src_tag: str,
    is_prose: bool,
) -> Any:
    """Construct a `TextRemovalBox` for an erase-only region (prose or giant banner) without token metadata.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `ctx`, clipped box coords `bx0/by0/bx1/by1` in `work_px`, `raw_txt`, `score`, `det_conf`, `tdir`, `src_tag`, `is_prose`.
    Outputs: `TextRemovalBox` populated with red-ink classification from `ctx.color_bgr`.
    """
    is_red = bool(
        ctx.color_bgr is not None
        and _is_red_ink_bbox(ctx.color_bgr, bx0, by0, bx1, by1, src_w=ctx.w, src_h=ctx.h)
    )
    return TextRemovalBox(
        x0=bx0,
        y0=by0,
        x1=bx1,
        y1=by1,
        raw_text=str(raw_txt or ""),
        score=float(score),
        det_conf=det_conf,
        direction=str(tdir or "H"),
        source=src_tag,
        is_prose=is_prose,
        is_red_ink=is_red,
    )


def _strip_leading_wire_one(
    raw_txt: str,
    eff_dir: str,
    binary: np.ndarray,
    bx0: int,
    by0: int,
    by1: int,
    bw: int,
    bh: int,
    w: int,
    h: int,
) -> str:
    """Strip a spurious leading `'1'` caused by a vertical wire cutting the left edge of an E24 decimal resistor value.

    Only edits horizontal strings like `14.7K` -> `4.7K` when `binary` shows a continuous vertical column spanning `>= 1.45 * bh`.
    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `raw_txt`, `eff_dir`, `binary` (`uint8` mask), box coords `bx0/by0/by1/bw/bh`, and image size `w`/`h` in `work_px`.
    Outputs: Corrected text string (or unchanged `raw_txt` if the vertical-wire check does not match).
    """
    m_lead1 = re.fullmatch(r"1([1-9]\.[0-9])([KkMm])", raw_txt.strip())
    if m_lead1 and eff_dir == "H":
        base_dec = float(m_lead1.group(1))
        if round(base_dec, 1) in _E24_DECADE_VALUES and binary is not None and binary.size > 0:
            lx0 = max(0, bx0 - 3)
            lx1 = min(w, bx0 + max(5, bw // 5))
            wy0 = max(0, by0 - max(8, bh // 2))
            wy1 = min(h, by1 + max(8, bh // 2))
            if lx1 > lx0 and (wy1 - wy0) >= int(1.6 * bh):
                col_ink = (binary[wy0:wy1, lx0:lx1] > 0).sum(axis=0)
                if int(col_ink.max()) >= int(1.45 * bh):
                    raw_txt = f"{m_lead1.group(1)}{m_lead1.group(2)}"
    return raw_txt


def _build_raw_box_tokens(
    ctx: _TokenEmitContext,
    raw_txt: str,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    score: float,
    meta: Dict[str, Any],
    eff_dir: str,
    eff_ang: float,
) -> List[AnnotatedTextToken]:
    """Extract, annotate, red-ink-filter, and prune `AnnotatedTextToken` objects from one raw OCR box.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `ctx`, `raw_txt`, box bounds `bx0/by0/bx1/by1` in `work_px`, `score`, `meta`, effective `eff_dir`/`eff_ang`.
    Outputs: Filtered list of classified `AnnotatedTextToken` objects ready for `ctx.tokens`.
    """
    new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
    for t in new_toks:
        t.direction = eff_dir
        t.angle_deg = eff_ang
        if meta.get("source"):
            _set_token_extra(t, {"source": meta["source"]})
        t.category = classify_token_category(t)
    if ctx.color_bgr is not None:
        for t in new_toks:
            _apply_red_ink_dc_voltage_filter(t, ctx.color_bgr, src_w=ctx.w, src_h=ctx.h)
            t.category = classify_token_category(t)
    return [t for t in new_toks if _should_keep_bare_value_token(t, meta, ctx.cfg)]


def _token_removal_box(
    ctx: _TokenEmitContext,
    new_toks: List[AnnotatedTextToken],
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    raw_txt: str,
    score: float,
    det_conf: float,
    eff_dir: str,
    src_tag: str,
) -> Any:
    """Build a domain-annotated `TextRemovalBox` corresponding to one raw box and its emitted tokens.

    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `ctx`, emitted `new_toks`, box coords `bx0/by0/bx1/by1` in `work_px`, `raw_txt`, `score`, `det_conf`, `eff_dir`, `src_tag`.
    Outputs: `TextRemovalBox` tagged with red-ink status, sorted non-`other` `domain_roles`, and `has_hinted_value`.
    """
    color_bgr = ctx.color_bgr
    is_red_box = any(bool(_get_token_extra(t).get("is_red_ink")) for t in new_toks) or bool(
        color_bgr is not None and _is_red_ink_bbox(color_bgr, bx0, by0, bx1, by1, src_w=ctx.w, src_h=ctx.h)
    )
    dom_roles = tuple(sorted({t.role for t in new_toks if t.role != "other"}))
    has_hinted_val = any(t.role == "value" and t.comp_hint is not None for t in new_toks)
    return TextRemovalBox(
        x0=bx0,
        y0=by0,
        x1=bx1,
        y1=by1,
        raw_text=str(raw_txt or ""),
        score=float(score),
        det_conf=det_conf,
        direction=eff_dir,
        source=src_tag,
        is_prose=False,
        is_red_ink=is_red_box,
        has_domain_token=bool(dom_roles),
        domain_roles=dom_roles,
        has_hinted_value=has_hinted_val,
    )


def _emit_raw_box(
    ctx: _TokenEmitContext,
    box: List[List[float]],
    raw_txt: str,
    score: float,
    tdir: str,
    meta: Dict[str, Any],
) -> None:
    """Validate and convert one deduplicated raw OCR box into structured tokens and/or a text-removal box.

    Routes pure prose and giant banners to erase-only removal boxes, rejects gibberish/low-score reads, and emits tokens plus domain-tagged removal boxes for accepted text.
    Stage: Stage 2 (Offline OCR & Text Removal — Token Emission).
    Inputs: `ctx` (`_TokenEmitContext` mutated in place), `box` (4-point quad in `work_px`), `raw_txt`, `score`, `tdir`, `meta`.
    Outputs: None; appends to `ctx.tokens` and/or `ctx.removal_boxes` in place.
    """
    w, h = ctx.w, ctx.h
    xs = [int(round(pt[0])) for pt in box]
    ys = [int(round(pt[1])) for pt in box]
    bx0, bx1 = max(0, min(xs)), min(w, max(xs))
    by0, by1 = max(0, min(ys)), min(h, max(ys))
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 1 or bh <= 1:
        return

    det_conf = float(meta.get("det_conf", score))
    src_tag = str(meta.get("source") or "yolo_text")
    is_prose_det = bool(meta.get("is_prose") or meta.get("class_name") == "text_prose")

    if is_prose_det and not _prose_box_keeps_tokens(raw_txt):
        ctx.removal_boxes.append(
            _erase_only_removal_box(ctx, bx0, by0, bx1, by1, raw_txt, score, det_conf, tdir, src_tag, True)
        )
        return

    if (score < float(ctx.cfg.native_eocr_min_score) and not meta.get("eocr_verified")) or not raw_txt.strip():
        return

    if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
        return

    if _is_giant_banner_box(raw_txt, tdir, bw, bh, w, h):
        ctx.removal_boxes.append(
            _erase_only_removal_box(ctx, bx0, by0, bx1, by1, raw_txt, score, det_conf, tdir, src_tag, is_prose_det)
        )
        return

    if not _should_accept_raw_box_text(raw_txt, score, meta, ctx.cfg):
        return

    eff_dir = tdir if tdir in ("V", "V_DOWN") else ("V" if bh > 1.35 * max(1, bw) else "H")
    eff_ang = direction_to_angle(eff_dir)
    raw_txt = _strip_leading_wire_one(raw_txt, eff_dir, ctx.binary, bx0, by0, by1, bw, bh, w, h)
    new_toks = _build_raw_box_tokens(ctx, raw_txt, bx0, by0, bx1, by1, score, meta, eff_dir, eff_ang)
    ctx.tokens.extend(new_toks)
    ctx.removal_boxes.append(
        _token_removal_box(ctx, new_toks, bx0, by0, bx1, by1, raw_txt, score, det_conf, eff_dir, src_tag)
    )


def _rescue_subscript_refdes(
    gray: np.ndarray, tokens: List[AnnotatedTextToken], color_bgr: Optional[np.ndarray]
) -> None:
    """Run Pass-A subscript and garbled-RefDes rescue on emitted tokens in place, logging any optional failure.

    Stage: Stage 2 (Offline OCR & Text Removal — Subscript RefDes Rescue).
    Inputs: `gray` (grayscale or BGR `work_px` image), `tokens` (mutable token list), optional `color_bgr`.
    Outputs: None; mutates rescued/verified tokens in `tokens` in place via `rescue_subscript_refdes_tokens`.
    """
    try:
        src_g_sub = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
        rescue_subscript_refdes_tokens(
            src_g_sub,
            tokens,
            bgr=color_bgr,
            classify_fn=classify_text_token,
            classify_cat_fn=classify_token_category,
        )
    except Exception:
        _log.warning("ocr_annotator.extract_ocr_tokens: optional step failed", exc_info=True)


def _merged_bbox_token(
    ta: AnnotatedTextToken,
    tb: AnnotatedTextToken,
    text: str,
    role: str,
    comp_hint: Optional[str],
    **extra: Any,
) -> AnnotatedTextToken:
    """Construct a horizontal `AnnotatedTextToken` spanning the union bounding box of two fragments.

    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: fragment tokens `ta` and `tb` (with `(x, y, w, h)` bboxes in `work_px`), merged `text`, `role`, `comp_hint`, and optional `extra` dataclass kwargs.
    Outputs: New classified `AnnotatedTextToken` with union bbox, center `(cx, cy)`, and `min(ta.score, tb.score)`.
    """
    ax, ay, aw, ah = ta.bbox
    bx, by, bw, bh = tb.bbox
    mx0 = min(ax, bx)
    my0 = min(ay, by)
    mx1 = max(ax + aw, bx + bw)
    my1 = max(ay + ah, by + bh)
    nt = AnnotatedTextToken(
        text=text,
        raw_text=f"{ta.raw_text} {tb.raw_text}",
        cx=(mx0 + mx1) / 2.0,
        cy=(my0 + my1) / 2.0,
        bbox=(mx0, my0, max(1, mx1 - mx0), max(1, my1 - my0)),
        score=min(ta.score, tb.score),
        role=role,
        comp_hint=comp_hint,
        direction="H",
        angle_deg=0.0,
        **extra,
    )
    nt.category = classify_token_category(nt)
    return nt


def _is_known_part_or_grade(repaired: str) -> bool:
    """Check whether a repaired part-number candidate (or its stem minus a 1-letter grade suffix) is in `_KNOWN_PART_HINTS`.

    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: `repaired` (OCR-repaired uppercase part-number string).
    Outputs: `True` if `repaired` or its grade-stripped base exists in `_KNOWN_PART_HINTS`; else `False`.
    """
    if repaired in _KNOWN_PART_HINTS:
        return True
    return len(repaired) >= 5 and repaired[-1].isalpha() and repaired[:-1] in _KNOWN_PART_HINTS


def _merge_stacked_part_numbers(
    tokens: List[AnnotatedTextToken], ia: int, ta: AnnotatedTextToken, ta_txt: str, consumed: Set[int]
) -> Optional[AnnotatedTextToken]:
    """Merge a horizontal `other` prefix token with a vertically stacked numeric suffix token into a known part number.

    Checks alignment, height ratio, vertical gap, and `_KNOWN_PART_HINTS` match (both concatenated and hyphenated).
    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: `tokens` list, index `ia` and token `ta` with text `ta_txt`, mutable `consumed` index set.
    Outputs: Merged `AnnotatedTextToken` (adding both indices to `consumed`) or `None` if no valid stacked partner exists.
    """
    if ta.role != "other" or ta.direction != "H":
        return None
    ta_up = _strip_edge_noise(_native_norm_semi_prefix(ta_txt))
    if len(ta_up) < 2 or not any(ch.isalpha() for ch in ta_up):
        return None
    ax, ay, aw, ah = ta.bbox
    best_match: Optional[Tuple[float, int, AnnotatedTextToken, Tuple[str, str, Optional[str]]]] = None
    for ib, tb in enumerate(tokens):
        if ib == ia or ib in consumed or tb.role != "other" or tb.direction != "H":
            continue
        tb_up = _strip_edge_noise((tb.text or tb.raw_text or "").strip().upper())
        if len(tb_up) < 2 or not any(ch.isdigit() for ch in tb_up):
            continue
        bx, by, bw, bh = tb.bbox
        max_h = max(ah, bh, 1)
        if bh < 0.40 * ah or bh > 2.40 * ah:
            continue
        ygap = by - (ay + ah)
        if abs(ta.cx - tb.cx) > max(1.5 * max_h, 0.65 * max(aw, bw)):
            continue
        if not (-int(round(0.45 * max_h)) <= ygap <= max(24, int(round(0.85 * max_h)))):
            continue
        cands_str = [ta_up + tb_up]
        if "-" not in ta_up and "-" not in tb_up:
            cands_str.append(f"{ta_up}-{tb_up}")
        for cand in cands_str:
            rep = _repair_part_number_ocr(cand)
            if not _is_known_part_or_grade(rep) or _repair_part_number_ocr(tb_up) == rep:
                continue
            pn_m = _match_part_number(cand)
            if pn_m is not None:
                rank = abs(ygap) + 0.35 * abs(ta.cx - tb.cx)
                if best_match is None or rank < best_match[0]:
                    best_match = (rank, ib, tb, pn_m)
                break
    if best_match is None:
        return None
    _, best_ib, tb, pn_m = best_match
    nt = _merged_bbox_token(ta, tb, pn_m[0], "part_number", pn_m[1])
    consumed.add(ia)
    consumed.add(best_ib)
    return nt


def _merge_adjacent_part_numbers(
    tokens: List[AnnotatedTextToken], ia: int, ta: AnnotatedTextToken, ta_txt: str, consumed: Set[int]
) -> Optional[AnnotatedTextToken]:
    """Merge two same-row horizontally adjacent fragments into a verified known part number.

    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: `tokens` list, index `ia`, left fragment `ta` (`role` in `"other"`/`"refdes"`) and text `ta_txt`, mutable `consumed` index set.
    Outputs: Merged `AnnotatedTextToken` (adding both indices to `consumed`) or `None` if no valid right partner matches.
    """
    if ta.direction != "H" or ta.role not in ("other", "refdes"):
        return None
    ta_up = _strip_edge_noise(_native_norm_semi_prefix(ta_txt))
    if len(ta_up) < 2 or not any(ch.isalpha() for ch in ta_up):
        return None
    ax, ay, aw, ah = ta.bbox
    best_match: Optional[Tuple[float, int, AnnotatedTextToken, Tuple[str, str, Optional[str]]]] = None
    for ib, tb in enumerate(tokens):
        if ib == ia or ib in consumed or tb.direction != "H" or tb.role != "other":
            continue
        tb_up = _strip_edge_noise((tb.text or tb.raw_text or "").strip().upper())
        if not tb_up or not any(ch.isdigit() for ch in tb_up):
            continue
        bx, by, bw, bh = tb.bbox
        min_h = max(1, min(ah, bh))
        max_h = max(ah, bh, 1)
        if bh < 0.45 * ah or bh > 2.20 * ah:
            continue
        v_ov = min(ay + ah, by + bh) - max(ay, by)
        if v_ov < 0.55 * min_h:
            continue
        xgap = bx - (ax + aw)
        if not (-int(round(0.20 * max_h)) <= xgap <= max(12, int(round(0.65 * max_h)))):
            continue
        cand = ta_up + tb_up
        rep = _repair_part_number_ocr(cand)
        if not _is_known_part_or_grade(rep) or _repair_part_number_ocr(ta_up) == rep:
            continue
        pn_m = _match_part_number(cand)
        if pn_m is not None:
            rank = abs(xgap) + 0.35 * abs(ta.cy - tb.cy)
            if best_match is None or rank < best_match[0]:
                best_match = (rank, ib, tb, pn_m)
    if best_match is None:
        return None
    _, best_ib, tb, pn_m = best_match
    nt = _merged_bbox_token(ta, tb, pn_m[0], "part_number", pn_m[1])
    consumed.add(ia)
    consumed.add(best_ib)
    return nt


def _merge_split_tokens(tokens: List[AnnotatedTextToken]) -> List[AnnotatedTextToken]:
    """Merge horizontally adjacent or vertically stacked split part-number fragments across the token list.

    Stage: Stage 2 (Offline OCR & Text Removal — Split Token Merging).
    Inputs: `tokens` (list of `AnnotatedTextToken` objects in `work_px`).
    Outputs: Compacted list of `AnnotatedTextToken` with consumed fragment pairs replaced by merged part-number tokens.
    """
    consumed: Set[int] = set()
    merged_extra: List[AnnotatedTextToken] = []
    for ia, ta in enumerate(tokens):
        if ia in consumed:
            continue
        ta_txt = (ta.text or ta.raw_text or "").strip()
        nt = _merge_adjacent_part_numbers(tokens, ia, ta, ta_txt, consumed)
        if nt is None:
            nt = _merge_stacked_part_numbers(tokens, ia, ta, ta_txt, consumed)
        if nt is not None:
            merged_extra.append(nt)
    if consumed:
        tokens = [t for idx_t, t in enumerate(tokens) if idx_t not in consumed] + merged_extra
    return tokens


def _complete_edge_clipped_part(tok: AnnotatedTextToken, t_up: str, w: int) -> bool:
    """Complete a left-edge-clipped or classify a right-edge-clipped part number when `_KNOWN_PART_HINTS` resolves uniquely.

    Protects plain numeric RefDes tokens at the left border (`tx <= 4`) from being mis-completed into transistor part numbers.
    Stage: Stage 2 (Offline OCR & Text Removal — Clipped Part-Number Rescue).
    Inputs: `tok` (`AnnotatedTextToken` mutated in place), uppercase text `t_up`, image width `w` in `work_px`.
    Outputs: `True` if `tok` was upgraded to `role="part_number"` in place; else `False`.
    """
    tx, _ty, tw, _th = tok.bbox
    if len(t_up) < 4:
        return False

    # Left image edge: recover unique 1..2-char clipped prefix (e.g. 'C380A' -> '2SC380A', 'S2473' -> '1S2473').
    # Never overwrite a plain numeric RefDes ('C307', 'C547', 'D135') at the left border (which collides with BC307/BC547/BD135!).
    is_plain_numeric_refdes = (tok.role == "refdes" and t_up[-1].isdigit())
    if tx <= 4 and tok.role != "part_number" and not is_plain_numeric_refdes and not t_up.isdigit():
        matches = _EDGE_PN_SUFFIX_MAP.get(t_up)
        grade_sfx = ""
        if not matches and len(t_up) >= 5 and t_up[-1].isalpha():
            matches = _EDGE_PN_SUFFIX_MAP.get(t_up[:-1])
            grade_sfx = t_up[-1]
        if matches:
            hints = {_KNOWN_PART_HINTS[p] for p in matches}
            if len(hints) == 1:
                min_drop = min(len(p) for p in matches)
                best_parts = [p for p in matches if len(p) == min_drop]
                if len(best_parts) == 1:
                    pn_m = _match_part_number(best_parts[0] + grade_sfx)
                    if pn_m is not None:
                        tok.text = pn_m[0]
                        tok.role = "part_number"
                        tok.comp_hint = pn_m[1]
                        tok.category = classify_token_category(tok)
                        return True

    # Right image edge: classify unique-kind right-clipped known prefix (e.g. 'HA120' -> ic, '2SC181' -> npn)
    if (tx + tw) >= (w - 4) and tok.role == "other":
        matches = _EDGE_PN_PREFIX_MAP.get(t_up)
        if matches:
            hints = {_KNOWN_PART_HINTS[p] for p in matches}
            if len(hints) == 1:
                tok.text = t_up
                tok.role = "part_number"
                tok.comp_hint = next(iter(hints))
                tok.category = classify_token_category(tok)
                return True
    return False


def _rescue_right_clipped_interior_parts(
    gray: Optional[np.ndarray],
    tokens: List[AnnotatedTextToken],
    removal_boxes: Optional[List[Any]],
) -> None:
    """Re-crop and verify right-clipped interior known-part prefixes by extending their bboxes rightward.

    Batches extended crops through `electronics_ocr.recognize_general_ocr_crops` and updates matching tokens and removal boxes in place.
    Stage: Stage 2 (Offline OCR & Text Removal — Clipped Part-Number Rescue).
    Inputs: optional grayscale `gray` (`work_px`), mutable `tokens` list, optional mutable `removal_boxes` list.
    Outputs: None; upgrades confirmed part numbers in `tokens` and appends corresponding `TextRemovalBox` entries in place.
    """
    if gray is None or gray.size == 0:
        return
    h, gw = gray.shape[:2]
    cands: List[Tuple[AnnotatedTextToken, str, Tuple[int, int, int, int], np.ndarray]] = []
    for tok in tokens:
        if tok.role != "other" or tok.direction != "H":
            continue
        t_up = (tok.text or tok.raw_text or "").strip().upper()
        tx, ty, tw, th = tok.bbox
        if th < 16 or tw < 16 or t_up not in _EDGE_PN_PREFIX_MAP:
            continue
        ex0, ey0 = max(0, tx - 3), max(0, ty - 3)
        ex1, ey1 = min(gw, tx + tw + int(round(0.55 * th))), min(h, ty + th + 3)
        if ex1 - ex0 <= tw + 6 or ey1 <= ey0 + 4:
            continue
        if any(
            other is not tok
            and tx + tw - 2 <= other.bbox[0] < ex1 - 2
            and min(other.bbox[1] + other.bbox[3], ey1) - max(other.bbox[1], ey0) >= int(0.45 * th)
            for other in tokens
        ):
            continue
        sub = gray[ey0:ey1, ex0:ex1]
        if sub.size > 0:
            cands.append((tok, t_up, (ex0, ey0, ex1, ey1), sub))
    if not cands:
        return
    try:
        preds = _electronics_ocr.recognize_general_ocr_crops([c[3] for c in cands])
    except Exception:
        _log.warning("extract._rescue_right_clipped_interior_parts: crop recognition failed", exc_info=True)
        return
    for (tok, t_up, (ex0, ey0, ex1, ey1), _sub), (pred, conf) in zip(cands, preds):
        if float(conf) < 0.85 or not pred:
            continue
        info = classify_text_token(pred)
        if info.get("role") != "part_number":
            continue
        pn_txt = str(info.get("text") or "").strip()
        if len(pn_txt) <= len(t_up) or not pn_txt.upper().startswith(t_up):
            continue
        tok.text, tok.raw_text, tok.role = pn_txt, pred, "part_number"
        tok.comp_hint = info.get("comp_hint")
        tok.category = classify_token_category(tok)
        tok.bbox = (ex0, ey0, ex1 - ex0, ey1 - ey0)
        tok.cx, tok.cy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        tok.score = max(float(tok.score), float(conf))
        if removal_boxes is not None:
            removal_boxes.append(
                TextRemovalBox(
                    x0=ex0, y0=ey0, x1=ex1, y1=ey1, raw_text=pn_txt, score=float(conf),
                    det_conf=float(conf), direction="H", source="right_clipped_pn_rescue",
                    is_prose=False, is_red_ink=False, has_domain_token=True, domain_roles=("part_number",),
                )
            )


def _rescue_clipped_part_numbers(
    gray: Optional[np.ndarray],
    tokens: List[AnnotatedTextToken],
    w: int,
    *,
    removal_boxes: Optional[List[Any]] = None,
) -> None:
    """Run image-edge part-number completion and interior right-clipped part-number pixel rescue in place.

    Stage: Stage 2 (Offline OCR & Text Removal — Clipped Part-Number Rescue).
    Inputs: optional grayscale `gray`, mutable `tokens` list, image width `w` (`work_px`), optional mutable `removal_boxes`.
    Outputs: None; mutates rescued tokens in `tokens` and appends newly extended boxes to `removal_boxes`.
    """
    if not tokens:
        return
    for tok in tokens:
        t_up = (tok.text or tok.raw_text or "").strip().upper()
        _complete_edge_clipped_part(tok, t_up, w)
    _rescue_right_clipped_interior_parts(gray, tokens, removal_boxes)


def _forward_suppressed_raw_boxes_for_erasure(
    raw_ocr_items: List[_RawOcrItem],
    removal_boxes: List[Any],
    color_bgr: Optional[np.ndarray],
    w: int,
    h: int,
) -> None:
    """Forward high-confidence deduplication-suppressed raw boxes into `removal_boxes` for text erasure only.

    Admits native/upscale detections with `det_conf >= 0.45` and `< 65%` overlap with existing removal boxes without emitting tokens.
    Stage: Stage 2 (Offline OCR & Text Removal — Erasure Box Forwarding).
    Inputs: `raw_ocr_items`, mutable `removal_boxes` list, optional `color_bgr`, image bounds `w`/`h` in `work_px`.
    Outputs: None; appends `TextRemovalBox` objects to `removal_boxes` in place.
    """
    existing_rem_rects = [(b.x0, b.y0, b.x1, b.y1) for b in removal_boxes]
    for r_box, r_txt, r_sc, r_dir, r_meta in raw_ocr_items:
        r_src = str(r_meta.get("source") or "yolo_text")
        if r_src not in ("yolo_text", "upscale"):
            continue
        r_dconf = float(r_meta.get("det_conf", r_sc))
        r_prose = bool(r_meta.get("is_prose") or r_meta.get("class_name") == "text_prose")
        if r_dconf < 0.45:
            continue
        if (not r_prose) and (float(r_sc) < 0.45 or not (r_txt or "").strip()):
            continue
        rxs = [int(round(pt[0])) for pt in r_box]
        rys = [int(round(pt[1])) for pt in r_box]
        rx0, rx1 = max(0, min(rxs)), min(w, max(rxs))
        ry0, ry1 = max(0, min(rys)), min(h, max(rys))
        if rx1 <= rx0 + 1 or ry1 <= ry0 + 1:
            continue
        r_area = float((rx1 - rx0) * (ry1 - ry0))
        if any(
            max(0, min(rx1, ex1) - max(rx0, ex0)) * max(0, min(ry1, ey1) - max(ry0, ey0)) / r_area >= 0.65
            for ex0, ey0, ex1, ey1 in existing_rem_rects
        ):
            continue
        r_info = classify_text_token(r_txt) if (r_txt and not r_prose) else {"role": "other", "comp_hint": None}
        r_role = str(r_info.get("role", "other"))
        r_red = bool(color_bgr is not None and _is_red_ink_bbox(color_bgr, rx0, ry0, rx1, ry1, src_w=w, src_h=h))
        removal_boxes.append(
            TextRemovalBox(
                x0=rx0,
                y0=ry0,
                x1=rx1,
                y1=ry1,
                raw_text=str(r_txt or ""),
                score=float(r_sc),
                det_conf=r_dconf,
                direction=str(r_dir or "H"),
                source=r_src,
                is_prose=r_prose,
                is_red_ink=r_red,
                has_domain_token=(r_role != "other"),
                domain_roles=(r_role,) if r_role != "other" else (),
                has_hinted_value=bool(r_role == "value" and r_info.get("comp_hint") is not None),
            )
        )
        existing_rem_rects.append((rx0, ry0, rx1, ry1))


def extract_ocr_tokens(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
    bgr: Optional[np.ndarray] = None,
    recall_config: Optional[OCRRecallConfig] = None,
    erasure_out: Optional[Dict[str, Any]] = None,
    stroke_w: Optional[float] = None,
) -> Tuple[List[AnnotatedTextToken], np.ndarray]:
    """Run the full Stage 2 offline OCR recall pipeline and wire-safe Pass-1 text erasure on a schematic image.

    Orchestrates stipple cleaning, native/upscale/CC-residual/text-norm passes, token emission, subscript/split/clipped rescues, stacked multi-RefDes linking, and `remove_text_from_schematic`.
    Stage: Stage 2 (Offline OCR & Text Removal — Primary OCR & Pass-1 Erasure Orchestration).
    Inputs: `gray` (grayscale or BGR `work_px` image), `binary` (`uint8` foreground mask), `is_dense_sheet`, `min_wire_length`, optional `bgr`/`recall_config`/`erasure_out`/`stroke_w`.
    Outputs: `(tokens, no_text_binary)` tuple; when `erasure_out` is provided, populates `gray_erase_mask`, `erased_boxes`, `pass1_boxes`, and `stats` in place.
    """
    tokens: List[AnnotatedTextToken] = []
    no_text_bin = binary.copy()

    if gray is None or binary is None or gray.size == 0 or binary.size == 0:
        return tokens, no_text_bin

    cfg = get_ocr_recall_config(recall_config)
    rgb = gray if gray.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = binary.shape[:2]
    color_bgr = _resolve_color_bgr(gray, bgr)

    ocr_rgb = rgb if is_dense_sheet else _clean_stipple_for_ocr(rgb, binary)

    norm_raw_items: List[_RawOcrItem] = []
    raw_ocr_items = _collect_raw_ocr_items(
        ocr_rgb, binary, color_bgr, cfg, w, h, is_dense_sheet, norm_out=norm_raw_items
    )
    if not raw_ocr_items:
        return tokens, no_text_bin

    def _finalize_items(
        items: List[_RawOcrItem], *, collect_removal: bool, need_tokens: bool = True
    ) -> Tuple[List[AnnotatedTextToken], List[Any]]:
        """Deduplicate a raw OCR item set, emit tokens/removal boxes, and run Stage 2 token post-processing.

        Stage: Stage 2 (Offline OCR & Text Removal — Token Finalization).
        Inputs: `items` (`_RawOcrItem` list in `work_px`), `collect_removal` (build Pass-1 removal boxes), `need_tokens` (run subscript, split-part, clipped-part, and multi-RefDes passes).
        Outputs: `(out_toks, rem)` tuple of finalized `AnnotatedTextToken`s and `TextRemovalBox`es.
        """
        res_boxes = _dedup_raw_ocr_boxes(items, return_meta=True)
        out_toks: List[AnnotatedTextToken] = []
        ctx = _TokenEmitContext(binary=binary, color_bgr=color_bgr, cfg=cfg, w=w, h=h, tokens=out_toks)
        for box, raw_txt, score, tdir, meta in res_boxes:
            _emit_raw_box(ctx, box, raw_txt, score, tdir, meta)
        if need_tokens:
            _rescue_subscript_refdes(gray, out_toks, color_bgr)
        rem: List[Any] = []
        if collect_removal:
            rem = ctx.removal_boxes
            _forward_suppressed_raw_boxes_for_erasure(items, rem, color_bgr, w, h)
        if need_tokens:
            out_toks = _merge_split_tokens(out_toks)
            _rescue_clipped_part_numbers(src_g_prb, out_toks, w, removal_boxes=(rem if collect_removal else None))
            _link_stacked_multi_refdes(out_toks)
        return out_toks, rem

    src_g_prb = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    tokens, removal_boxes = _finalize_items(
        raw_ocr_items, collect_removal=True, need_tokens=not bool(norm_raw_items)
    )
    if norm_raw_items:
        tokens, _ = _finalize_items(norm_raw_items, collect_removal=False, need_tokens=True)

    rem_res = remove_text_from_schematic(
        binary,
        removal_boxes,
        gray=src_g_prb,
        bgr=color_bgr,
        min_wire_length=min_wire_length,
        stroke_w=stroke_w,
        cfg=cfg,
        is_pass2=False,
    )
    no_text_bin = rem_res.no_text_binary
    if erasure_out is not None:
        erasure_out["gray_erase_mask"] = rem_res.gray_erase_mask
        erasure_out["erased_boxes"] = rem_res.erased_boxes
        erasure_out["pass1_boxes"] = [(b.x0, b.y0, b.x1, b.y1) for b in removal_boxes]
        erasure_out["stats"] = rem_res.stats

    return tokens, no_text_bin
