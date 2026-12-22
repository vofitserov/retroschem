"""Full-page OCR token extraction (native passes, connected-component residual rescue)."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.color import chromatic_mask
from ..common.scale import param as _sp
from ..vector_decomp.ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from ..vector_decomp.schema import AnnotatedTextToken
from .engine import _get_ocr_engine
from .parts import _KNOWN_PART_HINTS
from .common import (
    _RE_SHORT_NUM_OR_VOLT,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _get_token_extra,
    _has_ascii_alnum,
    _is_coil_loop_gibberish,
    _set_token_extra,
    _strip_edge_noise,
)
from .classify import (
    _match_part_number,
    _quick_domain_bonus,
    classify_text_token,
    classify_token_category,
    parse_shared_legend,
)
from .repair import _repair_part_number_ocr
from .raw_box import (
    _dedup_raw_ocr_boxes,
    _extract_tokens_from_raw_box,
    _should_accept_raw_box_text,
    _should_keep_bare_value_token,
    _split_merged_raw_boxes_with_eocr,
)
from .preprocess import (
    _apply_red_ink_dc_voltage_filter,
    _clean_stipple_for_ocr,
    _is_red_ink_bbox,
    _resolve_color_bgr,
)
from .associate import _link_stacked_multi_refdes

_log = logging.getLogger("backend.vector_decomp.ocr_annotator")


_RE_DECIMAL_RECOVERY_CAND = re.compile(
    r"^(?:[1-9]\s?[0-9][KkMmUuPpNn]|[RrCcLl]\d{1,2}[1-9][0-9][KkMm]|[1-9][0-9]/\d{1,3}V?)$"
)


_RE_SHORT_PORT_PROSE_KEEP = re.compile(
    r"^(?:AM|FM|ANT|EXT|GND|AUX|TAPE|PHONO|PRE|MAIN|OUT|IN|MIC|SPK?|REC|PB|MON|MUT|MET|"
    r"S\.?MET|IND|IF|RF|AF|OSC|DET|B[+-]|[+-]B|VCC|VDD|VSS|AM-?EXT|FM-?ANT|AM-?ANT)$"
)


_NativeRec = Tuple[Any, str, float, str]

# Derive 2-char semiconductor/IC prefixes directly from _KNOWN_PART_HINTS (plus 'PC' for stripped 'μPC')
_NATIVE_SEMI_PREFIXES: Tuple[str, ...] = tuple(
    sorted({k[:2] for k in _KNOWN_PART_HINTS if len(k) >= 4} | {"PC"})
)


def _build_clipped_pn_indexes() -> Tuple[
    Dict[str, List[str]],
    Dict[str, List[str]],
    frozenset[str],
    frozenset[str],
]:
    """Precompute generic prefix/suffix lookup tables from `_KNOWN_PART_HINTS` for clipped-part rescue."""
    edge_suffix_to_parts: Dict[str, List[str]] = {}
    edge_prefix_to_parts: Dict[str, List[str]] = {}
    interior_suffixes: Set[str] = set()
    interior_prefixes: Set[str] = set()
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
        for k in range(1, n - 2):
            suf = part[k:]
            if len(suf) >= 3:
                interior_suffixes.add(suf)
        for k in range(4, n):
            pref = part[:k]
            if any(c.isalpha() for c in pref) and any(c.isdigit() for c in pref):
                interior_prefixes.add(pref)
    return edge_suffix_to_parts, edge_prefix_to_parts, frozenset(interior_suffixes), frozenset(interior_prefixes)


(
    _EDGE_PN_SUFFIX_MAP,
    _EDGE_PN_PREFIX_MAP,
    _INTERIOR_PN_SUFFIXES,
    _INTERIOR_PN_PREFIXES,
) = _build_clipped_pn_indexes()


def _native_norm_semi_prefix(s: str) -> str:
    return (
        s.replace("μ", "U")
        .replace("µ", "U")
        .replace("Μ", "U")
        .upper()
    )


def _native_fallback_engine_pass(
    eng: Any,
    img_bgr: np.ndarray,
    eff_conf: float,
    min_rec_score: float,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """Mocked / custom callable engine fallback for unit tests."""
    out: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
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


def _native_snap_weak_boxes(eng: Any, gray: np.ndarray, recognized: List[_NativeRec]) -> None:
    """Ink-guided clipped-glyph snapping ONLY on weak/clipped/subscript-stub boxes (in place)."""
    try:
        from ..vector_decomp.schematic_ocr_engine import snap_and_expand_text_box

        snap_idxs: List[int] = []
        snap_dets: List[Any] = []
        for i, (det, txt, sc, _tdir) in enumerate(recognized):
            if det.is_prose:
                continue
            t_s = (txt or "").strip()
            alnum = re.sub(r"[^A-Za-z0-9]", "", t_s)
            needs_snap = (
                not t_s
                or float(sc) < 0.78
                or (det.is_subscript and len(alnum) <= 2)
                or (2 <= len(alnum) <= 7 and _quick_domain_bonus(t_s) < 0.14)
            )
            if not needs_snap:
                continue
            sdet = snap_and_expand_text_box(gray, det)
            if sdet.bbox != det.bbox:
                snap_idxs.append(i)
                snap_dets.append(sdet)

        if snap_dets:
            snap_res = eng.recognize_boxes(gray, snap_dets, strip_borders=True)
            for idx_i, (sdet, s_txt, s_sc, s_dir) in zip(snap_idxs, snap_res):
                s_clean = (s_txt or "").strip()
                if not s_clean:
                    continue
                orig_det, orig_txt, orig_sc, orig_dir = recognized[idx_i]
                o_clean = (orig_txt or "").strip()
                o_bonus = _quick_domain_bonus(o_clean)
                s_bonus = _quick_domain_bonus(s_clean)
                o_tot = float(orig_sc) + o_bonus
                s_tot = float(s_sc) + s_bonus
                if (
                    (not o_clean and float(s_sc) >= 0.55)
                    or (o_bonus < 0.14 and s_bonus >= 0.22 and float(s_sc) >= 0.65)
                    or (s_tot > o_tot + 0.03)
                ):
                    recognized[idx_i] = (sdet, s_clean, float(s_sc), s_dir)
    except Exception:
        _log.warning("ocr_annotator._run_native_schematic_ocr_pass: optional step failed", exc_info=True)


def _native_hyphen_stub_extended_det(
    gray: np.ndarray,
    det_h: Any,
    txt_h: str,
    h_img: int,
    w_img: int,
    text_box_det_cls: Any,
) -> Optional[Any]:
    """Grow a clipped hyphenated part-number stub ('-140' / 'WZ-') glyph-by-glyph along its
    baseline into the wire-erased ink; returns the extended detection or None."""
    if det_h.is_prose or det_h.orientation != "H":
        return None
    t_h = (txt_h or "").strip()
    if not t_h or "-" not in t_h:
        return None
    is_left_stub = bool(re.fullmatch(r"-\d{2,4}[A-Za-z]?", t_h))
    is_right_stub = bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,4}-", t_h))
    if not (is_left_stub or is_right_stub):
        return None
    if classify_text_token(t_h).get("role", "other") != "other":
        return None
    bx, by, bw_b, bh_b = det_h.bbox
    if bh_b < 10 or bh_b > 160 or bw_b < 12:
        return None
    reach = min(240, max(36, int(round(3.0 * bh_b))))
    sy0 = max(0, by - max(4, int(round(0.20 * bh_b))))
    sy1 = min(h_img, by + bh_b + max(4, int(round(0.20 * bh_b))))
    sx0 = max(0, bx - reach) if is_left_stub else bx
    sx1 = (bx + bw_b) if is_left_stub else min(w_img, bx + bw_b + reach)
    if sx1 - sx0 <= bw_b + 8 or sy1 - sy0 < 8:
        return None
    strip = gray[sy0:sy1, sx0:sx1]
    bg_val = int(np.percentile(strip, 75))
    thr = min(185, max(80, bg_val - 24))
    ink_s = (strip < thr).astype(np.uint8) * 255
    wk = max(20, min(strip.shape[1] - 1, int(round(1.65 * bh_b))))
    hk = max(20, min(strip.shape[0] - 1, int(round(1.65 * bh_b))))
    if wk >= 20:
        hw = cv2.morphologyEx(ink_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
        ink_s = cv2.bitwise_and(ink_s, cv2.bitwise_not(hw))
    if hk >= 20:
        vw = cv2.morphologyEx(ink_s, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, hk)))
        ink_s = cv2.bitwise_and(ink_s, cv2.bitwise_not(vw))
    n_c, _, st_c, _ = cv2.connectedComponentsWithStats(ink_s, connectivity=8)
    if n_c <= 1:
        return None
    loc_by0, loc_by1 = by - sy0, by + bh_b - sy0
    cands_g: List[Tuple[int, int, int, int]] = []
    for cid in range(1, n_c):
        gx = int(st_c[cid, cv2.CC_STAT_LEFT])
        gy = int(st_c[cid, cv2.CC_STAT_TOP])
        gcw = int(st_c[cid, cv2.CC_STAT_WIDTH])
        gch = int(st_c[cid, cv2.CC_STAT_HEIGHT])
        ga = int(st_c[cid, cv2.CC_STAT_AREA])
        if ga < 12 or gch < max(6, int(round(0.36 * bh_b))) or gch > int(round(1.38 * bh_b)):
            continue
        if gcw > int(round(1.85 * bh_b)):
            continue
        ov_y = max(0, min(loc_by1, gy + gch) - max(loc_by0, gy))
        if ov_y < int(round(0.45 * gch)):
            continue
        cands_g.append((sx0 + gx, sy0 + gy, sx0 + gx + gcw, sy0 + gy + gch))
    if not cands_g:
        return None
    max_gap = max(10, int(round(0.60 * bh_b)))
    nx0, ny0, nx1, ny1 = bx, by, bx + bw_b, by + bh_b
    added = 0
    if is_left_stub:
        # Walk leftward from nx0
        cands_g.sort(key=lambda r: -r[2])
        for gx0, gy0, gx1, gy1 in cands_g:
            if gx0 >= nx0:
                continue
            gap = nx0 - gx1
            if gap <= max_gap and added < 4:
                nx0 = min(nx0, gx0)
                ny0 = min(ny0, gy0)
                ny1 = max(ny1, gy1)
                added += 1
    else:
        # Walk rightward from nx1
        cands_g.sort(key=lambda r: r[0])
        for gx0, gy0, gx1, gy1 in cands_g:
            if gx1 <= nx1:
                continue
            gap = gx0 - nx1
            if gap <= max_gap and added < 4:
                nx1 = max(nx1, gx1)
                ny0 = min(ny0, gy0)
                ny1 = max(ny1, gy1)
                added += 1
    if added <= 0:
        return None
    pad_x = max(2, int(round(0.08 * bh_b)))
    pad_y = max(2, int(round(0.06 * bh_b)))
    fx0 = max(0, nx0 - pad_x)
    fy0 = max(0, ny0 - pad_y)
    fx1 = min(w_img, nx1 + pad_x)
    fy1 = min(h_img, ny1 + pad_y)
    return text_box_det_cls(
        bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
        class_id=0,
        class_name="text_H",
        orientation="H",
        is_subscript=False,
        is_prose=False,
        confidence=float(det_h.confidence),
    )


def _native_extend_hyphen_stubs(
    eng: Any, gray: np.ndarray, recognized: List[_NativeRec], h_img: int, w_img: int
) -> None:
    """Dangling hyphenated part-number ink extension (in place): accept the extended read ONLY
    if it upgrades to a verified part_number."""
    if not recognized:
        return
    try:
        from ..vector_decomp.schematic_ocr_engine import TextBoxDet

        hyp_idxs: List[int] = []
        hyp_dets: List[Any] = []
        for idx_h, (det_h, txt_h, _sc_h, _dir_h) in enumerate(recognized):
            ext_det = _native_hyphen_stub_extended_det(gray, det_h, txt_h, h_img, w_img, TextBoxDet)
            if ext_det is not None:
                hyp_idxs.append(idx_h)
                hyp_dets.append(ext_det)
        if hyp_dets:
            h_res = eng.recognize_boxes(gray, hyp_dets, strip_borders=True)
            for idx_h, (hdet, h_txt, h_sc, h_dir) in zip(hyp_idxs, h_res):
                h_clean = (h_txt or "").strip()
                if (
                    h_clean
                    and float(h_sc) >= 0.78
                    and classify_text_token(h_clean).get("role", "other") == "part_number"
                ):
                    recognized[idx_h] = (hdet, h_clean, float(h_sc), h_dir)
    except Exception:
        _log.warning("ocr_annotator._run_native_schematic_ocr_pass: optional step failed", exc_info=True)


def _native_union_h_chains(
    recognized: List[_NativeRec],
    roles_r: List[str],
    used_frag: Set[int],
    text_box_det_cls: Any,
) -> List[Tuple[List[int], Any, bool]]:
    """Horizontal 2..3-box same-line chains starting from an 'other'/'prose' fragment whose
    prefix/hyphen indicates a split semiconductor/IC part number (e.g. 'μP(' + 'C116' + '1')."""
    n_rec = len(recognized)
    h_sorted = sorted(
        [k for k in range(n_rec) if recognized[k][0].orientation == "H"],
        key=lambda k: (recognized[k][0].bbox[0], recognized[k][0].bbox[1]),
    )
    union_groups: List[Tuple[List[int], Any, bool]] = []
    for pos_a, idx_a in enumerate(h_sorted):
        if idx_a in used_frag or roles_r[idx_a] not in ("other", "prose"):
            continue
        ta = str(recognized[idx_a][1] or "").strip()
        ta_n = _native_norm_semi_prefix(ta)
        has_semi_clue = ("-" in ta) or ta_n.startswith(_NATIVE_SEMI_PREFIXES)
        if not has_semi_clue:
            continue
        da = recognized[idx_a][0]
        cx0, cy0, cw, ch = da.bbox
        cx1, cy1 = cx0 + cw, cy0 + ch
        chain = [idx_a]
        for idx_b in h_sorted[pos_a + 1 :]:
            if idx_b in used_frag or len(chain) >= 3:
                continue
            db = recognized[idx_b][0]
            bx0, by0, bw_b, bh_b = db.bbox
            bx1, by1 = bx0 + bw_b, by0 + bh_b
            if bx0 > cx1 + max(12, int(round(0.48 * max(ch, bh_b)))):
                continue
            oh = max(0, min(cy1, by1) - max(cy0, by0))
            if oh < int(round(0.55 * min(ch, bh_b))):
                continue
            if abs((cy0 + 0.5 * ch) - (by0 + 0.5 * bh_b)) > 0.36 * max(ch, bh_b):
                continue
            if bh_b < 0.50 * ch or bh_b > 1.90 * ch:
                continue
            nx0, ny0 = min(cx0, bx0), min(cy0, by0)
            nx1, ny1 = max(cx1, bx1), max(cy1, by1)
            if (ny1 - ny0) > int(round(1.45 * max(ch, bh_b))) or (nx1 - nx0) > max(480, int(round(10.0 * max(ch, bh_b)))):
                continue
            chain.append(idx_b)
            cx0, cy0, cx1, cy1 = nx0, ny0, nx1, ny1
            ch = cy1 - cy0
        if len(chain) >= 2:
            all_other = all(roles_r[m] in ("other", "prose") for m in chain)
            udet = text_box_det_cls(
                bbox=(cx0, cy0, cx1 - cx0, cy1 - cy0),
                class_id=0,
                class_name="text_H",
                orientation="H",
                is_subscript=any(bool(recognized[m][0].is_subscript) for m in chain),
                is_prose=False,
                confidence=max(float(recognized[m][0].confidence) for m in chain),
            )
            union_groups.append((chain, udet, all_other))
            used_frag.update(chain)
    return union_groups


def _native_union_overlapping_pairs(
    recognized: List[_NativeRec],
    roles_r: List[str],
    used_frag: Set[int],
    text_box_det_cls: Any,
) -> List[Tuple[List[int], Any, bool]]:
    """Pairwise overlapping same-orientation fragment union (H or V, e.g. '1S24' + '1.6/.441/2')."""
    n_rec = len(recognized)
    union_groups: List[Tuple[List[int], Any, bool]] = []
    for i in range(n_rec):
        if i in used_frag:
            continue
        di = recognized[i][0]
        ix0, iy0, iw, ih = di.bbox
        ix1, iy1 = ix0 + iw, iy0 + ih
        ai = float(max(1, iw * ih))
        for j in range(i + 1, n_rec):
            if j in used_frag:
                continue
            both_other = (roles_r[i] in ("other", "prose")) and (roles_r[j] in ("other", "prose"))
            one_other = (roles_r[i] in ("other", "prose")) or (roles_r[j] in ("other", "prose"))
            if not one_other:
                continue
            dj = recognized[j][0]
            if dj.orientation != di.orientation:
                continue
            jx0, jy0, jw, jh = dj.bbox
            jx1, jy1 = jx0 + jw, jy0 + jh
            ow = max(0, min(ix1, jx1) - max(ix0, jx0))
            oh = max(0, min(iy1, jy1) - max(iy0, jy0))
            inter = float(ow * oh)
            aj = float(max(1, jw * jh))
            min_ov_req = 0.22 if both_other else 0.40
            if ow <= 0 or oh <= 0 or (inter / min(ai, aj)) < min_ov_req:
                continue
            ux0, uy0 = min(ix0, jx0), min(iy0, jy0)
            ux1, uy1 = max(ix1, jx1), max(iy1, jy1)
            uw, uh = ux1 - ux0, uy1 - uy0
            if di.orientation == "H":
                if abs((iy0 + 0.5 * ih) - (jy0 + 0.5 * jh)) > 0.38 * max(ih, jh):
                    continue
                if uh > int(round(1.45 * max(ih, jh))) or uw > max(480, int(round(10.0 * max(ih, jh)))):
                    continue
            else:
                if abs((ix0 + 0.5 * iw) - (jx0 + 0.5 * jw)) > 0.38 * max(iw, jw):
                    continue
                if uw > int(round(1.45 * max(iw, jw))) or uh > max(480, int(round(10.0 * max(iw, jw)))):
                    continue
            udet = text_box_det_cls(
                bbox=(ux0, uy0, uw, uh),
                class_id=0 if di.orientation == "H" else 1,
                class_name="text_H" if di.orientation == "H" else "text_V",
                orientation=di.orientation,
                is_subscript=bool(di.is_subscript or dj.is_subscript),
                is_prose=False,
                confidence=max(float(di.confidence), float(dj.confidence)),
            )
            union_groups.append(([i, j], udet, both_other))
            used_frag.add(i)
            used_frag.add(j)
            break
    return union_groups


def _native_apply_union_reads(
    eng: Any,
    gray: np.ndarray,
    recognized: List[_NativeRec],
    union_groups: List[Tuple[List[int], Any, bool]],
) -> List[_NativeRec]:
    """Re-read union boxes; replace fragments ONLY when the union upgrades to a clean domain token."""
    n_rec = len(recognized)
    u_res = eng.recognize_boxes(gray, [g[1] for g in union_groups], strip_borders=True)
    drop_idxs: Set[int] = set()
    replace_map: Dict[int, _NativeRec] = {}
    for (idxs, _, all_other), (udet, u_txt, u_sc, u_dir) in zip(union_groups, u_res):
        u_clean = (u_txt or "").strip()
        if not u_clean or float(u_sc) < 0.72:
            continue
        u_role = classify_text_token(u_clean).get("role", "other")
        is_port_tag = bool(_RE_SHORT_PORT_PROSE_KEEP.fullmatch(u_clean.upper()))
        if all_other:
            ok_u = (u_role in ("part_number", "refdes", "value", "multi_refdes") or is_port_tag)
        else:
            # When overriding a non-other fragment (e.g. 'μP(' + 'C116' + '1' -> 'μPC1161'),
            # strictly require upgrading to a full semiconductor/IC part_number.
            ok_u = (u_role == "part_number" and float(u_sc) >= 0.78)
        if ok_u:
            replace_map[idxs[0]] = (udet, u_clean, float(u_sc), u_dir)
            drop_idxs.update(idxs[1:])
    if replace_map:
        recognized = [
            replace_map[k] if k in replace_map else recognized[k]
            for k in range(n_rec)
            if k not in drop_idxs
        ]
    return recognized


def _native_union_split_fragments(
    eng: Any, gray: np.ndarray, recognized: List[_NativeRec]
) -> List[_NativeRec]:
    """Overlapping & multi-fragment same-orientation chain union recovery.

    When a dash-dot outline, stipple, giant font, or tile seam splits a single label
    (e.g. '1S24' + '1.6/.441/2' -> '1S2473', 'WZ-' + '-140' -> 'WZ-140',
    'μP(' + 'C116' + '1' -> 'μPC1161'), test the single-line union box and replace ONLY if it
    upgrades to a clean domain token.
    """
    if len(recognized) < 2:
        return recognized
    try:
        from ..vector_decomp.schematic_ocr_engine import TextBoxDet

        n_rec = len(recognized)
        roles_r = [
            classify_text_token(str(recognized[k][1] or "").strip()).get("role", "other")
            if not recognized[k][0].is_prose
            else "prose"
            for k in range(n_rec)
        ]
        used_frag: Set[int] = set()
        union_groups = _native_union_h_chains(recognized, roles_r, used_frag, TextBoxDet)
        union_groups += _native_union_overlapping_pairs(recognized, roles_r, used_frag, TextBoxDet)
        if union_groups:
            return _native_apply_union_reads(eng, gray, recognized, union_groups)
    except Exception:
        _log.warning("ocr_annotator._run_native_schematic_ocr_pass: optional step failed", exc_info=True)
    return recognized


def _native_build_output(
    recognized: List[_NativeRec],
    img_bgr: np.ndarray,
    h_img: int,
    w_img: int,
    min_rec_score: float,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """Pixel-verified decimal-dot recovery on eligible H & V detections ('47M'->'4.7M',
    '82K'->'8.2K') and conversion to raw OCR items."""
    from ..vector_decomp.vertical_ocr import recover_missing_decimal_dot

    out: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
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
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    100% RapidOCR-free native ONNX schematic OCR pass (`YOLOv11n-Text` + `electronics_ocr`):
      1. Detects all 5 native schematic text classes (`text_H`, `text_V`, `text_sub_H`,
         `text_sub_V`, `text_prose`) at native resolution.
      2. Recognizes horizontal boxes via batched `electronics_ocr` and vertical boxes
         via batched dual-orientation `0°/180°` `electronics_ocr`.
      3. Snaps ONLY empty/low-conf/clipped/subscript-stub detections to the surrounding ink,
         extends clipped hyphenated part-number stubs, and unions split fragments.
      4. Runs pixel-verified decimal-dot recovery (`47M` -> `4.7M`, `8 2K` -> `8.2K`).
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
        snap_boxes=False,
        strip_borders=True,
    )
    if not recognized:
        return []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h_img, w_img = gray.shape[:2]

    if cfg.yolo_text_snap_boxes:
        _native_snap_weak_boxes(eng, gray, recognized)
    _native_extend_hyphen_stubs(eng, gray, recognized, h_img, w_img)
    recognized = _native_union_split_fragments(eng, gray, recognized)
    return _native_build_output(recognized, img_bgr, h_img, w_img, min_rec_score)


# (x0, y0, x1, y1, cw, ch, area, cx, cy, wire_touch_frac)
_CCGlyph = Tuple[int, int, int, int, int, int, int, float, float, float]
_CCRect = Tuple[int, int, int, int]


@dataclass
class _CCScale:
    """Font-height adaptive glyph size limits for the CC residual pass."""

    med_txt_h: float
    eff_min_h: int
    eff_max_h: int
    eff_max_w: int
    eff_max_area: int
    dash_max_thick: int


def _cc_strip_pale_highlighter(
    ocr_rgb: np.ndarray, color_bgr: Optional[np.ndarray], h: int, w: int
) -> np.ndarray:
    """Strip ONLY pale/wide red/pink highlighter ribbons (keep crisp dark/red voltage ink)."""
    work_bgr = ocr_rgb.copy()
    if color_bgr is not None and color_bgr.ndim == 3 and color_bgr.shape[:2] == (h, w):
        # Pale highlighter ribbon: bright pink/salmon background (NOT thin saturated red ink digits):
        # R-B >= 24 & R >= 165 & G >= 115
        pale_ribbon = chromatic_mask(color_bgr, "pale_highlighter")
        if np.any(pale_ribbon):
            work_bgr[pale_ribbon] = (255, 255, 255)
    return work_bgr


def _cc_existing_rects_and_scale(
    existing_raw_items: Sequence[Tuple[Any, ...]],
    cfg: OCRRecallConfig,
    h: int,
    w: int,
) -> Tuple[List[_CCRect], _CCScale]:
    """Gather existing detector boxes & median text font height so CC scale adapts to scan DPI."""
    existing_rects: List[_CCRect] = []
    text_heights: List[float] = []
    for item in existing_raw_items:
        box, sc = item[0], float(item[2])
        if sc < min(cfg.det_text_score, 0.30):
            continue
        xs = [int(round(pt[0])) for pt in box]
        ys = [int(round(pt[1])) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w, max(xs))
        by0, by1 = max(0, min(ys)), min(h, max(ys))
        if bx1 <= bx0 + 1 or by1 <= by0 + 1:
            continue
        existing_rects.append((bx0, by0, bx1, by1))
        bw_e, bh_e = bx1 - bx0, by1 - by0
        short_side = min(bw_e, bh_e)
        if 8 <= short_side <= 96:
            text_heights.append(float(short_side))

    med_txt_h = float(np.median(text_heights)) if text_heights else 22.0
    scale = _CCScale(
        med_txt_h=med_txt_h,
        eff_min_h=max(int(cfg.cc_min_glyph_h), int(round(med_txt_h * 0.42))),
        eff_max_h=max(int(cfg.cc_max_glyph_h), int(round(med_txt_h * 1.65))),
        eff_max_w=max(int(cfg.cc_max_glyph_w), int(round(med_txt_h * 1.65))),
        eff_max_area=max(int(cfg.cc_max_glyph_area), int(round(med_txt_h * med_txt_h * 1.15))),
        dash_max_thick=max(5, int(round(0.20 * med_txt_h))),
    )
    return existing_rects, scale


def _cc_erase_long_wires(
    ink: np.ndarray, gray_w: np.ndarray, med_txt_h: float, cfg: OCRRecallConfig, h: int, w: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Morphologically erase long orthogonal wires (scaled to font height).

    Returns (clean_gray, resid, h_wires_dil, v_wires_dil).
    """
    wk_target = max(int(cfg.cc_min_wire_len), int(round(med_txt_h * 1.55)))
    wk = max(24, min(wk_target, max(24, min(h, w) // 5)))
    h_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
    v_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk)))
    long_wires = cv2.bitwise_or(h_wires, v_wires)
    k3 = np.ones((3, 3), np.uint8)
    h_wires_dil = cv2.dilate(h_wires, k3, iterations=1)
    v_wires_dil = cv2.dilate(v_wires, k3, iterations=1)

    # Wire-whitened grayscale canvas for clean cropping (preserves anti-aliased glyph strokes)
    clean_gray = gray_w.copy()
    clean_gray[long_wires > 0] = 255

    resid = cv2.bitwise_and(ink, cv2.bitwise_not(long_wires))
    return clean_gray, resid, h_wires_dil, v_wires_dil


def _cc_mask_known_regions(
    resid: np.ndarray,
    existing_rects: List[_CCRect],
    component_bboxes: Optional[Sequence[Tuple[int, int, int, int]]],
    h: int,
    w: int,
) -> None:
    """Mask already-detected boxes and shrunk small-component interiors in `resid` (in place)."""
    for bx0, by0, bx1, by1 in existing_rects:
        # Inset 1px so grazed neighboring missed glyphs stay visible
        ex0 = min(bx1, bx0 + 1)
        ey0 = min(by1, by0 + 1)
        ex1 = max(ex0, bx1 - 1)
        ey1 = max(ey0, by1 - 1)
        if ex1 > ex0 and ey1 > ey0:
            resid[ey0:ey1, ex0:ex1] = 0

    # NEVER mask ICs/opamps/IEC rects (large components)
    if component_bboxes:
        for bx, by, bw_c, bh_c in component_bboxes:
            if bw_c < 18 or bh_c < 18 or max(bw_c, bh_c) > 150:
                continue
            ix = max(5, int(round(bw_c * 0.25)))
            iy = max(5, int(round(bh_c * 0.25)))
            rx0, ry0 = max(0, int(bx) + ix), max(0, int(by) + iy)
            rx1, ry1 = min(w, int(bx + bw_c) - ix), min(h, int(by + bh_c) - iy)
            if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                resid[ry0:ry1, rx0:rx1] = 0


def _cc_extract_glyphs(
    resid: np.ndarray,
    h_wires_dil: np.ndarray,
    v_wires_dil: np.ndarray,
    scale: _CCScale,
    cfg: OCRRecallConfig,
) -> Tuple[List[_CCGlyph], List[_CCRect]]:
    """Extract glyph-sized non-bridging, non-wire-corner connected components.

    Returns (glyphs, sign_helpers); sign helpers are compact minus/dot strokes that may be
    attached to nearby horizontal clusters.
    """
    glyphs: List[_CCGlyph] = []
    sign_helpers: List[_CCRect] = []
    n_cc, lbl, stats, cents = cv2.connectedComponentsWithStats(resid, connectivity=8)
    if n_cc <= 1:
        return glyphs, sign_helpers

    med_txt_h = scale.med_txt_h
    dash_max_thick = scale.dash_max_thick
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])

        # Capture standalone minus signs / decimal dots as helpers (never standalone proposals)
        if 3 <= cw <= max(14, int(round(0.65 * med_txt_h))) and 1 <= ch <= dash_max_thick and area >= 4 and cw >= 2 * ch:
            sign_helpers.append((x, y, x + cw, y + ch))
            continue

        if area < cfg.cc_min_glyph_area or area > scale.eff_max_area:
            continue
        if cw < cfg.cc_min_glyph_w or cw > scale.eff_max_w or ch < scale.eff_min_h or ch > scale.eff_max_h:
            continue

        fill_ratio = float(area) / float(max(1, cw * ch))
        sub_mask = (lbl[y : y + ch, x : x + cw] == cid)
        sub_hw = (h_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        sub_vw = (v_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        touches_h = bool(np.any(sub_hw))
        touches_v = bool(np.any(sub_vw))

        # A CC touching BOTH a horizontal and a vertical long wire is a wire elbow ('L'),
        # T-junction ('T'), or crossing ('+'), never real text.
        if touches_h and touches_v:
            continue

        sub_w = sub_hw | sub_vw
        w_touch_px = int(np.count_nonzero(sub_w))
        w_touch_frac = float(w_touch_px) / float(max(1, area))

        # Reject filled junction dots touching a wire
        if fill_ratio >= 0.70 and cw <= max(11, int(round(0.45 * med_txt_h))) and ch <= max(11, int(round(0.45 * med_txt_h))) and w_touch_px > 0:
            continue
        # Reject ultra-thin wire slivers / dashed border strokes
        if min(cw, ch) <= dash_max_thick and max(cw, ch) >= 3.8 * max(1, min(cw, ch)) and (w_touch_px > 0 or min(cw, ch) <= 3):
            continue
        # Reject wire-bridging circuit symbols (diodes, resistor zigzags, cap plates, coil arcs)
        if w_touch_px > 0 and max(cw, ch) >= 12:
            ys_w, xs_w = np.nonzero(sub_w)
            if (cw >= 12 and (int(xs_w.max()) - int(xs_w.min())) >= max(10, int(0.58 * cw))) or (
                ch >= 12 and (int(ys_w.max()) - int(ys_w.min())) >= max(10, int(0.58 * ch))
            ):
                continue

        glyphs.append((x, y, x + cw, y + ch, cw, ch, area, float(cents[cid, 0]), float(cents[cid, 1]), w_touch_frac))
    return glyphs, sign_helpers


def _cc_cluster_horizontal(glyphs: List[_CCGlyph], cfg: OCRRecallConfig) -> List[List[int]]:
    """Horizontal clustering (left-to-right; allows lowered subscript y-shift)."""
    h_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][0], glyphs[i][1]))
    h_used: Set[int] = set()
    h_clusters: List[List[int]] = []
    for idx in h_order:
        if idx in h_used:
            continue
        cluster = [idx]
        h_used.add(idx)
        cx0, cy0, cx1, cy1 = glyphs[idx][0], glyphs[idx][1], glyphs[idx][2], glyphs[idx][3]
        ch_ref = float(glyphs[idx][5])
        changed = True
        while changed and len(cluster) < cfg.cc_max_cluster_chars:
            changed = False
            max_gap = max(8.0, 0.72 * max(ch_ref, float(cy1 - cy0)))
            best_j: Optional[int] = None
            best_dx = 1e9
            for j in h_order:
                if j in h_used:
                    continue
                gx0, gy0, gx1, gy1, gcw, gch = glyphs[j][:6]
                dx = float(gx0 - cx1)
                if dx < -3.0 or dx > max_gap:
                    continue
                if (gx1 - cx0) > 220:
                    continue
                # Height compatibility (allows subscripts down to 0.42x height of capital letter)
                if gch < 0.38 * ch_ref or gch > 2.3 * ch_ref:
                    continue
                # Vertical alignment: overlap OR lowered subscript sitting cleanly along bottom half
                y_ov = min(cy1, gy1) - max(cy0, gy0)
                min_h_pair = float(min(cy1 - cy0, gch))
                is_aligned = (y_ov >= 0.30 * min_h_pair) or (
                    y_ov >= -0.15 * ch_ref and gy0 >= cy0 + 0.15 * ch_ref and gy1 <= cy1 + 0.55 * ch_ref
                )
                if not is_aligned:
                    continue
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
            if best_j is not None:
                cluster.append(best_j)
                h_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                ch_ref = max(ch_ref, float(glyphs[best_j][5]))
                changed = True
        h_clusters.append(cluster)
    return h_clusters


def _cc_cluster_vertical(glyphs: List[_CCGlyph], cfg: OCRRecallConfig) -> List[List[int]]:
    """Vertical clustering (top-to-bottom); only multi-glyph clusters are returned."""
    v_clusters: List[List[int]] = []
    v_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][1], glyphs[i][0]))
    v_used: Set[int] = set()
    for idx in v_order:
        if idx in v_used:
            continue
        cluster = [idx]
        v_used.add(idx)
        cx0, cy0, cx1, cy1 = glyphs[idx][0], glyphs[idx][1], glyphs[idx][2], glyphs[idx][3]
        cw_ref = float(glyphs[idx][4])
        changed = True
        while changed and len(cluster) < cfg.cc_max_cluster_chars:
            changed = False
            max_gap = max(8.0, 0.72 * max(cw_ref, float(cx1 - cx0)))
            best_j = None
            best_dy = 1e9
            for j in v_order:
                if j in v_used:
                    continue
                gx0, gy0, gx1, gy1, gcw, gch = glyphs[j][:6]
                dy = float(gy0 - cy1)
                if dy < -3.0 or dy > max_gap:
                    continue
                if (gy1 - cy0) > 220:
                    continue
                if gcw < 0.38 * cw_ref or gcw > 2.3 * cw_ref:
                    continue
                x_ov = min(cx1, gx1) - max(cx0, gx0)
                min_w_pair = float(min(cx1 - cx0, gcw))
                if x_ov < 0.30 * min_w_pair:
                    continue
                if dy < best_dy:
                    best_dy = dy
                    best_j = j
            if best_j is not None:
                cluster.append(best_j)
                v_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                cw_ref = max(cw_ref, float(glyphs[best_j][4]))
                changed = True
        if len(cluster) >= 2:
            v_clusters.append(cluster)
    return v_clusters


def _cc_is_covered_by_existing(existing_rects: List[_CCRect], x0: int, y0: int, x1: int, y1: int) -> bool:
    ba = float(max(1, (x1 - x0) * (y1 - y0)))
    for ex0, ey0, ex1, ey1 in existing_rects:
        iw = max(0, min(x1, ex1) - max(x0, ex0))
        ih = max(0, min(y1, ey1) - max(y0, ey0))
        if iw > 0 and ih > 0:
            inter = float(iw * ih)
            if inter / ba >= 0.55:
                return True
    return False


def _cc_is_dashed_cluster(glyphs: List[_CCGlyph], cl: List[int], dash_max_thick: int) -> bool:
    """True when most member CCs of a cluster are flat thin dashes."""
    n_dash = sum(
        1 for i in cl
        if min(glyphs[i][4], glyphs[i][5]) <= dash_max_thick
        and max(glyphs[i][4], glyphs[i][5]) >= 2.6 * max(1, min(glyphs[i][4], glyphs[i][5]))
    )
    return n_dash >= max(2, int(math.ceil(0.60 * len(cl))))


def _cc_cluster_bounds(glyphs: List[_CCGlyph], cl: List[int]) -> Tuple[int, int, int, int]:
    x0 = min(glyphs[i][0] for i in cl)
    y0 = min(glyphs[i][1] for i in cl)
    x1 = max(glyphs[i][2] for i in cl)
    y1 = max(glyphs[i][3] for i in cl)
    return x0, y0, x1, y1


def _cc_h_cluster_priority(
    glyphs: List[_CCGlyph],
    cl: List[int],
    bw_c: int,
    bh_c: int,
    in_multi_v: Set[int],
    scale: _CCScale,
) -> Optional[float]:
    """Proposal priority of a horizontal cluster, or None when it is rejected."""
    med_txt_h = scale.med_txt_h
    if len(cl) == 1:
        g = glyphs[cl[0]]
        # Skip isolated single glyphs already participating in a clean vertical multi-glyph word
        if cl[0] in in_multi_v:
            return None
        # Single glyph must be cleanly isolated (minimal wire contact) and match font scale
        if g[9] > 0.12:
            return None
        asp = float(bw_c) / float(max(1, bh_c))
        if asp < 0.16 or asp > 1.45:
            return None
        if bh_c < max(9, scale.eff_min_h) or bh_c > min(scale.eff_max_h, max(48, int(round(med_txt_h * 1.45)))):
            return None
        return 1.0 - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))
    if _cc_is_dashed_cluster(glyphs, cl, scale.dash_max_thick):
        return None
    if bw_c < int(0.85 * bh_c) or bh_c > scale.eff_max_h * 1.4 or bh_c < scale.eff_min_h:
        return None
    return 2.0 + 0.15 * len(cl) - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))


def _cc_collect_proposals(
    glyphs: List[_CCGlyph],
    h_clusters: List[List[int]],
    v_clusters: List[List[int]],
    sign_helpers: List[_CCRect],
    existing_rects: List[_CCRect],
    scale: _CCScale,
    h: int,
    w: int,
) -> List[Tuple[float, int, int, int, int, str, int]]:
    """Prioritized candidate proposal boxes: (priority, x0, y0, x1, y1, orient_hint, n_chars)."""
    med_txt_h = scale.med_txt_h
    raw_props: List[Tuple[float, int, int, int, int, str, int]] = []
    in_multi_v: Set[int] = {i for cl in v_clusters for i in cl}

    for cl in h_clusters:
        x0, y0, x1, y1 = _cc_cluster_bounds(glyphs, cl)
        # Expand left slightly if a leading '-' sign sits right beside a horizontal cluster
        for sx0, sy0, sx1, sy1 in sign_helpers:
            if 0 <= (x0 - sx1) <= 10 and sy0 >= y0 - 2 and sy1 <= y1 + 2:
                x0 = min(x0, sx0)
                break
        bw_c, bh_c = x1 - x0, y1 - y0
        prio = _cc_h_cluster_priority(glyphs, cl, bw_c, bh_c, in_multi_v, scale)
        if prio is None:
            continue
        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _cc_is_covered_by_existing(existing_rects, px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "H", len(cl)))

    for cl in v_clusters:
        x0, y0, x1, y1 = _cc_cluster_bounds(glyphs, cl)
        bw_c, bh_c = x1 - x0, y1 - y0
        if _cc_is_dashed_cluster(glyphs, cl, scale.dash_max_thick):
            continue
        if bh_c < int(1.10 * bw_c) or bw_c > scale.eff_max_w * 1.4 or bw_c < scale.eff_min_h:
            continue
        prio = 1.9 + 0.15 * len(cl) - min(0.8, abs(bw_c - med_txt_h) / max(12.0, med_txt_h))
        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _cc_is_covered_by_existing(existing_rects, px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "V", len(cl)))
    return raw_props


def _cc_nms_proposals(
    raw_props: List[Tuple[float, int, int, int, int, str, int]], cfg: OCRRecallConfig
) -> List[Tuple[int, int, int, int, str, int]]:
    """NMS & cap proposals per tile (sorts `raw_props` in place by priority)."""
    raw_props.sort(key=lambda p: p[0], reverse=True)
    kept_props: List[Tuple[int, int, int, int, str, int]] = []
    for _, x0, y0, x1, y1, orient, n_ch in raw_props:
        ba = float(max(1, (x1 - x0) * (y1 - y0)))
        dup = False
        for kx0, ky0, kx1, ky1, kor, _ in kept_props:
            iw = max(0, min(x1, kx1) - max(x0, kx0))
            ih = max(0, min(y1, ky1) - max(y0, ky0))
            if iw > 0 and ih > 0:
                inter = float(iw * ih)
                ka = float(max(1, (kx1 - kx0) * (ky1 - ky0)))
                iou = inter / max(1.0, ba + ka - inter)
                if iou >= 0.45 or (kor == orient and inter / min(ba, ka) >= 0.72):
                    dup = True
                    break
        if not dup:
            kept_props.append((x0, y0, x1, y1, orient, n_ch))
            if len(kept_props) >= cfg.cc_max_proposals_per_tile:
                break
    return kept_props


def _cc_recognize_proposals(
    kept_props: List[Tuple[int, int, int, int, str, int]],
    clean_gray: np.ndarray,
    recognize_general_ocr_crops: Any,
    recognize_general_dual_orientation: Any,
) -> List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]]:
    """Batched ONNX recognition with electronics_ocr (H crops, then V crops in dual orientation)."""
    h_props = [p for p in kept_props if p[4] == "H"]
    v_props = [p for p in kept_props if p[4] == "V"]

    recognized: List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]] = []
    if h_props:
        h_crops = [clean_gray[y0:y1, x0:x1] for x0, y0, x1, y1, _, _ in h_props]
        h_res = recognize_general_ocr_crops(h_crops, strip_borders=True)
        for (x0, y0, x1, y1, _, n_ch), crop_g, (txt, sc) in zip(h_props, h_crops, h_res):
            recognized.append((x0, y0, x1, y1, txt, float(sc), "H", n_ch, crop_g))

    if v_props:
        v_crops_90 = [
            cv2.rotate(clean_gray[y0:y1, x0:x1], cv2.ROTATE_90_CLOCKWISE)
            for x0, y0, x1, y1, _, _ in v_props
        ]
        v_res = recognize_general_dual_orientation(v_crops_90, strip_borders=True)
        for (x0, y0, x1, y1, _, n_ch), crop_90, (txt, sc, vdir) in zip(v_props, v_crops_90, v_res):
            crop_up = cv2.rotate(crop_90, cv2.ROTATE_180) if vdir == "V_DOWN" else crop_90
            recognized.append((x0, y0, x1, y1, txt, float(sc), vdir, n_ch, crop_up))
    return recognized


def _cc_single_char_passes(
    alnum: str, sc: float, bw_p: int, bh_p: int, cfg: OCRRecallConfig, max_single_span: int
) -> bool:
    ch_u = alnum.upper()
    if ch_u.isdigit():
        if not cfg.allow_single_digit_tokens:
            return False
        if sc < cfg.cc_min_score_single:
            return False
    elif ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS:
        if not cfg.allow_single_letter_tokens:
            return False
        # Wire corners often resemble 'L'/'T'; require stronger evidence for those
        extra_guard = 0.05 if ch_u in ("L", "T") else 0.02
        if sc < min(0.96, cfg.cc_min_score_single + extra_guard):
            return False
    else:
        return False
    # Single-char box must remain genuinely compact relative to tile font size
    if max(bw_p, bh_p) > max_single_span:
        return False
    return True


def _cc_multi_char_passes(t_clean: str, alnum: str, sc: float, cfg: OCRRecallConfig) -> bool:
    info = classify_text_token(t_clean)
    role = info.get("role", "other")
    hint = info.get("comp_hint")
    is_known_short = bool(_RE_SHORT_NUM_OR_VOLT.fullmatch(t_clean.replace(" ", "")))
    if role in ("refdes", "part_number", "multi_refdes") or (role == "value" and hint is not None):
        req = max(0.62, cfg.cc_min_score - 0.04)
    elif role in ("value", "net") or is_known_short:
        req = cfg.cc_min_score
    else:
        # Reject random 2-letter non-domain gibberish ('RF', 'RP', 'TF', 'CY') from CC residual
        if len(alnum) <= 2:
            return False
        req = min(0.93, cfg.cc_min_score + 0.09)
    if sc < req:
        return False
    return True


def _cc_precision_gate(
    recognized: List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]],
    cfg: OCRRecallConfig,
    med_txt_h: float,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """Strict precision gate on CC residual detections."""
    out_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    max_single_span = max(54, int(round(med_txt_h * 1.65)))
    for x0, y0, x1, y1, txt, sc, tdir, _n_ch, _ in recognized:
        t_clean = (txt or "").strip()
        if not t_clean or not _has_ascii_alnum(t_clean) or _is_coil_loop_gibberish(t_clean):
            continue
        # Reject repeating dashed-line / border-stub noise like '4-4-4-', '--', '1.'
        if "--" in t_clean or t_clean.count("-") >= 2 or re.fullmatch(r"[A-Za-z0-9][.,:;]+", t_clean):
            continue
        alnum = re.sub(r"[^A-Za-z0-9]", "", t_clean)
        if not alnum:
            continue

        bw_p = x1 - x0
        bh_p = y1 - y0
        if len(alnum) == 1:
            if not _cc_single_char_passes(alnum, sc, bw_p, bh_p, cfg, max_single_span):
                continue
        elif not _cc_multi_char_passes(t_clean, alnum, sc, cfg):
            continue

        pts = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
        out_items.append(
            (
                pts,
                t_clean,
                float(sc),
                tdir,
                {"source": "cc_residual", "eocr_verified": True},
            )
        )
    return out_items


def _extract_cc_residual_raw_items(
    ocr_rgb: np.ndarray,
    binary: Optional[np.ndarray],
    existing_raw_items: Sequence[Tuple[Any, ...]],
    cfg: OCRRecallConfig,
    *,
    color_bgr: Optional[np.ndarray] = None,
    component_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    Wire-Erased Connected-Component Residual Text Proposal Pass:
    Finds compact 1-6 character text clusters (horizontal AND vertical — pin numbers
    `1..24`, bare numbers `47`/`100`, single letters `B`/`E`/`C`/`L`/`R`, tiny
    subscripts `R2`/`C4`/`Q9`) left behind by the detector, batch-recognizes them with
    `electronics_ocr`, and emits strictly verified alphanumeric detections.
    """
    if not cfg.enable_cc_residual_pass or ocr_rgb is None or ocr_rgb.size == 0:
        return []

    try:
        from ..vector_decomp.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
    except Exception:
        return []
    if not is_electronics_ocr_available():
        return []

    h, w = ocr_rgb.shape[:2]
    if h < 24 or w < 24:
        return []

    work_bgr = _cc_strip_pale_highlighter(ocr_rgb, color_bgr, h, w)
    gray_w = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY) if work_bgr.ndim == 3 else work_bgr
    if binary is not None and binary.shape[:2] == (h, w):
        ink = cv2.bitwise_or((binary > 0).astype(np.uint8) * 255, (gray_w < 172).astype(np.uint8) * 255)
    else:
        ink = (gray_w < 175).astype(np.uint8) * 255

    existing_rects, scale = _cc_existing_rects_and_scale(existing_raw_items, cfg, h, w)
    clean_gray, resid, h_wires_dil, v_wires_dil = _cc_erase_long_wires(ink, gray_w, scale.med_txt_h, cfg, h, w)
    _cc_mask_known_regions(resid, existing_rects, component_bboxes, h, w)

    glyphs, sign_helpers = _cc_extract_glyphs(resid, h_wires_dil, v_wires_dil, scale, cfg)
    if not glyphs:
        return []

    h_clusters = _cc_cluster_horizontal(glyphs, cfg)
    v_clusters = _cc_cluster_vertical(glyphs, cfg) if cfg.cc_enable_vertical else []
    raw_props = _cc_collect_proposals(glyphs, h_clusters, v_clusters, sign_helpers, existing_rects, scale, h, w)
    if not raw_props:
        return []
    kept_props = _cc_nms_proposals(raw_props, cfg)

    recognized = _cc_recognize_proposals(
        kept_props, clean_gray, recognize_general_ocr_crops, recognize_general_dual_orientation
    )
    return _cc_precision_gate(recognized, cfg, scale.med_txt_h)


def _rescue_single_letter_subscript_probes(
    src_gray: np.ndarray,
    tokens: List[AnnotatedTextToken],
) -> List[AnnotatedTextToken]:
    """
    Rescue wide/tall single-letter RefDes stubs ('R', 'C', 'L', 'Q', 'D' where RapidOCR
    dropped the lowered subscript digits — e.g. 'C' -> 'C111' 99.9%) using batched
    `electronics_ocr.recognize_refdes_crops`, then prune any un-upgraded temporary probes!
    """
    probes = [t for t in tokens if _get_token_extra(t).get("_subscript_probe_only") and t.role == "other"]
    if probes and src_gray is not None and src_gray.size > 0:
        try:
            from ..vector_decomp.electronics_ocr import is_electronics_ocr_available, recognize_refdes_crops

            if is_electronics_ocr_available():
                h_g, w_g = src_gray.shape[:2]
                for t in probes:
                    pref = re.sub(r"[^A-Za-z]", "", (t.raw_text or t.text or "")).upper()[:1]
                    if pref not in ("R", "C", "L", "Q", "D"):
                        continue
                    tx, ty, tw, th = t.bbox
                    x0 = max(0, tx - 4)
                    y0 = max(0, ty - 4)
                    x1 = min(w_g, tx + tw + 4)
                    y1 = min(h_g, ty + th + 4)
                    if x1 <= x0 + 8 or y1 <= y0 + 8:
                        continue
                    patch = src_gray[y0:y1, x0:x1]
                    cands_imgs = [patch]
                    if t.direction in ("V", "V_DOWN") or th >= tw:
                        cands_imgs.append(cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE))
                    res_list = recognize_refdes_crops(
                        cands_imgs,
                        allowed_prefixes=[pref],
                        strip_borders=True,
                    )
                    best_ref, best_sc = None, 0.0
                    for rc, rsc in res_list:
                        if rc and float(rsc) > best_sc:
                            best_ref, best_sc = rc, float(rsc)
                    if best_ref and best_sc >= 0.72:
                        info = classify_text_token(best_ref)
                        if info.get("role") == "refdes":
                            t.text = info["text"]
                            t.role = "refdes"
                            t.comp_hint = info.get("comp_hint")
                            t.score = best_sc
                            t.category = classify_token_category(t)
        except Exception:
            _log.warning("ocr_annotator._rescue_single_letter_subscript_probes: optional step failed", exc_info=True)

    kept: List[AnnotatedTextToken] = []
    for t in tokens:
        ext_t = _get_token_extra(t)
        if ext_t.get("_subscript_probe_only") and t.role == "other":
            continue
        ext_t.pop("_subscript_probe_only", None)
        kept.append(t)
    return kept


_RawOcrItem = Tuple[List[List[float]], str, float, str, Dict[str, Any]]

_E24_DECADE_VALUES = {1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1}


def _median_horizontal_box_height(raw_ocr_items: List[_RawOcrItem]) -> float:
    horiz_bhs = [
        max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0])
        for it in raw_ocr_items
        if not it[4].get("is_prose")
        and (max(pt[0] for pt in it[0]) - min(pt[0] for pt in it[0]))
        >= (max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0]))
    ]
    return float(np.median(horiz_bhs)) if horiz_bhs else 20.0


def _merge_upscale_items(
    raw_ocr_items: List[_RawOcrItem],
    up_items: List[_RawOcrItem],
    up_scale: float,
    *,
    skip_coil_native: bool = False,
    domain_new_only: bool = False,
) -> List[_RawOcrItem]:
    """Merge upscale-pass reads into the native reads: a crisp upscale read REPLACES the
    overlapping native reads whenever it upgrades non-domain -> domain ('BC559'/'HA1137'/'GND'),
    or achieves higher confidence (+0.04) / higher bonus across valid domain tokens; otherwise
    it is dropped. When `domain_new_only=True`, non-overlapping scaled-pass boxes are admitted
    only if they are confident non-prose domain tokens (avoids hatching/stipple hallucinations).
    When `skip_coil_native=True`, never replace a native box already flagged as coil-loop gibberish."""
    native_boxes: List[Tuple[int, float, float, float, float, float, float, bool, bool, str, str]] = []
    for ni, (nb, ntxt, nsc, _, nmeta) in enumerate(raw_ocr_items):
        nxs = [float(p[0]) for p in nb]
        nys = [float(p[1]) for p in nb]
        n_prose = bool(nmeta.get("is_prose") or nmeta.get("class_name") == "text_prose")
        n_role = classify_text_token(ntxt).get("role", "other") if not n_prose else "prose"
        n_valid = n_role in ("part_number", "refdes", "value", "net")
        n_coil = _is_coil_loop_gibberish(ntxt)
        native_boxes.append((ni, min(nxs), min(nys), max(nxs), max(nys), float(nsc), _quick_domain_bonus(ntxt), n_valid, n_coil, str(ntxt or ""), n_role))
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
        ub = max(_quick_domain_bonus(txt), 0.30 if u_valid else 0.0)
        blocked = False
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
            best_nb = max(x[2] for x in ov_natives)
            best_nsc = max(x[1] for x in ov_natives)
            any_nvalid = any(x[3] for x in ov_natives)
            # On tiny-font 2x upscale (med_bh < 14.5px), a crisp >=0.95 2x read that
            # extends a clipped 1x token ('C1'->'C1L') or fixes a 9px bitmap misread
            # of the same role ('C21'->'C2L') wins over the tiny 1x crop.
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
            if (
                (u_valid and not any_nvalid)
                or (u_valid and any_nvalid and (ub > best_nb + 1e-6 or float(sc) > best_nsc + 0.04))
                or tiny_2x_upgrade
                or ((not u_valid) and (not any_nvalid) and float(sc) > best_nsc + 0.03)
            ):
                for ni, _, _, _, _, _ in ov_natives:
                    drop_native_idxs.add(ni)
            else:
                blocked = True
        elif domain_new_only:
            dconf = float(meta.get("det_conf", sc))
            if u_prose or not u_valid or float(sc) < 0.72 or dconf < 0.42:
                blocked = True
        if not blocked:
            m_up = dict(meta)
            m_up["source"] = "upscale"
            added_up_items.append((unscaled, txt, sc, tdir, m_up))
    if drop_native_idxs:
        raw_ocr_items = [it for ni, it in enumerate(raw_ocr_items) if ni not in drop_native_idxs]
    else:
        raw_ocr_items = list(raw_ocr_items)
    raw_ocr_items.extend(added_up_items)
    return raw_ocr_items


def _domain_median_box_height(raw_ocr_items: List[_RawOcrItem], min_count: int = 8) -> Optional[float]:
    """Median short-side height (px) of confident non-prose domain text boxes (both H and V).
    Returns None when fewer than `min_count` boxes qualify so noisy non-text/hatching regions
    (e.g. switch tables or chassis drawings with many 1-char false boxes) do not trigger scaling."""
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
    """Text-height normalization factor for the second OCR pass: bring the median domain
    text-box height to `ocr_norm_target_px` when it lies outside [lo_ratio, hi_ratio] * target."""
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
    """Run one native schematic OCR pass on the image resized by `up_scale`."""
    # Prefer un-denoised `color_bgr` when available so median denoise never blurs small text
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
    """Adaptive 2.0x upscale pass ONLY for tiny-font low-DPI GIFs & compressed overviews
    (never fires on 600-DPI schematic tiles where median text height is 22-45px).
    Returns `(items, fired)`."""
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
    """Native pass + optional tiny-font upscale pass + CC residual pass; [] on any failure.

    When `ocr_norm_enabled` is true and `norm_out` is supplied (and the legacy 2x tiny-font
    pass did not already fire), appends the text-height-normalized merged raw items to
    `norm_out` so the caller can emit normalized label tokens while keeping the Layer-2
    text-erasure mask strictly from the baseline native items (avoiding symbol/wire
    erasure shifts in Layers 3-4).
    """
    raw_ocr_items: List[_RawOcrItem] = []
    try:
        ocr = _get_ocr_engine()

        # Primary pure-ONNX 5-class YOLOv11n-Text + electronics_ocr pass (H & V natively)
        primary_items = _run_native_schematic_ocr_pass(ocr, ocr_rgb, cfg)
        raw_ocr_items.extend(primary_items)

        tiny_fired = False
        if max(w, h) <= 2000 and raw_ocr_items:
            raw_ocr_items, tiny_fired = _apply_tiny_font_upscale_pass(
                ocr, raw_ocr_items, ocr_rgb, color_bgr, cfg, w, h, is_dense_sheet
            )

        # Wire-erased connected-component residual text proposal pass (left-behind numbers/pins/subscripts)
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

        # Optional text-height-normalized second OCR pass (token-only, isolated from text removal)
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
    """Shared state of the token-emission stage of `extract_ocr_tokens`."""

    binary: np.ndarray
    color_bgr: Optional[np.ndarray]
    cfg: OCRRecallConfig
    w: int
    h: int
    tokens: List[AnnotatedTextToken] = field(default_factory=list)
    removal_boxes: List[Any] = field(default_factory=list)
    probe_box_meta: List[Tuple[AnnotatedTextToken, int, int, int, int, str, float, float, str, str]] = field(
        default_factory=list
    )


def _prose_box_keeps_tokens(raw_txt: str) -> bool:
    """A `text_prose` box still emits tokens when it carries a shared legend, part number or port tag."""
    return bool(
        raw_txt.strip()
        and (
            parse_shared_legend(raw_txt) is not None
            or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
            or _RE_SHORT_PORT_PROSE_KEEP.fullmatch(raw_txt.strip().upper())
        )
    )


def _is_giant_banner_box(raw_txt: str, tdir: str, bw: int, bh: int, w: int, h: int) -> bool:
    """Giant title banners (erase only, no tokens). Tall narrow vertical labels and prominent
    semiconductor/IC headers / legends are never treated as banners."""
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
    from ..vector_decomp.text_remover import TextRemovalBox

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
    """Strip a leading vertical-wire stroke misread as '1' on decimal resistor values
    ('14.7K' -> '4.7K') ONLY when the stripped value is E24 and a continuous vertical wire
    passes straight through the left edge of the text bbox."""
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
    is_subscript_probe_only: bool,
) -> List[AnnotatedTextToken]:
    new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
    for t in new_toks:
        t.direction = eff_dir
        t.angle_deg = eff_ang
        if meta.get("source"):
            _set_token_extra(t, {"source": meta["source"]})
        if is_subscript_probe_only:
            _set_token_extra(t, {"_subscript_probe_only": True})
        t.category = classify_token_category(t)
    if ctx.color_bgr is not None:
        for t in new_toks:
            _apply_red_ink_dc_voltage_filter(t, ctx.color_bgr, src_w=ctx.w, src_h=ctx.h)
            t.category = classify_token_category(t)
    # Smart bare-number retention (keeps verified E24 bare numbers while rejecting low-conf wire noise)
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
    from ..vector_decomp.text_remover import TextRemovalBox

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
    """Classify one deduplicated raw OCR box into tokens and/or a text-removal box."""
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

    # High-confidence `text_prose` boxes (headers, notes, table titles): mask text pixels
    # (protecting wires/walls/symbols) without emitting spurious component tokens.
    if is_prose_det and not _prose_box_keeps_tokens(raw_txt):
        ctx.removal_boxes.append(
            _erase_only_removal_box(ctx, bx0, by0, bx1, by1, raw_txt, score, det_conf, tdir, src_tag, True)
        )
        return

    if (score < float(ctx.cfg.native_eocr_min_score) and not meta.get("eocr_verified")) or not raw_txt.strip():
        return

    # Never erase or emit pure non-ASCII / CJK-only false detections OR coil-loop gibberish ('00', '0000')
    if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
        return

    if _is_giant_banner_box(raw_txt, tdir, bw, bh, w, h):
        ctx.removal_boxes.append(
            _erase_only_removal_box(ctx, bx0, by0, bx1, by1, raw_txt, score, det_conf, tdir, src_tag, is_prose_det)
        )
        return

    # Smart short-token retention; wide/tall single-letter RefDes stubs ('R','C','L','Q','D' at
    # >=0.34) are admitted as temporary `_subscript_probe_only` candidates for subscript rescue.
    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
    is_subscript_probe_only = False
    if not _should_accept_raw_box_text(raw_txt, score, meta, ctx.cfg):
        if (
            len(stripped_alnum) == 1
            and stripped_alnum.upper() in ("R", "C", "L", "Q", "D")
            and bw >= 28
            and bh >= 28
            and score >= 0.34
        ):
            is_subscript_probe_only = True
        else:
            return

    eff_dir = tdir if tdir in ("V", "V_DOWN") else ("V" if bh > 1.35 * max(1, bw) else "H")
    eff_ang = 270.0 if eff_dir == "V_DOWN" else (90.0 if eff_dir == "V" else 0.0)
    raw_txt = _strip_leading_wire_one(raw_txt, eff_dir, ctx.binary, bx0, by0, by1, bw, bh, w, h)
    new_toks = _build_raw_box_tokens(
        ctx, raw_txt, bx0, by0, bx1, by1, score, meta, eff_dir, eff_ang, is_subscript_probe_only
    )
    ctx.tokens.extend(new_toks)

    if is_subscript_probe_only:
        if new_toks:
            ctx.probe_box_meta.append(
                (new_toks[0], bx0, by0, bx1, by1, str(raw_txt or ""), float(score), det_conf, eff_dir, src_tag)
            )
        return

    ctx.removal_boxes.append(
        _token_removal_box(ctx, new_toks, bx0, by0, bx1, by1, raw_txt, score, det_conf, eff_dir, src_tag)
    )


def _rescue_subscript_refdes(
    gray: np.ndarray, tokens: List[AnnotatedTextToken], color_bgr: Optional[np.ndarray]
) -> None:
    """Rescue vintage lowered-subscript RefDes tokens garbled into role='other' or suspicious
    aliases (e.g. 'RsT'->'R57', 'Cns'->'C75', 'R12!'->'R121') in place."""
    try:
        from ..vector_decomp.subscript_refdes import rescue_subscript_refdes_tokens

        src_g_sub = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
        rescue_subscript_refdes_tokens(
            src_g_sub,
            tokens,
            bgr=color_bgr,
            eng=_get_ocr_engine(),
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


def _merge_split_inductor_value(
    tokens: List[AnnotatedTextToken], ia: int, ta: AnnotatedTextToken, ta_txt: str, consumed: Set[int]
) -> Optional[AnnotatedTextToken]:
    """Horizontal split inductor value: bare number + 'H'/'uH'/'μH'/'mH'/'uL' ('18' + 'uH')."""
    if not (re.fullmatch(r"\d+(?:\.\d+)?", ta_txt) and ta.direction == "H"):
        return None
    ax, ay, aw, ah = ta.bbox
    best_ib = -1
    best_gap = 1e9
    best_unit = ""
    for ib, tb in enumerate(tokens):
        if ib == ia or ib in consumed:
            continue
        tb_raw = (tb.raw_text or tb.text or "").strip().replace("μ", "u").replace("µ", "u")
        if not re.fullmatch(r"(?:[uUmM]?[Hh]|[uU][LlIi])", tb_raw):
            continue
        bx, by, bw, bh = tb.bbox
        gap_x = bx - (ax + aw)
        max_h = max(ah, bh, 12)
        if -4 <= gap_x <= int(1.35 * max_h) and abs(ta.cy - tb.cy) <= 0.45 * max_h:
            if gap_x < best_gap:
                best_gap = gap_x
                best_ib = ib
                if tb_raw.upper() == "H":
                    best_unit = "uH" if gap_x >= max(8, int(0.22 * max_h)) else "H"
                elif tb_raw.lower().startswith("m"):
                    best_unit = "mH"
                else:
                    best_unit = "uH"
    if best_ib < 0 or best_unit not in ("uH", "mH"):
        return None
    tb = tokens[best_ib]
    info_ind = classify_text_token(f"{ta_txt}{best_unit}")
    if not (info_ind["role"] == "value" and info_ind["comp_hint"] == "ind"):
        return None
    nt = _merged_bbox_token(ta, tb, info_ind["text"], "value", "ind", parsed_value=info_ind["parsed_value"])
    consumed.add(ia)
    consumed.add(best_ib)
    return nt


def _is_known_part_or_grade(repaired: str) -> bool:
    if repaired in _KNOWN_PART_HINTS:
        return True
    if len(repaired) >= 5 and repaired[-1].isalpha() and repaired[:-1] in _KNOWN_PART_HINTS:
        return True
    return False


def _merge_stacked_part_numbers(
    tokens: List[AnnotatedTextToken], ia: int, ta: AnnotatedTextToken, ta_txt: str, consumed: Set[int]
) -> Optional[AnnotatedTextToken]:
    """Generic stacked two-line part-number merge backed by `_KNOWN_PART_HINTS`
    (e.g. 'PC'/'uPC' above '16C' -> 'uPC16C', 'HA' above '1137' -> 'HA1137', 'STK' above '463' -> 'STK-463')."""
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
            if not _is_known_part_or_grade(rep):
                continue
            # Ensure upper prefix genuinely contributed (lower line alone wouldn't resolve to the same part)
            if _repair_part_number_ocr(tb_up) == rep:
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


def _merge_split_tokens(tokens: List[AnnotatedTextToken]) -> List[AnnotatedTextToken]:
    """Merge adjacent split inductor values ('2.2' + 'H' -> '2.2uH') and vertically stacked
    two-line part numbers backed by `_KNOWN_PART_HINTS`."""
    consumed: Set[int] = set()
    merged_extra: List[AnnotatedTextToken] = []
    for ia, ta in enumerate(tokens):
        if ia in consumed:
            continue
        ta_txt = (ta.text or ta.raw_text or "").strip()
        nt = _merge_split_inductor_value(tokens, ia, ta, ta_txt, consumed)
        if nt is None:
            nt = _merge_stacked_part_numbers(tokens, ia, ta, ta_txt, consumed)
        if nt is not None:
            merged_extra.append(nt)
    if consumed:
        tokens = [t for idx_t, t in enumerate(tokens) if idx_t not in consumed] + merged_extra
    return tokens


def _complete_edge_clipped_part(tok: AnnotatedTextToken, t_up: str, w: int) -> bool:
    """Complete/classify a token touching the left or right image edge via `_KNOWN_PART_HINTS`."""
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


def _rescue_clipped_part_numbers(
    gray: Optional[np.ndarray],
    tokens: List[AnnotatedTextToken],
    w: int,
    *,
    removal_boxes: Optional[List[Any]] = None,
) -> None:
    """Unified generic clipped part-number completion pass backed by `_KNOWN_PART_HINTS`.

    1. Image-edge clipped tokens (`tx <= 4` or `tx + tw >= w - 4`): complete or classify any unique
       known-part suffix/prefix directly from `_KNOWN_PART_HINTS`.
    2. Interior clipped tokens (`role == 'other'`): when a known-part suffix sits beside a
       semiconductor RefDes (expand left) or a known-part prefix is right-clipped (expand right),
       pixel-verify the expanded crop via batched `electronics_ocr`.
    """
    if not tokens:
        return

    # Stage 1: Image-edge clipped prefix/suffix completion
    for tok in tokens:
        t_up = (tok.text or tok.raw_text or "").strip().upper()
        _complete_edge_clipped_part(tok, t_up, w)

    # Stage 2: Interior pixel-verified prefix/suffix expansion
    if gray is None or gray.size == 0:
        return
    h, gw = gray.shape[:2]
    semi_refs = [
        tk
        for tk in tokens
        if tk.role == "refdes"
        and tk.direction == "H"
        and re.match(r"^(?:Q|TR|D|IC|ZD|CR)\d", (tk.text or "").strip().upper())
    ]

    cands: List[Tuple[AnnotatedTextToken, str, str, Tuple[int, int, int, int], np.ndarray]] = []
    for tok in tokens:
        if tok.role != "other" or tok.direction != "H":
            continue
        t_up = (tok.text or tok.raw_text or "").strip().upper()
        tx, ty, tw, th = tok.bbox
        if th < 16 or tw < 16:
            continue

        # Left-clipped suffix adjacent to a semiconductor RefDes
        if semi_refs and (t_up in _INTERIOR_PN_SUFFIXES or bool(re.fullmatch(r"\d{3,4}[A-Z]?", t_up))):
            best_rf: Optional[AnnotatedTextToken] = None
            best_gap = 1e9
            for rf in semi_refs:
                rx, ry, rw, rh = rf.bbox
                vgap = max(ty - (ry + rh), ry - (ty + th))
                if not (-int(0.45 * th) <= vgap <= int(1.4 * th)):
                    continue
                if not (tx - int(3.2 * th) <= rx < tx - int(0.4 * th)):
                    continue
                if abs(vgap) < best_gap:
                    best_gap = abs(vgap)
                    best_rf = rf
            if best_rf is not None:
                rx, _, _, _ = best_rf.bbox
                ex0 = max(0, rx - 4)
                ey0 = max(0, ty - 3)
                ex1 = min(gw, tx + tw + 4)
                ey1 = min(h, ty + th + 3)
                if (
                    ex1 - ex0 > tw + 6
                    and ey1 > ey0 + 4
                    and not any(
                        other is not tok
                        and other is not best_rf
                        and other.bbox[0] < tx
                        and (other.bbox[0] + other.bbox[2]) > ex0 + 4
                        and min(other.bbox[1] + other.bbox[3], ey1) - max(other.bbox[1], ey0) >= int(0.45 * th)
                        for other in tokens
                    )
                ):
                    sub = gray[ey0:ey1, ex0:ex1]
                    if sub.size > 0:
                        cands.append((tok, t_up, "left", (ex0, ey0, ex1, ey1), sub))
                        continue

        # Right-clipped known-part prefix (hyphenated or unhyphenated)
        if t_up in _INTERIOR_PN_PREFIXES:
            ex0 = max(0, tx - 3)
            ey0 = max(0, ty - 3)
            ex1 = min(gw, tx + tw + int(round(0.55 * th)))
            ey1 = min(h, ty + th + 3)
            if (
                ex1 - ex0 > tw + 6
                and ey1 > ey0 + 4
                and not any(
                    other is not tok
                    and other.bbox[0] >= tx + tw - 2
                    and other.bbox[0] < ex1 - 2
                    and min(other.bbox[1] + other.bbox[3], ey1) - max(other.bbox[1], ey0) >= int(0.45 * th)
                    for other in tokens
                )
            ):
                sub = gray[ey0:ey1, ex0:ex1]
                if sub.size > 0:
                    cands.append((tok, t_up, "right", (ex0, ey0, ex1, ey1), sub))

    if not cands:
        return

    try:
        from ..vector_decomp.electronics_ocr import recognize_general_ocr_crops

        preds = recognize_general_ocr_crops([c[4] for c in cands])
    except Exception:
        return

    from ..vector_decomp.text_remover import TextRemovalBox

    for (tok, t_up, side, (ex0, ey0, ex1, ey1), _sub), (pred, conf) in zip(cands, preds):
        min_conf = 0.85 if side == "right" else 0.80
        if float(conf) < min_conf or not pred:
            continue
        info = classify_text_token(pred)
        if info.get("role") != "part_number":
            continue
        pn_txt = str(info.get("text") or "").strip()
        if len(pn_txt) <= len(t_up):
            continue
        if side == "left" and not pn_txt.upper().endswith(t_up):
            continue
        if side == "right" and not pn_txt.upper().startswith(t_up):
            continue
        tok.text = pn_txt
        tok.raw_text = pred
        tok.role = "part_number"
        tok.comp_hint = info.get("comp_hint")
        tok.category = classify_token_category(tok)
        tok.bbox = (ex0, ey0, ex1 - ex0, ey1 - ey0)
        tok.cx = 0.5 * (ex0 + ex1)
        tok.cy = 0.5 * (ey0 + ey1)
        tok.score = max(float(tok.score), float(conf))
        if removal_boxes is not None:
            removal_boxes.append(
                TextRemovalBox(
                    x0=ex0,
                    y0=ey0,
                    x1=ex1,
                    y1=ey1,
                    raw_text=pn_txt,
                    score=float(conf),
                    det_conf=float(conf),
                    direction="H",
                    source=f"{side}_clipped_pn_rescue",
                    is_prose=False,
                    is_red_ink=False,
                    has_domain_token=True,
                    domain_roles=("part_number",),
                )
            )


def _append_upgraded_probe_removal_boxes(
    probe_box_meta: List[Tuple[AnnotatedTextToken, int, int, int, int, str, float, float, str, str]],
    removal_boxes: List[Any],
) -> None:
    """Include subscript probes that were upgraded to verified RefDes in text removal."""
    from ..vector_decomp.text_remover import TextRemovalBox

    for p_tok, px0, py0, px1, py1, p_raw, p_sc, p_dconf, p_dir, p_src in probe_box_meta:
        if p_tok.role == "refdes":
            removal_boxes.append(
                TextRemovalBox(
                    x0=px0,
                    y0=py0,
                    x1=px1,
                    y1=py1,
                    raw_text=str(p_tok.text or p_raw),
                    score=max(float(p_tok.score), p_sc),
                    det_conf=p_dconf,
                    direction=p_dir,
                    source=p_src,
                    is_prose=False,
                    is_red_ink=False,
                    has_domain_token=True,
                    domain_roles=("refdes",),
                )
            )


def _forward_suppressed_raw_boxes_for_erasure(
    raw_ocr_items: List[_RawOcrItem],
    removal_boxes: List[Any],
    color_bgr: Optional[np.ndarray],
    w: int,
    h: int,
) -> None:
    """Forward high-confidence native / upscale raw boxes that `_dedup_raw_ocr_boxes` suppressed
    (e.g. '1' overlapping '1S2076') ONLY for text erasure, never as emitted tokens."""
    from ..vector_decomp.text_remover import TextRemovalBox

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
        already_cov = False
        for ex0, ey0, ex1, ey1 in existing_rem_rects:
            iw = max(0, min(rx1, ex1) - max(rx0, ex0))
            ih = max(0, min(ry1, ey1) - max(ry0, ey0))
            if iw > 0 and ih > 0 and (float(iw * ih) / r_area) >= 0.65:
                already_cov = True
                break
        if already_cov:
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
    """
    Run the offline native OCR recall pipeline on a schematic image (native H/V pass +
    optional tiny-font upscale pass + wire-erased CC residual text proposal pass), classify all
    tokens into structured electronics roles, and return `(tokens, no_text_binary)` with strict
    CC-safe text masking preserving:
      1. Long continuous wires (H/V morphological protection)
      2. Outer walls of European IEC rectangular resistors & DIP IC frames
      3. Solid filled graphical symbols & wire-bridging circuit symbols (resistors, coils, diodes)
      4. Single-character & CC-residual safety guards (never clip diode/cap/wire strokes)
    """
    tokens: List[AnnotatedTextToken] = []
    no_text_bin = binary.copy()

    if gray is None or binary is None or gray.size == 0 or binary.size == 0:
        return tokens, no_text_bin

    cfg = get_ocr_recall_config(recall_config)
    rgb = gray if gray.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = binary.shape[:2]
    color_bgr = _resolve_color_bgr(gray, bgr)

    # Only apply OCR-side halftone stipple whitening on non-dense crops/tiles;
    # on low-DPI full-chassis dense scans, tiny text glyph fragments have area<=14px.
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
        res_boxes = _dedup_raw_ocr_boxes(items, return_meta=True)
        if cfg.enable_merged_box_split:
            res_boxes = _split_merged_raw_boxes_with_eocr(ocr_rgb, res_boxes, cfg)
        out_toks: List[AnnotatedTextToken] = []
        ctx = _TokenEmitContext(binary=binary, color_bgr=color_bgr, cfg=cfg, w=w, h=h, tokens=out_toks)
        for box, raw_txt, score, tdir, meta in res_boxes:
            _emit_raw_box(ctx, box, raw_txt, score, tdir, meta)
        if need_tokens:
            _rescue_subscript_refdes(gray, out_toks, color_bgr)
        # Rescue single-letter RefDes subscript stubs ('C' -> 'C111') and prune un-upgraded probes
        out_toks = _rescue_single_letter_subscript_probes(src_g_prb, out_toks)
        rem: List[Any] = []
        if collect_removal:
            rem = ctx.removal_boxes
            _append_upgraded_probe_removal_boxes(ctx.probe_box_meta, rem)
            _forward_suppressed_raw_boxes_for_erasure(items, rem, color_bgr, w, h)
        if need_tokens:
            out_toks = _merge_split_tokens(out_toks)
            _rescue_clipped_part_numbers(src_g_prb, out_toks, w, removal_boxes=(rem if collect_removal else None))
            # Link stacked standalone 'multi_refdes' / single 'refdes' legends with adjacent 'part_number'
            _link_stacked_multi_refdes(out_toks)
        return out_toks, rem

    from ..vector_decomp.text_remover import remove_text_from_schematic

    src_g_prb = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    tokens, removal_boxes = _finalize_items(
        raw_ocr_items, collect_removal=True, need_tokens=not bool(norm_raw_items)
    )
    if norm_raw_items:
        tokens, _ = _finalize_items(norm_raw_items, collect_removal=False, need_tokens=True)

    # Wire-safe & symbol-safe schematic text removal on `binary` (plus faint-gray / red-ink mask)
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
