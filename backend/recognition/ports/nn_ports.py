"""Stage 3 NN-primary external port detection, exclusion geometry, wire probing, and orchestration.

Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
Rank-3 module in the ``backend/recognition/ports/`` DAG:
  - Defines ``ExternalPort`` and all geometric exclusion / solid-dot / wire-probing primitives.
  - Runs YOLOv11n-Pose ``ext_port`` (class 23) detections as the primary source, fusing tight
    hollow-ring geometry when available and isolating legacy pixel fallbacks in ``legacy_ports.py``.
  - When NN ``vision_ext_ports`` is active, prunes unconfirmed legacy square-pad, near-edge,
    rotary-switch column, and non-TP interior contours *before* collinear grouping and OCR,
    retaining only ablation-proven border hollow-ring, explicit 1-wire ``TP`` test-point, and
    circled-number post rescues.
  - Lazily resolves neural outline tracks via ``backend.recognition.wires.neural_outlines`` only when
    the caller omits ``dotted_mask`` or ``border_tracks``.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.common.geometry import stroke_width as _geom_stroke_width
from backend.common.scale import current_scale, param, px as _spx
from backend.recognition.core.types import Element, LabelInfo, Pin
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph

from .legacy_ports import (
    _detect_circled_number_posts,
    _detect_terminal_post_candidates,
    _fit_circled_number_radius,
    _verify_circled_number_ring,
    _verify_hollow_ring,
)
from .port_labels import (
    _BARE_PIN_NUM_RE,
    _CORE_IO_TAGS,
    _POWER_RAIL_RE,
    _TERMINAL_ID_RE,
    _is_global_port_name,
    _is_tp_token_text,
    _match_label_for_terminal,
)
from .switch_pins import (
    extract_circled_rotary_switch_pins,
    extract_nn_switch_pins,
    label_switch_pin_clusters,
)

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------


@dataclass
class ExternalPort:
    """Detected board-edge terminal post or partial-schematic boundary wire port."""

    x: float  # Exact wire attachment x in working image coordinates
    y: float  # Exact wire attachment y in working image coordinates
    pin_number: Optional[str]  # Parsed pin number if present ("25", "14", "37", "300", "N901")
    label_name: str  # Clean LTspice/SPICE-safe port label ("PIN_25", "26_MUT", "N901", "IN")
    edge_side: str = "PORT"  # Optional legacy metadata ("L" | "R" | "T" | "B" | "BOARD" | "PORT")
    wire_dir: str = "R"  # Direction wire enters the circuit from port: "L" | "R" | "T" | "B"
    confidence: float = 0.85  # Detection + OCR confidence in [0.0, 1.0]
    kind: str = "terminal_post"  # "terminal_post" | "square_pad" | "boundary_wire"
    raw_text: str = ""
    center_x: float = 0.0
    center_y: float = 0.0
    radius: float = 0.0
    source: str = "deterministic"  # "deterministic" | "vision" | "fused"
    base_label: str = ""  # Printed port label prior to unique SPICE suffix disambiguation (_1/_2)

    def to_element(self, idx: int = 1) -> Element:
        """Convert this external port into a unified 1-pin `Element` (`comp_type="ext_port"`).

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `self` `ExternalPort` in `work_px` and 1-based sequence index `idx`.
    Outputs: 1-pin `Element` with `work_px` bbox/center/pin, OCR label metadata, and port extras.
    """
        cx = float(self.center_x) if self.center_x > 0.0 else float(self.x)
        cy = float(self.center_y) if self.center_y > 0.0 else float(self.y)
        rad = max(6.0, float(self.radius) if self.radius > 0.0 else 10.0)
        bx = int(round(cx - rad))
        by = int(round(cy - rad))
        bsz = max(8, int(round(2.0 * rad)))
        disp_label = (self.base_label or self.label_name or "").strip()
        has_ocr_label = bool(
            self.pin_number
            or (self.raw_text or "").strip()
            or (disp_label and not disp_label.upper().startswith("EXT_"))
        )
        return Element(
            id=f"ext_port_{idx}",
            comp_type="ext_port",
            bbox=(bx, by, bsz, bsz),
            cx=cx,
            cy=cy,
            rotation="R0",
            confidence=float(self.confidence),
            pins=[
                Pin(
                    name="1",
                    x=float(self.x),
                    y=float(self.y),
                    side="C",
                    source=self.source,
                )
            ],
            refdes=(disp_label if has_ocr_label else None),
            value=(self.pin_number or disp_label or self.label_name),
            labels=LabelInfo(refdes_source=("ocr" if has_ocr_label else "none")),
            vector_evidence={
                "source": self.source,
                "port_kind": self.kind,
                "radius": float(self.radius),
            },
            extras={
                "port_label": self.label_name,
                "pin_number": self.pin_number,
                "port_kind": self.kind,
                "edge_side": self.edge_side,
                "wire_dir": self.wire_dir,
                "raw_text": self.raw_text,
                "radius": float(self.radius),
                "source": self.source,
            },
        )

    def to_net_flag_dict(self) -> Dict[str, Any]:
        """Serialize this external port into the `net_flags` dict schema consumed by wire tracing.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `self` `ExternalPort` in `work_px`.
    Outputs: Dict with `name`, `cx`/`cy`, `is_ground`, `is_external_port`, direction, and confidence fields.
    """
        return {
            "name": self.label_name,
            "cx": float(self.x),
            "cy": float(self.y),
            "is_ground": self.label_name.upper() in ("GND", "0", "EARTH"),
            "is_external_port": True,
            "pin_number": self.pin_number,
            "edge_side": self.edge_side,
            "wire_dir": self.wire_dir,
            "kind": self.kind,
            "confidence": float(self.confidence),
            "raw_text": self.raw_text,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Scale, Exclusion Geometry, Solid-Dot Guard & Wire Probing
# ---------------------------------------------------------------------------


def _resolve_symbol_px(elements: Sequence[Element]) -> float:
    """Resolve the drawing's nominal symbol scale (`symbol_px`) from context, elements, or default.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `elements` sequence of `Element`s in `work_px`.
    Outputs: Positive `symbol_px` scale in px (`ScaleContext`, median non-IC/GND span, or `param("ref_symbol_px")`).
    """
    spx = current_scale().symbol_px
    if spx is not None and spx > 0.0:
        return float(spx)
    spans = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type not in ("gnd", "ic", "opamp", "opamp2", "ext_port")
        and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if spans:
        return float(np.median(spans))
    return float(param("ref_symbol_px"))


def _element_exclusion_boxes(
    elements: Sequence[Element],
    *,
    symbol_px: float = 67.5,
) -> Tuple[
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, float]],
]:
    """Extract component, shielded magnetic, IC body, and IC pin-badge exclusion geometries.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `elements` sequence (`work_px`) and `symbol_px` nominal symbol span in px.
    Outputs: `(comp_boxes, mag_boxes, ic_boxes, ic_badges)` in `work_px` (excluding GND elements).
    """
    comp_boxes: List[Tuple[int, int, int, int]] = []
    mag_boxes: List[Tuple[int, int, int, int]] = []
    ic_boxes: List[Tuple[int, int, int, int]] = []
    ic_badges: List[Tuple[float, float, float]] = []
    shield_min_dim = max(36.0, 0.72 * symbol_px)
    for el in elements:
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        if el.comp_type in ("crystal", "ind"):
            comp_boxes.append((bx, by, bw, bh))
            if min(bw, bh) >= shield_min_dim:
                mag_boxes.append((bx, by, bw, bh))
        elif el.comp_type in ("ic", "opamp", "opamp2"):
            ic_boxes.append((bx, by, bw, bh))
            comp_boxes.append((bx, by, bw, bh))
            for pin_p in ((el.ic.ic_pins if el.ic is not None else None) or ()):
                br = float(pin_p.badge_radius or 0.0)
                if br > 0.0 and pin_p.x is not None and pin_p.y is not None:
                    ic_badges.append((float(pin_p.x), float(pin_p.y), br))
        else:
            comp_boxes.append((bx, by, bw, bh))
    return comp_boxes, mag_boxes, ic_boxes, ic_badges


def _near_ic_perimeter_or_badge(
    x: float,
    y: float,
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    *,
    symbol_px: float = 67.5,
) -> bool:
    """Check whether a point falls inside an IC pin-badge halo or scale-padded IC perimeter box.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Coordinates `(x, y)`, `ic_boxes` `(x, y, w, h)`, `ic_badges` `(cx, cy, r)`, and `symbol_px` in `work_px`.
    Outputs: `True` if `(x, y)` lies near any IC perimeter or pin badge, else `False`.
    """
    badge_pad = max(12.0, 0.24 * symbol_px)
    for bcx, bcy, br in ic_badges:
        if math.hypot(x - bcx, y - bcy) <= max(0.40 * symbol_px, br + badge_pad):
            return True
    large_ic_min = max(120.0, 1.75 * symbol_px)
    large_ic_pad = max(16.0, 0.33 * symbol_px)
    small_ic_pad = max(8.0, min(10.0, 0.15 * symbol_px))
    for bx, by, bw, bh in ic_boxes:
        pad = large_ic_pad if min(bw, bh) >= large_ic_min else small_ic_pad
        if (bx - pad) <= x <= (bx + bw + pad) and (by - pad) <= y <= (by + bh + pad):
            return True
    return False


def _is_solid_dot_not_hollow_post(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> bool:
    """Reject solid black wire junction dots by checking grayscale core darkness directly.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `gray` grayscale image, `bin_u8` binary mask, and circle `(cx, cy, r)` in `work_px`.
    Outputs: `True` if the interior disk in `gray` is a solid dark dot rather than a hollow post, else `False`.
    """
    h, w = gray.shape[:2]
    r_core = max(2.0, min(8.0, r * 0.45))
    ri = int(math.ceil(r_core))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - ri), min(w, ix + ri + 1)
    y0, y1 = max(0, iy - ri), min(h, iy + ri + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_core * r_core)
    if int(np.sum(disk)) < 4:
        return False
    disk_g = gray[y0:y1, x0:x1][disk]
    mean_g = float(np.mean(disk_g))
    p75_g = float(np.percentile(disk_g, 75))
    max_g = float(np.max(disk_g))
    if mean_g < 130.0 and p75_g < 155.0:
        return True
    if max_g < 145.0:
        return True
    c5 = gray[max(0, iy - 2) : min(h, iy + 3), max(0, ix - 2) : min(w, ix + 3)]
    if c5.size >= 4 and float(np.mean(c5)) < 95.0 and float(np.max(c5)) < 135.0:
        return True
    return False


def _gnd_exclusion_boxes(elements: Sequence[Element]) -> List[Tuple[int, int, int, int]]:
    """Collect positive-area bounding boxes of detected GND symbols for geometric exclusion.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `elements` sequence of `Element`s in `work_px`.
    Outputs: List of `(bx, by, bw, bh)` integer bboxes for all `gnd` elements.
    """
    out: List[Tuple[int, int, int, int]] = []
    for el in elements:
        if el.comp_type == "gnd":
            bx, by, bw, bh = el.bbox
            if bw > 0 and bh > 0:
                out.append((int(bx), int(by), int(bw), int(bh)))
    return out


def _point_near_gnd_box(
    x: float,
    y: float,
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    margin_frac: float = 0.30,
) -> bool:
    """Check whether a point lies on or within a scale-relative margin around any GND bounding box.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Coordinates `(x, y)`, `gnd_boxes` `(x, y, w, h)` in `work_px`, and `margin_frac` fraction of max dim.
    Outputs: `True` if `(x, y)` falls within `max(6.0, margin_frac * max(gw, gh))` of a GND box, else `False`.
    """
    for gx, gy, gw, gh in gnd_boxes:
        pad = max(6.0, margin_frac * float(max(gw, gh)))
        if (gx - pad) <= x <= (gx + gw + pad) and (gy - pad) <= y <= (gy + gh + pad):
            return True
    return False


def _point_in_boxes(x: float, y: float, boxes: Sequence[Tuple[int, int, int, int]], pad: float = 2.0) -> bool:
    """Check whether a point falls inside any axis-aligned bounding box inflated by `pad`.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Coordinates `(x, y)`, `boxes` sequence of `(bx, by, bw, bh)`, and `pad` in `work_px`.
    Outputs: `True` if `(x, y)` lies inside at least one padded box, else `False`.
    """
    for bx, by, bw, bh in boxes:
        if (bx - pad) <= x <= (bx + bw + pad) and (by - pad) <= y <= (by + bh + pad):
            return True
    return False


def _probe_terminal_wires(
    wire_bin: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    stroke_w: float,
) -> List[Tuple[str, float, float, float]]:
    """Probe the four cardinal directions outward from a terminal rim for attached thin wires.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `wire_bin` binary wire mask, circle `(cx, cy, r)`, and `stroke_w` in `work_px`.
    Outputs: List of `(dir_name, attach_x, attach_y, wire_run_len)` tuples for each valid cardinal wire (`L`/`R`/`T`/`B`).
    """
    h, w = wire_bin.shape[:2]
    min_run = max(10, int(round(max(r * 1.15, stroke_w * 3.5))))
    max_probe = max(min_run + 16, int(round(max(r * 3.5, stroke_w * 10.0))))
    band_half = max(3, int(round(max(stroke_w * 1.35, r * 0.38))))
    perp_check = max(band_half + 4, int(round(stroke_w * 2.5)) + 3)

    dirs = (("L", -1, 0), ("R", 1, 0), ("T", 0, -1), ("B", 0, 1))
    found: List[Tuple[str, float, float, float]] = []

    for dname, dx, dy in dirs:
        start_d = max(2, int(math.floor(r)) + 1)
        end_d = int(math.ceil(r)) + max_probe
        hits = 0
        max_cont = 0
        cur_cont = 0
        gap_allow = 0
        perp_wide = 0
        last_hit_d = start_d

        for step in range(start_d, end_d + 1):
            px = int(round(cx + dx * step))
            py = int(round(cy + dy * step))
            if px < 0 or px >= w or py < 0 or py >= h:
                if cur_cont >= max(5, int(round(r * 0.6))):
                    max_cont = max(max_cont, min_run)
                break

            if dx != 0:
                y0, y1 = max(0, py - band_half), min(h, py + band_half + 1)
                has_ink = bool(np.any(wire_bin[y0:y1, px] > 0))
                ya, yb = max(0, py - perp_check), min(h, py + perp_check + 1)
                col_sum = int(np.sum(wire_bin[ya:yb, px] > 0))
            else:
                x0, x1 = max(0, px - band_half), min(w, px + band_half + 1)
                has_ink = bool(np.any(wire_bin[py, x0:x1] > 0))
                xa, xb = max(0, px - perp_check), min(w, px + perp_check + 1)
                col_sum = int(np.sum(wire_bin[py, xa:xb] > 0))

            if has_ink:
                hits += 1
                cur_cont += 1
                gap_allow = 0
                last_hit_d = step
                if cur_cont > max_cont:
                    max_cont = cur_cont
                if col_sum > max(14, int(round(stroke_w * 4.2))):
                    perp_wide += 1
            else:
                gap_allow += 1
                if gap_allow > 3:
                    if cur_cont >= min_run:
                        break
                    cur_cont = 0
                    if step > start_d + max(8, int(round(r * 0.8))) and hits < 4:
                        break

        if max_cont >= min_run and (perp_wide / float(max(1, hits))) < 0.72:
            attach_x = cx + dx * (r + 1.0)
            attach_y = cy + dy * (r + 1.0)
            found.append((dname, attach_x, attach_y, float(last_hit_d - start_d + 1)))

    return found


def _dist_to_border_tracks(
    x: float, y: float, border_tracks: Sequence[Tuple[str, float, float, float]]
) -> Tuple[float, Optional[str]]:
    """Compute minimum Euclidean distance from a point to any dotted or dashed border track.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Coordinates `(x, y)` and `border_tracks` sequence of `(orient, coord, start, end)` in `work_px`.
    Outputs: `(min_dist_px, best_orient_or_None)` where `best_orient` is `'H'`, `'V'`, or `None`.
    """
    best_d = 1e9
    best_o: Optional[str] = None
    for bo, bc, ba, bb in border_tracks:
        if bo == "H":
            px = min(max(x, ba), bb)
            d = math.hypot(x - px, y - bc)
        else:
            py = min(max(y, ba), bb)
            d = math.hypot(x - bc, y - py)
        if d < best_d:
            best_d = d
            best_o = bo
    return best_d, best_o


# ---------------------------------------------------------------------------
# Neural Outlines Fallback & NN ext_port Primary Extraction / Fusion
# ---------------------------------------------------------------------------


def _resolve_outline_tracks(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    sw: float,
    vg: Optional[VectorGraph],
    dotted_mask: Optional[np.ndarray],
    border_tracks: Optional[Sequence[Tuple[str, float, float, float]]],
) -> Tuple[np.ndarray, List[Tuple[str, float, float, float]]]:
    """Resolve dotted/dashed outline mask and border tracks, lazily invoking neural outlines if omitted.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `gray`, `bin_u8`, `sw` stroke width in `work_px`, optional `vg`, `dotted_mask`, and `border_tracks`.
    Outputs: `(dotted_mask, tracks_list)` merging neural outline tracks and `vg.border_segments` in `work_px`.
    """
    h, w = bin_u8.shape[:2]
    tracks_list: List[Tuple[str, float, float, float]] = list(border_tracks) if border_tracks is not None else []
    if dotted_mask is None or border_tracks is None:
        dd = None
        try:
            from backend.recognition.wires.neural_outlines import detect_neural_outlines

            dd = detect_neural_outlines(bin_u8, gray=gray, stroke_w=sw)
        except Exception:
            _log.warning("nn_ports._resolve_outline_tracks: neural outline detection failed", exc_info=True)
            dd = None
        if dotted_mask is None:
            dotted_mask = dd.mask if dd is not None else np.zeros((h, w), dtype=np.uint8)
        if border_tracks is None:
            tracks_list = list(dd.tracks) if dd is not None else []
    if vg is not None:
        for bs in getattr(vg, "border_segments", []) or []:
            if bs.orient == "H":
                tracks_list.append(("H", 0.5 * (bs.y1 + bs.y2), min(bs.x1, bs.x2), max(bs.x1, bs.x2)))
            elif bs.orient == "V":
                tracks_list.append(("V", 0.5 * (bs.x1 + bs.x2), min(bs.y1, bs.y2), max(bs.y1, bs.y2)))
    return dotted_mask, tracks_list


def _verify_unmatched_vision_post(
    vcx: float,
    vcy: float,
    vpx: float,
    vpy: float,
    vr: float,
    vconf: float,
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    sw: float,
    tracks_list: Sequence[Tuple[str, float, float, float]],
    clean_ocr_tokens: Sequence[AnnotatedTextToken],
) -> Optional[Dict[str, Any]]:
    """Validate an unmatched NN `ext_port` detection against solid-dot, wire, ring, and circled-number guards.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Vision center `(vcx, vcy)`, pin `(vpx, vpy)`, radius `vr`, `vconf`, `gray`/`bin_u8`/`wire_bin`, `sw`, `tracks_list`, and `clean_ocr_tokens` (`work_px`).
    Outputs: Verified `'vision'` candidate dict (including `circled_num` when matched), or `None` if rejected.
    """
    if _is_solid_dot_not_hollow_post(gray, bin_u8, vpx, vpy, vr) or _is_solid_dot_not_hollow_post(
        gray, bin_u8, vcx, vcy, vr
    ):
        return None

    vwires = _probe_terminal_wires(wire_bin, vpx, vpy, vr, sw) or _probe_terminal_wires(wire_bin, vcx, vcy, vr, sw)
    if not vwires:
        return None

    d_vb, _ = _dist_to_border_tracks(vcx, vcy, tracks_list)
    in_num_tok = next(
        (
            tk
            for tk in clean_ocr_tokens
            if tk.assigned_element_id is None
            and (
                (
                    _BARE_PIN_NUM_RE.match((tk.text or "").strip())
                    and not (len((tk.text or "").strip()) > 1 and (tk.text or "").strip().startswith("0"))
                    and 1 <= int((tk.text or "").strip()) <= 99
                )
                or (len((tk.text or "").strip()) == 1 and (tk.text or "").strip().isalpha())
            )
            and math.hypot(tk.cx - vcx, tk.cy - vcy) <= max(8.0, 0.55 * vr)
        ),
        None,
    )
    is_circled_v = False
    if in_num_tok is not None:
        for r_try in (vr * 0.72, vr * 0.86, vr):
            if r_try >= 8.5 and _verify_circled_number_ring(gray, bin_u8, vcx, vcy, r_try, sw)[0]:
                is_circled_v = True
                break
    if len(vwires) >= 3 and d_vb > max(18.0, vr * 2.0) and not is_circled_v:
        return None
    if d_vb > max(18.0, vr * 1.85) and not is_circled_v:
        has_ring = False
        for r_try in (vr * 0.65, vr * 0.80, vr):
            if r_try < 4.5:
                continue
            ok_vr, rcov_vr, ifill_vr = _verify_hollow_ring(bin_u8, vcx, vcy, r_try, sw)
            if ok_vr or (rcov_vr >= 0.76 and ifill_vr <= 0.22):
                has_ring = True
                break
        if not has_ring:
            return None

    v_entry: Dict[str, Any] = {
        "cx": vcx,
        "cy": vcy,
        "r": vr,
        "kind": "terminal_post",
        "wires": vwires,
        "geom_score": max(0.72, vconf),
        "source": "vision",
        "vision_pin": (vpx, vpy),
    }
    if is_circled_v and in_num_tok is not None:
        v_entry["circled_num"] = (in_num_tok.text or "").strip()
    return v_entry


def _fuse_nn_ext_ports(
    cands: List[Dict[str, Any]],
    vision_ext_ports: Sequence[Any],
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    sw: float,
    tracks_list: Sequence[Tuple[str, float, float, float]],
    clean_ocr_tokens: Sequence[AnnotatedTextToken],
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    sym_px: float,
) -> None:
    """Fuse native YOLOv11n-Pose class-23 `ext_port` detections into legacy port candidates in place.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Mutable `cands` list, `vision_ext_ports`, `gray`/`bin_u8`/`wire_bin`, `sw`, `tracks_list`, `clean_ocr_tokens`, exclusion boxes/badges, and `sym_px` (`work_px`).
    Outputs: None; upgrades matched candidates to `'fused'` and appends verified unmatched `'vision'` posts into `cands`.
    """
    max_vis_r = max(28.0, 0.48 * sym_px)
    for vdet in vision_ext_ports:
        vconf = float(getattr(vdet, "confidence", 0.0) or 0.0)
        if vconf < 0.35:
            continue
        vbx, vby, vbw, vbh = getattr(vdet, "bbox", (0, 0, 0, 0))
        if vbw <= 2 or vbh <= 2:
            continue
        vcx = float(getattr(vdet, "cx", vbx + 0.5 * vbw))
        vcy = float(getattr(vdet, "cy", vby + 0.5 * vbh))
        vr = max(5.0, min(max_vis_r, 0.5 * max(float(vbw), float(vbh))))

        vpx, vpy = vcx, vcy
        vkpts = getattr(vdet, "keypoints", None) or []
        if vkpts:
            kp0 = vkpts[0]
            kconf = float(getattr(kp0, "conf", 0.0) or 0.0)
            kx = float(getattr(kp0, "x", vcx))
            ky = float(getattr(kp0, "y", vcy))
            if kconf >= 0.30 and math.hypot(kx - vcx, ky - vcy) <= max(12.0, vr * 1.4):
                vpx, vpy = kx, ky

        if (
            _point_in_boxes(vcx, vcy, comp_boxes, pad=4.0)
            or _point_in_boxes(vcx, vcy, mag_boxes, pad=max(14.0, vr * 1.4))
            or (gnd_boxes and _point_near_gnd_box(vcx, vcy, gnd_boxes, margin_frac=0.30))
            or _near_ic_perimeter_or_badge(vcx, vcy, ic_boxes, ic_badges, symbol_px=sym_px)
        ):
            continue

        matched_c = None
        best_d = max(18.0, vr * 1.55)
        for existing_c in cands:
            d_ex = math.hypot(existing_c["cx"] - vcx, existing_c["cy"] - vcy)
            if d_ex <= best_d:
                best_d = d_ex
                matched_c = existing_c
        if matched_c is not None:
            matched_c["geom_score"] = max(float(matched_c.get("geom_score", 0.7)), vconf)
            matched_c["source"] = "fused"
            matched_c["vision_pin"] = (vpx, vpy)
            continue

        v_entry = _verify_unmatched_vision_post(
            vcx, vcy, vpx, vpy, vr, vconf, gray, bin_u8, wire_bin, sw, tracks_list, clean_ocr_tokens
        )
        if v_entry is not None:
            cands.append(v_entry)


def _prune_unconfirmed_legacy_in_nn_mode(
    cands: List[Dict[str, Any]],
    bin_u8: np.ndarray,
    sw: float,
    tracks_list: Sequence[Tuple[str, float, float, float]],
    clean_ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    sym_px: float,
) -> List[Dict[str, Any]]:
    """Prune unconfirmed legacy contour candidates when NN `vision_ext_ports` is active.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `cands` list, `bin_u8`, `sw`, `tracks_list`, `clean_ocr_tokens`, and `sym_px` in `work_px`.
    Outputs: Filtered candidate list keeping `vision`/`fused` posts, `circled_num` posts, border posts, and crisp 1-wire `TP` rings.
    """
    tp_tokens = [
        tok for tok in clean_ocr_tokens if tok.assigned_element_id is None and _is_tp_token_text(tok.text)
    ]
    kept: List[Dict[str, Any]] = []
    for c in cands:
        if c.get("source") in ("vision", "fused") or c.get("circled_num"):
            kept.append(c)
            continue
        if c.get("kind") == "square_pad":
            continue
        cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
        d_b, _ = _dist_to_border_tracks(cx, cy, tracks_list)
        if d_b <= max(16.0, r * 1.85):
            kept.append(c)
            continue
        wires = c.get("wires") or ()
        if len(wires) == 1 and r >= 7.0 and tp_tokens:
            search_r = max(1.15 * sym_px, r * 6.5)
            if any(math.hypot(tk.cx - cx, tk.cy - cy) <= search_r for tk in tp_tokens):
                ok_ir, rcov_ir, ifill_ir = _verify_hollow_ring(bin_u8, cx, cy, r, sw)
                if ok_ir and rcov_ir >= 0.82 and ifill_ir <= 0.14:
                    kept.append(c)
    return kept


def _find_single_wire_strip_indices(
    cands: Sequence[Dict[str, Any]], *, min_col_r: float
) -> Set[int]:
    """Identify collinear 1-wire terminal strips sharing wire direction and matching post radii.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `cands` sequence of candidate dicts and `min_col_r` minimum post radius in `work_px`.
    Outputs: Set of candidate indices belonging to >= 2-post collinear 1-wire terminal strips.
    """
    strip_indices: Set[int] = set()
    for i, ci in enumerate(cands):
        ri = float(ci["r"])
        if ri < min_col_r or len(ci["wires"]) != 1:
            continue
        wd_i = ci["wires"][0][0]
        is_horiz_wire = wd_i in ("L", "R")
        align_tol = max(14.0, ri * 1.15)
        for j, cj in enumerate(cands):
            if j == i or len(cj["wires"]) != 1 or cj["wires"][0][0] != wd_i:
                continue
            rj = float(cj["r"])
            if rj < min_col_r:
                continue
            rmax = max(ri, rj)
            if abs(ri - rj) > max(4.0, 0.28 * rmax):
                continue
            dist_ij = math.hypot(float(ci["cx"]) - float(cj["cx"]), float(ci["cy"]) - float(cj["cy"]))
            if not (2.5 * rmax <= dist_ij <= max(480.0, 32.0 * rmax)):
                continue
            if (is_horiz_wire and abs(ci["cx"] - cj["cx"]) <= align_tol) or (
                (not is_horiz_wire) and abs(ci["cy"] - cj["cy"]) <= align_tol
            ):
                strip_indices.add(i)
                break
    return strip_indices


# ---------------------------------------------------------------------------
# Orchestration Step Helpers for detect_external_edge_ports
# ---------------------------------------------------------------------------


def _filter_clean_port_ocr_tokens(
    ocr_tokens: Sequence[AnnotatedTextToken],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
) -> List[AnnotatedTextToken]:
    """Filter out GND-hatch artifacts, DC-voltage notes, and GND-overlapping OCR tokens before port labeling.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `ocr_tokens` `AnnotatedTextToken` sequence and `gnd_boxes` `(x, y, w, h)` in `work_px`.
    Outputs: Filtered list of clean `AnnotatedTextToken`s eligible for terminal label matching.
    """
    return [
        t
        for t in ocr_tokens
        if not (getattr(t, "extra", None) or {}).get("gnd_hatch_artifact")
        and not (getattr(t, "extra", None) or {}).get("dc_voltage_note")
        and not (getattr(t, "extra", None) or {}).get("dc_voltage_callout")
        and not (
            gnd_boxes
            and (t.text or "").strip().upper() not in ("GND", "EARTH", "0V")
            and _point_near_gnd_box(float(t.cx), float(t.cy), gnd_boxes, margin_frac=0.35)
        )
    ]


def _collect_legacy_port_candidates(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    sw: float,
    clean_ocr_tokens: Sequence[AnnotatedTextToken],
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    sym_px: float,
    has_vision: bool,
) -> List[Dict[str, Any]]:
    """Collect ablation-proven legacy hollow-ring and circled-number port candidates outside exclusions.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `gray`/`bin_u8`/`wire_bin`, `sw`, `clean_ocr_tokens`, component/magnetic/IC/GND exclusion regions, `sym_px` (`work_px`), and `has_vision` flag.
    Outputs: List of legacy terminal-post and circled-number candidate dicts in `work_px`.
    """
    cands = _detect_terminal_post_candidates(
        bin_u8,
        wire_bin,
        sw,
        comp_boxes,
        mag_boxes,
        clean_ocr_tokens,
        symbol_px=sym_px,
        include_square_pads=not has_vision,
        probe_wires_fn=_probe_terminal_wires,
    )
    cands = [
        c
        for c in cands
        if not _is_solid_dot_not_hollow_post(gray, bin_u8, float(c["cx"]), float(c["cy"]), float(c["r"]))
        and not (gnd_boxes and _point_near_gnd_box(float(c["cx"]), float(c["cy"]), gnd_boxes, margin_frac=0.30))
    ]
    if ic_boxes or ic_badges:
        cands = [
            c
            for c in cands
            if not _near_ic_perimeter_or_badge(float(c["cx"]), float(c["cy"]), ic_boxes, ic_badges, symbol_px=sym_px)
        ]

    mag_pad = max(12.0, 0.24 * sym_px)

    def _is_circled_excluded(x: float, y: float) -> bool:
        """Check whether a circled-number candidate center falls inside any component/IC/GND exclusion zone.

        Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
        Inputs: Candidate center `(x, y)` in `work_px`.
        Outputs: `True` if `(x, y)` is inside `comp_boxes`, `mag_boxes`, `gnd_boxes`, or IC perimeters/badges, else `False`.
        """
        return (
            _point_in_boxes(x, y, comp_boxes, pad=4.0)
            or _point_in_boxes(x, y, mag_boxes, pad=mag_pad)
            or (bool(gnd_boxes) and _point_near_gnd_box(x, y, gnd_boxes, margin_frac=0.30))
            or _near_ic_perimeter_or_badge(x, y, ic_boxes, ic_badges, symbol_px=sym_px)
        )

    circled_cands = _detect_circled_number_posts(
        gray,
        bin_u8,
        wire_bin,
        sw,
        clean_ocr_tokens,
        comp_boxes,
        mag_boxes,
        ic_boxes,
        ic_badges,
        gnd_boxes,
        cands,
        symbol_px=sym_px,
        probe_wires_fn=_probe_terminal_wires,
        is_excluded_fn=_is_circled_excluded,
    )
    if circled_cands:
        cands.extend(circled_cands)
    return cands


def _collect_plausible_port_centers(
    cands: Sequence[Dict[str, Any]],
    tracks_list: Sequence[Tuple[str, float, float, float]],
    strip_indices: Set[int],
    edge_margin_x: float,
    edge_margin_y: float,
    w: int,
    h: int,
) -> List[Tuple[float, float]]:
    """Collect geometrically plausible terminal centers eligible for Voronoi OCR label ownership.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `cands`, `tracks_list`, `strip_indices`, edge margins (`edge_margin_x`, `edge_margin_y`), and image size `(w, h)` in `work_px`.
    Outputs: List of `(cx, cy)` centers in `work_px` for border, strip, edge, circled-number, and fused posts.
    """
    centers: List[Tuple[float, float]] = []
    for idx, c in enumerate(cands):
        cx_i, cy_i, r_i = float(c["cx"]), float(c["cy"]), float(c["r"])
        d_b_i, _ = _dist_to_border_tracks(cx_i, cy_i, tracks_list)
        if (
            d_b_i <= max(16.0, r_i * 1.85)
            or idx in strip_indices
            or bool(c.get("circled_num"))
            or str(c.get("source") or "") == "fused"
            or cx_i <= edge_margin_x
            or cx_i >= w - edge_margin_x
            or cy_i <= edge_margin_y
            or cy_i >= h - edge_margin_y
        ):
            centers.append((cx_i, cy_i))
    return centers


def _resolve_port_edge_and_wire_dir(
    cx: float,
    cy: float,
    w: int,
    h: int,
    wire_dirs: Sequence[str],
    *,
    on_border: bool,
    border_o: Optional[str],
    is_strip: bool,
    near_l: bool,
    near_r: bool,
    near_t: bool,
    near_b: bool,
) -> Tuple[List[str], str, str]:
    """Determine electrical wire directions, board edge side, and primary wire direction for a port candidate.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Candidate `(cx, cy)`, image size `(w, h)` (`work_px`), `wire_dirs`, border/strip flags, `border_o`, and edge proximity flags.
    Outputs: `(elec_dirs, edge_side, wire_dir)` tuple with `edge_side` in `('L', 'R', 'T', 'B', 'BOARD')`.
    """
    if on_border and border_o == "H":
        elec_dirs = [d for d in wire_dirs if d in ("T", "B")] or list(wire_dirs)
    elif on_border and border_o == "V":
        elec_dirs = [d for d in wire_dirs if d in ("L", "R")] or list(wire_dirs)
    else:
        elec_dirs = list(wire_dirs)

    if is_strip and len(wire_dirs) == 1:
        edge_side = {"R": "L", "L": "R", "B": "T", "T": "B"}[wire_dirs[0]]
        return elec_dirs, edge_side, wire_dirs[0]
    if on_border:
        if border_o == "V" and near_l:
            edge_side = "L"
        elif border_o == "V" and near_r:
            edge_side = "R"
        elif border_o == "H" and near_t:
            edge_side = "T"
        elif border_o == "H" and near_b:
            edge_side = "B"
        else:
            edge_side = "BOARD"
        return elec_dirs, edge_side, elec_dirs[0]
    if near_l or near_r or near_t or near_b:
        edge_side = min((("L", cx), ("R", w - cx), ("T", cy), ("B", h - cy)), key=lambda t: t[1])[0]
        return elec_dirs, edge_side, elec_dirs[0]
    return elec_dirs, "BOARD", elec_dirs[0]


def _classify_port_candidate_geometry(
    idx: int,
    c: Dict[str, Any],
    bin_u8: np.ndarray,
    sw: float,
    tracks_list: Sequence[Tuple[str, float, float, float]],
    strip_indices: Set[int],
    edge_margin_x: float,
    edge_margin_y: float,
    min_col_r: float,
    min_r_interior: float,
    min_r_edge: float,
    w: int,
    h: int,
) -> Optional[Dict[str, Any]]:
    """Validate candidate radius and ring plausibility and classify its border, strip, or interior geometry.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Index `idx`, candidate dict `c`, `bin_u8`, `sw`, `tracks_list`, `strip_indices`, margins, radius thresholds, and `(w, h)` in `work_px`.
    Outputs: Geometry metadata dict (`on_border`, `is_strip`, `elec_dirs`, `edge_side`, `wire_dir`, etc.), or `None` if rejected.
    """
    cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
    wires = c["wires"]
    wire_dirs = [w_item[0] for w_item in wires]
    cand_source = str(c.get("source") or "deterministic")
    is_circled_num = bool(c.get("circled_num"))
    is_fused_post = cand_source == "fused" and float(c.get("geom_score", 0.0)) >= 0.55

    d_border, border_o = _dist_to_border_tracks(cx, cy, tracks_list)
    on_border = d_border <= max(16.0, r * 1.85)
    is_strip = idx in strip_indices
    near_l, near_r = cx <= edge_margin_x, cx >= w - edge_margin_x
    near_t, near_b = cy <= edge_margin_y, cy >= h - edge_margin_y
    near_edge = near_l or near_r or near_t or near_b
    edge_frac = min(
        cx / max(1.0, float(w)),
        (w - cx) / max(1.0, float(w)),
        cy / max(1.0, float(h)),
        (h - cy) / max(1.0, float(h)),
    )
    is_interior = (edge_frac > 0.12) and (not on_border)

    eff_min_r_int = min_col_r if (is_strip or (len(wires) == 1 and r >= 7.0)) else min_r_interior
    if is_interior and r < eff_min_r_int:
        return None
    if (not on_border) and (not is_strip) and (not is_circled_num) and not (len(wires) == 1 and r >= 7.0):
        if r < min_r_edge:
            return None

    elec_dirs, edge_side, wire_dir = _resolve_port_edge_and_wire_dir(
        cx, cy, w, h, wire_dirs,
        on_border=on_border, border_o=border_o, is_strip=is_strip,
        near_l=near_l, near_r=near_r, near_t=near_t, near_b=near_b,
    )

    standalone_interior = is_interior and (not is_strip) and (not is_circled_num)
    if standalone_interior and not is_fused_post:
        is_small_1w_tp = len(wires) == 1 and r >= 7.0
        if (r < 10.0 and not is_small_1w_tp) or len(wires) > 2:
            return None
        ok_ir, rcov_ir, ifill_ir = _verify_hollow_ring(bin_u8, cx, cy, r, sw)
        if not (ok_ir and rcov_ir >= 0.82 and ifill_ir <= 0.14):
            return None

    if not (on_border or is_strip or near_edge or is_circled_num or is_fused_post or (standalone_interior and len(wires) == 1)):
        return None

    return {
        "on_border": on_border,
        "is_strip": is_strip,
        "near_edge": near_edge,
        "is_circled_num": is_circled_num,
        "is_fused_post": is_fused_post,
        "standalone_interior": standalone_interior,
        "elec_dirs": elec_dirs,
        "edge_side": edge_side,
        "wire_dir": wire_dir,
    }


def _is_valid_standalone_interior_label(
    lname: Optional[str], pnum: Optional[str], r: float
) -> bool:
    """Check whether an unfused standalone interior port resolved to a strong non-ambiguous label.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Normalized `lname`, optional `pnum`, and terminal radius `r` in `work_px`.
    Outputs: `True` if the label is strong enough for an unfused interior post, else `False`.
    """
    if lname is None:
        return False
    is_bare_1digit = pnum is not None and len(pnum) == 1 and lname == f"PIN_{pnum}"
    is_bare_1letter = len(lname) == 1 and r < 12.0
    if is_bare_1digit or is_bare_1letter:
        return False
    if r < 10.0 and (
        lname not in _CORE_IO_TAGS
        and not _POWER_RAIL_RE.fullmatch(lname)
        and not _TERMINAL_ID_RE.fullmatch(lname)
    ):
        return False
    return True


def _emit_external_port_from_candidate(
    c: Dict[str, Any],
    meta: Dict[str, Any],
    plausible_centers: Sequence[Tuple[float, float]],
    clean_ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_tok_idxs: Set[int],
    claimed_tok_pts: List[Tuple[float, float]],
    gray: np.ndarray,
    bin_u8: np.ndarray,
    dotted_mask: np.ndarray,
    sw: float,
    *,
    has_vision: bool,
    enable_local_ocr: bool,
    ocr_budget: List[int],
    sym_px: float,
    unlabeled_counter: List[int],
) -> Optional[ExternalPort]:
    """Label a geometrically verified port candidate via Voronoi/local OCR and emit an `ExternalPort`.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: Candidate `c`, geometry `meta`, `plausible_centers`, `clean_ocr_tokens`, mutable claim/budget/counter state, `gray`/`bin_u8`/`dotted_mask`, `sw`, `has_vision`, `enable_local_ocr`, and `sym_px` (`work_px`).
    Outputs: Constructed `ExternalPort`, or `None` if filtered; mutates `claimed_tok_idxs`, `claimed_tok_pts`, `ocr_budget`, and `unlabeled_counter`.
    """
    cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
    wires = c["wires"]
    cand_source = str(c.get("source") or "deterministic")
    on_border, is_strip, near_edge = bool(meta["on_border"]), bool(meta["is_strip"]), bool(meta["near_edge"])
    is_circled_num, is_fused_post = bool(meta["is_circled_num"]), bool(meta["is_fused_post"])

    pnum, lname, raw_t, ocr_sc = _match_label_for_terminal(
        cx, cy, r, meta["elec_dirs"], plausible_centers, clean_ocr_tokens, claimed_tok_idxs,
        gray, bin_u8, dotted_mask, sw,
        is_strip_terminal=is_strip, enable_local_ocr=enable_local_ocr,
        ocr_budget=ocr_budget, claimed_tok_pts=claimed_tok_pts, symbol_px=sym_px,
    )
    if is_circled_num and lname is None:
        cnum = str(c["circled_num"]).strip().upper()
        if cnum.isdigit():
            pnum, lname, raw_t, ocr_sc = cnum, f"PIN_{cnum}", cnum, 0.88
        else:
            pnum, lname, raw_t, ocr_sc = cnum, cnum, cnum, 0.88

    if has_vision and cand_source == "deterministic" and not on_border and not is_circled_num:
        if not (lname and (lname.upper() == "TP" or lname.upper().startswith("TP_"))):
            return None
    if bool(meta["standalone_interior"]) and not is_fused_post and not _is_valid_standalone_interior_label(lname, pnum, r):
        return None

    is_vision_confirmed = (
        cand_source in ("vision", "fused")
        and float(c.get("geom_score", 0.0)) >= 0.55
        and (on_border or near_edge or is_strip or is_fused_post)
    )
    if lname is None:
        if not (on_border or is_strip or is_vision_confirmed):
            return None
        lname = f"EXT_{unlabeled_counter[0]}"
        unlabeled_counter[0] += 1
        conf = round(min(0.82, 0.50 + 0.30 * float(c["geom_score"])), 3)
    else:
        conf = round(min(0.98, 0.55 + 0.25 * float(c["geom_score"]) + 0.20 * ocr_sc), 3)

    vpin = c.get("vision_pin")
    if vpin is not None and len(wires) != 1:
        ax, ay = float(vpin[0]), float(vpin[1])
    elif len(wires) == 1:
        ax, ay = float(wires[0][1]), float(wires[0][2])
    else:
        ax, ay = cx, cy

    return ExternalPort(
        x=round(ax, 1), y=round(ay, 1), pin_number=pnum, label_name=lname,
        edge_side=str(meta["edge_side"]), wire_dir=str(meta["wire_dir"]),
        confidence=conf, kind=str(c["kind"]), raw_text=raw_t,
        center_x=round(cx, 1), center_y=round(cy, 1), radius=round(r, 1), source=cand_source,
    )


def _dedup_and_disambiguate_ports(ports: List[ExternalPort], sym_px: float) -> List[ExternalPort]:
    """Spatially deduplicate emitted ports and assign unique SPICE suffixes to non-global duplicates.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `ports` list of `ExternalPort`s and `sym_px` nominal symbol span in `work_px`.
    Outputs: Reading-order deduplicated list of `ExternalPort`s; sets `base_label` and disambiguated `label_name` in place.
    """
    ports.sort(key=lambda p: (int(p.y // 32), int(p.x)))
    dedup_r = max(16.0, 0.30 * sym_px)
    if len(ports) >= 2:
        dedup_ports: List[ExternalPort] = []
        for p in sorted(ports, key=lambda ep: (1 if ep.kind == "terminal_post" else 0, ep.confidence), reverse=True):
            if any(math.hypot(p.center_x - q.center_x, p.center_y - q.center_y) <= dedup_r for q in dedup_ports):
                continue
            dedup_ports.append(p)
        ports = sorted(dedup_ports, key=lambda p: (int(p.y // 32), int(p.x)))

    counts: Dict[str, int] = defaultdict(int)
    for p in ports:
        p.base_label = p.label_name
        if not _is_global_port_name(p.label_name):
            counts[p.label_name.upper()] += 1
    seen_idx: Dict[str, int] = defaultdict(int)
    for p in ports:
        key = p.label_name.upper()
        if not _is_global_port_name(p.label_name) and counts[key] > 1:
            seen_idx[key] += 1
            p.label_name = f"{p.label_name}_{seen_idx[key]}"
    return ports


# ---------------------------------------------------------------------------
# Public Top-Level API
# ---------------------------------------------------------------------------


def detect_external_edge_ports(
    gray: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    vg: Optional[VectorGraph] = None,
    dotted_mask: Optional[np.ndarray] = None,
    border_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    traced_segments: Optional[Sequence[Any]] = None,
    vision_ext_ports: Optional[Sequence[Any]] = None,
    vision_switch_pins: Optional[Sequence[Any]] = None,
    neural_probs_u8: Optional[np.ndarray] = None,
    enable_local_ocr: bool = True,
    max_local_ocr_crops: int = 32,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> List[ExternalPort]:
    """Detect external edge-pin and board-terminal posts, OCR their labels, and emit `ExternalPort` specs.

    Stage: Stage 3 (Ports — NN External Port Detection & Fusion).
    Inputs: `gray` and `binary` images (`work_px`), `elements`, `ocr_tokens`, optional `vg`, `dotted_mask`, `border_tracks`, `vision_ext_ports`, and local OCR settings.
    Outputs: Spatially deduplicated, SPICE-disambiguated list of `ExternalPort` objects in `work_px`.
    """
    _ = (traced_segments, seam_edges)
    if binary is None or binary.size == 0 or gray is None or gray.size == 0:
        return []

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if not np.any(bin_u8):
        return []

    sw = float(getattr(vg, "avg_stroke_width", 0.0) or 0.0) if vg is not None else 0.0
    if sw <= 0.0:
        sw = _geom_stroke_width(bin_u8, percentile=65, offset=-0.6, lo=1.0, hi=6.0, default=1.8, mask_size=5)

    dotted_mask, tracks_list = _resolve_outline_tracks(gray, bin_u8, sw, vg, dotted_mask, border_tracks)
    wire_bin = bin_u8.copy()
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        wire_bin[dotted_mask > 0] = 0

    sym_px = _resolve_symbol_px(elements)
    comp_boxes, mag_boxes, ic_boxes, ic_badges = _element_exclusion_boxes(elements, symbol_px=sym_px)
    gnd_boxes = _gnd_exclusion_boxes(elements)
    clean_ocr_tokens = _filter_clean_port_ocr_tokens(ocr_tokens, gnd_boxes)
    has_vision = bool(vision_ext_ports)

    cands = _collect_legacy_port_candidates(
        gray, bin_u8, wire_bin, sw, clean_ocr_tokens, comp_boxes, mag_boxes, ic_boxes, ic_badges, gnd_boxes,
        sym_px=sym_px, has_vision=has_vision,
    )
    if has_vision:
        _fuse_nn_ext_ports(
            cands, vision_ext_ports or (), gray, bin_u8, wire_bin, sw, tracks_list, clean_ocr_tokens,
            comp_boxes, mag_boxes, ic_boxes, ic_badges, gnd_boxes, sym_px=sym_px,
        )
        cands = _prune_unconfirmed_legacy_in_nn_mode(cands, bin_u8, sw, tracks_list, clean_ocr_tokens, sym_px=sym_px)

    edge_margin_x, edge_margin_y = max(56.0, w * 0.14), max(56.0, h * 0.14)
    min_col_r = max(6.5, min(8.5, 0.14 * sym_px))
    strip_indices = _find_single_wire_strip_indices(cands, min_col_r=min_col_r)
    plausible_centers = _collect_plausible_port_centers(
        cands, tracks_list, strip_indices, edge_margin_x, edge_margin_y, w, h
    )

    ocr_budget = [max(0, int(max_local_ocr_crops))]
    claimed_tok_idxs: Set[int] = set()
    claimed_tok_pts: List[Tuple[float, float]] = []
    unlabeled_counter = [1]
    min_r_interior, min_r_edge = _spx("ports_min_r_interior"), _spx("ports_min_r_edge")

    ports: List[ExternalPort] = []
    for idx, c in sorted(enumerate(cands), key=lambda it: (int(it[1]["cy"] // 32), int(it[1]["cx"]))):
        meta = _classify_port_candidate_geometry(
            idx, c, bin_u8, sw, tracks_list, strip_indices, edge_margin_x, edge_margin_y,
            min_col_r, min_r_interior, min_r_edge, w, h,
        )
        if meta is None:
            continue
        ep = _emit_external_port_from_candidate(
            c, meta, plausible_centers, clean_ocr_tokens, claimed_tok_idxs, claimed_tok_pts,
            gray, bin_u8, dotted_mask, sw,
            has_vision=has_vision, enable_local_ocr=enable_local_ocr,
            ocr_budget=ocr_budget, sym_px=sym_px, unlabeled_counter=unlabeled_counter,
        )
        if ep is not None:
            ports.append(ep)

    board_ports = _dedup_and_disambiguate_ports(ports, sym_px)
    rotary_sw_ports, rotary_ring_circles = extract_circled_rotary_switch_pins(
        gray,
        bin_u8,
        wire_bin,
        sw,
        clean_ocr_tokens,
        comp_boxes,
        mag_boxes,
        ic_boxes,
        ic_badges,
        gnd_boxes,
        sym_px=sym_px,
        neural_probs_u8=neural_probs_u8,
        external_port_cls=ExternalPort,
        fit_circled_fn=_fit_circled_number_radius,
        verify_circled_ring_fn=_verify_circled_number_ring,
        probe_wires_fn=_probe_terminal_wires,
        point_in_boxes_fn=_point_in_boxes,
        point_near_gnd_fn=_point_near_gnd_box,
        near_ic_fn=_near_ic_perimeter_or_badge,
    )
    if rotary_ring_circles:
        # Remove any legacy/board port sitting on a detected rotary switch ring (including unwired spare lugs!)
        board_ports = [
            p
            for p in board_ports
            if not any(
                math.hypot(float(p.center_x or p.x) - rx, float(p.center_y or p.y) - ry) <= max(18.0, rr * 1.35)
                for rx, ry, rr in rotary_ring_circles
            )
        ]

    sw_ports: List[ExternalPort] = list(rotary_sw_ports)
    if vision_switch_pins:
        nn_sw_ports, replaced_board_idxs = extract_nn_switch_pins(
            vision_switch_pins,
            gray,
            bin_u8,
            wire_bin,
            sw,
            comp_boxes,
            mag_boxes,
            ic_boxes,
            ic_badges,
            gnd_boxes,
            board_ports,
            sym_px=sym_px,
            tracks_list=tracks_list,
            neural_probs_u8=neural_probs_u8,
            external_port_cls=ExternalPort,
            is_solid_dot_fn=_is_solid_dot_not_hollow_post,
            point_in_boxes_fn=_point_in_boxes,
            point_near_gnd_fn=_point_near_gnd_box,
            near_ic_fn=_near_ic_perimeter_or_badge,
            probe_wires_fn=_probe_terminal_wires,
            dist_to_border_fn=_dist_to_border_tracks,
        )
        if replaced_board_idxs:
            board_ports = [p for i, p in enumerate(board_ports) if i not in replaced_board_idxs]
        # Avoid duplicating pins already emitted by rotary_wf
        for sp in nn_sw_ports:
            if any(
                math.hypot(
                    float(sp.center_x or sp.x) - float(rp.center_x or rp.x),
                    float(sp.center_y or sp.y) - float(rp.center_y or rp.y),
                )
                <= max(18.0, 0.35 * sym_px)
                for rp in rotary_sw_ports
            ):
                continue
            sw_ports.append(sp)

    if sw_ports:
        label_switch_pin_clusters(
            sw_ports,
            clean_ocr_tokens,
            sym_px=sym_px,
            existing_labels={p.label_name for p in board_ports},
        )
        board_ports.extend(sw_ports)
        board_ports.sort(key=lambda p: (int(p.y // 32), int(p.x)))
    return board_ports
