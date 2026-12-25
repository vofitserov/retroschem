"""NN-primary switch and socket terminal-pin extraction, wire-field gating, and cluster labeling.

Stage: Stage 3 & Stage 7 (Ports — Switch/Socket Terminal Pins).
Converts YOLOv11n-Pose class-26 (`switch_pin`) detections with `("pin", "exit")` keypoints
into wired-only `ExternalPort` (`kind="switch_pin"`) records and assigns unique,
switch-scoped LTspice/SPICE-safe labels (e.g., `S3_1..S3_5`, `S1_4_5F_2`, `DIN_1..DIN_5`,
`S902_1..S902_2`, `J901_3`, `JK701_L`).
"""

from __future__ import annotations

from collections import deque
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.recognition.core.vector_graph import AnnotatedTextToken

_DIR_TO_VEC: Dict[str, Tuple[float, float]] = {
    "L": (-1.0, 0.0),
    "R": (1.0, 0.0),
    "T": (0.0, -1.0),
    "B": (0.0, 1.0),
}

_SWITCH_REFDES_RE = re.compile(
    r"^(?:S\d+[A-Za-z0-9_/\-,]*|SW\d+[A-Za-z0-9_/\-,]*|J\d+[A-Za-z0-9_/\-]*|"
    r"JK\d+[A-Za-z0-9_/\-]*|PJ\d+[A-Za-z0-9_/\-]*|DIN\d*|CN\d+[A-Za-z0-9_/\-]*|"
    r"CON\d+[A-Za-z0-9_/\-]*|PHONO\d*|PHONES\d*|SP[\s\-]?SW\d*)$",
    re.IGNORECASE,
)

_PIN_NUM_TAG_RE = re.compile(r"^(?:[1-9]|1[0-9]|2[0-4]|[a-dA-D]|[LRlr])$")


def _vec_to_cardinal(dx: float, dy: float) -> str:
    """Snap a 2D direction vector `(dx, dy)` to its dominant cardinal direction (`L`/`R`/`T`/`B`).

    Stage: Stage 3 (Ports — Switch/Socket Terminal Pins).
    Inputs: Vector components `dx`, `dy` in `work_px`.
    Outputs: Cardinal direction string `'L'`, `'R'`, `'T'`, or `'B'`.
    """
    if abs(dx) >= abs(dy):
        return "R" if dx >= 0.0 else "L"
    return "B" if dy >= 0.0 else "T"


def _snap_local_hollow_circle(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    px: float,
    py: float,
    est_r: float,
) -> Optional[Tuple[float, float, float]]:
    """Snap a predicted switch-pin center onto a crisp nearby hollow contact circle if present.

    Stage: Stage 3 (Ports — Switch/Socket Terminal Pins).
    Inputs: `gray` and `bin_u8` images, predicted `(px, py)`, and estimated radius `est_r` in `work_px`.
    Outputs: `(cx, cy, radius)` tuple in `work_px` if a crisp circular hole with dark rim is found, else `None`.
    """
    h, w = bin_u8.shape[:2]
    search_r = max(24, min(60, int(round(est_r * 2.2))))
    x0, y0 = max(0, int(px) - search_r), max(0, int(py) - search_r)
    x1, y1 = min(w, int(px) + search_r), min(h, int(py) + search_r)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    white = (bin_u8[y0:y1, x0:x1] == 0).astype(np.uint8) * 255
    n, _, stats, cents = cv2.connectedComponentsWithStats(white, connectivity=4)
    best: Optional[Tuple[float, float, float, float]] = None
    for i in range(1, n):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bw < 6 or bh < 6 or bw > 96 or bh > 96:
            continue
        if not (0.68 <= bw / float(max(1, bh)) <= 1.48):
            continue
        r_est = 0.25 * (bw + bh)
        if not (0.48 <= area / max(1.0, math.pi * r_est * r_est) <= 1.15):
            continue
        cx = x0 + float(cents[i][0])
        cy = y0 + float(cents[i][1])
        dist = math.hypot(cx - px, cy - py)
        if dist > max(14.0, r_est * 0.85):
            continue
        hits = 0
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            rx = int(round(cx + (r_est + 2.0) * math.cos(ang)))
            ry = int(round(cy + (r_est + 2.0) * math.sin(ang)))
            if 0 <= rx < w and 0 <= ry < h and np.any(
                bin_u8[max(0, ry - 2) : min(h, ry + 3), max(0, rx - 2) : min(w, rx + 3)] > 0
            ):
                hits += 1
        if hits >= 12 and (best is None or dist < best[0]):
            best = (dist, cx, cy, r_est + 2.0)
    return (best[1], best[2], best[3]) if best is not None else None


def _probe_wire_field_direction(
    neural_probs_u8: np.ndarray,
    img_w: int,
    img_h: int,
    px: float,
    py: float,
    rad: float,
    dname: str,
) -> Tuple[float, float]:
    """Measure mean and near-pin `wire_field` wire probability outward along one cardinal direction.

    Stage: Stage 3 (Ports — Switch/Socket Terminal Pins).
    Inputs: `neural_probs_u8` `(6, H_wf, W_wf)` uint8 array, full image dims `(img_w, img_h)`,
        pin center `(px, py)`, radius `rad`, and direction `dname` in `('L', 'R', 'T', 'B')`.
    Outputs: Tuple `(mean_prob, near_prob)` in `[0.0, 255.0]` along `wire_h` (ch 0) or `wire_v` (ch 1).
    """
    _, wfh, wfw = neural_probs_u8.shape
    sx, sy = wfw / float(max(1, img_w)), wfh / float(max(1, img_h))
    dx, dy = _DIR_TO_VEC[dname]
    ch = neural_probs_u8[0] if dx != 0.0 else neural_probs_u8[1]
    start_d = max(8, int(round(rad)) + 2)
    end_d = start_d + max(24, int(round(rad * 1.4)))
    vals: List[float] = []
    for d in range(start_d, end_d + 1, 2):
        xx = int(round((px + dx * d) * sx))
        yy = int(round((py + dy * d) * sy))
        if 0 <= xx < wfw and 0 <= yy < wfh:
            vals.append(
                float(np.max(ch[max(0, yy - 2) : min(wfh, yy + 3), max(0, xx - 2) : min(wfw, xx + 3)]))
            )
    if len(vals) < 3:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.mean(vals[:4]))


def _verify_switch_pin_exit_wire(
    px: float,
    py: float,
    rad: float,
    pred_dir: Optional[str],
    exit_conf: float,
    wire_bin: np.ndarray,
    sw: float,
    neural_probs_u8: Optional[np.ndarray],
    probe_wires_fn: Callable[[np.ndarray, float, float, float, float], List[Tuple[str, float, float, float]]],
) -> Optional[str]:
    """Verify that a real circuit wire exits a candidate `switch_pin` and return its cardinal direction.

    Stage: Stage 3 (Ports — Switch/Socket Terminal Pins).
    Inputs: Pin `(px, py)`, radius `rad`, optional NN-predicted `pred_dir` and `exit_conf`,
        `wire_bin`, stroke width `sw`, optional `neural_probs_u8`, and `probe_wires_fn`.
    Outputs: Verified cardinal direction `'L'`/`'R'`/`'T'`/`'B'`, or `None` if unwired spare lug.
    """
    h, w = wire_bin.shape[:2]
    if neural_probs_u8 is not None and neural_probs_u8.ndim == 3 and neural_probs_u8.shape[0] >= 2:
        if pred_dir in _DIR_TO_VEC:
            m_p, n_p = _probe_wire_field_direction(neural_probs_u8, w, h, px, py, rad, pred_dir)
            if m_p >= 68.0 and n_p >= 42.0:
                return pred_dir
            # If exit keypoint was confident, do not silently jump onto an opposite/internal stroke
            if exit_conf >= 0.55 and m_p < 40.0:
                # Check fallback binary thin-wire strictly along pred_dir (handles ultra-thin short stubs)
                bwires = probe_wires_fn(wire_bin, px, py, rad, sw)
                if any(wd == pred_dir for wd, _, _, _ in bwires):
                    return pred_dir
                return None
        # Fallback: pick strongest verified wire_field direction when exit keypoint was absent/weak
        best_dir: Optional[str] = None
        best_score = 0.0
        for dn in ("L", "R", "T", "B"):
            m_d, n_d = _probe_wire_field_direction(neural_probs_u8, w, h, px, py, rad, dn)
            if m_d >= 100.0 and n_d >= 60.0 and m_d > best_score:
                best_score = m_d
                best_dir = dn
        return best_dir

    bwires = probe_wires_fn(wire_bin, px, py, rad, sw)
    if not bwires:
        return None
    if pred_dir in _DIR_TO_VEC:
        if any(wd == pred_dir for wd, _, _, _ in bwires):
            return pred_dir
    return max(bwires, key=lambda item: item[3])[0]


def _sanitize_switch_prefix(raw: str) -> str:
    """Normalize a switch/socket OCR token into a clean LTspice/SPICE-safe refdes prefix.

    Stage: Stage 7 (Ports — Switch/Socket Cluster Labeling).
    Inputs: Raw OCR text string `raw` (e.g., `"S1-4/5F"`, `"S4 a,b"`, `"SW101-2"`, `"DIN"`).
    Outputs: Normalized uppercase alphanumeric/underscore prefix (e.g., `"S1_4_5F"`, `"S4AB"`, `"SW101_2"`, `"DIN"`).
    """
    s = raw.strip().upper()
    s = re.sub(r"[\s,]+", "", s) if re.match(r"^S\d+\s*[A-D],[A-D]$", s) else s
    s = re.sub(r"[^A-Z0-9]+", "_", s).strip("_")
    return s or "SW"


def extract_nn_switch_pins(
    vision_switch_pins: Sequence[Any],
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    sw: float,
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    existing_ports: Sequence[Any],
    *,
    sym_px: float,
    tracks_list: Sequence[Tuple[str, float, float, float]] = (),
    neural_probs_u8: Optional[np.ndarray],
    external_port_cls: Any,
    is_solid_dot_fn: Callable[[np.ndarray, np.ndarray, float, float, float], bool],
    point_in_boxes_fn: Callable[..., bool],
    point_near_gnd_fn: Callable[..., bool],
    near_ic_fn: Callable[..., bool],
    probe_wires_fn: Callable[[np.ndarray, float, float, float, float], List[Tuple[str, float, float, float]]],
    dist_to_border_fn: Optional[Callable[[float, float, Sequence[Tuple[str, float, float, float]]], Tuple[float, Optional[str]]]] = None,
    min_conf: float = 0.28,
) -> Tuple[List[Any], Set[int]]:
    """Filter, wire-verify, and materialize NN `switch_pin` (class 26) detections into `ExternalPort`s.

    Stage: Stage 3 (Ports — Switch/Socket Terminal Pins).
    Inputs: `vision_switch_pins`, `gray`/`bin_u8`/`wire_bin`, `sw`, exclusion geometries,
        already-accepted `existing_ports` (board-edge `ext_port`s), `sym_px`, `tracks_list`,
        optional Stage-4 `neural_probs_u8`, `external_port_cls` constructor, and geometric guards.
    Outputs: Tuple `(sw_ports, replaced_board_indices)` where `sw_ports` are wired-only
        `ExternalPort` objects with `kind="switch_pin"` and `replaced_board_indices` marks any
        non-border legacy interior ports cleanly upgraded to `switch_pin`.
    """
    if not vision_switch_pins:
        return [], set()
    max_r = max(48.0, 0.75 * sym_px)
    dedup_r = max(16.0, 0.28 * sym_px)
    existing_centers = [
        (float(p.center_x or p.x), float(p.center_y or p.y)) for p in existing_ports
    ]
    accepted: List[Any] = []
    accepted_centers: List[Tuple[float, float]] = []
    replaced_board_indices: Set[int] = set()

    sorted_dets = sorted(
        vision_switch_pins,
        key=lambda d: float(getattr(d, "confidence", 0.0) or 0.0),
        reverse=True,
    )
    for vdet in sorted_dets:
        vconf = float(getattr(vdet, "confidence", 0.0) or 0.0)
        if vconf < min_conf:
            continue
        vbx, vby, vbw, vbh = getattr(vdet, "bbox", (0, 0, 0, 0))
        if vbw <= 2 or vbh <= 2:
            continue
        vcx = float(getattr(vdet, "cx", vbx + 0.5 * vbw))
        vcy = float(getattr(vdet, "cy", vby + 0.5 * vbh))
        est_r = max(6.0, min(max_r, 0.5 * max(float(vbw), float(vbh)) - 4.0))

        px, py = vcx, vcy
        pred_dir: Optional[str] = None
        exit_conf = 0.0
        vkpts = getattr(vdet, "keypoints", None) or []
        kp_pin = next((kp for kp in vkpts if getattr(kp, "name", "") == "pin"), vkpts[0] if vkpts else None)
        kp_exit = next((kp for kp in vkpts if getattr(kp, "name", "") == "exit"), vkpts[1] if len(vkpts) > 1 else None)
        if kp_pin is not None and float(getattr(kp_pin, "conf", 0.0) or 0.0) >= 0.25:
            kx, ky = float(kp_pin.x), float(kp_pin.y)
            if math.hypot(kx - vcx, ky - vcy) <= max(16.0, est_r * 1.4):
                px, py = kx, ky
        if kp_exit is not None:
            exit_conf = float(getattr(kp_exit, "conf", 0.0) or 0.0)
            if exit_conf >= 0.20:
                dx_e, dy_e = float(kp_exit.x) - px, float(kp_exit.y) - py
                if math.hypot(dx_e, dy_e) >= 2.0:
                    pred_dir = _vec_to_cardinal(dx_e, dy_e)

        # Snap to exact local hollow circle when present so Stage-5 exclusion disk covers the exact rim
        snapped = _snap_local_hollow_circle(gray, bin_u8, px, py, est_r)
        if snapped is not None:
            px, py, rad = snapped
        else:
            rad = est_r

        # Guard 1: never collide with detected components, magnets, grounds, or IC badges
        if (
            point_in_boxes_fn(px, py, comp_boxes, pad=4.0)
            or point_in_boxes_fn(px, py, mag_boxes, pad=max(12.0, rad * 1.2))
            or (gnd_boxes and point_near_gnd_fn(px, py, gnd_boxes, margin_frac=0.30))
            or near_ic_fn(px, py, ic_boxes, ic_badges, symbol_px=sym_px)
        ):
            continue

        # Guard 2: reject solid black wire junction dots
        if is_solid_dot_fn(gray, bin_u8, px, py, rad):
            continue

        # Guard 3: protect dashed-border board ports, while upgrading non-border legacy interior
        # candidates (e.g. circled rotary/DIN digits or slide strips) to `switch_pin` for A1 isolation!
        colliding_board = [
            bi for bi, (ex, ey) in enumerate(existing_centers)
            if bi not in replaced_board_indices and math.hypot(px - ex, py - ey) <= dedup_r
        ]
        keep_board = False
        for bi in colliding_board:
            bp = existing_ports[bi]
            b_rad = max(8.0, float(bp.radius or 10.0))
            b_cx, b_cy = existing_centers[bi]
            on_dashed_border = False
            if dist_to_border_fn is not None and tracks_list:
                d_b, _ = dist_to_border_fn(b_cx, b_cy, tracks_list)
                on_dashed_border = d_b <= max(18.0, b_rad * 1.9)
            if on_dashed_border:
                keep_board = True
                break
            # Protect explicit non-switch board/test-point labels (e.g. 'TP', '+B', 'OUT', 'IN')
            bp_lbl = str(bp.label_name or "").strip().upper()
            if (
                bp_lbl
                and not _SWITCH_REFDES_RE.match(bp_lbl)
                and not re.match(r"^(?:PIN_\d+|EXT_?\d*|\d+[A-Z]?)$", bp_lbl)
            ):
                keep_board = True
                break
            # Protect confident NN board-edge `ext_port` (class 23) detections from being hijacked into `SW1_1`
            if str(bp.source or "") in ("vision", "fused") and (
                float(bp.confidence or 0.0) >= 0.45 or float(bp.confidence or 0.0) > vconf + 0.05
            ):
                keep_board = True
                break
            if vconf < 0.35:
                keep_board = True
                break
        if keep_board:
            continue
        if any(math.hypot(px - ax, py - ay) <= dedup_r for ax, ay in accepted_centers):
            continue

        # Guard 4 (A2: wired pins only): verify an actual circuit wire exits along exit_dir
        wire_dir = _verify_switch_pin_exit_wire(
            px, py, rad, pred_dir, exit_conf, wire_bin, sw, neural_probs_u8, probe_wires_fn
        )
        if wire_dir is None:
            continue

        replaced_board_indices.update(colliding_board)
        accepted_centers.append((px, py))
        accepted.append(
            external_port_cls(
                x=round(px, 1),
                y=round(py, 1),
                pin_number=None,
                label_name="SW_PIN",
                edge_side="SWITCH",
                wire_dir=wire_dir,
                confidence=round(min(0.98, max(0.55, vconf)), 3),
                kind="switch_pin",
                raw_text="",
                center_x=round(px, 1),
                center_y=round(py, 1),
                radius=round(rad, 1),
                source="vision",
                base_label="",
            )
        )
    return accepted, replaced_board_indices


def _find_cluster_switch_refdes(
    cluster_ports: Sequence[Any],
    ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_ref_idxs: Set[int],
    sym_px: float,
) -> Optional[Tuple[int, str, str]]:
    """Find the closest unassigned switch/socket OCR refdes token for a cluster of switch pins.

    Stage: Stage 7 (Ports — Switch/Socket Cluster Labeling).
    Inputs: `cluster_ports` sequence, `ocr_tokens`, `claimed_ref_idxs` set, and `sym_px` in `work_px`.
    Outputs: `(token_index, normalized_prefix, raw_text)` or `None` if no matching OCR refdes is nearby.
    """
    x0 = min(float(p.center_x or p.x) for p in cluster_ports)
    y0 = min(float(p.center_y or p.y) for p in cluster_ports)
    x1 = max(float(p.center_x or p.x) for p in cluster_ports)
    y1 = max(float(p.center_y or p.y) for p in cluster_ports)
    max_dist = max(130.0, 2.6 * sym_px)

    best: Optional[Tuple[float, int, str, str]] = None
    for idx, tok in enumerate(ocr_tokens):
        if idx in claimed_ref_idxs or tok.assigned_element_id is not None:
            continue
        txt = (tok.text or "").strip()
        if not txt or not _SWITCH_REFDES_RE.match(txt):
            continue
        tx, ty = float(tok.cx), float(tok.cy)
        dx = max(0.0, x0 - tx, tx - x1)
        dy = max(0.0, y0 - ty, ty - y1)
        dist = math.hypot(dx, dy)
        if dist <= max_dist and (best is None or dist < best[0]):
            best = (dist, idx, _sanitize_switch_prefix(txt), txt)
    if best is None:
        return None
    return (best[1], best[2], best[3])


def label_switch_pin_clusters(
    switch_ports: Sequence[Any],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    sym_px: float,
    existing_labels: Optional[Set[str]] = None,
) -> None:
    """Cluster nearby `switch_pin` ports and assign unique, switch-scoped labels (e.g., `S3_1`, `DIN_3`).

    Stage: Stage 3 & Stage 7 (Ports — Switch/Socket Cluster Labeling).
    Inputs: Mutable `switch_ports` sequence (`ExternalPort`s with `kind="switch_pin"`),
        `ocr_tokens`, `sym_px` in `work_px`, and optional `existing_labels` uppercase set.
    Outputs: `None`; mutates `label_name`, `base_label`, `pin_number`, and `raw_text` in place
        guaranteeing globally unique, non-colliding LTspice/SPICE flag names across all switches.
    """
    n = len(switch_ports)
    if n == 0:
        return

    link_r = max(150.0, 2.8 * sym_px)
    visited = [False] * n
    clusters: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp: List[int] = []
        while q:
            u = q.popleft()
            comp.append(u)
            ux, uy = float(switch_ports[u].center_x or switch_ports[u].x), float(switch_ports[u].center_y or switch_ports[u].y)
            for v in range(n):
                if visited[v]:
                    continue
                vx, vy = float(switch_ports[v].center_x or switch_ports[v].x), float(switch_ports[v].center_y or switch_ports[v].y)
                if math.hypot(ux - vx, uy - vy) <= link_r:
                    visited[v] = True
                    q.append(v)
        clusters.append(comp)

    # Sort clusters in reading order
    clusters.sort(
        key=lambda idxs: (
            int(min(float(switch_ports[i].y) for i in idxs) // 48),
            int(min(float(switch_ports[i].x) for i in idxs)),
        )
    )

    used_names: Set[str] = {s.upper() for s in (existing_labels or ())}
    claimed_ref_idxs: Set[int] = set()
    claimed_pin_idxs: Set[int] = set()
    anon_sw_idx = 1

    for idxs in clusters:
        c_ports = [switch_ports[i] for i in idxs]
        c_ports.sort(key=lambda p: (int(float(p.y) // 24), int(float(p.x))))

        ref_hit = _find_cluster_switch_refdes(c_ports, ocr_tokens, claimed_ref_idxs, sym_px)
        if ref_hit is not None:
            tok_idx, prefix, raw_ref = ref_hit
            claimed_ref_idxs.add(tok_idx)
        else:
            prefix = f"SW{anon_sw_idx}"
            raw_ref = prefix
            anon_sw_idx += 1

        # Match inner circled pin digits or adjacent single-char pin tags (1..24, a..d, L/R)
        pin_tags: List[Optional[str]] = []
        for p in c_ports:
            px, py = float(p.center_x or p.x), float(p.center_y or p.y)
            pr = max(8.0, float(p.radius or 10.0))
            tag_max_d = max(22.0, min(42.0, pr * 1.45))
            best_t: Optional[Tuple[float, int, str]] = None
            for tidx, tok in enumerate(ocr_tokens):
                if tidx in claimed_ref_idxs or tidx in claimed_pin_idxs or tok.assigned_element_id is not None:
                    continue
                tt = (tok.text or "").strip()
                if not tt or not _PIN_NUM_TAG_RE.match(tt):
                    continue
                d_self = math.hypot(float(tok.cx) - px, float(tok.cy) - py)
                if d_self > tag_max_d:
                    continue
                # Voronoi check: token must belong to this pin rather than another pin in the cluster
                if any(
                    q is not p
                    and math.hypot(float(tok.cx) - float(q.center_x or q.x), float(tok.cy) - float(q.center_y or q.y))
                    < d_self - 2.0
                    for q in c_ports
                ):
                    continue
                if best_t is None or d_self < best_t[0]:
                    best_t = (d_self, tidx, tt.upper() if tt.isalpha() else tt)
            if best_t is not None:
                claimed_pin_idxs.add(best_t[1])
                pin_tags.append(best_t[2])
            else:
                pin_tags.append(None)

        seq_num = 1
        for p, tag in zip(c_ports, pin_tags):
            if tag is None:
                while f"{prefix}_{seq_num}".upper() in used_names:
                    seq_num += 1
                cand = f"{prefix}_{seq_num}"
                pin_tag_str = str(seq_num)
                seq_num += 1
            else:
                cand = f"{prefix}_{tag}"
                pin_tag_str = tag
                if cand.upper() in used_names:
                    suf = 2
                    while f"{cand}_{suf}".upper() in used_names:
                        suf += 1
                    cand = f"{cand}_{suf}"
            used_names.add(cand.upper())
            p.label_name = cand
            p.base_label = cand
            p.pin_number = pin_tag_str
            p.raw_text = f"{raw_ref} {pin_tag_str}".strip()


__all__ = [
    "extract_nn_switch_pins",
    "label_switch_pin_clusters",
]
