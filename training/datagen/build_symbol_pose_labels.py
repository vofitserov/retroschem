#!/usr/bin/env python3
"""
Label conversion, keypoint/bbox normalization, YOLO pose formatting, runtime text-erased
rendering, and multi-scale zoom crop helpers for `build_symbol_pose.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
)

# Real switch & socket RefDes filters for extracting wired `switch_pin` (class 26)
# terminals from `tile_labels/labels/*.json` `"other"` entries while excluding
# pilot lamps (`PL`), fuses (`F`/`FU`/`FUSE`), meters (`M`), coils (`L`/`T`), and relays.
_SWITCH_SOCKET_POS_RE = re.compile(
    r"^(S\d|S$|S-|S |SW|J\d|J$|JK|PJ|DIN|CN|CON|OUTLET|JACK|PLUG|REC|PHONO|PHONES|SP[\s-]SW|SELECTOR)",
    re.IGNORECASE,
)
_SWITCH_SOCKET_NEG_RE = re.compile(
    r"^(PL|F\d|F$|FU|FUSE|M\d|M$|L\d|T\d|RY|RL|R\d|C\d|Q\d|D\d|IC|U\d|VR|TP)",
    re.IGNORECASE,
)


def _find_local_hollow_circle(
    gray: np.ndarray, px: float, py: float
) -> Optional[Tuple[float, float, float]]:
    """Snap a candidate switch/socket pin to a nearby hollow circle center & radius."""
    h, w = gray.shape[:2]
    bg = float(np.median(gray))
    thr = min(200, max(100, int(bg - 35)))
    bin_u8 = (gray < thr).astype(np.uint8) * 255
    x0, y0 = max(0, int(px) - 56), max(0, int(py) - 56)
    x1, y1 = min(w, int(px) + 56), min(h, int(py) + 56)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    white = (bin_u8[y0:y1, x0:x1] == 0).astype(np.uint8) * 255
    n, _, stats, cents = cv2.connectedComponentsWithStats(white, connectivity=4)
    best: Optional[Tuple[float, float, float, float]] = None
    for i in range(1, n):
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if bw < 6 or bh < 6 or bw > 95 or bh > 95:
            continue
        if not (0.65 <= bw / float(max(1, bh)) <= 1.55):
            continue
        r_est = 0.25 * (bw + bh)
        if not (0.45 <= area / max(1.0, math.pi * r_est * r_est) <= 1.15):
            continue
        cx = x0 + float(cents[i][0])
        cy = y0 + float(cents[i][1])
        dist = math.hypot(cx - px, cy - py)
        if dist > max(18.0, r_est * 0.9):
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


def _extract_switch_pins_from_other(
    comp: Dict[str, Any],
    W: int,
    H: int,
    gray: Optional[np.ndarray],
    wire_field: Optional[np.ndarray],
    objs: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    """Convert wired switch/socket pins on an `'other'` GT annotation into `switch_pin` (class 26) objects."""
    if gray is None or wire_field is None:
        return
    rd = str(comp.get("refdes") or "").strip()
    val = str(comp.get("value") or "").strip()
    if "TOP VIEW" in val.upper() or "TOP VIEW" in rd.upper():
        return
    if rd:
        if _SWITCH_SOCKET_NEG_RE.match(rd):
            return
        if not _SWITCH_SOCKET_POS_RE.match(rd):
            return
    pins = comp.get("pins") or []
    if not pins or (not rd and len(pins) < 2):
        return
    bn = comp.get("bbox_norm")
    if not bn or len(bn) != 4:
        return
    bx0, by0, bx1, by1 = float(bn[0]) * W, float(bn[1]) * H, float(bn[2]) * W, float(bn[3]) * H
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

    _, wfh, wfw = wire_field.shape
    sx, sy = wfw / float(W), wfh / float(H)

    for pin in pins:
        px = float(pin.get("x_norm", 0.0)) * W
        py = float(pin.get("y_norm", 0.0)) * H
        if not (2.0 <= px <= W - 2.0 and 2.0 <= py <= H - 2.0):
            continue
        circ = _find_local_hollow_circle(gray, px, py)
        if circ is not None:
            px, py, rad = circ
            found_c = True
        else:
            if not rd:
                continue  # Unnamed `other` requires verified hollow-circle terminal!
            rad = 15.0
            found_c = False

        # Probe wire_field (ch 0=wire_h, ch 1=wire_v) strictly outward from the contact
        start_d = max(10, int(round(rad)) + 2)
        end_d = start_d + max(26, int(round(rad * 1.4)))
        best: Optional[Tuple[float, float, float]] = None
        for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
            vals: List[float] = []
            for d in range(start_d, end_d + 1, 2):
                xx = int(round((px + dx * d) * sx))
                yy = int(round((py + dy * d) * sy))
                if 0 <= xx < wfw and 0 <= yy < wfh:
                    ch = wire_field[0] if dx != 0 else wire_field[1]
                    vals.append(float(np.max(ch[max(0, yy - 2) : min(wfh, yy + 3), max(0, xx - 2) : min(wfw, xx + 3)])))
            if len(vals) < 4:
                continue
            mean_v = float(np.mean(vals))
            near_v = float(np.mean(vals[:4]))
            if mean_v >= 100.0 and near_v >= 60.0:
                out_dot = (px - bcx) * dx + (py - bcy) * dy
                score = mean_v + (40.0 if out_dot > -2.0 else -40.0)
                if best is None or score > best[0]:
                    best = (score, dx, dy)
        if best is None:
            continue
        _, dx, dy = best
        half = max(13.0, min(52.0, rad + 5.0))
        exit_d = max(12.0, min(32.0, rad + 10.0))
        x0 = max(0.0, px - half)
        y0 = max(0.0, py - half)
        x1 = min(float(W), px + half)
        y1 = min(float(H), py + half)
        ex = max(2.0, min(float(W - 2), px + dx * exit_d))
        ey = max(2.0, min(float(H - 2), py + dy * exit_d))
        # Deduplicate against already-emitted switch_pins / ext_ports at this exact coordinate
        if any(
            o["cid"] == SWITCH_PIN_CLASS_ID
            and math.hypot(o["kpts"][0][0] - px, o["kpts"][0][1] - py) < 12.0
            for o in objs
        ):
            continue
        objs.append({
            "cid": SWITCH_PIN_CLASS_ID,
            "xyxy": (x0, y0, x1, y1),
            "kpts": [(px, py, 2), (ex, ey, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(SWITCH_PIN_CLASS_ID)
        meta["switch_pins"].append((x0, y0, x1, y1))


# NOTE: `ind` is intentionally EXCLUDED from padding so tightly spaced adjacent
# 2W/3W/4W transformer windings (gaps down to 3-7px) never bleed into each other!
_PAD_PASSIVE_SEMI_TYPES: Set[str] = {
    "res", "cap", "diode", "zener", "varres", "varcap",
}


# ---------------------------------------------------------------------------
# Basic geometry & YOLO pose formatting helpers
# ---------------------------------------------------------------------------

def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _box_overlap_min_frac(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ab)


def _format_yolo_line(
    cls_id: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    kpts: Sequence[Tuple[float, float, int]] = (),
) -> str:
    wf = float(max(1, img_w))
    hf = float(max(1, img_h))
    nx = _clamp01(cx / wf)
    ny = _clamp01(cy / hf)
    nw = max(1e-4, min(1.0, bw / wf))
    nh = max(1e-4, min(1.0, bh / hf))
    parts = [f"{int(cls_id)}", f"{nx:.6f}", f"{ny:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for i in range(NUM_KEYPOINTS):
        if i < len(kpts):
            kx, ky, kv = kpts[i]
            if kv > 0:
                parts.append(f"{_clamp01(kx / wf):.6f}")
                parts.append(f"{_clamp01(ky / hf):.6f}")
                parts.append(str(int(kv)))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])
    return " ".join(parts)


def _objs_to_yolo_lines(objs: Sequence[Dict[str, Any]], W: int, H: int) -> List[str]:
    lines: List[str] = []
    for o in objs:
        x0, y0, x1, y1 = o["xyxy"]
        x0, y0 = max(0.0, min(float(W - 1), x0)), max(0.0, min(float(H - 1), y0))
        x1, y1 = max(x0 + 1.0, min(float(W), x1)), max(y0 + 1.0, min(float(H), y1))
        bw, bh = x1 - x0, y1 - y0
        if bw < 2.0 or bh < 2.0:
            continue
        lines.append(_format_yolo_line(o["cid"], 0.5 * (x0 + x1), 0.5 * (y0 + y1), bw, bh, W, H, o["kpts"]))
    return lines


def _rot90_point(x: float, y: float, W: int, H: int, k: int) -> Tuple[float, float]:
    """Rotate pixel coordinate (x, y) by k*90 deg clockwise matching cv2.rotate."""
    k = k % 4
    if k == 0:
        return x, y
    if k == 1:  # 90 CW: new_W = H, new_H = W
        return float(H) - y, x
    if k == 2:  # 180
        return float(W) - x, float(H) - y
    # 270 CW (90 CCW): new_W = H, new_H = W
    return y, float(W) - x


def _rotate_image_and_objs(img: np.ndarray, objs: Sequence[Dict[str, Any]], k: int) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    k = k % 4
    if k == 0:
        return img, list(objs)
    H, W = img.shape[:2]
    rot_code = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}[k]
    out_img = cv2.rotate(img, rot_code)
    nH, nW = out_img.shape[:2]
    out_objs: List[Dict[str, Any]] = []
    for o in objs:
        x0, y0, x1, y1 = o["xyxy"]
        corners = [_rot90_point(px, py, W, H, k) for px in (x0, x1) for py in (y0, y1)]
        nx0 = max(0.0, min(p[0] for p in corners))
        ny0 = max(0.0, min(p[1] for p in corners))
        nx1 = min(float(nW), max(p[0] for p in corners))
        ny1 = min(float(nH), max(p[1] for p in corners))
        nkpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in o["kpts"]:
            if kv > 0:
                rkx, rky = _rot90_point(kx, ky, W, H, k)
                nkpts.append((max(0.0, min(float(nW), rkx)), max(0.0, min(float(nH), rky)), kv))
            else:
                nkpts.append((0.0, 0.0, 0))
        out_objs.append({"cid": o["cid"], "xyxy": (nx0, ny0, nx1, ny1), "kpts": nkpts})
    return out_img, out_objs


# ---------------------------------------------------------------------------
# Clean Label Conversion + IC/Badge/Crystal/Coil Pose Labelers
# ---------------------------------------------------------------------------

def _should_keep_partial(comp: Dict[str, Any], W: int, H: int) -> bool:
    if not comp.get("is_partial_on_border"):
        return True
    t = str(comp.get("type") or "")
    b = comp.get("bbox_norm") or [0, 0, 0, 0]
    bw, bh = (b[2] - b[0]) * W, (b[3] - b[1]) * H
    n_pins = len(comp.get("pins") or [])
    if t in ("gnd", "ext_port", "antenna"):
        return n_pins >= 1 and min(bw, bh) >= 10.0
    if t in ("ic", "opamp"):
        return n_pins >= 3 and min(bw, bh) >= 36.0
    if t in ("res", "cap", "polcap", "ind", "diode", "zener", "varcap", "crystal"):
        return n_pins >= 2 and min(bw, bh) >= 12.0
    if t in ("npn", "pnp", "njf", "nmos", "varres"):
        return n_pins >= 2 and min(bw, bh) >= 18.0
    if t == "transformer":
        return n_pins >= 2 and min(bw, bh) >= 24.0
    return False


def _ic_pin_outward_exit(
    comp_type: str,
    px: float,
    py: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    W: int,
    H: int,
    dist_px: float = 14.0,
) -> Tuple[float, float]:
    """Compute clean outward wall-normal exit keypoint for an IC/opamp perimeter pin."""
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    if comp_type == "ic":
        # Snap to nearest rectangular wall normal (L/R/T/B)
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        d_t, d_b = abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            dx, dy = -1.0, 0.0
        elif m == d_r:
            dx, dy = 1.0, 0.0
        elif m == d_t:
            dx, dy = 0.0, -1.0
        else:
            dx, dy = 0.0, 1.0
    else:
        # Triangular opamp: pins near flat vertical base exit horizontally; sloped walls exit radially/vertically
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        if min(d_l, d_r) <= 0.10 * bw and abs(py - 0.5 * (by0 + by1)) <= 0.42 * bh:
            dx, dy = (-1.0, 0.0) if d_l <= d_r else (1.0, 0.0)
        else:
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            vx, vy = px - cx, py - cy
            dn = max(1.0, math.hypot(vx, vy))
            dx, dy = vx / dn, vy / dn
    ex = max(0.0, min(float(W - 1), px + dist_px * dx))
    ey = max(0.0, min(float(H - 1), py + dist_px * dy))
    return ex, ey


def _snap_circled_badge_inward(
    gray: np.ndarray,
    px: float,
    py: float,
    comp_type: str,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> Optional[Tuple[float, float, float]]:
    """
    Detect if a large circled pin badge (e.g. Toshiba SA-725 Q401/Q301/Q103/Q201/Q501) sits
    immediately inward from the outer-rim pin `(px, py)` stored in `tiles_1000_gt`.
    Returns `(circle_cx, circle_cy, radius)` or `None` for ordinary non-circled pins.
    """
    H, W = gray.shape[:2]
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    icx, icy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    if comp_type == "ic":
        d_l, d_r, d_t, d_b = abs(px - bx0), abs(bx1 - px), abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            ix, iy = 1.0, 0.0
        elif m == d_r:
            ix, iy = -1.0, 0.0
        elif m == d_t:
            ix, iy = 0.0, 1.0
        else:
            ix, iy = 0.0, -1.0
    else:
        d_l, d_r = abs(px - bx0), abs(bx1 - px)
        if min(d_l, d_r) <= 0.12 * bw and abs(py - icy) <= 0.42 * bh:
            ix, iy = (1.0, 0.0) if d_l <= d_r else (-1.0, 0.0)
        else:
            ix, iy = 0.0, (1.0 if py < icy else -1.0)

    r_min = max(16, int(round(0.032 * max(bw, bh))))
    r_max = min(64, max(r_min + 8, int(round(0.115 * max(bw, bh)))))
    if r_min >= r_max:
        return None
    r_mid = 0.5 * (r_min + r_max)
    scx = px + ix * r_mid
    scy = py + iy * r_mid
    pad = int(r_max * 1.8 + 16)
    x0 = max(0, int(round(scx - pad)))
    y0 = max(0, int(round(scy - pad)))
    x1 = min(W, int(round(scx + pad)))
    y1 = min(H, int(round(scy + pad)))
    patch = gray[y0:y1, x0:x1]
    if patch.shape[0] < 24 or patch.shape[1] < 24:
        return None

    ink = (patch < 125).astype(np.uint8) * 255
    ink = cv2.GaussianBlur(ink, (3, 3), 0.8)
    circles = cv2.HoughCircles(
        ink,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, r_min),
        param1=120,
        param2=18,
        minRadius=r_min,
        maxRadius=r_max,
    )
    if circles is None:
        return None

    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    best: Optional[Tuple[float, float, float, float]] = None
    for cx_l, cy_l, r_f in circles[0]:
        r = float(r_f)
        cx, cy = x0 + float(cx_l), y0 + float(cy_l)
        d_rim = math.hypot(px - cx, py - cy)
        if not (0.65 * r <= d_rim <= 1.45 * r):
            continue
        if (cx - px) * ix + (cy - py) * iy < 0.45 * r:
            continue
        ring_hits = 0
        for ca, sa in zip(cos_a, sin_a):
            for dr in (-2, -1, 0, 1, 2):
                rx = int(round(cx + (r + dr) * ca))
                ry = int(round(cy + (r + dr) * sa))
                if 0 <= rx < W and 0 <= ry < H and gray[ry, rx] < 135:
                    ring_hits += 1
                    break
        cov = ring_hits / 24.0
        iy0, iy1 = max(0, int(cy - 0.65 * r)), min(H, int(cy + 0.65 * r) + 1)
        ix0, ix1 = max(0, int(cx - 0.65 * r)), min(W, int(cx + 0.65 * r) + 1)
        sub = gray[iy0:iy1, ix0:ix1]
        paper_frac = float((sub > 170).mean()) if sub.size else 0.0
        if cov >= 0.72 and paper_frac >= 0.45:
            score = cov - 0.3 * abs(d_rim - r) / max(1.0, r)
            if best is None or score > best[0]:
                best = (score, cx, cy, r)
    return None if best is None else (best[1], best[2], best[3])


def _inward_unit_vec(comp_type: str, px: float, py: float, bx0: float, by0: float, bx1: float, by1: float) -> Tuple[float, float]:
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    icy = 0.5 * (by0 + by1)
    if comp_type == "ic":
        d_l, d_r, d_t, d_b = abs(px - bx0), abs(bx1 - px), abs(py - by0), abs(by1 - py)
        m = min(d_l, d_r, d_t, d_b)
        if m == d_l:
            return (1.0, 0.0)
        if m == d_r:
            return (-1.0, 0.0)
        if m == d_t:
            return (0.0, 1.0)
        return (0.0, -1.0)
    d_l, d_r = abs(px - bx0), abs(bx1 - px)
    if min(d_l, d_r) <= 0.12 * bw and abs(py - icy) <= 0.42 * bh:
        return (1.0, 0.0) if d_l <= d_r else (-1.0, 0.0)
    return (0.0, 1.0 if py < icy else -1.0)


def _extract_component_keypoints(
    comp: Dict[str, Any],
    comp_type: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    W: int,
    H: int,
) -> Tuple[List[Tuple[float, float, int]], Dict[str, Tuple[float, float]]]:
    """Extract normalized pin pixel coordinates and fixed-length keypoint slots for a GT component."""
    pins_px: Dict[str, Tuple[float, float]] = {}
    for p in comp.get("pins") or []:
        if p.get("x_norm") is None or p.get("y_norm") is None:
            continue
        pname = str(p.get("name") or "")
        pins_px.setdefault(pname, (float(p["x_norm"]) * W, float(p["y_norm"]) * H))

    # Fix dual-gate MOSFET naming (`G1`/`G2` -> `G` for slot 0)
    if comp_type == "nmos" and "G" not in pins_px:
        for cand in ("G1", "g1", "G2", "g"):
            if cand in pins_px:
                pins_px["G"] = pins_px[cand]
                break

    kpts: List[Tuple[float, float, int]] = []
    if comp_type == "ic":
        bw = x1 - x0
        kpts = [
            (x0 + 0.12 * bw, y0, KPT_VIS_VISIBLE),
            (x1 - 0.12 * bw, y0, KPT_VIS_VISIBLE),
            (x1 - 0.12 * bw, y1, KPT_VIS_VISIBLE),
            (x0 + 0.12 * bw, y1, KPT_VIS_VISIBLE),
        ]
    elif comp_type == "opamp":
        roles = {
            str(p.get("role") or p.get("name") or ""): (float(p["x_norm"]) * W, float(p["y_norm"]) * H)
            for p in (comp.get("pins") or [])
            if p.get("x_norm") is not None and p.get("y_norm") is not None
        }
        for nm in CLASS_PIN_NAMES["opamp"]:
            pt = roles.get(nm)
            kpts.append((pt[0], pt[1], KPT_VIS_VISIBLE) if pt is not None else (0.0, 0.0, KPT_VIS_UNUSED))
    elif comp_type == "ext_port":
        # Keep `pin` keypoint at the hollow post CENTER `(cx, cy)` to match `external_ports.py`'s
        # `_is_solid_dot_not_hollow_post(vpx, vpy)` check (placing it on the dark circle rim fails the hollow check!).
        kpts = [(0.5 * (x0 + x1), 0.5 * (y0 + y1), KPT_VIS_VISIBLE)]
    else:
        for nm in CLASS_PIN_NAMES.get(comp_type, ()):
            pt = pins_px.get(nm)
            kpts.append((pt[0], pt[1], KPT_VIS_VISIBLE) if pt is not None else (0.0, 0.0, KPT_VIS_UNUSED))

    while len(kpts) < NUM_KEYPOINTS:
        kpts.append((0.0, 0.0, KPT_VIS_UNUSED))
    return kpts, pins_px


def _pad_component_box_and_kpts(
    comp_type: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kpts: List[Tuple[float, float, int]],
    W: int,
    H: int,
) -> Tuple[float, float, float, float, List[Tuple[float, float, int]]]:
    """Apply crystal/passive bbox padding, crystal lead nudging, and keypoint enclosure."""
    # Pad crystal bboxes outward by ~11% (min 9px) + nudge flush box-wall pins 6px outward along lead axis
    # so `graph_tracer._paint_crystal_body` (which insets 3-pin crystal boxes by 5px) completely erases
    # the outer black crystal outline and NEVER shorts p0/p1/gnd through the rectangle frame!
    if comp_type == "crystal":
        bw_c, bh_c = max(1.0, x1 - x0), max(1.0, y1 - y0)
        cx_c, cy_c = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        pad_x = max(9.0, 0.11 * bw_c)
        pad_y = max(9.0, 0.11 * bh_c)
        new_kpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in kpts:
            if kv > 0:
                dx, dy = kx - cx_c, ky - cy_c
                if abs(dx) >= abs(dy):
                    kx = max(0.0, min(float(W - 1), kx + (6.0 if dx >= 0 else -6.0)))
                else:
                    ky = max(0.0, min(float(H - 1), ky + (6.0 if dy >= 0 else -6.0)))
                new_kpts.append((kx, ky, kv))
            else:
                new_kpts.append((0.0, 0.0, 0))
        kpts = new_kpts
        x0 = max(0.0, x0 - pad_x)
        y0 = max(0.0, y0 - pad_y)
        x1 = min(float(W), x1 + pad_x)
        y1 = min(float(H), y1 + pad_y)

    # Pad tight passive/semiconductor bboxes outward by ~8% per side (min 3.5px, max 9px)
    # while keeping pin keypoints at their EXACT pixels — aligns with runtime OCR proximity
    # thresholds (e.g. D907 02Z15A & C905 on Toshiba PSU) and scale_norm symbol size estimates!
    if comp_type in _PAD_PASSIVE_SEMI_TYPES:
        bw_p, bh_p = max(1.0, x1 - x0), max(1.0, y1 - y0)
        px_pad = max(3.0, min(7.5, 0.065 * bw_p))
        py_pad = max(3.0, min(7.5, 0.065 * bh_p))
        x0 = max(0.0, x0 - px_pad)
        y0 = max(0.0, y0 - py_pad)
        x1 = min(float(W), x1 + px_pad)
        y1 = min(float(H), y1 + py_pad)

    # Ensure bbox encloses visible keypoints cleanly
    for kx, ky, kv in kpts:
        if kv > 0:
            x0, y0 = min(x0, kx), min(y0, ky)
            x1, y1 = max(x1, kx), max(y1, ky)
    return x0, y0, x1, y1, kpts


def _emit_ic_pin_objects(
    comp: Dict[str, Any],
    comp_type: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    W: int,
    H: int,
    gray: Optional[np.ndarray],
    objs: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    """Emit class-24 `ic_pin` objects for an IC or op-amp, snapping circled badges inward when present."""
    raw_pins = [
        (float(p["x_norm"]) * W, float(p["y_norm"]) * H)
        for p in (comp.get("pins") or [])
        if p.get("x_norm") is not None and p.get("y_norm") is not None
    ]
    # Check whether this IC/opamp uses large Toshiba-style circled pin badges
    # where `tiles_1000_gt` placed `(px, py)` on the outer circle rim (wire exit).
    snapped_badges: List[Optional[Tuple[float, float, float]]] = []
    if gray is not None and len(raw_pins) >= 2 and max(x1 - x0, y1 - y0) >= 260.0:
        for px, py in raw_pins:
            snapped_badges.append(_snap_circled_badge_inward(gray, px, py, comp_type, x0, y0, x1, y1))
    found_rs = [sb[2] for sb in snapped_badges if sb is not None]
    is_circled_ic = len(found_rs) >= 2
    r_med = float(np.median(found_rs)) if is_circled_ic else 0.0

    half = max(13.0, min(22.0, 0.055 * max(x1 - x0, y1 - y0)))
    for pidx, (px, py) in enumerate(raw_pins):
        if is_circled_ic:
            sb = snapped_badges[pidx] if pidx < len(snapped_badges) else None
            if sb is not None:
                bcx, bcy, br = sb
            else:
                ix, iy = _inward_unit_vec(comp_type, px, py, x0, y0, x1, y1)
                bcx = max(0.0, min(float(W - 1), px + ix * r_med))
                bcy = max(0.0, min(float(H - 1), py + iy * r_med))
                br = r_med
            # `pin` keypoint at circled badge center, `exit` at outer rim wire exit,
            # bbox enclosing the full circular badge + wire exit (matches `_detect_nn_pin_circular_badge`!)
            rad_pad = max(br * 1.15, br + 6.0)
            pbx0 = max(0.0, min(bcx - rad_pad, px - 4.0))
            pby0 = max(0.0, min(bcy - rad_pad, py - 4.0))
            pbx1 = min(float(W), max(bcx + rad_pad, px + 4.0))
            pby1 = min(float(H), max(bcy + rad_pad, py + 4.0))
            objs.append({
                "cid": IC_PIN_CLASS_ID,
                "xyxy": (pbx0, pby0, pbx1, pby1),
                "kpts": [(bcx, bcy, 2), (px, py, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
            })
        else:
            ex, ey = _ic_pin_outward_exit(comp_type, px, py, x0, y0, x1, y1, W, H, dist_px=14.0)
            pbx0 = max(0.0, min(px, ex) - half)
            pby0 = max(0.0, min(py, ey) - half)
            pbx1 = min(float(W), max(px, ex) + half)
            pby1 = min(float(H), max(py, ey) + half)
            objs.append({
                "cid": IC_PIN_CLASS_ID,
                "xyxy": (pbx0, pby0, pbx1, pby1),
                "kpts": [(px, py, 2), (ex, ey, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
            })
        meta["classes"].add(IC_PIN_CLASS_ID)


def _record_component_meta_and_extras(
    comp: Dict[str, Any],
    comp_type: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kpts: List[Tuple[float, float, int]],
    pins_px: Dict[str, Tuple[float, float]],
    W: int,
    H: int,
    gray: Optional[np.ndarray],
    objs: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    """Update oversampling metadata and emit derived `ic_pin` / `cap_plus` objects for a component."""
    if comp_type == "crystal" and not comp.get("is_partial_on_border"):
        meta["crystals"].append((x0, y0, x1, y1))
    elif comp_type == "ind" and not comp.get("is_partial_on_border"):
        meta["inds"].append((x0, y0, x1, y1))
        n_vis_ind = sum(1 for _, _, kv in kpts[:NUM_KEYPOINTS] if kv > 0)
        if n_vis_ind >= 3:
            meta["ind_tapped"].append((x0, y0, x1, y1))
        if n_vis_ind >= 4:
            meta["ind_4pin"].append((x0, y0, x1, y1))
    elif comp_type in ("npn", "pnp") and not comp.get("is_partial_on_border"):
        meta["bjts"].append((x0, y0, x1, y1))
    elif comp_type == "ext_port":
        meta["ext_ports"].append((x0, y0, x1, y1))
    elif comp_type in ("ic", "opamp"):
        meta["ic_boxes"].append((x0, y0, x1, y1))
        _emit_ic_pin_objects(comp, comp_type, x0, y0, x1, y1, W, H, gray, objs, meta)

    if comp_type in ("diode", "zener") and "anode" in pins_px and "cathode" in pins_px:
        dx = abs(pins_px["cathode"][0] - pins_px["anode"][0])
        dy = abs(pins_px["cathode"][1] - pins_px["anode"][1])
        if dx > 5.0 and dy > 5.0:
            ang = math.degrees(math.atan2(dy, dx))
            if 20.0 <= ang <= 70.0:
                meta["diag_diodes"].append((x0, y0, x1, y1))

    if comp_type == "polcap" and comp.get("plus_mark"):
        pm = comp["plus_mark"]
        px, py = float(pm["x_norm"]) * W, float(pm["y_norm"]) * H
        objs.append({
            "cid": CAP_PLUS_CLASS_ID,
            "xyxy": (px - 8.0, py - 8.0, px + 8.0, py + 8.0),
            "kpts": [(px, py, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(CAP_PLUS_CLASS_ID)


def convert_gt_label_to_objects(
    label: Dict[str, Any],
    *,
    drop_low_conf_bjt: bool = True,
    gray: Optional[np.ndarray] = None,
    wire_field: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Convert one `tiles_1000_gt/labels/*.json` into clean pixel-space 27-class objects."""
    W, H = int(label["image_w"]), int(label["image_h"])
    objs: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "crystals": [],
        "diag_diodes": [],
        "ic_boxes": [],
        "ext_ports": [],
        "switch_pins": [],
        "bjts": [],
        "inds": [],
        "ind_tapped": [],
        "ind_4pin": [],
        "classes": set(),
    }

    comps = label.get("components", [])
    # Lazily run wire_field ONLY when the tile contains a qualifying switch/socket `other` component
    wf_cached = wire_field
    if wf_cached is None and gray is not None:
        has_candidate_other = any(
            str(c.get("type") or "").strip().lower() == "other"
            and (c.get("pins") or [])
            and (
                (not (c.get("refdes") or "").strip() and len(c.get("pins") or []) >= 2)
                or (
                    bool((c.get("refdes") or "").strip())
                    and not _SWITCH_SOCKET_NEG_RE.match(str(c.get("refdes") or "").strip())
                    and bool(_SWITCH_SOCKET_POS_RE.match(str(c.get("refdes") or "").strip()))
                )
            )
            for c in comps
        )
        if has_candidate_other:
            try:
                from backend.vision_model.wire_field_infer import get_wire_field_predictor

                wf_pred = get_wire_field_predictor()
                if wf_pred.is_available:
                    wf_cached = wf_pred.predict_full_image(gray)
            except Exception:
                wf_cached = None

    for c in comps:
        t = str(c.get("type") or "").strip().lower()
        if t == "other":
            _extract_switch_pins_from_other(c, W, H, gray, wf_cached, objs, meta)
            continue
        # Retire class 4 (`transformer`): every coil wire is labeled independently as `ind` (ID 3)
        if t == "transformer" or t not in CLASS_TO_ID:
            continue
        if not _should_keep_partial(c, W, H):
            continue
        if drop_low_conf_bjt and t in ("npn", "pnp") and c.get("confidence") == "low":
            continue

        bn = c.get("bbox_norm")
        if not bn or len(bn) != 4:
            continue
        x0, y0, x1, y1 = bn[0] * W, bn[1] * H, bn[2] * W, bn[3] * H
        if x1 - x0 < 3.0 or y1 - y0 < 3.0:
            continue

        kpts, pins_px = _extract_component_keypoints(c, t, x0, y0, x1, y1, W, H)
        x0, y0, x1, y1, kpts = _pad_component_box_and_kpts(t, x0, y0, x1, y1, kpts, W, H)

        cid = CLASS_TO_ID[t]
        objs.append({"cid": cid, "xyxy": (x0, y0, x1, y1), "kpts": kpts[:NUM_KEYPOINTS]})
        meta["classes"].add(cid)
        _record_component_meta_and_extras(c, t, x0, y0, x1, y1, kpts, pins_px, W, H, gray, objs, meta)

    for j in label.get("junctions") or []:
        jx, jy = float(j["x_norm"]) * W, float(j["y_norm"]) * H
        objs.append({
            "cid": JUNCTION_CLASS_ID,
            "xyxy": (jx - 8.0, jy - 8.0, jx + 8.0, jy + 8.0),
            "kpts": [(jx, jy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(JUNCTION_CLASS_ID)

    for j in label.get("crossings") or []:
        jx, jy = float(j["x_norm"]) * W, float(j["y_norm"]) * H
        objs.append({
            "cid": CROSSING_CLASS_ID,
            "xyxy": (jx - 9.0, jy - 9.0, jx + 9.0, jy + 9.0),
            "kpts": [(jx, jy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
        })
        meta["classes"].add(CROSSING_CLASS_ID)

    return objs, meta


# ---------------------------------------------------------------------------
# Runtime-Matched Text-Erased View & Multi-Scale Zoom Crops
# ---------------------------------------------------------------------------

def make_runtime_no_text_gray(bgr: np.ndarray, label: Dict[str, Any], objs: Sequence[Dict[str, Any]]) -> np.ndarray:
    """
    Fast deterministic simulation of Step 2 (`text_layer.no_text_gray` text erasure):
      - Keeps dotted/dashed outlines intact (matching runtime, where outlines are segmented
        post-YOLO by 6-ch `wire_field.onnx` rather than erased before YOLO).
      - Erases GT text regions (`texts[]`) while preserving long horizontal/vertical wire
        lines AND never erasing `cap_plus` marks or non-IC component bodies.
      - Naturally erases digits inside IC pin badges -> real erased-badge hard negatives!
    """
    orig_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    H, W = orig_gray.shape[:2]
    gray = orig_gray
    paper = int(np.clip(np.percentile(gray, 90), 235, 255))

    # Build a dark-ink mask and identify long H/V wires to protect during text erasure
    ink = (gray < max(140, paper - 55)).astype(np.uint8)
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31))
    wire_protect = cv2.bitwise_or(cv2.morphologyEx(ink, cv2.MORPH_OPEN, k_h), cv2.morphologyEx(ink, cv2.MORPH_OPEN, k_v))
    wire_protect = cv2.dilate(wire_protect, np.ones((3, 3), np.uint8), iterations=1)

    cap_plus_pts = [
        (0.5 * (o["xyxy"][0] + o["xyxy"][2]), 0.5 * (o["xyxy"][1] + o["xyxy"][3]))
        for o in objs if o["cid"] == CAP_PLUS_CLASS_ID
    ]
    comp_boxes = [o["xyxy"] for o in objs if o["cid"] not in (14, 15, 18, 19, 22, 24)]

    out = gray.copy()
    for tx in label.get("texts") or []:
        bn = tx.get("bbox_norm")
        if not bn or len(bn) != 4:
            continue
        x0 = max(0, int(math.floor(bn[0] * W)) - 1)
        y0 = max(0, int(math.floor(bn[1] * H)) - 1)
        x1 = min(W, int(math.ceil(bn[2] * W)) + 1)
        y1 = min(H, int(math.ceil(bn[3] * H)) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        tb = (float(x0), float(y0), float(x1), float(y1))
        # Never erase a box covering a cap_plus mark
        if any(x0 - 4 <= px <= x1 + 4 and y0 - 4 <= py <= y1 + 4 for px, py in cap_plus_pts):
            continue
        # Never erase a box that substantially overlaps a non-IC component body
        if any(_box_overlap_min_frac(tb, cb) > 0.35 for cb in comp_boxes):
            continue
        roi = out[y0:y1, x0:x1]
        prot = wire_protect[y0:y1, x0:x1]
        dark = roi < max(155, paper - 40)
        erase_mask = dark & (prot == 0)
        if np.any(erase_mask):
            roi[erase_mask] = paper
            out[y0:y1, x0:x1] = roi

    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def extract_zoom_crop(
    img: np.ndarray,
    objs: Sequence[Dict[str, Any]],
    focus_xyxy: Tuple[float, float, float, float],
    crop_size: int,
    rng: random.Random,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
    """Crop a square `crop_size x crop_size` window around `focus_xyxy`, preserving all GT objects inside."""
    H, W = img.shape[:2]
    cs = min(crop_size, min(W, H))
    if cs < 256:
        return None
    fcx = 0.5 * (focus_xyxy[0] + focus_xyxy[2])
    fcy = 0.5 * (focus_xyxy[1] + focus_xyxy[3])
    fw = max(1.0, focus_xyxy[2] - focus_xyxy[0])
    fh = max(1.0, focus_xyxy[3] - focus_xyxy[1])
    j_lim_x = max(0.0, min(max(20.0, cs * 0.22), 0.5 * cs - 0.5 * fw - 12.0))
    j_lim_y = max(0.0, min(max(20.0, cs * 0.22), 0.5 * cs - 0.5 * fh - 12.0))
    cx = fcx + (rng.uniform(-j_lim_x, j_lim_x) if j_lim_x > 1.0 else 0.0)
    cy = fcy + (rng.uniform(-j_lim_y, j_lim_y) if j_lim_y > 1.0 else 0.0)
    x0 = int(round(max(0.0, min(float(W - cs), cx - 0.5 * cs))))
    y0 = int(round(max(0.0, min(float(H - cs), cy - 0.5 * cs))))
    x1, y1 = x0 + cs, y0 + cs
    crop = img[y0:y1, x0:x1].copy()

    crop_objs: List[Dict[str, Any]] = []
    for o in objs:
        ox0, oy0, ox1, oy1 = o["xyxy"]
        ix0, iy0 = max(ox0, float(x0)), max(oy0, float(y0))
        ix1, iy1 = min(ox1, float(x1)), min(oy1, float(y1))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        orig_area = max(1.0, (ox1 - ox0) * (oy1 - oy0))
        vis_frac = ((ix1 - ix0) * (iy1 - iy0)) / orig_area
        if vis_frac < 0.62:
            continue
        nx0, ny0, nx1, ny1 = ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0
        nkpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in o["kpts"]:
            if kv > 0 and (x0 - 4) <= kx <= (x1 + 4) and (y0 - 4) <= ky <= (y1 + 4):
                nkpts.append((max(0.0, min(float(cs), kx - x0)), max(0.0, min(float(cs), ky - y0)), kv))
            else:
                nkpts.append((0.0, 0.0, 0))
        crop_objs.append({"cid": o["cid"], "xyxy": (nx0, ny0, nx1, ny1), "kpts": nkpts})

    if not crop_objs:
        return None
    return crop, crop_objs
