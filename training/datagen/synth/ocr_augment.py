"""
OCR crop resizing, border-stripping, scan augmentation, and negative-crop generators.

Shared by `training/datagen/build_ocr_crops.py` and `training/datagen/synth/ocr_synth.py`.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

TARGET_HEIGHT: int = 48
MIN_WIDTH: int = 24
MAX_WIDTH: int = 384


def resize_crop_to_height(gray: np.ndarray, target_h: int = TARGET_HEIGHT) -> np.ndarray:
    """
    Resize grayscale crop preserving exact aspect ratio to height `target_h`.
    Narrow single-char crops ('1', 'I', '7', '-') are symmetrically padded with
    paper white to `MIN_WIDTH` instead of horizontally stretched (1:1 parity with
    `backend/ocr/electronics_ocr.py`).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((target_h, MIN_WIDTH), 255, dtype=np.uint8)
    paper = int(np.clip(round(float(np.percentile(gray, 90))), 205, 255))
    scale = float(target_h) / float(h)
    raw_w = max(4, min(MAX_WIDTH, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (raw_w, target_h), interpolation=interp).astype(np.uint8)
    if raw_w < MIN_WIDTH:
        need = MIN_WIDTH - raw_w
        pl = need // 2
        pr = need - pl
        resized = cv2.copyMakeBorder(resized, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=paper)
    return resized


def _strip_red_highlights(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    b_c = bgr[:, :, 0].astype(np.int16)
    g_c = bgr[:, :, 1].astype(np.int16)
    r_c = bgr[:, :, 2].astype(np.int16)
    red_hi = (((r_c - g_c) >= 18) & (r_c >= 95)) | (((r_c - b_c) >= 22) & (r_c >= 135) & (g_c >= 85))
    dark_ink = (r_c < 115) & (g_c < 115) & (b_c < 115)
    mask = red_hi & (~dark_ink)
    if np.any(mask):
        out = gray.copy()
        out[mask] = 255
        return out
    return gray


def _strip_and_tighten_general_crop(crop_gray: np.ndarray) -> np.ndarray:
    """
    Mirror `electronics_ocr._to_tight_grayscale_crop(..., strip_borders=True)` so
    real training crops cover BOTH raw tight crops AND border-stripped crops.
    """
    from backend.ocr.subscript_refdes import strip_crop_borders_smooth

    gray = cv2.cvtColor(crop_gray, cv2.COLOR_BGR2GRAY) if crop_gray.ndim == 3 else crop_gray
    if gray is None or gray.size == 0 or gray.shape[0] < 5 or gray.shape[1] < 4:
        return resize_crop_to_height(gray, TARGET_HEIGHT)
    clean = strip_crop_borders_smooth(gray)
    if clean is None or clean.size == 0:
        clean = gray
    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 205, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    ys, xs = np.nonzero(clean < thr)
    if ys.size < 6:
        bg_raw = float(np.percentile(gray, 90))
        paper = int(np.clip(round(bg_raw), 205, 255))
        thr_raw = min(205, max(125, int(round(bg_raw - 35))))
        ys, xs = np.nonzero(gray < thr_raw)
        clean = gray
    if ys.size >= 6:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        th = max(1, y1 - y0)
        tight = clean[y0:y1, x0:x1]
        pad_y = max(3, int(round(0.14 * th)))
        pad_x = max(5, int(round(0.22 * th)))
        padded = cv2.copyMakeBorder(tight, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
        return resize_crop_to_height(padded, TARGET_HEIGHT)
    return resize_crop_to_height(clean, TARGET_HEIGHT)


def _can_fit_ctc_label(width: int, label: str, stride: int = 4) -> bool:
    if not label:
        return False
    repeats = sum(1 for a, b in zip(label, label[1:]) if a == b)
    t_len = max(1, (width + 16) // stride)
    return t_len >= len(label) + repeats


def _extract_jittered_tile_crop(
    tile_gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    orientation: str,
    sibling_bboxes: Sequence[Tuple[int, int, int, int]],
    rng: random.Random,
) -> Optional[np.ndarray]:
    """
    Extract a real schematic crop from `tile_gray` with realistic YOLO-Text box margin
    jitter while strictly clamping away from adjacent sibling text boxes.
    """
    th, tw = tile_gray.shape[:2]
    bx, by, bw, bh = bbox
    if bw < 4 or bh < 4:
        return None
    char_h = float(bw if orientation in ("V", "V_DOWN") else bh)
    max_exp = max(2, min(7, int(round(0.18 * char_h))))

    dl = rng.randint(-1, max_exp)
    dr = rng.randint(-1, max_exp)
    dt = rng.randint(-1, max_exp)
    db = rng.randint(-1, max_exp)

    x0 = max(0, bx - dl)
    y0 = max(0, by - dt)
    x1 = min(tw, bx + bw + dr)
    y1 = min(th, by + bh + db)

    for sx, sy, sw, sh in sibling_bboxes:
        if sx == bx and sy == by and sw == bw and sh == bh:
            continue
        sx1, sy1 = sx + sw, sy + sh
        if x1 > sx and x0 < sx1 and y1 > sy and y0 < sy1:
            if sx1 <= bx and x0 < sx1:
                x0 = min(bx, sx1)
            if sx >= bx + bw and x1 > sx:
                x1 = max(bx + bw, sx)
            if sy1 <= by and y0 < sy1:
                y0 = min(by, sy1)
            if sy >= by + bh and y1 > sy:
                y1 = max(by + bh, sy)

    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = tile_gray[y0:y1, x0:x1]
    if orientation == "V":
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == "V_DOWN":
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def _apply_gentle_real_augmentation(
    img: np.ndarray,
    rng: random.Random,
    *,
    is_refdes: bool = False,
) -> np.ndarray:
    """Gentle domain-preserving scan augmentation for real schematic crops."""
    out = img.copy()
    h, w = out.shape[:2]
    paper = int(np.clip(np.percentile(out, 92), 230, 255))

    if rng.random() < 0.65:
        sx = rng.uniform(0.90, 1.10)
        nw = max(12, int(round(w * sx)))
        out = cv2.resize(out, (nw, h), interpolation=cv2.INTER_CUBIC)
        h, w = out.shape[:2]

    if rng.random() < 0.45:
        ang = rng.uniform(-2.4, 2.4)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    if rng.random() < 0.40:
        dy = rng.randint(-2, 2)
        if dy != 0:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy)]], dtype=np.float32)
            out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    mp = rng.random()
    if mp < 0.16:
        out = cv2.erode(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
    elif mp < 0.28:
        ink_frac = float(np.mean(out < max(85, paper - 45)))
        if ink_frac >= 0.12:
            cand = cv2.dilate(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
            if float(np.mean(cand < max(85, paper - 45))) >= 0.04:
                out = cand

    sm = rng.random()
    if sm < 0.35:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.30, 0.90))
    elif sm < 0.50:
        f = rng.uniform(0.68, 0.88)
        small = cv2.resize(out, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif sm < 0.65:
        mid = rng.uniform(145, 190)
        gain = rng.uniform(1.15, 1.65)
        out = np.clip((out.astype(np.float32) - mid) * gain + mid, 0, 255).astype(np.uint8)

    if rng.random() < 0.65:
        alpha = rng.uniform(0.90, 1.10)
        beta = rng.uniform(-10.0, 10.0)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(1.2, 6.0), out.shape)
        out = np.clip(out.astype(np.float32) * alpha + beta + noise, 0, 255).astype(np.uint8)

    if rng.random() < (0.14 if is_refdes else 0.08):
        wire_ink = rng.randint(35, 115)
        side = rng.choice(["top", "bottom"])
        y = 0 if side == "top" else (h - 1)
        x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
        cv2.line(out, (x0, y), (x1, y), wire_ink, 1)

    return resize_crop_to_height(out, TARGET_HEIGHT)


def _apply_vintage_scan_augmentations(
    img: np.ndarray,
    rng: random.Random,
    *,
    is_refdes: bool = False,
    is_short: bool = False,
) -> np.ndarray:
    """Apply authentic 1970s schematic scan degradations (blur, ink bold/thin, wires, resistor teeth, specks)."""
    out = img.copy()
    h, w = out.shape[:2]
    paper = int(np.clip(np.percentile(out, 92), 228, 255))

    if rng.random() < 0.65:
        sx = rng.uniform(0.88, 1.14) if is_short else rng.uniform(0.84, 1.18)
        nw = max(10, int(round(w * sx)))
        out = cv2.resize(out, (nw, h), interpolation=cv2.INTER_CUBIC)
        h, w = out.shape[:2]

    morph_p = rng.random()
    if morph_p < 0.24:
        out = cv2.erode(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
    elif morph_p < 0.40:
        ink_frac = float(np.mean(out < max(80, paper - 45)))
        if ink_frac >= 0.11:
            cand = cv2.dilate(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
            if float(np.mean(cand < max(80, paper - 45))) >= 0.03:
                out = cand

    if rng.random() < 0.45:
        ang = rng.uniform(-3.2, 3.2) if is_short else rng.uniform(-3.5, 3.5)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    wire_prob = 0.16 if is_short else 0.22
    if rng.random() < wire_prob:
        wire_ink = rng.randint(15, 95)
        thick = 1 if is_short else rng.randint(1, 2)
        side = rng.choice(["top", "bottom", "left", "right"])
        if side == "top":
            y = rng.randint(0, min(2, h - 1))
            x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
            cv2.line(out, (x0, y), (x1, y), wire_ink, thick)
        elif side == "bottom":
            y = rng.randint(max(0, h - 3), h - 1)
            x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
            cv2.line(out, (x0, y), (x1, y), wire_ink, thick)
        elif side == "left":
            x = rng.randint(0, min(2, w - 1))
            cv2.line(out, (x, 0), (x, h - 1), wire_ink, thick)
        else:
            x = rng.randint(max(0, w - 3), w - 1)
            cv2.line(out, (x, 0), (x, h - 1), wire_ink, thick)

    if is_refdes and rng.random() < 0.14:
        tooth_ink = rng.randint(10, 70)
        n_teeth = rng.randint(2, 4)
        step = max(6, w // (n_teeth + 1))
        x_start = rng.randint(2, max(3, w // 4))
        tooth_h = rng.randint(3, min(7, max(4, h // 5)))
        pts = []
        for k in range(n_teeth):
            tx = min(w - 1, x_start + k * step)
            pts.append([tx, h - 1])
            pts.append([min(w - 1, tx + step // 2), max(0, h - 1 - tooth_h)])
        pts.append([min(w - 1, x_start + n_teeth * step), h - 1])
        cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, tooth_ink, rng.randint(1, 2), cv2.LINE_AA)

    scan_mode = rng.random()
    if scan_mode < 0.42:
        sigma = rng.uniform(0.35, 1.15 if is_short else 1.25)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
    elif scan_mode < 0.60:
        f = rng.uniform(0.60, 0.85) if is_short else rng.uniform(0.55, 0.82)
        small = cv2.resize(out, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif scan_mode < 0.72:
        mid = rng.uniform(140, 195)
        gain = rng.uniform(1.4, 2.2)
        out = np.clip((out.astype(np.float32) - mid) * gain + mid, 0, 255).astype(np.uint8)

    if rng.random() < 0.65:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(2.0, 9.0), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.28:
        n_specks = rng.randint(1, 5 if is_short else 7)
        for _ in range(n_specks):
            sx_p = rng.randint(0, w - 1)
            sy_p = rng.randint(0, h - 1)
            out[sy_p, sx_p] = rng.randint(30, 140)

    return resize_crop_to_height(out, TARGET_HEIGHT)


def _generate_symbol_or_wire_negative(rng: random.Random) -> np.ndarray:
    """Generate a non-text schematic negative crop (wires, zigzags, plates, icons, paper specks)."""
    h = rng.randint(24, 56)
    w = rng.randint(20, 76)
    paper = rng.randint(215, 255)
    ink = rng.randint(10, 90)
    img = np.full((h, w), paper, dtype=np.uint8)
    kind = rng.random()
    thick = rng.randint(1, 2)

    if kind < 0.22:
        if rng.random() < 0.45:
            y = rng.randint(h // 4, 3 * h // 4)
            cv2.line(img, (0, y), (w - 1, y), ink, thick)
            if rng.random() < 0.65:
                x = rng.randint(w // 4, 3 * w // 4)
                y2 = 0 if rng.random() < 0.5 else h - 1
                cv2.line(img, (x, y), (x, y2), ink, thick)
        else:
            x = rng.randint(w // 4, 3 * w // 4)
            cv2.line(img, (x, 0), (x, h - 1), ink, thick)
            y = rng.randint(h // 4, 3 * h // 4)
            if rng.random() < 0.65:
                x2 = 0 if rng.random() < 0.5 else w - 1
                cv2.line(img, (x, y), (x2, y), ink, thick)
            else:
                cv2.circle(img, (x, y), rng.randint(2, 4), ink, -1, cv2.LINE_AA)
    elif kind < 0.40:
        x = rng.randint(w // 3, 2 * w // 3)
        y = rng.randint(h // 3, 2 * h // 3)
        cv2.line(img, (0, y), (w - 1, y), ink, thick)
        cv2.line(img, (x, 0), (x, h - 1), ink, thick)
        if rng.random() < 0.45:
            cv2.circle(img, (x, y), rng.randint(2, 4), ink, -1, cv2.LINE_AA)
    elif kind < 0.58:
        n_teeth = rng.randint(2, 5)
        y_mid = h // 2
        amp = max(4, rng.randint(h // 5, h // 3))
        pts = [[0, y_mid]]
        step = max(5, w // (n_teeth + 1))
        for k in range(n_teeth):
            pts.append([min(w - 1, (k + 1) * step), y_mid + (amp if k % 2 == 0 else -amp)])
        pts.append([w - 1, y_mid])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, thick, cv2.LINE_AA)
    elif kind < 0.74:
        if rng.random() < 0.55:
            cx = w // 2
            gap = rng.randint(3, 6)
            cv2.line(img, (cx - gap, 4), (cx - gap, h - 5), ink, thick)
            cv2.line(img, (cx + gap, 4), (cx + gap, h - 5), ink, thick)
            cv2.line(img, (0, h // 2), (cx - gap, h // 2), ink, thick)
            cv2.line(img, (cx + gap, h // 2), (w - 1, h // 2), ink, thick)
        else:
            cx = w // 2
            cv2.line(img, (cx, 0), (cx, h // 2), ink, thick)
            for idx_b, span in enumerate([w // 3, w // 5, w // 8]):
                yy = min(h - 2, h // 2 + idx_b * 4)
                cv2.line(img, (max(1, cx - span), yy), (min(w - 2, cx + span), yy), ink, thick)
    elif kind < 0.88:
        cx, cy = w // 2, h // 2
        r = max(4, min(w, h) // 3)
        if rng.random() < 0.5:
            cv2.circle(img, (cx, cy), r, ink, thick, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(2, r // 2), ink, -1 if rng.random() < 0.5 else 1, cv2.LINE_AA)
        else:
            pts = np.array([[cx - r, cy - r], [cx + r, cy], [cx - r, cy + r]], dtype=np.int32)
            cv2.polylines(img, [pts], True, ink, thick, cv2.LINE_AA)
            cv2.line(img, (cx + r, cy - r), (cx + r, cy + r), ink, thick)
    else:
        for _ in range(rng.randint(2, 10)):
            cv2.circle(img, (rng.randint(0, w - 1), rng.randint(0, h - 1)), rng.randint(0, 1), rng.randint(50, 170), -1)

    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(0.3, 0.9))
    if rng.random() < 0.55:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(1.5, 7.0), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return resize_crop_to_height(img, TARGET_HEIGHT)


def generate_negative_samples(
    source_crops: Sequence[Dict[str, Any]],
    count: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Generate balanced sideways-text + wire/symbol negative crops (`label=""`)."""
    rng = random.Random(seed)
    eligible_sideways = [
        s for s in source_crops
        if len(str(s.get("label", ""))) >= 2 and s.get("image") is not None
    ]
    out: List[Dict[str, Any]] = []
    n_sideways = int(round(count * 0.55)) if eligible_sideways else 0

    for i in range(n_sideways):
        src = rng.choice(eligible_sideways)
        raw_im = src.get("raw_image", src["image"])
        rot_code = cv2.ROTATE_90_CLOCKWISE if rng.random() < 0.5 else cv2.ROTATE_90_COUNTERCLOCKWISE
        rot_im = cv2.rotate(raw_im, rot_code)
        if rng.random() < 0.40 and rot_im.shape[0] > 18 and rot_im.shape[1] > 14:
            rh, rw = rot_im.shape[:2]
            cy0 = rng.randint(0, max(1, rh // 6))
            cy1 = rh - rng.randint(0, max(1, rh // 6))
            if cy1 - cy0 >= 12:
                rot_im = rot_im[cy0:cy1, :]
        im48 = resize_crop_to_height(rot_im, TARGET_HEIGHT)
        out.append({
            "id": f"neg_sideways_{i:05d}",
            "label": "",
            "category": "neg_sideways",
            "brand": "negative",
            "tile_id": "neg_sideways",
            "source": "negative_sideways",
            "image": im48,
        })

    for i in range(count - n_sideways):
        im48 = _generate_symbol_or_wire_negative(rng)
        out.append({
            "id": f"neg_symbol_{i:05d}",
            "label": "",
            "category": "neg_symbol",
            "brand": "negative",
            "tile_id": "neg_symbol",
            "source": "negative_symbol",
            "image": im48,
        })
    return out


__all__ = [
    "MAX_WIDTH",
    "MIN_WIDTH",
    "TARGET_HEIGHT",
    "_apply_gentle_real_augmentation",
    "_apply_vintage_scan_augmentations",
    "_can_fit_ctc_label",
    "_extract_jittered_tile_crop",
    "_generate_symbol_or_wire_negative",
    "_strip_and_tighten_general_crop",
    "_strip_red_highlights",
    "generate_negative_samples",
    "resize_crop_to_height",
]
