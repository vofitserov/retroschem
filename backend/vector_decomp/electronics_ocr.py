"""
Zero-PyTorch ONNX Runtime Vintage Electronics-Only OCR Module.

Runs our compact ~2 MB dedicated CRNN (`electronics_ocr.onnx`) trained on a
47-token uppercase vintage electronics vocabulary (`blank` + `0-9`, `A-Z`,
`/.+- μΩ(),`) with ZERO Chinese characters and ZERO lowercase-word BiLSTM bias.

Because the model was trained natively on real + domain-matched vintage Pioneer,
Yamaha, and Toshiba typography (including lowered subscripts like `R₅₇`, `C₁₀₇`,
`R₆₁`, `C₇₅`, `Q₁₆`, Japanese drafting hooked `7`s, touching digits, nominal
values, and vintage semiconductor part numbers), it reads tight grayscale crops
directly in a single fast batched ONNX Runtime CPU forward pass.

Safe inside the lean runtime `.venv` (zero PyTorch dependency).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import logging

_log = logging.getLogger(__name__)

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime .venv always includes onnxruntime
    ort = None  # type: ignore[assignment]

DEFAULT_WEIGHTS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "vision_model" / "weights" / "electronics_ocr.onnx"
)
DEFAULT_VOCAB_CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/.+- μΩ(),"
DEFAULT_VOCAB: List[str] = ["<blank>"] + list(DEFAULT_VOCAB_CHARS)
DEFAULT_INPUT_HEIGHT: int = 48
DEFAULT_MIN_WIDTH: int = 24
DEFAULT_MAX_WIDTH: int = 384
DEFAULT_WIDTH_STRIDE: int = 4

_TWO_LETTER_PREFIXES: Set[str] = {"VR", "RV", "TC", "VC", "IC", "ZD", "TR", "CR"}
_RE_VALID_REFDES = re.compile(
    r"^(VR|RV|TC|VC|IC|ZD|TR|CR|[RCQLDTUJ])([1-9]\d{0,2})([A-DLR])?$"
)
_RE_GENERAL_REFDES = re.compile(
    r"^(?:VR|RV|TC|VC|IC|ZD|TR|CR|[RCQLDTUJXZS])[1-9]\d{0,3}[A-DLR]?$"
)
_RE_DEFINITE_VALUE_OR_PART = re.compile(
    r"^(?:"
    r"[+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?|[KMPUNVΩ]|PF|UF|NF|MF|μF|KHZ|MHZ|W)?|"
    r"2S[ABCDKJ]\d+|3SK\d+|1[SN]\d{3,4}|HA\d{4,5}|TA\d{4}|LA\d{4}|UPC\d{4}|"
    r"LM\d{3,4}|NE\d{3,4}|RC\d{4}|TL\d{3}|BC\d{3}|BD\d{3}|2N\d{3,4}|WZ-?\d+|02Z\d+"
    r")$",
    re.IGNORECASE,
)
_RE_GENERAL_PART = re.compile(
    r"^(?:"
    r"2S[ABCDKJ]\d{2,4}[A-Z0-9-]*|3SK\d+[A-Z0-9-]*|1[SN]\d{3,4}[A-Z0-9-]*|"
    r"HA\d{4,5}[A-Z0-9-]*|TA\d{4}[A-Z0-9-]*|LA\d{4}[A-Z0-9-]*|"
    r"[Uμ]PC\d{3,4}[A-Z0-9-]*|AN\d{3,4}[A-Z0-9-]*|STK-?\d{3,4}[A-Z0-9-]*|"
    r"LM\d{3,4}[A-Z0-9-]*|NE\d{3,4}[A-Z0-9-]*|RC\d{4}[A-Z0-9-]*|TL\d{3}[A-Z0-9-]*|"
    r"BC\d{3}[A-Z]*|BD\d{3}[A-Z]*|2N\d{3,4}[A-Z]*|WZ-?\d+[A-Z]*|02Z\d+[A-Z]*|"
    r"RD\d+[A-Z0-9-]*|EQA\d+-\d+[A-Z]*|STV\d+[A-Z]*|W\d{2}[A-Z]"
    r")$",
    re.IGNORECASE,
)
_RE_GENERAL_VOLTAGE_OR_CURRENT = re.compile(
    r"^[+-]?\d+(?:\.\d+)?(?:V|MV|MA|UA|μA|A|W|HZ|KHZ|MHZ)$",
    re.IGNORECASE,
)
_RE_GENERAL_VALUE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)?/\d+(?:\.\d+)?[V]?|"
    r"\d+(?:\.\d+)?(?:[KMPUNΩ]|PF|UF|NF|MF|μF|K\([A-C]\))|"
    r"0\.\d+"
    r")$",
    re.IGNORECASE,
)
_RE_GENERAL_NUMBER = re.compile(r"^[+-]?\d{1,4}(?:\.\d{1,3})?$")
_GENERAL_NET_TAGS: Set[str] = {
    "GND", "IN", "OUT", "+B", "-B", "B+", "B-", "T.P.", "TP", "NC", "COM",
    "VCC", "VEE", "VDD", "VSS", "AC", "DC", "AM", "FM", "IF", "RF", "AF",
    "CH", "AUX", "MIC", "TAPE", "PHONO", "MONO", "STEREO", "REC", "PB",
    "ANT", "OSC", "DET", "AGC", "AFC", "MPX", "SW", "SP", "PWR",
}
_GENERAL_SINGLE_LETTERS: Set[str] = set("BECGDSLRAKP")

# Thread-safe lazy session cache + optional runtime weights override (for eval / atomic promotion)
_CACHE_LOCK = threading.RLock()
_SESSION_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
_WEIGHTS_OVERRIDE: Optional[Path] = None


def set_electronics_ocr_weights_override(weights_path: Optional[Union[str, Path]]) -> None:
    """Temporarily override the default weights path (e.g. during Golden Eval) without touching disk."""
    global _WEIGHTS_OVERRIDE
    with _CACHE_LOCK:
        _WEIGHTS_OVERRIDE = Path(weights_path) if weights_path is not None else None


def clear_electronics_ocr_cache() -> None:
    """Drop all cached ONNX Runtime sessions so atomic model promotion / rollback takes effect immediately."""
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()


def get_active_electronics_ocr_weights_path(
    weights_path: Optional[Union[str, Path]] = None,
) -> Path:
    if weights_path is not None:
        return Path(weights_path)
    with _CACHE_LOCK:
        if _WEIGHTS_OVERRIDE is not None:
            return _WEIGHTS_OVERRIDE
    env_p = os.environ.get("ELECTRONICS_OCR_WEIGHTS", "").strip()
    if env_p:
        return Path(env_p)
    return DEFAULT_WEIGHTS_PATH


def is_electronics_ocr_available(
    weights_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Return True iff onnxruntime is importable and the target electronics_ocr.onnx file exists."""
    if ort is None:
        return False
    p = get_active_electronics_ocr_weights_path(weights_path)
    return p.is_file()


def _load_sidecar_meta(onnx_path: Path) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "vocab": list(DEFAULT_VOCAB),
        "blank_idx": 0,
        "input_height": DEFAULT_INPUT_HEIGHT,
        "min_width": DEFAULT_MIN_WIDTH,
        "max_width": DEFAULT_MAX_WIDTH,
        "width_stride": DEFAULT_WIDTH_STRIDE,
        "norm_mean": 0.5,
        "norm_std": 0.5,
        "pad_value": 255,
        "model_version": "v1",
    }
    sidecar = onnx_path.with_suffix(".json")
    if sidecar.is_file():
        try:
            raw = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if isinstance(raw.get("vocab"), list) and len(raw["vocab"]) >= 10:
                    meta["vocab"] = [str(x) for x in raw["vocab"]]
                for k in ("blank_idx", "input_height", "min_width", "max_width", "width_stride", "pad_value"):
                    if k in raw and raw[k] is not None:
                        meta[k] = int(raw[k])
                for k in ("norm_mean", "norm_std"):
                    if k in raw and raw[k] is not None:
                        meta[k] = float(raw[k])
                if raw.get("model_version"):
                    meta["model_version"] = str(raw["model_version"])
        except Exception:
            _log.warning("electronics_ocr._load_sidecar_meta: optional step failed", exc_info=True)
    return meta


def _get_or_create_session(
    weights_path: Optional[Union[str, Path]] = None,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    if ort is None:
        return None
    p = get_active_electronics_ocr_weights_path(weights_path)
    if not p.is_file():
        return None
    resolved = p.resolve()
    key = str(resolved)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            key,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        meta = _load_sidecar_meta(resolved)
        meta["input_name"] = inp.name
        meta["output_name"] = out.name
        out_shape = getattr(out, "shape", None)
        if isinstance(out_shape, (list, tuple)) and len(out_shape) >= 3 and isinstance(out_shape[-1], int):
            meta["output_vocab_size"] = int(out_shape[-1])
        else:
            meta["output_vocab_size"] = len(meta["vocab"])
        meta["vocab_size"] = len(meta["vocab"])
        meta["c2i"] = {ch: idx for idx, ch in enumerate(meta["vocab"])}
        _SESSION_CACHE[key] = (session, meta)
        return _SESSION_CACHE[key]


def get_electronics_ocr_meta(
    weights_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Return loaded sidecar metadata (vocab, vocab_size, model_version, etc.) if weights exist."""
    loaded = _get_or_create_session(weights_path)
    if loaded is None:
        return None
    _sess, meta = loaded
    return dict(meta)


# ---------------------------------------------------------------------------
# Preprocessing & Batched Dynamic-Width ONNX Inference
# ---------------------------------------------------------------------------

def _to_tight_grayscale_crop(
    crop: np.ndarray,
    *,
    target_h: int,
    min_w: int,
    max_w: int,
    strip_borders: bool,
) -> Optional[np.ndarray]:
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    h, w = gray.shape[:2]
    if h < 5 or w < 4:
        return None

    paper = int(np.clip(round(float(np.percentile(gray, 90))), 205, 255))
    if strip_borders:
        from .subscript_refdes import strip_crop_borders_smooth

        clean = strip_crop_borders_smooth(gray)
        if clean is None or clean.size == 0:
            clean = gray
        bg = float(np.percentile(clean, 90))
        paper = int(np.clip(round(bg), 205, 255))
        thr = min(205, max(125, int(round(bg - 35))))
        ys, xs = np.nonzero(clean < thr)
        if ys.size < 6:
            # Tiny single-char glyph (e.g. narrow '1', '-', or boxed pin) — fall back to raw crop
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
            gray = cv2.copyMakeBorder(tight, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
        else:
            gray = clean

    h2, w2 = gray.shape[:2]
    if h2 <= 0 or w2 <= 0:
        return None
    scale = float(target_h) / float(h2)
    raw_w = max(4, min(max_w, int(round(w2 * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (raw_w, target_h), interpolation=interp).astype(np.uint8)
    if raw_w < min_w:
        # Preserve exact aspect ratio of narrow single-char glyphs ('1', 'I') with symmetric paper padding
        need = min_w - raw_w
        pl = need // 2
        pr = need - pl
        resized = cv2.copyMakeBorder(resized, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=paper)
    return resized


def _softmax_last(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.maximum(1e-12, np.sum(ex, axis=-1, keepdims=True))


def _greedy_ctc_decode_probs(
    probs_tv: np.ndarray,
    vocab: Sequence[str],
    blank_idx: int = 0,
) -> Tuple[str, float]:
    """Greedy CTC decode with mean peak confidence over emitted character runs."""
    top_idx = np.argmax(probs_tv, axis=1)
    top_val = probs_tv[np.arange(probs_tv.shape[0]), top_idx]

    chars: List[str] = []
    confs: List[float] = []
    prev = blank_idx
    run_peak = 0.0

    for t in range(probs_tv.shape[0]):
        ci = int(top_idx[t])
        pv = float(top_val[t])
        if ci == blank_idx:
            if prev != blank_idx:
                confs.append(run_peak)
                run_peak = 0.0
            prev = blank_idx
            continue
        if ci == prev:
            if pv > run_peak:
                run_peak = pv
        else:
            if prev != blank_idx:
                confs.append(run_peak)
            if ci < len(vocab):
                chars.append(vocab[ci])
            run_peak = pv
            prev = ci

    if prev != blank_idx:
        confs.append(run_peak)

    text = re.sub(r"\s+", " ", "".join(chars)).strip()
    if not text or not confs:
        return "", 0.0
    return text, float(np.mean(confs))


def _infer_probs_batched(
    crops_gray: Sequence[np.ndarray],
    *,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    strip_borders: bool = False,
) -> Tuple[List[Optional[np.ndarray]], Optional[Dict[str, Any]]]:
    loaded = _get_or_create_session(weights_path)
    if loaded is None or not crops_gray:
        return [None] * len(crops_gray), None
    session, meta = loaded

    target_h = int(meta["input_height"])
    min_w = int(meta["min_width"])
    max_w = int(meta["max_width"])
    stride = int(meta["width_stride"])
    norm_mean = float(meta["norm_mean"])
    norm_std = float(meta["norm_std"])
    pad_val = (float(meta["pad_value"]) / 255.0 - norm_mean) / norm_std
    input_name = str(meta["input_name"])
    output_name = str(meta["output_name"])

    prepped: List[Tuple[int, np.ndarray]] = []
    for idx, crop in enumerate(crops_gray):
        im = _to_tight_grayscale_crop(
            crop,
            target_h=target_h,
            min_w=min_w,
            max_w=max_w,
            strip_borders=strip_borders,
        )
        if im is not None:
            prepped.append((idx, im))

    out_probs: List[Optional[np.ndarray]] = [None] * len(crops_gray)
    if not prepped:
        return out_probs, meta

    # Width-bucketed inference minimizes right-padding overhead while preserving output order!
    prepped.sort(key=lambda item: item[1].shape[1])

    for start in range(0, len(prepped), max(1, batch_size)):
        chunk = prepped[start : start + batch_size]
        max_cw = max(im.shape[1] for _, im in chunk)
        # Add 24px right white-paper margin (matching training bucket padding) so BiLSTM CTC
        # never truncates the final emitted character/digit!
        pad_w = max(64, int(math.ceil((max_cw + 24) / float(stride))) * stride)
        batch = np.full((len(chunk), 1, target_h, pad_w), pad_val, dtype=np.float32)
        for bi, (_, im) in enumerate(chunk):
            w = im.shape[1]
            batch[bi, 0, :, :w] = (im.astype(np.float32) / 255.0 - norm_mean) / norm_std

        logits = session.run([output_name], {input_name: batch})[0]  # (B, T, V)
        probs = _softmax_last(logits)
        for bi, (orig_idx, _im) in enumerate(chunk):
            out_probs[orig_idx] = probs[bi]

    return out_probs, meta


# ---------------------------------------------------------------------------
# Public Runtime API
# ---------------------------------------------------------------------------

def recognize_electronics_crops(
    crops_gray: Sequence[np.ndarray],
    *,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    strip_borders: bool = False,
) -> List[Tuple[str, float]]:
    """
    Batched dynamic-width recognition of vintage electronics text crops
    (RefDes, nominal values, part numbers).

    Returns a list aligned 1-to-1 with `crops_gray` of `(decoded_text, mean_peak_conf)`.
    """
    if not crops_gray:
        return []
    probs_list, meta = _infer_probs_batched(
        crops_gray,
        weights_path=weights_path,
        batch_size=batch_size,
        strip_borders=strip_borders,
    )
    if meta is None:
        return [("", 0.0)] * len(crops_gray)

    vocab: Sequence[str] = meta["vocab"]
    blank_idx = int(meta.get("blank_idx", 0))
    results: List[Tuple[str, float]] = []
    for p_tv in probs_list:
        if p_tv is None:
            results.append(("", 0.0))
        else:
            results.append(_greedy_ctc_decode_probs(p_tv, vocab, blank_idx=blank_idx))
    return results


def _electronics_token_grammar_bonus(text: str) -> float:
    """
    Lightweight domain grammar prior for disambiguating 0 deg ('V', bottom-to-top)
    vs 180 deg ('V_DOWN', top-to-bottom) vertical schematic text readings.
    """
    if not text:
        return -0.25
    compact = re.sub(r"\s+", "", text).upper()
    if not compact:
        return -0.25
    if _RE_GENERAL_PART.fullmatch(compact):
        return 0.20
    if _RE_GENERAL_REFDES.fullmatch(compact):
        return 0.18
    if _RE_GENERAL_VOLTAGE_OR_CURRENT.fullmatch(compact):
        return 0.18
    if _RE_GENERAL_VALUE.fullmatch(compact):
        return 0.16
    if compact in _GENERAL_NET_TAGS:
        return 0.15
    if _RE_GENERAL_NUMBER.fullmatch(compact):
        return 0.08
    if len(compact) == 1 and compact in _GENERAL_SINGLE_LETTERS:
        return 0.06
    if any(ch.isalnum() for ch in compact):
        if compact[0] in ("/", ",", ")", ":") or compact[-1] in ("/", ",", "("):
            return -0.06
        return 0.02
    return -0.15


def recognize_general_ocr_crops(
    crops_gray: Sequence[np.ndarray],
    *,
    strip_borders: bool = True,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
) -> List[Tuple[str, float]]:
    """
    General-purpose batched dynamic-width schematic OCR recognition covering ALL
    electronics text classes: RefDes (including lowered subscripts), single digits
    & pin numbers (`0..9`, `1..24`), bare numbers, signed voltages (`-30V`, `+12.4V`),
    single terminal letters (`B`, `E`, `C`, `L`, `R`), net tags (`GND`, `+B`, `T.P.`),
    nominal values (`100K`, `47/25`, `0.01`, `56P`), and part numbers (`2SC1312`,
    `uPC577H`, `HA1137`).

    Defaults to `strip_borders=True` to remove clipped wires/symbol teeth before
    recognition while gracefully preserving tiny single-character crops.

    Returns a list aligned 1-to-1 with `crops_gray` of `(decoded_text, confidence)`.
    """
    if not crops_gray:
        return []
    probs_list, meta = _infer_probs_batched(
        crops_gray,
        weights_path=weights_path,
        batch_size=batch_size,
        strip_borders=strip_borders,
    )
    if meta is None:
        return [("", 0.0)] * len(crops_gray)

    vocab: Sequence[str] = meta["vocab"]
    blank_idx = int(meta.get("blank_idx", 0))
    results: List[Tuple[str, float]] = []
    for p_tv in probs_list:
        if p_tv is None:
            results.append(("", 0.0))
        else:
            results.append(_greedy_ctc_decode_probs(p_tv, vocab, blank_idx=blank_idx))
    return results


def recognize_general_dual_orientation(
    crops_gray_90cw: Sequence[np.ndarray],
    *,
    strip_borders: bool = True,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
) -> List[Tuple[str, float, str]]:
    """
    Recognize upright-rotated vertical crops (`crops_gray_90cw`, i.e. rotated 90 deg CW
    for bottom-to-top `"V"` reading) while ALSO testing the 180 deg flip (`"V_DOWN"`,
    top-to-bottom reading) in ONE single batched ONNX forward pass.

    Selects between `"V"` (0 deg) and `"V_DOWN"` (180 deg) by combining true CRNN
    confidence with an electronics token grammar bonus (plus a mild +0.03 drafting
    prior for `"V"` on symmetric digits like `100`, `8`, `0`).

    Returns a list aligned 1-to-1 with `crops_gray_90cw` of
    `(decoded_text, confidence, direction)` where `direction` is `"V"` or `"V_DOWN"`.
    """
    n = len(crops_gray_90cw)
    if n == 0:
        return []

    crops_180: List[np.ndarray] = []
    for crop in crops_gray_90cw:
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            crops_180.append(crop)
        else:
            crops_180.append(cv2.rotate(crop, cv2.ROTATE_180))

    combined = list(crops_gray_90cw) + crops_180
    decoded_all = recognize_general_ocr_crops(
        combined,
        strip_borders=strip_borders,
        weights_path=weights_path,
        batch_size=batch_size,
    )
    if len(decoded_all) != 2 * n:
        return [("", 0.0, "V")] * n

    out: List[Tuple[str, float, str]] = []
    for i in range(n):
        t0, c0 = decoded_all[i]
        t180, c180 = decoded_all[n + i]
        if not t0 and not t180:
            out.append(("", 0.0, "V"))
            continue
        # Mild +0.03 drafting prior for standard bottom-to-top ("V") on symmetric numbers
        s0 = (c0 + _electronics_token_grammar_bonus(t0) + 0.03) if t0 else -1.0
        s180 = (c180 + _electronics_token_grammar_bonus(t180)) if t180 else -1.0
        if s180 > s0:
            out.append((t180, c180, "V_DOWN"))
        else:
            out.append((t0, c0, "V"))
    return out


def _validate_and_decode_refdes(
    prob_tv: np.ndarray,
    vocab: Sequence[str],
    c2i: Dict[str, int],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    blank_idx: int = 0,
) -> Tuple[Optional[str], float]:
    raw_text, conf = _greedy_ctc_decode_probs(prob_tv, vocab, blank_idx=blank_idx)
    if not raw_text:
        return None, 0.0

    # Clean surrounding punctuation/spaces occasionally picked up from border noise,
    # while rejecting internal colons (prose labels like `NOTE:12` or `CH:1`).
    raw_trimmed = raw_text.strip().strip(".,:;'\"").strip()
    if ":" in raw_trimmed:
        return None, 0.0
    compact = re.sub(r"[\s.,;'\"]+", "", raw_trimmed).upper()
    if not compact or len(compact) < 2 or len(compact) > 6:
        return None, 0.0
    if any(ch in compact for ch in ("/", "+", "-", "(", ")", "μ", "Ω")):
        return None, 0.0
    if _RE_DEFINITE_VALUE_OR_PART.fullmatch(compact):
        return None, 0.0

    # Reject glued SI unit endings like `R100K`, `C47P`, `R4M`
    if len(compact) >= 3 and compact[-1] in ("K", "M", "P", "U", "V", "H", "W") and compact[-2].isdigit():
        return None, 0.0

    allowed_set = {p.upper() for p in allowed_prefixes} if allowed_prefixes else None
    valid_fp = {p.upper() for p in valid_full_prefixes} if valid_full_prefixes else None

    m = _RE_VALID_REFDES.fullmatch(compact)
    if m:
        pref, digits, suffix = m.group(1), m.group(2), m.group(3) or ""
        # Keep suffix only for legitimate stereo/multi-section designators (A/B/L/R)
        if suffix and not (
            (pref in ("U", "IC", "VR", "Q") and suffix in ("A", "B", "C", "D"))
            or (pref in ("R", "C") and len(digits) <= 2 and suffix in ("L", "R"))
        ):
            return None, 0.0
        if valid_fp is not None and pref not in valid_fp:
            return None, 0.0
        if allowed_set is not None and pref[0] not in allowed_set and pref not in allowed_set:
            return None, 0.0
        return f"{pref}{digits}{suffix}", float(conf)

    # Secondary gentle prefix disambiguation ONLY when greedy tail is already clean 1..3 digits
    # (e.g., first letter read as 'O'/'0' when component requires 'Q' or 'D' or 'C', never inventing digits!)
    if allowed_set and re.fullmatch(r"^[A-Z0-9][1-9]\d{0,2}$", compact):
        tail_digits = compact[1:]
        # Find first non-blank run in prob_tv
        nonblank = np.nonzero(1.0 - prob_tv[:, blank_idx] >= 0.35)[0]
        if nonblank.size > 0:
            t0 = int(nonblank[0])
            t1 = t0
            while t1 + 1 < prob_tv.shape[0] and (1.0 - float(prob_tv[t1 + 1, blank_idx])) >= 0.35:
                t1 += 1
            best_p, best_sc = None, 0.0
            for p_ch in allowed_set:
                if len(p_ch) != 1:
                    continue
                ci = c2i.get(p_ch)
                if ci is not None and ci < prob_tv.shape[1]:
                    sc = float(np.max(prob_tv[t0 : t1 + 1, ci]))
                    if sc > best_sc:
                        best_sc = sc
                        best_p = p_ch
            if best_p is not None and best_sc >= 0.38:
                if valid_fp is None or best_p in valid_fp:
                    # Blend prefix score with greedy tail confidence
                    eff_conf = min(float(conf), 0.5 * (best_sc + float(conf)))
                    return f"{best_p}{tail_digits}", float(eff_conf)

    return None, 0.0


def recognize_refdes_crops(
    crops_gray: Sequence[np.ndarray],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    strip_borders: bool = True,
) -> List[Tuple[Optional[str], float]]:
    """
    Recognize vintage RefDes directly from grayscale crops using the dedicated
    47-token electronics CRNN (natively handles lowered subscripts & hooked `7`s).

    Returns `List[Tuple[Optional[str], float]]` aligned 1-to-1 with `crops_gray`.
    """
    if not crops_gray:
        return []
    probs_list, meta = _infer_probs_batched(
        crops_gray,
        weights_path=weights_path,
        batch_size=batch_size,
        strip_borders=strip_borders,
    )
    if meta is None:
        return [(None, 0.0)] * len(crops_gray)

    vocab: Sequence[str] = meta["vocab"]
    c2i: Dict[str, int] = meta["c2i"]
    blank_idx = int(meta.get("blank_idx", 0))
    out: List[Tuple[Optional[str], float]] = []
    for p_tv in probs_list:
        if p_tv is None:
            out.append((None, 0.0))
        else:
            out.append(
                _validate_and_decode_refdes(
                    p_tv,
                    vocab,
                    c2i,
                    allowed_prefixes=allowed_prefixes,
                    valid_full_prefixes=valid_full_prefixes,
                    blank_idx=blank_idx,
                )
            )
    return out


def infer_electronics_ctc_probs(
    crops_gray: Sequence[np.ndarray],
    *,
    weights_path: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    strip_borders: bool = False,
) -> Tuple[List[Optional[np.ndarray]], Optional[Dict[str, Any]]]:
    """Public batched CTC probability extractor aligned 1-to-1 with `crops_gray`."""
    return _infer_probs_batched(
        crops_gray,
        weights_path=weights_path,
        batch_size=batch_size,
        strip_borders=strip_borders,
    )
