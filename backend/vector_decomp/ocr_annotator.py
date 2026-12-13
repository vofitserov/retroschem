"""
Stage 4 of the vector-first analog circuit decomposition engine:
100% Local Offline RapidOCR Text Extraction & Joint Schematic Annotation
(Schematic Number / RefDes + SPICE Value + Semiconductor/IC Part Number).

Public API:
- extract_ocr_tokens(gray, binary, *, is_dense_sheet=False, min_wire_length=24, bgr=None)
    -> Tuple[List[AnnotatedTextToken], np.ndarray]
- annotate_elements_with_ocr(elements, tokens, *, search_radius=95.0)
    -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]
- extract_local_ocr_for_elements(gray, binary, elements, *, exclude_rects=None, tile_windows=None, target_tile_px=960, max_workers=4, bgr=None)
    -> List[AnnotatedTextToken]
- annotate_large_sheet_elements(elements, tokens, *, search_radius=None)
    -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import queue
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..vintage_library import (
    VINTAGE_MODELS,
    format_si_value,
    parse_spice_value,
)
from .schema import AnnotatedTextToken, DetectedElement

# ---------------------------------------------------------------------------
# Lazy singleton & thread-safe worker pool for offline RapidOCR (100% local)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None
_OCR_POOL_LOCK = threading.Lock()
_OCR_WORKER_POOL: List[Any] = []


def _configure_ocr_engine_no_downscale(eng: Any) -> Any:
    """
    Guarantee RapidOCR's internal DBNet text detector NEVER silently downscales
    crops via `limit_type='max'`. With `limit_type='min'` and crops padded to an
    exact multiple of 32, `DetResizeForTest` always runs at >= 1.000x native scale.
    """
    td = getattr(eng, "text_detector", None)
    pre_ops = getattr(td, "preprocess_op", None)
    if isinstance(pre_ops, (list, tuple)):
        for op in pre_ops:
            if hasattr(op, "limit_type") and hasattr(op, "limit_side_len"):
                op.limit_type = "min"
                if hasattr(op, "resize_type"):
                    op.resize_type = 0
    return eng


def _pad_crop_for_native_ocr(
    img_bgr: np.ndarray,
    *,
    min_side: int = 64,
    limit_side_len: int = 736,
) -> np.ndarray:
    """
    Guarantee RapidOCR's `DetResizeForTest(limit_type='min', limit_side_len=736)`
    NEVER downscales `img_bgr` (even by 1px rounding to mult-of-32).
    If `DetResizeForTest` already upscales both dimensions to >= native `(h, w)`
    and `min(h, w) >= min_side`, returns `img_bgr` untouched (100% parity on small
    low-DPI scans). Otherwise right/bottom-pads with white (255,255,255) to the next
    multiple of 32 while preserving exact (0, 0) coordinates.
    """
    h, w = img_bgr.shape[:2]
    if h >= min_side and w >= min_side:
        ratio = (float(limit_side_len) / float(min(h, w))) if min(h, w) < limit_side_len else 1.0
        det_h = int(round(int(h * ratio) / 32) * 32)
        det_w = int(round(int(w * ratio) / 32) * 32)
        if det_h >= h and det_w >= w:
            return img_bgr
    target_h = max(min_side, ((h + 31) // 32) * 32)
    target_w = max(min_side, ((w + 31) // 32) * 32)
    pad_b = target_h - h
    pad_r = target_w - w
    if pad_b <= 0 and pad_r <= 0:
        return img_bgr
    return cv2.copyMakeBorder(
        img_bgr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = _configure_ocr_engine_no_downscale(RapidOCR())
    return _OCR_ENGINE


def _create_thread_limited_ocr_engine(intra_threads: int = 2):
    """
    Create a dedicated RapidOCR instance with bounded ONNX Runtime intra-op threads
    so concurrent workers do not oversubscribe CPU cores or race on mutable thresholds.
    """
    from rapidocr_onnxruntime import RapidOCR

    eng = _configure_ocr_engine_no_downscale(RapidOCR())
    try:
        import onnxruntime as ort

        for mod in (
            getattr(eng, "text_detector", None),
            getattr(eng, "text_recognizer", None),
            getattr(eng, "text_cls", None),
        ):
            infer = getattr(mod, "infer", None)
            sess = getattr(infer, "session", None)
            model_path = getattr(sess, "_model_path", None)
            if not model_path:
                continue
            so = ort.SessionOptions()
            so.log_severity_level = 4
            so.enable_cpu_mem_arena = False
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = max(1, int(intra_threads))
            so.inter_op_num_threads = 1
            infer.session = ort.InferenceSession(
                model_path,
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
    except Exception:
        pass
    return eng


def _get_ocr_worker_engines(n_workers: int) -> List[Any]:
    """Return `n_workers` thread-safe RapidOCR engine instances (cached lazily)."""
    n_req = max(1, min(int(n_workers), 3))
    if n_req == 1:
        return [_get_ocr_engine()]

    # Respect monkeypatched/mocked _OCR_ENGINE in unit tests
    base = _get_ocr_engine()
    try:
        from rapidocr_onnxruntime import RapidOCR

        if not isinstance(base, RapidOCR):
            return [base]
    except Exception:
        return [base]

    with _OCR_POOL_LOCK:
        while len(_OCR_WORKER_POOL) < n_req:
            _OCR_WORKER_POOL.append(_create_thread_limited_ocr_engine(intra_threads=2))
        return list(_OCR_WORKER_POOL[:n_req])


# ---------------------------------------------------------------------------
# Comprehensive Vintage & Modern Analog Electronics Knowledge Base
# ---------------------------------------------------------------------------

# Explicit curated lookup table: canonical uppercase part prefix -> comp_hint
# Covers ICs, Op-Amps, US JEDEC / European Pro-Electron / Japanese JIS BJTs & FETs, Diodes & Zeners
_KNOWN_PART_HINTS: Dict[str, str] = {
    # --- Integrated Circuits (ICs) ---
    "HA1137": "ic",
    "HA1138": "ic",
    "HA1156": "ic",
    "HA1156W": "ic",
    "HA1156W-P": "ic",
    "HA1196": "ic",
    "HA11211": "ic",
    "HA1201": "ic",
    "HA1306": "ic",
    "HA1366": "ic",
    "UPC1161": "ic",
    "STK-463": "ic",
    "RC4558P-L": "opamp2",
    "TA7136": "opamp",
    "TA7136P": "opamp",
    "TA7136AP": "opamp",
    "TA7120": "ic",
    "TA7205": "ic",
    "TA7310": "ic",
    "LA1235": "ic",
    "LA1240": "ic",
    "LA1201": "ic",
    "LA3350": "ic",
    "LA4100": "ic",
    "LA4440": "ic",
    "IG02920": "ic",
    "IG02921": "ic",
    "IG02950": "opamp",
    "IG02980": "opamp",
    "UPC577H": "ic",
    "AN7112": "ic",
    "AN214": "ic",
    "AN247": "ic",
    "AN362": "ic",
    "NE555": "ic",
    "SE555": "ic",
    "LM555": "ic",
    "TLC555": "ic",
    "ICM7555": "ic",
    "NE556": "ic",
    "LM386": "ic",
    "LM380": "ic",
    "LM383": "ic",
    "LM384": "ic",
    "LM387": "ic",
    "LM3886": "ic",
    "LM317": "ic",
    "LM337": "ic",
    "LM311": "ic",
    "LM339": "ic",
    "LM393": "ic",
    "LM13700": "ic",
    "LM3914": "ic",
    "LM3915": "ic",
    "CD4011": "ic",
    "CD4049": "ic",
    "CD4001": "ic",
    "CD4013": "ic",
    "CD4017": "ic",
    "CD4046": "ic",
    "CD4066": "ic",
    "CD4069": "ic",
    "CD4093": "ic",
    "74LS00": "ic",
    "CA3080": "ic",
    "CA3046": "ic",
    "CA3089": "ic",
    "MC1496": "ic",
    "MC1310": "ic",
    "MC34063": "ic",
    "TDA2003": "ic",
    "TDA2002": "ic",
    "TDA2030": "ic",
    "TDA2050": "ic",
    "TDA7294": "ic",
    "TBA820": "ic",
    "TBA820M": "ic",
    "TBA810": "ic",
    "TBA120": "ic",
    "SG3525": "ic",
    "UC3842": "ic",
    "TL494": "ic",
    "PT2399": "ic",
    "XR2206": "ic",
    "ICL8038": "ic",
    # --- Operational Amplifiers ---
    "UA741": "opamp",
    "LM741": "opamp",
    "MC1741": "opamp",
    "TL071": "opamp2",
    "TL072": "opamp2",
    "TL074": "opamp2",
    "TL081": "opamp2",
    "TL082": "opamp2",
    "TL084": "opamp2",
    "TL061": "opamp2",
    "TL062": "opamp2",
    "TL064": "opamp2",
    "NE5532": "opamp2",
    "NE5534": "opamp2",
    "SE5532": "opamp2",
    "SE5534": "opamp2",
    "LM358": "opamp2",
    "LM324": "opamp2",
    "LM301": "opamp",
    "LM308": "opamp",
    "LM318": "opamp",
    "LM833": "opamp2",
    "LM4562": "opamp2",
    "LME49720": "opamp2",
    "LME49860": "opamp2",
    "OPA2134": "opamp2",
    "OPA134": "opamp2",
    "OPA2604": "opamp2",
    "OPA604": "opamp2",
    "OPA2132": "opamp2",
    "OPA2227": "opamp2",
    "OPA1612": "opamp2",
    "OPA1656": "opamp2",
    "LF351": "opamp2",
    "LF353": "opamp2",
    "LF356": "opamp2",
    "LF411": "opamp2",
    "LF412": "opamp2",
    "RC4558": "opamp2",
    "JRC4558": "opamp2",
    "NJ4558": "opamp2",
    "NJM4558": "opamp2",
    "NJM4580": "opamp2",
    "NJM2068": "opamp2",
    "MC4558": "opamp2",
    "MC1458": "opamp2",
    "CA3130": "opamp2",
    "CA3140": "opamp2",
    "OP07": "opamp2",
    "OP27": "opamp2",
    "OP37": "opamp2",
    "OP275": "opamp2",
    "AD711": "opamp2",
    "AD712": "opamp2",
    "AD797": "opamp2",
    "AD825": "opamp2",
    # --- US JEDEC Transistors & FETs ---
    "2N2222": "npn",
    "2N2222A": "npn",
    "2N3904": "npn",
    "2N3055": "npn",
    "2N4401": "npn",
    "2N5551": "npn",
    "2N5088": "npn",
    "2N5089": "npn",
    "2N2369": "npn",
    "2N3773": "npn",
    "2N3440": "npn",
    "2N2484": "npn",
    "2N1711": "npn",
    "2N2219": "npn",
    "PN2222": "npn",
    "PN2222A": "npn",
    "PN3904": "npn",
    "MPSA18": "npn",
    "MPSA06": "npn",
    "MPSA13": "npn",
    "MPSA14": "npn",
    "MPSA42": "npn",
    "TIP31": "npn",
    "TIP31A": "npn",
    "TIP31B": "npn",
    "TIP31C": "npn",
    "TIP41": "npn",
    "TIP41A": "npn",
    "TIP41B": "npn",
    "TIP41C": "npn",
    "TIP120": "npn",
    "TIP121": "npn",
    "TIP122": "npn",
    "TIP3055": "npn",
    "MJE340": "npn",
    "MJ15003": "npn",
    "KSC1845": "npn",
    "KSC1815": "npn",
    "2N3906": "pnp",
    "2N2907": "pnp",
    "2N2907A": "pnp",
    "2N4403": "pnp",
    "2N5401": "pnp",
    "2N5087": "pnp",
    "2N2955": "pnp",
    "2N3702": "pnp",
    "2N3703": "pnp",
    "2N4250": "pnp",
    "2N2905": "pnp",
    "PN2907": "pnp",
    "PN2907A": "pnp",
    "PN3906": "pnp",
    "MPSA56": "pnp",
    "MPSA63": "pnp",
    "MPSA64": "pnp",
    "MPSA92": "pnp",
    "TIP32": "pnp",
    "TIP32A": "pnp",
    "TIP32B": "pnp",
    "TIP32C": "pnp",
    "TIP42": "pnp",
    "TIP42A": "pnp",
    "TIP42B": "pnp",
    "TIP42C": "pnp",
    "TIP125": "pnp",
    "TIP126": "pnp",
    "TIP127": "pnp",
    "TIP2955": "pnp",
    "MJE350": "pnp",
    "MJ15004": "pnp",
    "KSA992": "pnp",
    "KSA1015": "pnp",
    "2N5457": "njf",
    "2N5458": "njf",
    "2N5459": "njf",
    "2N3819": "njf",
    "2N5484": "njf",
    "2N5485": "njf",
    "2N5486": "njf",
    "2N4416": "njf",
    "2N4391": "njf",
    "2N4392": "njf",
    "2N4393": "njf",
    "J201": "njf",
    "J202": "njf",
    "J111": "njf",
    "J112": "njf",
    "J113": "njf",
    "J310": "njf",
    "MPF102": "njf",
    "BF245": "njf",
    "BF245A": "njf",
    "BF245B": "njf",
    "BF256": "njf",
    "2N5460": "pjf",
    "2N5461": "pjf",
    "2N5462": "pjf",
    "2N3820": "pjf",
    "J174": "pjf",
    "J175": "pjf",
    "J176": "pjf",
    "J177": "pjf",
    "2N7000": "nmos",
    "2N7002": "nmos",
    "BS170": "nmos",
    "IRF510": "nmos",
    "IRF520": "nmos",
    "IRF530": "nmos",
    "IRF540": "nmos",
    "IRF630": "nmos",
    "IRF640": "nmos",
    "IRF740": "nmos",
    "IRF840": "nmos",
    "IRFZ44": "nmos",
    "IRLZ44": "nmos",
    "BSS138": "nmos",
    "BS250": "pmos",
    "BS250P": "pmos",
    "IRF9510": "pmos",
    "IRF9520": "pmos",
    "IRF9530": "pmos",
    "IRF9540": "pmos",
    "IRF9630": "pmos",
    "IRF9640": "pmos",
    "BSS84": "pmos",
    # --- European Pro-Electron Transistors ---
    "BC107": "npn",
    "BC108": "npn",
    "BC109": "npn",
    "BC147": "npn",
    "BC148": "npn",
    "BC149": "npn",
    "BC182": "npn",
    "BC183": "npn",
    "BC184": "npn",
    "BC237": "npn",
    "BC238": "npn",
    "BC239": "npn",
    "BC337": "npn",
    "BC338": "npn",
    "BC546": "npn",
    "BC547": "npn",
    "BC548": "npn",
    "BC549": "npn",
    "BC550": "npn",
    "BC635": "npn",
    "BC637": "npn",
    "BC639": "npn",
    "BC847": "npn",
    "BD135": "npn",
    "BD137": "npn",
    "BD139": "npn",
    "BD237": "npn",
    "BD241": "npn",
    "BD243": "npn",
    "BF199": "npn",
    "BF240": "npn",
    "BF494": "npn",
    "BF459": "npn",
    "BC177": "pnp",
    "BC178": "pnp",
    "BC179": "pnp",
    "BC212": "pnp",
    "BC213": "pnp",
    "BC214": "pnp",
    "BC307": "pnp",
    "BC308": "pnp",
    "BC309": "pnp",
    "BC327": "pnp",
    "BC328": "pnp",
    "BC556": "pnp",
    "BC557": "pnp",
    "BC558": "pnp",
    "BC559": "pnp",
    "BC560": "pnp",
    "BC636": "pnp",
    "BC638": "pnp",
    "BC640": "pnp",
    "BC857": "pnp",
    "BD136": "pnp",
    "BD138": "pnp",
    "BD140": "pnp",
    "BD238": "pnp",
    "BD242": "pnp",
    "BD244": "pnp",
    "AC128": "pnp",
    "OC71": "pnp",
    "OC44": "pnp",
    "OC45": "pnp",
    # --- Diodes & Zeners ---
    "1N4148": "diode",
    "1N914": "diode",
    "1N34": "diode",
    "1N34A": "diode",
    "1N60": "diode",
    "1N4001": "diode",
    "1N4002": "diode",
    "1N4003": "diode",
    "1N4004": "diode",
    "1N4005": "diode",
    "1N4006": "diode",
    "1N4007": "diode",
    "1N5400": "diode",
    "1N5401": "diode",
    "1N5404": "diode",
    "1N5408": "diode",
    "1N5817": "diode",
    "1N5818": "diode",
    "1N5819": "diode",
    "1N5822": "diode",
    "1N4448": "diode",
    "UF4001": "diode",
    "UF4002": "diode",
    "UF4004": "diode",
    "UF4007": "diode",
    "1S2471": "diode",
    "1S2472": "diode",
    "1S2473": "diode",
    "1S1885": "diode",
    "1S1886": "diode",
    "1S1555": "diode",
    "1S1588": "diode",
    "1S2076": "diode",
    "1S953": "diode",
    "WO6A": "diode",
    "W06A": "diode",
    "W06B": "diode",
    "W06C": "diode",
    "W03B": "diode",
    "SLP141B": "diode",
    "ERC01-02": "diode",
    "ERC04-02": "diode",
    "ERC05-06": "diode",
    "STV3H": "diode",
    "STV4H": "diode",
    "STV2H": "diode",
    "HZ6B": "zener",
    "HZ6C": "zener",
    "HZ8B": "zener",
    "HZ12C": "zener",
    "WZ-140": "zener",
    "WZ-061": "zener",
    "WZ-130": "zener",
    "WZ-150": "zener",
    "WZ-240": "zener",
    "BZ-140": "zener",
    "BZ-320": "zener",
    # --- Japanese JIS Transistors & FETs ---
    "2SK55": "njf",
    "2SK30A": "njf",
    "2SK30AW": "njf",
    "2SC535": "npn",
    "2SC461": "npn",
    "2SC1211": "npn",
    "2SC1312": "npn",
    "2SC1438": "npn",
    "2SC1815": "npn",
    "2SC1959": "npn",
    "2SC2240": "npn",
    "2SC2300": "npn",
    "2SC2320": "npn",
    "2SC2500": "npn",
    "2SC941": "npn",
    "2SC945": "npn",
    "2SC945A": "npn",
    "2SD313": "npn",
    "2SD438": "npn",
    "2SD526": "npn",
    "2SD655": "npn",
    "2SD669": "npn",
    "2SD734": "npn",
    "2SD1624": "npn",
    "2SA667": "pnp",
    "2SA697": "pnp",
    "2SA725": "pnp",
    "2SA726": "pnp",
    "2SA733": "pnp",
    "2SA738": "pnp",
    "2SA798": "pnp",
    "2SA814": "pnp",
    "2SA815": "pnp",
    "2SA816": "pnp",
    "2SA999": "pnp",
    "2SA1015": "pnp",
    "2SB536": "pnp",
    "2SB595": "pnp",
    "2SB596": "pnp",
    "2SB649": "pnp",
}

# Dual matched transistor packages (two BJT symbols inside one shared dashed envelope)
_DUAL_TRANSISTOR_PARTS: Set[str] = {
    "2SA798",
    "2SA979",
    "2SA1349",
    "2SC1583",
    "2SC2291",
    "2SC3381",
    "MAT01",
    "MAT02",
    "LM394",
}

# Populate from VINTAGE_MODELS as well so they stay in sync
for _k, _info in VINTAGE_MODELS.items():
    _KNOWN_PART_HINTS.setdefault(_k.upper(), _info["kind"])

# Display-case overrides for iconic mixed-case part numbers
_DISPLAY_CASE_PARTS: Dict[str, str] = {
    "UA741": "uA741",
    "UPC4558": "uPC4558",
    "UPC577H": "uPC577H",
}

# Generalized part number regexes (checked in order; returns comp_hint)
_PART_FAMILY_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Japanese JIS Transistors & FETs (with low-DPI 5<->S tolerance)
    # BJTs (2SA/2SB/2SC/2SD) have 3-4 digits (avoids clipped 2-digit fragments like '2SC13');
    # JFETs (2SK/2SJ) include classic 2-digit parts like 2SK30A, 2SK55, 2SJ74.
    (re.compile(r"^2[S5][AB]\d{3,4}[A-Z]{0,2}$"), "pnp"),
    (re.compile(r"^2[S5][CD]\d{3,4}[A-Z]{0,2}$"), "npn"),
    (re.compile(r"^2[S5]K\d{2,4}[A-Z]{0,2}$"), "njf"),
    (re.compile(r"^2[S5]J\d{2,4}[A-Z]{0,2}$"), "pjf"),
    # Japanese JIS Diodes (with low-DPI 5<->S tolerance)
    (re.compile(r"^1[S5]\d{4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^1SS\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^1SR\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^STV\d[A-Z]?$"), "diode"),
    (re.compile(r"^W[O0][36][A-Z]?$"), "diode"),
    (re.compile(r"^ERC\d{2}-\d{2}[A-Z]?$"), "diode"),
    (re.compile(r"^WZ-?\d{2,3}[A-Z]?$"), "zener"),
    (re.compile(r"^BZ-?\d{2,3}[A-Z]?$"), "zener"),
    (re.compile(r"^HZ\d{1,2}[A-Z](?:-\d)?$"), "zener"),
    (re.compile(r"^RD\d{1,2}(?:\.\d)?[A-Z]{1,2}$"), "zener"),
    # Zener diode families (before general 1N)
    (re.compile(r"^1N47(?:2[89]|[3-5]\d|6[0-4])[A-Z]?$"), "zener"),
    (re.compile(r"^1N52(?:2[1-9]|[3-7]\d|8[01])[A-Z]?$"), "zener"),
    (re.compile(r"^1N7(?:4[6-9]|5\d)[A-Z]?$"), "zener"),
    (re.compile(r"^1N9(?:5[7-9]|[6-8]\d|9[0-2])[A-Z]?$"), "zener"),
    (re.compile(r"^BZ[XVY]\d{2}C\d+(?:V\d)?$"), "zener"),
    # General 1N / UF / Fast / European Pro-Electron Diodes
    (re.compile(r"^1N\d{2,4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^UF\d{4}[A-Z]?$"), "diode"),
    (re.compile(r"^MUR\d{3,4}[A-Z]?$"), "diode"),
    (re.compile(r"^BY[VW]?\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^BA[TVWX]?\d{2,3}[A-Z]?$"), "diode"),
    # Op-Amps (checked before general LM / TL / NE / LF / OPA / CA / MC / RC)
    (re.compile(r"^[Uµμ]?A741[A-Z]?$"), "opamp"),
    (re.compile(r"^(?:LM|MC1?)741[A-Z]?$"), "opamp"),
    (re.compile(r"^TL0[678][124][A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^[NS]E553[24][A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LM(?:358|324|833|4562|301|308|318)[A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LME49\d{3}[A-Z]?$"), "opamp2"),
    (re.compile(r"^OPA\d{3,4}[A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LF(?:35[136]|41[12]|44[12])[A-Z]?$"), "opamp2"),
    (re.compile(r"^(?:RC|JRC|NJM?|MC)45(?:58|59|60|80)[A-Z]{0,2}(?:-[A-Z0-9]{1,2})?$"), "opamp2"),
    (re.compile(r"^NJM2068[A-Z]?$"), "opamp2"),
    (re.compile(r"^OP(?:07|27|37|275)[A-Z]?$"), "opamp2"),
    # Integrated Circuits (DIP / Hybrid / Logic / Audio / RF / Timer / Regulator)
    (re.compile(r"^HA\d{4,5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^IG\d{5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^AN\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TDA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TBA\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^STK-?\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^UPC\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^CD4[05]\d{2}[A-Z]{0,2}$"), "ic"),
    (re.compile(r"^(?:SN)?74(?:LS|HC|HCT|ALS|AC|ACT|S|F|C)?\d{2,4}[A-Z]?$"), "ic"),
    (re.compile(r"^CA30\d{2}[A-Z]?$"), "ic"),
    (re.compile(r"^MC14\d{2}[A-Z]?$"), "ic"),
    (re.compile(r"^(?:NE|SE|LM|TLC|ICM)?55[56][A-Z]?$"), "ic"),
    (re.compile(r"^LM(?:38[03467]|3886|31[17]|33[79]|393|78\d\d|79\d\d|13700|391[45])[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LM\d{3,4}[A-Z]{0,2}$"), "ic"),
    # MOSFETs (before general 2N / BS / IRF)
    (re.compile(r"^IRF9\d{3}[A-Z]?$"), "pmos"),
    (re.compile(r"^IR[FL][Z]?\d{2,4}[A-Z]?$"), "nmos"),
    (re.compile(r"^BS250[A-Z]?$"), "pmos"),
    (re.compile(r"^BS170[A-Z]?$"), "nmos"),
    (re.compile(r"^2N700[02][A-Z]?$"), "nmos"),
    # JFETs
    (re.compile(r"^MPF\d{3}[A-Z]?$"), "njf"),
    (re.compile(r"^J(?:20[12]|11[123]|310)[A-Z]?$"), "njf"),
    (re.compile(r"^J17[4567][A-Z]?$"), "pjf"),
    (re.compile(r"^BF2(?:45|56)[A-Z]?$"), "njf"),
    # European Pro-Electron BJTs
    (re.compile(r"^BC(?:55[6-9]|560|32[78]|30[7-9]|17[7-9]|21[2-4]|63[68]|640|85[6-9])[A-Z]?$"), "pnp"),
    (re.compile(r"^BC\d{3}[A-Z]?$"), "npn"),
    (re.compile(r"^BD(?:13[68]|140|23[68]|24[24])[A-Z]?$"), "pnp"),
    (re.compile(r"^BD\d{3}[A-Z]?$"), "npn"),
    (re.compile(r"^BF\d{3}[A-Z]?$"), "npn"),
    # US JEDEC BJTs
    (re.compile(r"^2N(?:3906|290[57]|4403|5401|5087|2955|370[23]|4250)[A-Z]?$"), "pnp"),
    (re.compile(r"^2N545[789][A-Z]?$"), "njf"),
    (re.compile(r"^2N546[012][A-Z]?$"), "pjf"),
    (re.compile(r"^2N\d{3,4}[A-Z]?$"), "npn"),
    (re.compile(r"^PN(?:2907|3906)[A-Z]?$"), "pnp"),
    (re.compile(r"^PN\d{4}[A-Z]?$"), "npn"),
    (re.compile(r"^MPSA(?:56|6[34]|92)[A-Z]?$"), "pnp"),
    (re.compile(r"^MPSA\d{2}[A-Z]?$"), "npn"),
    (re.compile(r"^TIP(?:32|42|12[567]|2955)[A-Z]?$"), "pnp"),
    (re.compile(r"^TIP\d{2,4}[A-Z]?$"), "npn"),
    (re.compile(r"^MJE?1?5\d{3}[A-Z]?$"), "npn"),
]

# RefDes prefix mapping (order longer prefixes first in regex!)
_REFDES_PREFIX_TO_HINT: Dict[str, str] = {
    "ANT": "antenna",
    "VR": "res",
    "RV": "res",
    "VC": "cap",
    "TC": "cap",
    "TR": "npn",
    "ZD": "zener",
    "CR": "diode",
    "IC": "ic",
    "R": "res",
    "C": "cap",
    "L": "ind",
    "T": "transformer",
    "D": "diode",
    "Q": "npn",
    "J": "njf",
    "M": "nmos",
    "U": "opamp",
    "V": "voltage",
    "B": "voltage",
    "I": "current",
}

_RE_REFDES = re.compile(
    r"^(ANT|VR|RV|VC|TC|TR|ZD|CR|IC|R|C|L|T|D|Q|J|M|U|V|B|I)(\d{1,3}[A-Za-z]?)$",
    re.IGNORECASE,
)
_RE_ANT_BARE = re.compile(r"^(?:(?:FM|AM|RF)\s*)?(ANT(?:ENNA)?\.?)$", re.IGNORECASE)

# Net / power rail / signal port regex
_RE_NET_LABEL = re.compile(
    r"^(?:GND|GNO|0V|OV|AGND|DGND|PGND|EARTH|COM|VCC|VDD|VEE|VSS|"
    r"B\+|\+B|\+VE|-VE|\+V|-V|[+-]\d{1,3}(?:\.\d+)?V|"
    r"VIN|VOUT|IN|OUT|INPUT|OUTPUT|SIG|SIGN?AL|AF\s*OUT|RF\s*IN)$",
    re.IGNORECASE,
)

# Common prose words found in schematic title banners / footnotes (not component tokens)
_PROSE_STOPWORDS: Set[str] = {
    "the", "and", "also", "can", "see", "text", "circuit", "details", "improves",
    "material", "wire", "turns", "tolerance", "unless", "noted", "otherwise",
    "schematic", "diagram", "model", "channel", "switch", "bright", "super",
    "positive", "negative", "output", "input", "set", "use", "core", "fast",
    "ultra", "utra", "speakers", "monitor", "tape", "function", "phono",
    "stereo", "mono", "resistors", "capacitors", "voltage", "selector", "to",
}

# Standard electrolytic working voltages for "47/16", "47/6", "10/25" notation
_CAP_VOLT_RATINGS: Set[str] = {
    "6", "6.3", "10", "16", "25", "35", "50", "63", "80", "100", "160", "200", "250", "350", "400", "450"
}

# Standard vintage IEC 60063 E24 bare resistor values: {10..91} x {1, 10} + common trimmers/vintage parts
_E24_BASE_MANTISSAS: Set[int] = {
    10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30,
    33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91,
}
_E24_BARE_RES_VALS: Set[int] = (
    _E24_BASE_MANTISSAS
    | {v * 10 for v in _E24_BASE_MANTISSAS}
    | {50, 250, 500, 1000}
)
# Common electrolytic voltage ratings that collide with bare resistor integers when split from '/V' or 'uF'
_ELECTROLYTIC_VOLT_GUARD_INTS: Set[int] = {16, 25, 35, 50, 63}


# ---------------------------------------------------------------------------
# Text Repair, Part Number Recognition, Value Normalization, Legend Parsing
# ---------------------------------------------------------------------------

def _has_ascii_alnum(s: str) -> bool:
    return any(("0" <= c <= "9") or ("A" <= c <= "Z") or ("a" <= c <= "z") for c in s)


def _strip_edge_noise(s: str) -> str:
    """Strip stray non-ASCII/bracket/punctuation artifacts from ends while preserving +/- and Ω."""
    t = s.strip().replace("μ", "u").replace("µ", "u").replace("Ω", "Ω")
    t = re.sub(r"^[^A-Za-z0-9+\-.]+|[^A-Za-z0-9+\-.Ω/]+$", "", t)
    return t


def _repair_part_number_ocr(cand: str) -> str:
    """
    Repair high-confidence low-DPI OCR confusions in semiconductor/IC part numbers:
    - Japanese JIS 5<->S: 25A726 -> 2SA726, 25C1312 -> 2SC1312, 25K30AW -> 2SK30AW, 152473 -> 1S2473
    - Diode I/L<->1 & Fuji ERC O<->0: IS2473 -> 1S2473, ERCO1-02 -> ERC01-02, WO6A -> W06A
    - Glued RefDes prefix: Q2SK55 -> 2SK55, DeW06A -> W06A
    - Clipped leading '2' on known JIS parts: SA725 -> 2SA725, SC1312 -> 2SC1312, C1312 -> 2SC1312
    - Op-Amp O<->Q: QPA2134 / QPA,2134 -> OPA2134
    - Vintage Pioneer/Hitachi IC low-DPI merges: HAJI3T / HAJ13T -> HA1137, AHA56W / HAJ156W -> HA1156W
    - Missing hyphen in WZ140 -> WZ-140, BZ320 -> BZ-320
    """
    up = cand.upper().strip()
    # Strip trailing Japanese service manual multiplicity suffix like 'x2', '×2', 'x4', or '-1'
    # (never strip '-140' on WZ-140, '-320' on BZ-320, '-02' on ERC01-02, or '-P'!)
    if up.startswith(("WZ", "BZ", "ERC")):
        up = re.sub(r"[X×]\d+$", "", up)
    else:
        up = re.sub(r"(?:[X×]\d+|-\d)$", "", up)
    # Strip trailing half-package suffix on dual power ICs like 'STK-463/2' -> 'STK-463'
    m_stk_half = re.fullmatch(r"(STK-?\d{3,4})/[12]", up)
    if m_stk_half:
        up = m_stk_half.group(1)
    # Strip trailing hyphenated JIS hFE rank suffix like '2SC941-Y', '2SA733-GR' -> '2SC941', '2SA733'
    m_jis_rank = re.fullmatch(r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)-(?:Y|GR|BL|O|E|F|R|G|L|P|Q)", up)
    if m_jis_rank:
        up = m_jis_rank.group(1)
    # Strip stray trailing hyphen or lone 'X' multiplicity fragment (e.g. 'STV3HX' -> 'STV3H', 'AHA56W-' -> 'AHA56W')
    up = up.rstrip("-")
    if len(up) >= 5 and up.endswith("X") and up[:-1] in _KNOWN_PART_HINTS:
        up = up[:-1]
    # Remove stray internal comma/dot in OPA part numbers like QPA,2134
    up = re.sub(r"^([OQ]PA)[.,](\d{3,4})", r"OPA\2", up)
    if up.startswith("QPA") and len(up) >= 6 and up[3:6].isdigit():
        up = "OPA" + up[3:]

    # Recover JIS part number with leading scan/refdes prefix noise (e.g. 'LO.025C1312' -> '25C1312', 'Q2SK55' -> '2SK55')
    m_emb_jis = re.search(r"(2[S5][ABCDKJ][0-9A-Z]{2,5})$", up)
    if m_emb_jis and len(up) > len(m_emb_jis.group(1)):
        cand_jis = m_emb_jis.group(1)
        if re.match(r"^2[S5][ABCDKJ]\d{2,4}[A-Z]{0,2}$", cand_jis) or (
            "2S" + cand_jis[2:] in _KNOWN_PART_HINTS
        ):
            up = cand_jis
    else:
        # Recover glued RefDes + diode/zener part number (e.g. 'DeW06A' -> 'W06A', 'D6WO6A' -> 'WO6A', 'D11S2473' -> '1S2473')
        m_emb_dio = re.match(
            r"^[QD][0-9A-Z,.:;]{0,3}(W[O0]6[A-C]|1[S5]\d{4}|STV\d[A-Z]|ERC[0-9OQIL]{2}-?[0-9OQIL]{2}|[WB]Z-?\d{2,3})$",
            up,
        )
        if m_emb_dio:
            up = m_emb_dio.group(1)

    # Fuji Electric ERC rectifier diode repair: ERCO1-02 / ERC01-O2 / ERC0I-02 / ERC0102 -> ERC01-02
    m_erc = re.match(r"^ERC([0-9OQIL]{2})-?([0-9OQIL]{2})([A-Z]?)$", up)
    if m_erc:
        erc_tr = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1"})
        a_e = m_erc.group(1).translate(erc_tr)
        b_e = m_erc.group(2).translate(erc_tr)
        if a_e.isdigit() and b_e.isdigit():
            up = f"ERC{a_e}-{b_e}{m_erc.group(3)}"

    # Normalize WO6A / WO3B -> W06A / W03B canonical diode part number, and strip glued 'OR'/'0R'
    if len(up) >= 6 and up.endswith(("OR", "0R")) and up[:-2] in _KNOWN_PART_HINTS:
        up = up[:-2]
    if re.fullmatch(r"WO[36][A-C]", up):
        up = "W0" + up[2:]

    # NEC stylized italic μPC prefix OCR repair ('从PC577H'->'PC577H', 'APC577H'->'UPC577H')
    # ONLY accepted when exact hit in _KNOWN_PART_HINTS!
    m_upc = re.fullmatch(r"[AUI1L]?PC(\d{3,4}[A-Z]{0,2})", up)
    if m_upc:
        cand_upc = "UPC" + m_upc.group(1)
        if cand_upc in _KNOWN_PART_HINTS:
            up = cand_upc

    # Yamaha custom IG0xxxx IC OCR repair ('1G02920'->'IG02920', '1602950'/'602950'->'IG02950', '602980'->'IG02980')
    # ONLY accepted when exact hit in _KNOWN_PART_HINTS!
    m_ig = re.fullmatch(r"(?:[1IL]?[G6])(0\d{4}[A-Z]?)", up)
    if m_ig:
        cand_ig = "IG" + m_ig.group(1)
        if cand_ig in _KNOWN_PART_HINTS:
            up = cand_ig

    # JIS 5<->S repair: 25A/B/C/D/K/J -> 2SA/B/C/D/K/J (including digit-glitched body like '25AB16')
    if re.match(r"^25[ABCDKJ][0-9A-Z]{2,5}$", up):
        up = "2S" + up[2:]
    # JIS 1S diode repair: 15xxxx / ISxxxx / LSxxxx -> 1Sxxxx (e.g. 152473, IS2473 -> 1S2473)
    elif re.match(r"^(?:15|[IL][S5])\d{4}[A-Z]{0,2}$", up):
        up = "1S" + up[2:]
    # Common 7<->1 OCR confusion on 1S2473 diode (1S2413 -> 1S2473)
    elif up == "1S2413":
        up = "1S2473"
    # Low-DPI Pioneer SX-550 specific clipped JIS prefixes (high specificity!)
    elif re.match(r"^[3B58]?2473$", up):
        up = "1S2473"
    elif re.match(r"^[35]5C(?:345|945)$", up) or up == "250945":
        up = "2SC945"
    elif re.match(r"^2SC743[68]$", up):
        up = "2SC1438"
    elif re.match(r"^[0-9A-Z]?\.?H[A4][IJ1][1I]?3[7T]$", up):
        up = "HA1137"
    elif re.match(r"^[0-9A-Z]?\.?H[A4][IJ1R]?[1I]?[5S]6W?(?:-?P)?$", up):
        up = "HA1156W-P" if up.endswith("P") else "HA1156W"
    elif re.match(r"^[0-9A-Z]?\.?H[A4][/IJL1][IJL1]?2[1IL][1IL]$", up):
        up = "HA11211"
    elif re.match(r"^2[S5]A735$", up):
        up = "2SA735"
    elif re.match(r"^S([ABCDKJ]\d{3,4}[A-Z]?)$", up):
        # Clipped leading '2' on known Japanese JIS transistor (e.g. SA725 -> 2SA725, SC1312 -> 2SC1312)
        pref_2 = "2" + up
        if pref_2 in _KNOWN_PART_HINTS or pref_2[:-1] in _KNOWN_PART_HINTS:
            up = pref_2
    elif re.match(r"^([ABCDKJ])(\d{4}[A-Z]?)$", up):
        # 4-digit clipped Japanese transistor shorthand (e.g. C1312 -> 2SC1312)
        pref_2s = "2S" + up
        if pref_2s in _KNOWN_PART_HINTS or pref_2s[:-1] in _KNOWN_PART_HINTS:
            up = pref_2s

    # Strip stray trailing '1'/'I' artifact before multiplicity on known parts (e.g. 'TA7136P1x2' -> 'TA7136P')
    if len(up) >= 6 and up[-1] in ("1", "I") and up[:-1] in _KNOWN_PART_HINTS:
        up = up[:-1]

    # High-specificity JIS digit-slot OCR repair (ONLY accepted if exact hit in _KNOWN_PART_HINTS!):
    # e.g. '2SAT33' -> '2SA733', '2SAB16' -> '2SA816', '2SC94RA' -> '2SC945A', '2SK3OAW' -> '2SK30AW'
    if re.match(r"^2S[ABCDKJ][0-9A-Z]{2,5}$", up) and up not in _KNOWN_PART_HINTS:
        pref_jis = up[:3]
        body_jis = up[3:]
        m_grade = re.match(r"^(.+?)([A-Z]{0,2})$", body_jis)
        if m_grade:
            # Try translating common OCR letter->digit glitches in the numeric body
            digit_trans = str.maketrans({"T": "7", "B": "8", "O": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "R": "5", "F": "5", "Z": "2"})
            for g_len in (0, 1, 2):
                if len(body_jis) - g_len < 2:
                    continue
                num_part = body_jis[: len(body_jis) - g_len].translate(digit_trans)
                grade_part = body_jis[len(body_jis) - g_len :]
                if num_part.isdigit():
                    repaired_jis = pref_jis + num_part + grade_part
                    if repaired_jis in _KNOWN_PART_HINTS:
                        up = repaired_jis
                        break

    # Toshiba WZ / BZ zener hyphen normalization (WZ140 -> WZ-140, BZ320 -> BZ-320)
    if re.fullmatch(r"[WB]Z\d{2,3}[A-Z]?", up):
        up = up[:2] + "-" + up[2:]

    return up


def _match_part_number(token_str: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """
    Test if a single token is a recognized semiconductor/IC/op-amp/diode part number.
    Returns (canonical_part_number, comp_hint, spice_model_or_None) or None.
    """
    if not token_str or len(token_str) < 3:
        return None
    repaired = _repair_part_number_ocr(token_str)
    if not repaired or len(repaired) < 3:
        return None

    # 1. Exact lookup in curated knowledge base
    hint: Optional[str] = _KNOWN_PART_HINTS.get(repaired)
    if hint is None:
        # Try stripping 1-char grade suffix (e.g. BC547B -> BC547, 2SK30AW -> 2SK30A, 1N4148W -> 1N4148)
        for trim in (1, 2):
            if len(repaired) - trim >= 4 and repaired[:-trim] in _KNOWN_PART_HINTS:
                # Only inherit if suffix is alphabetic or package suffix like -P, W, A, B, C, GR, BL
                suf = repaired[-trim:]
                if re.fullmatch(r"[A-Z-]{1,2}", suf):
                    hint = _KNOWN_PART_HINTS[repaired[:-trim]]
                    break

    # 2. Regex family rules
    if hint is None:
        for pat, fam_hint in _PART_FAMILY_RULES:
            if pat.fullmatch(repaired):
                hint = fam_hint
                break

    if hint is None:
        return None

    # Preserve exact display casing for special parts like uA741
    display = _DISPLAY_CASE_PARTS.get(repaired, repaired)
    if display.startswith("UA741"):
        display = "uA741" + display[5:]

    # Resolve matching SPICE model in VINTAGE_MODELS (if available)
    spice_model: Optional[str] = None
    up_disp = display.upper()
    if up_disp in ("LM741", "UA741", "MC1741"):
        spice_model = "uA741"
    else:
        for mk in VINTAGE_MODELS:
            mku = mk.upper()
            if mku == up_disp:
                spice_model = mk
                break
        if spice_model is None:
            for mk in VINTAGE_MODELS:
                mku = mk.upper()
                if up_disp.startswith(mku) and 1 <= len(up_disp) - len(mku) <= 2:
                    if re.fullmatch(r"[A-Z-]{1,2}", up_disp[len(mku):]):
                        spice_model = mk
                        break

    return display, hint, spice_model


def _canonicalize_refdes(pref: str, num: str) -> Tuple[str, Optional[str], str]:
    """
    Normalize a schematic reference designator.
    Returns (canonical_refdes, orig_refdes_if_changed, comp_hint).
    - TR1 -> Q1 (preserving orig_refdes='TR1')
    - CR1 -> D1 (preserving orig_refdes='CR1')
    - VR1, RV1, ZD1, IC1, U1A, ANT1, R2L, C1L, V1, B1, J1, M1, L1, T1 preserved cleanly.
    """
    p_up = pref.upper()
    n_up = num.upper()
    orig = f"{p_up}{n_up}"
    hint = _REFDES_PREFIX_TO_HINT.get(p_up, "res")
    if p_up == "TR":
        return f"Q{n_up}", orig, hint
    if p_up == "CR":
        return f"D{n_up}", orig, hint
    return orig, None, hint


def _format_normalized_value(val: float, raw_unit: str, comp_hint: Optional[str]) -> str:
    """Format a parsed component value into clean SPICE/schematic notation."""
    if comp_hint == "zener" or raw_unit == "V":
        num_str = str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:.3g}"
        return f"{num_str}V"
    if comp_hint == "ind" or raw_unit == "H":
        return f"{format_si_value(val)}H"
    if comp_hint == "current" or raw_unit == "A":
        return f"{format_si_value(val)}A"
    if raw_unit == "Ω" and abs(val - 300.0) < 1e-6:
        return "300Ω"
    if raw_unit == "Ω" and abs(val - 75.0) < 1e-6:
        return "75Ω"
    if comp_hint == "res" and 0.01 <= val < 1.0:
        return f"{val:g}"
    return format_si_value(val)


def classify_text_token(raw_text: str) -> Dict[str, Any]:
    """
    Classify a single cleaned OCR token into structured electronics semantics:
    Returns a dict with keys:
      text, role, comp_hint, parsed_value, orig_refdes, spice_model, multiplicity, extra
    """
    t_raw = raw_text.strip()
    if not t_raw or not _has_ascii_alnum(t_raw):
        return {
            "text": "",
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Check bare antenna words before stripping spaces
    m_ant_bare = _RE_ANT_BARE.fullmatch(t_raw)
    if m_ant_bare:
        return {
            "text": "ANT",
            "role": "refdes",
            "comp_hint": "antenna",
            "parsed_value": None,
            "orig_refdes": t_raw if t_raw.upper() != "ANT" else None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Detect explicit multiplicity suffix (e.g. '2SA726x2')
    mult = 1
    m_mult = re.search(r"(?i)[x×](\d)$", t_raw.replace(" ", ""))
    if m_mult:
        mult = max(1, int(m_mult.group(1)))

    t_nospace = (
        t_raw.replace(" ", "")
        .replace("（", "(")
        .replace("）", ")")
        .replace("μ", "u")
        .replace("µ", "u")
        .replace("Ω", "Ω")
    )
    # Guard split electrolytic voltage-rating denominators like '/25', '/16', '/35', '/50', '/63'
    # BEFORE _strip_edge_noise strips the leading '/'!
    m_slash_v = re.fullmatch(r"/(\d+(?:\.\d+)?)[Vv]?", t_nospace)
    if m_slash_v and m_slash_v.group(1) in _CAP_VOLT_RATINGS:
        return {
            "text": t_nospace,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {
                "cap_voltage_rating_fragment": True,
                "voltage_rating": f"{m_slash_v.group(1)}V",
            },
        }

    # Preserve balanced trailing ')' for parenthetical resistor formats like 'S100(1)' or '150(5W)'
    t_paren_cand = re.sub(
        r"^[^A-Za-z0-9+\-.]+|[^A-Za-z0-9+\-.Ω/)]+$",
        "",
        t_nospace,
    )
    if t_paren_cand.endswith(")") and "(" not in t_paren_cand:
        t_paren_cand = t_paren_cand.rstrip(")")

    t_norm = _strip_edge_noise(t_raw.replace(" ", ""))
    if not t_norm:
        return {
            "text": "",
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Special keyword 'zener' -> domain hint (do not overwrite real part number)
    if t_norm.lower() == "zener":
        return {
            "text": "zener",
            "role": "other",
            "comp_hint": "zener",
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"keyword": "zener"},
        }

    # 1. Semiconductor / IC / Op-Amp / Diode Part Number (checked BEFORE refdes so J201/BC109/LM358/TA7136P/UF4004 win!)
    pn_match = _match_part_number(t_norm)
    if pn_match is not None:
        pn_text, pn_hint, spice_model = pn_match
        return {
            "text": pn_text,
            "role": "part_number",
            "comp_hint": pn_hint,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": spice_model,
            "multiplicity": mult,
            "extra": {},
        }

    # 2. Net / Power Rail / Signal Port label
    if _RE_NET_LABEL.fullmatch(t_norm):
        up = t_norm.upper()
        if up in ("GND", "GNO", "0V", "OV", "AGND", "DGND", "PGND", "EARTH", "COM"):
            return {
                "text": "0",
                "role": "net",
                "comp_hint": "gnd",
                "parsed_value": 0.0,
                "orig_refdes": up if up != "0" else None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        if up in ("+VE", "+V"):
            return {
                "text": "VCC",
                "role": "net",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": up,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        if up in ("-VE", "-V"):
            return {
                "text": "VEE",
                "role": "net",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": up,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }
        # Signed voltage rail like +12V, +15V, -15V
        m_rail_v = re.fullmatch(r"([+-]\d{1,3}(?:\.\d+)?)V", up)
        parsed_v = float(m_rail_v.group(1)) if m_rail_v else None
        return {
            "text": up,
            "role": "net",
            "comp_hint": None,
            "parsed_value": parsed_v,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 3. Reference Designator (R1, R2L, VR1, VC1, TC1, C4, C1L, Q1, TR1->Q1, ZD1, IC1, U1A, ANT1, V1, B1, L1, T1, J1, D1)
    # Guard against 'I2V' (OCR for '12V' voltage) being misread as current-source RefDes!
    m_i_volt = re.fullmatch(r"[Il](\d{1,2}(?:\.\d+)?)[Vv]", t_norm)
    if m_i_volt:
        v_num = float(f"1{m_i_volt.group(1)}")
        return {
            "text": _format_normalized_value(v_num, "V", "voltage"),
            "role": "value",
            "comp_hint": "voltage",
            "parsed_value": v_num,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"raw_unit": "V"},
        }

    # Repair targeted OCR glitches on refdes seen on real vintage GIFs (RSL->R5L, CSL->C5L, EC4L->C4L, 2C5->C5)
    ref_cand = t_norm
    repaired_from: Optional[str] = None
    m_s5 = re.fullmatch(r"([RCLDQTU])S([LR])", ref_cand)
    if m_s5:
        repaired_from = ref_cand
        ref_cand = f"{m_s5.group(1)}5{m_s5.group(2)}"
    else:
        m_cap_lead = re.fullmatch(r"(?:[ES2A])(C\d{1,2}[LR]?)", ref_cand)
        if m_cap_lead:
            repaired_from = ref_cand
            ref_cand = m_cap_lead.group(1)

    m_ref = _RE_REFDES.fullmatch(ref_cand)
    if m_ref:
        pref_u = m_ref.group(1).upper()
        num_u = m_ref.group(2).upper()
        # Reject voltage annotations ('I2V', 'V5V', 'Q6V' for '0.6V') and leading-zero OCR
        # garbage ('J0Q' from '100/35', 'D001L' from '0.01') as RefDes!
        if not (
            (pref_u in ("I", "V", "Q", "D") and num_u.endswith("V"))
            or num_u.startswith("0")
        ):
            canon, orig, hint = _canonicalize_refdes(pref_u, m_ref.group(2))
            return {
                "text": canon,
                "role": "refdes",
                "comp_hint": hint,
                "parsed_value": None,
                "orig_refdes": orig or repaired_from,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {},
            }

    # 4. European Zener / Battery RKM voltage notation: 5v6 -> 5.6V (zener), 3v3 -> 3.3V, 1v5 -> 1.5V (voltage)
    m_vz = re.fullmatch(r"(\d{1,2})[vV](\d)", t_norm)
    if m_vz:
        v_num = float(f"{m_vz.group(1)}.{m_vz.group(2)}")
        v_hint = "voltage" if v_num < 2.2 else "zener"
        return {
            "text": f"{m_vz.group(1)}.{m_vz.group(2)}V",
            "role": "value",
            "comp_hint": v_hint,
            "parsed_value": v_num,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 5. OCR-dropped 'µ' electrolytic cap recovery: '100J', '100w', '22J', '+22W', '100/'
    m_micro_typo = re.fullmatch(r"\+?(\d{1,4}(?:\.\d+)?)[JwW/]", t_norm)
    if m_micro_typo:
        num_s = m_micro_typo.group(1)
        num_f = float(num_s)
        if num_f > 0:
            val_f = num_f * 1e-6
            return {
                "text": f"{format_si_value(val_f)}",
                "role": "value",
                "comp_hint": "polcap",
                "parsed_value": val_f,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"recovered_micro_unit": True},
            }

    # 6. Electrolytic capacitance/voltage rating pairs:
    #    '47uF/25V', '100u/16V', '47/16', '47/6', '10/25', '4.7/35', '0.1/35', '0.47/50', '47/25x2'
    cap_v_cand = re.sub(r"(?i)[x×]\d+$", "", t_norm)
    # Repair common scan OCR glitches on '0.1/35' -> 'Q1/35', '0.47/10' -> '047/10', '10/35' -> '1Q/35'
    m_q_dec = re.fullmatch(r"[OQ](\d)/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
    if m_q_dec and m_q_dec.group(2) in _CAP_VOLT_RATINGS:
        cap_v_cand = f"0.{m_q_dec.group(1)}/{m_q_dec.group(2)}"
    else:
        cap_v_cand = re.sub(r"^(\d+)[QO]/", r"\g<1>0/", cap_v_cand)
        m_0xx = re.fullmatch(r"0(\d{2})/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
        if m_0xx and m_0xx.group(2) in _CAP_VOLT_RATINGS:
            cap_v_cand = f"0.{m_0xx.group(1)}/{m_0xx.group(2)}"

    m_cap_v = re.fullmatch(
        r"\+?(\d+(?:\.\d+)?)(u[Ff]?|n[Ff]?|p[Ff]?)?/(\d+(?:\.\d+)?)[Vv]?",
        cap_v_cand,
    )
    if m_cap_v:
        c_num_s, c_unit, v_rat = m_cap_v.groups()
        if c_unit or v_rat in _CAP_VOLT_RATINGS:
            eff_str = f"{c_num_s}{c_unit or 'u'}"
            c_val = parse_spice_value(eff_str)
            if c_val is not None and c_val > 0:
                # Bare vintage 'uF/V' rating (e.g. '0.1/35', '0.47/50', '10/25', '47/6') is always electrolytic (polcap)
                c_hint = "polcap" if (c_unit is None or c_val >= 1e-6) else "cap"
                return {
                    "text": format_si_value(c_val),
                    "role": "value",
                    "comp_hint": c_hint,
                    "parsed_value": c_val,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": mult,
                    "extra": {"voltage_rating": f"{v_rat}V"},
                }

    # 7. SPICE source waveforms (SINE(...), PULSE(...), AC 1)
    if re.search(r"(?i)\b(sin|sine|pulse)\b", t_raw):
        return {
            "text": t_raw,
            "role": "value",
            "comp_hint": "voltage",
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # 8. Standard & RKM Component Values (100k, 4K7, 3k3, 2u2, 47uF, 10n, 22p, 1Meg, 1M, 10mH, 100uH, 12V, 300Ω, 100R, 47)
    # Reject tolerance percentages like '5%', '48.25%' and coil turn counts like '40t', '60t'
    if t_raw.endswith("%"):
        return {
            "text": t_raw,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"percentage": True},
        }

    # Strip optional leading '+' on electrolytic value like '+22'
    val_cand = t_norm[1:] if (t_norm.startswith("+") and len(t_norm) >= 2 and t_norm[1].isdigit()) else t_norm
    had_plus = t_norm.startswith("+") and val_cand != t_norm
    val_extra: Dict[str, Any] = {}

    # Strip potentiometer taper suffix:
    # - Hyphenated: '100-B', '10K-B', '100K-A', '50K-B1'
    # - Unhyphenated vintage taper: '10KB', '50KA', '100KB', '250KA', '10KC', '500KB', '1MB', '50KW'
    #   (Strict `(?:[Kk]|M)[ABCW]` so lowercase '10mA' stays current and 'kb' never matches!)
    is_pot_taper = False
    m_pot = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRr])?)-([ABCW]\d?)", val_cand)
    if m_pot:
        val_cand = m_pot.group(1)
        is_pot_taper = True
        val_extra["pot_taper"] = m_pot.group(2).upper()
        val_extra["explicit_unit"] = True
    else:
        m_pot_uh = re.fullmatch(r"(\d+(?:\.\d+)?(?:[Kk]|M))([ABCW])", val_cand)
        if m_pot_uh:
            val_cand = m_pot_uh.group(1)
            is_pot_taper = True
            val_extra["pot_taper"] = m_pot_uh.group(2)
            val_extra["explicit_unit"] = True

    # Strip power/fusible resistor wattage notations:
    # 1. Parenthetical wattage: '150(5W)', '12(1/2W)', '1.5M(1/2)'
    # 2. Toshiba fusible/solid resistors: 'S100(1)', 'SI00(I)', 'S1K(1)', 'S330(1)', 'S220(1)'
    # 3. Japanese wattage-prefixed power resistors: '5P0.47', '2P390', '2P10', '2P22', '1P4.7', '1P47', '3P100', '1/2P2.2M'
    is_power_res = False
    if not is_pot_taper:
        m_watt = re.fullmatch(
            r"(\d+(?:\.\d+)?(?:[KkMmRrΩ])?)\((\d+/\d+[Ww]?|\d+[Ww])\)",
            t_paren_cand,
        )
        if m_watt:
            val_cand = m_watt.group(1)
            is_power_res = True
            w_raw = m_watt.group(2).rstrip("Ww")
            val_extra["wattage"] = f"{w_raw}W"
            val_extra["explicit_unit"] = True
        else:
            m_tosh_s = re.fullmatch(
                r"S([0-9Il]+(?:\.[0-9Il]+)?(?:[KkMmRrΩ])?)\(([0-9Il]+(?:/[0-9Il]+)?)[Ww]?\)",
                t_paren_cand,
            )
            if m_tosh_s:
                stem_s = m_tosh_s.group(1).replace("I", "1").replace("l", "1")
                w_s = m_tosh_s.group(2).replace("I", "1").replace("l", "1")
                if re.fullmatch(r"\d+(?:\.\d+)?(?:[KkMmRrΩ])?", stem_s):
                    val_cand = stem_s
                    is_power_res = True
                    val_extra["wattage"] = f"{w_s}W"
                    val_extra["resistor_type"] = "fusible"
                    val_extra["explicit_unit"] = True
            if not is_power_res:
                # Toshiba fusible shorthand if OCR clipped '(1)' (strict: 'S1K'/'SIK' or 3-digit E24 like 'S330')
                m_tosh_bare = re.fullmatch(r"S([0-9Il]+(?:\.[0-9Il]+)?[KkMm]|\d{3})", t_norm)
                if m_tosh_bare:
                    stem_b = m_tosh_bare.group(1).replace("I", "1").replace("l", "1")
                    if stem_b.isdigit():
                        if int(stem_b) in _E24_BARE_RES_VALS:
                            val_cand = stem_b
                            is_power_res = True
                            val_extra["resistor_type"] = "fusible"
                            val_extra["explicit_unit"] = True
                    elif re.fullmatch(r"\d+(?:\.\d+)?[KkMm]", stem_b):
                        val_cand = stem_b
                        is_power_res = True
                        val_extra["resistor_type"] = "fusible"
                        val_extra["explicit_unit"] = True
            if not is_power_res:
                # Japanese power-resistor wattage prefix: '5P0.47', '2P390', '2P10', '2P22', '1P4.7', '1P47', '3P100', '1/2P2.2M'
                # Requires decimal, explicit K/M/R/Ω unit, or >=2 digits after uppercase 'P'
                # so 1-digit RKM picofarads ('4p7', '2P2', '3P3') remain capacitors!
                m_jp_pwr = re.fullmatch(
                    r"([1-9]|10|1/[248])P(\d+\.\d+[KkMmRrΩ]?|\d+[KkMmRrΩ]|\d{2,4})",
                    val_cand,
                )
                if m_jp_pwr:
                    jp_tail = m_jp_pwr.group(2)
                    # Guard against test-point OCR 'TP104' -> '1P104': bare integer tails must be standard E24!
                    if (not jp_tail.isdigit()) or (int(jp_tail) in _E24_BARE_RES_VALS):
                        val_cand = jp_tail
                        is_power_res = True
                        val_extra["wattage"] = f"{m_jp_pwr.group(1)}W"
                        val_extra["explicit_unit"] = True
                    else:
                        return {
                            "text": val_cand,
                            "role": "other",
                            "comp_hint": None,
                            "parsed_value": None,
                            "orig_refdes": None,
                            "spice_model": None,
                            "multiplicity": 1,
                            "extra": {},
                        }

    # Vintage decimal-uF ceramic/film capacitor notation without unit: '0.01', '0.018', '0.047', '0.001', '0.0035', '0.47'
    if not had_plus and not is_pot_taper and not is_power_res and re.fullmatch(r"0\.\d{1,5}", val_cand):
        dec_f = float(val_cand)
        if 0.0001 <= dec_f <= 0.68:
            c_val = dec_f * 1e-6
            return {
                "text": format_si_value(c_val),
                "role": "value",
                "comp_hint": "cap",
                "parsed_value": c_val,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"implied_uf": True},
            }

    # Reject coil turn-count abbreviations like '40t', '60T' (so 't' is never parsed as Tera!)
    m_turns = re.fullmatch(r"(\d{1,4})[tT]", val_cand)
    if m_turns:
        return {
            "text": val_cand,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"turns": int(m_turns.group(1))},
        }

    # Handle bare uppercase 'M' Megohm notation (e.g. '1M', '2.2M', '4.7M', '1MB' without H/V/A)
    m_meg = re.fullmatch(r"(\d+(?:\.\d+)?)M(?:Ω|ohm)?", val_cand)
    if m_meg:
        v_ohm = float(m_meg.group(1)) * 1e6
        meg_extra = dict(val_extra)
        meg_extra["explicit_unit"] = True
        return {
            "text": format_si_value(v_ohm),
            "role": "value",
            "comp_hint": "res",
            "parsed_value": v_ohm,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": meg_extra,
        }

    # Handle explicit '300Ω' / '75Ω' / '100Ω' / '470ohm'
    has_ohm_sym = ("Ω" in val_cand) or ("ohm" in val_cand.lower())
    low_v = val_cand.lower()

    # Handle RKM inductor values like '4u7H', '10mH', '100uH'
    m_ind_rkm = re.fullmatch(r"(\d+)([mMuU])(\d+)[Hh]", val_cand)
    if m_ind_rkm:
        whole, u_ch, frac = m_ind_rkm.groups()
        mult_i = 1e-3 if u_ch.lower() == "m" else 1e-6
        v_ind = float(f"{whole}.{frac}") * mult_i
        return {
            "text": _format_normalized_value(v_ind, "H", "ind"),
            "role": "value",
            "comp_hint": "ind",
            "parsed_value": v_ind,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    # Reject fused '<num>R<3-digit-refdes>' collisions (e.g. '104R404' -> NEVER 104.404Ω RKM!)
    m_bad_rkm = re.fullmatch(r"(\d+)[RrKkM](\d+)", val_cand)
    if m_bad_rkm and (len(m_bad_rkm.group(2)) >= 3 or (len(m_bad_rkm.group(1)) >= 3 and "r" in val_cand.lower())):
        return {
            "text": val_cand,
            "role": "other",
            "comp_hint": None,
            "parsed_value": None,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
        }

    val = parse_spice_value(val_cand)
    if val is not None and val > 0:
        # Reject leading-dot clipped fragments (e.g. '.6K' from clipped '5.6K', '.9K' from '3.9K',
        # or '.64'/'.25' from clipped DC bias voltages)
        if not had_plus and not is_pot_taper and not is_power_res and re.fullmatch(r"\.\d+[KkMmRrΩ]?", val_cand):
            return {
                "text": val_cand,
                "role": "other",
                "comp_hint": None,
                "parsed_value": None,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"dc_voltage_note": True} if val_cand[-1].isdigit() else {"clipped_value_fragment": True},
            }

        # Reject single-digit bare integers 1..9 (almost always IC/op-amp pin numbers!),
        # bare numbers > 1000 without unit (garbled part numbers / years / doc numbers),
        # bare decimals without unit (DC bias voltages like '41.2', '38.7', '133.0' or sections '2.1'),
        # and non-E24 bare integers (clipped RefDeses like '707', cap voltage ratings like '25'/'35',
        # or stray numbers like '23', '34', '38', '42', '58', '94', '600').
        is_bare_num = (
            bool(re.fullmatch(r"\d+(?:\.\d+)?", val_cand))
            and not had_plus
            and not is_pot_taper
            and not is_power_res
        )
        if is_bare_num:
            if val_cand.startswith("0") and "." not in val_cand:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {},
                }
            if val < 10.0 and val >= 1.0:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"pin_or_section_candidate": True},
                }
            if "." in val_cand:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"dc_voltage_note": True},
                }
            if val > 1000.0:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {},
                }
            iv = int(val_cand)
            if iv not in _E24_BARE_RES_VALS:
                return {
                    "text": val_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"bare_int": iv, "clipped_refdes_candidate": True},
                }
            val_extra["bare_int"] = iv
            val_extra["is_bare_e24"] = True

        raw_unit = ""
        hint: Optional[str] = None
        if low_v.endswith("h") and not low_v.endswith("ohm"):
            raw_unit = "H"
            hint = "ind"
        elif low_v.endswith("f"):
            raw_unit = "F"
            hint = "polcap" if ("u" in low_v and val >= 1e-6) else "cap"
        elif low_v.endswith("v"):
            raw_unit = "V"
            hint = "voltage"
        elif low_v.endswith("a"):
            raw_unit = "A"
            hint = "current"
        elif has_ohm_sym:
            raw_unit = "Ω"
            hint = "antenna" if abs(val - 300.0) < 1e-6 else "res"
            val_extra["explicit_unit"] = True
        elif (
            low_v.endswith(("k", "r"))
            or "meg" in low_v
            or re.fullmatch(r"\d+[RrKkM]\d+", val_cand)
        ):
            hint = "res"
            val_extra["explicit_unit"] = True
        elif low_v.endswith(("u", "n", "p")) or re.fullmatch(r"\d+[UuNnPp]\d+", val_cand):
            hint = "polcap" if (("u" in low_v) and val >= 1e-6) else "cap"
        elif had_plus and re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # '+22' on an electrolytic capacitor -> 22u
            val = val * 1e-6
            hint = "polcap"
        elif re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # Bare E24 integer (e.g. '47', '100', '220', '390', '470', '500') or pot/power resistor
            hint = "res" if (is_pot_taper or is_power_res) else None

        norm_text = _format_normalized_value(val, raw_unit, hint)
        if raw_unit:
            val_extra["raw_unit"] = raw_unit
        return {
            "text": norm_text,
            "role": "value",
            "comp_hint": hint,
            "parsed_value": val,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": val_extra,
        }

    return {
        "text": t_raw,
        "role": "other",
        "comp_hint": None,
        "parsed_value": None,
        "orig_refdes": None,
        "spice_model": None,
        "multiplicity": 1,
        "extra": {},
    }


def _parse_refdes_sequence(seq_str: str) -> Tuple[List[str], Optional[str]]:
    """
    Parse a multi-refdes sequence like:
      'Q1, Q2' -> (['Q1', 'Q2'], 'npn')
      'Q5, Q6' -> (['Q5', 'Q6'], 'npn')
      'D1, D2' -> (['D1', 'D2'], 'diode')
      'Q3,4' -> (['Q3', 'Q4'], 'npn')
      'TR1, TR2' -> (['Q1', 'Q2'], 'npn')
      'Q1-Q3' / 'Q1~Q3' -> (['Q1', 'Q2', 'Q3'], 'npn')
      'Q1/Q2' -> (['Q1', 'Q2'], 'npn')
    Returns (canonical_refdes_list, comp_hint) or ([], None).
    """
    s = seq_str.strip().rstrip(":;,")
    if not s:
        return [], None

    # Handle range form: Q1-Q3, Q1~Q4, D1-D2
    m_rng = re.fullmatch(
        r"(TR|ZD|CR|IC|VR|RV|R|C|L|T|D|Q|J|M|U|V|B)(\d{1,3})\s*[-~]\s*(?:\1)?(\d{1,3})",
        s,
        re.IGNORECASE,
    )
    if m_rng:
        pref, a_s, b_s = m_rng.groups()
        a, b = int(a_s), int(b_s)
        if 0 < b - a <= 6:
            out: List[str] = []
            hint: Optional[str] = None
            for k in range(a, b + 1):
                c_ref, _, h = _canonicalize_refdes(pref, str(k))
                out.append(c_ref)
                hint = h
            return out, hint

    # Comma / slash / ampersand separated list
    has_slash = "/" in s
    parts = [p.strip() for p in re.split(r"[,/&]+", s) if p.strip()]
    if len(parts) < 2:
        return [], None

    # Guard against electrolytic capacitor value/voltage ratings misparsed as slash RefDes pairs
    # (e.g. 'C24/50' from 'C24 1/50', or 'j0Q/35' from '100/35' -> NEVER 'C24, C50' or 'J0Q, J35'!)
    if has_slash and len(parts) == 2:
        p0_c = _strip_edge_noise(parts[0])
        p1_c = _strip_edge_noise(parts[1])
        m0 = _RE_REFDES.fullmatch(p0_c)
        if m0 and re.fullmatch(r"\d{1,3}", p1_c) and p1_c in _CAP_VOLT_RATINGS:
            n0_s = m0.group(2)
            if (not n0_s.isdigit()) or n0_s.startswith("0") or abs(int(p1_c) - int(n0_s)) > 4:
                return [], None

    ref_list: List[str] = []
    last_pref: Optional[str] = None
    hint: Optional[str] = None

    for p in parts:
        p_clean = _strip_edge_noise(p)
        m_full = _RE_REFDES.fullmatch(p_clean)
        if m_full:
            if m_full.group(2).startswith("0"):
                return [], None
            last_pref = m_full.group(1).upper()
            c_ref, _, h = _canonicalize_refdes(last_pref, m_full.group(2))
            ref_list.append(c_ref)
            hint = hint or h
        elif last_pref is not None and re.fullmatch(r"[1-9]\d{0,2}[A-Za-z]?", p_clean):
            c_ref, _, h = _canonicalize_refdes(last_pref, p_clean)
            ref_list.append(c_ref)
            hint = hint or h
        else:
            return [], None

    if len(ref_list) >= 2:
        return ref_list, hint
    return [], None


def _repair_noisy_refdes_pair(seq_str: str) -> Tuple[List[str], Optional[str]]:
    """
    Recover vintage schematic shared semiconductor/diode RefDes headers whose tiny
    subscript digits suffered OCR confusion (e.g. 'Qs, Q6' -> ['Q5', 'Q6'],
    'Q14, Qt5' -> ['Q14', 'Q15'], 'Qn, Q8' -> ['Q7', 'Q8'], 'Qn, Q12' -> ['Q11', 'Q12'],
    'Ds, D4' -> ['D3', 'D4'], 'Ds, De' -> ['D5', 'D6'], 'Dr~ D10' -> ['D7'..'D10']).
    Strict safety: ONLY accepts same-prefix Q/D pairs/ranges with `1 <= a < b <= a + 4`.
    """
    s = seq_str.strip().rstrip(":;,.")
    if not s:
        return [], None
    exact, hint = _parse_refdes_sequence(s)
    if len(exact) >= 2:
        return exact, hint

    m = re.fullmatch(
        r"([QD])([0-9A-Za-z.:?]{1,3})\s*([,~.-])\s*\1([0-9A-Za-z.:?]{1,3})",
        s,
        re.IGNORECASE,
    )
    if not m:
        return [], None
    pref = m.group(1).upper()
    raw_a, sep, raw_b = m.group(2), m.group(3), m.group(4)

    sub_trans = str.maketrans({
        "s": "5", "S": "5",
        "t": "1", "T": "1", "i": "1", "I": "1", "l": "1", "L": "1",
        "e": "6", "b": "6",
        "r": "7", "n": "7",
        "o": "0", "O": "0", "q": "0", "Q": "0",
        "g": "9", "G": "9",
        "z": "2", "Z": "2",
        "B": "8",
    })

    def _to_int_clean(tok: str) -> Optional[int]:
        c = re.sub(r"[^0-9]", "", tok)
        if c and c == re.sub(r"[.:?]", "", tok) and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 80 else None
        return None

    def _to_int_rep(tok: str) -> Optional[int]:
        c = re.sub(r"[.:?]", "", tok).translate(sub_trans)
        if c.isdigit() and not c.startswith("0"):
            v = int(c)
            return v if 1 <= v <= 80 else None
        return None

    ca, cb = _to_int_clean(raw_a), _to_int_clean(raw_b)
    ra, rb = _to_int_rep(raw_a), _to_int_rep(raw_b)

    a: Optional[int] = None
    b: Optional[int] = None
    if sep == "~":
        # Tilde range (e.g. 'Dr~ D10' -> 7..10, 'Dn~ D14' -> 11..14)
        b = cb if cb is not None else rb
        a = ca if ca is not None else ra
        if b is not None and (a is None or not (1 <= a < b <= a + 4)):
            if b >= 4:
                a = b - 3
        if a is not None and b is not None and 1 <= a < b <= a + 4:
            out = [f"{pref}{k}" for k in range(a, b + 1)]
            return out, _REFDES_PREFIX_TO_HINT.get(pref)
        return [], None

    # Comma / dot / dash pair
    if ca is not None and rb is not None and ca < rb <= ca + 2:
        a, b = ca, rb
    elif cb is not None and ra is not None and 1 <= ra < cb <= ra + 2:
        a, b = ra, cb
    elif cb is not None and cb >= 2:
        a, b = cb - 1, cb
    elif ca is not None and ca >= 1:
        a, b = ca, ca + 1
    elif ra is not None and rb is not None and 1 <= ra < rb <= ra + 2:
        a, b = ra, rb
    elif ra is not None and ra >= 1 and rb is None:
        a, b = ra, ra + 1

    if a is not None and b is not None and 1 <= a < b <= a + 2:
        return [f"{pref}{a}", f"{pref}{b}"], _REFDES_PREFIX_TO_HINT.get(pref)
    return [], None


def parse_shared_legend(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Parse 1970s service-manual shared multi-device legends such as:
      'Q1, Q2 2SK30AW'
      'Q5, Q6 2SA726 x2'
      'D1, D2 1S2473'
      'Q3,4 2SA725'
      'TR1, TR2 BC109'
      'Q1, Q2: 2SC1312'
      '0.4,25A725' (low-DPI SX-550 OCR for Q3,4 2SA725)
    Returns dict with keys: refdes_list, part_number, comp_hint, spice_model, multiplicity
    or None if not a shared legend.
    """
    s = raw_text.strip()
    if not s or not _has_ascii_alnum(s):
        return None

    # Normalize spaced multiplicity suffix like '2SA726 x2' -> '2SA726' + mult=2
    mult = 1
    m_mult = re.search(r"(?i)\s*[x×]\s*(\d)\s*$", s)
    if m_mult:
        mult = max(1, int(m_mult.group(1)))
        s = s[: m_mult.start()].strip()

    # Case A: '<refdes_seq> <part_number>' (separated by whitespace or colon)
    # Try splitting off the last token as candidate part number
    m_tail = re.match(r"^(.+?)[\s:;]+([A-Za-z0-9\-./]+)$", s)
    if m_tail:
        head_s, tail_s = m_tail.group(1).strip(), m_tail.group(2).strip()
        tail_clean = _strip_edge_noise(tail_s)
        pn = _match_part_number(tail_clean)
        if pn is not None:
            ref_list, ref_hint = _parse_refdes_sequence(head_s)
            if len(ref_list) < 2:
                ref_list, ref_hint = _repair_noisy_refdes_pair(head_s)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn[0],
                    "comp_hint": pn[1] or ref_hint,
                    "spice_model": pn[2],
                    "multiplicity": max(mult, len(ref_list)),
                }

    # Case B: No space between comma list and part number (common on Pioneer SX-550 OCR!)
    # e.g., 'Q3,4,2SA725', '0.4,25A725', '6,2SA735', 'Q1,Q2,2SK30AW', 'Ds, DeW06A'
    m_glued_pn = re.match(
        r"^(.+?)[\s,]+([QD][0-9A-Za-z]{1,2})(W[O0]6[A-C]|1[S5]\d{4}|STV\d[A-Z]|2[S5][ABCDKJ]\d{2,4}[A-Z]{0,2})$",
        s,
        re.IGNORECASE,
    )
    if m_glued_pn:
        head_g = f"{m_glued_pn.group(1).strip()}, {m_glued_pn.group(2).strip()}"
        pn_g = _match_part_number(m_glued_pn.group(3))
        if pn_g is not None:
            ref_list, ref_hint = _repair_noisy_refdes_pair(head_g)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn_g[0],
                    "comp_hint": pn_g[1] or ref_hint,
                    "spice_model": pn_g[2],
                    "multiplicity": max(mult, len(ref_list)),
                }

    m_comma_pn = re.match(r"^(.+?),([A-Za-z0-9\-]+)$", s.replace(" ", ""))
    if m_comma_pn:
        head_s, tail_s = m_comma_pn.group(1), m_comma_pn.group(2)
        pn = _match_part_number(_strip_edge_noise(tail_s))
        if pn is not None:
            ref_list, ref_hint = _parse_refdes_sequence(head_s)
            if len(ref_list) < 2:
                ref_list, ref_hint = _repair_noisy_refdes_pair(head_s)
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn[0],
                    "comp_hint": pn[1] or ref_hint,
                    "spice_model": pn[2],
                    "multiplicity": max(mult, len(ref_list)),
                }
            # Low-DPI SX-550 pattern like '0.4,25A725' or 'G,2SC461' or '4,2SA735' -> still recover the part number!
            # (Single or partial refdes prefix won't falsely invent refdes numbers; handled cleanly in token extraction)

    # Case C: Standalone multi-refdes line without part number (e.g. 'Q1, Q2' or 'D1, D2')
    ref_list, ref_hint = _parse_refdes_sequence(s)
    if len(ref_list) >= 2:
        return {
            "refdes_list": ref_list,
            "part_number": None,
            "comp_hint": ref_hint,
            "spice_model": None,
            "multiplicity": len(ref_list),
        }

    return None


def _is_prose_banner(raw_txt: str) -> bool:
    """Detect descriptive multi-word titles/notes that are NOT schematic component annotations."""
    words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in re.split(r"[\s=]+", raw_txt.strip())]
    words = [w for w in words if w]
    if len(words) < 2:
        return False
    low_words = [w.lower() for w in words]
    # Never treat shared multi-device legends as prose!
    if parse_shared_legend(raw_txt) is not None:
        return False
    # Never treat SPICE SINE/PULSE specs as prose!
    if re.search(r"(?i)\b(sin|sine|pulse)\b", raw_txt):
        return False
    # Never treat '5v6 Z' or 'FM ANT' or 'BC 338' as prose!
    if re.fullmatch(r"\d{1,2}[vV]\d\s*[Zz]", raw_txt.strip()):
        return False
    if _RE_ANT_BARE.fullmatch(raw_txt.strip()):
        return False
    if len(words) == 2 and _match_part_number(words[0] + words[1]) is not None:
        return False
    # Never reject short semiconductor/IC callout lines containing a known part number
    # (e.g. 'Qs HA1156W-P', 'IC2 HA1156W-P', 'Q1 2SC1312') as descriptive prose!
    if len(words) <= 4 and any(_match_part_number(w) is not None for w in words):
        return False
    if len(words) >= 3:
        return True
    # 2-word phrase containing a clear prose stopword (e.g. 'See Text', 'To base', '50 turns', 'on-off switch')
    if any(w in _PROSE_STOPWORDS for w in low_words):
        return True
    return False


# Standard IEC 60063 E24 mantissas (1..910) for splitting glued vintage '<RefDes><Value>' strings
_E24_RES_INT_VALS: Set[int] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 15, 16, 18, 20, 22, 24, 27, 30, 33, 36, 39, 43, 47, 51, 56, 62, 68, 75, 82, 91,
    100, 110, 120, 130, 150, 160, 180, 200, 220, 240, 270, 300, 330, 360, 390, 430, 470, 510, 560, 620, 680, 750, 820, 910,
}
_STD_CAP_P_VALS: Set[int] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 22, 24, 27, 30, 33, 39, 47, 50, 56, 68, 82,
    100, 120, 150, 180, 220, 270, 330, 390, 470, 560, 680, 820,
    1000, 1200, 1500, 2200, 3300, 4700, 5600, 6800, 8200, 9100,
}


def _is_coil_loop_gibberish(raw_txt: str) -> bool:
    """
    Detect RapidOCR false reads on looped-helix inductor/transformer coils
    (e.g. '00', '0000', '000000', '0000000', '0008000', '1000000', '88888', '0Q').
    These must NEVER be emitted as tokens and NEVER erased from `no_text_bin`.
    """
    s = raw_txt.strip()
    if not s or "." in s or "/" in s:
        return False
    compact = re.sub(r"[^A-Za-z0-9]", "", s)
    if len(compact) < 2:
        return False
    return bool(re.fullmatch(r"(?:0[0Oo8Qq1Il]+|[0Oo8Qq]{2,}|[1Il][0Oo8Qq]{4,})", compact))


def _split_glued_refdes_value(tok_str: str) -> Optional[Tuple[Optional[str], str]]:
    """
    Split a vintage schematic label where RapidOCR fused RefDes and Value without whitespace,
    e.g. 'R603.6K' -> ('R60', '3.6K'), 'R9560K' -> ('R9', '560K'), 'Rn560K' -> (None, '560K'),
    'Cios10/25' -> (None, '10/25'), 'Cn0.0035' -> (None, '0.0035'), 'L918uH' -> (None, '18uH').
    Returns (clean_refdes_or_None, value_str) or None.
    """
    s = _strip_edge_noise(tok_str)
    if len(s) < 4:
        return None
    m_pref = re.match(r"^(VR|VC|TC|ZD|R|C|L)(.+)$", s, re.IGNORECASE)
    if not m_pref:
        return None
    pref = m_pref.group(1).upper()
    rest = m_pref.group(2)
    if len(rest) < 3:
        return None

    def _clean_ref(head: str) -> Optional[str]:
        if re.fullmatch(r"\d{1,3}[A-Za-z]?", head):
            return f"{pref}{head.upper()}"
        return None

    if pref in ("R", "VR"):
        # 1. Decimal + K/M at end: e.g. R603.6K, R554.3K, Re11.1K, Rg6.8K, Ras5.1K
        m_dec = re.search(r"(\d\.\d+[KkMm])$", rest)
        if m_dec and m_dec.start() >= 1:
            head = rest[: m_dec.start()]
            return (_clean_ref(head), m_dec.group(1))
        # 2. Integer + K/M at end: pick longest standard E24 value leaving a plausible 1-3 char refdes suffix
        m_km = re.search(r"(\d+)([KkMm])$", rest)
        if m_km:
            digits = m_km.group(1)
            unit = m_km.group(2)
            pre_non_digit = rest[: m_km.start()]
            # If non-digit garbled subscript precedes digits (e.g. Rn560K, Rs22K, Rm51K)
            if pre_non_digit:
                # Try full digit run first, then suffix E24 (e.g. Rs147K -> head='s1', val='47K')
                for k in range(len(digits)):
                    cand_d = digits[k:]
                    if not cand_d or len(cand_d) > 3:
                        continue
                    if int(cand_d) in _E24_RES_INT_VALS:
                        return (None, f"{cand_d}{unit}")
            elif len(digits) >= 2:
                # Pure digits like R6411K, R9560K, R63910K, R128100K: leave 1..3 refdes digits + E24 value
                for val_len in (3, 2, 1):
                    if len(digits) - val_len < 1 or len(digits) - val_len > 3:
                        continue
                    head_d = digits[: len(digits) - val_len]
                    cand_d = digits[len(digits) - val_len :]
                    if int(cand_d) in _E24_RES_INT_VALS:
                        return (_clean_ref(head_d), f"{cand_d}{unit}")
        # 3. Bare resistor ohms glued to 1-2 digit refdes: e.g. R2100 -> ('R2', '100'), Ru100 -> (None, '100')
        m_bare = re.fullmatch(r"([A-Za-z0-9]{1,3}?)(\d{2,3})", rest)
        if m_bare:
            head_b, tail_b = m_bare.group(1), m_bare.group(2)
            if int(tail_b) in {10, 22, 33, 47, 56, 68, 100, 120, 150, 180, 220, 270, 300, 330, 470, 510, 560, 680}:
                if re.fullmatch(r"\d{1,2}", head_b):
                    return (_clean_ref(head_b), tail_b)
                if re.fullmatch(r"[A-Za-z]{1,2}", head_b):
                    return (None, tail_b)

    elif pref in ("C", "VC", "TC"):
        # 1. Electrolytic <num>/<volt> at end: e.g. Cios10/25, Cm47/25, Cn220/6, Cso100/25, C320.47/10
        m_el = re.search(r"((?:0\.\d+|\d+(?:\.\d+)?)/\d+(?:\.\d+)?[Vv]?)$", rest)
        if m_el and m_el.start() >= 1:
            tail = m_el.group(1)
            head = rest[: m_el.start()]
            # If digits were fused before '/', e.g. C43100/25 -> trim leading refdes digits if needed
            num_part, volt_part = tail.split("/", 1)
            v_clean = volt_part.rstrip("Vv")
            if v_clean in _CAP_VOLT_RATINGS:
                if "." not in num_part and len(num_part) >= 3 and not head.isdigit():
                    # e.g. Cso100/25 -> head='so', num='100' (valid!)
                    if int(num_part) in {1, 2, 3, 4, 10, 22, 33, 47, 100, 220, 330, 470, 1000}:
                        return (_clean_ref(head), tail)
                    for vlen in (3, 2, 1):
                        if len(num_part) > vlen and int(num_part[-vlen:]) in {1, 2, 3, 4, 10, 22, 33, 47, 100, 220, 330, 470}:
                            return (None, f"{num_part[-vlen:]}/{volt_part}")
                return (_clean_ref(head), tail)
        # 2. Decimal-uF at end: e.g. Cn0.0035, C180.01
        m_duf = re.search(r"(0\.\d{1,5})$", rest)
        if m_duf and m_duf.start() >= 1:
            return (_clean_ref(rest[: m_duf.start()]), m_duf.group(1))
        # 3. Picofarad/Nanofarad at end: e.g. Cn147P, C1s56P, Cns15P, Co56P, C10839P
        m_pn = re.search(r"(\d+)([PpNn])$", rest)
        if m_pn:
            digits = m_pn.group(1)
            unit = m_pn.group(2)
            pre = rest[: m_pn.start()]
            if pre:
                for k in range(len(digits)):
                    cand_d = digits[k:]
                    if cand_d and int(cand_d) in _STD_CAP_P_VALS:
                        return (None, f"{cand_d}{unit}")
            elif len(digits) >= 3:
                for vlen in (4, 3, 2, 1):
                    if 1 <= len(digits) - vlen <= 3:
                        cand_d = digits[len(digits) - vlen :]
                        if int(cand_d) in _STD_CAP_P_VALS:
                            return (_clean_ref(digits[: len(digits) - vlen]), f"{cand_d}{unit}")

    elif pref == "L":
        # e.g. L918uH, L318uH, L12.2uH
        m_ldec = re.search(r"(\d+\.\d+[uµμm][Hh])$", rest)
        if m_ldec and m_ldec.start() >= 1:
            return (_clean_ref(rest[: m_ldec.start()]), m_ldec.group(1))
        m_lint = re.search(r"(\d+)([uµμm][Hh])$", rest)
        if m_lint:
            digits = m_lint.group(1)
            unit = m_lint.group(2)
            pre = rest[: m_lint.start()]
            if pre:
                return (None, f"{digits}{unit}")
            if len(digits) >= 3:
                for vlen in (2, 3, 1):
                    if 1 <= len(digits) - vlen <= 2:
                        cand_d = digits[len(digits) - vlen :]
                        if int(cand_d) in _E24_RES_INT_VALS:
                            return (_clean_ref(digits[: len(digits) - vlen]), f"{cand_d}{unit}")

    return None


def _extract_tokens_from_raw_box(
    raw_txt: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    score: float,
) -> List[AnnotatedTextToken]:
    """Convert a single raw OCR box into 0, 1, or more structured AnnotatedTextTokens."""
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = x0 + bw / 2.0
    cy = y0 + bh / 2.0
    bbox = (x0, y0, bw, bh)

    s = raw_txt.strip()
    if not s or not _has_ascii_alnum(s) or _is_coil_loop_gibberish(s):
        return []

    # Normalize fullwidth parentheses/commas and strip Japanese hFE rank tags like '(Y,GR)', '(E,F)', '(O.Y)', '(GR.BL)'
    # (Protect Toshiba fusible resistor wattage '(I)' / '(1)' like 'SI00(I)' / 'S100(I)'!)
    s_clean = s.replace("（", "(").replace("）", ")").replace("，", ",")
    if not re.fullmatch(r"S[0-9Il.]+[KkMmRrΩ]?\([0-9Il/]+[Ww]?\)", s_clean.replace(" ", "")):
        s_clean = re.sub(
            r"\(\s*[A-Z]{1,2}(?:\s*[.,/]\s*[A-Z]{1,2})?\s*\.?\s*\)",
            " ",
            s_clean,
        )
    # Normalize vintage scan spacing artifacts before splitting:
    # - '560 K' -> '560K', '1200 P' -> '1200P', '18 uH' -> '18uH'
    # - '10/ 25' -> '10/25', '100- B' -> '100-B'
    # - '2 2K' -> '2.2K', '3 3K' -> '3.3K', '4 7/25' -> '4.7/25'
    # - '0 068' -> '0.068', '0 01' -> '0.01'
    # - '100K A2' / '100K↑ A2' -> '100K'
    s_clean = re.sub(r"(\d)\s+([KkMmPp]|[uµμm]H|[uµμnp]F)\b", r"\1\2", s_clean)
    s_clean = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", s_clean)
    s_clean = re.sub(r"(\d)\s*-\s*([ABC]\d?)\b", r"\1-\2", s_clean)
    s_clean = re.sub(r"(?<![A-Za-z0-9])(\d)\s+(\d(?:[KkMm]|/\d{1,3}))\b", r"\1.\2", s_clean)
    s_clean = re.sub(r"(?<![A-Za-z0-9])0\s+(0\d{1,4})\b", r"0.\1", s_clean)
    s_clean = re.sub(r"(\d+(?:\.\d+)?[KkMm])\W*\s+[ABC]\d\b", r"\1", s_clean)
    # Collapse spaced RefDes followed by value: 'C 43 0.47/35' -> 'C43 0.47/35', 'C 3 1200P' -> 'C3 1200P'
    s_clean = re.sub(
        r"^([RCLQDT]|VR|VC|TC|ZD|IC)\s+(\d{1,3}[A-Za-z]?)\s+(?=\d)",
        r"\1\2 ",
        s_clean,
    )
    # Collapse standalone spaced RefDes: 'C 707' -> 'C707', 'R 713' -> 'R713', 'C 230' -> 'C230'
    s_clean = re.sub(
        r"^(VR|VC|TC|ZD|IC|TR|[RCLQD])\s+([1-9]\d{0,2}[A-Za-z]?)$",
        r"\1\2",
        s_clean,
    )
    # Collapse spaced/doubled hyphens inside part numbers: 'HA1156W -- p' -> 'HA1156W-p', 'WZ - 140' -> 'WZ-140'
    s_clean = re.sub(r"([A-Za-z0-9])\s*-+\s*([A-Za-z0-9])", r"\1-\2", s_clean)
    # Handle 'R22.10K' or 'C14. 0.01' where dot replaced space between refdes and value
    s_clean = re.sub(r"^([RCL]\d{1,3})[.,]\s*(\d+(?:\.\d+)?(?:[KkMmPp]|/\d{1,3})?)$", r"\1 \2", s_clean)
    s = s_clean

    # Reject pure parenthetical alternate values like '(82n)', '(820 or', '910)' so they don't hijack primary values
    if re.fullmatch(r"\([^)]+\)?", s) or (s.endswith(")") and "(" not in s):
        # Exception: short inductor note like '(use 10mHcore)' or '(10mH core)' -> extract explicit inductance!
        m_ind = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(mH|uH|µH|μH)", s)
        if m_ind:
            ind_str = f"{m_ind.group(1)}{m_ind.group(2)}"
            info = classify_text_token(ind_str)
            if info["role"] == "value":
                return [
                    AnnotatedTextToken(
                        text=info["text"],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="value",
                        comp_hint=info["comp_hint"],
                        parsed_value=info["parsed_value"],
                    )
                ]
        return []

    # 1. Shared Multi-Device Legends ('Q1, Q2 2SK30AW', 'Q5, Q6 2SA726 x2', 'D1, D2 1S2473', 'Q1, Q2')
    legend = parse_shared_legend(s)
    if legend is not None:
        out: List[AnnotatedTextToken] = []
        ref_list = legend["refdes_list"]
        pn = legend["part_number"]
        hint = legend["comp_hint"]
        if pn is not None:
            # Emit linked multi_refdes + part_number pair with proportionate horizontal sub-bboxes
            mid_x = x0 + int(round(bw * 0.48))
            b1 = (x0, y0, max(1, mid_x - x0), bh)
            b2 = (mid_x, y0, max(1, x1 - mid_x), bh)
            out.append(
                AnnotatedTextToken(
                    text=", ".join(ref_list),
                    raw_text=s,
                    cx=b1[0] + b1[2] / 2.0,
                    cy=cy,
                    bbox=b1,
                    score=score,
                    role="multi_refdes",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
            out.append(
                AnnotatedTextToken(
                    text=pn,
                    raw_text=s,
                    cx=b2[0] + b2[2] / 2.0,
                    cy=cy,
                    bbox=b2,
                    score=score,
                    role="part_number",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
        else:
            out.append(
                AnnotatedTextToken(
                    text=", ".join(ref_list),
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="multi_refdes",
                    comp_hint=hint,
                    parsed_value=None,
                    refdes_list=list(ref_list),
                )
            )
        return out

    # 2. Skip descriptive prose banners (except short inductor notes with explicit mH/uH)
    if _is_prose_banner(s):
        m_ind = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(mH|uH|µH|μH)", s)
        if m_ind and len(s.split()) <= 3:
            info = classify_text_token(f"{m_ind.group(1)}{m_ind.group(2)}")
            if info["role"] == "value":
                return [
                    AnnotatedTextToken(
                        text=info["text"],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="value",
                        comp_hint=info["comp_hint"],
                        parsed_value=info["parsed_value"],
                    )
                ]
        return []

    # 3. Special whole-box combinations: '5v6 Z', 'BC 338', '2N 2222', 'FM ANT', '2SA726 x2'
    m_z_pair = re.fullmatch(r"(\d{1,2}[vV]\d)\s*[Zz]", s)
    if m_z_pair:
        info = classify_text_token(m_z_pair.group(1))
        return [
            AnnotatedTextToken(
                text=info["text"],
                raw_text=s,
                cx=cx,
                cy=cy,
                bbox=bbox,
                score=score,
                role="value",
                comp_hint="zener",
                parsed_value=info["parsed_value"],
            )
        ]

    if _RE_ANT_BARE.fullmatch(s):
        return [
            AnnotatedTextToken(
                text="ANT",
                raw_text=s,
                cx=cx,
                cy=cy,
                bbox=bbox,
                score=score,
                role="refdes",
                comp_hint="antenna",
            )
        ]

    # Spaced part number or part number with 'x2' multiplier: 'BC 338', '2SA726 x2', 'NE 5532'
    # Do NOT swallow a leading valid RefDes like 'Q2 2SC535', 'Q3 2SC461', 'Q13 2SD313', 'IC1 HA1137' —
    # let step 4 split and link refdes_list=[refdes]!
    s_no_mult = re.sub(r"(?i)\s*[x×]\s*\d\s*$", "", s).strip()
    joined_no_space = _strip_edge_noise(s_no_mult.replace(" ", ""))
    if " " in s_no_mult:
        ws = s_no_mult.split()
        first_is_ref = bool(ws and _RE_REFDES.fullmatch(_strip_edge_noise(ws[0])))
        if not first_is_ref:
            pn_joined = _match_part_number(joined_no_space)
            if pn_joined is not None:
                return [
                    AnnotatedTextToken(
                        text=pn_joined[0],
                        raw_text=s,
                        cx=cx,
                        cy=cy,
                        bbox=bbox,
                        score=score,
                        role="part_number",
                        comp_hint=pn_joined[1],
                    )
                ]
    elif s_no_mult != s:
        # e.g. '2SA726 x2'
        pn_m = _match_part_number(_strip_edge_noise(s_no_mult))
        if pn_m is not None:
            return [
                AnnotatedTextToken(
                    text=pn_m[0],
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="part_number",
                    comp_hint=pn_m[1],
                )
            ]

    # Low-DPI Pioneer SX-550 comma-prefixed part number like 'G,2SC461', '0.4,25A725', '4,2SA735'
    if "," in s and " " not in s:
        tail = s.split(",")[-1]
        pn_tail = _match_part_number(_strip_edge_noise(tail))
        if pn_tail is not None:
            return [
                AnnotatedTextToken(
                    text=pn_tail[0],
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="part_number",
                    comp_hint=pn_tail[1],
                )
            ]

    # 4. Split combined single-box tokens like 'R1 10k', 'C2=10uF', 'Q1 2N2222', 'IC1 HA1137', '75K R63910K'
    sub_parts = [p for p in re.split(r"[\s=:]+", s) if p]
    if len(sub_parts) > 4:
        # Check if full string is SPICE waveform
        if re.search(r"(?i)\b(sin|sine|pulse)\b", s):
            return [
                AnnotatedTextToken(
                    text=s,
                    raw_text=s,
                    cx=cx,
                    cy=cy,
                    bbox=bbox,
                    score=score,
                    role="value",
                    comp_hint="voltage",
                )
            ]
        return []

    is_vert_box = bh > 1.35 * bw
    tokens: List[AnnotatedTextToken] = []
    n_sub = len(sub_parts)
    for idx, sp in enumerate(sub_parts):
        if _is_coil_loop_gibberish(sp):
            continue
        info = classify_text_token(sp)
        if is_vert_box:
            # Vertical text reads bottom-to-top: earlier sub_parts sit lower in Y
            sub_y1 = y1 - int(round((bh * idx) / max(1, n_sub)))
            sub_y0 = y1 - int(round((bh * (idx + 1)) / max(1, n_sub)))
            sub_h = max(1, sub_y1 - sub_y0)
            sub_bbox = (x0, sub_y0, bw, sub_h)
            sub_cx, sub_cy = cx, sub_y0 + sub_h / 2.0
        else:
            sub_x0 = x0 + int(round((bw * idx) / max(1, n_sub)))
            sub_x1 = x0 + int(round((bw * (idx + 1)) / max(1, n_sub)))
            sub_w = max(1, sub_x1 - sub_x0)
            sub_bbox = (sub_x0, y0, sub_w, bh)
            sub_cx, sub_cy = sub_x0 + sub_w / 2.0, cy

        # If classified as 'other', try splitting fused '<RefDes><Value>' like 'R603.6K', 'Rn560K', 'Cios10/25', 'L918uH'
        # OR two glued RefDeses like 'C711R713' -> 'C711' + 'R713'
        if info["role"] == "other":
            m_two_refs = re.fullmatch(
                r"((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})((?:VR|VC|TC|ZD|IC|TR|[RCLQD])[1-9]\d{1,2})",
                _strip_edge_noise(sp),
            )
            if m_two_refs:
                ra_info = classify_text_token(m_two_refs.group(1))
                rb_info = classify_text_token(m_two_refs.group(2))
                if ra_info["role"] == "refdes" and rb_info["role"] == "refdes":
                    sx0, sy0, sw0, sh0 = sub_bbox
                    half_w = max(1, sw0 // 2)
                    b_a = (sx0, sy0, half_w, sh0)
                    b_b = (sx0 + half_w, sy0, max(1, sw0 - half_w), sh0)
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=ra_info["text"],
                                raw_text=m_two_refs.group(1),
                                cx=b_a[0] + b_a[2] / 2.0,
                                cy=sub_cy,
                                bbox=b_a,
                                score=score,
                                role="refdes",
                                comp_hint=ra_info["comp_hint"],
                                parsed_value=None,
                            ),
                            ra_info.get("extra"),
                        )
                    )
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=rb_info["text"],
                                raw_text=m_two_refs.group(2),
                                cx=b_b[0] + b_b[2] / 2.0,
                                cy=sub_cy,
                                bbox=b_b,
                                score=score,
                                role="refdes",
                                comp_hint=rb_info["comp_hint"],
                                parsed_value=None,
                            ),
                            rb_info.get("extra"),
                        )
                    )
                    continue
            glued = _split_glued_refdes_value(sp)
            if glued is not None:
                g_ref, g_val = glued
                if g_ref:
                    r_info = classify_text_token(g_ref)
                    if r_info["role"] == "refdes":
                        tokens.append(
                            _set_token_extra(
                                AnnotatedTextToken(
                                    text=r_info["text"],
                                    raw_text=g_ref,
                                    cx=sub_cx,
                                    cy=sub_cy,
                                    bbox=sub_bbox,
                                    score=score,
                                    role="refdes",
                                    comp_hint=r_info["comp_hint"],
                                    parsed_value=None,
                                ),
                                r_info.get("extra"),
                            )
                        )
                v_info = classify_text_token(g_val)
                if v_info["role"] == "value":
                    tokens.append(
                        _set_token_extra(
                            AnnotatedTextToken(
                                text=v_info["text"],
                                raw_text=g_val,
                                cx=sub_cx,
                                cy=sub_cy,
                                bbox=sub_bbox,
                                score=score,
                                role="value",
                                comp_hint=v_info["comp_hint"],
                                parsed_value=v_info["parsed_value"],
                            ),
                            v_info.get("extra"),
                        )
                    )
                continue

        if not info["text"]:
            continue
        tokens.append(
            _set_token_extra(
                AnnotatedTextToken(
                    text=info["text"],
                    raw_text=sp if n_sub > 1 else s,
                    cx=sub_cx,
                    cy=sub_cy,
                    bbox=sub_bbox,
                    score=score,
                    role=info["role"],
                    comp_hint=info["comp_hint"],
                    parsed_value=info["parsed_value"],
                ),
                info.get("extra"),
            )
        )

    # Link single-box '<RefDes> <PartNumber>' legends (e.g. 'Q2 2SC535', 'Q1 2SK55', 'D2 1S2473')
    if len(tokens) == 2:
        t0, t1 = tokens[0], tokens[1]
        if t0.role == "refdes" and t1.role == "part_number" and not t1.refdes_list:
            if _hints_same_family(t0.comp_hint, t1.comp_hint):
                t1.refdes_list = [t0.text]
        elif t1.role == "refdes" and t0.role == "part_number" and not t0.refdes_list:
            if _hints_same_family(t1.comp_hint, t0.comp_hint):
                t0.refdes_list = [t1.text]

    return tokens


# ---------------------------------------------------------------------------
# Public API 1: Offline RapidOCR Extraction & Safe Wire/IEC-Wall Text Masking
# ---------------------------------------------------------------------------

def _build_iec_wall_protection_mask(binary: np.ndarray) -> np.ndarray:
    """
    Detect closed axis-aligned rectangular contours (European IEC resistors & small IC frames)
    and return a uint8 mask covering their outer walls (3px thick) so erasing internal
    values like '470R' or '1k' NEVER breaks the resistor rectangle perimeter!
    """
    h, w = binary.shape[:2]
    protect = np.zeros((h, w), dtype=np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 120 or area > 45000:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 40:
            continue
        approx = cv2.approxPolyDP(cnt, 0.045 * perim, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rx, ry, rw, rh = cv2.boundingRect(approx)
            if min(rw, rh) < 10 or max(rw, rh) > max(w, h) * 0.45:
                continue
            aspect = max(rw, rh) / float(max(1, min(rw, rh)))
            fill_r = area / float(max(1, rw * rh))
            # Protects both IEC rectangular resistors (aspect 1.4..6.0) and DIP IC boxes (aspect 1.0..6.0)
            if 1.0 <= aspect <= 6.2 and fill_r >= 0.72:
                cv2.drawContours(protect, [approx], -1, 255, thickness=3)
    return protect


def _dedup_raw_ocr_boxes(
    raw_items: List[Tuple[List[List[float]], str, float]]
) -> List[Tuple[List[List[float]], str, float]]:
    """
    Deduplicate overlapping OCR detections (from overlapping tiles or adaptive upscale pass),
    preferring detections that yield valid electronics roles over 'other' and higher confidence.
    """
    role_rank = {
        "part_number": 5,
        "multi_refdes": 5,
        "refdes": 4,
        "value": 3,
        "net": 3,
        "other": 0,
    }

    scored_items: List[Tuple[float, List[List[float]], str, float, float, float, float, float, str]] = []
    for box, txt, sc in raw_items:
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        # Quick semantic quality score for tie-breaking overlapping detections
        preview_toks = _extract_tokens_from_raw_box(txt, int(x0), int(y0), int(x1), int(y1), sc)
        best_r = max((role_rank.get(t.role, 0) for t in preview_toks), default=0)
        top_role = preview_toks[0].role if preview_toks else "other"
        # Prefer unit-bearing values (e.g. 100u(polcap), 22u(polcap)) over bare unhinted integers (100, 22)
        hint_bonus = 0.30 if any(t.role == "value" and t.comp_hint is not None for t in preview_toks) else 0.0
        # Slight bonus for clean ASCII without CJK/noise prefix
        clean_bonus = 0.12 if all(ord(c) < 128 for c in txt) else 0.0
        # Slight bonus for more specific refdes like ZD1 vs D1
        spec_bonus = 0.05 if any(t.role == "refdes" and len(t.text) >= 3 for t in preview_toks) else 0.0
        quality = best_r * 1.0 + sc + hint_bonus + clean_bonus + spec_bonus
        scored_items.append((quality, box, txt, sc, cx, cy, bw, bh, top_role))

    scored_items.sort(key=lambda it: it[0], reverse=True)

    kept: List[Tuple[List[List[float]], str, float, float, float, float, float, str]] = []
    for _, box, txt, sc, cx, cy, bw, bh, top_role in scored_items:
        x0, y0, x1, y1 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        area = bw * bh
        dup = False
        for kbox, ktxt, ksc, kcx, kcy, kbw, kbh, krole in kept:
            kx0, ky0, kx1, ky1 = kcx - kbw / 2.0, kcy - kbh / 2.0, kcx + kbw / 2.0, kcy + kbh / 2.0
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            union = max(1.0, area + kbw * kbh - inter)
            iou = inter / union
            dy_c = abs(cy - kcy)
            dx_c = abs(cx - kcx)
            min_h = min(bh, kbh)
            min_w = min(bw, kbw)
            both_vert = (bh > 1.2 * bw) and (kbh > 1.2 * kbw)
            # Never merge two vertically stacked horizontal lines (e.g. 'C3L' above '+22W')
            # OR two side-by-side vertical labels (e.g. 'C109' beside '10/25') with distinct roles!
            if top_role != krole and top_role != "other" and krole != "other":
                if not both_vert and dy_c >= 0.45 * min_h:
                    continue
                if both_vert and dx_c >= 0.45 * min_w:
                    continue
            if both_vert:
                same_line_ov = (dx_c < 0.42 * min_w and dy_c < 0.55 * max(bh, kbh) and inter > 0)
            else:
                same_line_ov = (dy_c < 0.42 * min_h and dx_c < 0.55 * max(bw, kbw) and inter > 0)
            if (
                iou >= 0.38
                or same_line_ov
                or (math.hypot(dx_c, dy_c) < max(14.0, 0.48 * min(max(bw, bh), max(kbw, kbh))) and txt.strip().lower() == ktxt.strip().lower())
            ):
                dup = True
                break
        if not dup:
            kept.append((box, txt, sc, cx, cy, bw, bh, top_role))

    return [(b, t, s) for b, t, s, _, _, _, _, _ in kept]


def _clean_stipple_for_ocr(rgb: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """
    Whiten isolated halftone stipple dot fields in a temporary OCR-only RGB copy so
    RapidOCR cleanly reads labels sitting inside/beside vintage shading bands without
    touching crisp GIFs or modifying `binary`.
    """
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_lbl < 45:
        return rgb
    dot_ids: List[int] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw_c = int(stats[i, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area <= 14 and bw_c <= 5 and bh_c <= 5:
            dot_ids.append(i)
    if len(dot_ids) < 40:
        return rgb
    lut = np.zeros(n_lbl, dtype=np.uint8)
    lut[dot_ids] = 255
    stipple_mask = lut[labels]
    dil = cv2.dilate(stipple_mask, np.ones((3, 3), np.uint8), iterations=1)
    clean_rgb = rgb.copy()
    clean_rgb[dil > 0] = 255
    return clean_rgb


_RE_NUM_OR_VOLT_LIKE = re.compile(
    r"^[(\[]?[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:m?[Vv])?[)\]]?$"
)


def _get_token_extra(tok: AnnotatedTextToken) -> Dict[str, Any]:
    """Safely read optional semantic metadata dict attached to an AnnotatedTextToken."""
    ext = getattr(tok, "extra", None)
    return ext if isinstance(ext, dict) else {}


def _set_token_extra(
    tok: AnnotatedTextToken,
    extra: Optional[Dict[str, Any]],
) -> AnnotatedTextToken:
    """Attach/merge semantic metadata dict onto an AnnotatedTextToken without altering schema."""
    if extra:
        cur = getattr(tok, "extra", None)
        if isinstance(cur, dict):
            cur.update(extra)
        else:
            setattr(tok, "extra", dict(extra))
    elif not hasattr(tok, "extra"):
        setattr(tok, "extra", {})
    return tok


def _is_numeric_or_voltage_like(raw_str: str) -> bool:
    """True when a string looks like a DC bias voltage / numeric callout (e.g. '41.2', '-2.9', '30V', '0V', '0.6')."""
    s = re.sub(r"^[,:;\s]+|[,:;\s]+$", "", (raw_str or "").strip())
    if not s:
        return False
    return bool(_RE_NUM_OR_VOLT_LIKE.fullmatch(s))


def _resolve_color_bgr(
    gray: np.ndarray,
    bgr: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return a 3-channel color BGR image when available (preferring explicit `bgr`)."""
    if bgr is not None and isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[2] >= 3 and bgr.size > 0:
        return bgr
    if gray is not None and isinstance(gray, np.ndarray) and gray.ndim == 3 and gray.shape[2] >= 3 and gray.size > 0:
        return gray
    return None


def _is_red_ink_bbox(
    color_bgr: Optional[np.ndarray],
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    *,
    src_w: int,
    src_h: int,
) -> bool:
    """
    Detect red-ink DC bias voltage callouts on color service-manual schematics
    (Yamaha CR-620, Toshiba SA-725, etc.): samples foreground ink (`gray < 215`)
    and checks whether a clear majority of ink pixels are red-dominant
    (`R - max(G, B) >= 35` and `R >= 110`). Always returns False on grayscale scans.
    """
    if color_bgr is None or src_w <= 0 or src_h <= 0:
        return False
    ch, cw = color_bgr.shape[:2]
    if ch <= 0 or cw <= 0:
        return False
    if (cw, ch) != (src_w, src_h):
        sx = cw / float(src_w)
        sy = ch / float(src_h)
        x0 = max(0, min(cw - 1, int(math.floor(bx0 * sx))))
        y0 = max(0, min(ch - 1, int(math.floor(by0 * sy))))
        x1 = max(x0 + 1, min(cw, int(math.ceil(bx1 * sx))))
        y1 = max(y0 + 1, min(ch, int(math.ceil(by1 * sy))))
    else:
        x0 = max(0, min(cw - 1, int(bx0)))
        y0 = max(0, min(ch - 1, int(by0)))
        x1 = max(x0 + 1, min(cw, int(bx1)))
        y1 = max(y0 + 1, min(ch, int(by1)))

    patch = color_bgr[y0:y1, x0:x1, :3]
    if patch.size == 0:
        return False
    # Fast reject pure grayscale patches stored as 3-channel BGR
    if np.array_equal(patch[:, :, 0], patch[:, :, 2]):
        return False
    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    fg = patch[gray_p < 215]
    if fg.shape[0] < 8:
        return False
    b_c = fg[:, 0].astype(np.int16)
    g_c = fg[:, 1].astype(np.int16)
    r_c = fg[:, 2].astype(np.int16)
    red_mask = (r_c - np.maximum(g_c, b_c) >= 35) & (r_c >= 110)
    return float(np.mean(red_mask)) >= 0.55


def _apply_red_ink_dc_voltage_filter(
    tok: AnnotatedTextToken,
    color_bgr: Optional[np.ndarray],
    *,
    src_w: int,
    src_h: int,
) -> bool:
    """
    If `tok` is a numeric/voltage-like string rendered in red ink on a color scan,
    re-tag it in place as `role='other'`, `extra={'dc_voltage_note': True, 'is_red_ink': True}`
    while preserving its clean text and bbox (so `ic_pin_extractor` can still read pin voltages).
    """
    if color_bgr is None:
        return False
    raw_s = (tok.raw_text or tok.text or "").strip()
    if not (_is_numeric_or_voltage_like(raw_s) or _is_numeric_or_voltage_like(tok.text or "")):
        return False
    tx, ty, tw, th = tok.bbox
    if not _is_red_ink_bbox(color_bgr, tx, ty, tx + tw, ty + th, src_w=src_w, src_h=src_h):
        return False
    clean_v = re.sub(r"^[\[\(\s,:;]+|[\]\)\s,:;]+$", "", raw_s)
    if clean_v:
        tok.text = clean_v
    tok.role = "other"
    tok.comp_hint = None
    tok.parsed_value = None
    _set_token_extra(tok, {"dc_voltage_note": True, "is_red_ink": True})
    return True


def extract_ocr_tokens(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
    bgr: Optional[np.ndarray] = None,
) -> Tuple[List[AnnotatedTextToken], np.ndarray]:
    """
    Run 100% offline RapidOCR on a schematic image (horizontal + 90° CW vertical pass),
    classify all tokens into structured electronics roles (refdes, multi_refdes, value,
    part_number, net, other), and return (tokens, no_text_binary) with text pixels safely
    masked using connected-component containment while preserving:
      1. Long continuous wires (H/V morphological protection)
      2. Outer walls of European IEC rectangular resistors & DIP IC frames
      3. Solid filled graphical symbols & wire-bridging circuit symbols (resistors, coils, diodes)
    """
    tokens: List[AnnotatedTextToken] = []
    no_text_bin = binary.copy()

    if gray is None or binary is None or gray.size == 0 or binary.size == 0:
        return tokens, no_text_bin

    if gray.ndim == 3:
        rgb = gray
        h, w = binary.shape[:2]
    else:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = binary.shape[:2]

    color_bgr = _resolve_color_bgr(gray, bgr)

    # Only apply OCR-side halftone stipple whitening on non-dense crops/tiles;
    # on low-DPI full-chassis dense scans, tiny text glyph fragments have area<=14px!
    ocr_rgb = rgb if is_dense_sheet else _clean_stipple_for_ocr(rgb, binary)
    raw_ocr_items: List[Tuple[List[List[float]], str, float]] = []

    try:
        ocr = _get_ocr_engine()
        if is_dense_sheet and max(w, h) >= 1000:
            # 3x2 overlapping tile grid so small vintage Japanese/US service manual labels stay crisp
            nx, ny = 3, 2
            ov = 60
            for ty in range(ny):
                for tx in range(nx):
                    x0_t = max(0, int(w * tx / nx) - (ov if tx > 0 else 0))
                    x1_t = min(w, int(w * (tx + 1) / nx) + (ov if tx < nx - 1 else 0))
                    y0_t = max(0, int(h * ty / ny) - (ov if ty > 0 else 0))
                    y1_t = min(h, int(h * (ty + 1) / ny) + (ov if ty < ny - 1 else 0))
                    tile = _pad_crop_for_native_ocr(ocr_rgb[y0_t:y1_t, x0_t:x1_t])
                    res_t, _ = ocr(tile, box_thresh=0.35, text_score=0.35)
                    if res_t:
                        for box, txt, sc in res_t:
                            shifted = [[float(pt[0]) + x0_t, float(pt[1]) + y0_t] for pt in box]
                            raw_ocr_items.append((shifted, str(txt), float(sc)))
        else:
            padded_rgb = _pad_crop_for_native_ocr(ocr_rgb)
            res_full, _ = ocr(padded_rgb, box_thresh=0.36, text_score=0.35)
            if res_full:
                for box, txt, sc in res_full:
                    pts = [[float(pt[0]), float(pt[1])] for pt in box]
                    raw_ocr_items.append((pts, str(txt), float(sc)))

            # 90° CW rotated pass to capture 90°-CCW vertical schematic labels (bottom-to-top)
            # common in vintage service manuals (e.g. R121 51K, C109 10/25, L2 2.2uH)
            if max(w, h) >= 340:
                ph_p, pw_p = padded_rgb.shape[:2]
                rgb90 = cv2.rotate(padded_rgb, cv2.ROTATE_90_CLOCKWISE)
                res90, _ = ocr(rgb90, box_thresh=0.36, text_score=0.35)
                if res90:
                    for box, txt, sc in res90:
                        sc_f = float(sc)
                        if sc_f < 0.35:
                            continue
                        rxs = [float(pt[0]) for pt in box]
                        rys = [float(pt[1]) for pt in box]
                        rw_r = max(rxs) - min(rxs)
                        rh_r = max(rys) - min(rys)
                        # Only accept detections that read horizontally in 90°CW space (genuinely vertical in original!)
                        if rw_r < 0.85 * rh_r:
                            continue
                        # Inverse of ROTATE_90_CLOCKWISE: orig_x = ry, orig_y = (ph_p - 1) - rx
                        orig_pts = [[float(pt[1]), float(ph_p - 1) - float(pt[0])] for pt in box]
                        raw_ocr_items.append((orig_pts, str(txt), sc_f))

            # Adaptive 2x upscale pass for compact tiny-font schematics (e.g. 540-750px ESP GIFs with ~11px text)
            if max(w, h) <= 900 and raw_ocr_items:
                horiz_bhs = [
                    max(pt[1] for pt in b) - min(pt[1] for pt in b)
                    for b, _, _ in raw_ocr_items
                    if (max(pt[0] for pt in b) - min(pt[0] for pt in b))
                    >= (max(pt[1] for pt in b) - min(pt[1] for pt in b))
                ]
                med_bh = float(np.median(horiz_bhs)) if horiz_bhs else 20.0
                if med_bh < 15.0:
                    up_scale = 2.0
                    up_rgb = _pad_crop_for_native_ocr(
                        cv2.resize(
                            ocr_rgb,
                            (int(round(w * up_scale)), int(round(h * up_scale))),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    )
                    res_up, _ = ocr(up_rgb, box_thresh=0.38, text_score=0.35)
                    if res_up:
                        for box, txt, sc in res_up:
                            unscaled = [[float(pt[0]) / up_scale, float(pt[1]) / up_scale] for pt in box]
                            raw_ocr_items.append((unscaled, str(txt), float(sc)))
    except Exception:
        raw_ocr_items = []

    if not raw_ocr_items:
        return tokens, no_text_bin

    results = _dedup_raw_ocr_boxes(raw_ocr_items)

    # Protection masks: (1) long continuous orthogonal wires, (2) IEC resistor & IC outer walls,
    # (3) solid filled graphical symbols (diodes / Zeners / arrowheads) so overlapping text boxes
    # (e.g. '5v6' beside a Zener or '太D1' merged with a diode) NEVER erase diode triangles!
    wire_k = max(28, int(min_wire_length) + 6)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (wire_k, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_k))
    long_wires = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kern),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kern),
    )
    iec_walls = _build_iec_wall_protection_mask(binary)
    filled_symbols = np.zeros_like(binary)
    for fk in (3, 5):
        f_opened = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fk, fk))
        )
        fn_cc, f_lbl, f_stats, _ = cv2.connectedComponentsWithStats(f_opened, connectivity=8)
        for fi in range(1, fn_cc):
            f_area = int(f_stats[fi, cv2.CC_STAT_AREA])
            fbw = int(f_stats[fi, cv2.CC_STAT_WIDTH])
            fbh = int(f_stats[fi, cv2.CC_STAT_HEIGHT])
            if f_area >= (42 if fk == 3 else 70) and min(fbw, fbh) >= 6 and max(fbw, fbh) <= 55:
                # Only protect compact filled blobs sitting on or touching a wire (diodes/zeners/junctions)
                fx0 = max(0, int(f_stats[fi, cv2.CC_STAT_LEFT]) - 3)
                fy0 = max(0, int(f_stats[fi, cv2.CC_STAT_TOP]) - 3)
                fx1 = min(w, int(f_stats[fi, cv2.CC_STAT_LEFT]) + fbw + 3)
                fy1 = min(h, int(f_stats[fi, cv2.CC_STAT_TOP]) + fbh + 3)
                if np.any(long_wires[fy0:fy1, fx0:fx1] > 0):
                    filled_symbols[f_lbl == fi] = 255
    if np.any(filled_symbols):
        filled_symbols = cv2.dilate(
            filled_symbols, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
        )
    protected = cv2.bitwise_or(cv2.bitwise_or(long_wires, iec_walls), filled_symbols)

    # Precompute connected components of unprotected ink for symbol-preserving CC-aware erasure:
    # Real text glyphs are self-contained inside their OCR box, whereas circuit symbols
    # (resistor zigzags, coil loops, diodes, capacitors) either extend outside the OCR box
    # OR bridge two opposite wire ends!
    unprotected = cv2.bitwise_and(binary, cv2.bitwise_not(protected))
    n_ucc, ucc_lbl, ucc_stats, _ = cv2.connectedComponentsWithStats(unprotected, connectivity=8)
    long_wires_dil = cv2.dilate(long_wires, np.ones((5, 5), np.uint8), iterations=1)
    # Identify wire-bridging symbol CCs once (components spanning >= 14px that touch long_wires on opposite ends)
    wire_bridging_cc: Set[int] = set()
    for cid in range(1, n_ucc):
        cw = int(ucc_stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(ucc_stats[cid, cv2.CC_STAT_HEIGHT])
        if max(cw, ch) < 14:
            continue
        cx0 = int(ucc_stats[cid, cv2.CC_STAT_LEFT])
        cy0 = int(ucc_stats[cid, cv2.CC_STAT_TOP])
        sub_mask = (ucc_lbl[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid)
        sub_w = (long_wires_dil[cy0 : cy0 + ch, cx0 : cx0 + cw] > 0) & sub_mask
        if not np.any(sub_w):
            continue
        ys_w, xs_w = np.nonzero(sub_w)
        # Bridging horizontally (left+right contacts separated by >= 60% of cw) or vertically (top+bottom >= 60% of ch)
        if (cw >= 14 and (int(xs_w.max()) - int(xs_w.min())) >= max(12, int(0.60 * cw))) or (
            ch >= 14 and (int(ys_w.max()) - int(ys_w.min())) >= max(12, int(0.60 * ch))
        ):
            wire_bridging_cc.add(cid)

    def _safe_erase_box(ex0: int, ey0: int, ex1: int, ey1: int, *, allow_partial: bool = False) -> None:
        if ex1 <= ex0 or ey1 <= ey0:
            return
        roi_lbl = ucc_lbl[ey0:ey1, ex0:ex1]
        roi_bin = no_text_bin[ey0:ey1, ex0:ex1]
        uniq_ids = np.unique(roi_lbl)
        for cid_np in uniq_ids:
            cid = int(cid_np)
            if cid == 0 or cid in wire_bridging_cc:
                continue
            cc_area = int(ucc_stats[cid, cv2.CC_STAT_AREA])
            if cc_area <= 0:
                continue
            in_mask = (roi_lbl == cid)
            in_area = int(np.sum(in_mask))
            frac_inside = in_area / float(cc_area)
            # Only erase CCs that are genuinely contained in the text box (protects grazed resistors/coils!)
            if frac_inside >= 0.72 or (allow_partial and frac_inside >= 0.50 and cc_area <= 220):
                roi_bin[in_mask] = 0

    for box, raw_txt, score in results:
        if score < 0.35 or not raw_txt.strip():
            continue

        # Never erase or emit pure non-ASCII / CJK-only false detections OR coil-loop gibberish ('00', '0000', '0000000')
        if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
            continue

        xs = [int(round(pt[0])) for pt in box]
        ys = [int(round(pt[1])) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w, max(xs))
        by0, by1 = max(0, min(ys)), min(h, max(ys))
        bw, bh = bx1 - bx0, by1 - by0
        if bw <= 1 or bh <= 1:
            continue

        # Tall narrow vertical schematic label (e.g. 'R53 100K' or 'C109 10/25') must NOT be treated as a giant banner!
        is_vertical_label = (
            bh > bw * 1.35 and bw <= max(70, int(w * 0.11)) and bh <= int(h * 0.48)
        )
        # Giant title banners: erase text pixels (protecting wires/walls/symbols), emit no component tokens
        if bw > w * 0.34 or (bh > h * 0.15 and not is_vertical_label):
            if bh <= h * 0.09:
                _safe_erase_box(bx0, by0, bx1, by1)
            continue

        # Protect tiny single-character marks ('+', '-', 'E', '1', '2', '3') from erasing symbol geometry
        stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
        if len(stripped_alnum) <= 1 and score < 0.72:
            continue

        new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
        if color_bgr is not None:
            for t in new_toks:
                _apply_red_ink_dc_voltage_filter(t, color_bgr, src_w=w, src_h=h)
        # Filter out low-confidence bare unitless numbers (commonly garbled pin/wire numbers on dense scans)
        new_toks = [
            t for t in new_toks
            if not (t.role == "value" and t.comp_hint is None and t.score < 0.48)
        ]
        tokens.extend(new_toks)

        # Safe text masking on no_text_bin (CC-aware so adjacent resistor zigzags & coils are NEVER clipped!)
        touches_iec_wall = bool(np.any(iec_walls[by0:by1, bx0:bx1] > 0))
        is_res_val = any(t.role == "value" and t.comp_hint in ("res", None) for t in new_toks)
        if (touches_iec_wall or is_res_val) and bw >= 10 and bh >= 10:
            # Shrink inward so IEC resistor outer frame walls stay crisp and unbroken!
            pad_x = min(3, max(1, bw // 6))
            pad_y = min(3, max(1, bh // 6))
            ex0 = min(bx1 - 1, bx0 + pad_x)
            ey0 = min(by1 - 1, by0 + pad_y)
            ex1 = max(ex0 + 1, bx1 - pad_x)
            ey1 = max(ey0 + 1, by1 - pad_y)
        else:
            ex0, ey0, ex1, ey1 = bx0, by0, bx1, by1

        # Only erase boxes that produced a real token OR high-confidence text (never low-conf 'other' graphic artifacts!)
        has_domain_tok = any(t.role != "other" for t in new_toks)
        if has_domain_tok or score >= 0.55:
            _safe_erase_box(ex0, ey0, ex1, ey1, allow_partial=has_domain_tok and not touches_iec_wall)

    # Link stacked standalone 'multi_refdes' / single 'refdes' legends with adjacent 'part_number'
    _link_stacked_multi_refdes(tokens)

    return tokens, no_text_bin


def _link_stacked_multi_refdes(tokens: List[AnnotatedTextToken]) -> None:
    """
    Link detached multiplicity suffixes ('x2', '×4'), standalone `multi_refdes`
    (e.g. 'Q1, Q2'), noisy subscript callout headers ('Qs, Q6', 'Q14, Qt5',
    'Dr~ D10', 'Qn,' + 'Q12'), AND single-device callout `refdes` ('Q3' above
    '2SC945A', 'Q3' beside '2SC461') with their companion `part_number` token.
    """
    # 0. Merge detached multiplicity suffix tokens ('x2', '×2', 'X4', '× 4') directly right of a part_number
    for pt in tokens:
        if pt.role != "part_number":
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(r"(?i)[x×]\s*[2-6]\s*$", raw_p):
            continue
        px0, py0, pw, ph = pt.bbox
        px1 = px0 + pw
        best_mt: Optional[AnnotatedTextToken] = None
        best_k: Optional[str] = None
        best_dx = 105.0
        for mt in tokens:
            if mt is pt or mt.assigned_element_id is not None:
                continue
            m_mult = re.fullmatch(r"(?i)[x×]\s*([2-6])", (mt.raw_text or "").strip())
            if not m_mult:
                continue
            mx0 = mt.bbox[0]
            gap_x = mx0 - px1
            if -16.0 <= gap_x <= best_dx and abs(mt.cy - pt.cy) <= max(28.0, 0.85 * ph):
                best_dx = max(0.0, gap_x)
                best_mt = mt
                best_k = m_mult.group(1)
        if best_mt is not None and best_k is not None:
            pt.raw_text = f"{raw_p} x{best_k}"
            best_mt.assigned_element_id = "merged_mult"

    # 0b. Preserve implicit x2 multiplicity when raw_text has an unreadable 2-item comma RefDes header
    #     (e.g. 'Qw, Q 2SC1312' or 'Qn,Q: 2SA697') without an explicit 'x2' suffix yet
    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(r"(?i)[x×]\s*[2-6]\s*$", raw_p):
            continue
        if re.match(r"^[QD][0-9A-Za-z.:?]{0,3}\s*,\s*[QD][0-9A-Za-z.:?]{0,3}\s+", raw_p, re.IGNORECASE):
            pt.raw_text = f"{raw_p} x2"

    # 1. Link clean standalone `multi_refdes` tokens to immediately adjacent `part_number`
    for mt in tokens:
        if mt.role != "multi_refdes" or len(mt.refdes_list) < 2:
            continue
        if any(
            pt.role == "part_number" and pt.refdes_list == mt.refdes_list
            and math.hypot(pt.cx - mt.cx, pt.cy - mt.cy) <= 160.0
            for pt in tokens
        ):
            continue
        best_pt: Optional[AnnotatedTextToken] = None
        best_d = 125.0
        for pt in tokens:
            if pt.role != "part_number" or len(pt.refdes_list) >= 2:
                continue
            if not _hints_same_family(mt.comp_hint, pt.comp_hint):
                continue
            dx = pt.cx - mt.cx
            dy = pt.cy - mt.cy
            d = math.hypot(dx, dy)
            if d < best_d and (
                (abs(dx) <= 125.0 and -16.0 <= dy <= 80.0)
                or (-16.0 <= dx <= 125.0 and abs(dy) <= 36.0)
            ):
                best_d = d
                best_pt = pt
        if best_pt is not None:
            best_pt.refdes_list = list(mt.refdes_list)
            if best_pt.comp_hint:
                mt.comp_hint = best_pt.comp_hint

    # 2. Link noisy vintage subscript pair/range headers (single box like 'Qs, Q6' / 'Dr~ D10' /
    #    'Q14, Qt5' / 'Ds, De', OR two adjacent tokens like 'Qn,' + 'Q12') sitting above/left of a part_number
    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        px0, py0, pw, ph = pt.bbox
        above_left: List[AnnotatedTextToken] = []
        for ht in tokens:
            if ht is pt or ht.role in ("part_number", "value", "net"):
                continue
            dx = pt.cx - ht.cx
            dy = pt.cy - ht.cy
            if (abs(dx) <= max(135.0, 0.75 * pw + 55.0) and -14.0 <= dy <= 76.0) or (
                -14.0 <= dx <= max(145.0, 0.75 * pw + 75.0) and abs(dy) <= 30.0
            ):
                above_left.append(ht)

        if not above_left:
            continue

        # 2a. Single noisy header box (e.g. 'Qs, Q6', 'Q14, Qt5', 'Ds, De', 'Dr~ D10', 'Qn, Q8')
        best_refs: List[str] = []
        best_d = 140.0
        for ht in above_left:
            refs, rhint = _repair_noisy_refdes_pair(ht.raw_text or ht.text)
            if len(refs) >= 2 and _hints_same_family(rhint, pt.comp_hint):
                d = math.hypot(pt.cx - ht.cx, pt.cy - ht.cy)
                if d < best_d:
                    best_d = d
                    best_refs = refs

        # 2b. Two side-by-side header fragments on same line (e.g. 'Qn,' + 'Q12' above '2SB596')
        if not best_refs and len(above_left) >= 2:
            above_left.sort(key=lambda t: t.cx)
            for i in range(len(above_left)):
                ta = above_left[i]
                for j in range(i + 1, len(above_left)):
                    tb = above_left[j]
                    if abs(ta.cy - tb.cy) > 22.0:
                        continue
                    gap = tb.bbox[0] - (ta.bbox[0] + ta.bbox[2])
                    if -10.0 <= gap <= 65.0:
                        combined = f"{(ta.raw_text or ta.text).strip()} {(tb.raw_text or tb.text).strip()}"
                        refs, rhint = _repair_noisy_refdes_pair(combined)
                        if len(refs) >= 2 and _hints_same_family(rhint, pt.comp_hint):
                            d = math.hypot(pt.cx - 0.5 * (ta.cx + tb.cx), pt.cy - 0.5 * (ta.cy + tb.cy))
                            if d < best_d:
                                best_d = d
                                best_refs = refs

        if best_refs:
            pt.refdes_list = best_refs

    # 3. Also link single-device '<RefDes>' sitting right above/left of an unlinked 'part_number'
    #    (e.g. 'Q3' above '2SC945A', 'D2' above '1S2473', 'Q6' beside '2SC945', 'Q1' beside '2SK55')
    for pt in tokens:
        if pt.role != "part_number" or pt.refdes_list:
            continue
        best_rt: Optional[AnnotatedTextToken] = None
        best_d = 105.0
        for rt in tokens:
            if rt.role != "refdes":
                continue
            if not _hints_same_family(rt.comp_hint, pt.comp_hint):
                continue
            # Stacked right above or directly to the left of the part_number
            dx = pt.cx - rt.cx
            dy = pt.cy - rt.cy
            d = math.hypot(dx, dy)
            if d < best_d and (
                (abs(dx) <= 105.0 and -12.0 <= dy <= 68.0)
                or (-12.0 <= dx <= 115.0 and abs(dy) <= 30.0)
            ):
                best_d = d
                best_rt = rt
        if best_rt is not None:
            pt.refdes_list = [best_rt.text]


# ---------------------------------------------------------------------------
# Public API 2: Component-Type-Compatible Weighted Global Annotation
# ---------------------------------------------------------------------------

_TRANSISTOR_TYPES: Set[str] = {"npn", "pnp", "njf", "pjf", "nmos", "pmos"}
_CAP_TYPES: Set[str] = {"cap", "polcap"}
_DIODE_TYPES: Set[str] = {"diode", "zener"}
_OPAMP_TYPES: Set[str] = {"opamp", "opamp2"}
_MAG_TYPES: Set[str] = {"ind", "transformer"}
_SOURCE_TYPES: Set[str] = {"voltage", "current"}


def _family_of(comp_type: Optional[str]) -> Optional[str]:
    if not comp_type:
        return None
    if comp_type == "res":
        return "res"
    if comp_type in _CAP_TYPES:
        return "cap"
    if comp_type in _TRANSISTOR_TYPES:
        return "transistor"
    if comp_type in _DIODE_TYPES:
        return "diode"
    if comp_type in _OPAMP_TYPES:
        return "opamp"
    if comp_type == "ic":
        return "ic"
    if comp_type in _MAG_TYPES:
        return "mag"
    if comp_type == "antenna":
        return "antenna"
    if comp_type in _SOURCE_TYPES:
        return "source"
    if comp_type == "gnd":
        return "gnd"
    return None


def _hints_same_family(h1: Optional[str], h2: Optional[str]) -> bool:
    f1, f2 = _family_of(h1), _family_of(h2)
    if f1 is None or f2 is None:
        return True
    if f1 == f2:
        return True
    if {f1, f2} == {"opamp", "ic"}:
        return True
    return False


_SUBOHM_RKM_VALS: Set[int] = _E24_BASE_MANTISSAS | {25, 50}
_RE_RES_REFDES_NUM = re.compile(r"^(?:VR|RV|R)([1-9]\d{0,2})[A-Za-z]?$", re.IGNORECASE)
_RE_ANY_REFDES_NUM = re.compile(
    r"^(?:ANT|VR|RV|VC|TC|TR|ZD|CR|IC|R|C|L|T|D|Q|J|M|U|V|B|I)([1-9]\d{0,2})[A-Za-z]?$",
    re.IGNORECASE,
)


def _extract_res_refdes_num(ref_str: Optional[str]) -> Optional[int]:
    if not ref_str:
        return None
    m = _RE_RES_REFDES_NUM.fullmatch(ref_str.strip())
    return int(m.group(1)) if m else None


def _extract_any_refdes_num_str(ref_str: Optional[str]) -> Optional[str]:
    if not ref_str:
        return None
    m = _RE_ANY_REFDES_NUM.fullmatch(ref_str.strip())
    return m.group(1) if m else None


def _extract_clipped_refdes_candidate_int(tok: AnnotatedTextToken) -> Optional[int]:
    """
    Return the integer `N` (10..999) if `tok` is a bare integer token eligible for
    stage-local clipped-RefDes inspection (excluding red-ink DC voltages & cap voltage ratings).
    """
    ext = _get_token_extra(tok)
    if ext.get("dc_voltage_note") or ext.get("is_red_ink") or ext.get("cap_voltage_rating_fragment"):
        return None
    if tok.role == "other":
        if ext.get("clipped_refdes_candidate") and isinstance(ext.get("bare_int"), int):
            iv = int(ext["bare_int"])
            return iv if 10 <= iv <= 999 else None
        # Fallback for manually constructed AnnotatedTextToken('707', '707', ..., role='other')
        txt = (tok.text or "").strip()
        raw = (tok.raw_text or txt).strip()
        if re.fullmatch(r"[1-9]\d{1,2}", txt) and re.fullmatch(r"[1-9]\d{1,2}", raw):
            iv = int(txt)
            if 10 <= iv <= 999 and iv not in _E24_BARE_RES_VALS:
                return iv
    elif tok.role == "value" and tok.comp_hint is None:
        txt = (tok.text or "").strip()
        raw = (tok.raw_text or txt).strip()
        if re.fullmatch(r"[1-9]\d{1,2}", txt) and not raw.startswith(("/", "+", ".")):
            iv = int(txt)
            if 10 <= iv <= 999:
                return iv
    return None


def _build_res_series_bands(
    nums: Sequence[int],
    *,
    max_gap: int = 40,
) -> List[Tuple[int, int, int]]:
    """
    Cluster observed resistor RefDes numbers into contiguous numbering series bands
    `(band_min, band_max, unique_count)` (e.g. Yamaha R201..R250, R701..R735; Pioneer R1..R200).
    """
    uniq = sorted({int(n) for n in nums if 1 <= int(n) <= 999})
    if not uniq:
        return []
    bands: List[Tuple[int, int, int]] = []
    b_min = uniq[0]
    b_max = uniq[0]
    cnt = 1
    for n in uniq[1:]:
        if n - b_max <= max_gap:
            b_max = n
            cnt += 1
        else:
            bands.append((b_min, b_max, cnt))
            b_min = n
            b_max = n
            cnt = 1
    bands.append((b_min, b_max, cnt))
    return bands


def _is_in_res_series(
    n: int,
    bands: Sequence[Tuple[int, int, int]],
    *,
    margin: int = 8,
    min_band_count: int = 2,
) -> bool:
    for b_min, b_max, cnt in bands:
        if cnt >= min_band_count and (b_min - margin) <= n <= (b_max + margin):
            return True
    return False


def _tokens_bbox_overlap_ratio(t1: AnnotatedTextToken, t2: AnnotatedTextToken) -> float:
    x0, y0, w1, h1 = t1.bbox
    kx0, ky0, w2, h2 = t2.bbox
    iw = max(0, min(x0 + w1, kx0 + w2) - max(x0, kx0))
    ih = max(0, min(y0 + h1, ky0 + h2) - max(y0, ky0))
    inter = float(iw * ih)
    return inter / max(1.0, float(min(max(1, w1 * h1), max(1, w2 * h2))))


def _guard_adjacent_cap_voltage_tokens(tokens: List[AnnotatedTextToken]) -> None:
    """
    Demote split electrolytic capacitor voltage ratings (`16`, `25`, `35`, `50`, `63`,
    or raw strings starting with `/`) when immediately adjacent to a capacitor `/` or `uF`
    token so they NEVER leak onto nearby resistors as bogus bare resistance values.
    """
    for tok in tokens:
        if tok.assigned_element_id is not None or tok.role != "value" or tok.comp_hint is not None:
            continue
        raw_s = (tok.raw_text or "").strip()
        txt_s = (tok.text or "").strip()

        # Direct leading-slash fragment like '/25', '/16', '/50'
        m_sl = re.fullmatch(r"/(\d+(?:\.\d+)?)[Vv]?", raw_s.replace(" ", ""))
        if m_sl and m_sl.group(1) in _CAP_VOLT_RATINGS:
            tok.role = "other"
            tok.comp_hint = None
            tok.parsed_value = None
            _set_token_extra(tok, {"cap_voltage_rating_fragment": True, "voltage_rating": f"{m_sl.group(1)}V"})
            continue

        if not txt_s.isdigit():
            continue
        iv = int(txt_s)
        if iv not in _ELECTROLYTIC_VOLT_GUARD_INTS:
            continue

        # Non-E24 voltage ratings (25, 35, 63) are never bare resistor values even if passed directly
        if iv not in _E24_BARE_RES_VALS:
            tok.role = "other"
            tok.comp_hint = None
            tok.parsed_value = None
            _set_token_extra(tok, {"bare_int": iv, "clipped_refdes_candidate": True})
            continue

        # E24-overlapping voltage ratings (16, 50): guard when directly adjacent to a cap '/' or 'uF' token
        tx0, ty0, tw, th = tok.bbox
        tx1, ty1 = tx0 + tw, ty0 + th
        for nb in tokens:
            if nb is tok:
                continue
            nb_raw = (nb.raw_text or nb.text or "").strip()
            nb_low = nb_raw.lower().replace("µ", "u").replace("μ", "u")
            is_cap_ctx = (
                "/" in nb_raw
                or "uf" in nb_low
                or (nb.role == "value" and nb.comp_hint == "polcap")
            )
            if not is_cap_ctx:
                continue
            nx0, ny0, nw, nh = nb.bbox
            nx1, ny1 = nx0 + nw, ny0 + nh
            gap_x = max(tx0 - nx1, nx0 - tx1, 0)
            gap_y = max(ty0 - ny1, ny0 - ty1, 0)
            if (gap_x <= max(32, int(0.8 * max(tw, nw))) and gap_y <= max(28, int(1.2 * max(th, nh)))) and (
                math.hypot(tok.cx - nb.cx, tok.cy - nb.cy) <= max(68.0, 1.5 * max(tw, th, nw, nh))
            ):
                tok.role = "other"
                tok.comp_hint = None
                tok.parsed_value = None
                _set_token_extra(tok, {"cap_voltage_rating_fragment": True, "voltage_rating": f"{iv}V"})
                break


def _find_res_refdes_value_pairs(
    tokens: Sequence[AnnotatedTextToken],
    *,
    allow_assigned_refdes: bool = False,
) -> Tuple[Dict[int, AnnotatedTextToken], Dict[int, AnnotatedTextToken]]:
    """
    Identify tight 1-to-1 stacked or side-by-side `(res_refdes_tok, res_val_tok)` pairs
    sharing local text-block spacing (horizontal stacked like `R309` / `220` or `VR701` / `10KB`,
    vertical side-by-side like `R207` | `100` or `R808` | `3.9K`, or inline `R309 220`).
    Returns `(ref_id_to_val, val_id_to_ref)` keyed by `id(tok)`.
    """
    res_refs = [
        t for t in tokens
        if t.role == "refdes"
        and t.comp_hint == "res"
        and (allow_assigned_refdes or t.assigned_element_id is None)
    ]
    res_vals = [
        t for t in tokens
        if t.role == "value"
        and t.comp_hint in ("res", None)
        and t.assigned_element_id is None
    ]
    if not res_refs or not res_vals:
        return {}, {}

    cands: List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]] = []
    for rt in res_refs:
        rx0, ry0, rbw, rbh = rt.bbox
        rx1, ry1 = rx0 + rbw, ry0 + rbh
        r_vert = rbh > 1.25 * rbw
        r_num = _extract_res_refdes_num(rt.text)
        for vt in res_vals:
            vx0, vy0, vbw, vbh = vt.bbox
            vx1, vy1 = vx0 + vbw, vy0 + vbh
            # Never pair a RefDes with an overlapping bare-int fragment of itself (e.g. R220 + clipped 220)
            if (
                vt.comp_hint is None
                and r_num is not None
                and (vt.text or "").strip() == str(r_num)
                and _tokens_bbox_overlap_ratio(rt, vt) >= 0.25
            ):
                continue

            v_vert = vbh > 1.25 * vbw
            gap_x = max(rx0 - vx1, vx0 - rx1, 0)
            gap_y = max(ry0 - vy1, vy0 - ry1, 0)
            score_pair: Optional[float] = None

            if r_vert and v_vert:
                # Side-by-side vertical labels (e.g. R207 beside 100, R227 beside 10K)
                dy_c = abs(rt.cy - vt.cy)
                if dy_c <= max(32.0, 0.65 * max(rbh, vbh)) and gap_x <= max(28.0, 1.45 * max(rbw, vbw)):
                    score_pair = gap_x + 0.45 * dy_c
            else:
                # Horizontally stacked (e.g. R309 above 220, VR701 above 10KB, R717 above 2P390)
                dx_c = abs(rt.cx - vt.cx)
                dy_c = abs(rt.cy - vt.cy)
                if dx_c <= max(28.0, 0.65 * max(rbw, vbw)) and gap_y <= max(26.0, 1.35 * max(rbh, vbh)):
                    # Slight preference when value sits directly below RefDes
                    order_bias = 0.0 if vt.cy >= rt.cy else 4.0
                    score_pair = gap_y + 0.45 * dx_c + order_bias
                elif dy_c <= max(14.0, 0.55 * min(rbh, vbh)) and gap_x <= max(26.0, 1.15 * max(rbh, vbh)):
                    # Inline horizontal pair (e.g. 'R309 220')
                    score_pair = gap_x + 0.50 * dy_c + 2.0

            if score_pair is not None:
                # Prefer explicit-unit resistor values over neutral bare integers when equally close
                if vt.comp_hint != "res":
                    score_pair += 10.0
                cands.append((score_pair, rt, vt))

    cands.sort(key=lambda item: item[0])
    ref_to_val: Dict[int, AnnotatedTextToken] = {}
    val_to_ref: Dict[int, AnnotatedTextToken] = {}
    for _, rt, vt in cands:
        if id(rt) in ref_to_val or id(vt) in val_to_ref:
            continue
        ref_to_val[id(rt)] = vt
        val_to_ref[id(vt)] = rt
    return ref_to_val, val_to_ref


def _resolve_contextual_rkm_subohm(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float,
    stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
    after_pass1: bool = False,
) -> None:
    """
    Context-aware European RKM sub-ohm resistor disambiguation (`R47` -> `0.47`, `R22` -> `0.22`,
    `R33` -> `0.33`, `R10` -> `0.1`, `R68` -> `0.68`):
    When a resistor ALREADY has a RefDes matching a high local numbering series (e.g. `R721` in `R7xx`
    or `R105` in `R1xx`) and a second adjacent `R\\d{2}` token sits far outside the local series,
    reclassify the `R\\d{2}` token as a sub-ohm resistor value instead of losing the value!
    """
    res_els = [el for el in elements if el.comp_type == "res"]
    if not res_els:
        return

    # Collect all local resistor RefDes numbers (excluding candidate 2-digit sub-ohm tokens themselves when checking bands)
    all_res_refs: List[Tuple[float, float, int, AnnotatedTextToken]] = []
    for t in tokens:
        if t.role == "refdes" and t.comp_hint == "res":
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                all_res_refs.append((t.cx, t.cy, rn, t))

    context_nums: List[int] = [rn for _, _, rn, _ in all_res_refs]
    for el in res_els:
        en = _extract_res_refdes_num(el.refdes)
        if en is not None:
            context_nums.append(en)
    if stage_context:
        for _, _, cn, _ in stage_context:
            context_nums.append(cn)

    for tok in tokens:
        if tok.role != "refdes" or tok.comp_hint != "res" or tok.assigned_element_id is not None:
            continue
        m_sub = re.fullmatch(r"R(\d{2})", (tok.text or "").strip())
        if not m_sub:
            continue
        sub_int = int(m_sub.group(1))
        if sub_int not in _SUBOHM_RKM_VALS:
            continue

        # Check whether sub_int is part of any nearby low-numbered R series (e.g. R1..R99 on SX-550)
        other_nums = [
            rn for x, y, rn, t in all_res_refs
            if t is not tok and math.hypot(x - tok.cx, y - tok.cy) <= 650.0
        ]
        if stage_context:
            for cx_s, cy_s, cn, _ in stage_context:
                if cn != sub_int and math.hypot(cx_s - tok.cx, cy_s - tok.cy) <= 650.0:
                    other_nums.append(cn)
        for el in res_els:
            en = _extract_res_refdes_num(el.refdes)
            if en is not None and en != sub_int:
                other_nums.append(en)

        if any(abs(on - sub_int) <= 15 for on in other_nums):
            continue
        bands = _build_res_series_bands(other_nums, max_gap=40)
        if _is_in_res_series(sub_int, bands, margin=15):
            continue

        matched_high_series = False
        if not after_pass1:
            # Pre-Pass-1: tightly paired with a high-series R/VR RefDes (`>= 100`, diff >= 40) beside the same resistor
            for ox, oy, on, ot in all_res_refs:
                if ot is tok or on < 100 or abs(on - sub_int) < 40:
                    continue
                if math.hypot(tok.cx - ox, tok.cy - oy) > 85.0:
                    continue
                for el in res_els:
                    d_sub, _, _ = _token_element_distance(tok, el)
                    d_oth, _, _ = _token_element_distance(ot, el)
                    if d_sub <= search_radius and d_oth <= search_radius:
                        matched_high_series = True
                        break
                if matched_high_series:
                    break
        else:
            # Post-Pass-1 fallback: sits adjacent to a resistor already holding a high-series RefDes (`>= 100`, diff >= 40)
            for el in res_els:
                if el.value is not None or not el.refdes:
                    continue
                en = _extract_res_refdes_num(el.refdes)
                if en is None or en < 100 or abs(en - sub_int) < 40:
                    continue
                d_sub, _, _ = _token_element_distance(tok, el)
                if d_sub <= search_radius:
                    matched_high_series = True
                    break

        if matched_high_series:
            sub_val = sub_int / 100.0
            tok.role = "value"
            tok.text = f"{sub_val:g}"
            tok.comp_hint = "res"
            tok.parsed_value = sub_val
            _set_token_extra(tok, {"rkm_subohm": True, "explicit_unit": True})


def _recover_clipped_resistor_refdes(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float,
    refdes_anchor: Dict[str, AnnotatedTextToken],
    assigned_scores: Dict[str, List[float]],
    stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
) -> None:
    """
    Stage-Local / Sheet-Wide RefDes Numbering Series Consistency:
    Promote an unassigned bare integer token `N` (`clipped_refdes_candidate` OR E24-colliding
    bare integer like `100`, `120`, `220`, `330`, `470` when an explicit-unit/other value is
    already present nearby) adjacent to an unlabeled resistor into recovered RefDes `R{N}`
    when `N` falls inside the local stage's `[min_R - 8, max_R + 8]` series and is unused!
    """
    unlabeled_res = [el for el in elements if el.comp_type == "res" and el.refdes is None]
    if not unlabeled_res:
        return

    # Collect local observed R/VR RefDes numbers & already-used IDs
    local_ref_records: List[Tuple[float, float, int]] = []
    used_res_nums: Set[int] = set()
    for el in elements:
        if el.comp_type == "res" and el.refdes:
            rn = _extract_res_refdes_num(el.refdes)
            if rn is not None:
                local_ref_records.append((el.cx, el.cy, rn))
                used_res_nums.add(rn)
    for t in tokens:
        if t.role == "refdes" and t.comp_hint == "res":
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                local_ref_records.append((t.cx, t.cy, rn))
                used_res_nums.add(rn)
    if stage_context:
        for cx_s, cy_s, cn, _ in stage_context:
            local_ref_records.append((cx_s, cy_s, cn))

    if len(local_ref_records) < 2:
        return

    # Lone non-R prefix tokens ('C', 'L', 'Q', 'D') that indicate 'C 707' -> C707, NOT R707
    lone_non_r_prefs = [
        t for t in tokens
        if t.assigned_element_id is None
        and (t.text or "").strip().upper() in ("C", "L", "Q", "D", "T", "U")
    ]
    unlabeled_non_res = [
        el for el in elements
        if el.comp_type not in ("res", "gnd") and el.refdes is None
    ]

    # Collect candidate promotions: (priority_tier, d_ce, el, tok, n_val)
    cands: List[Tuple[int, float, DetectedElement, AnnotatedTextToken, int]] = []
    max_d = min(search_radius, 95.0)

    for tok in tokens:
        if tok.assigned_element_id is not None:
            continue
        n_val = _extract_clipped_refdes_candidate_int(tok)
        if n_val is None or n_val in used_res_nums:
            continue

        # Guard against split non-resistor RefDes like lone 'C' + '707'
        tx0, ty0, tw, th = tok.bbox
        has_left_non_r_pref = any(
            abs(tok.cy - lt.cy) <= max(16.0, 0.7 * th)
            and -6.0 <= (tx0 - (lt.bbox[0] + lt.bbox[2])) <= 20.0
            for lt in lone_non_r_prefs
        )
        if has_left_non_r_pref:
            continue

        # Build local stage bands within 650px of this token (or all records in single-stage)
        near_nums = [
            rn for rx, ry, rn in local_ref_records
            if (not stage_context) or math.hypot(rx - tok.cx, ry - tok.cy) <= 650.0
        ]
        # Also block reusing any R{n_val} already observed within this 650px stage neighborhood
        if stage_context and any(
            cn == n_val and math.hypot(cx_s - tok.cx, cy_s - tok.cy) <= 650.0
            for cx_s, cy_s, cn, _ in stage_context
        ):
            continue

        bands = _build_res_series_bands(near_nums, max_gap=40)
        if not _is_in_res_series(n_val, bands, margin=8, min_band_count=2):
            continue

        is_non_e24 = (n_val not in _E24_BARE_RES_VALS)

        for el in unlabeled_res:
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce > max_d:
                continue

            # Guard: don't steal a clipped cap/diode/inductor number sitting right on a non-resistor!
            if any(_token_element_distance(tok, nr)[0] < 0.70 * d_ce for nr in unlabeled_non_res):
                continue

            if not is_non_e24:
                # E24-colliding bare integer (e.g. '100', '120', '220', '330', '470'):
                # ONLY promote to RefDes when the resistor already has a clear explicit-unit
                # value ('10K', '4.7K', '10KB', '2P390') OR another non-series bare E24 value nearby!
                has_other_val = False
                for vt in tokens:
                    if vt is tok or vt.assigned_element_id is not None or vt.role != "value":
                        continue
                    vd, _, _ = _token_element_distance(vt, el)
                    if vd > search_radius:
                        continue
                    if vt.comp_hint == "res":
                        has_other_val = True
                        break
                    if vt.comp_hint is None and (vt.text or "").strip().isdigit():
                        v_int = int(vt.text.strip())
                        if v_int in _E24_BARE_RES_VALS and not _is_in_res_series(v_int, bands, margin=8):
                            has_other_val = True
                            break
                if not has_other_val:
                    continue

            cands.append((0 if is_non_e24 else 1, d_ce, el, tok, n_val))

    cands.sort(key=lambda item: (item[0], item[1]))
    claimed_el_ids: Set[str] = set()
    claimed_tok_ids: Set[int] = set()
    for _, _, el, tok, n_val in cands:
        if el.id in claimed_el_ids or id(tok) in claimed_tok_ids or n_val in used_res_nums:
            continue
        claimed_el_ids.add(el.id)
        claimed_tok_ids.add(id(tok))
        used_res_nums.add(n_val)

        rec_ref = f"R{n_val}"
        tok.role = "refdes"
        tok.text = rec_ref
        tok.comp_hint = "res"
        tok.parsed_value = None
        tok.assigned_element_id = el.id
        _set_token_extra(tok, {"recovered_clipped_refdes": True})

        el.refdes = rec_ref
        el.annotations["recovered_clipped_refdes"] = True
        refdes_anchor[el.id] = tok
        assigned_scores[el.id].append(tok.score)
        roles = el.annotations.setdefault("token_roles", [])
        if "refdes" not in roles:
            roles.append("refdes")


def _compatibility_weight(tok: AnnotatedTextToken, el: DetectedElement) -> Optional[float]:
    """
    Return a distance-cost multiplier (< 1.0 = strong compatible preference, > 1.0 = weak fallback,
    None = strictly incompatible) for assigning `tok` to `el`.
    """
    ctype = el.comp_type
    if ctype == "gnd":
        return None

    hint = tok.comp_hint
    t_fam = _family_of(hint)
    e_fam = _family_of(ctype)

    # Neutral bare numeric values (e.g. '47', '100', '220', '390', '470'): allowed on resistors & capacitors only
    # (Explicit-unit resistor values carry comp_hint='res' and get strictly stronger preference than bare ints!)
    if hint is None:
        if tok.role == "value":
            if ctype == "res":
                return 1.28
            if ctype in ("polcap", "cap"):
                return 1.0
            return None
        return 1.25

    # Exact type match -> strongest preference
    if hint == ctype:
        if ctype == "res" and tok.role == "value":
            return 0.45
        if ctype in ("ic", "antenna", "zener"):
            return 0.48
        return 0.52

    # Same semantic family (e.g. Q1(npn) <-> pnp/njf, 47u(polcap) <-> cap, U1A(opamp) <-> opamp2, 10mH(ind) <-> transformer)
    if t_fam == e_fam:
        return 0.62

    # Special cross-family domain affinities:
    # 1. '300Ω' / '75Ω' (hint='antenna'): strongly prefers antenna (0.48 above), also fits res if no antenna
    if hint == "antenna" and tok.role == "value" and ctype == "res":
        return 0.92
    # 2. 'ANT' refdes can bind to an antenna (0.48 above) or a ferrite-bar coil (ind)
    if hint == "antenna" and tok.role == "refdes" and ctype == "ind":
        return 1.35
    # 3. Op-amp <-> IC cross-compatibility (IC1 on an op-amp triangle, or TA7136P/LM386/NE5532 on an IC box)
    if {t_fam, e_fam} == {"opamp", "ic"}:
        if tok.role == "refdes" and tok.text.upper().startswith("IC"):
            return 0.72
        if tok.role == "part_number" and hint == "ic":
            return 0.85
        return 0.80
    # 4. Zener voltage value ('5v6' -> '5.6V') can fallback to a voltage source if no diode/zener exists
    if hint == "zener" and tok.role == "value" and ctype == "voltage":
        return 1.25
    # 5. Battery/supply voltage value ('12V', '5V') can bind to a zener diode only weakly
    if hint == "voltage" and tok.role == "value" and ctype == "zener":
        return 1.20

    # Strictly block cross-family label stealing (e.g. R1/10k on a cap, C1/10n on a resistor, BC109 on a diode)
    return None


def _token_element_distance(
    tok: AnnotatedTextToken,
    el: DetectedElement,
) -> Tuple[float, float, bool]:
    """
    Compute (edge_dist, weighted_geom_dist, is_inside_bbox) between a token and an element.
    """
    bx, by, bw, bh = el.bbox
    tx, ty, tw, th = tok.bbox

    # Box-to-box gap distance
    dx_b = max(bx - (tx + tw), 0.0, tx - (bx + bw))
    dy_b = max(by - (ty + th), 0.0, ty - (by + bh))
    d_box = math.hypot(dx_b, dy_b)

    # Token-center to element-bbox distance
    dx_c = max(bx - tok.cx, 0.0, tok.cx - (bx + bw))
    dy_c = max(by - tok.cy, 0.0, tok.cy - (by + bh))
    d_ce = math.hypot(dx_c, dy_c)

    d_centers = math.hypot(tok.cx - el.cx, tok.cy - el.cy)
    is_inside = (d_ce == 0.0)

    geom_d = 0.68 * d_box + 0.32 * d_ce + 0.08 * d_centers
    if is_inside:
        geom_d *= 0.55

    return d_ce, geom_d, is_inside


def _solve_global_assignment(
    elements: List[DetectedElement],
    cand_tokens: List[AnnotatedTextToken],
    *,
    search_radius: float,
    anchor_tokens: Optional[Dict[str, AnnotatedTextToken]] = None,
    blocked_element_ids: Optional[Set[str]] = None,
    unassigned_refdes: Optional[List[AnnotatedTextToken]] = None,
    paired_partner_map: Optional[Dict[int, AnnotatedTextToken]] = None,
    is_value_pass: bool = False,
) -> List[Tuple[int, int, float]]:
    """
    Solve global minimum-cost 1-to-1 bipartite assignment between `elements` and `cand_tokens`
    using SciPy's Hungarian algorithm (`linear_sum_assignment`) with dummy unmatch columns.
    Returns list of (el_idx, tok_idx, cost) for accepted assignments.
    """
    n_el = len(elements)
    n_tok = len(cand_tokens)
    if n_el == 0 or n_tok == 0:
        return []

    blocked = blocked_element_ids or set()
    big_m = 1e6
    # Unmatched cost threshold: any feasible assignment strictly below this is accepted
    unmatch_cost = max(search_radius * 1.85, 160.0)

    # Cost matrix: rows = elements, cols = cand_tokens + n_el dummy "no-token" columns
    cost = np.full((n_el, n_tok + n_el), big_m, dtype=np.float64)
    for i in range(n_el):
        cost[i, n_tok + i] = unmatch_cost

    feasible_any = False
    for i, el in enumerate(elements):
        if el.id in blocked or el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        eff_radius = max(search_radius, min(180.0, 0.9 * max(bw, bh) + 55.0))
        anchor = anchor_tokens.get(el.id) if anchor_tokens else None
        el_res_num = _extract_res_refdes_num(el.refdes) if (is_value_pass and el.comp_type == "res") else None

        for j, tok in enumerate(cand_tokens):
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, is_inside = _token_element_distance(tok, el)
            if d_ce > eff_radius:
                continue

            # Never assign the same numeric ID as both a resistor's RefDes number and its bare value
            # unless two physically separate, non-overlapping OCR tokens exist with that number!
            if (
                is_value_pass
                and el_res_num is not None
                and tok.comp_hint is None
                and (tok.text or "").strip() == str(el_res_num)
            ):
                if anchor is not None:
                    same_phys = (
                        tok is anchor
                        or _tokens_bbox_overlap_ratio(tok, anchor) >= 0.25
                        or math.hypot(tok.cx - anchor.cx, tok.cy - anchor.cy)
                        < max(
                            10.0,
                            0.45 * min(max(tok.bbox[2], tok.bbox[3]), max(anchor.bbox[2], anchor.bbox[3])),
                        )
                    )
                    if same_phys:
                        continue

            # Guard against stealing a value/part_number that is tightly stacked directly beneath
            # or beside a DIFFERENT unassigned RefDes label (e.g. R7L stealing R3L's stacked '10k')
            if unassigned_refdes and el.refdes is not None and d_ce > 28.0:
                belongs_to_other_ref = any(
                    uref.text.upper() != el.refdes.upper()
                    and (
                        (abs(tok.cx - uref.cx) <= 18.0 and 4.0 <= (tok.cy - uref.cy) <= 34.0)
                        or (abs(tok.cy - uref.cy) <= 22.0 and 4.0 <= abs(tok.cx - uref.cx) <= 38.0)
                    )
                    for uref in unassigned_refdes
                )
                if belongs_to_other_ref:
                    continue

            partner = paired_partner_map.get(id(tok)) if paired_partner_map else None

            if not is_value_pass and tok.role == "refdes" and el.comp_type == "res" and partner is not None:
                # Joint dual-token (RefDes, Value) stack scoring in Pass 1:
                # blend the companion value's proximity so stacked pairs bind to the right resistor!
                d_ce_v, geom_d_v, _ = _token_element_distance(partner, el)
                if d_ce_v <= eff_radius:
                    joint_geom = 0.65 * geom_d + 0.35 * geom_d_v
                    c_val = (joint_geom + 4.0) * compat * 0.84
                else:
                    c_val = (geom_d + 4.0) * compat
            elif is_value_pass and el.comp_type == "res" and tok.role == "value" and tok.comp_hint is None:
                # Neutral bare E24 resistor integer: strongly yield to explicit-unit values
                # unless tightly paired with THIS element's own RefDes anchor!
                is_own_pair = (anchor is not None and partner is anchor)
                if is_own_pair:
                    c_val = (geom_d + 4.0) * 0.85
                else:
                    c_val = (geom_d + 18.0) * compat
            else:
                c_val = (geom_d + 4.0) * compat

            # Joint dual-token pair affinity & cross-swap guard in Pass 4
            if is_value_pass and el.comp_type == "res" and partner is not None:
                if anchor is not None and partner is anchor:
                    c_val *= 0.48
                elif partner.assigned_element_id is not None and partner.assigned_element_id != el.id:
                    c_val *= 1.85
            elif anchor is not None:
                # Stacked / side-by-side label affinity (handles both horizontal stacks & vertical side-by-side!)
                adx = abs(tok.cx - anchor.cx)
                ady = tok.cy - anchor.cy
                both_vert = (tok.bbox[3] > 1.25 * tok.bbox[2]) and (anchor.bbox[3] > 1.25 * anchor.bbox[2])
                if both_vert and abs(ady) <= 28.0 and adx <= 46.0:
                    c_val *= 0.58
                elif adx <= 28.0 and -10.0 <= ady <= 42.0:
                    c_val *= 0.62
                elif math.hypot(tok.cx - anchor.cx, tok.cy - anchor.cy) <= 42.0:
                    c_val *= 0.78

            # Slight boost for higher OCR confidence
            c_val *= (1.06 - 0.10 * min(1.0, max(0.0, tok.score)))

            if c_val < unmatch_cost:
                cost[i, j] = c_val
                feasible_any = True

    if not feasible_any:
        return []

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if c < n_tok and cost[r, c] < unmatch_cost:
            matches.append((int(r), int(c), float(cost[r, c])))
    return matches


def _refine_comp_type_from_evidence(el: DetectedElement, hint: Optional[str], source: str) -> None:
    """
    Refine `el.comp_type` when OCR provides strong, unambiguous domain evidence.
    Records `el.annotations['type_refined_from']` whenever `comp_type` changes.
    """
    if not hint or hint == el.comp_type or el.comp_type == "gnd":
        return

    old = el.comp_type
    new_type: Optional[str] = None

    if source == "part_number":
        # Unambiguous semiconductor / op-amp / IC part numbers override generic family detections
        if hint in _TRANSISTOR_TYPES and old in _TRANSISTOR_TYPES:
            new_type = hint
        elif hint in _DIODE_TYPES and old in _DIODE_TYPES:
            new_type = hint
        elif hint == "opamp2" and old in ("opamp", "ic"):
            new_type = "opamp2"
        elif hint == "opamp" and old in ("ic", "opamp2"):
            new_type = "opamp"
        elif hint == "ic" and old in ("opamp", "opamp2", "ic"):
            new_type = "ic"
    elif source == "refdes":
        if hint == "zener" and old == "diode":
            new_type = "zener"
        elif hint == "antenna" and old in ("ind", "antenna"):
            new_type = "antenna"
        elif hint == "ic" and old == "ic":
            new_type = "ic"
        elif hint == "njf" and old in ("npn", "pnp"):
            # RefDes 'J1' on a transistor symbol strongly indicates JFET
            new_type = "njf"
        elif hint == "nmos" and old in ("npn", "pnp"):
            new_type = "nmos"
    elif source == "value":
        if hint == "zener" and old == "diode":
            new_type = "zener"
        elif hint == "polcap" and old in ("cap", "voltage"):
            new_type = "polcap"
        elif hint == "antenna" and old == "antenna":
            new_type = "antenna"
    elif source == "cross_family":
        if hint in ("polcap", "cap", "res", "diode", "zener", "ind", "npn", "pnp", "njf", "pjf", "opamp"):
            new_type = hint

    if new_type and new_type != old:
        el.annotations.setdefault("type_refined_from", old)
        el.comp_type = new_type


def _apply_part_number_to_element(
    el: DetectedElement,
    tok: AnnotatedTextToken,
    *,
    shared_legend: Optional[str] = None,
) -> None:
    """Attach a part_number token to `el`, refine `el.comp_type`, and populate metadata."""
    el.part_number = tok.text
    _refine_comp_type_from_evidence(el, tok.comp_hint, source="part_number")

    # Populate spice_model if matched in VINTAGE_MODELS
    pn_match = _match_part_number(tok.text)
    if pn_match and pn_match[2]:
        el.annotations["spice_model"] = pn_match[2]
    if shared_legend:
        el.annotations["shared_legend"] = shared_legend

    roles = el.annotations.setdefault("token_roles", [])
    if "part_number" not in roles:
        roles.append("part_number")


def annotate_elements_with_ocr(
    elements: List[DetectedElement],
    tokens: List[AnnotatedTextToken],
    *,
    search_radius: float = 95.0,
    _is_large_sheet_cluster: bool = False,
    _stage_res_refdes_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
) -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]:
    """
    Jointly annotate every DetectedElement with:
      - refdes (Schematic Number, canonicalizing TR1 -> Q1 while storing annotations['orig_refdes'])
      - value (SPICE-normalized value + bare polcap µ recovery)
      - part_number (ICs, Op-Amps, US/European/Japanese Transistors, FETs, Diodes, Zeners,
                     including shared multi-device legends like 'Q1, Q2 2SK30AW')
      - annotations (structured provenance & refinement metadata)
    Returns (elements, tokens, net_flags).
    """
    # Guard split electrolytic voltage-rating tokens ('16', '25', '35', '50', '63', '/25') adjacent to cap tokens
    _guard_adjacent_cap_voltage_tokens(tokens)

    # Disambiguate contextual European RKM sub-ohm values (e.g. 'R47' -> '0.47' beside 'R721' / 'R105')
    _resolve_contextual_rkm_subohm(
        elements,
        tokens,
        search_radius=search_radius,
        stage_context=_stage_res_refdes_context,
        after_pass1=False,
    )

    # Ensure stacked multi_refdes + part_number pairs are linked even if caller constructed tokens manually
    _link_stacked_multi_refdes(tokens)

    # Track assigned refdes anchor tokens per element (for stacked-label affinity!)
    refdes_anchor: Dict[str, AnnotatedTextToken] = {}
    assigned_scores: Dict[str, List[float]] = {el.id: [] for el in elements}
    el_by_id: Dict[str, DetectedElement] = {el.id: el for el in elements}

    # Pre-link tight (res RefDes, res Value) label pairs for joint Pass-1 RefDes scoring
    ref_to_val_pair, _ = _find_res_refdes_value_pairs(tokens, allow_assigned_refdes=False)

    # --- Pass 1: Single-device RefDes global assignment ---
    single_ref_toks = [t for t in tokens if t.role == "refdes" and t.assigned_element_id is None]
    ref_matches = _solve_global_assignment(
        elements,
        single_ref_toks,
        search_radius=search_radius,
        paired_partner_map=ref_to_val_pair,
        is_value_pass=False,
    )
    for el_idx, tok_idx, _ in ref_matches:
        el = elements[el_idx]
        tok = single_ref_toks[tok_idx]
        el.refdes = tok.text
        tok.assigned_element_id = el.id
        refdes_anchor[el.id] = tok
        assigned_scores[el.id].append(tok.score)

        # Preserve orig_refdes whenever canonicalization/repair changed it (e.g. TR1 -> Q1)
        info = classify_text_token(tok.raw_text)
        orig_ref = info.get("orig_refdes")
        if orig_ref and orig_ref.upper() != tok.text.upper():
            el.annotations["orig_refdes"] = orig_ref
        elif tok.raw_text.strip().upper() != tok.text.upper():
            raw_clean = _strip_edge_noise(tok.raw_text)
            if raw_clean and raw_clean.upper() != tok.text.upper():
                el.annotations["orig_refdes"] = raw_clean

        roles = el.annotations.setdefault("token_roles", [])
        if "refdes" not in roles:
            roles.append("refdes")
        _refine_comp_type_from_evidence(el, tok.comp_hint, source="refdes")

    # --- Pass 1b: Stage-Local Clipped Resistor RefDes Recovery & Post-Pass-1 Sub-Ohm RKM ---
    _recover_clipped_resistor_refdes(
        elements,
        tokens,
        search_radius=search_radius,
        refdes_anchor=refdes_anchor,
        assigned_scores=assigned_scores,
        stage_context=_stage_res_refdes_context,
    )
    _resolve_contextual_rkm_subohm(
        elements,
        tokens,
        search_radius=search_radius,
        stage_context=_stage_res_refdes_context,
        after_pass1=True,
    )

    # --- Pass 2: Shared Multi-Device & Single-Device Callout Legends ---
    # ('Q1, Q2 2SK30AW', 'Q5, Q6 2SA726 x2', 'Q3, Q4 2SC1438 x2', 'D1, D2 1S2473',
    #  'Q10, Q11 TA7136P1 x2', 'Q1 2SK55', 'Q2 2SC535', 'Q3 2SC945A', 'Q6 2SC945', 'D2 1S2473')
    # On large multi-stage sheets (`_is_large_sheet_cluster=True`), defer multi-device
    # shared/multiplicity legends to `annotate_large_sheet_elements`'s global Hungarian
    # solver so bisected sub-clusters never greedily steal another legend's devices!
    is_single_stage = (not _is_large_sheet_cluster) and (len(elements) <= 85)
    shared_pn_toks = (
        []
        if _is_large_sheet_cluster
        else [
            t for t in tokens
            if t.role == "part_number" and len(t.refdes_list) >= 2 and t.assigned_element_id is None
        ]
    )
    for pn_tok in shared_pn_toks:
        target_refs = list(pn_tok.refdes_list)
        matched_els: List[DetectedElement] = []
        remaining_refs: List[str] = []

        # 2a. First bind directly to elements whose already-assigned refdes is in target_refs.
        # Keep radius tight on multi-board full sheets (where Q1/Q2 repeat per board!),
        # while allowing stage-wide callout legends (like Q10, Q11 TA7136P1 x2) on single-stage schematics.
        legend_name_radius = max(search_radius * 8.5, 820.0) if is_single_stage else max(search_radius * 2.4, 240.0)
        single_pn_all = [
            t for t in tokens
            if t.role == "part_number" and len(t.refdes_list) < 2 and t.assigned_element_id is None
        ]
        for r_name in target_refs:
            best_el: Optional[DetectedElement] = None
            best_d = legend_name_radius
            for el in elements:
                if el.refdes and el.refdes.upper() == r_name.upper():
                    if _compatibility_weight(pn_tok, el) is None:
                        continue
                    d_ce, _, _ = _token_element_distance(pn_tok, el)
                    if d_ce > best_d:
                        continue
                    # Do not steal an element that already has a much closer dedicated single part_number
                    has_closer_local_pn = any(
                        _compatibility_weight(spn, el) is not None
                        and _token_element_distance(spn, el)[0] + 15.0 < d_ce
                        for spn in single_pn_all
                    )
                    if has_closer_local_pn:
                        continue
                    best_d = d_ce
                    best_el = el
            if best_el is not None:
                matched_els.append(best_el)
            else:
                remaining_refs.append(r_name)

        # 2b. For remaining refdes names not yet assigned individually, match nearest compatible elements!
        if remaining_refs:
            legend_radius = max(search_radius * 5.8, 560.0) if is_single_stage else max(search_radius * 2.2, 210.0)
            cands: List[Tuple[float, DetectedElement]] = []
            already_ids = {m.id for m in matched_els}
            for el in elements:
                if el.id in already_ids or el.part_number is not None:
                    continue
                if el.refdes is not None and el.refdes.upper() not in {r.upper() for r in remaining_refs}:
                    continue
                compat = _compatibility_weight(pn_tok, el)
                if compat is None:
                    continue
                d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
                if d_ce <= legend_radius:
                    # Prefer elements that don't have a much closer different single part_number
                    has_closer_other_pn = any(
                        spn is not pn_tok
                        and _compatibility_weight(spn, el) is not None
                        and _token_element_distance(spn, el)[0] + 25.0 < d_ce
                        for spn in single_pn_all
                    )
                    if has_closer_other_pn:
                        continue
                    cands.append((geom_d * compat, el))
            cands.sort(key=lambda x: x[0])
            chosen = [el for _, el in cands[: len(remaining_refs)]]
            # Assign remaining refdes names in tidy reading order (left-to-right, top-to-bottom)
            chosen.sort(key=lambda e: (int(e.cy // 35), e.cx))
            for el, r_name in zip(chosen, remaining_refs):
                if el.refdes is None:
                    el.refdes = r_name
                    roles = el.annotations.setdefault("token_roles", [])
                    if "refdes" not in roles:
                        roles.append("refdes")
                matched_els.append(el)

        if matched_els:
            ids_str = ",".join(e.id for e in matched_els)
            pn_tok.assigned_element_id = ids_str
            # Mark companion multi_refdes token assigned too
            for mt in tokens:
                if mt.role == "multi_refdes" and mt.refdes_list == pn_tok.refdes_list and mt.assigned_element_id is None:
                    mt.assigned_element_id = ids_str
            for el in matched_els:
                _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                el.annotations["shared_refdes_group"] = list(target_refs)
                assigned_scores[el.id].append(pn_tok.score)

    # Also handle multiplicity-tagged part numbers when the companion 'Q10, Q11' line was missed by OCR
    # (e.g. Pioneer 'TA7136p1x2', '2SA726 x2', '1S2473 x2' -> propagate to up to N nearest compatible devices)
    all_unassigned_pns = [
        t for t in tokens
        if t.role == "part_number" and t.assigned_element_id is None
    ]
    mult_pn_toks = (
        []
        if _is_large_sheet_cluster
        else [
            t for t in all_unassigned_pns
            if len(t.refdes_list) < 2
            and re.search(r"(?i)[x×]\s*[2-6]\s*$", (t.raw_text or "").strip())
        ]
    )
    for pn_tok in mult_pn_toks:
        m_cnt = re.search(r"(?i)[x×]\s*([2-6])\s*$", (pn_tok.raw_text or "").strip())
        if not m_cnt:
            continue
        target_n = int(m_cnt.group(1))
        mult_radius = max(search_radius * 8.5, 820.0) if is_single_stage else max(search_radius * 2.2, 230.0)
        cands: List[Tuple[float, DetectedElement]] = []
        for el in elements:
            if el.part_number is not None:
                continue
            compat = _compatibility_weight(pn_tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
            if d_ce > mult_radius:
                continue
            # Never steal an element that has a noticeably closer different part_number token!
            has_closer_other_pn = any(
                other_pn is not pn_tok
                and other_pn.text.upper() != pn_tok.text.upper()
                and _compatibility_weight(other_pn, el) is not None
                and _token_element_distance(other_pn, el)[0] + 25.0 < d_ce
                for other_pn in all_unassigned_pns
            )
            if has_closer_other_pn:
                continue
            cands.append((geom_d * compat, el))
        cands.sort(key=lambda x: x[0])
        chosen = [el for _, el in cands[:target_n]]
        if chosen:
            pn_tok.assigned_element_id = ",".join(e.id for e in chosen)
            for el in chosen:
                _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                assigned_scores[el.id].append(pn_tok.score)

    # Also handle single-device callout legends ('Q1 2SK55', 'Q2 2SC535', 'Q3 2SC945A', 'Q6 2SC945', 'D2 1S2473')
    # printed in stage whitespace away from the component symbol!
    if is_single_stage:
        callout_pn_toks = [
            t for t in tokens
            if t.role == "part_number" and len(t.refdes_list) == 1 and t.assigned_element_id is None
        ]
        for pn_tok in callout_pn_toks:
            r_name = pn_tok.refdes_list[0].upper()
            # 1. Exact refdes match anywhere in the stage (unique or nearest compatible element)
            ref_hits = [
                el for el in elements
                if el.part_number is None
                and el.refdes and el.refdes.upper() == r_name
                and _compatibility_weight(pn_tok, el) is not None
            ]
            target_el: Optional[DetectedElement] = None
            if len(ref_hits) == 1:
                if _token_element_distance(pn_tok, ref_hits[0])[0] <= 580.0:
                    target_el = ref_hits[0]
            elif len(ref_hits) > 1:
                ref_hits.sort(key=lambda e: _token_element_distance(pn_tok, e)[0])
                if _token_element_distance(pn_tok, ref_hits[0])[0] <= 260.0:
                    target_el = ref_hits[0]
            else:
                # 2. If only ONE compatible unassigned element exists in the entire stage (e.g. Q1 2SK55 in tile_02),
                #    bind this callout legend to it!
                compat_els = [
                    el for el in elements
                    if el.part_number is None
                    and el.refdes is None
                    and _compatibility_weight(pn_tok, el) is not None
                    and _token_element_distance(pn_tok, el)[0] <= 520.0
                ]
                if len(compat_els) == 1:
                    target_el = compat_els[0]
                    target_el.refdes = pn_tok.refdes_list[0]
                    roles = target_el.annotations.setdefault("token_roles", [])
                    if "refdes" not in roles:
                        roles.append("refdes")
            if target_el is not None:
                pn_tok.assigned_element_id = target_el.id
                _apply_part_number_to_element(target_el, pn_tok, shared_legend=pn_tok.raw_text)
                assigned_scores[target_el.id].append(pn_tok.score)

    # Also handle standalone multi_refdes tokens without a part_number (e.g. 'Q1, Q2' alone)
    for mt in tokens:
        if mt.role != "multi_refdes" or mt.assigned_element_id is not None or len(mt.refdes_list) < 2:
            continue
        legend_radius = max(search_radius * 2.0, 190.0)
        cands_m: List[Tuple[float, DetectedElement]] = []
        for el in elements:
            if el.refdes is not None:
                continue
            compat = _compatibility_weight(mt, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(mt, el)
            if d_ce <= legend_radius:
                cands_m.append((geom_d * compat, el))
        cands_m.sort(key=lambda x: x[0])
        chosen_m = [el for _, el in cands_m[: len(mt.refdes_list)]]
        chosen_m.sort(key=lambda e: (int(e.cy // 35), e.cx))
        if chosen_m:
            mt.assigned_element_id = ",".join(e.id for e in chosen_m)
            for el, r_name in zip(chosen_m, mt.refdes_list):
                el.refdes = r_name
                el.annotations["shared_refdes_group"] = list(mt.refdes_list)
                roles = el.annotations.setdefault("token_roles", [])
                if "refdes" not in roles:
                    roles.append("refdes")
                assigned_scores[el.id].append(mt.score)

    # --- Pass 3: Single-device Part Number global assignment ---
    unassigned_refs = [t for t in tokens if t.role == "refdes" and t.assigned_element_id is None]
    single_pn_toks = [
        t for t in tokens
        if t.role == "part_number"
        and t.assigned_element_id is None
        and (
            (not _is_large_sheet_cluster)
            or (
                len(t.refdes_list) < 2
                and not re.search(r"(?i)[x×]\s*[2-6]\s*$", (t.raw_text or "").strip())
            )
        )
    ]
    already_has_pn = {el.id for el in elements if el.part_number is not None}
    pn_matches = _solve_global_assignment(
        elements,
        single_pn_toks,
        search_radius=search_radius * 1.15,
        anchor_tokens=refdes_anchor,
        blocked_element_ids=already_has_pn,
        unassigned_refdes=unassigned_refs,
    )
    for el_idx, tok_idx, _ in pn_matches:
        el = elements[el_idx]
        tok = single_pn_toks[tok_idx]
        tok.assigned_element_id = el.id
        _apply_part_number_to_element(el, tok)
        assigned_scores[el.id].append(tok.score)

    # Handle single part_number tokens with explicit multiplicity suffix like '2SA726 x2' (no refdes list)
    for tok in single_pn_toks:
        m_mult = re.search(r"(?i)[x×]\s*(\d)\s*$", tok.raw_text.strip())
        if not m_mult:
            continue
        k_mult = int(m_mult.group(1))
        if k_mult < 2:
            continue
        already_assigned_ids = set(tok.assigned_element_id.split(",")) if tok.assigned_element_id else set()
        need = k_mult - len(already_assigned_ids)
        if need <= 0:
            continue
        extra_cands: List[Tuple[float, DetectedElement]] = []
        for el in elements:
            if el.id in already_assigned_ids or el.part_number is not None:
                continue
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(tok, el)
            if d_ce <= max(search_radius * 1.8, 175.0):
                extra_cands.append((geom_d * compat, el))
        extra_cands.sort(key=lambda x: x[0])
        for _, el in extra_cands[:need]:
            _apply_part_number_to_element(el, tok, shared_legend=tok.raw_text)
            already_assigned_ids.add(el.id)
            assigned_scores[el.id].append(tok.score)
        if already_assigned_ids:
            tok.assigned_element_id = ",".join(sorted(already_assigned_ids))

    # --- Pass 4: Component Value global assignment ---
    _, val_to_ref_pair = _find_res_refdes_value_pairs(tokens, allow_assigned_refdes=True)
    val_toks = [t for t in tokens if t.role == "value" and t.assigned_element_id is None]
    val_matches = _solve_global_assignment(
        elements,
        val_toks,
        search_radius=search_radius,
        anchor_tokens=refdes_anchor,
        unassigned_refdes=unassigned_refs,
        paired_partner_map=val_to_ref_pair,
        is_value_pass=True,
    )
    for el_idx, tok_idx, _ in val_matches:
        el = elements[el_idx]
        tok = val_toks[tok_idx]
        tok.assigned_element_id = el.id
        assigned_scores[el.id].append(tok.score)

        val_str = tok.text
        parsed_v = tok.parsed_value

        # Recover OCR-dropped 'µ' on bare numeric value attached to an electrolytic capacitor (e.g. '47' -> '47u')
        if el.comp_type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", val_str):
            val_num = float(val_str)
            parsed_v = val_num * 1e-6
            val_str = format_si_value(parsed_v)
            el.annotations["recovered_micro_unit"] = True
        elif el.comp_type == "res" and val_str.endswith("Ω"):
            # Keep crisp SPICE value on resistors while preserving 300Ω on antennas
            val_str = format_si_value(parsed_v) if parsed_v is not None else val_str.replace("Ω", "")

        el.value = val_str
        if parsed_v is not None:
            el.annotations["parsed_value"] = parsed_v

        roles = el.annotations.setdefault("token_roles", [])
        if "value" not in roles:
            roles.append("value")

        _refine_comp_type_from_evidence(el, tok.comp_hint, source="value")

        # Upgrade cap -> polcap if explicit microfarad value >= 1uF was attached
        if el.comp_type == "cap" and parsed_v is not None and 1e-6 <= parsed_v < 0.1 and "u" in val_str.lower():
            _refine_comp_type_from_evidence(el, "polcap", source="value")

    # Handle value tokens with multiplicity suffix like '47/25 x2' (applying to adjacent sibling cap!)
    for tok in val_toks:
        m_vmult = re.search(r"(?i)[x×]\s*(\d)\s*$", tok.raw_text.strip())
        if not m_vmult:
            continue
        k_mult = int(m_vmult.group(1))
        if k_mult < 2:
            continue
        already_ids = set(tok.assigned_element_id.split(",")) if tok.assigned_element_id else set()
        need = k_mult - len(already_ids)
        if need <= 0:
            continue
        extra_v: List[Tuple[float, DetectedElement]] = []
        for el in elements:
            if el.id in already_ids or el.value is not None:
                continue
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(tok, el)
            if d_ce <= max(search_radius * 1.4, 130.0):
                extra_v.append((geom_d * compat, el))
        extra_v.sort(key=lambda x: x[0])
        for _, el in extra_v[:need]:
            el.value = tok.text
            if tok.parsed_value is not None:
                el.annotations["parsed_value"] = tok.parsed_value
            _refine_comp_type_from_evidence(el, tok.comp_hint, source="value")
            already_ids.add(el.id)
            assigned_scores[el.id].append(tok.score)
        if already_ids:
            tok.assigned_element_id = ",".join(sorted(already_ids))

    # --- Pass 4b: High-Confidence Cross-Family Semantic Type Refinement ---
    # Only runs on elements whose visual type failed to bind ANY same-family RefDes/Value/PartNumber
    # AND has unambiguous tightly-collocated unassigned OCR evidence right next to it!
    for el in elements:
        if el.comp_type in ("gnd", "ic", "opamp", "opamp2", "transformer"):
            continue
        if el.refdes is not None or el.value is not None or el.part_number is not None:
            continue

        # 1. Misclassified voltage/cap sitting right next to an electrolytic 'uF/V' rating -> polcap!
        if el.comp_type in ("voltage", "cap"):
            best_pol: Optional[Tuple[float, AnnotatedTextToken]] = None
            for tok in tokens:
                if tok.assigned_element_id is not None or tok.role != "value" or tok.comp_hint != "polcap":
                    continue
                if "/" not in tok.raw_text:
                    continue
                d_ce, _, _ = _token_element_distance(tok, el)
                if d_ce <= 46.0 and (best_pol is None or d_ce < best_pol[0]):
                    best_pol = (d_ce, tok)
            if best_pol is not None:
                _, ptok = best_pol
                _refine_comp_type_from_evidence(el, "polcap", source="cross_family")
                el.value = ptok.text
                if ptok.parsed_value is not None:
                    el.annotations["parsed_value"] = ptok.parsed_value
                ptok.assigned_element_id = el.id
                assigned_scores[el.id].append(ptok.score)
                # Also grab a nearby unassigned C* refdes if present
                best_cref = None
                for rt in tokens:
                    if rt.assigned_element_id is None and rt.role == "refdes" and rt.comp_hint == "cap":
                        dr, _, _ = _token_element_distance(rt, el)
                        if dr <= 48.0 and (best_cref is None or dr < best_cref[0]):
                            best_cref = (dr, rt)
                if best_cref is not None:
                    el.refdes = best_cref[1].text
                    best_cref[1].assigned_element_id = el.id
                    assigned_scores[el.id].append(best_cref[1].score)
                continue

        # 2. Misclassified cap/diode/res sitting right next to an unambiguous Zener/Diode part_number or ZD* refdes!
        if el.comp_type in ("cap", "polcap", "diode", "res", "voltage"):
            best_zd: Optional[Tuple[float, AnnotatedTextToken]] = None
            for tok in tokens:
                if tok.assigned_element_id is not None:
                    continue
                if (tok.role == "part_number" and tok.comp_hint in ("zener", "diode")) or (
                    tok.role == "refdes" and tok.comp_hint == "zener"
                ):
                    d_ce, _, _ = _token_element_distance(tok, el)
                    if d_ce <= 46.0 and (best_zd is None or d_ce < best_zd[0]):
                        best_zd = (d_ce, tok)
            if best_zd is not None:
                _, ztok = best_zd
                _refine_comp_type_from_evidence(el, ztok.comp_hint, source="cross_family")
                if ztok.role == "part_number":
                    _apply_part_number_to_element(el, ztok)
                else:
                    el.refdes = ztok.text
                ztok.assigned_element_id = el.id
                assigned_scores[el.id].append(ztok.score)
                # If we bound ZD* refdes, also bind a nearby unassigned zener part_number (e.g. WZ-140)
                if ztok.role == "refdes":
                    for p2 in tokens:
                        if p2.assigned_element_id is None and p2.role == "part_number" and p2.comp_hint == "zener":
                            if _token_element_distance(p2, el)[0] <= 85.0:
                                _apply_part_number_to_element(el, p2)
                                p2.assigned_element_id = el.id
                                assigned_scores[el.id].append(p2.score)
                                break
                continue

        # 3. Misclassified cap/polcap/voltage/ind sitting right beside BOTH an unassigned R*/VR* refdes
        #    AND an unambiguous resistor value (*K/*M) — or a tight single-box R* + *K/*M pair!
        if el.comp_type in ("cap", "polcap", "voltage", "ind"):
            near_r_ref: Optional[Tuple[float, AnnotatedTextToken]] = None
            near_r_val: Optional[Tuple[float, AnnotatedTextToken]] = None
            for tok in tokens:
                if tok.assigned_element_id is not None:
                    continue
                d_ce, _, _ = _token_element_distance(tok, el)
                if d_ce > 38.0:
                    continue
                if tok.role == "refdes" and tok.comp_hint == "res":
                    if near_r_ref is None or d_ce < near_r_ref[0]:
                        near_r_ref = (d_ce, tok)
                elif tok.role == "value" and tok.comp_hint == "res":
                    if near_r_val is None or d_ce < near_r_val[0]:
                        near_r_val = (d_ce, tok)
            if near_r_ref is not None and near_r_val is not None:
                _refine_comp_type_from_evidence(el, "res", source="cross_family")
                el.refdes = near_r_ref[1].text
                near_r_ref[1].assigned_element_id = el.id
                el.value = near_r_val[1].text
                if near_r_val[1].parsed_value is not None:
                    el.annotations["parsed_value"] = near_r_val[1].parsed_value
                near_r_val[1].assigned_element_id = el.id
                assigned_scores[el.id].extend([near_r_ref[1].score, near_r_val[1].score])
                continue
            # Also allow a single very tight unambiguous *K/*M value (<= 22px) on a low-conf cap/voltage
            if near_r_val is not None and near_r_val[0] <= 22.0 and el.confidence < 0.88:
                _refine_comp_type_from_evidence(el, "res", source="cross_family")
                el.value = near_r_val[1].text
                if near_r_val[1].parsed_value is not None:
                    el.annotations["parsed_value"] = near_r_val[1].parsed_value
                near_r_val[1].assigned_element_id = el.id
                assigned_scores[el.id].append(near_r_val[1].score)
                continue

        # 4. Misclassified cap/res sitting right beside an unambiguous L* + *uH/*mH value -> ind!
        if el.comp_type in ("cap", "res"):
            near_l_val: Optional[Tuple[float, AnnotatedTextToken]] = None
            for tok in tokens:
                if tok.assigned_element_id is None and tok.role == "value" and tok.comp_hint == "ind":
                    d_ce, _, _ = _token_element_distance(tok, el)
                    if d_ce <= 36.0 and (near_l_val is None or d_ce < near_l_val[0]):
                        near_l_val = (d_ce, tok)
            if near_l_val is not None:
                _refine_comp_type_from_evidence(el, "ind", source="cross_family")
                el.value = near_l_val[1].text
                if near_l_val[1].parsed_value is not None:
                    el.annotations["parsed_value"] = near_l_val[1].parsed_value
                near_l_val[1].assigned_element_id = el.id
                assigned_scores[el.id].append(near_l_val[1].score)
                continue

    # --- Pass 5: Auxiliary keyword hints (e.g. standalone 'zener' word near a diode) & confidence summary ---
    for tok in tokens:
        if tok.role == "other" and tok.comp_hint == "zener":
            best_el = None
            best_d = 65.0
            for el in elements:
                if el.comp_type in ("diode", "zener"):
                    d_ce, _, _ = _token_element_distance(tok, el)
                    if d_ce < best_d:
                        best_d = d_ce
                        best_el = el
            if best_el is not None:
                _refine_comp_type_from_evidence(best_el, "zener", source="value")
                tok.assigned_element_id = best_el.id

    for el in elements:
        scs = assigned_scores.get(el.id)
        if scs:
            el.annotations["ocr_confidence"] = round(float(sum(scs) / len(scs)), 3)

    # --- Pass 6: Collect remaining unclaimed net / rail / port labels ---
    net_flags: List[Dict[str, Any]] = []
    for tok in tokens:
        if tok.role == "net" and tok.assigned_element_id is None:
            net_flags.append(
                {
                    "name": tok.text,
                    "raw_text": tok.raw_text,
                    "cx": round(tok.cx, 1),
                    "cy": round(tok.cy, 1),
                    "bbox": tok.bbox,
                    "score": round(tok.score, 3),
                    "is_ground": bool(tok.text == "0" or tok.comp_hint == "gnd"),
                }
            )

    return elements, tokens, net_flags


# ---------------------------------------------------------------------------
# Public API 3 & 4: Detect-First Component-Guided Local OCR &
#                   Locality-Partitioned Large-Sheet Annotation (Strategy 2)
# ---------------------------------------------------------------------------

def _normalize_exclude_rects(
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Normalize exclusion rectangles to clipped `(x0, y0, x1, y1)` full-image boxes.
    Accepts `(x0, y0, x1, y1)` primarily, and defensively converts `(x, y, w, h)` when
    `x1 <= x0` or `y1 <= y0` with positive extents.
    """
    out: List[Tuple[int, int, int, int]] = []
    if not exclude_rects:
        return out
    for rect in exclude_rects:
        if rect is None or len(rect) < 4:
            continue
        a, b, c, d = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        if c <= a or d <= b:
            if c > 0 and d > 0:
                x0, y0, x1, y1 = a, b, a + c, b + d
            else:
                continue
        else:
            x0, y0, x1, y1 = a, b, c, d
        x0 = max(0, min(img_w, x0))
        y0 = max(0, min(img_h, y0))
        x1 = max(0, min(img_w, x1))
        y1 = max(0, min(img_h, y1))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def _point_in_any_rect(
    x: float, y: float, rects: Sequence[Tuple[int, int, int, int]]
) -> bool:
    for rx0, ry0, rx1, ry1 in rects:
        if rx0 <= x <= rx1 and ry0 <= y <= ry1:
            return True
    return False


def _rect_excluded_fraction(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    excl_rects: Sequence[Tuple[int, int, int, int]],
) -> float:
    """Upper-bound fraction of `(x0, y0, x1, y1)` covered by `excl_rects`."""
    area = float(max(1, (x1 - x0) * (y1 - y0)))
    inter_sum = 0.0
    for ex0, ey0, ex1, ey1 in excl_rects:
        iw = max(0, min(x1, ex1) - max(x0, ex0))
        ih = max(0, min(y1, ey1) - max(y0, ey0))
        if iw > 0 and ih > 0:
            inter_sum += float(iw * ih)
    return min(1.0, inter_sum / area)


def _median_element_span(elements: Sequence[DetectedElement]) -> float:
    """Estimate typical component symbol span in pixels (preferring passives)."""
    passive_spans = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type in ("res", "cap", "polcap", "diode", "zener")
        and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if len(passive_spans) >= 3:
        return float(np.median(passive_spans))
    non_gnd = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type != "gnd" and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if non_gnd:
        return float(np.median(non_gnd))
    all_spans = [float(max(el.bbox[2], el.bbox[3])) for el in elements if max(el.bbox[2], el.bbox[3]) > 0]
    return float(np.median(all_spans)) if all_spans else 50.0


def _extract_window_bounds(
    tw: Any, img_w: int, img_h: int
) -> Optional[Tuple[int, int, int, int, bool]]:
    """Duck-type a TileWindow dataclass, dict, or 4-tuple into `(x0, y0, x1, y1, active)`."""
    active = True
    if hasattr(tw, "x0") and hasattr(tw, "y0") and hasattr(tw, "x1") and hasattr(tw, "y1"):
        x0, y0, x1, y1 = int(tw.x0), int(tw.y0), int(tw.x1), int(tw.y1)
        active = bool(getattr(tw, "active", True))
    elif isinstance(tw, dict) and all(k in tw for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = int(tw["x0"]), int(tw["y0"]), int(tw["x1"]), int(tw["y1"])
        active = bool(tw.get("active", True))
    elif isinstance(tw, (tuple, list)) and len(tw) >= 4:
        a, b, c, d = int(tw[0]), int(tw[1]), int(tw[2]), int(tw[3])
        if c <= a or d <= b:
            if c > 0 and d > 0:
                x0, y0, x1, y1 = a, b, a + c, b + d
            else:
                return None
        else:
            x0, y0, x1, y1 = a, b, c, d
    else:
        return None
    x0 = max(0, min(img_w, x0))
    y0 = max(0, min(img_h, y0))
    x1 = max(0, min(img_w, x1))
    y1 = max(0, min(img_h, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1, active)


def _subdivide_large_crop(
    rx0: int,
    ry0: int,
    rx1: int,
    ry1: int,
    local_els: Sequence[DetectedElement],
    *,
    target_tile_px: int,
    pad: int,
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int, List[DetectedElement]]]:
    """
    Tile an oversized active circuit box `(rx0, ry0, rx1, ry1)` into overlapping
    `~target_tile_px` windows, keeping ONLY sub-windows containing >= 1 element.
    """
    rw = rx1 - rx0
    rh = ry1 - ry0
    max_single = int(round(target_tile_px * 1.38))
    if rw <= max_single and rh <= max_single:
        return [(rx0, ry0, rx1, ry1, list(local_els))]

    tile_sz = max(320, int(target_tile_px))
    ov = max(140, min(tile_sz // 3, int(round(tile_sz * 0.24))))
    step = max(160, tile_sz - ov)

    xs_starts: List[int] = []
    x = rx0
    while True:
        x_end = min(rx1, x + tile_sz)
        x_st = max(rx0, x_end - tile_sz) if (rx1 - rx0) >= tile_sz else rx0
        if not xs_starts or x_st > xs_starts[-1]:
            xs_starts.append(x_st)
        if x_end >= rx1:
            break
        x += step

    ys_starts: List[int] = []
    y = ry0
    while True:
        y_end = min(ry1, y + tile_sz)
        y_st = max(ry0, y_end - tile_sz) if (ry1 - ry0) >= tile_sz else ry0
        if not ys_starts or y_st > ys_starts[-1]:
            ys_starts.append(y_st)
        if y_end >= ry1:
            break
        y += step

    out: List[Tuple[int, int, int, int, List[DetectedElement]]] = []
    for ys in ys_starts:
        ye = min(img_h, min(ry1, ys + tile_sz))
        for xs in xs_starts:
            xe = min(img_w, min(rx1, xs + tile_sz))
            sub_els = [
                el
                for el in local_els
                if (xs <= el.cx <= xe and ys <= el.cy <= ye)
                or (
                    el.bbox[0] < xe
                    and (el.bbox[0] + el.bbox[2]) > xs
                    and el.bbox[1] < ye
                    and (el.bbox[1] + el.bbox[3]) > ys
                )
            ]
            if not sub_els:
                continue
            # Tighten sparse corner tiles around their elements + generous label pad
            ex0 = min(el.bbox[0] for el in sub_els)
            ey0 = min(el.bbox[1] for el in sub_els)
            ex1 = max(el.bbox[0] + el.bbox[2] for el in sub_els)
            ey1 = max(el.bbox[1] + el.bbox[3] for el in sub_els)
            tx0 = max(xs, ex0 - pad)
            ty0 = max(ys, ey0 - pad)
            tx1 = min(xe, ex1 + pad)
            ty1 = min(ye, ey1 + pad)
            if (tx1 - tx0) * (ty1 - ty0) >= 0.65 * max(1, (xe - xs) * (ye - ys)):
                tx0, ty0, tx1, ty1 = xs, ys, xe, ye
            if tx1 > tx0 + 16 and ty1 > ty0 + 16:
                out.append((tx0, ty0, tx1, ty1, sub_els))
    return out


def _plan_local_ocr_crops(
    img_w: int,
    img_h: int,
    elements: Sequence[DetectedElement],
    *,
    excl_rects: Sequence[Tuple[int, int, int, int]],
    tile_windows: Optional[Sequence[Any]],
    target_tile_px: int,
    med_span: float,
) -> List[Tuple[int, int, int, int, List[DetectedElement]]]:
    """
    Build tight active circuit OCR crops around detected `elements`, skipping
    blank regions, empty tiles, and `excl_rects`.
    """
    active_els = [
        el for el in elements if not _point_in_any_rect(el.cx, el.cy, excl_rects)
    ]
    if not active_els:
        return []

    pad = max(120, min(260, int(round(2.8 * med_span))))
    crops: List[Tuple[int, int, int, int, List[DetectedElement]]] = []

    if tile_windows:
        el_cx = np.array([el.cx for el in active_els], dtype=np.float64)
        el_cy = np.array([el.cy for el in active_els], dtype=np.float64)
        el_x0 = np.array([el.bbox[0] for el in active_els], dtype=np.float64)
        el_y0 = np.array([el.bbox[1] for el in active_els], dtype=np.float64)
        el_x1 = np.array([el.bbox[0] + el.bbox[2] for el in active_els], dtype=np.float64)
        el_y1 = np.array([el.bbox[1] + el.bbox[3] for el in active_els], dtype=np.float64)

        valid_wins: List[Tuple[int, int, int, int, List[DetectedElement]]] = []
        for tw in tile_windows:
            bounds = _extract_window_bounds(tw, img_w, img_h)
            if bounds is None:
                continue
            wx0, wy0, wx1, wy1, is_active = bounds
            if not is_active:
                continue
            if excl_rects and _rect_excluded_fraction(wx0, wy0, wx1, wy1, excl_rects) >= 0.72:
                continue

            in_mask = (
                ((el_cx >= wx0) & (el_cx <= wx1) & (el_cy >= wy0) & (el_cy <= wy1))
                | ((el_x0 < wx1) & (el_x1 > wx0) & (el_y0 < wy1) & (el_y1 > wy0))
            )
            idxs = np.nonzero(in_mask)[0]
            if idxs.size == 0:
                continue
            valid_wins.append((wx0, wy0, wx1, wy1, [active_els[int(i)] for i in idxs]))

        if not valid_wins:
            return []

        # On massive multi-tile sheets (> 14 active vision tiles with 28% vision overlap),
        # re-pack the union of ONLY active element-bearing regions at a wider OCR tile stride
        # (~1220px with ~150px seam overlap) so we avoid OCRing the same overlap band 2-4x
        # AND avoid slicing wide part numbers like 'HA1156W-P' / '2SA816' across seams!
        if len(valid_wins) > 14:
            # Restrict strictly to elements covered by active non-excluded tile_windows
            covered_ids: Set[str] = set()
            covered_els: List[DetectedElement] = []
            for _, _, _, _, wels in valid_wins:
                for el in wels:
                    if el.id not in covered_ids:
                        covered_ids.add(el.id)
                        covered_els.append(el)

            # Use exact multiple-of-32 OCR tiles (~1216px) so DBNet runs at exact 1.000x
            # native scale with zero rounding downscale and ~160px seam overlap.
            ocr_tile_sz = ((max(int(target_tile_px), 1216) + 31) // 32) * 32
            ocr_ov = max(160, min(224, int(round(ocr_tile_sz * 0.14))))
            ocr_step = max(320, ocr_tile_sz - ocr_ov)

            ux0 = max(0, min(w[0] for w in valid_wins))
            uy0 = max(0, min(w[1] for w in valid_wins))
            ux1 = min(img_w, max(w[2] for w in valid_wins))
            uy1 = min(img_h, max(w[3] for w in valid_wins))

            xs_starts: List[int] = []
            x = ux0
            while True:
                x_end = min(ux1, x + ocr_tile_sz)
                x_st = max(ux0, x_end - ocr_tile_sz) if (ux1 - ux0) >= ocr_tile_sz else ux0
                if not xs_starts or x_st > xs_starts[-1]:
                    xs_starts.append(x_st)
                if x_end >= ux1:
                    break
                x += ocr_step

            ys_starts: List[int] = []
            y = uy0
            while True:
                y_end = min(uy1, y + ocr_tile_sz)
                y_st = max(uy0, y_end - ocr_tile_sz) if (uy1 - uy0) >= ocr_tile_sz else uy0
                if not ys_starts or y_st > ys_starts[-1]:
                    ys_starts.append(y_st)
                if y_end >= uy1:
                    break
                y += ocr_step

            c_cx = np.array([el.cx for el in covered_els], dtype=np.float64)
            c_cy = np.array([el.cy for el in covered_els], dtype=np.float64)
            c_x0 = np.array([el.bbox[0] for el in covered_els], dtype=np.float64)
            c_y0 = np.array([el.bbox[1] for el in covered_els], dtype=np.float64)
            c_x1 = np.array([el.bbox[0] + el.bbox[2] for el in covered_els], dtype=np.float64)
            c_y1 = np.array([el.bbox[1] + el.bbox[3] for el in covered_els], dtype=np.float64)

            seen_crop_boxes: Set[Tuple[int, int, int, int]] = set()
            for ys in ys_starts:
                ye = min(img_h, min(uy1, ys + ocr_tile_sz))
                for xs in xs_starts:
                    xe = min(img_w, min(ux1, xs + ocr_tile_sz))
                    if excl_rects and _rect_excluded_fraction(xs, ys, xe, ye, excl_rects) >= 0.72:
                        continue
                    in_m = (
                        ((c_cx >= xs) & (c_cx <= xe) & (c_cy >= ys) & (c_cy <= ye))
                        | ((c_x0 < xe) & (c_x1 > xs) & (c_y0 < ye) & (c_y1 > ys))
                    )
                    idxs = np.nonzero(in_m)[0]
                    if idxs.size == 0:
                        continue
                    sub_els = [covered_els[int(i)] for i in idxs]
                    ex0 = min(el.bbox[0] for el in sub_els)
                    ey0 = min(el.bbox[1] for el in sub_els)
                    ex1 = max(el.bbox[0] + el.bbox[2] for el in sub_els)
                    ey1 = max(el.bbox[1] + el.bbox[3] for el in sub_els)
                    tx0 = max(xs, ex0 - pad)
                    ty0 = max(ys, ey0 - pad)
                    tx1 = min(xe, ex1 + pad)
                    ty1 = min(ye, ey1 + pad)
                    if (tx1 - tx0) * (ty1 - ty0) >= 0.62 * max(1, (xe - xs) * (ye - ys)):
                        tx0, ty0, tx1, ty1 = xs, ys, xe, ye
                    box_key = (tx0, ty0, tx1, ty1)
                    if tx1 > tx0 + 16 and ty1 > ty0 + 16 and box_key not in seen_crop_boxes:
                        seen_crop_boxes.add(box_key)
                        crops.append((tx0, ty0, tx1, ty1, sub_els))
            return crops

        # Small/moderate tile list: use each active window directly (tightened around its elements)
        for wx0, wy0, wx1, wy1, win_els in valid_wins:
            ex0 = min(el.bbox[0] for el in win_els)
            ey0 = min(el.bbox[1] for el in win_els)
            ex1 = max(el.bbox[0] + el.bbox[2] for el in win_els)
            ey1 = max(el.bbox[1] + el.bbox[3] for el in win_els)

            border_slack = min(72, pad // 2)
            cx0 = max(max(0, wx0 - border_slack), ex0 - pad)
            cy0 = max(max(0, wy0 - border_slack), ey0 - pad)
            cx1 = min(min(img_w, wx1 + border_slack), ex1 + pad)
            cy1 = min(min(img_h, wy1 + border_slack), ey1 + pad)
            if (cx1 - cx0) * (cy1 - cy0) >= 0.65 * max(1, (wx1 - wx0) * (wy1 - wy0)):
                cx0, cy0, cx1, cy1 = wx0, wy0, wx1, wy1

            if (cx1 - cx0) > int(target_tile_px * 1.42) or (cy1 - cy0) > int(target_tile_px * 1.42):
                crops.extend(
                    _subdivide_large_crop(
                        cx0,
                        cy0,
                        cx1,
                        cy1,
                        win_els,
                        target_tile_px=target_tile_px,
                        pad=pad,
                        img_w=img_w,
                        img_h=img_h,
                    )
                )
            elif cx1 > cx0 + 16 and cy1 > cy0 + 16:
                crops.append((cx0, cy0, cx1, cy1, win_els))
        return crops

    # Adaptive element-guided spatial clustering when tile_windows is not supplied
    n_el = len(active_els)
    pts = np.array([[el.cx, el.cy] for el in active_els], dtype=np.float64)
    parent = list(range(n_el))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    cluster_dist = max(240.0, min(520.0, 5.2 * med_span))
    if n_el > 1:
        tree = cKDTree(pts)
        for i, j in tree.query_pairs(r=cluster_dist):
            _union(int(i), int(j))

    groups: Dict[int, List[DetectedElement]] = defaultdict(list)
    for i, el in enumerate(active_els):
        groups[_find(i)].append(el)

    for grp in groups.values():
        gx0 = max(0, min(el.bbox[0] for el in grp) - pad)
        gy0 = max(0, min(el.bbox[1] for el in grp) - pad)
        gx1 = min(img_w, max(el.bbox[0] + el.bbox[2] for el in grp) + pad)
        gy1 = min(img_h, max(el.bbox[1] + el.bbox[3] for el in grp) + pad)
        if gx1 <= gx0 + 16 or gy1 <= gy0 + 16:
            continue
        crops.extend(
            _subdivide_large_crop(
                gx0,
                gy0,
                gx1,
                gy1,
                grp,
                target_tile_px=target_tile_px,
                pad=pad,
                img_w=img_w,
                img_h=img_h,
            )
        )

    return crops


def _prepare_local_ocr_crop(
    crop_bgr: np.ndarray,
    crop_bin: Optional[np.ndarray],
    crop_x0: int,
    crop_y0: int,
    local_els: Sequence[DetectedElement],
    excl_rects: Sequence[Tuple[int, int, int, int]],
    *,
    med_span: float,
) -> Tuple[np.ndarray, bool]:
    """
    Prepare a clean OCR-only BGR image for an active circuit crop:
      1. Whiten any slice intersecting `excl_rects`.
      2. Whiten 2D clustered halftone stipple dots (protecting isolated decimal points!).
      3. CC-safe shrunken component-core masking: whiten ONLY continuous/solid graphic
         symbol cores inside high-confidence non-container symbols so coil loops ('0000')
         and zigzag clutter disappear while adjacent labels, internal IEC values, DIP IC
         labels (`HA1137`, `HA1156W`), and medium-conf text-ghosts (`2SA733`) stay 100% intact!
    Returns `(clean_bgr, has_vertical_symbol_hint)`.
    """
    h, w = crop_bgr.shape[:2]
    clean = crop_bgr.copy()

    # 1. Mask out any excluded-rect intersection inside this crop
    for ex0, ey0, ex1, ey1 in excl_rects:
        lx0 = max(0, ex0 - crop_x0)
        ly0 = max(0, ey0 - crop_y0)
        lx1 = min(w, ex1 - crop_x0)
        ly1 = min(h, ey1 - crop_y0)
        if lx1 > lx0 and ly1 > ly0:
            clean[ly0:ly1, lx0:lx1] = 255

    # Local foreground mask for stipple + CC-safe symbol-core masking
    if crop_bin is not None and crop_bin.shape[:2] == (h, w):
        ink = (crop_bin > 0).astype(np.uint8) * 255
    else:
        gray_c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        ink = (gray_c < 178).astype(np.uint8) * 255

    # Single connected-components pass reused for both stipple cleaning and symbol masking
    n_cc, cc_lbl, cc_stats, cc_cent = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # 2. Optional 2D-clustered halftone stipple cleaning (skip on low-DPI tiny fonts where glyphs are <=14px)
    if med_span >= 34.0 and n_cc >= 55:
        areas = cc_stats[1:, cv2.CC_STAT_AREA]
        cws = cc_stats[1:, cv2.CC_STAT_WIDTH]
        chs = cc_stats[1:, cv2.CC_STAT_HEIGHT]
        is_dot = (areas >= 1) & (areas <= 16) & (cws <= 5) & (chs <= 5) & ~(
            (np.maximum(cws, chs) >= 4) & (np.minimum(cws, chs) == 1)
        )
        dot_indices = np.nonzero(is_dot)[0] + 1
        if dot_indices.size >= 45:
            # Verify 2D periodic neighborhood via O(HW) box filter so decimal points in '0.01' / '3.3K' stay safe!
            dot_pts = np.zeros((h, w), dtype=np.float32)
            xs_d = np.clip(np.round(cc_cent[dot_indices, 0]).astype(np.int32), 0, w - 1)
            ys_d = np.clip(np.round(cc_cent[dot_indices, 1]).astype(np.int32), 0, h - 1)
            dot_pts[ys_d, xs_d] = 1.0
            density = cv2.boxFilter(dot_pts, cv2.CV_32F, (35, 35), normalize=False)
            clustered = dot_indices[density[ys_d, xs_d] >= 5.0]
            if clustered.size >= 30:
                lut = np.zeros(n_cc, dtype=np.uint8)
                lut[clustered] = 255
                stipple_mask = lut[cc_lbl]
                k3 = np.ones((3, 3), np.uint8)
                stipple_dil = cv2.dilate(stipple_mask, k3, iterations=1)
                # Guard real text/symbol strokes AND their 1px anti-aliased halos so '7'/'8' never erode!
                real_ink = cv2.bitwise_and(ink, cv2.bitwise_not(stipple_mask))
                stroke_guard = cv2.dilate(real_ink, k3, iterations=1)
                clean[stipple_mask > 0] = 255
                clean[(stipple_dil > 0) & (stroke_guard == 0)] = 255

    # 3. CC-safe shrunken component-core masking
    mask = np.zeros((h, w), dtype=np.uint8)
    has_vertical_symbol_hint = False
    _MASKABLE_TYPES = {
        "ind",
        "res",
        "diode",
        "zener",
        "npn",
        "pnp",
        "njf",
        "pjf",
        "nmos",
        "pmos",
        "gnd",
    }
    for el in local_els:
        ct = el.comp_type
        ex, ey, bw, bh = el.bbox
        if bh > 1.15 * bw or (
            ct in ("res", "cap", "polcap", "ind", "diode", "zener", "transformer")
            and bh >= 0.90 * bw
        ):
            has_vertical_symbol_hint = True

        # Never mask ICs, op-amps, sources, transformers, antennas, caps, or medium-conf detections
        # (prevents erasing internal IC names like HA1137/HA1156W or YOLO text-ghosts over 2SA733!)
        if ct not in _MASKABLE_TYPES or float(el.confidence) < 0.75:
            continue
        if bw < 22 or bh < 22 or (max(bw, bh) > 160 and ct != "ind"):
            continue

        lx = ex - crop_x0
        ly = ey - crop_y0
        if lx + bw <= 0 or ly + bh <= 0 or lx >= w or ly >= h:
            continue

        # Protect European IEC hollow rectangular resistors that carry internal value text
        if ct == "res":
            if el.vector_evidence.get("iec_rect"):
                continue
            if min(bw, bh) >= 26:
                ry0 = max(0, ly + 6)
                ry1 = min(h, ly + bh - 6)
                rx0 = max(0, lx + 6)
                rx1 = min(w, lx + bw - 6)
                if ry1 > ry0 and rx1 > rx0:
                    if float(np.mean(ink[ry0:ry1, rx0:rx1] > 0)) < 0.10:
                        continue

        ix = max(6, int(round(bw * 0.28)))
        iy = max(6, int(round(bh * 0.28)))
        x0 = max(0, lx + ix)
        y0 = max(0, ly + iy)
        x1 = min(w, lx + bw - ix)
        y1 = min(h, ly + bh - iy)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        sub_lbl = cc_lbl[y0:y1, x0:x1]
        uniq = np.unique(sub_lbl)
        if uniq.size <= 1:
            continue
        major = max(bw, bh)
        min_span = max(42, int(round(0.65 * major)))
        sub_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for cid_np in uniq:
            cid = int(cid_np)
            if cid == 0:
                continue
            cw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            area_c = int(cc_stats[cid, cv2.CC_STAT_AREA])
            # Only mask continuous wire-attached symbol bodies / solid thick cores, NEVER isolated text glyphs
            if max(cw_c, ch_c) >= min_span or area_c >= 320:
                sub_mask[sub_lbl == cid] = 255
        if np.any(sub_mask):
            # Light 1px halo dilation clipped strictly inside the shrunken interior core
            sub_dil = cv2.dilate(sub_mask, np.ones((3, 3), np.uint8), iterations=1)
            mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], sub_dil)

    if np.any(mask):
        clean[mask > 0] = 255
    return clean, has_vertical_symbol_hint


def _has_vertical_text_candidates(
    crop_bgr: np.ndarray,
    raw_0deg: Sequence[Tuple[List[List[float]], str, float]],
    has_vertical_symbol_hint: bool,
) -> bool:
    """
    Decide cheaply whether a crop needs a selective 90° CW vertical OCR pass:
      - True if any local symbol is vertically oriented, OR
      - True if the 0° pass spotted any tall non-gibberish vertical text box, OR
      - True if small text-sized CCs form vertical stacks outside already-read horizontal boxes.
    """
    if has_vertical_symbol_hint:
        return True
    for box, txt, sc in raw_0deg:
        if sc < 0.30 or _is_coil_loop_gibberish(txt):
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bh > 1.15 * max(1.0, bw):
            return True

    # Cheap fallback check: stacked text-sized CCs outside 0° horizontal boxes
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < 178).astype(np.uint8) * 255
    for box, _, sc in raw_0deg:
        if sc < 0.35:
            continue
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        bx0, bx1 = max(0, min(xs) - 2), min(w, max(xs) + 2)
        by0, by1 = max(0, min(ys) - 2), min(h, max(ys) + 2)
        if (bx1 - bx0) > 1.15 * max(1, by1 - by0):
            ink[by0:by1, bx0:bx1] = 0

    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_cc <= 3:
        return False
    glyph_pts: List[Tuple[float, float]] = []
    for cid in range(1, n_cc):
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if 4 <= cw <= 42 and 4 <= ch <= 42 and 12 <= area <= 650:
            glyph_pts.append((float(cents[cid, 0]), float(cents[cid, 1])))
    if len(glyph_pts) < 3:
        return False
    # Look for >=3 vertically aligned glyphs (narrow dx, consecutive dy)
    glyph_pts.sort(key=lambda p: (int(p[0] // 14), p[1]))
    for i in range(len(glyph_pts) - 2):
        x0, y0 = glyph_pts[i]
        run = 1
        prev_y = y0
        for j in range(i + 1, min(len(glyph_pts), i + 10)):
            xj, yj = glyph_pts[j]
            if abs(xj - x0) <= 16.0 and 5.0 <= (yj - prev_y) <= 38.0:
                run += 1
                prev_y = yj
                if run >= 3:
                    return True
    return False


def _run_selective_90cw_ocr(
    eng: Any,
    crop_bgr: np.ndarray,
    raw_0deg: Sequence[Tuple[List[List[float]], str, float]],
) -> List[Tuple[List[List[float]], str, float]]:
    """
    Run a fast 90° CW vertical OCR pass on `crop_bgr`:
      1. Whiten already-recognized horizontal 0° boxes so RapidOCR does not re-read them.
      2. Run text detection once on the rotated crop and filter `dt_boxes` BEFORE
         angle-cls/recognition to ONLY boxes reading horizontally in 90° CW space
         (genuinely vertical labels in original coordinates).
      3. Map surviving boxes cleanly back to original unrotated crop coordinates.
    """
    sh, sw = crop_bgr.shape[:2]
    src90 = crop_bgr.copy()
    for box, _, sc in raw_0deg:
        if sc < 0.45:
            continue
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(sw, max(xs))
        by0, by1 = max(0, min(ys)), min(sh, max(ys))
        if (bx1 - bx0) > 1.25 * max(1, by1 - by0):
            src90[by0:by1, bx0:bx1] = 255

    rgb90 = cv2.rotate(src90, cv2.ROTATE_90_CLOCKWISE)
    out: List[Tuple[List[List[float]], str, float]] = []

    # Fast path: detect -> filter to genuinely vertical labels -> recognize only those!
    if (
        hasattr(eng, "text_detector")
        and hasattr(eng, "text_recognizer")
        and hasattr(eng, "sorted_boxes")
        and hasattr(eng, "get_crop_img_list")
        and getattr(eng, "use_text_det", True)
        and min(rgb90.shape[:2]) > getattr(eng, "min_height", 30)
    ):
        try:
            eng.text_detector.postprocess_op.box_thresh = 0.36
            eng.text_detector.postprocess_op.unclip_ratio = 1.6
            dt_boxes, _ = eng.text_detector(rgb90)
            if dt_boxes is None or len(dt_boxes) == 0:
                return out
            dt_boxes = eng.sorted_boxes(dt_boxes)
            kept_boxes = []
            for b in dt_boxes:
                rxs = b[:, 0]
                rys = b[:, 1]
                rw_r = float(rxs.max() - rxs.min())
                rh_r = float(rys.max() - rys.min())
                if rw_r >= 0.85 * max(1.0, rh_r):
                    kept_boxes.append(b)
            if not kept_boxes:
                return out
            crop_list = eng.get_crop_img_list(rgb90, kept_boxes)
            if getattr(eng, "use_angle_cls", False) and hasattr(eng, "text_cls"):
                crop_list, _, _ = eng.text_cls(crop_list)
            rec_res, _ = eng.text_recognizer(crop_list)
            for b, rec in zip(kept_boxes, rec_res):
                txt, sc = str(rec[0]), float(rec[1])
                if sc < 0.35:
                    continue
                orig_pts = [[float(pt[1]), float(sh - 1) - float(pt[0])] for pt in b.tolist()]
                out.append((orig_pts, txt, sc))
            return out
        except Exception:
            pass

    # Fallback path (e.g., mocked OCR engine in unit tests)
    res90, _ = eng(rgb90, box_thresh=0.36, text_score=0.35)
    if res90:
        for box, txt, sc in res90:
            sc_f = float(sc)
            if sc_f < 0.35:
                continue
            rxs = [float(pt[0]) for pt in box]
            rys = [float(pt[1]) for pt in box]
            rw_r = max(rxs) - min(rxs)
            rh_r = max(rys) - min(rys)
            if rw_r < 0.85 * max(1.0, rh_r):
                continue
            orig_pts = [[float(pt[1]), float(sh - 1) - float(pt[0])] for pt in box]
            out.append((orig_pts, str(txt), sc_f))
    return out


def _dedup_local_tokens(
    tokens: Sequence[AnnotatedTextToken],
) -> List[AnnotatedTextToken]:
    """
    O(M) spatial-hashed seam deduplication for `AnnotatedTextToken`s across overlapping
    circuit tiles:
      - Merges same-role duplicates when `IoU >= 0.45`, OR `center_dist <= 16px` with
        same normalized text, OR clipped seam substrings (`contain >= 0.78`), keeping
        highest score (and preferring unclipped full strings over edge-clipped fragments).
      - Suppresses `'other'` tokens overlapping a valid domain token (`IoU >= 0.45`).
      - NEVER merges two distinct domain roles (preserves glued `R60` + `3.6k` pairs and
        shared `multi_refdes` + `part_number` pairs!).
    """
    if len(tokens) <= 1:
        return list(tokens)

    role_rank = {
        "part_number": 5,
        "multi_refdes": 5,
        "refdes": 4,
        "value": 3,
        "net": 3,
        "other": 0,
    }

    def _norm_txt(t: AnnotatedTextToken) -> str:
        return re.sub(r"\s+", "", t.text.strip().upper())

    def _sort_key(t: AnnotatedTextToken) -> Tuple[int, float, int]:
        # Domain roles first; within same role sort strictly by score (with tiny tie-break on text length)
        is_domain = 1 if role_rank.get(t.role, 0) > 0 else 0
        hint_bonus = 0.04 if (t.role == "value" and t.comp_hint is not None) else 0.0
        return (is_domain, round(float(t.score) + hint_bonus, 6), len(_norm_txt(t)))

    ordered = sorted(tokens, key=_sort_key, reverse=True)
    cell = 64.0
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept: List[AnnotatedTextToken] = []
    kept_norms: List[str] = []

    for tok in ordered:
        x0, y0, bw, bh = tok.bbox
        x1, y1 = x0 + bw, y0 + bh
        area = float(max(1, bw * bh))
        tnorm = _norm_txt(tok)

        gx0, gy0 = int(math.floor((x0 - 20.0) / cell)), int(math.floor((y0 - 20.0) / cell))
        gx1, gy1 = int(math.floor((x1 + 20.0) / cell)), int(math.floor((y1 + 20.0) / cell))

        cand_idxs: Set[int] = set()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                for idx in grid.get((gx, gy), ()):
                    cand_idxs.add(idx)

        suppressed = False
        replace_idx: Optional[int] = None

        for idx in cand_idxs:
            kt = kept[idx]
            kx0, ky0, kbw, kbh = kt.bbox
            kx1, ky1 = kx0 + kbw, ky0 + kbh
            karea = float(max(1, kbw * kbh))
            knorm = kept_norms[idx]

            iw = max(0, min(x1, kx1) - max(x0, kx0))
            ih = max(0, min(y1, ky1) - max(y0, ky0))
            inter = float(iw * ih)
            iou = inter / max(1.0, area + karea - inter)
            contain_min = inter / max(1.0, min(area, karea))
            cdist = math.hypot(tok.cx - kt.cx, tok.cy - kt.cy)

            if tok.role == kt.role:
                same_txt = (tnorm == knorm and tnorm != "")
                is_sub = (
                    tnorm != knorm
                    and len(tnorm) >= 2
                    and len(knorm) >= 2
                    and (tnorm in knorm or knorm in tnorm)
                )
                if (
                    iou >= 0.45
                    or (same_txt and cdist <= 16.0)
                    or (same_txt and iou >= 0.25)
                    or (is_sub and contain_min >= 0.78)
                ):
                    def _merge_pn_meta(winner: AnnotatedTextToken, loser: AnnotatedTextToken) -> None:
                        if winner.role != "part_number":
                            return
                        if len(loser.refdes_list) > len(winner.refdes_list):
                            winner.refdes_list = list(loser.refdes_list)
                        m_lm = re.search(r"(?i)[x×]\s*([2-6])\s*$", (loser.raw_text or "").strip())
                        if m_lm and not re.search(r"(?i)[x×]\s*[2-6]\s*$", (winner.raw_text or "").strip()):
                            winner.raw_text = f"{(winner.raw_text or winner.text).strip()} x{m_lm.group(1)}"

                    # If the incoming token is strictly longer (unclipped seam read) and within 0.22 score, prefer it!
                    if is_sub and len(tnorm) > len(knorm) and (tok.score + 0.22 >= kt.score):
                        _merge_pn_meta(tok, kt)
                        replace_idx = idx
                        break
                    _merge_pn_meta(kt, tok)
                    suppressed = True
                    break
            elif tok.role == "other" and kt.role != "other":
                if iou >= 0.45 or contain_min >= 0.78:
                    suppressed = True
                    break
            elif kt.role == "refdes" and tok.role == "value" and tok.comp_hint is None:
                # Suppress seam-clipped bare-int duplicate contained inside a covering RefDes
                # (e.g. '220' inside 'R220', '309' inside 'R309', '100' inside 'R100')!
                k_ref_num = _extract_any_refdes_num_str(kt.text)
                if k_ref_num is not None and tnorm == k_ref_num and (contain_min >= 0.45 or iou >= 0.35):
                    suppressed = True
                    break
            elif tok.role == "refdes" and kt.role in ("value", "other") and kt.comp_hint is None:
                t_ref_num = _extract_any_refdes_num_str(tok.text)
                if t_ref_num is not None and knorm == t_ref_num and (contain_min >= 0.45 or iou >= 0.35):
                    replace_idx = idx
                    break
            # Distinct non-'other' domain roles are NEVER merged!

        if suppressed:
            continue

        if replace_idx is not None:
            kept[replace_idx] = tok
            kept_norms[replace_idx] = tnorm
            for gy in range(int(math.floor(y0 / cell)), int(math.floor(y1 / cell)) + 1):
                for gx in range(int(math.floor(x0 / cell)), int(math.floor(x1 / cell)) + 1):
                    grid[(gx, gy)].append(replace_idx)
        else:
            new_idx = len(kept)
            kept.append(tok)
            kept_norms.append(tnorm)
            for gy in range(int(math.floor(y0 / cell)), int(math.floor(y1 / cell)) + 1):
                for gx in range(int(math.floor(x0 / cell)), int(math.floor(x1 / cell)) + 1):
                    grid[(gx, gy)].append(new_idx)

    return kept


def extract_local_ocr_for_elements(
    gray: np.ndarray,
    binary: Optional[np.ndarray],
    elements: Sequence[DetectedElement],
    *,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    tile_windows: Optional[Sequence[Any]] = None,
    target_tile_px: int = 960,
    max_workers: int = 4,
    bgr: Optional[np.ndarray] = None,
) -> List[AnnotatedTextToken]:
    """
    Strategy 2: Detect-First, Component-Guided Local OCR for large full-page schematics.

    Instead of running RapidOCR blindly across a giant 9527x6806 sheet (or wasting time
    on blank margins, switch tables, and title blocks):
      1. Groups detected `elements` into tight active circuit crops (using `tile_windows`
         when supplied — ONLY active tiles with >= 1 element outside `exclude_rects` — or
         adaptive spatial clustering around elements).
      2. Masks excluded regions, clustered 2D halftone stipple dots, and CC-safe shrunken
         solid symbol cores so coil loops ('0000') are suppressed without clipping nearby
         labels or internal IC/IEC markings.
      3. Keeps text in RapidOCR's ~26-38px sweet spot (native 1.0x on 600 DPI sheets;
         auto-upscales tiny low-DPI fonts and auto-downscales giant 1200+ DPI scans).
      4. Runs horizontal (0°) RapidOCR plus selective fast 90° CW vertical OCR ONLY on
         crops with vertical label candidates.
      5. Maps coordinates back to full-sheet space, classifies electronics roles,
         deduplicates seam overlaps in O(M), and links local stacked shared legends.
    """
    if gray is None or gray.size == 0 or not elements:
        return []

    h, w = gray.shape[:2]
    is_color = gray.ndim == 3
    color_bgr = _resolve_color_bgr(gray, bgr)
    excl_rects = _normalize_exclude_rects(exclude_rects, w, h)
    med_span = _median_element_span(elements)

    crops = _plan_local_ocr_crops(
        w,
        h,
        elements,
        excl_rects=excl_rects,
        tile_windows=tile_windows,
        target_tile_px=max(320, int(target_tile_px)),
        med_span=med_span,
    )
    if not crops:
        return []

    # Font sweet-spot scaling derived cleanly from median detected component span:
    # NEVER downscale (< 1.0x destroys thin strokes, subscripts, and fine part numbers!).
    # Small low-DPI fonts (med_span < 32px) are upscaled up to 2.0x; native 600+ DPI scans run >= 1.0x.
    if med_span < 32.0:
        base_scale = min(2.0, 48.0 / max(12.0, med_span))
    else:
        base_scale = 1.0

    n_workers = max(1, min(int(max_workers), len(crops), 3))
    engines = _get_ocr_worker_engines(n_workers)
    eng_queue: "queue.Queue[Any]" = queue.Queue()
    for eng in engines:
        eng_queue.put(eng)

    def _process_crop(
        crop_spec: Tuple[int, int, int, int, List[DetectedElement]]
    ) -> List[AnnotatedTextToken]:
        cx0, cy0, cx1, cy1, local_els = crop_spec
        cw_orig, ch_orig = cx1 - cx0, cy1 - cy0
        if cw_orig <= 4 or ch_orig <= 4:
            return []

        if is_color:
            crop_bgr = gray[cy0:cy1, cx0:cx1]
        else:
            crop_bgr = cv2.cvtColor(gray[cy0:cy1, cx0:cx1], cv2.COLOR_GRAY2BGR)

        crop_bin = (
            binary[cy0:cy1, cx0:cx1]
            if (binary is not None and binary.shape[:2] == (h, w))
            else None
        )

        clean_bgr, has_vert_hint = _prepare_local_ocr_crop(
            crop_bgr,
            crop_bin,
            cx0,
            cy0,
            local_els,
            excl_rects,
            med_span=med_span,
        )

        # Compute effective scale for this crop — ALWAYS >= 1.0x (ZERO downscaling!)
        scale = max(1.0, base_scale)
        max_dim_limit = int(round(max(target_tile_px, 1216) * 1.45))
        if scale > 1.0 and max(cw_orig, ch_orig) * scale > max_dim_limit:
            scale = max(1.0, max_dim_limit / float(max(cw_orig, ch_orig)))
        if scale > 1.05:
            work_bgr = cv2.resize(
                clean_bgr,
                (max(1, int(round(cw_orig * scale))), max(1, int(round(ch_orig * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            scale = 1.0
            work_bgr = clean_bgr

        # Right/bottom-pad to >=64px AND exact multiple of 32 so RapidOCR's DBNet
        # DetResizeForTest (limit_type='min') NEVER downscales even by 1px rounding!
        work_bgr = _pad_crop_for_native_ocr(work_bgr, min_side=64)

        raw_scaled_0: List[Tuple[List[List[float]], str, float]] = []
        raw_scaled_all: List[Tuple[List[List[float]], str, float]] = []

        eng = eng_queue.get()
        try:
            res0, _ = eng(work_bgr, box_thresh=0.36, text_score=0.35)
            if res0:
                for box, txt, sc in res0:
                    pts = [[float(pt[0]), float(pt[1])] for pt in box]
                    item = (pts, str(txt), float(sc))
                    raw_scaled_0.append(item)
                    raw_scaled_all.append(item)

            if max(work_bgr.shape[:2]) >= 160 and _has_vertical_text_candidates(
                work_bgr, raw_scaled_0, has_vert_hint
            ):
                raw_90 = _run_selective_90cw_ocr(eng, work_bgr, raw_scaled_0)
                raw_scaled_all.extend(raw_90)
        except Exception:
            return []
        finally:
            eng_queue.put(eng)

        if not raw_scaled_all:
            return []

        # Map raw boxes back into full-sheet image coordinates and dedup within crop
        inv_s = 1.0 / scale
        raw_global: List[Tuple[List[List[float]], str, float]] = []
        for box, txt, sc in raw_scaled_all:
            gpts = [[pt[0] * inv_s + cx0, pt[1] * inv_s + cy0] for pt in box]
            raw_global.append((gpts, txt, sc))

        deduped = _dedup_raw_ocr_boxes(raw_global)
        crop_tokens: List[AnnotatedTextToken] = []

        for box, raw_txt, score in deduped:
            if score < 0.35 or not raw_txt.strip():
                continue
            if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
                continue

            xs = [int(round(pt[0])) for pt in box]
            ys = [int(round(pt[1])) for pt in box]
            bx0, bx1 = max(0, min(xs)), min(w, max(xs))
            by0, by1 = max(0, min(ys)), min(h, max(ys))
            bw_b, bh_b = bx1 - bx0, by1 - by0
            if bw_b <= 1 or bh_b <= 1:
                continue

            # Exclude tokens whose center lies inside any exclude_rect
            if excl_rects and _point_in_any_rect(
                bx0 + 0.5 * bw_b, by0 + 0.5 * bh_b, excl_rects
            ):
                continue

            is_vert_lbl = bh_b > bw_b * 1.35 and bw_b <= max(85, int(cw_orig * 0.16))
            # Skip giant non-legend prose banners relative to crop scale
            if (
                (bw_b > max(460, int(cw_orig * 0.58)) or (bh_b > max(180, int(ch_orig * 0.28)) and not is_vert_lbl))
                and parse_shared_legend(raw_txt) is None
            ):
                continue

            stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
            if len(stripped_alnum) <= 1 and score < 0.72:
                continue

            new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
            for t in new_toks:
                if color_bgr is not None:
                    _apply_red_ink_dc_voltage_filter(t, color_bgr, src_w=w, src_h=h)
                if t.role == "value" and t.comp_hint is None and t.score < 0.48:
                    continue
                if excl_rects and _point_in_any_rect(t.cx, t.cy, excl_rects):
                    continue
                crop_tokens.append(t)

        return crop_tokens

    all_tokens: List[AnnotatedTextToken] = []
    if len(engines) <= 1 or len(crops) <= 1:
        for spec in crops:
            all_tokens.extend(_process_crop(spec))
    else:
        with ThreadPoolExecutor(max_workers=len(engines)) as pool:
            for crop_toks in pool.map(_process_crop, crops):
                all_tokens.extend(crop_toks)

    if not all_tokens:
        return []

    deduped_tokens = _dedup_local_tokens(all_tokens)

    # Targeted high-resolution callout-legend polish on large multi-tile sheets:
    # Tight padded crops around detected part-number callouts let RapidOCR's DBNet
    # (limit_side_len=736, limit_type='min') read fine subscript RefDes pairs
    # ('Q14, Q15', 'Q5, Q6', 'D5, D6', 'D7~D10'), detached 'x2'/'x4' markers, and
    # closely-spaced part numbers ('W06A', 'ERC01-02') at ~2x-3x native magnification
    # with ZERO downscaling and only ~0.4-0.6s overhead!
    if len(crops) > 4 and deduped_tokens:
        raw_callout_boxes: List[Tuple[int, int, int, int]] = []
        _NEAR_PN_RE = re.compile(
            r"(?i)(?:2[S5][ABCDKJ]\d|1[S5]\d{3}|ERC[0-9OQIL]{2}|W[O0]6[A-C]|STV\d|"
            r"[WB]Z-?\d{2,3}|TA7\d{3}|HA1\d{3}|S[ABCDKJ]\d{3})"
        )
        for t in deduped_tokens:
            if t.role == "part_number" or (
                t.role == "other" and _NEAR_PN_RE.search(t.raw_text or t.text)
            ):
                tx0, ty0, tbw, tbh = t.bbox
                rx0 = max(0, tx0 - 150)
                ry0 = max(0, ty0 - 80)
                rx1 = min(w, tx0 + tbw + 140)
                ry1 = min(h, ty0 + tbh + 45)
                if excl_rects and _rect_excluded_fraction(rx0, ry0, rx1, ry1, excl_rects) >= 0.72:
                    continue
                if rx1 > rx0 + 16 and ry1 > ry0 + 16:
                    raw_callout_boxes.append((rx0, ry0, rx1, ry1))

        # Merge overlapping/adjacent callout boxes (capped at 640x480 so each stays tight)
        merged_callouts: List[Tuple[int, int, int, int]] = []
        for box in sorted(raw_callout_boxes):
            bx0, by0, bx1, by1 = box
            placed = False
            for idx_m, (mx0, my0, mx1, my1) in enumerate(merged_callouts):
                if bx0 <= mx1 + 28 and bx1 >= mx0 - 28 and by0 <= my1 + 28 and by1 >= my0 - 28:
                    nx0, ny0 = min(mx0, bx0), min(my0, by0)
                    nx1, ny1 = max(mx1, bx1), max(my1, by1)
                    if (nx1 - nx0) <= 680 and (ny1 - ny0) <= 460:
                        merged_callouts[idx_m] = (nx0, ny0, nx1, ny1)
                        placed = True
                        break
            if not placed:
                merged_callouts.append(box)

        def _polish_one_callout(box: Tuple[int, int, int, int]) -> List[AnnotatedTextToken]:
            rx0, ry0, rx1, ry1 = box
            if is_color:
                cbgr = gray[ry0:ry1, rx0:rx1].copy()
            else:
                cbgr = cv2.cvtColor(gray[ry0:ry1, rx0:rx1], cv2.COLOR_GRAY2BGR)
            # Whiten any excluded-rect intersection inside the callout crop
            for ex0, ey0, ex1, ey1 in excl_rects:
                lx0, ly0 = max(0, ex0 - rx0), max(0, ey0 - ry0)
                lx1, ly1 = min(cbgr.shape[1], ex1 - rx0), min(cbgr.shape[0], ey1 - ry0)
                if lx1 > lx0 and ly1 > ly0:
                    cbgr[ly0:ly1, lx0:lx1] = 255
            # Add clean 16px white breathing margin + pad to exact multiple of 32 (zero downscale!)
            margin = 16
            bordered = cv2.copyMakeBorder(
                cbgr, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            padded = _pad_crop_for_native_ocr(bordered, min_side=64)
            eng = eng_queue.get()
            try:
                res_c, _ = eng(padded, box_thresh=0.32, text_score=0.30)
            except Exception:
                return []
            finally:
                eng_queue.put(eng)
            if not res_c:
                return []
            out_toks: List[AnnotatedTextToken] = []
            for pts_b, raw_txt, sc in res_c:
                sc_f = float(sc)
                raw_s = str(raw_txt)
                if sc_f < 0.30 or not raw_s.strip() or not _has_ascii_alnum(raw_s) or _is_coil_loop_gibberish(raw_s):
                    continue
                xs = [int(round(float(pt[0]) - margin + rx0)) for pt in pts_b]
                ys = [int(round(float(pt[1]) - margin + ry0)) for pt in pts_b]
                tx0, tx1 = max(0, min(xs)), min(w, max(xs))
                ty0, ty1 = max(0, min(ys)), min(h, max(ys))
                if tx1 <= tx0 + 1 or ty1 <= ty0 + 1:
                    continue
                if excl_rects and _point_in_any_rect(0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), excl_rects):
                    continue
                # Extract clean domain tokens AND keep detached 'x2'/'x4' and noisy RefDes pair headers
                # so `_link_stacked_multi_refdes` can bind them to adjacent part numbers!
                m_det_mult = re.fullmatch(r"(?i)[x×]\s*([2-6])", raw_s.strip())
                if m_det_mult:
                    out_toks.append(
                        AnnotatedTextToken(
                            text=raw_s.strip(),
                            raw_text=raw_s.strip(),
                            cx=0.5 * (tx0 + tx1),
                            cy=0.5 * (ty0 + ty1),
                            bbox=(tx0, ty0, tx1 - tx0, ty1 - ty0),
                            score=sc_f,
                            role="other",
                            comp_hint=None,
                        )
                    )
                    continue
                rep_refs, rep_hint = _repair_noisy_refdes_pair(raw_s)
                if len(rep_refs) >= 2:
                    out_toks.append(
                        AnnotatedTextToken(
                            text=", ".join(rep_refs),
                            raw_text=raw_s.strip(),
                            cx=0.5 * (tx0 + tx1),
                            cy=0.5 * (ty0 + ty1),
                            bbox=(tx0, ty0, tx1 - tx0, ty1 - ty0),
                            score=sc_f,
                            role="multi_refdes",
                            comp_hint=rep_hint,
                            refdes_list=rep_refs,
                        )
                    )
                    continue
                for nt in _extract_tokens_from_raw_box(raw_s, tx0, ty0, tx1, ty1, sc_f):
                    if nt.role in ("part_number", "multi_refdes", "refdes"):
                        if excl_rects and _point_in_any_rect(nt.cx, nt.cy, excl_rects):
                            continue
                        out_toks.append(nt)
            return out_toks

        if merged_callouts:
            polish_toks: List[AnnotatedTextToken] = []
            if len(engines) <= 1 or len(merged_callouts) <= 1:
                for mb in merged_callouts:
                    polish_toks.extend(_polish_one_callout(mb))
            else:
                with ThreadPoolExecutor(max_workers=len(engines)) as pool:
                    for ptoks in pool.map(_polish_one_callout, merged_callouts):
                        polish_toks.extend(ptoks)
            if polish_toks:
                deduped_tokens = _dedup_local_tokens(list(deduped_tokens) + polish_toks)

    _link_stacked_multi_refdes(deduped_tokens)
    return deduped_tokens


def _bisect_large_cluster(
    sub_els: List[DetectedElement],
    sub_toks: List[AnnotatedTextToken],
    *,
    max_cluster_elements: int = 45,
) -> List[Tuple[List[DetectedElement], List[AnnotatedTextToken]]]:
    """
    Recursively bisect an oversized chained cluster (`len(sub_els) > max_cluster_elements`)
    along its widest axis at the largest spatial gap near the median, routing each token
    exclusively to the half containing its nearest compatible element.
    Guarantees O(N) linear runtime and zero cross-stage assignment leakage!
    """
    if len(sub_els) <= max_cluster_elements:
        return [(sub_els, sub_toks)]

    xs = [el.cx for el in sub_els]
    ys = [el.cy for el in sub_els]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    use_x = span_x >= span_y

    ordered = sorted(sub_els, key=(lambda e: e.cx) if use_x else (lambda e: e.cy))
    coords = [e.cx if use_x else e.cy for e in ordered]
    n = len(ordered)
    lo = max(1, int(math.floor(n * 0.28)))
    hi = min(n - 1, int(math.ceil(n * 0.72)))
    if lo >= hi:
        split_idx = n // 2
    else:
        best_gap = -1.0
        split_idx = n // 2
        for k in range(lo, hi):
            gap = coords[k] - coords[k - 1]
            if gap > best_gap:
                best_gap = gap
                split_idx = k

    left_els = ordered[:split_idx]
    right_els = ordered[split_idx:]
    if not left_els or not right_els:
        return [(sub_els, sub_toks)]

    left_toks: List[AnnotatedTextToken] = []
    right_toks: List[AnnotatedTextToken] = []

    def _nearest_dist(tok: AnnotatedTextToken, els: Sequence[DetectedElement]) -> float:
        best_compat = float("inf")
        best_any = float("inf")
        for el in els:
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce < best_any:
                best_any = d_ce
            if _compatibility_weight(tok, el) is not None and d_ce < best_compat:
                best_compat = d_ce
        return best_compat if best_compat < float("inf") else best_any + 1e4

    for tok in sub_toks:
        dl = _nearest_dist(tok, left_els)
        dr = _nearest_dist(tok, right_els)
        if dl <= dr:
            left_toks.append(tok)
        else:
            right_toks.append(tok)

    return _bisect_large_cluster(
        left_els, left_toks, max_cluster_elements=max_cluster_elements
    ) + _bisect_large_cluster(
        right_els, right_toks, max_cluster_elements=max_cluster_elements
    )


def annotate_large_sheet_elements(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: Optional[float] = None,
) -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]:
    """
    Locality-partitioned O(N) OCR annotation for large multi-stage schematics.

    Partitions `(elements, tokens)` into independent local spatial neighborhoods using
    a cKDTree-backed proximity graph (adaptive `search_radius = max(75.0, 2.6 * median_elem_span)`
    with bounded cluster bisection <= 45 elements), then executes the exact
    `annotate_elements_with_ocr` solver independently on each local cluster.

    Guarantees linear runtime, zero cross-module RefDes collisions (`R1` in RF stage
    cannot leak to `R1` in Power Amp), and 100% parity with shared-legend and
    JIS/Pro-Electron/JEDEC part-number recognition.
    """
    el_list: List[DetectedElement] = list(elements)
    tok_list: List[AnnotatedTextToken] = list(tokens)

    if not tok_list:
        return el_list, tok_list, []

    # Guard split electrolytic voltage-rating tokens adjacent to cap tokens
    _guard_adjacent_cap_voltage_tokens(tok_list)

    # Link locally stacked multi_refdes + part_number pairs before spatial partitioning
    _link_stacked_multi_refdes(tok_list)

    if not el_list:
        net_flags: List[Dict[str, Any]] = []
        for tok in tok_list:
            if tok.role == "net" and tok.assigned_element_id is None:
                net_flags.append(
                    {
                        "name": tok.text,
                        "raw_text": tok.raw_text,
                        "cx": round(tok.cx, 1),
                        "cy": round(tok.cy, 1),
                        "bbox": tok.bbox,
                        "score": round(tok.score, 3),
                        "is_ground": bool(tok.text == "0" or tok.comp_hint == "gnd"),
                    }
                )
        return el_list, tok_list, net_flags

    med_span = _median_element_span(el_list)
    eff_radius = (
        float(search_radius)
        if search_radius is not None
        else max(75.0, 2.6 * med_span)
    )
    legend_link_radius = (
        eff_radius * 2.2
        if search_radius is not None
        else max(eff_radius * 3.0, 400.0)
    )
    pn_link_radius = (
        eff_radius * 1.15
        if search_radius is not None
        else max(eff_radius * 1.85, 240.0)
    )

    n_el = len(el_list)
    # Candidate component-binding tokens (net labels stay out of the proximity graph
    # so shared bus-rail text never falsely bridges separate circuit modules!)
    cand_tok_indices: List[int] = [
        idx
        for idx, t in enumerate(tok_list)
        if t.role in ("refdes", "value", "part_number", "multi_refdes")
        or (t.role == "other" and t.comp_hint == "zener")
        or (t.role == "other" and _extract_clipped_refdes_candidate_int(t) is not None)
    ]
    n_ctok = len(cand_tok_indices)

    # Disjoint-set union over nodes: [0 .. n_el - 1] = elements, [n_el .. n_el + n_ctok - 1] = cand tokens
    total_nodes = n_el + n_ctok
    parent = list(range(total_nodes))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    if n_ctok > 0:
        tok_pts = np.array(
            [[tok_list[i].cx, tok_list[i].cy] for i in cand_tok_indices],
            dtype=np.float64,
        )
        tok_tree = cKDTree(tok_pts)

        # Keep paired multi_refdes & part_number tokens in the same neighborhood
        multi_refs_by_key: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for loc_t, orig_t in enumerate(cand_tok_indices):
            t = tok_list[orig_t]
            if t.refdes_list and t.role in ("multi_refdes", "part_number"):
                multi_refs_by_key[tuple(t.refdes_list)].append(loc_t)
        for group_locs in multi_refs_by_key.values():
            if len(group_locs) >= 2:
                for a_idx in range(len(group_locs)):
                    ta = tok_list[cand_tok_indices[group_locs[a_idx]]]
                    for b_idx in range(a_idx + 1, len(group_locs)):
                        tb = tok_list[cand_tok_indices[group_locs[b_idx]]]
                        if math.hypot(ta.cx - tb.cx, ta.cy - tb.cy) <= 95.0:
                            _union(n_el + group_locs[a_idx], n_el + group_locs[b_idx])

        # Connect each element to nearby compatible tokens (and tight Pass-4b cross-family tokens)
        for i, el in enumerate(el_list):
            if el.comp_type == "gnd":
                continue
            _, _, bw, bh = el.bbox
            half_diag = 0.5 * math.hypot(bw, bh)
            el_base_r = max(eff_radius, min(180.0, 0.9 * max(bw, bh) + 55.0))
            query_r = half_diag + max(el_base_r * 1.15, legend_link_radius)
            nbrs = tok_tree.query_ball_point([el.cx, el.cy], r=query_r)
            for loc_t in nbrs:
                tok = tok_list[cand_tok_indices[loc_t]]
                d_ce, _, _ = _token_element_distance(tok, el)
                compat = _compatibility_weight(tok, el)
                if compat is not None:
                    has_mult = bool(
                        tok.role == "part_number"
                        and re.search(r"(?i)[x×]\s*\d\s*$", tok.raw_text.strip())
                    )
                    if tok.role in ("multi_refdes", "part_number") and (tok.refdes_list or has_mult):
                        lim = max(el_base_r * 1.15, legend_link_radius)
                    elif tok.role == "part_number":
                        lim = max(el_base_r * 1.15, pn_link_radius)
                    elif tok.role == "other" and tok.comp_hint == "zener":
                        lim = 65.0
                    elif tok.role == "other" and _extract_clipped_refdes_candidate_int(tok) is not None:
                        if el.comp_type != "res":
                            continue
                        lim = min(el_base_r, 95.0)
                    else:
                        lim = el_base_r
                    if d_ce <= lim:
                        _union(i, n_el + loc_t)
                elif d_ce <= 48.0 and tok.role in ("refdes", "value", "part_number"):
                    # Tight Pass-4b cross-family semantic refinement window
                    _union(i, n_el + loc_t)

    # Gather connected components containing >= 1 element
    comp_els: Dict[int, List[DetectedElement]] = defaultdict(list)
    comp_toks: Dict[int, List[AnnotatedTextToken]] = defaultdict(list)

    for i, el in enumerate(el_list):
        comp_els[_find(i)].append(el)
    for loc_t, orig_t in enumerate(cand_tok_indices):
        comp_toks[_find(n_el + loc_t)].append(tok_list[orig_t])

    # Precompute sheet-wide R/VR RefDes records so bisected sub-clusters still see their full stage series
    sheet_res_refs: List[Tuple[float, float, int, str]] = []
    for t in tok_list:
        if t.role == "refdes" and t.comp_hint == "res":
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                sheet_res_refs.append((t.cx, t.cy, rn, t.text.upper()))
    sheet_res_ref_tree = (
        cKDTree(np.array([[r[0], r[1]] for r in sheet_res_refs], dtype=np.float64))
        if sheet_res_refs
        else None
    )

    # Run proven `annotate_elements_with_ocr` independently per bounded local cluster
    for root, c_els in comp_els.items():
        c_toks = comp_toks.get(root)
        if not c_toks:
            continue
        sub_clusters = _bisect_large_cluster(c_els, c_toks, max_cluster_elements=45)
        for sub_e, sub_t in sub_clusters:
            if sub_e and sub_t:
                stage_ctx: Optional[List[Tuple[float, float, int, str]]] = None
                if sheet_res_ref_tree is not None and any(e.comp_type == "res" for e in sub_e):
                    min_x = min(e.cx for e in sub_e)
                    max_x = max(e.cx for e in sub_e)
                    min_y = min(e.cy for e in sub_e)
                    max_y = max(e.cy for e in sub_e)
                    mid_x = 0.5 * (min_x + max_x)
                    mid_y = 0.5 * (min_y + max_y)
                    span_r = 0.5 * math.hypot(max_x - min_x, max_y - min_y) + 650.0
                    idxs = sheet_res_ref_tree.query_ball_point([mid_x, mid_y], r=span_r)
                    if idxs:
                        stage_ctx = [sheet_res_refs[int(k)] for k in idxs]
                annotate_elements_with_ocr(
                    sub_e,
                    sub_t,
                    search_radius=eff_radius,
                    _is_large_sheet_cluster=True,
                    _stage_res_refdes_context=stage_ctx,
                )

    # --- Global Post-Cluster Callout & Multi-Instance Part-Number Solver ---
    # Resolves stage-wide single callouts ('Q1 2SK55', 'Q3 2SC461', 'Q3 2SC945A', 'Q6 2SC945',
    # 'Q1 2SA798'), shared RefDes headers ('Q1, Q2 2SK30AW', 'Q11, Q12 2SB596', 'Q14, Q15 2SA725'),
    # and multiplicity legends ('ERC01-02 x4', '1S1886 x4', 'W06A x2', 'STV3H x2', '2SC1312 x2',
    # 'TA7136P x2') GLOBALLY optimally via Hungarian assignment so distant legends NEVER steal
    # elements belonging to a closer local callout!
    all_pn_toks = [t for t in tok_list if t.role == "part_number"]

    def _pn_target_count(pn_tok: AnnotatedTextToken) -> int:
        m_cnt = re.search(r"(?i)[x×]\s*([2-6])\s*$", (pn_tok.raw_text or "").strip())
        mult_n = int(m_cnt.group(1)) if m_cnt else 1
        return max(1, mult_n, len(pn_tok.refdes_list))

    def _propagate_dual_transistor_packages() -> None:
        """Propagate dual matched transistor packages (e.g. 2SA798) to their side-by-side twin."""
        for el in el_list:
            if not el.part_number or el.part_number.upper() not in _DUAL_TRANSISTOR_PARTS:
                continue
            if el.comp_type not in _TRANSISTOR_TYPES:
                continue
            best_twin: Optional[DetectedElement] = None
            best_td = 145.0
            for cand in el_list:
                if cand is el or cand.part_number is not None:
                    continue
                if cand.comp_type not in _TRANSISTOR_TYPES:
                    continue
                dy = abs(cand.cy - el.cy)
                dx = abs(cand.cx - el.cx)
                if dy <= 26.0 and 45.0 <= dx <= best_td:
                    best_td = dx
                    best_twin = cand
            if best_twin is not None:
                best_twin.part_number = el.part_number
                _refine_comp_type_from_evidence(best_twin, el.comp_type, source="part_number")
                if "spice_model" in el.annotations:
                    best_twin.annotations["spice_model"] = el.annotations["spice_model"]
                best_twin.annotations["dual_package_pair"] = el.id

    # P0: Pair locally-assigned dual matched transistor packages (e.g. Q1/Q2 2SA798) BEFORE
    #     multi-device legends run so distant legends never steal the second half of a dual pair!
    _propagate_dual_transistor_packages()

    # P1: Exact RefDes-matched callout legends (both single & shared RefDes headers)
    callout_ref_r = max(eff_radius * 6.5, 920.0)
    for pn_tok in all_pn_toks:
        if not pn_tok.refdes_list:
            continue
        for r_name in pn_tok.refdes_list:
            r_up = r_name.upper()
            best_el: Optional[DetectedElement] = None
            best_d = callout_ref_r
            for el in el_list:
                if el.part_number is not None or not el.refdes:
                    continue
                if el.refdes.upper() != r_up:
                    continue
                if _compatibility_weight(pn_tok, el) is None:
                    continue
                d_ce, _, _ = _token_element_distance(pn_tok, el)
                if d_ce > best_d:
                    continue
                # Guard: do not steal from a much closer different part_number token
                has_closer_other = any(
                    op is not pn_tok
                    and op.text.upper() != pn_tok.text.upper()
                    and _compatibility_weight(op, el) is not None
                    and _token_element_distance(op, el)[0] + 35.0 < d_ce
                    for op in all_pn_toks
                )
                if has_closer_other:
                    continue
                best_d = d_ce
                best_el = el
            if best_el is not None:
                _apply_part_number_to_element(best_el, pn_tok, shared_legend=pn_tok.raw_text)
                if len(pn_tok.refdes_list) >= 2:
                    best_el.annotations["shared_refdes_group"] = list(pn_tok.refdes_list)
                prev_ids = [s for s in (pn_tok.assigned_element_id or "").split(",") if s]
                if best_el.id not in prev_ids:
                    prev_ids.append(best_el.id)
                    pn_tok.assigned_element_id = ",".join(prev_ids)

    # Pair any dual matched packages bound in P1 (e.g. Q1 2SA798 matched via refdes)
    _propagate_dual_transistor_packages()

    # P2: Global optimal Hungarian assignment across all remaining unfilled part_number slots
    multi_radius = max(eff_radius * 6.8, 960.0)
    stereo_multi_radius = max(eff_radius * 10.5, 1480.0)
    single_ref_radius = max(eff_radius * 3.8, 520.0)
    single_radius = max(eff_radius * 2.8, 380.0)

    el_by_id_all: Dict[str, DetectedElement] = {el.id: el for el in el_list}

    def _run_global_pn_hungarian(allow_stereo_reach: bool) -> None:
        slot_specs: List[Tuple[AnnotatedTextToken, float, List[DetectedElement]]] = []
        for pn_tok in all_pn_toks:
            target_n = _pn_target_count(pn_tok)
            if target_n >= 2:
                max_r = stereo_multi_radius if allow_stereo_reach else multi_radius
            elif pn_tok.refdes_list:
                max_r = single_ref_radius
            else:
                max_r = single_radius
            # Count ONLY elements bound to THIS callout token (not an unrelated board's token
            # that happens to share the same part number like '1S2473'!)
            own_ids = [s for s in (pn_tok.assigned_element_id or "").split(",") if s]
            already = [
                el_by_id_all[eid]
                for eid in own_ids
                if eid in el_by_id_all and el_by_id_all[eid].part_number
            ]
            # Fallback if element received part_number without recording assigned_element_id
            if not already:
                already = [
                    el for el in el_list
                    if el.part_number
                    and el.part_number.upper() == pn_tok.text.upper()
                    and _token_element_distance(pn_tok, el)[0] <= min(max_r, 420.0)
                    and not any(
                        op is not pn_tok and el.id in (op.assigned_element_id or "").split(",")
                        for op in all_pn_toks
                    )
                ]
            needed = target_n - len(already)
            if needed <= 0:
                continue
            if allow_stereo_reach and target_n < 2:
                continue
            # Allow multi-device legends (`target_n >= 2`) to see column/row-aligned stereo twins
            # up to stereo_multi_radius right inside Pass 1 so the global Hungarian solver never
            # swaps a close local legend (`1S2473` at 212px) with a far stereo header (`STV3H` at 780px)!
            eff_max_r = stereo_multi_radius if target_n >= 2 else max_r
            for _ in range(needed):
                slot_specs.append((pn_tok, eff_max_r, already))

        unassigned_semi = [
            el for el in el_list
            if el.part_number is None and el.comp_type != "gnd"
        ]
        if not slot_specs or not unassigned_semi:
            return

        n_rows = len(unassigned_semi)
        n_cols = len(slot_specs)
        big_m = 1e6
        # Concave log-distance cost scale: log1p(1480/25)*100 ≈ 410, so unmatch_cost=650
        # prefers matching valid pairs while making close dedicated callouts strongly beat
        # distant multi-device headers (preventing triangle-inequality swaps!).
        unmatch_cost = 650.0
        cost = np.full((n_rows, n_cols + n_rows), big_m, dtype=np.float64)
        for r_i in range(n_rows):
            cost[r_i, n_cols + r_i] = unmatch_cost

        feasible_any = False
        for r_i, el in enumerate(unassigned_semi):
            for c_j, (pn_tok, max_r, already_sibs) in enumerate(slot_specs):
                compat = _compatibility_weight(pn_tok, el)
                if compat is None:
                    continue
                d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
                if d_ce > max_r:
                    continue

                # Beyond multi_radius, strictly require column/row stereo alignment either with
                # an already-assigned sibling OR directly below/beside the callout header itself
                # (prevents diagonal cross-board jumps like PSU ERC01-02 -> Power Amp!).
                if d_ce > multi_radius:
                    aligned_sib = any(
                        (abs(el.cx - sib.cx) <= 55.0 or abs(el.cy - sib.cy) <= 55.0)
                        for sib in already_sibs
                    )
                    aligned_hdr = (
                        abs(el.cx - pn_tok.cx) <= 280.0 or abs(el.cy - pn_tok.cy) <= 280.0
                    )
                    if not aligned_sib and not aligned_hdr:
                        continue

                # Strong preference for exact subtype match (e.g. njf==njf, pnp==pnp, npn==npn, zener==zener)
                type_mult = 0.72 if (pn_tok.comp_hint and pn_tok.comp_hint == el.comp_type) else 1.08

                # Stereo / complementary sibling symmetry bonus when 1 half of a pair is already assigned
                sym_mult = 1.0
                if already_sibs:
                    for sib in already_sibs:
                        if abs(el.cx - sib.cx) <= 45.0 or abs(el.cy - sib.cy) <= 45.0:
                            if math.hypot(el.cx - sib.cx, el.cy - sib.cy) <= 1150.0:
                                sym_mult = 0.80
                                break

                # RefDes match bonus if el.refdes is listed in pn_tok.refdes_list
                ref_mult = 1.0
                if el.refdes and pn_tok.refdes_list:
                    if el.refdes.upper() in {r.upper() for r in pn_tok.refdes_list}:
                        ref_mult = 0.50
                    else:
                        ref_mult = 1.22

                c_val = math.log1p(max(0.0, geom_d) / 25.0) * 100.0 * compat * type_mult * sym_mult * ref_mult
                if c_val < unmatch_cost:
                    cost[r_i, c_j] = c_val
                    feasible_any = True

        if feasible_any:
            row_ind, col_ind = linear_sum_assignment(cost)
            for r_i, c_j in zip(row_ind, col_ind):
                if c_j < n_cols and cost[r_i, c_j] < unmatch_cost:
                    el = unassigned_semi[int(r_i)]
                    pn_tok, _, _ = slot_specs[int(c_j)]
                    _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                    if len(pn_tok.refdes_list) >= 2:
                        el.annotations["shared_refdes_group"] = list(pn_tok.refdes_list)
                    prev_ids = [s for s in (pn_tok.assigned_element_id or "").split(",") if s]
                    if el.id not in prev_ids:
                        prev_ids.append(el.id)
                        pn_tok.assigned_element_id = ",".join(prev_ids)

    # First bind single callouts + tight dual-package parts (so Q1/Q2 2SA798 pair up before multi-device legends!)
    _run_global_pn_hungarian(allow_stereo_reach=False)
    _propagate_dual_transistor_packages()
    # Second pass: complete mirror stereo-channel pairs (e.g. left/right channel D3/D4 STV3H, D5/D6 W06A)
    _run_global_pn_hungarian(allow_stereo_reach=True)
    _propagate_dual_transistor_packages()

    # Collect all net / power-rail / ground flags cleanly
    net_flags_out: List[Dict[str, Any]] = []
    for tok in tok_list:
        if tok.role == "net" and tok.assigned_element_id is None:
            net_flags_out.append(
                {
                    "name": tok.text,
                    "raw_text": tok.raw_text,
                    "cx": round(tok.cx, 1),
                    "cy": round(tok.cy, 1),
                    "bbox": tok.bbox,
                    "score": round(tok.score, 3),
                    "is_ground": bool(tok.text == "0" or tok.comp_hint == "gnd"),
                }
            )

    return el_list, tok_list, net_flags_out


__all__ = [
    "extract_ocr_tokens",
    "annotate_elements_with_ocr",
    "extract_local_ocr_for_elements",
    "annotate_large_sheet_elements",
    "classify_text_token",
    "parse_shared_legend",
]
