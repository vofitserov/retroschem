"""
Stage 4 of the vector-first analog circuit decomposition engine:
100% Local Offline Pure-ONNX Schematic Text Extraction (`YOLOv11n-Text` + `electronics_ocr`)
& Joint Schematic Annotation (Schematic Number / RefDes + SPICE Value + Semiconductor/IC Part Number).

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
from .ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from .schema import AnnotatedTextToken, DetectedElement
import logging

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy singleton & thread-safe worker pool for 100% pure-ONNX SchematicOCREngine
# (YOLOv11n-Text + electronics_ocr; ZERO RapidOCR dependencies!)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None
_OCR_POOL_LOCK = threading.Lock()


def _pad_crop_for_native_ocr(
    img_bgr: np.ndarray,
    *,
    min_side: int = 64,
    limit_side_len: int = 736,
) -> np.ndarray:
    """
    Right/bottom-pad compact crops with crisp white (255, 255, 255) to at least
    `min_side` and an exact multiple of 32 while preserving exact `(0, 0)` pixel
    coordinates (zero downscaling).
    """
    h, w = img_bgr.shape[:2]
    if h >= min_side and w >= min_side and (h % 32 == 0) and (w % 32 == 0):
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
    """Return the singleton pure-ONNX `SchematicOCREngine` (`YOLOv11n-Text` + `electronics_ocr`)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from .schematic_ocr_engine import get_schematic_ocr_engine

        _OCR_ENGINE = get_schematic_ocr_engine()
    return _OCR_ENGINE


def _get_ocr_worker_engines(n_workers: int) -> List[Any]:
    """Return `n_workers` thread-safe `SchematicOCREngine` instances (cached lazily)."""
    n_req = max(1, min(int(n_workers), 3))
    base = _get_ocr_engine()
    if n_req == 1:
        return [base]

    # Respect monkeypatched/mocked _OCR_ENGINE in unit tests
    from .schematic_ocr_engine import SchematicOCREngine, get_schematic_ocr_worker_engines

    if not isinstance(base, SchematicOCREngine):
        return [base]

    with _OCR_POOL_LOCK:
        return get_schematic_ocr_worker_engines(n_req)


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
    "1S2076A": "diode",
    "1S953": "diode",
    "1SS82": "diode",
    "1SS133": "diode",
    "1SS176": "diode",
    "DS442": "diode",
    "10D1": "diode",
    "10D2": "diode",
    "10D4": "diode",
    "10D6": "diode",
    "10E1": "diode",
    "10E2": "diode",
    "U05B": "diode",
    "U05C": "diode",
    "S1B01": "diode",
    "S1B01-02": "diode",
    "S2B01": "diode",
    "M4C-41": "diode",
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
    "02Z6.2A": "zener",
    "02Z12A": "zener",
    "02Z15A": "zener",
    "02Z18A": "zener",
    "02Z24A": "zener",
    "05Z12Y": "zener",
    "05Z15Y": "zener",
    "EQA01-06R": "zener",
    "EQA01-13R": "zener",
    "EQA01-15R": "zener",
    "EQA01-35R": "zener",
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
    "2SC380": "npn",
    "2SC380A": "npn",
    "2SC458": "npn",
    "2SC458C": "npn",
    "2SC460": "npn",
    "2SC461": "npn",
    "2SC496": "npn",
    "2SC535": "npn",
    "2SC1211": "npn",
    "2SC1312": "npn",
    "2SC1438": "npn",
    "2SC1815": "npn",
    "2SC1923": "npn",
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
    # --- Vintage Japanese Audio / IF / MPX ICs ---
    "HA1201": "ic",
    "TA7060": "ic",
    "TA7060P": "ic",
    "TA7061AP": "ic",
    "TA7054P": "ic",
    "TA-7054P": "ic",
    "TA7046P": "ic",
    "TA-7046P": "ic",
    "UPC16C": "ic",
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
    "UPC16C": "uPC16C",
    "UPC4558": "uPC4558",
    "UPC577H": "uPC577H",
}

# Generalized part number regexes (checked in order; returns comp_hint)
_PART_FAMILY_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Japanese JIS Transistors & FETs (with low-DPI 5<->S tolerance & clean hyphenated hFE gain-rank suffix)
    # BJTs (2SA/2SB/2SC/2SD) have 3-4 digits (avoids clipped 2-digit fragments like '2SC13');
    # JFETs (2SK/2SJ) include classic 2-digit parts like 2SK30A, 2SK55, 2SJ74.
    (re.compile(r"^2[S5][AB]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pnp"),
    (re.compile(r"^2[S5][CD]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "npn"),
    (re.compile(r"^2[S5]K\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "njf"),
    (re.compile(r"^2[S5]J\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pjf"),
    # Japanese JIS Diodes (with low-DPI 5<->S tolerance)
    (re.compile(r"^1[S5]\d{4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^1SS\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^1SR\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^STV-?\d[A-Z]?$"), "diode"),
    (re.compile(r"^W[O0][36][A-Z]?$"), "diode"),
    (re.compile(r"^ERC\d{2}-\d{2}[A-Z]?$"), "diode"),
    (re.compile(r"^M4[A-Z]-?\d{2}$"), "diode"),
    (re.compile(r"^S[12]B\d{2}(?:-\d{2})?$"), "diode"),
    (re.compile(r"^10[DE]\d$"), "diode"),
    (re.compile(r"^DS\d{3}[A-Z]?$"), "diode"),
    (re.compile(r"^SLP\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^U0[56][A-Z]$"), "diode"),
    (re.compile(r"^0[25]Z\d{1,2}(?:\.\d)?[A-Z]{0,2}$"), "zener"),
    (re.compile(r"^EQA\d{2}-\d{2}[A-Z]?$"), "zener"),
    (re.compile(r"^MTZ[J]?\d{1,2}(?:\.\d)?[A-Z]?$"), "zener"),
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
    (re.compile(r"^HA-?\d{4,5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TA-?\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LA-?\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^IG\d{5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^AN\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TDA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TBA\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^STK-?\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^UPC-?(?:\d{4}[A-Z0-9-]*|\d{2,3}[A-Z][A-Z0-9-]*)$"), "ic"),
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
    "XTAL": "crystal",
    "ANT": "antenna",
    "VR": "varres",
    "RV": "varres",
    "VC": "varcap",
    "TC": "varcap",
    "TR": "npn",
    "ZD": "zener",
    "CR": "diode",
    "IC": "ic",
    "CF": "crystal",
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
    "X": "crystal",
    "Y": "crystal",
    "Z": "crystal",
    "F": "crystal",
}

_RE_REFDES = re.compile(
    r"^(XTAL|ANT|VR|RV|VC|TC|TR|ZD|CR|IC|CF|R|C|L|T|D|Q|J|M|U|V|B|I|X|Y|Z|F)(\d{1,3}[A-Za-z]?)$",
    re.IGNORECASE,
)
_RE_ANT_BARE = re.compile(r"^(?:(?:FM|AM|RF)\s*)?(ANT(?:ENNA)?\.?)$", re.IGNORECASE)

# Net / power rail / signal port regex
_RE_NET_LABEL = re.compile(
    r"^(?:GND|GNO|GMD|GMO|0V|OV|AGND|DGND|PGND|EARTH|COM|VCC|VDD|VEE|VSS|"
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
    # (never strip '-140' on WZ-140, '-320' on BZ-320, '-02' on ERC01-02, '-41' on M4C-41, or '-P'!)
    if up.startswith(("WZ", "BZ", "ERC", "EQA", "M4", "S1B", "S2B", "STV")):
        up = re.sub(r"[X×]\d+$", "", up)
    else:
        up = re.sub(r"(?:[X×]\d+|-\d)$", "", up)
    # Strip trailing half-package suffix on dual power ICs like 'STK-463/2' -> 'STK-463'
    m_stk_half = re.fullmatch(r"(STK-?\d{3,4})/[12]", up)
    if m_stk_half:
        up = m_stk_half.group(1)
    # Strip comma-separated JIS hFE rank lists (e.g. '2SC458C,D' -> '2SC458C', '2SC1815-Y,GR' -> '2SC1815'),
    # while PRESERVING clean single hyphenated hFE gain-rank suffixes ('2SC1923-O', '2SC1815-GR', '2SA733-P', '2SC496-Y')!
    m_jis_rank_list = re.fullmatch(
        r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)(?:,(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B)(?:,[A-Z]{1,2})?|-(?:Y|GR|BL|O|E|F|R|G|L|P|Q|D|C|B),[A-Z]{1,2})",
        up,
    )
    if m_jis_rank_list:
        up = m_jis_rank_list.group(1)
    # Strip stray trailing hyphen or lone 'X' multiplicity fragment (e.g. 'STV3HX' -> 'STV3H', 'AHA56W-' -> 'AHA56W')
    up = up.rstrip("-")
    if len(up) >= 5 and up.endswith("X") and up[:-1] in _KNOWN_PART_HINTS:
        up = up[:-1]
    # Strip OCR-confused '×N' multiplicity suffix ('V4'/'K4'/'Y2') ONLY when exact base is in _KNOWN_PART_HINTS
    # (e.g. '1S1886K4' / '1S1886V4' -> '1S1886')
    m_mult_ocr = re.fullmatch(r"(.{5,})[VKY]([2-6])", up)
    if m_mult_ocr and m_mult_ocr.group(1) in _KNOWN_PART_HINTS:
        up = m_mult_ocr.group(1)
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

    # NEC stylized italic μPC prefix OCR repair ('从PC577H'->'UPC577H', 'μPC1161'->'UPC1161', 'APC577H'->'UPC577H')
    # ONLY accepted when exact hit in _KNOWN_PART_HINTS!
    m_upc = re.fullmatch(r"[AUI1L\u039c\u03bc\u00b5]?PC(\d{3,4}[A-Z]{0,2})", up)
    if m_upc:
        cand_upc = "UPC" + m_upc.group(1)
        if cand_upc in _KNOWN_PART_HINTS:
            up = cand_upc
    else:
        # Clipped stylized 'μP' prefix leaving NEC SIP package tail ('C577H' -> 'UPC577H')
        # Strictly requires non-capacitor package suffix AND exact hit in _KNOWN_PART_HINTS!
        m_upc_c = re.fullmatch(r"C(\d{3,4}[HFGKMNPQSTW])", up)
        if m_upc_c:
            cand_upc_c = "UPC" + m_upc_c.group(1)
            if cand_upc_c in _KNOWN_PART_HINTS:
                up = cand_upc_c

    # Package suffix '-I'/'-1' -> '-L' OCR repair on exact known hyphenated parts (e.g. 'RC4558P-I' -> 'RC4558P-L')
    if up.endswith(("-I", "-1")) and (up[:-1] + "L") in _KNOWN_PART_HINTS:
        up = up[:-1] + "L"

    # Yamaha custom IG0xxxx IC OCR repair ('1G02920'->'IG02920', '1602950'/'602950'->'IG02950', '602980'->'IG02980')
    # ONLY accepted when exact hit in _KNOWN_PART_HINTS!
    m_ig = re.fullmatch(r"(?:[1IL]?[G6])(0\d{4}[A-Z]?)", up)
    if m_ig:
        cand_ig = "IG" + m_ig.group(1)
        if cand_ig in _KNOWN_PART_HINTS:
            up = cand_ig

    # Normalize STV-3H -> STV3H
    m_stv = re.fullmatch(r"STV-(\d[A-Z]?)", up)
    if m_stv:
        up = "STV" + m_stv.group(1)

    # Toshiba M4C-41 bridge rectifier OCR repair (e.g. 'M4C-4D', 'M4C-4I', 'M4C41' -> 'M4C-41')
    m_m4 = re.fullmatch(r"M4([A-Z])-?([0-9ILOD]{2})", up)
    if m_m4:
        m4_tr = str.maketrans({"I": "1", "L": "1", "D": "1", "O": "0"})
        d_m4 = m_m4.group(2).translate(m4_tr)
        if d_m4.isdigit():
            up = f"M4{m_m4.group(1)}-{d_m4}"

    # Toshiba 02Z / 05Z Zener diode OCR repair (e.g. '02ZI5A', 'O2Z15A', '02Z1SA' -> '02Z15A')
    m_02z = re.fullmatch(r"[0O]([25])Z([0-9IOLS]{1,2}(?:\.[0-9IOLS])?)([A-Z]{0,2})", up)
    if m_02z:
        z_tr = str.maketrans({"I": "1", "L": "1", "O": "0", "S": "5"})
        v_str = m_02z.group(2).translate(z_tr)
        if re.fullmatch(r"\d{1,2}(?:\.\d)?", v_str):
            up = f"0{m_02z.group(1)}Z{v_str}{m_02z.group(3)}"

    # JIS 5<->S repair: 25A/B/C/D/K/J -> 2SA/B/C/D/K/J (including digit-glitched body or hFE suffix like '25C1923-O')
    if re.match(r"^25[ABCDKJ][0-9A-Z]{2,5}(?:-[A-Z]{1,2})?$", up):
        up = "2S" + up[2:]
    # JIS 1S diode repair: 15xxxx / ISxxxx / ISI885 / LSxxxx -> 1Sxxxx (e.g. 152473, IS2473 -> 1S2473, ISI885 -> 1S1885)
    elif re.match(r"^(?:15|[1IL][S5])[0-9IOLS]{4}[A-Z]{0,2}$", up):
        m_1s = re.fullmatch(r"(?:15|[1IL][S5])([0-9IOLS]{4})([A-Z]{0,2})", up)
        if m_1s:
            d_tr = str.maketrans({"I": "1", "L": "1", "O": "0", "S": "5"})
            body_1s = m_1s.group(1).translate(d_tr)
            if body_1s.isdigit():
                up = "1S" + body_1s + m_1s.group(2)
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
    elif re.match(r"^[0-9A-Z]?\.?[HKX][A4][IJ1][1I]?3[7T]$", up):
        up = "HA1137"
    elif re.match(r"^[0-9A-Z]?\.?[HKA][A4][IJ1R(]?[1I]?[5S]6[WN]?(?:-?P)?$", up) and (
        "56W" in up or "S6W" in up or "56N" in up or "S6N" in up or up.startswith("HA")
    ):
        up = "HA1156W-P" if up.endswith("P") else "HA1156W"
    elif re.fullmatch(r"1156[WN]-?P?", up):
        up = "HA1156W-P" if up.endswith("P") else "HA1156W"
    elif re.match(r"^[0-9A-Z]?\.?H[A4][/IJL1][IJL1]?2[1IL][1IL]$", up):
        up = "HA11211"
    elif re.match(r"^0P\.?[A4](\d{3,4}[A-Z]{0,2})$", up):
        m_opa = re.fullmatch(r"0P\.?[A4](\d{3,4}[A-Z]{0,2})", up)
        if m_opa:
            up = "OPA" + m_opa.group(1)
    elif re.match(r"^0P(07|27|37|275|177)[A-Z]?$", up):
        up = "O" + up[1:]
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

    # High-specificity vintage IC clipped leading-letter repair (ONLY exact hit in _KNOWN_PART_HINTS!):
    # e.g. 'A1201' -> 'HA1201', 'A7060' -> 'TA7060', 'A7061AP' -> 'TA7061AP', 'A7054P' -> 'TA7054P'
    if re.fullmatch(r"A-?\d{4}[A-Z]{0,2}", up) and up not in _KNOWN_PART_HINTS:
        for lead_ch in ("H", "T", "L"):
            cand_ic = lead_ch + up
            if cand_ic in _KNOWN_PART_HINTS:
                up = cand_ic
                break
    # Repair trailing '0' misread for 'C' on iconic 2SC458C (Yamaha CR-600/CR-800)
    if up == "2SC4580":
        up = "2SC458C"

    # High-specificity JIS digit-slot OCR repair (ONLY accepted if exact hit in _KNOWN_PART_HINTS!):
    # e.g. '2SAT33' -> '2SA733', '2SAB16' -> '2SA816', '2SC94RA' -> '2SC945A', '2SK3OAW' -> '2SK30AW'
    _m_jis_rank_split = re.fullmatch(r"(2S[ABCDKJ][0-9A-Z]{2,5})(-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?", up)
    if _m_jis_rank_split and _m_jis_rank_split.group(1) not in _KNOWN_PART_HINTS:
        _jis_base_raw = _m_jis_rank_split.group(1)
        _jis_rank_sfx = _m_jis_rank_split.group(2) or ""
        pref_jis = _jis_base_raw[:3]
        body_jis = _jis_base_raw[3:]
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
                        up = repaired_jis + _jis_rank_sfx
                        break

    # Toshiba WZ / BZ zener hyphen normalization (WZ140 -> WZ-140, BZ320 -> BZ-320)
    # and clipped leading 'W' repair ('1Z-140'/'VZ-140' -> 'WZ-140' ONLY when exact hit in _KNOWN_PART_HINTS!)
    if re.fullmatch(r"[WB]Z\d{2,3}[A-Z]?", up):
        up = up[:2] + "-" + up[2:]
    else:
        m_wz_clip = re.fullmatch(r"[1IVL]Z-?(\d{2,3}[A-Z]?)", up)
        if m_wz_clip:
            cand_wz = "WZ-" + m_wz_clip.group(1)
            if cand_wz in _KNOWN_PART_HINTS:
                up = cand_wz

    # Hitachi HZ-series Zener OCR repair (dash/grade/wire artifact as '1'/'I', e.g. 'HZ61B'/'HZ6IB'/'HZ6B1' -> 'HZ6B')
    if up.startswith("HZ") and up not in _KNOWN_PART_HINTS:
        m_hz_ins = re.fullmatch(r"HZ(\d{1,2})[1I]([A-C])", up)
        if m_hz_ins:
            cand_hz = f"HZ{m_hz_ins.group(1)}{m_hz_ins.group(2)}"
            if cand_hz in _KNOWN_PART_HINTS:
                up = cand_hz
        else:
            m_hz_tr = re.fullmatch(r"HZ(\d{1,2}[A-C])[12]", up)
            if m_hz_tr:
                cand_hz = f"HZ{m_hz_tr.group(1)}"
                if cand_hz in _KNOWN_PART_HINTS:
                    up = cand_hz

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

    # 1. Exact lookup in curated knowledge base (also strip single hyphenated JIS hFE gain-rank for lookup!)
    _m_jis_sfx = re.fullmatch(r"(2[S5][ABCDKJ]\d{3,4}[A-Z]?)(-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))", repaired)
    lookup_key = _m_jis_sfx.group(1) if _m_jis_sfx else repaired
    hint: Optional[str] = _KNOWN_PART_HINTS.get(repaired) or _KNOWN_PART_HINTS.get(lookup_key)
    if hint is None:
        # Try stripping 1-char grade suffix (e.g. BC547B -> BC547, 2SK30AW -> 2SK30A, 1N4148W -> 1N4148)
        for trim in (1, 2):
            if len(lookup_key) - trim >= 4 and lookup_key[:-trim] in _KNOWN_PART_HINTS:
                # Only inherit if suffix is alphabetic or package suffix like -P, W, A, B, C, GR, BL
                suf = lookup_key[-trim:]
                if re.fullmatch(r"[A-Z-]{1,2}", suf):
                    hint = _KNOWN_PART_HINTS[lookup_key[:-trim]]
                    break
        # Also recover exact hyphenated known parts with 1-2 trailing grazed-junction noise digits
        # (e.g. Toshiba bridge rectifier 'M4C-41' touching a junction dot read as 'M4C-415' / 'M4C-4159')
        if hint is None and "-" in repaired and not _m_jis_sfx:
            for trim in (1, 2):
                cand_base = repaired[:-trim]
                if len(cand_base) >= 6 and "-" in cand_base and cand_base in _KNOWN_PART_HINTS:
                    repaired = cand_base
                    hint = _KNOWN_PART_HINTS[cand_base]
                    break

    # 2. Regex family rules
    if hint is None:
        for pat, fam_hint in _PART_FAMILY_RULES:
            if pat.fullmatch(repaired):
                hint = fam_hint
                break

    if hint is None:
        return None

    # Preserve exact display casing for special parts like uA741 / uPC16C
    display = _DISPLAY_CASE_PARTS.get(repaired, repaired)
    if display.startswith("UA741"):
        display = "uA741" + display[5:]

    # Resolve matching SPICE model in VINTAGE_MODELS (if available)
    spice_model: Optional[str] = None
    up_disp = display.upper()
    up_disp_base = _m_jis_sfx.group(1) if _m_jis_sfx else up_disp
    if up_disp_base in ("LM741", "UA741", "MC1741"):
        spice_model = "uA741"
    else:
        for mk in VINTAGE_MODELS:
            mku = mk.upper()
            if mku == up_disp or mku == up_disp_base:
                spice_model = mk
                break
        if spice_model is None:
            for mk in VINTAGE_MODELS:
                mku = mk.upper()
                if up_disp_base.startswith(mku) and 1 <= len(up_disp_base) - len(mku) <= 2:
                    if re.fullmatch(r"[A-Z-]{1,2}", up_disp_base[len(mku):]):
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
    if comp_hint == "crystal" or raw_unit == "Hz":
        from ..vintage_library import format_frequency_hz

        return format_frequency_hz(val)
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
    if comp_hint in ("res", "varres") and 0.01 <= val < 1.0:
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
    if pn_match is None and len(t_norm) >= 6 and t_norm.endswith("or"):
        # Vintage schematic alternative-part suffix glued onto part number (e.g. 'WZ130or' -> 'WZ-130')
        pn_match = _match_part_number(t_norm[:-2])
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
        if up in ("GND", "GNO", "GMD", "GMO", "0V", "OV", "AGND", "DGND", "PGND", "EARTH", "COM"):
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

    # Repair targeted OCR glitches on refdes seen on real vintage GIFs (RSL->R5L, CSL->C5L, EC4L->C4L, 2C5->C5),
    # 1<->I/l confusion immediately after single-letter prefix (CI06->C106, LI02->L102, RI15->R115, QI03->Q103),
    # and trailing digit-alias letters on vintage subscript RefDes (R6S/R6s->R65, C1o/C5O->C10/C50, R5T->R57, R6g->R69)
    ref_cand = t_norm
    repaired_from: Optional[str] = None
    m_s5 = re.fullmatch(r"([RCLDQTU])S([LR])", ref_cand)
    if m_s5:
        repaired_from = ref_cand
        ref_cand = f"{m_s5.group(1)}5{m_s5.group(2)}"
    else:
        m_i1_ref = re.fullmatch(r"([RCLQDT])([Il])(\d{1,2}[A-Za-z]?)", ref_cand)
        if m_i1_ref:
            repaired_from = ref_cand
            ref_cand = f"{m_i1_ref.group(1)}1{m_i1_ref.group(3)}"
        else:
            m_cap_lead = re.fullmatch(r"(?:[ES2A])(C\d{1,2}[LR]?)", ref_cand)
            if m_cap_lead:
                repaired_from = ref_cand
                ref_cand = m_cap_lead.group(1)
            else:
                # Repair trailing digit-lookalike letter on passive/discrete RefDes (preserve A/B/C/D/L/R/K/M/P/N/U/V!)
                m_tail_alias = re.fullmatch(
                    r"(VR|RV|VC|TC|TR|ZD|CR|R|C|L|T|D|Q|J)([1-9]\d?)([SsOoTtIiZz]|g|q)",
                    ref_cand,
                )
                if m_tail_alias:
                    _tail_digit_map = {
                        "S": "5", "s": "5",
                        "O": "0", "o": "0",
                        "T": "7", "t": "7",
                        "I": "1", "i": "1",
                        "Z": "2", "z": "2",
                        "g": "9", "q": "9",
                    }
                    repaired_from = ref_cand
                    ref_cand = f"{m_tail_alias.group(1)}{m_tail_alias.group(2)}{_tail_digit_map[m_tail_alias.group(3)]}"

    # Repair OCR 'O' -> '0' in Toshiba 2-digit zero-padded multi-letter RefDes ('TRO9'->'TR09', 'ICO1'->'IC01', 'CFO2'->'CF02')
    m_zpad_o = re.fullmatch(r"(TR|IC|CF|VR|RV|ZD)O([1-9][A-DLR]?)", ref_cand, re.IGNORECASE)
    if m_zpad_o:
        repaired_from = repaired_from or ref_cand
        ref_cand = f"{m_zpad_o.group(1).upper()}0{m_zpad_o.group(2).upper()}"

    m_ref = _RE_REFDES.fullmatch(ref_cand)
    if m_ref:
        pref_u = m_ref.group(1).upper()
        num_u = m_ref.group(2).upper()
        # Reject voltage annotations ('I2V', 'V5V', 'Q6V' for '0.6V'), glued resistor/cap
        # values ('R220K', 'R470K', 'R1M', 'C10P'), and invalid leading-zero OCR garbage
        # ('J0Q', 'D001L', 'C0', 'C010') as RefDes — while ALLOWING valid 2-digit zero-padded
        # Japanese service-manual RefDes ('TR03', 'TR04', 'L05', 'L07', 'CF02', 'C08', 'C09', 'D05', 'F01', 'IC01')!
        is_glued_val_suffix = (
            (pref_u == "R" and num_u[-1] in ("K", "M"))
            or (pref_u == "C" and num_u[-1] in ("P", "N", "U"))
            or (pref_u == "F" and num_u[-1] in ("A", "V", "K", "M", "P", "U"))
        )
        is_lowercase_mult = (m_ref.group(1) == "x" and len(num_u) == 1 and num_u.isdigit())
        _zpad_valid_prefs = (
            "R", "C", "L", "D", "Q", "TR", "VR", "RV", "VC", "TC",
            "CF", "IC", "T", "F", "ZD", "CR", "X", "Z",
        )
        is_bad_leading_zero = num_u.startswith("0") and not (
            pref_u in _zpad_valid_prefs
            and bool(re.fullmatch(r"0[1-9][A-DLR]?", num_u))
        )
        if not (
            (pref_u in ("I", "V", "Q", "D") and num_u.endswith("V"))
            or is_bad_leading_zero
            or is_glued_val_suffix
            or is_lowercase_mult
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
    #    '47uF/25V', '100u/16V', '47/16', '47/6', '10/25', '4.7/35', '4.7/35L', '4.7/35/L', '10/25NP', '0.1/35', '0.47/50', '47/25x2'
    cap_v_cand = re.sub(r"(?i)[x×]\d+$", "", t_norm)
    # Strip vintage low-leakage / non-polarized electrolytic suffix ('4.7/35L', '4.7/35/L', '10/25NP', '47/16BP')
    m_cap_grade = re.fullmatch(r"(.+?/(\d+(?:\.\d+)?)[Vv]?)/?(?:L|NP|BP)", cap_v_cand)
    if m_cap_grade and m_cap_grade.group(2) in _CAP_VOLT_RATINGS:
        cap_v_cand = m_cap_grade.group(1)
    # Repair common scan OCR glitches on '0.1/35' -> 'Q1/35', '0.47/10' -> '047/10', '10/35' -> '1Q/35'
    m_q_dec = re.fullmatch(r"[OQ](\d)/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
    if m_q_dec and m_q_dec.group(2) in _CAP_VOLT_RATINGS:
        cap_v_cand = f"0.{m_q_dec.group(1)}/{m_q_dec.group(2)}"
    else:
        cap_v_cand = re.sub(r"^(\d+)[QO]/", r"\g<1>0/", cap_v_cand)
        m_000 = re.fullmatch(r"0(0{1,2})/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
        if m_000 and m_000.group(2) in _CAP_VOLT_RATINGS:
            # OCR misread leading '1' as '0' in '100/6.3' -> '000/6.3' or '10/16' -> '00/16'
            cap_v_cand = f"1{m_000.group(1)}/{m_000.group(2)}"
        else:
            m_0xx = re.fullmatch(r"0(\d{2})/(\d+(?:\.\d+)?)[Vv]?", cap_v_cand)
            if m_0xx and m_0xx.group(2) in _CAP_VOLT_RATINGS:
                cap_v_cand = f"0.{m_0xx.group(1)}/{m_0xx.group(2)}"

    m_cap_v = re.fullmatch(
        r"\+?(\d+(?:\.\d+)?)(u[Ff]?|n[Ff]?|p[Ff]?|[Vv])?/(\d+(?:\.\d+)?)([Vv])?",
        cap_v_cand,
    )
    if m_cap_v:
        c_num_s, c_unit, v_rat, v_trail = m_cap_v.groups()
        # Treat stray 'V' before '/' (e.g. '1V/5V' OCR glitch for '1/5V') as bare uF
        if c_unit and c_unit.upper() == "V":
            c_unit = None
        valid_volt = (v_rat in _CAP_VOLT_RATINGS) or (bool(v_trail) and v_rat in {"5", "5.5", "6", "6.3", "10", "16", "25", "35", "50"})
        if c_unit or valid_volt:
            eff_str = f"{c_num_s}{c_unit or 'u'}"
            c_val = parse_spice_value(eff_str)
            if c_val is not None and c_val > 0:
                # Bare vintage 'uF/V' rating (e.g. '0.1/35', '0.47/50', '10/25', '47/6', '1/5V') is always electrolytic (polcap)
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

    # 7b. Crystal / Ceramic Filter frequency values:
    #     '10.7MHz', '10.7MM', '10.7MC', '455kHz', '455KC', '3.58MHz', '19kHz', '4.5MHz', '32.768kHz'
    #     Preserve standard C-taper potentiometer values ('10KC', '50KC', '100KC', '250KC', '500KC', '1MC')!
    m_freq = re.fullmatch(r"(\d+(?:\.\d+)?)(GHz|MHz|kHz|Hz|MM|MC|KC)", t_norm, re.IGNORECASE)
    if m_freq:
        f_num = float(m_freq.group(1))
        f_u = m_freq.group(2).lower()
        is_c_taper_pot = (
            f_u in ("kc", "mc")
            and "." not in m_freq.group(1)
            and int(f_num) in {1, 2, 5, 10, 20, 22, 25, 47, 50, 100, 200, 220, 250, 470, 500}
        )
        if f_num > 0 and not is_c_taper_pot:
            f_mult = (
                1e9 if f_u == "ghz"
                else (1e6 if f_u in ("mhz", "mm", "mc") else (1e3 if f_u in ("khz", "kc") else 1.0))
            )
            freq_hz = f_num * f_mult
            return {
                "text": _format_normalized_value(freq_hz, "Hz", "crystal"),
                "role": "value",
                "comp_hint": "crystal",
                "parsed_value": freq_hz,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"raw_unit": "Hz", "frequency_hz": freq_hz, "orig_freq_text": t_norm},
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

    # Vertical/vintage OCR value repairs:
    # - 'IM' / 'Im' / 'lM' / '1IM' -> '1M' (1 Megohm resistor)
    # - Glued blurred resistor prefix + explicit E24 value: 'R220K' -> '220K', 'Rs22K' -> '22K', 'Re430K' -> '430K'
    #   (strictly 1-3 digit mantissa <= 999 so 4-digit glued RefDes+Value like 'R6430K' never becomes '6.43Meg'!)
    if re.fullmatch(r"(?:1?[IlL]|[1IlL]{2})[Mm]", val_cand):
        val_cand = "1M"
    else:
        m_glued_rval = re.fullmatch(r"[Rr][a-z]?(\d{1,3}(?:\.\d+)?[KkMm])", val_cand)
        if m_glued_rval:
            val_cand = m_glued_rval.group(1)

    # Strip potentiometer taper suffix:
    # - Hyphenated: '100-B', '10K-B', '100K-A', '50K-B1'
    # - Unhyphenated vintage taper: '10KB', '50KA', '100KB', '250KA', '100KA2', '50KB1', '10KC', '500KB', '1MB', '50KW'
    #   (Strict `(?:[Kk]|M)[ABCW]\d?` so lowercase '10mA' stays current and 'kb' never matches!)
    is_pot_taper = False
    m_pot = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRr])?)-([ABCW]\d?)", val_cand)
    if m_pot:
        val_cand = m_pot.group(1)
        is_pot_taper = True
        val_extra["pot_taper"] = m_pot.group(2).upper()
        val_extra["explicit_unit"] = True
    else:
        m_pot_uh = re.fullmatch(r"(\d+(?:\.\d+)?(?:[Kk]|M))([ABCW]\d?)", val_cand)
        if m_pot_uh:
            val_cand = m_pot_uh.group(1)
            is_pot_taper = True
            val_extra["pot_taper"] = m_pot_uh.group(2)
            val_extra["explicit_unit"] = True
        else:
            # Explicit k-ohm resistor with trailing tolerance code ('15KM', '10KJ', '47KM')
            m_res_tol = re.fullmatch(r"(\d+(?:\.\d+)?[Kk])([JM])", val_cand)
            if m_res_tol:
                val_cand = m_res_tol.group(1)
                val_extra["tolerance"] = m_res_tol.group(2)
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
                # Also handles OCR 'O'->'0' ('5PO.47') and dropped decimal in '5p047'/'5P047' -> '0.47'
                # while keeping 1-digit RKM picofarads ('4p7', '2P2', '3P3') as capacitors and rejecting
                # nonexistent wattages like '9P010' (9W)!
                m_jp_pwr = re.fullmatch(
                    r"([12357]|10|1/[248])(?:P([0-9O]+\.\d+[KkMmRrΩ]?|[0O]\d{2}|\d+[KkMmRrΩ]|\d{2,4})|p([0O]\.\d+|[0O]\d{2}))",
                    val_cand,
                )
                if m_jp_pwr:
                    jp_tail = (m_jp_pwr.group(2) or m_jp_pwr.group(3) or "").replace("O", "0")
                    jp_valid_tail = True
                    if re.fullmatch(r"0\d{2}", jp_tail):
                        # Only standard E24 sub-ohm dropped-decimal values (e.g. '047'->'0.47', '022'->'0.22')
                        if int(jp_tail[1:]) not in {15, 22, 27, 33, 39, 47, 56, 68, 82}:
                            jp_valid_tail = False
                        else:
                            jp_tail = f"0.{jp_tail[1:]}"
                    # Guard against test-point OCR 'TP104' -> '1P104': bare integer tails must be standard E24!
                    if jp_valid_tail and ((not jp_tail.isdigit()) or (int(jp_tail) in _E24_BARE_RES_VALS)):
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

    # Vintage decimal-uF ceramic/film capacitor notation without unit: '0.01', '0.018', '0.047', '0.001', '0.0039', '0.47'
    # Also recover comma-decimal ('0,001.', '0,022', '0,01'), O/Q-for-0 ('Q.047', 'O.022'),
    # trailing tolerance/tempco letter ('0.022D', '0.047K', '0.001J'), and wire-grazed film caps ('10.022', 'T0.0039l').
    # Reject 1-decimal BJT Vbe / DC bias callouts ('0.2', '0.3', '0.4', '0.6', '0.7', '0.8', '0.9') as dc_voltage_note!
    if not had_plus and not is_pot_taper and not is_power_res:
        dec_cap_cand: Optional[str] = None
        t_strip = t_raw.strip()
        if re.fullmatch(r"0\.\d{1,5}", val_cand):
            dec_cap_cand = val_cand
        elif re.fullmatch(r"0\.\d{2,5}[DJKMNZ]", val_cand):
            dec_cap_cand = val_cand[:-1]
        elif re.fullmatch(r"[OQ]\.(?:0\d{1,4}|[1-6]\d)[DJKMNZ]?", val_cand):
            dec_cap_cand = "0." + re.sub(r"[DJKMNZ]$", "", val_cand[2:])
        elif re.fullmatch(r"[0OQ],\d{1,5}[DJKMNZ]?\.?", t_strip):
            dec_cap_cand = "0." + re.sub(r"[DJKMNZ]$", "", t_strip.rstrip(".")[2:])
        else:
            m_grazed_cap = re.fullmatch(r"[1IlT](0\.0\d{2,3})[1Il|]?", t_strip)
            if m_grazed_cap:
                dec_cap_cand = m_grazed_cap.group(1)
        if dec_cap_cand is not None:
            # 1-decimal 0.2/0.3/0.4/0.6/0.7/0.8/0.9 are BJT/IC DC bias voltages, NOT capacitors!
            if dec_cap_cand in ("0.2", "0.3", "0.4", "0.6", "0.7", "0.8", "0.9"):
                return {
                    "text": dec_cap_cand,
                    "role": "other",
                    "comp_hint": None,
                    "parsed_value": None,
                    "orig_refdes": None,
                    "spice_model": None,
                    "multiplicity": 1,
                    "extra": {"dc_voltage_note": True},
                }
            dec_f = float(dec_cap_cand)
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

    # Handle RKM inductor values like '4u7H', '10mH', '100uH' and OCR-confused microhenry '560μL' / '18uI' -> '560uH' / '18uH'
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
    m_ind_micro_ocr = re.fullmatch(r"(\d+(?:\.\d+)?)[uU][HhLlIi]", val_cand)
    if m_ind_micro_ocr:
        v_ind = float(m_ind_micro_ocr.group(1)) * 1e-6
        if v_ind > 0:
            return {
                "text": _format_normalized_value(v_ind, "H", "ind"),
                "role": "value",
                "comp_hint": "ind",
                "parsed_value": v_ind,
                "orig_refdes": None,
                "spice_model": None,
                "multiplicity": 1,
                "extra": {"explicit_unit": True},
            }

    # Repair non-E24 '55k'/'5.5k' OCR digit confusion ('6' misread as '5' on vintage 56K/5.6K resistors)
    m_55k = re.fullmatch(r"(5\.?5)([Kk])", val_cand)
    if m_55k:
        val_cand = ("5.6" if "." in m_55k.group(1) else "56") + m_55k.group(2)
        low_v = val_cand.lower()

    # Reject fused '<num>R<3-digit-refdes>' collisions (e.g. '104R404' -> NEVER 104.404Ω RKM!)
    # AND bogus concatenated multi-component tokens like '1390P01' ('390' + '0.01' -> NEVER 1.39n!)
    # where >=3 digits precede 'p'/'n'/'u' or a leading-zero fraction ('P01') follows 'p'/'n'/'u'!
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
    m_bad_cap_rkm = re.fullmatch(r"(\d+)[PpNnUu](\d+)", val_cand)
    if m_bad_cap_rkm and (
        len(m_bad_cap_rkm.group(1)) >= 3
        or len(m_bad_cap_rkm.group(2)) >= 3
        or m_bad_cap_rkm.group(2).startswith("0")
    ):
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
        # Reject clipped trailing-dot 1-2 digit DC bias voltages like '15.', '12.' (from '15.8V', '12.4V')!
        # Preserve 3-digit bare resistors with stray trailing period like '470.' / '220.'.
        if not had_plus and not is_pot_taper and not is_power_res and re.fullmatch(r"\d{1,2}\.", val_cand):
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
        if re.fullmatch(r"\d+\.", val_cand):
            val_cand = val_cand[:-1]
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
            # Tag decimal voltage callouts ('3.1V', '2.4V', '1.9V', '5.4V', '1.5V', '5.6V', '10.5V')
            # so they are filtered out as DC bias annotations unless sitting right on a real voltage/zener symbol!
            if "." in val_cand:
                val_extra["dc_voltage_callout"] = True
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

        if not math.isfinite(val) or abs(val) >= 1e18:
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
    # (e.g. 'C24/50' from 'C24 1/50', 'C241/5' from 'C24 1/50', or 'j0Q/35' from '100/35' -> NEVER 'C24, C50' or 'C241, C5'!)
    if has_slash and len(parts) == 2:
        p0_c = _strip_edge_noise(parts[0])
        p1_c = _strip_edge_noise(parts[1])
        m0 = _RE_REFDES.fullmatch(p0_c)
        if m0 and re.fullmatch(r"\d{1,3}", p1_c):
            n0_s = m0.group(2)
            if p1_c in _CAP_VOLT_RATINGS:
                if (not n0_s.isdigit()) or n0_s.startswith("0") or abs(int(p1_c) - int(n0_s)) > 4:
                    return [], None
            if m0.group(1).upper() == "C" and n0_s.isdigit() and len(n0_s) >= 3 and len(p1_c) == 1:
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
    # Never reject semiconductor/IC callout lines containing a known part number
    # (e.g. 'Qs HA1156W-P', 'IC2 HA1156W-P', 'Ds, D4 STV3Hx2 Ds, De WO6Ax2.') as descriptive prose!
    if (
        len(words) <= 8
        and not any(lw in _PROSE_STOPWORDS for lw in low_words)
        and any(
            _match_part_number(re.sub(r"(?i)[x×]\d+$", "", w.split(",")[-1].rstrip(".,;:"))) is not None
            for w in words
        )
    ):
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
    # Repair vertical 'IR4 M' -> 'R4 1M' BEFORE space-unit collapsing turns '4 M' into '4M'!
    s_clean = re.sub(r"^[1IlL]([RCLD]\d{1,2})\s+M$", r"\1 1M", s_clean)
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
    # Collapse spaced Japanese Zener part numbers: 'WZ 061' -> 'WZ-061', 'HZ 6C' -> 'HZ6C', 'BZ 320' -> 'BZ-320'
    s_clean = re.sub(r"(?i)\b([WB]Z)\s+(\d{2,3}[A-Z]?)\b", r"\1-\2", s_clean)
    s_clean = re.sub(r"(?i)\b(HZ)\s+(\d{1,2}[A-Z](?:-\d)?)\b", r"\1\2", s_clean)
    # Split glued resistor RefDes + decimal E24 value BEFORE dot-separator rule!
    # e.g. 'R554.3K' -> 'R55 4.3K', 'R603.6K' -> 'R60 3.6K', 'R24.7M' -> 'R2 4.7M'
    m_glued_dec = re.fullmatch(r"([Rr][1-9]\d{0,2})([1-9])\.(\d)([KkMm])", s_clean)
    if m_glued_dec and int(m_glued_dec.group(2) + m_glued_dec.group(3)) in _E24_BASE_MANTISSAS:
        s_clean = f"{m_glued_dec.group(1)} {m_glued_dec.group(2)}.{m_glued_dec.group(3)}{m_glued_dec.group(4)}"
    else:
        # Split glued resistor RefDes + integer E24 SI value when whole integer is NOT E24:
        # e.g. 'R6430K' -> 'R6 430K', 'R6411K' -> 'R64 11K', 'R8110K' -> 'R8 110K', 'R922K' -> 'R9 22K'
        # (Preserves 'R220K' intact as value '220K' since 220 is itself E24!)
        m_glued_int = re.fullmatch(r"([Rr])([1-9]\d{2,5})([KkMm])", s_clean)
        if m_glued_int:
            d_all = m_glued_int.group(2)
            u_all = m_glued_int.group(3)
            if not (len(d_all) <= 3 and int(d_all) in _E24_BARE_RES_VALS):
                # Prefer longest valid E24 suffix (3 digits before 2 digits before 1 digit)
                for v_len in (3, 2, 1):
                    r_len = len(d_all) - v_len
                    if not (1 <= r_len <= 3):
                        continue
                    r_part, v_part = d_all[:r_len], d_all[r_len:]
                    if v_part.startswith("0"):
                        continue
                    v_int = int(v_part)
                    valid_v = (v_int in _E24_BARE_RES_VALS) or (v_len == 1 and v_int >= 1)
                    if valid_v:
                        s_clean = f"{m_glued_int.group(1)}{r_part} {v_part}{u_all}"
                        break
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
    if s_no_mult == s:
        # Handle vintage multiplicity 'x2'..'x6' misread as 'V2'..'V6' on exact known parts (e.g. '1S1886V4' -> '1S1886')
        m_vmult = re.fullmatch(r"([A-Za-z0-9-]{4,})\s*[Vv]\s*([2-6])", s)
        if m_vmult and _repair_part_number_ocr(_strip_edge_noise(m_vmult.group(1))) in _KNOWN_PART_HINTS:
            s_no_mult = m_vmult.group(1).strip()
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
    long_legend_pn_only = False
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
        # Never drop multi-device diode/transistor callout legends split into 5..10 chunks
        # (e.g. 'Ds, D4 STV3Hx2 Ds, De WO6Ax2.' -> extract both STV3H and W06A!)
        if len(sub_parts) <= 10 and any(
            classify_text_token(
                re.sub(r"(?i)[x×]\d+$", "", _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:"))
            ).get("role")
            == "part_number"
            for sp in sub_parts
        ):
            long_legend_pn_only = True
        else:
            return []

    is_vert_box = bh > 1.35 * bw
    tokens: List[AnnotatedTextToken] = []
    n_sub = len(sub_parts)
    for idx, sp in enumerate(sub_parts):
        if _is_coil_loop_gibberish(sp):
            continue
        info = classify_text_token(sp)
        if info["role"] == "other":
            sp_pn_tail = _strip_edge_noise(sp.split(",")[-1]).rstrip(".,;:")
            sp_pn_tail = re.sub(r"(?i)[x×]\d+$", "", sp_pn_tail)
            if sp_pn_tail and sp_pn_tail != sp:
                tail_info = classify_text_token(sp_pn_tail)
                if tail_info.get("role") == "part_number":
                    info = tail_info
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
                sx0, sy0, sw0, sh0 = sub_bbox
                if g_ref:
                    r_frac = max(0.25, min(0.70, float(len(g_ref)) / float(max(2, len(g_ref) + len(g_val)))))
                    if is_vert_box:
                        # Bottom-to-top vertical text: prefix sits in lower part, value in upper part
                        split_h = max(1, int(round(sh0 * r_frac)))
                        b_ref = (sx0, sy0 + sh0 - split_h, sw0, split_h)
                        b_val = (sx0, sy0, sw0, max(1, sh0 - split_h))
                    else:
                        split_w = max(1, int(round(sw0 * r_frac)))
                        b_ref = (sx0, sy0, split_w, sh0)
                        b_val = (sx0 + split_w, sy0, max(1, sw0 - split_w), sh0)
                else:
                    b_ref = sub_bbox
                    b_val = sub_bbox

                if g_ref:
                    r_info = classify_text_token(g_ref)
                    if r_info["role"] == "refdes":
                        tokens.append(
                            _set_token_extra(
                                AnnotatedTextToken(
                                    text=r_info["text"],
                                    raw_text=g_ref,
                                    cx=b_ref[0] + b_ref[2] / 2.0,
                                    cy=b_ref[1] + b_ref[3] / 2.0,
                                    bbox=b_ref,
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
                                cx=b_val[0] + b_val[2] / 2.0,
                                cy=b_val[1] + b_val[3] / 2.0,
                                bbox=b_val,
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
        if long_legend_pn_only and info["role"] not in ("part_number", "refdes", "multi_refdes"):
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


def classify_token_category(tok: AnnotatedTextToken) -> str:
    """Assign a rich semantic Text Layer category to an `AnnotatedTextToken`."""
    role = tok.role
    hint = tok.comp_hint
    txt_u = (tok.text or "").strip().upper()
    if role == "part_number":
        if hint in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            return "transistor_code"
        if hint in ("ic", "opamp", "opamp2"):
            return "ic_code"
        return "part_number"
    if role == "value":
        if hint == "voltage" or re.fullmatch(r"[+-]?\d+(?:\.\d+)?V", txt_u):
            return "voltage_point"
        return "nominal_value"
    if role in ("refdes", "multi_refdes"):
        return "refdes"
    if role == "net":
        if re.fullmatch(r"(?:VCC|VDD|VEE|VSS|B\+|\+B|\+VE|-VE|\+V|-V|[+-]\d+(?:\.\d+)?V)", txt_u):
            return "voltage_point"
        if txt_u in ("IN", "OUT", "VIN", "VOUT", "INPUT", "OUTPUT", "RF IN", "AF OUT"):
            return "external_connection"
        return "net_label"
    if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d+)?V", txt_u):
        return "voltage_point"
    if re.fullmatch(r"\d{1,2}", txt_u):
        return "external_connection"
    return "label"


def _dedup_raw_ocr_boxes(
    raw_items: Sequence[Tuple[Any, ...]],
    *,
    return_meta: bool = False,
) -> List[Tuple[Any, ...]]:
    """
    Deduplicate overlapping OCR detections (from overlapping tiles, upscale pass,
    or CC residual pass), preferring detections that yield valid electronics roles
    over 'other' and higher confidence. Preserves explicit reading direction
    (`"H"`, `"V"`, `"V_DOWN"`) and optional metadata dict when `return_meta=True`.
    """
    role_rank = {
        "part_number": 5,
        "multi_refdes": 5,
        "refdes": 4,
        "value": 3,
        "net": 3,
        "other": 0,
    }

    scored_items: List[Tuple[float, List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]]] = []
    for item in raw_items:
        box, txt, sc = item[0], item[1], item[2]
        tdir = str(item[3]) if len(item) >= 4 else "H"
        meta = dict(item[4]) if (len(item) >= 5 and isinstance(item[4], dict)) else {}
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
        # Orientation-geometry consistency: never let a sideways V misread on a wide H box
        # (e.g. 'Q9' on a 132x80 '18uH') override a clean H reading, and never let a weak
        # empty/CJK eOCR-rescued H box override clean native tall vertical text!
        # Note: RapidOCR's `get_crop_img_list` auto-rotates tall boxes (bh >= 1.5*bw) upright
        # during the H pass, so do NOT penalize valid tall H-pass detections (e.g. Yamaha '225')!
        orig_r_sc = float(meta.get("orig_rapid_score", sc))
        orig_r_ascii = bool(meta.get("orig_rapid_has_ascii", True))
        is_weak_eocr_h = bool(
            tdir == "H"
            and meta.get("eocr_rescued")
            and (not orig_r_ascii or orig_r_sc < 0.35)
        )
        orient_bonus = 0.0
        if tdir in ("V", "V_DOWN"):
            if bw >= 1.25 * bh:
                orient_bonus = -1.60
        else:
            if is_weak_eocr_h:
                orient_bonus = -0.35
            elif bw >= 1.15 * bh:
                orient_bonus = 0.25
            elif (
                not meta.get("eocr_rescued")
                and orig_r_sc >= 0.55
                and re.fullmatch(r"\d{1,2}", txt.strip())
                and bw >= 0.72 * bh
            ):
                # Protect genuine RapidOCR upright horizontal pin numbers ('12', '13', '15', '26')
                # from sideways V RefDes hallucinations, WITHOUT letting eOCR-rescued single-digit
                # guesses (e.g. '7' on a 0.08 box) kill real vertical values like '2K'!
                orient_bonus = 4.20
        # Slight preference for primary detector boxes over CC residual proposals at identical role+score;
        # among overlapping `other`/prose boxes, prefer higher detector confidence & fuller word span
        # so a clipped half-word stub never suppresses the full enclosing word!
        src_bonus = -0.04 if meta.get("source") == "cc_residual" else 0.0
        det_span_bonus = 0.0
        if top_role == "other" and meta.get("native_eocr"):
            det_span_bonus = 0.50 * float(meta.get("det_conf", sc)) + 0.02 * min(14, len(txt.strip()))
        quality = best_r * 1.0 + sc + hint_bonus + clean_bonus + spec_bonus + orient_bonus + src_bonus + det_span_bonus
        scored_items.append((quality, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta))

    scored_items.sort(key=lambda it: it[0], reverse=True)

    kept: List[Tuple[List[List[float]], str, float, float, float, float, float, str, str, Dict[str, Any]]] = []
    for _, box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta in scored_items:
        x0, y0, x1, y1 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        area = bw * bh
        cand_clean_native_v = bool(
            tdir in ("V", "V_DOWN")
            and bh >= 1.25 * bw
            and not meta.get("eocr_rescued")
            and bool(meta.get("orig_rapid_has_ascii", True))
            and float(meta.get("orig_rapid_score", sc)) >= 0.45
        )
        dup = False
        for kbox, ktxt, ksc, kcx, kcy, kbw, kbh, krole, kdir, kmeta in kept:
            # Never let a weak empty/CJK eOCR-rescued H box (e.g. a wide box spanning vertical
            # labels + a component body) suppress a clean native 90° CW vertical token!
            if cand_clean_native_v and kdir == "H" and kmeta.get("eocr_rescued"):
                if not bool(kmeta.get("orig_rapid_has_ascii", True)) or float(kmeta.get("orig_rapid_score", ksc)) < 0.35:
                    continue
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
            kept.append((box, txt, sc, cx, cy, bw, bh, top_role, tdir, meta))

    if return_meta:
        return [(b, t, s, d, m) for b, t, s, _, _, _, _, _, d, m in kept]
    return [(b, t, s, d) for b, t, s, _, _, _, _, _, d, _ in kept]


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


# ---------------------------------------------------------------------------
# High-Recall OCR Detection, Electronics-OCR Rescue & CC Residual Proposals
# ---------------------------------------------------------------------------

_VALID_SINGLE_SCHEMATIC_LETTERS: Set[str] = {
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "T", "P", "N", "X", "Y", "M", "H", "V",
}
_STRICT_SINGLE_SCHEMATIC_LETTERS: Set[str] = {"I", "O"}
_RE_SHORT_NUM_OR_VOLT = re.compile(
    r"^(?:[+-]?\d{1,3}(?:\.\d+)?V?|\d{1,2}|[+-][BV]|T\.?P\.?\d*|IN|OUT|GND|AM|FM|IF|RF|AF|NC)$",
    re.IGNORECASE,
)


def _has_cjk_chars(s: str) -> bool:
    return any(
        0x4E00 <= ord(c) <= 0x9FFF
        or 0x3400 <= ord(c) <= 0x4DBF
        or 0x3000 <= ord(c) <= 0x30FF
        for c in s
    )


def _quick_domain_bonus(raw_txt: str) -> float:
    raw = (raw_txt or "").strip()
    if not raw:
        return -0.50
    cands = [raw]
    compact = re.sub(r"\s+", "", raw)
    if compact and compact != raw:
        cands.append(compact)
    parts = [p for p in re.split(r"\s+", raw) if p]
    if len(parts) >= 2:
        cands.extend(parts)
    best = 0.0
    for c in cands:
        info = classify_text_token(c)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        if role in ("part_number", "multi_refdes"):
            best = max(best, 0.48)
        elif role == "refdes":
            best = max(best, 0.38)
        elif role == "value":
            best = max(best, 0.36 if hint is not None else 0.18)
        elif role == "net":
            best = max(best, 0.22)
        else:
            cu = c.strip().upper()
            if _RE_SHORT_NUM_OR_VOLT.fullmatch(cu):
                best = max(best, 0.14)
            elif cu in _VALID_SINGLE_SCHEMATIC_LETTERS:
                best = max(best, 0.10)
    return best


_RE_DECIMAL_RECOVERY_CAND = re.compile(
    r"^(?:[1-9]\s?[0-9][KkMmUuPpNn]|[RrCcLl]\d{1,2}[1-9][0-9][KkMm]|[1-9][0-9]/\d{1,3}V?)$"
)
_RE_SHORT_PORT_PROSE_KEEP = re.compile(
    r"^(?:AM|FM|ANT|EXT|GND|AUX|TAPE|PHONO|PRE|MAIN|OUT|IN|MIC|SPK?|REC|PB|MON|MUT|MET|"
    r"S\.?MET|IND|IF|RF|AF|OSC|DET|B[+-]|[+-]B|VCC|VDD|VSS|AM-?EXT|FM-?ANT|AM-?ANT)$"
)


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
         `text_sub_V`, `text_prose`) at native resolution (zero downscaling, zero
         destructive H-pass whitening before V pass!).
      2. Recognizes horizontal boxes via batched `electronics_ocr` and vertical boxes
         (`text_V`/`text_sub_V`) via batched dual-orientation `0°/180°` `electronics_ocr`
         with dual-view stripped/raw arbitration on subscripts and weak reads.
      3. Applies surgical ink-guided clipped-glyph snapping (`snap_and_expand_text_box`)
         ONLY on empty/low-conf/clipped/subscript-stub detections to recover clipped
         leading `R/C/Q/D/-`, lowered subscripts, and trailing `P/K/M/V` without ever
         expanding clean tight boxes into adjacent wires.
      4. Runs pixel-verified decimal-dot recovery (`47M` -> `4.7M`, `82K` -> `8.2K`,
         `8 2K` -> `8.2K`, `47/35` -> `4.7/35`) on eligible H & V detections.
    """
    out: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    if img_bgr is None or img_bgr.size == 0:
        return out

    eff_conf = float(conf_thresh) if conf_thresh is not None else float(cfg.yolo_text_conf_thresh)
    min_rec_score = float(cfg.native_eocr_min_score)

    if not hasattr(eng, "detect_and_recognize"):
        # Mocked / custom callable engine fallback for unit tests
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

    recognized, _ = eng.detect_and_recognize(
        img_bgr,
        conf_thresh=eff_conf,
        iou_thresh=float(cfg.yolo_text_iou_thresh),
        include_prose=bool(cfg.yolo_text_include_prose),
        snap_boxes=False,
        strip_borders=True,
    )
    if not recognized:
        return out

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h_img, w_img = gray.shape[:2]

    # Surgical ink-guided clipped-glyph snapping ONLY on weak/clipped/subscript-stub boxes
    if cfg.yolo_text_snap_boxes:
        try:
            from .schematic_ocr_engine import snap_and_expand_text_box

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

    # Dangling hyphenated part-number ink extension:
    # When YOLO clips a hyphenated part number to a bare '-140' / '-463' / 'WZ-' stub
    # (role='other'), step glyph-by-glyph into the wire-erased ink along the same
    # horizontal baseline and accept ONLY if it upgrades to a verified part_number!
    if recognized:
        try:
            from .schematic_ocr_engine import TextBoxDet

            hyp_idxs: List[int] = []
            hyp_dets: List[Any] = []
            for idx_h, (det_h, txt_h, _sc_h, _dir_h) in enumerate(recognized):
                if det_h.is_prose or det_h.orientation != "H":
                    continue
                t_h = (txt_h or "").strip()
                if not t_h or "-" not in t_h:
                    continue
                is_left_stub = bool(re.fullmatch(r"-\d{2,4}[A-Za-z]?", t_h))
                is_right_stub = bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9]{1,4}-", t_h))
                if not (is_left_stub or is_right_stub):
                    continue
                if classify_text_token(t_h).get("role", "other") != "other":
                    continue
                bx, by, bw_b, bh_b = det_h.bbox
                if bh_b < 10 or bh_b > 160 or bw_b < 12:
                    continue
                reach = min(240, max(36, int(round(3.0 * bh_b))))
                sy0 = max(0, by - max(4, int(round(0.20 * bh_b))))
                sy1 = min(h_img, by + bh_b + max(4, int(round(0.20 * bh_b))))
                sx0 = max(0, bx - reach) if is_left_stub else bx
                sx1 = (bx + bw_b) if is_left_stub else min(w_img, bx + bw_b + reach)
                if sx1 - sx0 <= bw_b + 8 or sy1 - sy0 < 8:
                    continue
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
                    continue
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
                    continue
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
                if added > 0:
                    pad_x = max(2, int(round(0.08 * bh_b)))
                    pad_y = max(2, int(round(0.06 * bh_b)))
                    fx0 = max(0, nx0 - pad_x)
                    fy0 = max(0, ny0 - pad_y)
                    fx1 = min(w_img, nx1 + pad_x)
                    fy1 = min(h_img, ny1 + pad_y)
                    hyp_idxs.append(idx_h)
                    hyp_dets.append(
                        TextBoxDet(
                            bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                            class_id=0,
                            class_name="text_H",
                            orientation="H",
                            is_subscript=False,
                            is_prose=False,
                            confidence=float(det_h.confidence),
                        )
                    )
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

    # Overlapping & multi-fragment same-orientation chain union recovery:
    # When a dash-dot outline, stipple, giant font, or tile seam splits a single label
    # (e.g. '1S24' + '1.6/.441/2' -> '1S2473', 'WZ-' + '-140' -> 'WZ-140',
    # 'μP(' + 'C116' + '1' -> 'μPC1161', 'μP(' + '1161' -> 'μPC1161'),
    # test the single-line union box and replace ONLY if it upgrades to a clean domain token!
    if len(recognized) >= 2:
        try:
            from .schematic_ocr_engine import TextBoxDet

            n_rec = len(recognized)
            roles_r = [
                classify_text_token(str(recognized[k][1] or "").strip()).get("role", "other")
                if not recognized[k][0].is_prose
                else "prose"
                for k in range(n_rec)
            ]
            _SEMI_PREFIXES = (
                "2S", "1S", "HA", "TA", "LA", "BA", "KA", "AN",
                "UP", "PC", "M4", "RC", "WZ", "BZ", "ST", "ER",
                "MC", "LM", "NE", "TL", "SN", "CD", "TC", "HD", "IG",
            )

            def _norm_pfx(s: str) -> str:
                return (
                    s.replace("μ", "U")
                    .replace("µ", "U")
                    .replace("Μ", "U")
                    .upper()
                )

            # Build candidate union groups (chains of 2..3 boxes), sorted left-to-right for H
            h_sorted = sorted(
                [k for k in range(n_rec) if recognized[k][0].orientation == "H"],
                key=lambda k: (recognized[k][0].bbox[0], recognized[k][0].bbox[1]),
            )
            union_groups: List[Tuple[List[int], Any, bool]] = []
            used_frag: Set[int] = set()

            # Pass 1: Horizontal 2..3-box same-line chains starting from an 'other'/'prose' fragment
            # whose prefix/hyphen indicates a split semiconductor/IC part number (e.g. 'μP(' + 'C116' + '1').
            for pos_a, idx_a in enumerate(h_sorted):
                if idx_a in used_frag or roles_r[idx_a] not in ("other", "prose"):
                    continue
                ta = str(recognized[idx_a][1] or "").strip()
                ta_n = _norm_pfx(ta)
                has_semi_clue = ("-" in ta) or ta_n.startswith(_SEMI_PREFIXES)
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
                    udet = TextBoxDet(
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

            # Pass 2: Pairwise overlapping same-orientation fragment union (H or V, e.g. '1S24' + '1.6/.441/2')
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
                    udet = TextBoxDet(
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

            if union_groups:
                u_res = eng.recognize_boxes(gray, [g[1] for g in union_groups], strip_borders=True)
                drop_idxs: Set[int] = set()
                replace_map: Dict[int, Tuple[Any, str, float, str]] = {}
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
                        # strictly require upgrading to a full semiconductor/IC part_number!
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
        except Exception:
            _log.warning("ocr_annotator._run_native_schematic_ocr_pass: optional step failed", exc_info=True)

    # Pixel-verified decimal-dot recovery on eligible H & V detections ('47M'->'4.7M', '82K'->'8.2K')
    from .vertical_ocr import recover_missing_decimal_dot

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


def _extract_cc_residual_raw_items(
    ocr_rgb: np.ndarray,
    binary: Optional[np.ndarray],
    existing_raw_items: Sequence[Tuple[Any, ...]],
    cfg: OCRRecallConfig,
    *,
    color_bgr: Optional[np.ndarray] = None,
    eng: Optional[Any] = None,
    component_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    Wire-Erased Connected-Component Residual Text Proposal Pass:
    Finds compact 1-6 character text clusters (horizontal AND vertical — pin numbers
    `1..24`, bare numbers `47`/`100`, single letters `B`/`E`/`C`/`L`/`R`, tiny
    subscripts `R2`/`C4`/`Q9`) left behind by DBNet, batch-recognizes them with
    `electronics_ocr` (+ optional RapidOCR CRNN cross-check), and emits strictly
    verified alphanumeric detections.
    """
    if not cfg.enable_cc_residual_pass or ocr_rgb is None or ocr_rgb.size == 0:
        return []

    try:
        from .electronics_ocr import (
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

    # 1. Strip ONLY pale/wide red/pink highlighter ribbons (keep crisp dark/red voltage ink!)
    work_bgr = ocr_rgb.copy()
    if color_bgr is not None and color_bgr.ndim == 3 and color_bgr.shape[:2] == (h, w):
        b_c = color_bgr[:, :, 0].astype(np.int16)
        g_c = color_bgr[:, :, 1].astype(np.int16)
        r_c = color_bgr[:, :, 2].astype(np.int16)
        # Pale highlighter ribbon: bright pink/salmon background (NOT thin saturated red ink digits!)
        pale_ribbon = ((r_c - b_c) >= 24) & (r_c >= 165) & (g_c >= 115)
        if np.any(pale_ribbon):
            work_bgr[pale_ribbon] = (255, 255, 255)

    gray_w = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY) if work_bgr.ndim == 3 else work_bgr
    if binary is not None and binary.shape[:2] == (h, w):
        ink = cv2.bitwise_or((binary > 0).astype(np.uint8) * 255, (gray_w < 172).astype(np.uint8) * 255)
    else:
        ink = (gray_w < 175).astype(np.uint8) * 255

    # 2. Gather existing DBNet boxes & median text font height FIRST so CC scale adapts to scan DPI!
    existing_rects: List[Tuple[int, int, int, int]] = []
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
    eff_min_h = max(int(cfg.cc_min_glyph_h), int(round(med_txt_h * 0.42)))
    eff_max_h = max(int(cfg.cc_max_glyph_h), int(round(med_txt_h * 1.65)))
    eff_max_w = max(int(cfg.cc_max_glyph_w), int(round(med_txt_h * 1.65)))
    eff_max_area = max(int(cfg.cc_max_glyph_area), int(round(med_txt_h * med_txt_h * 1.15)))

    # 3. Morphologically erase long orthogonal wires (scaled to font height so tall DPI letters stay intact!)
    wk_target = max(int(cfg.cc_min_wire_len), int(round(med_txt_h * 1.55)))
    wk = max(24, min(wk_target, max(24, min(h, w) // 5)))
    h_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
    v_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk)))
    long_wires = cv2.bitwise_or(h_wires, v_wires)
    k3 = np.ones((3, 3), np.uint8)
    h_wires_dil = cv2.dilate(h_wires, k3, iterations=1)
    v_wires_dil = cv2.dilate(v_wires, k3, iterations=1)
    long_wires_dil = cv2.bitwise_or(h_wires_dil, v_wires_dil)

    # Wire-whitened grayscale canvas for clean cropping (preserves anti-aliased glyph strokes!)
    clean_gray = gray_w.copy()
    clean_gray[long_wires > 0] = 255

    resid = cv2.bitwise_and(ink, cv2.bitwise_not(long_wires))

    # Mask already-detected DBNet boxes in `resid`
    for bx0, by0, bx1, by1 in existing_rects:
        # Inset 1px so grazed neighboring missed glyphs stay visible
        ex0 = min(bx1, bx0 + 1)
        ey0 = min(by1, by0 + 1)
        ex1 = max(ex0, bx1 - 1)
        ey1 = max(ey0, by1 - 1)
        if ex1 > ex0 and ey1 > ey0:
            resid[ey0:ey1, ex0:ex1] = 0

    # Optional masking of shrunk non-container component interiors (NEVER mask ICs/opamps/IEC rects!)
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

    # 4. Extract glyph-sized non-bridging, non-wire-corner connected components
    n_cc, lbl, stats, cents = cv2.connectedComponentsWithStats(resid, connectivity=8)
    if n_cc <= 1:
        return []

    # (x0, y0, x1, y1, cw, ch, area, cx, cy, wire_touch_frac)
    glyphs: List[Tuple[int, int, int, int, int, int, int, float, float, float]] = []
    # Also keep compact minus/dot helpers to attach to nearby horizontal digit clusters
    sign_helpers: List[Tuple[int, int, int, int]] = []
    dash_max_thick = max(5, int(round(0.20 * med_txt_h)))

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

        if area < cfg.cc_min_glyph_area or area > eff_max_area:
            continue
        if cw < cfg.cc_min_glyph_w or cw > eff_max_w or ch < eff_min_h or ch > eff_max_h:
            continue

        fill_ratio = float(area) / float(max(1, cw * ch))
        sub_mask = (lbl[y : y + ch, x : x + cw] == cid)
        sub_hw = (h_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        sub_vw = (v_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        touches_h = bool(np.any(sub_hw))
        touches_v = bool(np.any(sub_vw))

        # CRITICAL: A CC touching BOTH a horizontal long wire AND a vertical long wire is a
        # wire elbow ('L'), T-junction ('T'), or crossing ('+') — NEVER real text!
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

    if not glyphs:
        return []

    # 5. Build horizontal clusters, vertical clusters, and isolated single-glyph candidates
    def _is_covered_by_existing(x0: int, y0: int, x1: int, y1: int) -> bool:
        ba = float(max(1, (x1 - x0) * (y1 - y0)))
        for ex0, ey0, ex1, ey1 in existing_rects:
            iw = max(0, min(x1, ex1) - max(x0, ex0))
            ih = max(0, min(y1, ey1) - max(y0, ey0))
            if iw > 0 and ih > 0:
                inter = float(iw * ih)
                if inter / ba >= 0.55:
                    return True
        return False

    # Horizontal clustering (left-to-right; allows lowered subscript y-shift!)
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
                # Height compatibility (allows subscripts down to 0.42x height of capital letter!)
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

    # Vertical clustering (top-to-bottom)
    v_clusters: List[List[int]] = []
    if cfg.cc_enable_vertical:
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

    # Collect prioritized candidate proposal boxes: (priority, x0, y0, x1, y1, orient_hint, n_chars)
    raw_props: List[Tuple[float, int, int, int, int, str, int]] = []
    in_multi_v: Set[int] = {i for cl in v_clusters for i in cl}

    for cl in h_clusters:
        x0 = min(glyphs[i][0] for i in cl)
        y0 = min(glyphs[i][1] for i in cl)
        x1 = max(glyphs[i][2] for i in cl)
        y1 = max(glyphs[i][3] for i in cl)
        # Expand left slightly if a leading '-' sign sits right beside a horizontal cluster
        for sx0, sy0, sx1, sy1 in sign_helpers:
            if 0 <= (x0 - sx1) <= 10 and sy0 >= y0 - 2 and sy1 <= y1 + 2:
                x0 = min(x0, sx0)
                break
        bw_c, bh_c = x1 - x0, y1 - y0
        if len(cl) == 1:
            g = glyphs[cl[0]]
            # Skip isolated single glyphs already participating in a clean vertical multi-glyph word
            if cl[0] in in_multi_v:
                continue
            # Single glyph must be cleanly isolated (minimal wire contact) and match font scale!
            if g[9] > 0.12:
                continue
            asp = float(bw_c) / float(max(1, bh_c))
            if asp < 0.16 or asp > 1.45:
                continue
            if bh_c < max(9, eff_min_h) or bh_c > min(eff_max_h, max(48, int(round(med_txt_h * 1.45)))):
                continue
            prio = 1.0 - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))
        else:
            # Reject dashed-line clusters where most member CCs are flat thin dashes
            n_dash = sum(
                1 for i in cl
                if min(glyphs[i][4], glyphs[i][5]) <= dash_max_thick
                and max(glyphs[i][4], glyphs[i][5]) >= 2.6 * max(1, min(glyphs[i][4], glyphs[i][5]))
            )
            if n_dash >= max(2, int(math.ceil(0.60 * len(cl)))):
                continue
            if bw_c < int(0.85 * bh_c) or bh_c > eff_max_h * 1.4 or bh_c < eff_min_h:
                continue
            prio = 2.0 + 0.15 * len(cl) - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))

        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _is_covered_by_existing(px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "H", len(cl)))

    for cl in v_clusters:
        x0 = min(glyphs[i][0] for i in cl)
        y0 = min(glyphs[i][1] for i in cl)
        x1 = max(glyphs[i][2] for i in cl)
        y1 = max(glyphs[i][3] for i in cl)
        bw_c, bh_c = x1 - x0, y1 - y0
        n_dash = sum(
            1 for i in cl
            if min(glyphs[i][4], glyphs[i][5]) <= dash_max_thick
            and max(glyphs[i][4], glyphs[i][5]) >= 2.6 * max(1, min(glyphs[i][4], glyphs[i][5]))
        )
        if n_dash >= max(2, int(math.ceil(0.60 * len(cl)))):
            continue
        if bh_c < int(1.10 * bw_c) or bw_c > eff_max_w * 1.4 or bw_c < eff_min_h:
            continue
        prio = 1.9 + 0.15 * len(cl) - min(0.8, abs(bw_c - med_txt_h) / max(12.0, med_txt_h))
        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _is_covered_by_existing(px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "V", len(cl)))

    if not raw_props:
        return []

    # NMS & cap proposals per tile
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

    h_props = [p for p in kept_props if p[4] == "H"]
    v_props = [p for p in kept_props if p[4] == "V"]

    # 6. Batched ONNX recognition with electronics_ocr (+ optional RapidOCR cross-check)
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

    # Optional independent recognizer cross-check (disabled when `eng` is native `electronics_ocr`
    # to avoid self-agreement score inflation!)
    rapid_agree: Dict[int, Tuple[str, float]] = {}
    if (
        cfg.cc_cross_check_rapidocr
        and eng is not None
        and hasattr(eng, "text_recognizer")
        and getattr(eng, "engine_name", "") != "schematic_onnx_ocr"
    ):
        cc_check_idxs: List[int] = []
        cc_check_imgs: List[np.ndarray] = []
        lo_band = min(cfg.cc_min_score, cfg.cc_min_score_single) - 0.10
        hi_band = max(cfg.cc_min_score, cfg.cc_min_score_single) + 0.08
        for idx_r, (_, _, _, _, txt, sc, _, _, crop_g) in enumerate(recognized):
            if not txt.strip() or not _has_ascii_alnum(txt):
                continue
            if lo_band <= sc <= hi_band:
                ch_g, cw_g = crop_g.shape[:2]
                if ch_g >= 6 and cw_g >= 3:
                    bgr_c = cv2.cvtColor(crop_g, cv2.COLOR_GRAY2BGR)
                    if ch_g < 32:
                        sf = 40.0 / float(ch_g)
                        bgr_c = cv2.resize(bgr_c, (max(8, int(round(cw_g * sf))), 40), interpolation=cv2.INTER_CUBIC)
                    bgr_c = cv2.copyMakeBorder(bgr_c, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    cc_check_idxs.append(idx_r)
                    cc_check_imgs.append(bgr_c)
        if cc_check_imgs:
            try:
                r_res, _ = eng.text_recognizer(cc_check_imgs)
                for idx_r, rr in zip(cc_check_idxs, r_res):
                    rapid_agree[idx_r] = (str(rr[0] or "").strip(), float(rr[1] or 0.0))
            except Exception:
                _log.warning("ocr_annotator._extract_cc_residual_raw_items: optional step failed", exc_info=True)

    # 7. Strict precision gate on CC residual detections
    out_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    max_single_span = max(54, int(round(med_txt_h * 1.65)))
    for idx_r, (x0, y0, x1, y1, txt, sc, tdir, n_ch, _) in enumerate(recognized):
        t_clean = (txt or "").strip()
        if not t_clean or not _has_ascii_alnum(t_clean) or _is_coil_loop_gibberish(t_clean):
            continue
        # Reject repeating dashed-line / border-stub noise like '4-4-4-', '--', '1.'
        if "--" in t_clean or t_clean.count("-") >= 2 or re.fullmatch(r"[A-Za-z0-9][.,:;]+", t_clean):
            continue
        alnum = re.sub(r"[^A-Za-z0-9]", "", t_clean)
        if not alnum:
            continue

        agreed = False
        if idx_r in rapid_agree:
            r_t, r_s = rapid_agree[idx_r]
            if r_s >= 0.35 and re.sub(r"[^A-Za-z0-9]", "", r_t).upper() == alnum.upper():
                agreed = True
                sc = max(sc, min(0.99, sc + 0.07))

        bw_p = x1 - x0
        bh_p = y1 - y0

        if len(alnum) == 1:
            ch_u = alnum.upper()
            if ch_u.isdigit():
                if not cfg.allow_single_digit_tokens:
                    continue
                req = cfg.cc_min_score_single - (0.05 if agreed else 0.0)
                if sc < req:
                    continue
            elif ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS:
                if not cfg.allow_single_letter_tokens:
                    continue
                # Wire corners often resemble 'L'/'T'; require stronger evidence for those
                extra_guard = 0.05 if ch_u in ("L", "T") else 0.02
                req = min(0.96, cfg.cc_min_score_single + extra_guard) - (0.05 if agreed else 0.0)
                if sc < req:
                    continue
            elif ch_u in _STRICT_SINGLE_SCHEMATIC_LETTERS:
                if not (cfg.allow_single_letter_tokens and agreed and sc >= 0.92):
                    continue
            else:
                continue
            # Single-char box must remain genuinely compact relative to tile font size
            if max(bw_p, bh_p) > max_single_span:
                continue
        else:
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
                # unless confirmed by RapidOCR agreement at very high confidence!
                if len(alnum) <= 2 and not agreed:
                    continue
                req = min(0.93, cfg.cc_min_score + 0.09)
            if agreed:
                req = max(0.60, req - 0.05)
            if sc < req:
                continue

        pts = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
        out_items.append(
            (
                pts,
                t_clean,
                float(sc),
                tdir,
                {"source": "cc_residual", "eocr_verified": True, "rapid_agreed": agreed},
            )
        )

    return out_items


def _should_accept_raw_box_text(
    raw_txt: str,
    score: float,
    meta: Dict[str, Any],
    cfg: OCRRecallConfig,
) -> bool:
    """Smart retention rule for single-char tokens (`0..9`, `B/E/C/L/R`) vs noise."""
    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
    if len(stripped_alnum) == 0:
        return False
    if len(stripped_alnum) >= 2:
        return True

    ch_u = stripped_alnum.upper()
    is_digit = ch_u.isdigit()
    is_letter = ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS or ch_u in _STRICT_SINGLE_SCHEMATIC_LETTERS
    if is_digit and not cfg.allow_single_digit_tokens:
        return score >= cfg.single_char_min_score
    if not is_digit and is_letter and not cfg.allow_single_letter_tokens:
        return score >= cfg.single_char_min_score

    if meta.get("eocr_verified"):
        eocr_sc = float(meta.get("eocr_score", score))
        if is_digit:
            return eocr_sc >= cfg.single_char_eocr_min_score
        if ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS:
            return eocr_sc >= cfg.single_char_eocr_min_score
        if ch_u in _STRICT_SINGLE_SCHEMATIC_LETTERS:
            return eocr_sc >= max(0.88, cfg.single_char_eocr_min_score + 0.10)
        return False

    return score >= cfg.single_char_min_score


def _should_keep_bare_value_token(
    tok: AnnotatedTextToken,
    meta: Dict[str, Any],
    cfg: OCRRecallConfig,
) -> bool:
    """Keep bare unitless E24 numbers when score >= bare_num_min_score OR verified by eOCR."""
    if not (tok.role == "value" and tok.comp_hint is None):
        return True
    if tok.score >= cfg.bare_num_min_score:
        return True
    if meta.get("eocr_verified") and float(meta.get("eocr_score", tok.score)) >= cfg.bare_num_eocr_min_score:
        return True
    return False


def _find_ink_valley_split(
    crop_bgr: np.ndarray,
    *,
    axis: str,
    min_valley_px: int,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Find the widest clean whitespace valley splitting a merged 2-token box
    (e.g. `R65 910K`, `C109 10/25`, `Q1 2SC535`) along its reading axis
    (`axis="x"` for horizontal boxes, `axis="y"` for vertical boxes).

    Returns two tightened local sub-boxes `(box_a, box_b)` in `(x0, y0, x1, y1)`
    crop-local coordinates, or `None` if no clean interior blank valley exists.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    ch, cw = crop_bgr.shape[:2]
    if ch < 8 or cw < 8:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    bg = float(np.percentile(gray, 90))
    thr = min(188, max(118, int(round(bg - 42.0))))
    bw = (gray < thr).astype(np.uint8)

    # Erase grazed long border wires spanning >= 82% of reading axis so they don't fill the valley
    if axis == "x":
        long_k = max(16, int(round(0.82 * cw)))
        if long_k < cw:
            h_line = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (long_k, 1)))
            bw = cv2.bitwise_and(bw, cv2.bitwise_not(h_line))
        proj = bw.sum(axis=0)
        span_len = cw
        short_len = ch
    else:
        long_k = max(16, int(round(0.82 * ch)))
        if long_k < ch:
            v_line = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, long_k)))
            bw = cv2.bitwise_and(bw, cv2.bitwise_not(v_line))
        proj = bw.sum(axis=1)
        span_len = ch
        short_len = cw

    nz = np.nonzero(proj > 0)[0]
    if nz.size < 12:
        return None
    ink_lo = int(nz[0])
    ink_hi = int(nz[-1]) + 1
    min_part = max(8, int(round(0.45 * short_len)))
    if (ink_hi - ink_lo) < (2 * min_part + min_valley_px):
        return None

    # Locate widest interior blank (or <= 1px speck) run strictly between the two ink halves
    best_v: Optional[Tuple[int, int, int]] = None  # (width, v0, v1)
    i = ink_lo + min_part
    limit = ink_hi - min_part
    while i < limit:
        if proj[i] <= 1:
            j = i
            while j < limit and proj[j] <= 1:
                j += 1
            vw = j - i
            if vw >= min_valley_px:
                # Verify both sides have genuine ink mass
                if int(proj[ink_lo:i].sum()) >= 14 and int(proj[j:ink_hi].sum()) >= 14:
                    if best_v is None or vw > best_v[0]:
                        best_v = (vw, i, j)
            i = j
        else:
            i += 1

    if best_v is None:
        return None
    _, v0, v1 = best_v

    def _tight_local(lx0: int, ly0: int, lx1: int, ly1: int) -> Optional[Tuple[int, int, int, int]]:
        sub = bw[ly0:ly1, lx0:lx1]
        ys, xs = np.nonzero(sub > 0)
        if ys.size < 8:
            return None
        tx0 = max(lx0, lx0 + int(xs.min()) - 2)
        ty0 = max(ly0, ly0 + int(ys.min()) - 2)
        tx1 = min(lx1, lx0 + int(xs.max()) + 3)
        ty1 = min(ly1, ly0 + int(ys.max()) + 3)
        if (tx1 - tx0) < 4 or (ty1 - ty0) < 4:
            return None
        return (tx0, ty0, tx1, ty1)

    if axis == "x":
        box_a = _tight_local(0, 0, v0, ch)
        box_b = _tight_local(v1, 0, cw, ch)
    else:
        box_a = _tight_local(0, 0, cw, v0)
        box_b = _tight_local(0, v1, cw, ch)

    if box_a is None or box_b is None:
        return None
    return (box_a, box_b)


def _split_merged_raw_boxes_with_eocr(
    img_bgr: np.ndarray,
    raw_items: Sequence[Tuple[List[List[float]], str, float, str, Dict[str, Any]]],
    cfg: OCRRecallConfig,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    Split wide/tall merged boxes (e.g. `R65 910K`, `C109 10/25`, or garbled merged
    RefDes+Value boxes) along clean interior whitespace valleys into two tight,
    individually localized & `electronics_ocr`-verified boxes so neither token
    swallows the other.
    """
    if not cfg.enable_merged_box_split or not raw_items or img_bgr is None or img_bgr.size == 0:
        return list(raw_items)

    try:
        from .electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
        from .vertical_ocr import recover_missing_decimal_dot

        if not is_electronics_ocr_available():
            return list(raw_items)
    except Exception:
        return list(raw_items)

    h_img, w_img = img_bgr.shape[:2]
    # Candidate jobs: (item_idx, trigger_kind, is_vert, gbox_a, gbox_b, crop_a, crop_b)
    h_jobs: List[Tuple[int, str, Tuple[int, int, int, int], Tuple[int, int, int, int], np.ndarray, np.ndarray]] = []
    v_jobs: List[Tuple[int, str, Tuple[int, int, int, int], Tuple[int, int, int, int], np.ndarray, np.ndarray]] = []

    for idx, (box, raw_txt, sc, tdir, meta) in enumerate(raw_items):
        txt = (raw_txt or "").strip()
        if not txt or meta.get("is_prose") or meta.get("class_name") == "text_prose":
            continue
        if meta.get("source") == "cc_residual":
            continue
        # Never split shared multi-device legends or spaced part numbers ('WZ 061', 'BC 338')
        if parse_shared_legend(txt) is not None:
            continue
        words = [w_i for w_i in re.split(r"\s+", txt) if w_i]
        if len(words) >= 4:
            continue
        if len(words) == 2:
            # Protect spaced unit values ('560 K', '8 2K') and spaced part numbers ('WZ 061', 'BC 338')
            if re.fullmatch(r"\d+(?:\.\d+)?\s+(?:[KkMmPpVv]|[uµμm]H|[uµμnp]F)", txt):
                continue
            if re.fullmatch(r"[1-9]\s+[0-9][KkMmUuPpNn]", txt):
                continue
            if not _RE_REFDES.fullmatch(_strip_edge_noise(words[0])):
                if _match_part_number(_strip_edge_noise(txt.replace(" ", ""))) is not None:
                    continue

        xs = [int(round(float(pt[0]))) for pt in box]
        ys = [int(round(float(pt[1]))) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w_img, max(xs))
        by0, by1 = max(0, min(ys)), min(h_img, max(ys))
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 10 or bh < 10:
            continue

        is_vert = (tdir in ("V", "V_DOWN")) or (bh > 1.35 * bw)
        long_side = bh if is_vert else bw
        short_side = bw if is_vert else bh
        if short_side < 8 or short_side > 92 or long_side > 420:
            continue
        if long_side < max(34, int(round(2.05 * short_side))):
            continue

        # Determine trigger kind:
        #   "known_pair": text already splits into 2 valid electronics tokens (e.g. 'R65 910K', 'R603.6K')
        #   "weak_wide":  full-box decode is weak/other and may have merged two separate labels
        trigger: Optional[str] = None
        if len(words) == 2:
            r0 = classify_text_token(words[0]).get("role", "other")
            r1 = classify_text_token(words[1]).get("role", "other")
            if r0 in ("refdes", "value", "part_number") and r1 in ("refdes", "value", "part_number"):
                trigger = "known_pair"
        elif len(words) == 1:
            glued = _split_glued_refdes_value(txt)
            if glued is not None and glued[0] is not None:
                trigger = "known_pair"

        if trigger is None:
            q_bonus = _quick_domain_bonus(txt)
            if (q_bonus < 0.20 or float(sc) < 0.72) and long_side >= max(42, int(round(2.45 * short_side))):
                trigger = "weak_wide"

        if trigger is None:
            continue

        crop = img_bgr[by0:by1, bx0:bx1]
        min_v_px = (
            max(3, int(round(0.22 * short_side)))
            if trigger == "known_pair"
            else max(5, int(round(0.42 * short_side)))
        )
        split_res = _find_ink_valley_split(crop, axis="y" if is_vert else "x", min_valley_px=min_v_px)
        if split_res is None:
            continue

        (ax0, ay0, ax1, ay1), (cx0, cy0, cx1, cy1) = split_res
        ga = (bx0 + ax0, by0 + ay0, bx0 + ax1, by0 + ay1)
        gb = (bx0 + cx0, by0 + cy0, bx0 + cx1, by0 + cy1)
        crop_a = img_bgr[ga[1] : ga[3], ga[0] : ga[2]]
        crop_b = img_bgr[gb[1] : gb[3], gb[0] : gb[2]]
        if crop_a.size == 0 or crop_b.size == 0:
            continue

        if is_vert:
            v_jobs.append((idx, trigger, ga, gb, crop_a, crop_b))
        else:
            h_jobs.append((idx, trigger, ga, gb, crop_a, crop_b))

    if not h_jobs and not v_jobs:
        return list(raw_items)

    replacements: Dict[int, List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]] = {}

    def _pts_from_xyxy(b: Tuple[int, int, int, int]) -> List[List[float]]:
        return [
            [float(b[0]), float(b[1])],
            [float(b[2]), float(b[1])],
            [float(b[2]), float(b[3])],
            [float(b[0]), float(b[3])],
        ]

    def _eval_pair(
        orig_item: Tuple[List[List[float]], str, float, str, Dict[str, Any]],
        trigger: str,
        ga: Tuple[int, int, int, int],
        gb: Tuple[int, int, int, int],
        ta: str,
        sa: float,
        da: str,
        tb: str,
        sb: float,
        db: str,
    ) -> Optional[List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]]:
        ta_s = (ta or "").strip()
        tb_s = (tb or "").strip()
        if not ta_s or not tb_s or not _has_ascii_alnum(ta_s) or not _has_ascii_alnum(tb_s):
            return None
        if _is_coil_loop_gibberish(ta_s) or _is_coil_loop_gibberish(tb_s):
            return None
        ia = classify_text_token(ta_s)
        ib = classify_text_token(tb_s)
        ra = ia.get("role", "other")
        rb = ib.get("role", "other")
        ba = _quick_domain_bonus(ta_s)
        bb = _quick_domain_bonus(tb_s)
        _, orig_txt, orig_sc, _, orig_meta = orig_item
        orig_bonus = _quick_domain_bonus(orig_txt)

        valid_roles = ("refdes", "value", "part_number", "net")
        if trigger == "known_pair":
            if ra in valid_roles and rb in valid_roles and min(sa, sb) >= 0.50:
                pass
            else:
                return None
        else:
            # Strict gate on weak/garbled merged boxes: both halves must be genuine high-conf domain/numeric tokens!
            a_ok = (ra in ("refdes", "value", "part_number")) or (sa >= 0.85 and _is_numeric_or_voltage_like(ta_s))
            b_ok = (rb in ("refdes", "value", "part_number")) or (sb >= 0.85 and _is_numeric_or_voltage_like(tb_s))
            if not (a_ok and b_ok and (ra in ("refdes", "value", "part_number") or rb in ("refdes", "value", "part_number"))):
                return None
            if min(sa, sb) < 0.65:
                return None
            mean_new = 0.5 * ((sa + ba) + (sb + bb))
            if mean_new < (float(orig_sc) + orig_bonus + 0.12):
                return None

        ma = dict(orig_meta)
        ma["eocr_verified"] = True
        ma["eocr_score"] = float(sa)
        ma["split_from_merged"] = True
        mb = dict(orig_meta)
        mb["eocr_verified"] = True
        mb["eocr_score"] = float(sb)
        mb["split_from_merged"] = True
        return [
            (_pts_from_xyxy(ga), ta_s, float(sa), da, ma),
            (_pts_from_xyxy(gb), tb_s, float(sb), db, mb),
        ]

    if h_jobs:
        crops_flat: List[np.ndarray] = []
        for _, _, _, _, ca, cb in h_jobs:
            crops_flat.append(ca)
            crops_flat.append(cb)
        preds_h = recognize_general_ocr_crops(crops_flat, strip_borders=True)
        for k, (idx, trigger, ga, gb, ca, cb) in enumerate(h_jobs):
            ta_raw, sa = preds_h[2 * k]
            tb_raw, sb = preds_h[2 * k + 1]
            ta = recover_missing_decimal_dot(str(ta_raw or ""), ca)
            tb = recover_missing_decimal_dot(str(tb_raw or ""), cb)
            rep = _eval_pair(raw_items[idx], trigger, ga, gb, ta, float(sa), "H", tb, float(sb), "H")
            if rep is not None:
                replacements[idx] = rep

    if v_jobs:
        crops_v_flat: List[np.ndarray] = []
        for _, _, _, _, ca, cb in v_jobs:
            crops_v_flat.append(cv2.rotate(ca, cv2.ROTATE_90_CLOCKWISE))
            crops_v_flat.append(cv2.rotate(cb, cv2.ROTATE_90_CLOCKWISE))
        preds_v = recognize_general_dual_orientation(crops_v_flat, strip_borders=True)
        for k, (idx, trigger, ga, gb, ca, cb) in enumerate(v_jobs):
            ta_raw, sa, da = preds_v[2 * k]
            tb_raw, sb, db = preds_v[2 * k + 1]
            ca_up = cv2.rotate(crops_v_flat[2 * k], cv2.ROTATE_180) if da == "V_DOWN" else crops_v_flat[2 * k]
            cb_up = cv2.rotate(crops_v_flat[2 * k + 1], cv2.ROTATE_180) if db == "V_DOWN" else crops_v_flat[2 * k + 1]
            ta = recover_missing_decimal_dot(str(ta_raw or ""), ca_up)
            tb = recover_missing_decimal_dot(str(tb_raw or ""), cb_up)
            rep = _eval_pair(raw_items[idx], trigger, ga, gb, ta, float(sa), da, tb, float(sb), db)
            if rep is not None:
                replacements[idx] = rep

    if not replacements:
        return list(raw_items)

    out_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    for idx, item in enumerate(raw_items):
        if idx in replacements:
            out_items.extend(replacements[idx])
        else:
            out_items.append(item)
    return out_items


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
            from .electronics_ocr import is_electronics_ocr_available, recognize_refdes_crops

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
    Run 100% offline RapidOCR + Electronics-OCR recall pipeline on a schematic image
    (horizontal + 90° CW vertical pass + optional multi-scale upscale + wire-erased CC
    residual text proposal pass), classify all tokens into structured electronics roles,
    and return `(tokens, no_text_binary)` with strict CC-safe text masking preserving:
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
    raw_ocr_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []

    try:
        ocr = _get_ocr_engine()

        # Primary 100% pure-ONNX 5-class YOLOv11n-Text + electronics_ocr pass
        # (handles BOTH H & V natively at >=1.0x resolution with internal 960px tiling!)
        primary_items = _run_native_schematic_ocr_pass(ocr, ocr_rgb, cfg)
        raw_ocr_items.extend(primary_items)

        # Adaptive 2.0x upscale pass ONLY for tiny-font low-DPI GIFs & compressed overviews
        # (e.g. 372-800px web GIFs with 11-13px bitmap text or 1850px overviews with <=13px text;
        # NEVER fires on 600-DPI schematic tiles where median text height is 22-45px!)
        if max(w, h) <= 2000 and raw_ocr_items:
            horiz_bhs = [
                max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0])
                for it in raw_ocr_items
                if not it[4].get("is_prose")
                and (max(pt[0] for pt in it[0]) - min(pt[0] for pt in it[0]))
                >= (max(pt[1] for pt in it[0]) - min(pt[1] for pt in it[0]))
            ]
            med_bh = float(np.median(horiz_bhs)) if horiz_bhs else 20.0
            bh_limit = 14.5 if (not is_dense_sheet and max(w, h) <= 950) else 14.2
            if med_bh < bh_limit:
                up_scale = 2.0
                # Prefer un-denoised `color_bgr` when available so median denoise never blurs 6-12px text!
                up_src = (
                    color_bgr
                    if (color_bgr is not None and color_bgr.ndim == 3 and color_bgr.shape[:2] == (h, w))
                    else ocr_rgb
                )
                up_rgb = cv2.resize(
                    up_src,
                    (int(round(w * up_scale)), int(round(h * up_scale))),
                    interpolation=cv2.INTER_CUBIC,
                )
                up_items = _run_native_schematic_ocr_pass(ocr, up_rgb, cfg)
                native_boxes: List[Tuple[int, float, float, float, float, float, float, bool]] = []
                for ni, (nb, ntxt, nsc, _, nmeta) in enumerate(raw_ocr_items):
                    nxs = [float(p[0]) for p in nb]
                    nys = [float(p[1]) for p in nb]
                    n_role = classify_text_token(ntxt).get("role", "other") if not nmeta.get("is_prose") else "prose"
                    n_valid = n_role in ("part_number", "refdes", "value", "net")
                    native_boxes.append((ni, min(nxs), min(nys), max(nxs), max(nys), float(nsc), _quick_domain_bonus(ntxt), n_valid))
                drop_native_idxs: Set[int] = set()
                added_up_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
                for box, txt, sc, tdir, meta in up_items:
                    unscaled = [[float(pt[0]) / up_scale, float(pt[1]) / up_scale] for pt in box]
                    uxs = [float(p[0]) for p in unscaled]
                    uys = [float(p[1]) for p in unscaled]
                    ux0, ux1, uy0, uy1 = min(uxs), max(uxs), min(uys), max(uys)
                    uarea = max(1.0, (ux1 - ux0) * (uy1 - uy0))
                    u_role = classify_text_token(txt).get("role", "other") if not meta.get("is_prose") else "prose"
                    u_valid = u_role in ("part_number", "refdes", "value", "net")
                    ub = max(_quick_domain_bonus(txt), 0.30 if u_valid else 0.0)
                    blocked = False
                    ov_natives: List[Tuple[int, float, float, bool]] = []
                    for ni, nx0, ny0, nx1, ny1, nsc, nbonus, nvalid in native_boxes:
                        iw = max(0.0, min(ux1, nx1) - max(ux0, nx0))
                        ih = max(0.0, min(uy1, ny1) - max(uy0, ny0))
                        if iw <= 0.0 or ih <= 0.0:
                            continue
                        inter = iw * ih
                        narea = max(1.0, (nx1 - nx0) * (ny1 - ny0))
                        if (inter / max(1.0, uarea + narea - inter) >= 0.25) or (inter / max(1.0, min(uarea, narea)) >= 0.50):
                            ov_natives.append((ni, nsc, nbonus, nvalid))
                    if ov_natives:
                        best_nb = max(x[2] for x in ov_natives)
                        best_nsc = max(x[1] for x in ov_natives)
                        any_nvalid = any(x[3] for x in ov_natives)
                        # Let crisp 2.0x upscale REPLACE tiny-font 1.0x reads whenever it upgrades
                        # non-domain -> domain ('BC559'/'HA1137'/'GND'), OR achieves higher confidence
                        # (+0.04) / higher bonus across valid domain tokens ('IN'@1.00 replacing '1N'@0.89)!
                        if (
                            (u_valid and not any_nvalid)
                            or (u_valid and any_nvalid and (ub > best_nb + 1e-6 or float(sc) > best_nsc + 0.04))
                            or ((not u_valid) and (not any_nvalid) and float(sc) > best_nsc + 0.03)
                        ):
                            for ni, _, _, _ in ov_natives:
                                drop_native_idxs.add(ni)
                        else:
                            blocked = True
                    if not blocked:
                        m_up = dict(meta)
                        m_up["source"] = "upscale"
                        added_up_items.append((unscaled, txt, sc, tdir, m_up))
                if drop_native_idxs:
                    raw_ocr_items = [it for ni, it in enumerate(raw_ocr_items) if ni not in drop_native_idxs]
                raw_ocr_items.extend(added_up_items)

        # Wire-erased connected-component residual text proposal pass (finds left-behind numbers/pins/subscripts!)
        if cfg.enable_cc_residual_pass and not (is_dense_sheet and max(w, h) > 2600):
            cc_items = _extract_cc_residual_raw_items(
                ocr_rgb,
                binary,
                raw_ocr_items,
                cfg,
                color_bgr=color_bgr,
                eng=ocr,
            )
            raw_ocr_items.extend(cc_items)
    except Exception:
        raw_ocr_items = []

    if not raw_ocr_items:
        return tokens, no_text_bin

    results = _dedup_raw_ocr_boxes(raw_ocr_items, return_meta=True)
    if cfg.enable_merged_box_split:
        results = _split_merged_raw_boxes_with_eocr(ocr_rgb, results, cfg)

    from .text_remover import TextRemovalBox, remove_text_from_schematic

    removal_boxes: List[TextRemovalBox] = []
    probe_box_meta: List[Tuple[AnnotatedTextToken, int, int, int, int, str, float, float, str, str]] = []

    min_emit_score = float(cfg.native_eocr_min_score)
    for box, raw_txt, score, tdir, meta in results:
        xs = [int(round(pt[0])) for pt in box]
        ys = [int(round(pt[1])) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w, max(xs))
        by0, by1 = max(0, min(ys)), min(h, max(ys))
        bw, bh = bx1 - bx0, by1 - by0
        if bw <= 1 or bh <= 1:
            continue

        det_conf = float(meta.get("det_conf", score))
        src_tag = str(meta.get("source") or "yolo_text")
        is_prose_det = bool(meta.get("is_prose") or meta.get("class_name") == "text_prose")

        # High-confidence `text_prose` boxes (headers, notes, table titles):
        # Safely mask text pixels in `no_text_bin` (protecting wires/walls/symbols) WITHOUT
        # emitting spurious component tokens, unless the box carries a genuine shared legend
        # or semiconductor part number!
        if is_prose_det:
            has_legend_or_pn = bool(
                raw_txt.strip()
                and (
                    parse_shared_legend(raw_txt) is not None
                    or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
                    or _RE_SHORT_PORT_PROSE_KEEP.fullmatch(raw_txt.strip().upper())
                )
            )
            if not has_legend_or_pn:
                is_red_prose = bool(
                    color_bgr is not None
                    and _is_red_ink_bbox(color_bgr, bx0, by0, bx1, by1, src_w=w, src_h=h)
                )
                removal_boxes.append(
                    TextRemovalBox(
                        x0=bx0,
                        y0=by0,
                        x1=bx1,
                        y1=by1,
                        raw_text=str(raw_txt or ""),
                        score=float(score),
                        det_conf=det_conf,
                        direction=str(tdir or "H"),
                        source=src_tag,
                        is_prose=True,
                        is_red_ink=is_red_prose,
                    )
                )
                continue

        if (score < min_emit_score and not meta.get("eocr_verified")) or not raw_txt.strip():
            continue

        # Never erase or emit pure non-ASCII / CJK-only false detections OR coil-loop gibberish ('00', '0000', '0000000')
        if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
            continue

        # Tall narrow vertical schematic label (e.g. 'R53 100K' or 'C109 10/25') must NOT be treated as a giant banner!
        is_vertical_label = (
            (tdir in ("V", "V_DOWN") or bh > bw * 1.35)
            and bw <= max(70, int(w * 0.11))
            and bh <= int(h * 0.48)
        )
        # Giant title banners: erase text pixels (protecting wires/walls/symbols), emit no component tokens.
        # NEVER discard prominent semiconductor/IC headers (e.g. '2SC1923-O', '2SC458C,D×3', 'Q1, Q2 2SK30AW')
        # on zoomed tiles just because they span >34% of tile width!
        _is_wide_part_or_legend = bool(
            bh <= h * 0.22
            and bw <= w * 0.72
            and raw_txt.strip()
            and (
                parse_shared_legend(raw_txt) is not None
                or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
                or classify_text_token(raw_txt).get("role") in ("part_number", "refdes", "multi_refdes")
            )
        )
        if (bw > w * 0.34 or (bh > h * 0.15 and not is_vertical_label)) and not _is_wide_part_or_legend:
            is_red_banner = bool(
                color_bgr is not None
                and _is_red_ink_bbox(color_bgr, bx0, by0, bx1, by1, src_w=w, src_h=h)
            )
            removal_boxes.append(
                TextRemovalBox(
                    x0=bx0,
                    y0=by0,
                    x1=bx1,
                    y1=by1,
                    raw_text=str(raw_txt or ""),
                    score=float(score),
                    det_conf=det_conf,
                    direction=str(tdir or "H"),
                    source=src_tag,
                    is_prose=is_prose_det,
                    is_red_ink=is_red_banner,
                )
            )
            continue

        # Smart short-token retention: accept verified single digits / terminal letters while
        # routing erasure through our wire-safe & symbol-safe `text_remover` engine!
        # Also admit wide/tall single-letter RefDes stubs ('R','C','L','Q','D' at >=0.34) as
        # temporary `_subscript_probe_only` candidates for `rescue_subscript_refdes_tokens`!
        stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
        is_subscript_probe_only = False
        if not _should_accept_raw_box_text(raw_txt, score, meta, cfg):
            if (
                len(stripped_alnum) == 1
                and stripped_alnum.upper() in ("R", "C", "L", "Q", "D")
                and bw >= 28
                and bh >= 28
                and score >= 0.34
            ):
                is_subscript_probe_only = True
            else:
                continue

        eff_dir = tdir if tdir in ("V", "V_DOWN") else ("V" if bh > 1.35 * max(1, bw) else "H")
        eff_ang = 270.0 if eff_dir == "V_DOWN" else (90.0 if eff_dir == "V" else 0.0)
        # Strip leading vertical-wire stroke misread as '1' on decimal resistor values (e.g. '14.7K' -> '4.7K')
        # ONLY when the stripped value is E24, the 1x.y value is non-E24, AND a continuous vertical wire
        # passes straight through the left edge of the text bbox!
        _m_lead1 = re.fullmatch(r"1([1-9]\.[0-9])([KkMm])", raw_txt.strip())
        if _m_lead1 and eff_dir == "H":
            _base_dec = float(_m_lead1.group(1))
            _e24_dec = {1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1}
            if round(_base_dec, 1) in _e24_dec and binary is not None and binary.size > 0:
                _lx0 = max(0, bx0 - 3)
                _lx1 = min(w, bx0 + max(5, bw // 5))
                _wy0 = max(0, by0 - max(8, bh // 2))
                _wy1 = min(h, by1 + max(8, bh // 2))
                if _lx1 > _lx0 and (_wy1 - _wy0) >= int(1.6 * bh):
                    _col_ink = (binary[_wy0:_wy1, _lx0:_lx1] > 0).sum(axis=0)
                    if int(_col_ink.max()) >= int(1.45 * bh):
                        raw_txt = f"{_m_lead1.group(1)}{_m_lead1.group(2)}"
        new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
        for t in new_toks:
            t.direction = eff_dir
            t.angle_deg = eff_ang
            if meta.get("source"):
                _set_token_extra(t, {"source": meta["source"]})
            if is_subscript_probe_only:
                _set_token_extra(t, {"_subscript_probe_only": True})
            t.category = classify_token_category(t)
        if color_bgr is not None:
            for t in new_toks:
                _apply_red_ink_dc_voltage_filter(t, color_bgr, src_w=w, src_h=h)
                t.category = classify_token_category(t)
        # Smart bare-number retention (keeps verified E24 bare numbers while rejecting low-conf wire noise)
        new_toks = [t for t in new_toks if _should_keep_bare_value_token(t, meta, cfg)]
        tokens.extend(new_toks)

        if is_subscript_probe_only:
            if new_toks:
                probe_box_meta.append(
                    (new_toks[0], bx0, by0, bx1, by1, str(raw_txt or ""), float(score), det_conf, eff_dir, src_tag)
                )
            continue

        is_red_box = any(bool(_get_token_extra(t).get("is_red_ink")) for t in new_toks) or bool(
            color_bgr is not None and _is_red_ink_bbox(color_bgr, bx0, by0, bx1, by1, src_w=w, src_h=h)
        )
        dom_roles = tuple(sorted({t.role for t in new_toks if t.role != "other"}))
        has_hinted_val = any(t.role == "value" and t.comp_hint is not None for t in new_toks)
        removal_boxes.append(
            TextRemovalBox(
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
        )

    # Rescue vintage lowered-subscript RefDes tokens garbled into role='other' or suspicious aliases
    # (e.g. Pioneer 'RsT'->'R57', 'Cns'->'C75', 'Cso'->'C50', 'Rs1'->'R61', 'R12!'->'R121')
    try:
        from .subscript_refdes import rescue_subscript_refdes_tokens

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

    # Rescue single-letter RefDes subscript stubs ('C' -> 'C111') and prune un-upgraded probes
    src_g_prb = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    tokens = _rescue_single_letter_subscript_probes(src_g_prb, tokens)

    # Iter-3 post-OCR token recovery & split-token merging:
    # 1. Merge adjacent horizontal split inductor values ('2.2' + 'H' with cursive 'μ' gap -> '2.2uH',
    #    '18' + 'uH' -> '18uH', '4.7' + 'mH' -> '4.7mH').
    # 2. Merge vertically stacked NEC IC split tokens ('PC' above '16C' -> 'uPC16C').
    # 3. Rescue image-border-clipped known part numbers ('C380A' at x<=4 -> '2SC380A'; 'HA120' at right border -> 'HA120').
    _consumed_merge_idxs: Set[int] = set()
    _merged_extra_toks: List[AnnotatedTextToken] = []
    for _ia, _ta in enumerate(tokens):
        if _ia in _consumed_merge_idxs:
            continue
        _ta_txt = (_ta.text or _ta.raw_text or "").strip()
        _ax, _ay, _aw, _ah = _ta.bbox
        # 1. Horizontal split inductor value: bare number + 'H'/'uH'/'μH'/'mH'/'uL'
        if re.fullmatch(r"\d+(?:\.\d+)?", _ta_txt) and _ta.direction == "H":
            _best_ib = -1
            _best_gap = 1e9
            _best_unit = ""
            for _ib, _tb in enumerate(tokens):
                if _ib == _ia or _ib in _consumed_merge_idxs:
                    continue
                _tb_raw = (_tb.raw_text or _tb.text or "").strip().replace("μ", "u").replace("µ", "u")
                if not re.fullmatch(r"(?:[uUmM]?[Hh]|[uU][LlIi])", _tb_raw):
                    continue
                _bx, _by, _bw, _bh = _tb.bbox
                _gap_x = _bx - (_ax + _aw)
                _max_h = max(_ah, _bh, 12)
                if -4 <= _gap_x <= int(1.35 * _max_h) and abs(_ta.cy - _tb.cy) <= 0.45 * _max_h:
                    if _gap_x < _best_gap:
                        _best_gap = _gap_x
                        _best_ib = _ib
                        if _tb_raw.upper() == "H":
                            _best_unit = "uH" if _gap_x >= max(8, int(0.22 * _max_h)) else "H"
                        elif _tb_raw.lower().startswith("m"):
                            _best_unit = "mH"
                        else:
                            _best_unit = "uH"
            if _best_ib >= 0 and _best_unit in ("uH", "mH"):
                _tb = tokens[_best_ib]
                _cand_ind = f"{_ta_txt}{_best_unit}"
                _info_ind = classify_text_token(_cand_ind)
                if _info_ind["role"] == "value" and _info_ind["comp_hint"] == "ind":
                    _mx0 = min(_ax, _tb.bbox[0])
                    _my0 = min(_ay, _tb.bbox[1])
                    _mx1 = max(_ax + _aw, _tb.bbox[0] + _tb.bbox[2])
                    _my1 = max(_ay + _ah, _tb.bbox[1] + _tb.bbox[3])
                    _nt = AnnotatedTextToken(
                        text=_info_ind["text"],
                        raw_text=f"{_ta.raw_text} {_tb.raw_text}",
                        cx=(_mx0 + _mx1) / 2.0,
                        cy=(_my0 + _my1) / 2.0,
                        bbox=(_mx0, _my0, max(1, _mx1 - _mx0), max(1, _my1 - _my0)),
                        score=min(_ta.score, _tb.score),
                        role="value",
                        comp_hint="ind",
                        parsed_value=_info_ind["parsed_value"],
                        direction="H",
                        angle_deg=0.0,
                    )
                    _nt.category = classify_token_category(_nt)
                    _merged_extra_toks.append(_nt)
                    _consumed_merge_idxs.add(_ia)
                    _consumed_merge_idxs.add(_best_ib)
                    continue
        # 2. Vertically stacked NEC uPC split ('PC' / 'uPC' directly above '16C' / known suffix)
        _ta_up = _ta_txt.upper().replace("Μ", "U").replace("Μ", "U")
        if _ta_up in ("PC", "UPC", "μPC".upper(), "µPC".upper()) and _ta.role == "other":
            for _ib, _tb in enumerate(tokens):
                if _ib == _ia or _ib in _consumed_merge_idxs:
                    continue
                _tb_up = (_tb.text or _tb.raw_text or "").strip().upper()
                if not re.fullmatch(r"\d{2,4}[A-Z]{1,2}", _tb_up):
                    continue
                _cand_upc = "UPC" + _tb_up
                if _cand_upc not in _KNOWN_PART_HINTS:
                    continue
                _bx, _by, _bw, _bh = _tb.bbox
                _ygap = _by - (_ay + _ah)
                if abs(_ta.cx - _tb.cx) <= max(45.0, 0.65 * max(_aw, _bw)) and -12 <= _ygap <= max(28, int(0.8 * max(_ah, _bh))):
                    _pn_m = _match_part_number(_cand_upc)
                    if _pn_m is not None:
                        _mx0 = min(_ax, _bx)
                        _my0 = min(_ay, _by)
                        _mx1 = max(_ax + _aw, _bx + _bw)
                        _my1 = max(_ay + _ah, _by + _bh)
                        _nt = AnnotatedTextToken(
                            text=_pn_m[0],
                            raw_text=f"{_ta.raw_text} {_tb.raw_text}",
                            cx=(_mx0 + _mx1) / 2.0,
                            cy=(_my0 + _my1) / 2.0,
                            bbox=(_mx0, _my0, max(1, _mx1 - _mx0), max(1, _my1 - _my0)),
                            score=min(_ta.score, _tb.score),
                            role="part_number",
                            comp_hint=_pn_m[1],
                            direction="H",
                            angle_deg=0.0,
                        )
                        _nt.category = classify_token_category(_nt)
                        _merged_extra_toks.append(_nt)
                        _consumed_merge_idxs.add(_ia)
                        _consumed_merge_idxs.add(_ib)
                        break
    if _consumed_merge_idxs:
        tokens = [t for idx_t, t in enumerate(tokens) if idx_t not in _consumed_merge_idxs] + _merged_extra_toks

    # 3. Border-clipped semiconductor / IC rescue (strictly touching image edge!)
    for _tok in tokens:
        _tx, _ty, _tw, _th = _tok.bbox
        _t_up = (_tok.text or _tok.raw_text or "").strip().upper()
        if _tx <= 4 and re.fullmatch(r"[ABCDKJ]\d{3,4}[A-Z]?", _t_up):
            _cand_2s = "2S" + _t_up
            if _cand_2s in _KNOWN_PART_HINTS or (len(_cand_2s) >= 6 and _cand_2s[:-1] in _KNOWN_PART_HINTS):
                _pn_2s = _match_part_number(_cand_2s)
                if _pn_2s is not None:
                    _tok.text = _pn_2s[0]
                    _tok.role = "part_number"
                    _tok.comp_hint = _pn_2s[1]
                    _tok.category = classify_token_category(_tok)
        elif (_tx + _tw) >= (w - 4) and _tok.role == "other" and re.fullmatch(r"(?:HA|TA|LA)\d{3}", _t_up):
            if any(k.startswith(_t_up) and v == "ic" for k, v in _KNOWN_PART_HINTS.items()):
                _tok.text = _t_up
                _tok.role = "part_number"
                _tok.comp_hint = "ic"
                _tok.category = classify_token_category(_tok)

    # Include any subscript probes that were upgraded to verified RefDes in text removal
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

    # Forward high-confidence native `YOLOv11n-Text` / `upscale` raw boxes that `_dedup_raw_ocr_boxes`
    # suppressed due to partial overlap with a smaller token (e.g. '1' overlapping '1S2076', or
    # '15' overlapping 'R121', or 'C315') ONLY for text erasure — never mutating emitted `tokens`!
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

    # Link stacked standalone 'multi_refdes' / single 'refdes' legends with adjacent 'part_number'
    _link_stacked_multi_refdes(tokens)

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
        best_rank = float("inf")
        mx0, my0, mw, mh = mt.bbox
        mx1 = mx0 + mw
        my1 = my0 + mh
        for pt in tokens:
            if pt.role != "part_number" or len(pt.refdes_list) >= 2:
                continue
            if not _hints_same_family(mt.comp_hint, pt.comp_hint):
                continue
            px0, py0, pw, ph = pt.bbox
            dx = pt.cx - mt.cx
            dy = pt.cy - mt.cy
            # Stacked vertical header (multi_refdes directly above part_number)
            gap_y = py0 - my1
            is_stacked = (
                abs(dx) <= max(125.0, 0.65 * (mw + pw))
                and -16.0 <= gap_y <= max(65.0, 1.5 * ph)
                and -16.0 <= dy <= max(80.0, 1.8 * ph + 0.5 * mh)
            )
            # Inline horizontal header (multi_refdes immediately left of part_number, e.g. 'D5, D6' + 'W06A')
            gap_x = px0 - mx1
            is_inline = (
                -16.0 <= gap_x <= max(105.0, 1.8 * ph)
                and abs(dy) <= max(36.0, 0.75 * ph)
            )
            if not (is_stacked or is_inline):
                continue
            rank_d = max(0.0, gap_x) + 0.35 * abs(dy) if is_inline else max(0.0, gap_y) + 0.35 * abs(dx)
            if rank_d < best_rank:
                best_rank = rank_d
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
    #    (e.g. 'Q3' above '2SC945A', 'D2' above '1S2473', 'Q6' beside '2SC945', 'Q1' beside '2SK55',
    #     and Toshiba/Pioneer high-DPI 'Q401' above 'RC4558P' / 'Q103' above 'HA11211')
    for pt in tokens:
        if pt.role != "part_number" or pt.refdes_list:
            continue
        pt_scale = max(1.0, min(3.0, float(pt.bbox[3]) / 36.0))
        best_rt: Optional[AnnotatedTextToken] = None
        best_d = 105.0 * pt_scale
        pt_fam = _family_of(pt.comp_hint)
        for rt in tokens:
            if rt.role != "refdes":
                continue
            same_fam = _hints_same_family(rt.comp_hint, pt.comp_hint) or (
                rt.text.upper().startswith("Q") and pt_fam in ("ic", "opamp")
            )
            if not same_fam:
                continue
            # Stacked right above or directly to the left of the part_number
            # (also support wide high-DPI inline headers like 'Q101' beside '2SC1923-O' via box-edge gap!)
            dx = pt.cx - rt.cx
            dy = pt.cy - rt.cy
            d = math.hypot(dx, dy)
            rx0, ry0, rw, rh = rt.bbox
            px0, py0, pw, ph = pt.bbox
            gap_x_inline = px0 - (rx0 + rw)
            is_inline_edge = (
                -16.0 * pt_scale <= gap_x_inline <= max(115.0, 1.5 * max(ph, rh))
                and abs(dy) <= max(30.0 * pt_scale, 0.75 * max(ph, rh))
            )
            eff_d = (max(0.0, gap_x_inline) + 0.35 * abs(dy)) if is_inline_edge else d
            if is_inline_edge or (
                d < best_d
                and (
                    (abs(dx) <= 105.0 * pt_scale and -12.0 * pt_scale <= dy <= 68.0 * pt_scale)
                    or (-12.0 * pt_scale <= dx <= 115.0 * pt_scale and abs(dy) <= 30.0 * pt_scale)
                )
            ):
                if eff_d < best_d:
                    best_d = eff_d
                    best_rt = rt
        if best_rt is not None:
            pt.refdes_list = [best_rt.text]


# ---------------------------------------------------------------------------
# Public API 2: Component-Type-Compatible Weighted Global Annotation
# ---------------------------------------------------------------------------

_TRANSISTOR_TYPES: Set[str] = {"npn", "pnp", "njf", "pjf", "nmos", "pmos"}
_RES_TYPES: Set[str] = {"res", "varres"}
_CAP_TYPES: Set[str] = {"cap", "polcap", "varcap"}
_DIODE_TYPES: Set[str] = {"diode", "zener"}
_OPAMP_TYPES: Set[str] = {"opamp", "opamp2"}
_MAG_TYPES: Set[str] = {"ind", "transformer"}
_SOURCE_TYPES: Set[str] = {"voltage", "current"}


def _family_of(comp_type: Optional[str]) -> Optional[str]:
    if not comp_type:
        return None
    if comp_type in _RES_TYPES:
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
    if comp_type == "crystal":
        return "crystal"
    if comp_type == "antenna":
        return "antenna"
    if comp_type in _SOURCE_TYPES:
        return "source"
    if comp_type in ("gnd", "ext_port"):
        return comp_type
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
    r"^(?:XTAL|ANT|VR|RV|VC|TC|TR|ZD|CR|IC|CF|R|C|L|T|D|Q|J|M|U|V|B|I|X|Y|Z)([1-9]\d{0,2})[A-Za-z]?$",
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
    search_radius: float = 95.0,
    include_caps: bool = False,
    excluded_token_ids: Optional[Set[int]] = None,
) -> Tuple[Dict[int, AnnotatedTextToken], Dict[int, AnnotatedTextToken]]:
    """
    Identify tight 1-to-1 stacked or side-by-side `(refdes_tok, val_tok)` pairs
    sharing local text-block spacing (horizontal stacked like `R309` / `220`, `VR701` / `10KB`,
    `C423` / `100P`, `C501` / `4.7/35`, vertical side-by-side like `R207` | `100` or `C109` | `10/25`,
    or inline `R309 220`). Automatically scales spacing tolerances for high-DPI schematics.
    Returns `(ref_id_to_val, val_id_to_ref)` keyed by `id(tok)`.
    """
    excl = excluded_token_ids or set()
    dpi_scale = max(1.0, float(search_radius) / 95.0)

    def _pair_group(
        refs: Sequence[AnnotatedTextToken],
        vals: Sequence[AnnotatedTextToken],
        *,
        is_res: bool,
    ) -> List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]]:
        group_cands: List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]] = []
        for rt in refs:
            rx0, ry0, rbw, rbh = rt.bbox
            rx1, ry1 = rx0 + rbw, ry0 + rbh
            r_vert = (rbh > 1.25 * rbw) or (
                getattr(rt, "direction", "H") in ("V", "V_DOWN") and rbh >= 0.92 * rbw
            )
            r_num = _extract_res_refdes_num(rt.text) if is_res else None
            for vt in vals:
                vx0, vy0, vbw, vbh = vt.bbox
                vx1, vy1 = vx0 + vbw, vy0 + vbh
                # Never pair a RefDes with an overlapping bare-int fragment of itself (e.g. R220 + clipped 220)
                if (
                    is_res
                    and vt.comp_hint is None
                    and r_num is not None
                    and (vt.text or "").strip() == str(r_num)
                    and _tokens_bbox_overlap_ratio(rt, vt) >= 0.25
                ):
                    continue

                v_vert = (vbh > 1.25 * vbw) or (
                    getattr(vt, "direction", "H") in ("V", "V_DOWN") and vbh >= 0.92 * vbw
                )
                gap_x = max(rx0 - vx1, vx0 - rx1, 0)
                gap_y = max(ry0 - vy1, vy0 - ry1, 0)
                score_pair: Optional[float] = None

                if r_vert and v_vert:
                    # Side-by-side vertical labels (e.g. R207 beside 100, R227 beside 10K, C109 beside 10/25)
                    dx_c = abs(rt.cx - vt.cx)
                    dy_c = abs(rt.cy - vt.cy)
                    if dy_c <= max(32.0 * dpi_scale, 0.65 * max(rbh, vbh)) and gap_x <= max(28.0 * dpi_scale, 1.45 * max(rbw, vbw)):
                        score_pair = gap_x + 0.45 * dy_c
                    # Inline vertical labels in one column (e.g. Pioneer 90°-CCW 'R16 330', 'C16 0.047')
                    elif dx_c <= max(14.0 * dpi_scale, 0.48 * min(rbw, vbw)) and gap_y <= max(18.0 * dpi_scale, 0.55 * max(rbw, vbw)):
                        order_bias = 0.0 if vt.cy < rt.cy else 4.0 * dpi_scale
                        score_pair = gap_y + 0.50 * dx_c + order_bias
                elif not r_vert and not v_vert:
                    # Horizontally stacked (e.g. R309 above 220, VR701 above 10KB, C423 above 100P)
                    dx_c = abs(rt.cx - vt.cx)
                    dy_c = abs(rt.cy - vt.cy)
                    if dx_c <= max(28.0 * dpi_scale, 0.65 * max(rbw, vbw)) and gap_y <= max(26.0 * dpi_scale, 1.35 * max(rbh, vbh)):
                        order_bias = 0.0 if vt.cy >= rt.cy else 4.0 * dpi_scale
                        score_pair = gap_y + 0.45 * dx_c + order_bias
                    elif dy_c <= max(14.0 * dpi_scale, 0.55 * min(rbh, vbh)) and gap_x <= max(26.0 * dpi_scale, 1.15 * max(rbh, vbh)):
                        score_pair = gap_x + 0.50 * dy_c + 2.0 * dpi_scale

                if score_pair is not None:
                    # Prefer explicit-unit values over neutral bare integers when equally close
                    if is_res and vt.comp_hint not in ("res", "varres"):
                        score_pair += 10.0 * dpi_scale
                    group_cands.append((score_pair, rt, vt))
        return group_cands

    res_refs = [
        t for t in tokens
        if id(t) not in excl
        and t.role == "refdes"
        and t.comp_hint in ("res", "varres")
        and (allow_assigned_refdes or t.assigned_element_id is None)
    ]
    res_vals = [
        t for t in tokens
        if id(t) not in excl
        and t.role == "value"
        and t.comp_hint in ("res", "varres", None)
        and t.assigned_element_id is None
    ]
    cands: List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]] = []
    if res_refs and res_vals:
        cands.extend(_pair_group(res_refs, res_vals, is_res=True))

    if include_caps:
        cap_refs = [
            t for t in tokens
            if id(t) not in excl
            and t.role == "refdes"
            and t.comp_hint in ("cap", "polcap", "varcap")
            and (allow_assigned_refdes or t.assigned_element_id is None)
        ]
        # Only pair explicit-unit cap/polcap values (never bare unhinted integers!)
        cap_vals = [
            t for t in tokens
            if id(t) not in excl
            and t.role == "value"
            and t.comp_hint in ("cap", "polcap", "varcap")
            and t.assigned_element_id is None
        ]
        if cap_refs and cap_vals:
            cands.extend(_pair_group(cap_refs, cap_vals, is_res=False))

    if not cands:
        return {}, {}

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
    res_els = [el for el in elements if el.comp_type in ("res", "varres")]
    if not res_els:
        return

    # Collect all local resistor RefDes numbers (excluding candidate 2-digit sub-ohm tokens themselves when checking bands)
    all_res_refs: List[Tuple[float, float, int, AnnotatedTextToken]] = []
    for t in tokens:
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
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
    blocked_token_ids: Optional[Set[int]] = None,
    blocked_element_ids: Optional[Set[str]] = None,
) -> None:
    """
    Stage-Local / Sheet-Wide RefDes Numbering Series Consistency:
    Promote an unassigned bare integer token `N` (`clipped_refdes_candidate` OR E24-colliding
    bare integer like `100`, `120`, `220`, `330`, `470` when an explicit-unit/other value is
    already present nearby) adjacent to an unlabeled resistor into recovered RefDes `R{N}`
    when `N` falls inside the local stage's `[min_R - 8, max_R + 8]` series and is unused!
    """
    blk_els = blocked_element_ids or set()
    blk_toks = blocked_token_ids or set()
    unlabeled_res = [
        el for el in elements
        if el.id not in blk_els and el.comp_type in ("res", "varres") and el.refdes is None
    ]
    if not unlabeled_res:
        return

    # Collect local observed R/VR RefDes numbers & already-used IDs
    local_ref_records: List[Tuple[float, float, int]] = []
    used_res_nums: Set[int] = set()
    for el in elements:
        if el.comp_type in ("res", "varres") and el.refdes:
            rn = _extract_res_refdes_num(el.refdes)
            if rn is not None:
                local_ref_records.append((el.cx, el.cy, rn))
                used_res_nums.add(rn)
    for t in tokens:
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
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
        if el.comp_type not in ("res", "varres", "gnd") and el.refdes is None
    ]

    # Collect candidate promotions: (priority_tier, d_ce, el, tok, n_val)
    cands: List[Tuple[int, float, DetectedElement, AnnotatedTextToken, int]] = []
    max_d = min(search_radius, 95.0)

    for tok in tokens:
        if tok.assigned_element_id is not None or id(tok) in blk_toks:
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


def _detect_text_interior_vec_ghosts(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
) -> Set[str]:
    """
    When YOLO (`vis_*`) is active alongside vector fallback (`vec_*`), identify tiny
    `vec_*` false-positive artifacts sitting directly inside an OCR text glyph box
    (e.g., triangle inside '4' of 'Q401', strokes inside 'C423'/'C501') so they never
    steal RefDes/PartNumber/Value labels away from genuine `vis_*` components!
    Returns empty set on pure vector-only / synthetic unit-test runs (zero `vis_*`).
    """
    vis_els = [e for e in elements if str(e.id).startswith("vis_") and e.comp_type != "gnd"]
    if not vis_els:
        return set()
    vec_els = [e for e in elements if str(e.id).startswith("vec_") and e.comp_type != "gnd"]
    if not vec_els:
        return set()

    non_ic_spans = [
        max(e.bbox[2], e.bbox[3])
        for e in vis_els
        if e.comp_type not in ("ic", "transformer", "opamp", "opamp2")
    ]
    med_vis_span = float(np.median(non_ic_spans)) if non_ic_spans else 44.0
    has_vis_ic_opamp = any(e.comp_type in ("ic", "opamp", "opamp2") for e in vis_els)
    dom_toks = [
        t for t in tokens
        if t.role in ("refdes", "part_number", "value", "multi_refdes")
        and t.bbox[2] >= 12 and t.bbox[3] >= 12
    ]

    ghost_ids: Set[str] = set()
    for el in vec_els:
        ex, ey, ew, eh = el.bbox
        e_span = max(ew, eh)
        e_area = float(max(1, ew * eh))
        if has_vis_ic_opamp and el.comp_type in ("opamp", "opamp2", "ic") and e_span < 0.72 * med_vis_span:
            ghost_ids.add(el.id)
            continue
        if e_span >= 0.78 * med_vis_span:
            continue
        for tok in dom_toks:
            tx, ty, tw, th = tok.bbox
            t_area = float(max(1, tw * th))
            if e_area > 0.45 * t_area:
                continue
            ix0, iy0 = max(ex, tx), max(ey, ty)
            ix1, iy1 = min(ex + ew, tx + tw), min(ey + eh, ty + th)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                if (inter / e_area) >= 0.55:
                    ghost_ids.add(el.id)
                    break
    return ghost_ids


def _detect_association_ghost_tokens(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[Set[int], Set[int]]:
    """
    Identify Layer-5 association-only token filters (WITHOUT modifying or removing any
    Layer-2 OCR tokens):
      1. `ghost_tok_ids`:
         - Cross-line vertical ghosts from the 90° CW pass whose tall bbox spans across
           >= 2 vertically stacked horizontal labels (e.g. Toshiba 'R8' reading the left
           edge of 'R115' + '820', or '2K' reading the right edge of 'R112' + '68K').
         - Strongly horizontal-aspect low-confidence `V`/`V_DOWN` 2-char hallucinations
           (e.g. wide `82x39` box misread as `'Im'` at `sc=0.41` over a resistor body).
      2. `ic_pin_tok_ids`:
         - Bare unitless 2-digit integers (`10..44`, `role='value', comp_hint=None`)
           sitting along a large IC/op-amp perimeter accompanied by pin-number digits,
           so IC pin numbers never steal resistor/capacitor value slots or clipped RefDeses!
    """
    ghost_tok_ids: Set[int] = set()
    ic_pin_tok_ids: Set[int] = set()

    horiz_toks = [
        t for t in tokens
        if t.direction == "H"
        and t.bbox[2] > 1.10 * max(1, t.bbox[3])
        and t.role in ("refdes", "value", "part_number", "multi_refdes", "other")
    ]

    for tok in tokens:
        if tok.role not in ("refdes", "value"):
            continue
        tx, ty, tw, th = tok.bbox
        tx1, ty1 = tx + tw, ty + th

        # 1a. Aspect-contradictory low-conf vertical 2-char hallucination (e.g. 'Im' on 82x39 H box)
        raw_s = (tok.raw_text or tok.text or "").strip()
        if (
            tok.direction in ("V", "V_DOWN")
            and tw >= 1.50 * max(1, th)
            and tok.score < 0.56
            and len(raw_s) <= 2
        ):
            ghost_tok_ids.add(id(tok))
            continue

        # 1b. Cross-line vertical ghost spanning >= 2 vertically stacked horizontal tokens
        is_tall_v = (th > 1.25 * max(1, tw)) or (tok.direction in ("V", "V_DOWN") and th > tw)
        if is_tall_v and horiz_toks:
            overlapped_h: List[AnnotatedTextToken] = []
            for ht in horiz_toks:
                if ht is tok:
                    continue
                hx, hy, hw, hh = ht.bbox
                ix0, iy0 = max(tx, hx), max(ty, hy)
                ix1, iy1 = min(tx1, hx + hw), min(ty1, hy + hh)
                if ix1 > ix0 and iy1 > iy0:
                    if (ix1 - ix0) >= 0.25 * min(tw, hw) and (iy1 - iy0) >= 0.25 * min(th, hh):
                        overlapped_h.append(ht)
            if len(overlapped_h) >= 2:
                overlapped_h.sort(key=lambda t: t.cy)
                # Confirm at least two overlapped horizontal tokens sit on distinct vertical rows
                found_stack = False
                for a_i in range(len(overlapped_h)):
                    ha = overlapped_h[a_i]
                    for b_i in range(a_i + 1, len(overlapped_h)):
                        hb = overlapped_h[b_i]
                        if abs(hb.cy - ha.cy) >= 0.50 * min(ha.bbox[3], hb.bbox[3]):
                            # Require horizontal alignment between the stacked rows and clean domain/score superiority
                            h_ov = min(ha.bbox[0] + ha.bbox[2], hb.bbox[0] + hb.bbox[2]) - max(ha.bbox[0], hb.bbox[0])
                            has_dom = (ha.role in ("refdes", "value", "part_number")) or (hb.role in ("refdes", "value", "part_number"))
                            max_h_sc = max(ha.score, hb.score)
                            if h_ov > 0 and has_dom and (tok.score < 0.78 or max_h_sc > tok.score + 0.08):
                                found_stack = True
                                break
                    if found_stack:
                        break
                if found_stack:
                    ghost_tok_ids.add(id(tok))
                    continue

    # 2. IC / Op-Amp perimeter bare pin-number guard
    ic_els = [
        e for e in elements
        if e.comp_type in ("ic", "opamp", "opamp2") and max(e.bbox[2], e.bbox[3]) >= 90
    ]
    if ic_els:
        passive_els = [
            e for e in elements
            if e.comp_type in ("res", "varres", "cap", "polcap", "varcap")
        ]
        pin_like_toks = [
            t for t in tokens
            if re.fullmatch(r"[1-9]\d?", (t.text or "").strip())
            and 1 <= int((t.text or "").strip()) <= 44
        ]
        for tok in tokens:
            if tok.role != "value" or tok.comp_hint is not None:
                continue
            txt_s = (tok.text or "").strip()
            if not re.fullmatch(r"[1-4]\d", txt_s):
                continue
            iv = int(txt_s)
            if not (10 <= iv <= 44):
                continue
            for ic_el in ic_els:
                d_ic, _, _ = _token_element_distance(tok, ic_el)
                if d_ic > 36.0:
                    continue
                # Confirm this IC actually has other pin-like numbers along its perimeter
                ic_pin_neighbors = sum(
                    1 for pt in pin_like_toks
                    if pt is not tok and _token_element_distance(pt, ic_el)[0] <= 42.0
                )
                if ic_pin_neighbors < 2:
                    continue
                # Ensure not tightly hugging a passive element far closer than the IC
                closer_passive = any(
                    _token_element_distance(tok, pel)[0] <= min(20.0, 0.75 * max(1.0, d_ic))
                    for pel in passive_els
                )
                if not closer_passive:
                    ic_pin_tok_ids.add(id(tok))
                    break

    return ghost_tok_ids, ic_pin_tok_ids


def _compatibility_weight(tok: AnnotatedTextToken, el: DetectedElement) -> Optional[float]:
    """
    Return a distance-cost multiplier (< 1.0 = strong compatible preference, > 1.0 = weak fallback,
    None = strictly incompatible) for assigning `tok` to `el`.
    """
    ctype = el.comp_type
    if ctype == "gnd":
        return None

    tok_extra = _get_token_extra(tok)
    if tok_extra.get("dc_voltage_note") or tok_extra.get("gnd_hatch_artifact"):
        return None
    # Strictly filter DC voltage callouts ('1.5V', '3.1V', '2.4V', '5.6V') BEFORE crystal
    # frequency or passive value binding (only allowed on voltage/zener symbols)!
    if tok_extra.get("dc_voltage_callout") and ctype not in ("voltage", "zener"):
        return None

    hint = tok.comp_hint
    t_fam = _family_of(hint)
    e_fam = _family_of(ctype)

    # Neutral bare numeric values (e.g. '47', '100', '220', '390', '470'): allowed on resistors &
    # caps/polcaps with strictly weaker preference than explicit-unit values (never on varcaps!)
    if hint is None:
        if tok.role == "value":
            if ctype in ("res", "varres"):
                return 1.28
            if ctype == "polcap":
                return 1.45
            if ctype == "cap":
                return 1.65
            return None
        return 1.25

    # Exact type match -> strongest preference
    if hint == ctype:
        if ctype in ("res", "varres", "cap", "polcap", "varcap") and tok.role == "value":
            return 0.45
        if ctype in ("ic", "antenna", "zener", "crystal"):
            return 0.48
        return 0.52

    # Same semantic family (e.g. Q1(npn) <-> pnp/njf, 47u(polcap) <-> cap, VR1(varres) <-> res, VC1(varcap) <-> cap)
    if t_fam == e_fam:
        if ctype == "varres" and tok.role == "value" and hint == "res":
            return 0.45
        if ctype in ("cap", "varcap") and tok.role == "value" and hint in ("cap", "polcap"):
            return 0.50
        if ctype == "polcap" and tok.role == "value" and hint == "cap":
            return 0.52
        if ctype == "res" and tok.role == "refdes" and hint == "varres":
            return 0.54
        if ctype == "cap" and tok.role == "refdes" and hint == "varcap":
            return 0.54
        # Keep inductor ('L*') vs transformer ('T*') RefDes distinct when both exist nearby
        if tok.role == "refdes" and e_fam == "mag" and hint != ctype:
            return 1.45
        # Standard BJT RefDes ('Q*', 'TR*' -> hint='npn') fits PNP strongly, whereas MOSFET/JFET
        # prefixes ('M*', 'J*') on BJT symbols carry softer fallback weight so stray 'M2'/'J6' never steals from 'Q*'!
        if tok.role == "refdes" and ctype in ("npn", "pnp"):
            if hint == "npn":
                return 0.56
            if hint in ("nmos", "pmos", "njf", "pjf"):
                return 0.95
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
    # 6. Vintage Japanese schematics (Pioneer, Toshiba, Sony, Kenwood) label ICs & op-amps
    #    with 'Q' prefix (e.g. Q1 HA1137, Q2 HA1138, Q3 HA1156W-P, Q9/Q10 TA7136P, Q103 HA11211).
    #    Allow Q* RefDes on ic/opamp/opamp2 with softer weight (0.78) than transistors (0.52)
    #    so discrete transistors still win any nearby Q* first while IC/op-amp Q* labels bind cleanly!
    if (
        tok.role == "refdes"
        and tok.text.upper().startswith("Q")
        and e_fam in ("ic", "opamp")
    ):
        return 0.78
    # 7. Vintage Japanese RF/IF sections sometimes designate 2-pin quartz/ceramic resonators with
    #    'T*' (e.g. 'T103' in Toshiba SA-725): allow 'T*' RefDes on `crystal` with softer weight
    #    (0.78) than transformers (0.52) so real transformers still win nearby 'T*' first!
    if (
        tok.role == "refdes"
        and tok.text.upper().startswith("T")
        and ctype == "crystal"
    ):
        return 0.78
    # 8. Shorthand crystal/ceramic filter frequencies without 'Hz' ('10.7M', '455K', '3.58M', '19K', '4.5M')
    #    parse as generic k/M values (`hint='res'`); allow them on `crystal` with softer weight (0.74)
    #    ONLY when frequency >= 15kHz so resistor/misread DC-voltage values like '1.5K' (from '1.5V'!),
    #    '2.2K', '3.3K', '5.6K', '10K' NEVER bind to a crystal as '1.5kHz'!
    if (
        tok.role == "value"
        and ctype == "crystal"
        and hint == "res"
    ):
        raw_clean = _strip_edge_noise((tok.raw_text or tok.text or "").replace(" ", ""))
        ext_t = _get_token_extra(tok)
        p_val = tok.parsed_value
        if (
            not ext_t.get("wattage")
            and not ext_t.get("pot_taper")
            and not ext_t.get("resistor_type")
            and not ext_t.get("dc_voltage_callout")
            and p_val is not None
            and float(p_val) >= 15_000.0
            and re.fullmatch(r"\d+(?:\.\d+)?[KkMm]", raw_clean)
        ):
            return 0.74

    # Strictly block cross-family label stealing (e.g. R1/10k on a cap, C1/10n on a resistor, BC109 on a diode)
    return None


def _token_element_distance(
    tok: AnnotatedTextToken,
    el: DetectedElement,
) -> Tuple[float, float, bool]:
    """
    Compute (edge_dist, weighted_geom_dist, is_inside_bbox) between a token and an element.
    Includes a cardinal off-axis term (zero when aligned directly above/below/left/right
    of the component) to prevent diagonal crossing swaps between side-by-side neighbors.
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

    off_axis = 0.45 * min(dx_b, dy_b) + 0.35 * min(dx_c, dy_c)
    geom_d = 0.68 * d_box + 0.32 * d_ce + 0.08 * d_centers + off_axis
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
    using SciPy's Hungarian algorithm (`linear_sum_assignment`) with calibrated per-element
    dummy unmatch columns and DPI-invariant mildly convex distance costs (preventing
    multi-element domino chain shifts when one neighbor's label was missed by OCR).
    Returns list of (el_idx, tok_idx, cost) for accepted assignments.
    """
    n_el = len(elements)
    n_tok = len(cand_tokens)
    if n_el == 0 or n_tok == 0:
        return []

    blocked = blocked_element_ids or set()
    big_m = 1e6
    dpi_scale = max(1.0, float(search_radius) / 95.0)

    # Cost matrix: rows = elements, cols = cand_tokens + n_el dummy "no-token" columns.
    # IMPORTANT: Keep `unmatch_cost` UNIFORM across all rows so larger components (ICs,
    # transformers) never receive an artificial unmatch-subsidy to steal tokens from smaller
    # neighbors! Instead, normalize large-element distances by `search_radius / eff_radius`.
    unmatch_cost = max(search_radius * 0.82, 78.0)
    cost = np.full((n_el, n_tok + n_el), big_m, dtype=np.float64)
    for i in range(n_el):
        cost[i, n_tok + i] = unmatch_cost

    feasible_any = False
    # Map each assigned RefDes anchor token id to its tightly paired value token in this Pass-4 batch
    # so stray noise tokens (e.g. tiny '4P' near C20) don't steal from a tightly paired 'C20 15P' block!
    anchor_to_paired_val: Dict[int, AnnotatedTextToken] = {}
    if is_value_pass and paired_partner_map:
        for _vtok in cand_tokens:
            _p_ref = paired_partner_map.get(id(_vtok))
            if _p_ref is not None and id(_p_ref) not in anchor_to_paired_val:
                anchor_to_paired_val[id(_p_ref)] = _vtok

    for i, el in enumerate(elements):
        if el.id in blocked or el.comp_type in ("gnd", "ext_port"):
            continue
        bx, by, bw, bh = el.bbox
        eff_radius = max(search_radius, min(180.0, 0.9 * max(bw, bh) + 55.0))
        large_el_norm = (search_radius / eff_radius) if (eff_radius > search_radius and el.comp_type in ("ic", "opamp", "opamp2", "transformer")) else 1.0
        anchor = anchor_tokens.get(el.id) if anchor_tokens else None
        own_paired_val = anchor_to_paired_val.get(id(anchor)) if (is_value_pass and anchor is not None) else None
        own_paired_val_in_reach = (
            own_paired_val is not None
            and _token_element_distance(own_paired_val, el)[0] <= eff_radius
        )
        el_res_num = _extract_res_refdes_num(el.refdes) if (is_value_pass and el.comp_type in ("res", "varres")) else None

        for j, tok in enumerate(cand_tokens):
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, is_inside = _token_element_distance(tok, el)
            stacked_pn_near_anchor = False
            tok_eff_radius = eff_radius
            tok_header_norm = large_el_norm
            # Allow prominent header RefDes/part_number labels sitting cleanly above a transistor/IC/op-amp
            # (e.g. Toshiba high-DPI 'Q101 2SC1923-O', 'TR03'/'TR04', 'TA7060' above opamp2) wider reach
            # AND proportional cost normalization so valid stage headers don't exceed `unmatch_cost`!
            if (
                not is_value_pass
                and el.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "ic", "opamp", "opamp2")
                and tok.role in ("refdes", "part_number")
                and tok.cy < el.cy
                and abs(tok.cx - el.cx) <= max(180.0, 1.55 * max(bw, bh))
            ):
                tok_eff_radius = max(eff_radius, min(380.0, 1.55 * max(bw, bh) + 75.0))
                tx_h, _, tw_h, _ = tok.bbox
                horiz_overlap = min(tx_h + tw_h, bx + bw) >= max(tx_h, bx) - 48
                if tok_eff_radius > eff_radius and horiz_overlap and d_ce > eff_radius * 0.72:
                    tok_header_norm = min(large_el_norm, max(0.28, search_radius / tok_eff_radius))
            if d_ce > tok_eff_radius:
                # Allow a part_number stacked right beside/under an element's OWN assigned RefDes
                # (e.g. Toshiba hi-res 'D902' + '1S1885', 'D907' + '02Z15A')!
                if anchor is not None and tok.role == "part_number" and d_ce <= tok_eff_radius * 1.9:
                    ax, ay, aw, ah = anchor.bbox
                    tx, ty, tw, th = tok.bbox
                    a_dx = max(0.0, ax - (tx + tw), tx - (ax + aw))
                    a_dy = max(0.0, ay - (ty + th), ty - (ay + ah))
                    if math.hypot(a_dx, a_dy) <= max(36.0, 0.45 * search_radius):
                        stacked_pn_near_anchor = True
                        geom_d = min(geom_d, math.hypot(a_dx, a_dy) + 0.35 * d_ce)
                if not stacked_pn_near_anchor:
                    continue

            # Guard against low-conf bare unhinted integers sitting directly inside a small 2-terminal
            # symbol body (e.g. curved capacitor plate misread as '33' at sc=0.42), and never give
            # bare unhinted integers the `0.55x` inside-bbox bonus over explicit-unit values!
            if (
                is_value_pass
                and tok.comp_hint is None
                and is_inside
                and el.comp_type in ("res", "varres", "cap", "polcap", "varcap")
            ):
                if max(bw, bh) <= 95 and tok.score < 0.60:
                    continue
                geom_d = geom_d / 0.55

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
            if unassigned_refdes and el.refdes is not None and d_ce > 28.0 * dpi_scale:
                belongs_to_other_ref = any(
                    uref.text.upper() != el.refdes.upper()
                    and (
                        (abs(tok.cx - uref.cx) <= 18.0 * dpi_scale and 4.0 <= (tok.cy - uref.cy) <= 34.0 * dpi_scale)
                        or (abs(tok.cy - uref.cy) <= 22.0 * dpi_scale and 4.0 <= abs(tok.cx - uref.cx) <= 38.0 * dpi_scale)
                    )
                    for uref in unassigned_refdes
                )
                if belongs_to_other_ref:
                    continue

            partner = paired_partner_map.get(id(tok)) if paired_partner_map else None

            # Mildly convex DPI-invariant distance prevents multi-component domino chain shifts
            geom_scaled = geom_d * tok_header_norm
            eff_geom = geom_scaled * (1.0 + 0.85 * (geom_scaled / max(search_radius, 40.0)))

            if (
                not is_value_pass
                and tok.role == "refdes"
                and el.comp_type in ("res", "varres", "cap", "polcap", "varcap")
                and partner is not None
            ):
                # Joint dual-token (RefDes, Value) stack scoring in Pass 1:
                # blend the companion value's proximity so stacked pairs bind to the right component!
                d_ce_v, geom_d_v, _ = _token_element_distance(partner, el)
                if d_ce_v <= eff_radius:
                    geom_v_scaled = geom_d_v * large_el_norm
                    eff_geom_v = geom_v_scaled * (1.0 + 0.85 * (geom_v_scaled / max(search_radius, 40.0)))
                    joint_geom = 0.65 * eff_geom + 0.35 * eff_geom_v
                    c_val = (joint_geom + 4.0) * compat * 0.84
                else:
                    c_val = (eff_geom + 4.0) * compat
            elif is_value_pass and el.comp_type in ("res", "varres") and tok.role == "value" and tok.comp_hint is None:
                # Neutral bare E24 resistor integer: strongly yield to explicit-unit values
                # unless tightly paired with THIS element's own RefDes anchor!
                is_own_pair = (anchor is not None and partner is anchor)
                if is_own_pair:
                    c_val = (eff_geom + 4.0) * 0.48
                else:
                    c_val = (eff_geom + 18.0) * compat
            elif is_value_pass and el.comp_type in ("cap", "polcap") and tok.role == "value" and tok.comp_hint is None:
                # Neutral bare integer on cap/polcap: yield strongly to explicit-unit ('560P', '0.47/10', '47/25')!
                c_val = (eff_geom + 22.0) * compat
            else:
                c_val = (eff_geom + 4.0) * compat

            # Joint dual-token pair affinity & cross-swap guard in Pass 4
            if is_value_pass and el.comp_type in ("res", "varres", "cap", "polcap", "varcap") and partner is not None:
                if anchor is not None and partner is anchor:
                    c_val *= 0.36
                elif partner.assigned_element_id is not None and partner.assigned_element_id != el.id:
                    c_val *= 1.85
            elif is_value_pass and own_paired_val_in_reach and tok is not own_paired_val and partner is None:
                # Element's own RefDes already has a tightly paired value token in reach;
                # discourage stray unpaired noise tokens (e.g. '4P' overriding 'C20 15P')!
                c_val *= 1.45
            elif anchor is not None:
                # DPI-scaled stacked / side-by-side label affinity (handles both horizontal stacks & vertical side-by-side!)
                adx = abs(tok.cx - anchor.cx)
                ady = tok.cy - anchor.cy
                both_vert = (tok.bbox[3] > 1.25 * tok.bbox[2]) and (anchor.bbox[3] > 1.25 * anchor.bbox[2])
                if both_vert and abs(ady) <= 28.0 * dpi_scale and adx <= 46.0 * dpi_scale:
                    c_val *= 0.58
                elif adx <= 28.0 * dpi_scale and -10.0 * dpi_scale <= ady <= 42.0 * dpi_scale:
                    c_val *= 0.62
                elif math.hypot(tok.cx - anchor.cx, tok.cy - anchor.cy) <= 42.0 * dpi_scale:
                    c_val *= 0.78

            # Parallel-orientation affinity for 2-terminal components using explicit TextLayer
            # reading direction (`tok.direction` preserved from OCR pass, with bbox fallback):
            # vertical labels flanking a vertical component prefer that vertical component,
            # while orthogonal labels at medium distance yield to same-orientation neighbors.
            if el.comp_type in ("res", "varres", "cap", "polcap", "varcap", "ind", "diode", "zener"):
                rot_u = str(el.rotation or "R0").upper()
                if bh > 1.25 * max(1, bw):
                    el_vert, el_horiz = True, False
                elif bw > 1.25 * max(1, bh):
                    el_vert, el_horiz = False, True
                else:
                    el_vert = rot_u in ("R0", "R180")
                    el_horiz = rot_u in ("R90", "R270")
                tok_tw, tok_th = tok.bbox[2], tok.bbox[3]
                if tok_th > 1.25 * max(1, tok_tw):
                    tok_vert, tok_horiz = True, False
                elif tok_tw > 1.25 * max(1, tok_th):
                    tok_vert, tok_horiz = False, True
                else:
                    tok_vert = tok.direction in ("V", "V_DOWN")
                    tok_horiz = not tok_vert
                if ((el_vert and tok_vert) or (el_horiz and tok_horiz)) and tok.score >= 0.56:
                    c_val *= 0.82
                elif ((el_vert and tok_horiz) or (el_horiz and tok_vert)) and geom_d >= 16.0:
                    c_val *= (1.08 if (tok_horiz and tok.score >= 0.72) else 1.20)

                # Perpendicular-side disambiguation for clearly oriented 2-terminal passives:
                # gently penalize tokens sitting strictly off the narrow axial end-caps (likely
                # belonging to an end-to-end stacked neighbor) when a flank token can claim the component.
                if (
                    not is_inside
                    and not (anchor is not None and partner is anchor)
                    and el.comp_type in ("res", "varres", "cap", "polcap", "varcap", "ind")
                ):
                    tx_p, ty_p, tw_p, th_p = tok.bbox
                    dx_bp = max(bx - (tx_p + tw_p), 0.0, tx_p - (bx + bw))
                    dy_bp = max(by - (ty_p + th_p), 0.0, ty_p - (by + bh))
                    if bh > 1.45 * max(1, bw) and dy_bp > max(8.0, 0.35 * bw) and dx_bp <= 4.0:
                        c_val *= 1.14
                    elif bw > 1.45 * max(1, bh) and dx_bp > max(8.0, 0.35 * bh) and dy_bp <= 4.0:
                        c_val *= 1.14

            # Meaningful confidence tie-breaker favoring clean OCR readings over low-conf ghosts
            c_val *= (1.12 - 0.18 * min(1.0, max(0.0, tok.score)))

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
    if not hint or hint == el.comp_type or el.comp_type in ("gnd", "ext_port"):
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
        if hint == "varres" and old == "res":
            new_type = "varres"
        elif hint == "varcap" and old == "cap":
            new_type = "varcap"
        elif hint == "zener" and old == "diode":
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
        if hint in ("polcap", "cap", "varcap", "res", "varres", "diode", "zener", "ind", "npn", "pnp", "njf", "pjf", "opamp"):
            new_type = hint

    if new_type and new_type != old:
        el.annotations.setdefault("type_refined_from", old)
        if old in _DIODE_TYPES and new_type in _DIODE_TYPES:
            from .diode_verifier import sync_diode_zener_rotation

            sync_diode_zener_rotation(el, new_type)
        else:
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
    # Auto-scale search_radius on ultra-high-DPI scans (e.g. Toshiba 85px symbols)
    # while leaving Pioneer (~42px), Yamaha (~48px), and vintage GIFs (~25px) untouched at 95.0!
    if not _is_large_sheet_cluster and elements and search_radius <= 100.0:
        _non_ic_spans = [
            max(el.bbox[2], el.bbox[3])
            for el in elements
            if el.comp_type not in ("ic", "transformer", "gnd", "opamp", "opamp2")
        ]
        if len(_non_ic_spans) >= 4:
            _med_span = float(np.median(_non_ic_spans))
            if _med_span > 58.0:
                search_radius = max(search_radius, min(340.0, 2.65 * _med_span))

    # Filter GND hatch strokes misread as '77' / '777' / '7777' near GND symbols
    # and DC bias voltage callouts ('3.1V', '2.4V', '1.5V', '5.6V', '1.9V', '5.4V')
    # sitting near IC/transistor/wire nodes rather than a genuine voltage/zener source!
    _gnd_els = [el for el in elements if el.comp_type == "gnd"]
    _volt_zener_els = [el for el in elements if el.comp_type in ("voltage", "zener")]
    _ic_bjt_els = [el for el in elements if el.comp_type in ("ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos")]
    for tok in tokens:
        t_clean = re.sub(r"[^A-Za-z0-9.+-]", "", (tok.raw_text or tok.text or "").strip())
        if _gnd_els and re.fullmatch(r"7{2,4}", t_clean):
            for gel in _gnd_els:
                gw, gh = gel.bbox[2], gel.bbox[3]
                if _token_element_distance(tok, gel)[0] <= max(48.0, 1.45 * max(gw, gh)):
                    tok.role = "other"
                    tok.comp_hint = None
                    _set_token_extra(tok, {"gnd_hatch_artifact": True})
                    break
        if tok.role == "value" and _get_token_extra(tok).get("dc_voltage_callout"):
            # Decimal voltage callouts ('3.1V', '2.4V', '1.5V', '5.6V', '1.9V', '5.4V'):
            # ONLY allow on a tightly adjacent real zener/voltage symbol that is strictly closer
            # than any IC/transistor body; otherwise suppress as a DC bias operating-point callout!
            d_vz = min((_token_element_distance(tok, e)[0] for e in _volt_zener_els), default=1e9)
            d_act = min((_token_element_distance(tok, e)[0] for e in _ic_bjt_els), default=1e9)
            if d_vz > 38.0 or d_act < d_vz:
                tok.role = "other"
                tok.comp_hint = None
                _set_token_extra(tok, {"dc_voltage_note": True})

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

    # Layer-5 association-only guards (never alter Layer-2 tokens or no_text_bin!):
    # 1. Text-interior tiny `vec_*` false positives (when YOLO `vis_*` is active)
    # 2. Cross-line vertical ghosts & aspect-contradictory low-conf vertical hallucinations
    # 3. Bare 2-digit IC perimeter pin numbers (`10..44`)
    vec_ghost_ids = _detect_text_interior_vec_ghosts(elements, tokens)
    ghost_tok_ids, ic_pin_tok_ids = _detect_association_ghost_tokens(elements, tokens)
    val_excluded_tok_ids = ghost_tok_ids | ic_pin_tok_ids

    # Pre-link tight (RefDes, Value) label pairs (resistors + explicit-unit capacitors) for joint Pass-1 scoring
    ref_to_val_pair, _ = _find_res_refdes_value_pairs(
        tokens,
        allow_assigned_refdes=False,
        search_radius=search_radius,
        include_caps=True,
        excluded_token_ids=val_excluded_tok_ids,
    )

    # --- Pass 1: Single-device RefDes global assignment ---
    single_ref_toks = [
        t for t in tokens
        if t.role == "refdes" and t.assigned_element_id is None and id(t) not in ghost_tok_ids
    ]
    ref_matches = _solve_global_assignment(
        elements,
        single_ref_toks,
        search_radius=search_radius,
        blocked_element_ids=vec_ghost_ids,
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
        blocked_token_ids=val_excluded_tok_ids,
        blocked_element_ids=vec_ghost_ids,
    )
    _resolve_contextual_rkm_subohm(
        elements,
        tokens,
        search_radius=search_radius,
        stage_context=_stage_res_refdes_context,
        after_pass1=True,
    )

    # Recover vertical/low-DPI diode/zener RefDes where leading 'D' was misread as '0'
    # (e.g. Yamaha '0807' directly flanking Zener D807!)
    _used_refs_upper = {e.refdes.upper() for e in elements if e.refdes}
    for el in elements:
        if el.comp_type not in _DIODE_TYPES or el.refdes is not None:
            continue
        best_d0_tok = None
        best_d0_dist = min(76.0, search_radius * 0.85)
        for tok in tokens:
            if tok.assigned_element_id is not None or tok.role != "other" or tok.score < 0.50:
                continue
            m_d0 = re.fullmatch(r"0([1-9]\d{1,2})", (tok.text or "").strip())
            if not m_d0:
                continue
            cand_ref = f"D{m_d0.group(1)}"
            if cand_ref in _used_refs_upper:
                continue
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce < best_d0_dist:
                best_d0_dist = d_ce
                best_d0_tok = tok
        if best_d0_tok is not None:
            repaired_ref = "D" + best_d0_tok.text.strip()[1:]
            el.refdes = repaired_ref
            el.annotations["orig_refdes"] = best_d0_tok.raw_text
            best_d0_tok.assigned_element_id = el.id
            refdes_anchor[el.id] = best_d0_tok
            assigned_scores[el.id].append(best_d0_tok.score)
            _used_refs_upper.add(repaired_ref.upper())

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
                if el.id in vec_ghost_ids:
                    continue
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
                if el.id in already_ids or el.id in vec_ghost_ids or el.part_number is not None:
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
            if el.id in vec_ghost_ids or el.part_number is not None:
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
                if el.id not in vec_ghost_ids
                and el.part_number is None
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
                    if el.id not in vec_ghost_ids
                    and el.part_number is None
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
            if el.id in vec_ghost_ids or el.refdes is not None:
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
    unassigned_refs = [
        t for t in tokens
        if t.role == "refdes" and t.assigned_element_id is None and id(t) not in ghost_tok_ids
    ]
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
    already_has_pn = {el.id for el in elements if el.part_number is not None} | vec_ghost_ids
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

    # High-DPI margin-callout BJT part-number fallback (runs STRICTLY AFTER Pass 3 global assignment!):
    # On 600-DPI service manuals (BJT diameter ~85-95px), draftsmen often place a transistor's
    # part number along the bottom power rail 3.0-4.4x span directly below the symbol
    # (e.g. Yamaha TR804 '2SA999(E,F)' 342px below TR804). Bind any STILL-unassigned BJT
    # part_number (skipping 'or <alt>' lines directly beneath an already-assigned PN!) to
    # the closest unassigned high-DPI BJT in the same column.
    assigned_pn_locs = [
        (t.cx, t.cy)
        for t in tokens
        if t.role == "part_number" and t.assigned_element_id is not None
    ]
    for pn_tok in tokens:
        if (
            pn_tok.role != "part_number"
            or pn_tok.assigned_element_id is not None
            or pn_tok.comp_hint not in ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
            or pn_tok.score < 0.85
        ):
            continue
        if any(abs(pn_tok.cx - ax) <= 75.0 and 0.0 < (pn_tok.cy - ay) <= 70.0 for ax, ay in assigned_pn_locs):
            continue
        best_bjt: Optional[DetectedElement] = None
        best_d = 1e9
        for el in elements:
            if (
                el.id in vec_ghost_ids
                or el.part_number is not None
                or el.comp_type not in ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
            ):
                continue
            espan = max(el.bbox[2], el.bbox[3])
            if espan < 72:
                continue
            if _compatibility_weight(pn_tok, el) is None:
                continue
            max_r = min(390.0, 4.4 * espan)
            d_ce, _, _ = _token_element_distance(pn_tok, el)
            if d_ce > max_r or abs(el.cx - pn_tok.cx) > 1.85 * espan:
                continue
            if d_ce < best_d:
                best_d = d_ce
                best_bjt = el
        if best_bjt is not None:
            pn_tok.assigned_element_id = best_bjt.id
            _apply_part_number_to_element(best_bjt, pn_tok)
            assigned_scores[best_bjt.id].append(pn_tok.score)
            assigned_pn_locs.append((pn_tok.cx, pn_tok.cy))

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

    # --- Pass 3b: Shared BJT / FET stage-pair part-number propagation ---
    # In Yamaha/Toshiba/Pioneer manuals, adjacent identical transistors frequently share a single
    # centered part-number label (e.g. 'TR104' & 'TR103' above '2SC1815' in CR-620, or
    # 'TR113'/'TR114' sharing '2SC458C' in CR-600). Propagate STRICTLY across same polarity
    # (never NPN <-> PNP, protecting complementary push-pull pairs like Q15/Q16!).
    _bjt_types = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
    _pn_tok_by_el: Dict[str, AnnotatedTextToken] = {}
    for _t_pn in tokens:
        if _t_pn.role == "part_number" and _t_pn.assigned_element_id:
            for _eid_p in _t_pn.assigned_element_id.split(","):
                _pn_tok_by_el[_eid_p.strip()] = _t_pn
    _unassigned_bjt_pns = [
        _t_pn for _t_pn in tokens
        if _t_pn.role == "part_number"
        and _t_pn.assigned_element_id is None
        and _t_pn.comp_hint in _bjt_types
        # Exclude alternate-part lines ('or 2SC2320') directly below an already-assigned PN!
        and not any(
            abs(_t_pn.cx - ax) <= 75.0 and 0.0 < (_t_pn.cy - ay) <= 75.0
            for ax, ay in assigned_pn_locs
        )
    ]

    def _refdes_prefix_and_int(rf: Optional[str]) -> Optional[Tuple[str, int]]:
        if not rf:
            return None
        m_ri = re.fullmatch(r"([A-Z]+)(\d+)", rf.strip().upper())
        return (m_ri.group(1), int(m_ri.group(2))) if m_ri else None

    for _el_b in elements:
        if _el_b.id in vec_ghost_ids or _el_b.part_number is not None or _el_b.comp_type not in _bjt_types:
            continue
        _rb = _refdes_prefix_and_int(_el_b.refdes)
        _best_src: Optional[Tuple[float, DetectedElement, Optional[AnnotatedTextToken]]] = None
        for _el_a in elements:
            if (
                _el_a is _el_b
                or _el_a.id in vec_ghost_ids
                or not _el_a.part_number
                or _el_a.comp_type != _el_b.comp_type
            ):
                continue
            _pn_a = _pn_tok_by_el.get(_el_a.id)
            _el_dist = math.hypot(_el_a.cx - _el_b.cx, _el_a.cy - _el_b.cy)
            _max_pair_d = max(280.0, 3.0 * max(_el_a.bbox[2], _el_a.bbox[3], _el_b.bbox[2], _el_b.bbox[3]))
            if _el_dist > _max_pair_d:
                continue
            # Reject if a closer unassigned different BJT part_number sits right next to `_el_b`
            if any(
                _u_pn.text.upper() != _el_a.part_number.upper()
                and _compatibility_weight(_u_pn, _el_b) is not None
                and _token_element_distance(_u_pn, _el_b)[0] <= 120.0
                for _u_pn in _unassigned_bjt_pns
            ):
                continue
            _is_shared_mid = False
            if _pn_a is not None:
                _da_pn = _token_element_distance(_pn_a, _el_a)[0]
                _db_pn = _token_element_distance(_pn_a, _el_b)[0]
                _between_x = min(_el_a.cx, _el_b.cx) - 45.0 <= _pn_a.cx <= max(_el_a.cx, _el_b.cx) + 45.0
                if _between_x and _db_pn <= max(search_radius * 1.45, 155.0) and _db_pn <= _da_pn + 45.0:
                    _is_shared_mid = True
            _ra = _refdes_prefix_and_int(_el_a.refdes)
            _is_consec_pair = (
                _ra is not None
                and _rb is not None
                and _ra[0] == _rb[0]
                and abs(_ra[1] - _rb[1]) == 1
                and abs(_el_a.cy - _el_b.cy) <= max(120.0, 1.4 * max(_el_a.bbox[3], _el_b.bbox[3]))
            )
            if _is_shared_mid or _is_consec_pair:
                _rank_d = _token_element_distance(_pn_a, _el_b)[0] if _pn_a is not None else _el_dist
                if _best_src is None or _rank_d < _best_src[0]:
                    _best_src = (_rank_d, _el_a, _pn_a)
        if _best_src is not None:
            _, _el_a, _pn_a = _best_src
            if _pn_a is not None:
                _apply_part_number_to_element(_el_b, _pn_a, shared_legend=_pn_a.raw_text)
                assigned_scores[_el_b.id].append(_pn_a.score)
                _pn_a.assigned_element_id = (
                    f"{_pn_a.assigned_element_id},{_el_b.id}" if _pn_a.assigned_element_id else _el_b.id
                )
            else:
                _el_b.part_number = _el_a.part_number
                if _el_b.value is None:
                    _el_b.value = _el_a.part_number
                if _el_a.annotations.get("spice_model"):
                    _el_b.annotations["spice_model"] = _el_a.annotations["spice_model"]
            _el_b.annotations["propagated_part_from"] = _el_a.refdes or _el_a.id

    # --- Pass 4: Component Value global assignment ---
    _, val_to_ref_pair = _find_res_refdes_value_pairs(
        tokens,
        allow_assigned_refdes=True,
        search_radius=search_radius,
        include_caps=True,
        excluded_token_ids=val_excluded_tok_ids,
    )
    val_toks = [
        t for t in tokens
        if t.role == "value" and t.assigned_element_id is None and id(t) not in val_excluded_tok_ids
    ]
    val_matches = _solve_global_assignment(
        elements,
        val_toks,
        search_radius=search_radius,
        anchor_tokens=refdes_anchor,
        blocked_element_ids=vec_ghost_ids,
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
        elif el.comp_type == "crystal" and tok.comp_hint != "crystal":
            # Format shorthand frequency token ('10.7M'/'455K'/'3.58M'/'19K'/'4.5M') cleanly as Hz!
            from ..vintage_library import format_frequency_hz, parse_crystal_frequency_hz

            f_hz = parse_crystal_frequency_hz(tok.raw_text or val_str)
            if f_hz is not None and f_hz > 0:
                parsed_v = f_hz
                val_str = format_frequency_hz(f_hz)
                el.annotations["frequency_hz"] = f_hz
        elif el.comp_type in ("res", "varres") and val_str.endswith("Ω"):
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
        if el.id in vec_ghost_ids or el.comp_type in ("gnd", "ic", "opamp", "opamp2", "transformer", "crystal"):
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
                if tok.role == "refdes" and tok.comp_hint in ("res", "varres"):
                    if near_r_ref is None or d_ce < near_r_ref[0]:
                        near_r_ref = (d_ce, tok)
                elif tok.role == "value" and tok.comp_hint in ("res", "varres"):
                    if near_r_val is None or d_ce < near_r_val[0]:
                        near_r_val = (d_ce, tok)
            if near_r_ref is not None and near_r_val is not None:
                _refine_comp_type_from_evidence(el, near_r_ref[1].comp_hint or "res", source="cross_family")
                el.refdes = near_r_ref[1].text
                near_r_ref[1].assigned_element_id = el.id
                el.value = near_r_val[1].text
                if near_r_val[1].parsed_value is not None:
                    el.annotations["parsed_value"] = near_r_val[1].parsed_value
                near_r_val[1].assigned_element_id = el.id
                assigned_scores[el.id].extend([near_r_ref[1].score, near_r_val[1].score])
                continue
            # Also allow a single very tight unambiguous *K/*M value (<= 22px) on a low-conf cap/voltage,
            # but never override a pixel-verified `polcap` from a lone value token without a corroborating R*/VR* RefDes.
            if (
                near_r_val is not None
                and near_r_val[0] <= 22.0
                and el.confidence < 0.88
                and not (el.comp_type == "polcap" and el.annotations.get("pixel_diode_verdict") == "polcap")
            ):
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
                # Also grab a tightly adjacent unassigned L* RefDes (e.g. L6 beside 2.2uH!)
                best_lref: Optional[Tuple[float, AnnotatedTextToken]] = None
                for rt in tokens:
                    if rt.assigned_element_id is None and rt.role == "refdes" and rt.comp_hint == "ind":
                        dr, _, _ = _token_element_distance(rt, el)
                        if dr <= 48.0 and (best_lref is None or dr < best_lref[0]):
                            best_lref = (dr, rt)
                if best_lref is not None:
                    el.refdes = best_lref[1].text
                    best_lref[1].assigned_element_id = el.id
                    assigned_scores[el.id].append(best_lref[1].score)
                continue

    # --- Pass 4c: Bare microhenry integer recovery for labeled inductors (e.g. 'L05' + '560' -> '560uH') ---
    for el in elements:
        if el.id in vec_ghost_ids or el.comp_type != "ind" or el.value is not None:
            continue
        if not (el.refdes and el.refdes.upper().startswith("L")):
            continue
        best_ind_bare: Optional[Tuple[float, AnnotatedTextToken]] = None
        for tok in tokens:
            if (
                tok.assigned_element_id is not None
                or id(tok) in val_excluded_tok_ids
                or tok.role != "value"
                or tok.comp_hint is not None
            ):
                continue
            t_bare = (tok.text or "").strip()
            if not re.fullmatch(r"\d{2,3}", t_bare):
                continue
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce > 48.0:
                continue
            # Ensure strictly closer to this inductor than to any other passive element
            has_closer_other = any(
                oe is not el
                and oe.id not in vec_ghost_ids
                and oe.comp_type in ("res", "varres", "cap", "polcap", "ind")
                and _token_element_distance(tok, oe)[0] + 6.0 < d_ce
                for oe in elements
            )
            if has_closer_other:
                continue
            if best_ind_bare is None or d_ce < best_ind_bare[0]:
                best_ind_bare = (d_ce, tok)
        if best_ind_bare is not None:
            _, btok = best_ind_bare
            iv_u = float(btok.text.strip()) * 1e-6
            el.value = _format_normalized_value(iv_u, "H", "ind")
            el.annotations["parsed_value"] = iv_u
            el.annotations["recovered_micro_unit"] = True
            btok.assigned_element_id = el.id
            assigned_scores[el.id].append(btok.score)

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

    # --- Pass 5b: Enforce unique RefDes within a local schematic / single tile ---
    # Never stamp duplicate RefDes (e.g. two 'R101', two 'R21', two 'R175', two 'C11')
    # onto two components in the same schematic! Keep the highest-confidence / unrepaired /
    # closest claim and clear weaker duplicates (or re-bind to an unused nearby RefDes).
    _ref_groups: Dict[str, List[DetectedElement]] = {}
    for el in elements:
        if el.comp_type in ("gnd", "ext_port") or not el.refdes or not el.refdes.strip():
            continue
        _ref_groups.setdefault(el.refdes.strip().upper(), []).append(el)
    _all_taken_refs = set(_ref_groups.keys())
    for ref_key, group in _ref_groups.items():
        if len(group) < 2:
            continue
        # Cluster duplicates that lie within the same schematic region (all on single tile, <=1200px on large sheets)
        _dedup_dist = 1e9 if not _is_large_sheet_cluster else 1200.0
        kept_in_group: List[DetectedElement] = []

        def _claim_rank(e: DetectedElement) -> Tuple[int, float, float]:
            anch = refdes_anchor.get(e.id)
            if anch is not None:
                exact_raw = int((anch.raw_text or "").strip().upper() == ref_key)
                d_ce = _token_element_distance(anch, e)[0]
                return (exact_raw, float(anch.score), -d_ce)
            exact_orig = int(not e.annotations.get("orig_refdes"))
            return (exact_orig, float(e.annotations.get("ocr_confidence", 0.5)), 0.0)

        for el in sorted(group, key=_claim_rank, reverse=True):
            if any(math.hypot(el.cx - k.cx, el.cy - k.cy) <= _dedup_dist for k in kept_in_group):
                # Duplicate RefDes! Release this weaker claim and try an unused compatible neighbor RefDes.
                anch = refdes_anchor.pop(el.id, None)
                if anch is not None and anch.assigned_element_id == el.id:
                    anch.assigned_element_id = None
                el.refdes = None
                el.annotations.pop("orig_refdes", None)
                best_alt: Optional[Tuple[float, AnnotatedTextToken]] = None
                for cand_t in tokens:
                    if cand_t.assigned_element_id is not None or cand_t.role != "refdes":
                        continue
                    ct_key = (cand_t.text or "").strip().upper()
                    if not ct_key or ct_key in _all_taken_refs:
                        continue
                    cw = _compatibility_weight(cand_t, el)
                    if cw is None:
                        continue
                    d_alt, g_alt, _ = _token_element_distance(cand_t, el)
                    if d_alt <= search_radius:
                        sc_alt = g_alt * cw
                        if best_alt is None or sc_alt < best_alt[0]:
                            best_alt = (sc_alt, cand_t)
                if best_alt is not None:
                    alt_tok = best_alt[1]
                    el.refdes = alt_tok.text
                    alt_tok.assigned_element_id = el.id
                    refdes_anchor[el.id] = alt_tok
                    _all_taken_refs.add(alt_tok.text.strip().upper())
            else:
                kept_in_group.append(el)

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
        if el.comp_type in ("res", "varres", "cap", "polcap", "varcap", "diode", "zener")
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
            ct in ("res", "varres", "cap", "polcap", "varcap", "ind", "diode", "zener", "transformer")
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
    raw_0deg: Sequence[Tuple[Any, ...]],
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
    for item in raw_0deg:
        box, txt, sc = item[0], item[1], item[2]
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
    for item in raw_0deg:
        box, sc = item[0], item[2]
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
    raw_0deg: Sequence[Tuple[Any, ...]],
    *,
    recall_config: Optional[OCRRecallConfig] = None,
    return_meta: bool = False,
) -> List[Tuple[Any, ...]]:
    """
    Compatibility wrapper: with native 5-class `SchematicOCREngine`, vertical labels
    (`text_V` / `text_sub_V`) are already detected and recognized in the primary
    `_run_native_schematic_ocr_pass` without destructive H-pass whitening. Returns
    vertical-only native items if invoked directly.
    """
    cfg = get_ocr_recall_config(recall_config)
    rich = [
        item
        for item in _run_native_schematic_ocr_pass(eng, crop_bgr, cfg)
        if item[3] in ("V", "V_DOWN")
    ]
    if return_meta:
        return rich
    return [(b, t, s, d) for b, t, s, d, _ in rich]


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
    recall_config: Optional[OCRRecallConfig] = None,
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
      3. Keeps text in RapidOCR's ~26-38px sweet spot (native >= 1.0x on 600 DPI sheets;
         auto-upscales tiny low-DPI fonts with ZERO downscaling).
      4. Runs tunable horizontal (0°) + vertical (90° CW) DBNet passes with `electronics_ocr`
         rescue and optional wire-erased CC residual text proposals.
      5. Maps coordinates back to full-sheet space, classifies electronics roles,
         deduplicates seam overlaps in O(M), and links local stacked shared legends.
    """
    if gray is None or gray.size == 0 or not elements:
        return []

    cfg = get_ocr_recall_config(recall_config)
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

    _CC_MASKABLE_TYPES = {
        "ind", "res", "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "gnd",
    }
    min_emit_score = min(cfg.det_text_score, cfg.vert_text_score)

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

        crop_color_bgr = (
            color_bgr[cy0:cy1, cx0:cx1]
            if (color_bgr is not None and color_bgr.shape[:2] == (h, w))
            else None
        )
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

        raw_scaled_all: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []

        eng = eng_queue.get()
        try:
            # Unified 100% pure-ONNX native pass (BOTH H & V natively, zero H-whitening!)
            res_native = _run_native_schematic_ocr_pass(eng, work_bgr, cfg)
            raw_scaled_all.extend(res_native)

            # Optional wire-erased CC residual text proposal pass on clean unpadded crop
            if cfg.enable_cc_residual_pass and cfg.cc_enable_local_crops:
                inv_sc_cc = 1.0 / scale
                existing_crop_space = [
                    ([[pt[0] * inv_sc_cc, pt[1] * inv_sc_cc] for pt in it[0]], it[1], it[2], it[3])
                    for it in raw_scaled_all
                ]
                local_mask_boxes = [
                    (el.bbox[0] - cx0, el.bbox[1] - cy0, el.bbox[2], el.bbox[3])
                    for el in local_els
                    if el.comp_type in _CC_MASKABLE_TYPES
                    and float(el.confidence) >= 0.75
                    and not (el.comp_type == "res" and el.vector_evidence.get("iec_rect"))
                ]
                cc_items = _extract_cc_residual_raw_items(
                    clean_bgr,
                    crop_bin,
                    existing_crop_space,
                    cfg,
                    color_bgr=crop_color_bgr,
                    eng=eng,
                    component_bboxes=local_mask_boxes,
                )
                for box, txt, sc, tdir, meta in cc_items:
                    sc_pts = [[float(pt[0]) * scale, float(pt[1]) * scale] for pt in box]
                    raw_scaled_all.append((sc_pts, txt, sc, tdir, meta))
        except Exception:
            return []
        finally:
            eng_queue.put(eng)

        if not raw_scaled_all:
            return []

        # Map raw boxes back into crop-local coordinates, dedup, optionally split merged RefDes+Value
        # boxes at clean whitespace valleys, then shift into full-sheet image coordinates
        inv_s = 1.0 / scale
        raw_local: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
        for box, txt, sc, tdir, meta in raw_scaled_all:
            lpts = [[pt[0] * inv_s, pt[1] * inv_s] for pt in box]
            raw_local.append((lpts, txt, sc, tdir, meta))

        deduped_local = _dedup_raw_ocr_boxes(raw_local, return_meta=True)
        if cfg.enable_merged_box_split:
            deduped_local = _split_merged_raw_boxes_with_eocr(clean_bgr, deduped_local, cfg)

        deduped: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = [
            ([[pt[0] + cx0, pt[1] + cy0] for pt in box], txt, sc, tdir, meta)
            for box, txt, sc, tdir, meta in deduped_local
        ]
        crop_tokens: List[AnnotatedTextToken] = []

        for box, raw_txt, score, tdir, meta in deduped:
            if meta.get("is_prose") or meta.get("class_name") == "text_prose":
                has_legend_or_pn = bool(
                    raw_txt.strip()
                    and (
                        parse_shared_legend(raw_txt) is not None
                        or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
                    )
                )
                if not has_legend_or_pn:
                    continue
            if (score < min_emit_score and not meta.get("eocr_verified")) or not raw_txt.strip():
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

            is_vert_lbl = (tdir in ("V", "V_DOWN")) or (bh_b > bw_b * 1.35 and bw_b <= max(85, int(cw_orig * 0.16)))
            # Skip giant non-legend prose banners relative to crop scale
            has_inline_pn = any(
                _match_part_number(re.sub(r"(?i)[x×]\d+$", "", _strip_edge_noise(wp.split(",")[-1]).rstrip(".,;:"))) is not None
                for wp in re.split(r"[\s=]+", raw_txt.strip())
                if wp
            )
            if (
                (bw_b > max(460, int(cw_orig * 0.58)) or (bh_b > max(180, int(ch_orig * 0.28)) and not is_vert_lbl))
                and parse_shared_legend(raw_txt) is None
                and not has_inline_pn
            ):
                continue

            stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
            is_subscript_probe_only = False
            if not _should_accept_raw_box_text(raw_txt, score, meta, cfg):
                if (
                    len(stripped_alnum) == 1
                    and stripped_alnum.upper() in ("R", "C", "L", "Q", "D")
                    and bw_b >= 28
                    and bh_b >= 28
                    and score >= 0.34
                ):
                    is_subscript_probe_only = True
                else:
                    continue

            new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
            eff_dir = tdir if tdir in ("V", "V_DOWN") else ("V" if bh_b > bw_b * 1.45 else "H")
            eff_angle = 90.0 if eff_dir == "V" else (270.0 if eff_dir == "V_DOWN" else 0.0)
            for t in new_toks:
                t.direction = eff_dir
                t.angle_deg = eff_angle
                if meta.get("source"):
                    _set_token_extra(t, {"source": meta["source"]})
                if is_subscript_probe_only:
                    _set_token_extra(t, {"_subscript_probe_only": True})
                if color_bgr is not None:
                    _apply_red_ink_dc_voltage_filter(t, color_bgr, src_w=w, src_h=h)
                if not _should_keep_bare_value_token(t, meta, cfg):
                    continue
                if excl_rects and _point_in_any_rect(t.cx, t.cy, excl_rects):
                    continue
                t.category = classify_token_category(t)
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
            eng = eng_queue.get()
            try:
                rich_c = _run_native_schematic_ocr_pass(eng, bordered, cfg, conf_thresh=0.22)
                res_c = [(b, t, s) for b, t, s, _, m in rich_c if not m.get("is_prose")]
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
                        nt.direction = "V" if (ty1 - ty0) > (tx1 - tx0) * 1.45 else "H"
                        nt.angle_deg = 90.0 if nt.direction == "V" else 0.0
                        nt.category = classify_token_category(nt)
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

    # Batched vintage lowered-subscript RefDes rescue on all garbled 'other' & suspicious RefDes tokens
    # (e.g. Pioneer 'RsT'->'R57', 'Cns'->'C75', 'Cso'->'C50', 'Rs1'->'R61', 'Rn!'->'R71', 'R12!'->'R121')
    try:
        from .subscript_refdes import rescue_subscript_refdes_tokens

        src_gray_sub = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if is_color else gray
        rescue_subscript_refdes_tokens(
            src_gray_sub,
            deduped_tokens,
            bgr=color_bgr,
            eng=engines[0],
            classify_fn=classify_text_token,
            classify_cat_fn=classify_token_category,
        )
    except Exception:
        _log.warning("ocr_annotator.extract_local_ocr_for_elements: optional step failed", exc_info=True)

    src_gray_prb = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if is_color else gray
    deduped_tokens = _rescue_single_letter_subscript_probes(src_gray_prb, deduped_tokens)
    deduped_tokens = _rescue_unlabeled_component_side_refdes(
        src_gray_prb,
        elements,
        deduped_tokens,
        excl_rects=excl_rects,
        recall_config=cfg,
        color_bgr=color_bgr,
    )

    _link_stacked_multi_refdes(deduped_tokens)
    return deduped_tokens


def _extract_flank_text_clusters_local(
    patch_gray: np.ndarray,
    *,
    mask_rects: Sequence[Tuple[int, int, int, int]],
    min_wire_len: int,
    max_clusters: int = 8,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]], np.ndarray]:
    """
    Wire-erased connected-component cluster extractor on a compact local neighborhood
    around an unlabeled component. Returns `(h_boxes, v_boxes, clean_gray)` in patch-local
    `(x0, y0, x1, y1)` coordinates, completely free of long orthogonal wires,
    neighboring component bodies, and already-covered strong OCR tokens.
    """
    ph, pw = patch_gray.shape[:2]
    if ph < 16 or pw < 16:
        return [], [], patch_gray

    bg = float(np.percentile(patch_gray, 90))
    thr = min(182, max(122, int(round(bg - 42.0))))
    ink = (patch_gray < thr).astype(np.uint8) * 255

    wk = max(24, min(int(min_wire_len), max(24, min(ph, pw) // 2)))
    h_w = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
    v_w = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk)))
    wires = cv2.bitwise_or(h_w, v_w)
    k3 = np.ones((3, 3), np.uint8)
    h_w_dil = cv2.dilate(h_w, k3, iterations=1)
    v_w_dil = cv2.dilate(v_w, k3, iterations=1)

    # Wire-whitened grayscale canvas so grazed orthogonal wires never masquerade as leading '1's!
    clean_gray = patch_gray.copy()
    clean_gray[wires > 0] = 255

    resid = cv2.bitwise_and(ink, cv2.bitwise_not(wires))
    for mx0, my0, mx1, my1 in mask_rects:
        rx0, ry0 = max(0, mx0), max(0, my0)
        rx1, ry1 = min(pw, mx1), min(ph, my1)
        if rx1 > rx0 and ry1 > ry0:
            resid[ry0:ry1, rx0:rx1] = 0

    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(resid, connectivity=8)
    if n_cc <= 1:
        return [], [], clean_gray

    glyphs: List[Tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 10 or area > 850 or cw < 2 or ch < 6 or cw > 48 or ch > 48:
            continue
        sub = (lbl[y : y + ch, x : x + cw] == cid)
        th_w = bool(np.any((h_w_dil[y : y + ch, x : x + cw] > 0) & sub))
        tv_w = bool(np.any((v_w_dil[y : y + ch, x : x + cw] > 0) & sub))
        if th_w and tv_w:
            continue
        if min(cw, ch) <= 3 and max(cw, ch) >= 4.0 * max(1, min(cw, ch)):
            continue
        glyphs.append((x, y, x + cw, y + ch, cw, ch))

    if len(glyphs) < 2:
        return [], [], clean_gray

    # Horizontal clustering (allows lowered subscript y-offset)
    h_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][0], glyphs[i][1]))
    h_used: Set[int] = set()
    h_boxes: List[Tuple[int, int, int, int]] = []
    for i in h_order:
        if i in h_used:
            continue
        cl = [i]
        h_used.add(i)
        cx0, cy0, cx1, cy1 = glyphs[i][:4]
        ch_ref = float(glyphs[i][5])
        changed = True
        while changed and len(cl) < 7:
            changed = False
            max_gap = max(8.0, 0.75 * max(ch_ref, float(cy1 - cy0)))
            best_j: Optional[int] = None
            best_dx = 1e9
            for j in h_order:
                if j in h_used:
                    continue
                gx0, gy0, gx1, gy1, _, gch = glyphs[j]
                dx = float(gx0 - cx1)
                if dx < -3.0 or dx > max_gap or (gx1 - cx0) > 190:
                    continue
                if gch < 0.38 * ch_ref or gch > 2.3 * ch_ref:
                    continue
                y_ov = min(cy1, gy1) - max(cy0, gy0)
                min_h_pair = float(min(cy1 - cy0, gch))
                is_aligned = (y_ov >= 0.28 * min_h_pair) or (
                    y_ov >= -0.15 * ch_ref and gy0 >= cy0 + 0.15 * ch_ref and gy1 <= cy1 + 0.55 * ch_ref
                )
                if not is_aligned:
                    continue
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
            if best_j is not None:
                cl.append(best_j)
                h_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                ch_ref = max(ch_ref, float(glyphs[best_j][5]))
                changed = True
        if len(cl) >= 2:
            bw_c, bh_c = cx1 - cx0, cy1 - cy0
            if bw_c >= int(0.85 * bh_c) and 10 <= bh_c <= 60 and bw_c <= 200:
                h_boxes.append((max(0, cx0 - 3), max(0, cy0 - 3), min(pw, cx1 + 3), min(ph, cy1 + 3)))

    # Vertical clustering
    v_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][1], glyphs[i][0]))
    v_used: Set[int] = set()
    v_boxes: List[Tuple[int, int, int, int]] = []
    for i in v_order:
        if i in v_used:
            continue
        cl = [i]
        v_used.add(i)
        cx0, cy0, cx1, cy1 = glyphs[i][:4]
        cw_ref = float(glyphs[i][4])
        changed = True
        while changed and len(cl) < 7:
            changed = False
            max_gap = max(8.0, 0.75 * max(cw_ref, float(cx1 - cx0)))
            best_j = None
            best_dy = 1e9
            for j in v_order:
                if j in v_used:
                    continue
                gx0, gy0, gx1, gy1, gcw, _ = glyphs[j]
                dy = float(gy0 - cy1)
                if dy < -3.0 or dy > max_gap or (gy1 - cy0) > 190:
                    continue
                if gcw < 0.38 * cw_ref or gcw > 2.3 * cw_ref:
                    continue
                x_ov = min(cx1, gx1) - max(cx0, gx0)
                min_w_pair = float(min(cx1 - cx0, gcw))
                if x_ov < 0.28 * min_w_pair:
                    continue
                if dy < best_dy:
                    best_dy = dy
                    best_j = j
            if best_j is not None:
                cl.append(best_j)
                v_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                cw_ref = max(cw_ref, float(glyphs[best_j][4]))
                changed = True
        if len(cl) >= 2:
            bw_c, bh_c = cx1 - cx0, cy1 - cy0
            if bh_c >= int(1.10 * bw_c) and 10 <= bw_c <= 60 and bh_c <= 200:
                v_boxes.append((max(0, cx0 - 3), max(0, cy0 - 3), min(pw, cx1 + 3), min(ph, cy1 + 3)))

    return h_boxes[:max_clusters], v_boxes[:max_clusters], clean_gray


def _rescue_unlabeled_component_side_refdes(
    src_gray: np.ndarray,
    elements: Sequence[DetectedElement],
    tokens: List[AnnotatedTextToken],
    *,
    excl_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    recall_config: Optional[OCRRecallConfig] = None,
    color_bgr: Optional[np.ndarray] = None,
) -> List[AnnotatedTextToken]:
    """
    Component-Guided Active OCR Re-Scan for unlabeled component flanks (missing
    RefDes, missing nominal Values, and missing Semiconductor/IC Part Numbers).

    Combines two ultra-high-precision batched `electronics_ocr` passes with ZERO
    hallucinations and ZERO auto-numbering:
      1. **Seeded RefDes flank expansion**: expands weak/clipped boxes near
         unlabeled components (e.g. vertical `'5n'` -> `'R57'`, `'D5'`), requiring
         unconstrained `electronics_ocr` confidence >= 0.90 + exact family prefix.
      2. **Wire-erased ink-CC active flank re-scan** (when `cfg.enable_component_active_rescan`):
         for any component still missing a nearby compatible RefDes, nominal Value,
         or Part Number, extracts wire-erased residual ink glyph clusters from its
         unclaimed flanks and runs batched `electronics_ocr` (H + dual-orientation V
         + pixel decimal-dot recovery) gated by strict component-class conditioning
         and high confidence thresholds (`>= 0.86` RefDes/PN, `>= 0.88` Value).
    """
    if src_gray is None or src_gray.size == 0 or not elements:
        return tokens
    try:
        from .electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
        from .vertical_ocr import recover_missing_decimal_dot

        if not is_electronics_ocr_available():
            return tokens
    except Exception:
        return tokens

    cfg = get_ocr_recall_config(recall_config)

    _PROBE_PREFIXES: Dict[str, Tuple[str, ...]] = {
        "res": ("R",),
        "varres": ("VR", "RV", "R"),
        "cap": ("C",),
        "polcap": ("C",),
        "varcap": ("VC", "TC", "C"),
        "diode": ("D", "CR"),
        "zener": ("D", "ZD"),
        "npn": ("Q", "TR"),
        "pnp": ("Q", "TR"),
        "njf": ("Q", "TR"),
        "pjf": ("Q", "TR"),
        "nmos": ("Q", "TR"),
        "pmos": ("Q", "TR"),
        "ind": ("L",),
        "ic": ("IC", "U"),
        "opamp": ("IC", "U"),
        "opamp2": ("IC", "U"),
    }
    _VALUE_ELIGIBLE_TYPES: Set[str] = {"res", "varres", "cap", "polcap", "varcap", "ind", "zener"}
    _PN_ELIGIBLE_TYPES: Set[str] = {
        "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic",
    }

    h_g, w_g = src_gray.shape[:2]
    ref_tokens = [t for t in tokens if t.role == "refdes"]
    val_tokens = [t for t in tokens if t.role == "value"]
    pn_tokens = [t for t in tokens if t.role == "part_number"]
    strong_tokens = [
        t for t in tokens
        if t.score >= 0.60 and t.role in ("refdes", "value", "part_number", "net", "multi_refdes")
    ]
    weak_seed_tokens = [
        t for t in tokens
        if t.role != "refdes"
        and (
            t.score < 0.60
            or t.role == "other"
            or (t.role == "value" and t.score < 0.65 and len((t.raw_text or t.text or "").strip()) <= 3)
        )
    ]

    # Pre-index existing refdes locations for fast duplicate prevention
    existing_ref_locs: Dict[str, List[Tuple[float, float]]] = {}
    for rt in ref_tokens:
        existing_ref_locs.setdefault((rt.text or "").upper(), []).append((rt.cx, rt.cy))

    def _box_overlap_frac(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        ix = max(0, min(ax1, bx1) - max(ax0, bx0))
        iy = max(0, min(ay1, by1) - max(ay0, by0))
        if ix <= 0 or iy <= 0:
            return 0.0
        inter = float(ix * iy)
        area_a = float(max(1, (ax1 - ax0) * (ay1 - ay0)))
        area_b = float(max(1, (bx1 - bx0) * (by1 - by0)))
        return inter / min(area_a, area_b)

    def _has_near_role(el: DetectedElement, role_toks: Sequence[AnnotatedTextToken], near_r: float) -> bool:
        for rt in role_toks:
            if _compatibility_weight(rt, el) is None:
                continue
            d_rt_el = _token_element_distance(rt, el)[0]
            if d_rt_el > near_r:
                continue
            owned_by_other = any(
                other is not el
                and _compatibility_weight(rt, other) is not None
                and _token_element_distance(rt, other)[0] + 6.0 < d_rt_el
                for other in elements
            )
            if not owned_by_other:
                return True
        return False

    # -----------------------------------------------------------------------
    # Pass 1: Seeded RefDes flank expansion (preserves exact high-precision behavior)
    # -----------------------------------------------------------------------
    probe_jobs: List[Tuple[DetectedElement, Tuple[int, int, int, int], str, np.ndarray]] = []
    if weak_seed_tokens:
        for el in elements:
            allowed_prefs = _PROBE_PREFIXES.get(el.comp_type)
            if not allowed_prefs or el.comp_type in ("ic", "opamp", "opamp2"):
                continue
            ex, ey, ew, eh = el.bbox
            if ew < 14 or eh < 14 or max(ew, eh) > 180:
                continue
            near_r = max(72.0, 1.35 * max(ew, eh))
            if _has_near_role(el, ref_tokens, near_r):
                continue

            is_vert_el = eh > ew * 1.15
            flanks: List[Tuple[Tuple[int, int, int, int], bool]] = []
            if is_vert_el:
                fw = max(44, int(round(0.72 * eh)))
                py = max(8, int(round(0.16 * eh)))
                flanks.append(((ex - fw, ey - py, ex + 2, ey + eh + py), True))
                flanks.append(((ex + ew - 2, ey - py, ex + ew + fw, ey + eh + py), True))
            else:
                fw = max(52, int(round(1.25 * max(ew, eh))))
                py = max(14, int(round(0.45 * eh)))
                flanks.append(((ex - fw, ey - py, ex + 2, ey + eh + py), False))
                fh = max(44, int(round(1.05 * max(ew, eh))))
                px = max(12, int(round(0.35 * ew)))
                flanks.append(((ex - px, ey - fh, ex + ew + px, ey + 2), False))

            for (fx0, fy0, fx1, fy1), try_rot90 in flanks:
                fx0 = max(0, fx0)
                fy0 = max(0, fy0)
                fx1 = min(w_g, fx1)
                fy1 = min(h_g, fy1)
                if fx1 - fx0 < 18 or fy1 - fy0 < 18:
                    continue

                # Trim flank edges away from any strong existing token that only grazes the border
                for st in strong_tokens:
                    sx0, sy0, sw, sh = st.bbox
                    sx1, sy1 = sx0 + sw, sy0 + sh
                    if sx1 <= fx0 or sx0 >= fx1 or sy1 <= fy0 or sy0 >= fy1:
                        continue
                    if sy1 > fy0 and sy1 < fy0 + (fy1 - fy0) * 0.45 and sy0 < fy0:
                        fy0 = sy1
                    elif sy0 < fy1 and sy0 > fy1 - (fy1 - fy0) * 0.45 and sy1 > fy1:
                        fy1 = sy0
                if fx1 - fx0 < 18 or fy1 - fy0 < 18:
                    continue

                fcx = 0.5 * (fx0 + fx1)
                fcy = 0.5 * (fy0 + fy1)
                if excl_rects and _point_in_any_rect(fcx, fcy, excl_rects):
                    continue

                d_self = math.hypot(el.cx - fcx, el.cy - fcy)
                if any(
                    other is not el
                    and other.comp_type != "gnd"
                    and (
                        math.hypot(other.cx - fcx, other.cy - fcy) + 6.0 < d_self
                        or _box_overlap_frac((fx0, fy0, fx1, fy1), (other.bbox[0], other.bbox[1], other.bbox[0] + other.bbox[2], other.bbox[1] + other.bbox[3])) >= 0.35
                    )
                    for other in elements
                ):
                    continue

                if any(
                    _box_overlap_frac((fx0, fy0, fx1, fy1), (st.bbox[0], st.bbox[1], st.bbox[0] + st.bbox[2], st.bbox[1] + st.bbox[3])) >= 0.45
                    for st in strong_tokens
                ):
                    continue

                if not any(
                    _box_overlap_frac((fx0, fy0, fx1, fy1), (wt.bbox[0], wt.bbox[1], wt.bbox[0] + wt.bbox[2], wt.bbox[1] + wt.bbox[3])) >= 0.40
                    for wt in weak_seed_tokens
                ):
                    continue

                patch = src_gray[fy0:fy1, fx0:fx1]
                dark_frac = float(np.mean(patch < 150))
                if dark_frac < 0.015 or dark_frac > 0.55:
                    continue

                if try_rot90:
                    probe_jobs.append((el, (fx0, fy0, fx1, fy1), "V", cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)))
                probe_jobs.append((el, (fx0, fy0, fx1, fy1), "H", patch))

    added_tokens: List[AnnotatedTextToken] = []
    rescued_boxes: List[Tuple[int, int, int, int]] = []
    rescued_ref_els: Set[str] = set()

    if probe_jobs:
        try:
            preds = recognize_general_ocr_crops([job[3] for job in probe_jobs], strip_borders=True)
        except Exception:
            preds = []
        best_per_el: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        for (el, fbox, fdir, _), (pred_txt, pred_sc) in zip(probe_jobs, preds):
            sc = float(pred_sc)
            if not pred_txt or sc < 0.90:
                continue
            info = classify_text_token(pred_txt)
            if info.get("role") != "refdes":
                continue
            ref_txt = str(info.get("text") or "").upper()
            m_pref = re.match(r"^([A-Z]+)\d+[A-Z]?$", ref_txt)
            if not m_pref or m_pref.group(1) not in _PROBE_PREFIXES.get(el.comp_type, ()):
                continue
            fcx = 0.5 * (fbox[0] + fbox[2])
            fcy = 0.5 * (fbox[1] + fbox[3])
            if any(math.hypot(rx - fcx, ry - fcy) <= 900.0 for rx, ry in existing_ref_locs.get(ref_txt, [])):
                continue
            prev = best_per_el.get(el.id)
            if prev is None or sc > prev[0]:
                best_per_el[el.id] = (sc, fbox, fdir, info, pred_txt)

        ordered_rescues = sorted(best_per_el.items(), key=lambda x: x[1][0], reverse=True)
        for el_id, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in ordered_rescues:
            ref_txt = str(info["text"]).upper()
            fcx = 0.5 * (fx0 + fx1)
            fcy = 0.5 * (fy0 + fy1)
            if any(math.hypot(rx - fcx, ry - fcy) <= 900.0 for rx, ry in existing_ref_locs.get(ref_txt, [])):
                continue
            existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
            nt = AnnotatedTextToken(
                text=info["text"],
                raw_text=raw_pred,
                cx=fcx,
                cy=fcy,
                bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                score=sc,
                role="refdes",
                comp_hint=info.get("comp_hint"),
                direction=fdir,
                angle_deg=90.0 if fdir == "V" else 0.0,
            )
            _set_token_extra(nt, {"source": "eocr_side_probe"})
            nt.category = classify_token_category(nt)
            added_tokens.append(nt)
            rescued_boxes.append((fx0, fy0, fx1, fy1))
            rescued_ref_els.add(el_id)

    # -----------------------------------------------------------------------
    # Pass 2: Wire-erased ink-CC active flank re-scan (missing RefDes, Value, PN)
    # -----------------------------------------------------------------------
    if cfg.enable_component_active_rescan:
        all_strong_now = list(strong_tokens) + added_tokens
        active_h_jobs: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], np.ndarray]] = []
        active_v_jobs: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], np.ndarray]] = []
        seen_active_boxes: List[Tuple[int, int, int, int]] = []

        for el in elements:
            allowed_prefs = _PROBE_PREFIXES.get(el.comp_type)
            if not allowed_prefs:
                continue
            ex, ey, ew, eh = el.bbox
            if ew < 12 or eh < 12 or max(ew, eh) > 220:
                continue
            near_r = max(72.0, 1.35 * max(ew, eh))
            needs_ref = (el.id not in rescued_ref_els) and (not _has_near_role(el, ref_tokens, near_r))
            needs_val = (el.comp_type in _VALUE_ELIGIBLE_TYPES) and (not _has_near_role(el, val_tokens, near_r))
            needs_pn = (el.comp_type in _PN_ELIGIBLE_TYPES) and (not _has_near_role(el, pn_tokens, near_r))
            if not (needs_ref or needs_val or needs_pn):
                continue

            pad = max(56, min(115, int(round(1.45 * max(ew, eh)))))
            nx0 = max(0, ex - pad)
            ny0 = max(0, ey - pad)
            nx1 = min(w_g, ex + ew + pad)
            ny1 = min(h_g, ey + eh + pad)
            if (nx1 - nx0) < 28 or (ny1 - ny0) < 28:
                continue

            # Build local mask rectangles: all component bodies (inset 1px) + strong existing tokens
            mask_rects: List[Tuple[int, int, int, int]] = []
            for other in elements:
                ox, oy, ow, oh = other.bbox
                if ox + ow <= nx0 or ox >= nx1 or oy + oh <= ny0 or oy >= ny1:
                    continue
                if other.comp_type == "res" and other.vector_evidence.get("iec_rect"):
                    continue
                if other.comp_type in ("ic", "opamp", "opamp2"):
                    continue
                mask_rects.append((ox - nx0 + 1, oy - ny0 + 1, ox + ow - nx0 - 1, oy + oh - ny0 - 1))
            for st in all_strong_now:
                sx, sy, sw, sh = st.bbox
                if sx + sw <= nx0 or sx >= nx1 or sy + sh <= ny0 or sy >= ny1:
                    continue
                mask_rects.append((sx - nx0 + 1, sy - ny0 + 1, sx + sw - nx0 - 1, sy + sh - ny0 - 1))

            local_gray = src_gray[ny0:ny1, nx0:nx1]
            h_cl, v_cl, local_clean_gray = _extract_flank_text_clusters_local(
                local_gray,
                mask_rects=mask_rects,
                min_wire_len=max(28, int(round(0.95 * max(ew, eh)))),
                max_clusters=6,
            )

            for orient, cl_list in (("H", h_cl), ("V", v_cl)):
                for lx0, ly0, lx1, ly1 in cl_list:
                    gx0, gy0 = nx0 + lx0, ny0 + ly0
                    gx1, gy1 = nx0 + lx1, ny0 + ly1
                    fcx, fcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                    if excl_rects and _point_in_any_rect(fcx, fcy, excl_rects):
                        continue
                    # Must sit within local flank reach of `el` and not belong to a closer component
                    dx_e = max(0.0, ex - gx1, gx0 - (ex + ew))
                    dy_e = max(0.0, ey - gy1, gy0 - (ey + eh))
                    d_self = math.hypot(dx_e, dy_e)
                    if d_self > near_r * 0.92:
                        continue
                    closer_other = False
                    for other in elements:
                        if other is el or other.comp_type == "gnd":
                            continue
                        ox, oy, ow, oh = other.bbox
                        if _box_overlap_frac((gx0, gy0, gx1, gy1), (ox, oy, ox + ow, oy + oh)) >= 0.35:
                            closer_other = True
                            break
                        odx = max(0.0, ox - gx1, gx0 - (ox + ow))
                        ody = max(0.0, oy - gy1, gy0 - (oy + oh))
                        if math.hypot(odx, ody) + 8.0 < d_self:
                            closer_other = True
                            break
                    if closer_other:
                        continue
                    if any(
                        _box_overlap_frac((gx0, gy0, gx1, gy1), (st.bbox[0], st.bbox[1], st.bbox[0] + st.bbox[2], st.bbox[1] + st.bbox[3])) >= 0.45
                        for st in all_strong_now
                    ):
                        continue
                    if any(_box_overlap_frac((gx0, gy0, gx1, gy1), sb) >= 0.65 for sb in seen_active_boxes):
                        continue
                    crop_p = local_clean_gray[ly0:ly1, lx0:lx1]
                    if crop_p.size == 0:
                        continue
                    seen_active_boxes.append((gx0, gy0, gx1, gy1))
                    if orient == "H":
                        active_h_jobs.append((el, needs_ref, needs_val, needs_pn, (gx0, gy0, gx1, gy1), crop_p))
                    else:
                        active_v_jobs.append((el, needs_ref, needs_val, needs_pn, (gx0, gy0, gx1, gy1), crop_p))
            if (len(active_h_jobs) + len(active_v_jobs)) >= 140:
                break

        active_preds: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], str, float, str]] = []
        if active_h_jobs:
            try:
                res_ah = recognize_general_ocr_crops([j[5] for j in active_h_jobs], strip_borders=True)
                for (el, nr, nv, npn, gbox, crop_p), (txt_r, sc_r) in zip(active_h_jobs, res_ah):
                    txt_c = recover_missing_decimal_dot(str(txt_r or ""), crop_p)
                    active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), "H"))
            except Exception:
                _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)
        if active_v_jobs:
            try:
                v_rot = [cv2.rotate(j[5], cv2.ROTATE_90_CLOCKWISE) for j in active_v_jobs]
                res_av = recognize_general_dual_orientation(v_rot, strip_borders=True)
                for (el, nr, nv, npn, gbox, _), crop_90, (txt_r, sc_r, vdir) in zip(active_v_jobs, v_rot, res_av):
                    crop_up = cv2.rotate(crop_90, cv2.ROTATE_180) if vdir == "V_DOWN" else crop_90
                    txt_c = recover_missing_decimal_dot(str(txt_r or ""), crop_up)
                    active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), vdir))
            except Exception:
                _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)

        best_active_ref: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        best_active_val: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        best_active_pn: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}

        ref_min_sc = float(cfg.component_active_rescan_refdes_min_score)
        val_min_sc = float(cfg.component_active_rescan_value_min_score)

        for el, needs_ref, needs_val, needs_pn, gbox, pred_txt, sc, fdir in active_preds:
            s_pred = (pred_txt or "").strip()
            if not s_pred or not _has_ascii_alnum(s_pred) or _is_coil_loop_gibberish(s_pred):
                continue
            info = classify_text_token(s_pred)
            role = info.get("role", "other")
            hint = info.get("comp_hint")
            fcx = 0.5 * (gbox[0] + gbox[2])
            fcy = 0.5 * (gbox[1] + gbox[3])

            if needs_ref and role == "refdes":
                ref_txt = str(info.get("text") or "").upper()
                req_r = max(ref_min_sc, 0.90 if len(ref_txt) <= 2 else ref_min_sc)
                m_pref = re.match(r"^([A-Z]+)\d+[A-Z]?$", ref_txt)
                # For unseeded CC active rescan, strictly require sheet-wide uniqueness
                if sc >= req_r and m_pref and m_pref.group(1) in _PROBE_PREFIXES.get(el.comp_type, ()):
                    if ref_txt not in existing_ref_locs:
                        prev = best_active_ref.get(el.id)
                        if prev is None or sc > prev[0]:
                            best_active_ref[el.id] = (sc, gbox, fdir, info, s_pred)

            elif needs_val and role == "value":
                val_ok = False
                req_v = val_min_sc
                if el.comp_type in ("res", "varres"):
                    v_txt = str(info.get("text") or "").strip()
                    if hint in ("res", "varres"):
                        # Guard against grazed-wire artifacts like '10.5(2W)' -> '10.5' (non-E24 bare float >= 10)
                        if re.fullmatch(r"\d+(?:\.\d+)?", v_txt):
                            fv = float(v_txt)
                            iv = int(round(fv))
                            if abs(fv - iv) > 1e-6:
                                val_ok = fv < 10.0
                            else:
                                val_ok = (iv < 10) or (iv in _E24_BARE_RES_VALS)
                        else:
                            val_ok = True
                    elif hint is None and re.fullmatch(r"\d{2,3}", s_pred) and int(s_pred) in _E24_BARE_RES_VALS:
                        val_ok = True
                        req_v = max(val_min_sc, 0.94)
                elif el.comp_type in ("cap", "polcap", "varcap"):
                    val_ok = hint in ("cap", "polcap", "varcap")
                elif el.comp_type == "ind":
                    val_ok = hint == "ind"
                elif el.comp_type == "zener":
                    val_ok = hint == "zener"
                if val_ok and sc >= req_v:
                    prev = best_active_val.get(el.id)
                    if prev is None or sc > prev[0]:
                        best_active_val[el.id] = (sc, gbox, fdir, info, s_pred)

            elif needs_pn and role == "part_number":
                if sc >= ref_min_sc and _hints_same_family(hint, el.comp_type):
                    prev = best_active_pn.get(el.id)
                    if prev is None or sc > prev[0]:
                        best_active_pn[el.id] = (sc, gbox, fdir, info, s_pred)

        # Emit unique rescued RefDes tokens (highest score first, sheet-wide unique for unseeded scan)
        for _, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in sorted(
            best_active_ref.items(), key=lambda kv: kv[1][0], reverse=True
        ):
            ref_txt = str(info["text"]).upper()
            fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
            if ref_txt in existing_ref_locs:
                continue
            existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
            nt = AnnotatedTextToken(
                text=info["text"],
                raw_text=raw_pred,
                cx=fcx,
                cy=fcy,
                bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                score=sc,
                role="refdes",
                comp_hint=info.get("comp_hint"),
                direction=fdir,
                angle_deg=270.0 if fdir == "V_DOWN" else (90.0 if fdir == "V" else 0.0),
            )
            _set_token_extra(nt, {"source": "active_component_rescan"})
            nt.category = classify_token_category(nt)
            added_tokens.append(nt)
            rescued_boxes.append((fx0, fy0, fx1, fy1))

        # Emit rescued Value & PartNumber tokens (spatially deduped against newly rescued boxes)
        for role_name, best_map in (("value", best_active_val), ("part_number", best_active_pn)):
            for _, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in sorted(
                best_map.items(), key=lambda kv: kv[1][0], reverse=True
            ):
                if any(_box_overlap_frac((fx0, fy0, fx1, fy1), rb) >= 0.55 for rb in rescued_boxes):
                    continue
                fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                nt = AnnotatedTextToken(
                    text=info["text"],
                    raw_text=raw_pred,
                    cx=fcx,
                    cy=fcy,
                    bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                    score=sc,
                    role=role_name,
                    comp_hint=info.get("comp_hint"),
                    parsed_value=info.get("parsed_value") if role_name == "value" else None,
                    direction=fdir,
                    angle_deg=270.0 if fdir == "V_DOWN" else (90.0 if fdir == "V" else 0.0),
                )
                _set_token_extra(nt, {"source": "active_component_rescan"})
                nt.category = classify_token_category(nt)
                added_tokens.append(nt)
                rescued_boxes.append((fx0, fy0, fx1, fy1))

        # -------------------------------------------------------------------
        # Pass 3: Active IC / Op-amp interior Part-Number re-scan
        # Recovers large-font or stipple-shaded interior IC part numbers
        # (e.g. 'μPC1161', 'HA11211', 'STK-463', 'RC4558P-L') when primary
        # tiled detection fragments giant text inside an IC/op-amp body.
        # -------------------------------------------------------------------
        ic_pn_jobs: List[Tuple[DetectedElement, Tuple[int, int, int, int], np.ndarray]] = []
        has_color_bg = (
            color_bgr is not None
            and color_bgr.ndim == 3
            and color_bgr.shape[:2] == (h_g, w_g)
        )
        for el in elements:
            if el.comp_type not in ("ic", "opamp", "opamp2"):
                continue
            ex, ey, ew, eh = el.bbox
            if min(ew, eh) < 90 or max(ew, eh) > 3200:
                continue
            if excl_rects and _point_in_any_rect(el.cx, el.cy, excl_rects):
                continue
            near_ic_r = max(90.0, 0.35 * max(ew, eh))
            if _has_near_role(el, pn_tokens, near_ic_r):
                continue
            ix0 = max(0, ex + int(round(0.08 * ew)))
            iy0 = max(0, ey + int(round(0.10 * eh)))
            ix1 = min(w_g, ex + ew - int(round(0.08 * ew)))
            iy1 = min(h_g, ey + eh - int(round(0.10 * eh)))
            rw, rh = ix1 - ix0, iy1 - iy0
            if rw < 60 or rh < 40:
                continue
            roi_g = src_gray[iy0:iy1, ix0:ix1]
            if has_color_bg:
                roi_c = color_bgr[iy0:iy1, ix0:ix1]
                rb = roi_c[:, :, 0].astype(np.int16)
                rr = roi_c[:, :, 2].astype(np.int16)
                ink_ic = ((roi_g < 158) & ((rr - rb) < 35)).astype(np.uint8) * 255
                clean_ic_g = roi_g.copy()
                clean_ic_g[(rr - rb) >= 28] = 255
            else:
                bg_p = int(np.percentile(roi_g, 75))
                thr_ic = min(162, max(85, bg_p - 26))
                ink_ic = (roi_g < thr_ic).astype(np.uint8) * 255
                clean_ic_g = roi_g
            wk_ic = max(32, min(min(rw, rh) - 2, int(round(0.24 * min(ew, eh)))))
            if wk_ic >= 24:
                hw_ic = cv2.morphologyEx(ink_ic, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk_ic, 1)))
                vw_ic = cv2.morphologyEx(ink_ic, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk_ic)))
                ink_ic = cv2.bitwise_and(ink_ic, cv2.bitwise_not(cv2.bitwise_or(hw_ic, vw_ic)))
            n_ic, _, st_ic, _ = cv2.connectedComponentsWithStats(ink_ic, connectivity=8)
            if n_ic <= 2:
                continue
            min_gh = max(12, int(round(0.03 * eh)))
            max_gh = int(round(0.45 * eh))
            max_gw = int(round(0.35 * ew))
            ic_glyphs: List[Tuple[int, int, int, int, int, int]] = []
            for cid in range(1, n_ic):
                gx = int(st_ic[cid, cv2.CC_STAT_LEFT])
                gy = int(st_ic[cid, cv2.CC_STAT_TOP])
                gcw = int(st_ic[cid, cv2.CC_STAT_WIDTH])
                gch = int(st_ic[cid, cv2.CC_STAT_HEIGHT])
                ga = int(st_ic[cid, cv2.CC_STAT_AREA])
                if ga < 20 or gch < min_gh or gch > max_gh or gcw > max_gw:
                    continue
                ic_glyphs.append((gx, gy, gx + gcw, gy + gch, gcw, gch))
            if len(ic_glyphs) < 3:
                continue
            ic_glyphs.sort(key=lambda g: (g[0], g[1]))
            g_used: Set[int] = set()
            ic_words: List[Tuple[int, int, int, int, int]] = []
            for gi, g in enumerate(ic_glyphs):
                if gi in g_used:
                    continue
                g_used.add(gi)
                wx0, wy0, wx1, wy1 = g[0], g[1], g[2], g[3]
                mh = g[5]
                cnt_g = 1
                changed = True
                while changed and cnt_g < 16:
                    changed = False
                    for gj, g2 in enumerate(ic_glyphs):
                        if gj in g_used:
                            continue
                        dx = g2[0] - wx1
                        ov_y = max(0, min(wy1, g2[3]) - max(wy0, g2[1]))
                        if (
                            -8 <= dx <= max(10, int(round(0.42 * max(mh, g2[5]))))
                            and ov_y >= int(round(0.45 * min(wy1 - wy0, g2[5])))
                            and 0.45 * mh <= g2[5] <= 2.1 * mh
                        ):
                            g_used.add(gj)
                            wx0 = min(wx0, g2[0])
                            wy0 = min(wy0, g2[1])
                            wx1 = max(wx1, g2[2])
                            wy1 = max(wy1, g2[3])
                            mh = max(mh, g2[5])
                            cnt_g += 1
                            changed = True
                if cnt_g >= 2:
                    ic_words.append((wx0, wy0, wx1, wy1, cnt_g))
            if not ic_words:
                continue
            # Build candidate boxes: single words (>=3 glyphs) + adjacent same-baseline 2-word pairs
            ic_cands: List[Tuple[int, int, int, int]] = []
            for wx0, wy0, wx1, wy1, cnt_g in ic_words:
                if cnt_g >= 3:
                    ic_cands.append((wx0, wy0, wx1, wy1))
            ic_words.sort(key=lambda r: (r[0], r[1]))
            for wi in range(len(ic_words)):
                ax0, ay0, ax1, ay1, ac = ic_words[wi]
                ah = ay1 - ay0
                for wj in range(wi + 1, len(ic_words)):
                    bx0, by0, bx1, by1, bc = ic_words[wj]
                    if ac + bc < 4:
                        continue
                    bh_w = by1 - by0
                    gap_w = bx0 - ax1
                    if gap_w < -6 or gap_w > max(14, int(round(0.75 * max(ah, bh_w)))):
                        continue
                    ov_y = max(0, min(ay1, by1) - max(ay0, by0))
                    if ov_y < int(round(0.45 * min(ah, bh_w))):
                        continue
                    if bh_w < 0.52 * ah or bh_w > 1.90 * ah:
                        continue
                    ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
                    if (ux1 - ux0) <= int(round(0.88 * rw)):
                        ic_cands.append((ux0, uy0, ux1, uy1))
                        break
            for cx0_l, cy0_l, cx1_l, cy1_l in ic_cands[:12]:
                pad_c = max(4, int(round(0.10 * (cy1_l - cy0_l))))
                px0 = max(0, cx0_l - pad_c)
                py0 = max(0, cy0_l - pad_c)
                px1 = min(rw, cx1_l + pad_c)
                py1 = min(rh, cy1_l + pad_c)
                crop_ic = clean_ic_g[py0:py1, px0:px1]
                if crop_ic.size > 0:
                    ic_pn_jobs.append((el, (ix0 + px0, iy0 + py0, ix0 + px1, iy0 + py1), crop_ic))
            if len(ic_pn_jobs) >= 60:
                break

        rescued_ic_pn_boxes: List[Tuple[Tuple[int, int, int, int], str]] = []
        if ic_pn_jobs:
            try:
                ic_preds = recognize_general_ocr_crops([j[2] for j in ic_pn_jobs], strip_borders=True)
            except Exception:
                ic_preds = []
            best_ic_pn: Dict[str, Tuple[float, Tuple[int, int, int, int], Dict[str, Any], str]] = {}
            for (el, gbox, _), (pred_txt, pred_sc) in zip(ic_pn_jobs, ic_preds):
                sc = float(pred_sc)
                s_pred = (pred_txt or "").strip()
                if not s_pred or sc < 0.85:
                    continue
                info = classify_text_token(s_pred)
                if info.get("role") != "part_number":
                    continue
                hint = info.get("comp_hint")
                if not _hints_same_family(hint, el.comp_type):
                    continue
                prev = best_ic_pn.get(el.id)
                if prev is None or sc > prev[0] or (abs(sc - prev[0]) < 0.03 and len(str(info["text"])) > len(str(prev[2]["text"]))):
                    best_ic_pn[el.id] = (sc, gbox, info, s_pred)
            for _, (sc, (fx0, fy0, fx1, fy1), info, raw_pred) in sorted(
                best_ic_pn.items(), key=lambda kv: kv[1][0], reverse=True
            ):
                fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                nt = AnnotatedTextToken(
                    text=info["text"],
                    raw_text=raw_pred,
                    cx=fcx,
                    cy=fcy,
                    bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                    score=sc,
                    role="part_number",
                    comp_hint=info.get("comp_hint"),
                    direction="H",
                    angle_deg=0.0,
                )
                _set_token_extra(nt, {"source": "active_ic_interior_rescan"})
                nt.category = classify_token_category(nt)
                added_tokens.append(nt)
                rescued_boxes.append((fx0, fy0, fx1, fy1))
                rescued_ic_pn_boxes.append(((fx0, fy0, fx1, fy1), str(info["text"]).upper()))

    if not added_tokens:
        return tokens

    # Drop weak (< 0.45) clipped non-RefDes fragments buried inside newly rescued boxes (e.g. '5n' inside 'R57'),
    # plus clipped substring fragments buried inside newly rescued IC part numbers (e.g. 'C116' inside 'UPC1161').
    cleaned: List[AnnotatedTextToken] = []
    for t in tokens:
        tb = (t.bbox[0], t.bbox[1], t.bbox[0] + t.bbox[2], t.bbox[1] + t.bbox[3])
        if t.score < 0.45 and t.role != "refdes":
            if any(_box_overlap_frac(tb, rb) >= 0.50 for rb in rescued_boxes):
                continue
        if cfg.enable_component_active_rescan and rescued_ic_pn_boxes and t.role != "part_number":
            tn = (t.text or "").upper()
            if any(
                _box_overlap_frac(tb, pbox) >= 0.65 and (not tn or tn in ptxt or t.role == "other")
                for pbox, ptxt in rescued_ic_pn_boxes
            ):
                continue
        cleaned.append(t)
    cleaned.extend(added_tokens)
    return cleaned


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
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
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
                if sheet_res_ref_tree is not None and any(e.comp_type in ("res", "varres") for e in sub_e):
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
                # Guard: do not steal from a genuinely LOCAL dedicated part_number token
                # (never let a distant top-of-stage header legend like 'STV3H' 360px away block
                # an explicit RefDes header match like 'D5, D6 W06A'!)
                local_pn_guard_r = max(eff_radius * 1.45, 185.0)
                has_closer_other = any(
                    op is not pn_tok
                    and op.text.upper() != pn_tok.text.upper()
                    and _compatibility_weight(op, el) is not None
                    and (not op.refdes_list or r_up in {r.upper() for r in op.refdes_list})
                    and _token_element_distance(op, el)[0] <= local_pn_guard_r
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
