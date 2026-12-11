"""
Stage 4 of the vector-first analog circuit decomposition engine:
100% Local Offline RapidOCR Text Extraction & Joint Schematic Annotation
(Schematic Number / RefDes + SPICE Value + Semiconductor/IC Part Number).

Public API:
- extract_ocr_tokens(gray, binary, *, is_dense_sheet=False, min_wire_length=24)
    -> Tuple[List[AnnotatedTextToken], np.ndarray]
- annotate_elements_with_ocr(elements, tokens, *, search_radius=95.0)
    -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..vintage_library import (
    VINTAGE_MODELS,
    format_si_value,
    parse_spice_value,
)
from .schema import AnnotatedTextToken, DetectedElement

# ---------------------------------------------------------------------------
# Lazy singleton for offline RapidOCR engine (100% local ONNX, zero cloud)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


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
    "HA1201": "ic",
    "HA1306": "ic",
    "HA1366": "ic",
    "TA7136": "opamp",
    "TA7136P": "opamp",
    "TA7136AP": "opamp",
    "TA7120": "ic",
    "TA7205": "ic",
    "TA7310": "ic",
    "LA1235": "ic",
    "LA1201": "ic",
    "LA3350": "ic",
    "LA4100": "ic",
    "LA4440": "ic",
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
    "STV3H": "diode",
    "STV4H": "diode",
    "STV2H": "diode",
    "WZ-140": "zener",
    "WZ-061": "zener",
    "WZ-130": "zener",
    "WZ-150": "zener",
    "WZ-240": "zener",
    "BZ-140": "zener",
    # --- Japanese JIS Transistors & FETs ---
    "2SK55": "njf",
    "2SK30A": "njf",
    "2SK30AW": "njf",
    "2SC535": "npn",
    "2SC461": "npn",
    "2SC1312": "npn",
    "2SC1438": "npn",
    "2SC945": "npn",
    "2SC945A": "npn",
    "2SD313": "npn",
    "2SD526": "npn",
    "2SA725": "pnp",
    "2SA726": "pnp",
    "2SA733": "pnp",
    "2SA798": "pnp",
    "2SA816": "pnp",
}

# Populate from VINTAGE_MODELS as well so they stay in sync
for _k, _info in VINTAGE_MODELS.items():
    _KNOWN_PART_HINTS.setdefault(_k.upper(), _info["kind"])

# Display-case overrides for iconic mixed-case part numbers
_DISPLAY_CASE_PARTS: Dict[str, str] = {
    "UA741": "uA741",
    "UPC4558": "uPC4558",
}

# Generalized part number regexes (checked in order; returns comp_hint)
_PART_FAMILY_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Japanese JIS Transistors & FETs (with low-DPI 5<->S tolerance)
    (re.compile(r"^2[S5][AB]\d{2,4}[A-Z]{0,2}$"), "pnp"),
    (re.compile(r"^2[S5][CD]\d{2,4}[A-Z]{0,2}$"), "npn"),
    (re.compile(r"^2[S5]K\d{2,4}[A-Z]{0,2}$"), "njf"),
    (re.compile(r"^2[S5]J\d{2,4}[A-Z]{0,2}$"), "pjf"),
    # Japanese JIS Diodes (with low-DPI 5<->S tolerance)
    (re.compile(r"^1[S5]\d{4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^1SS\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^1SR\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^STV\d[A-Z]?$"), "diode"),
    (re.compile(r"^W[O0]6[A-Z]?$"), "diode"),
    (re.compile(r"^WZ-?\d{2,3}[A-Z]?$"), "zener"),
    (re.compile(r"^BZ-?\d{2,3}[A-Z]?$"), "zener"),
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
    (re.compile(r"^(?:RC|JRC|NJM?|MC)45(?:58|59|60|80)[A-Z]?$"), "opamp2"),
    (re.compile(r"^NJM2068[A-Z]?$"), "opamp2"),
    (re.compile(r"^OP(?:07|27|37|275)[A-Z]?$"), "opamp2"),
    # Integrated Circuits (DIP / Hybrid / Logic / Audio / RF / Timer / Regulator)
    (re.compile(r"^HA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^AN\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TDA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TBA\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^STK\d{3,4}[A-Z0-9-]*$"), "ic"),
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
    - Op-Amp O<->Q: QPA2134 / QPA,2134 -> OPA2134
    - Vintage Pioneer/Hitachi IC low-DPI merges: HAJI3T / HAJ13T -> HA1137, AHA56W / HAJ156W -> HA1156W
    - Missing hyphen in WZ140 -> WZ-140
    - Vintage Japanese diode/transistor clipped prefix: C1312 -> 2SC1312, 52473 / B2473 / 32473 -> 1S2473
    """
    up = cand.upper().strip()
    # Strip trailing Japanese service manual multiplicity suffix like 'x2', '×2', or '-1' (never '-140' on WZ-140 or '-P'!)
    if up.startswith("WZ"):
        up = re.sub(r"[X×]\d+$", "", up)
    else:
        up = re.sub(r"(?:[X×]\d+|-\d)$", "", up)
    # Strip stray trailing hyphen (e.g. 'AHA56W-' -> 'AHA56W')
    up = up.rstrip("-")
    # Remove stray internal comma/dot in OPA part numbers like QPA,2134
    up = re.sub(r"^([OQ]PA)[.,](\d{3,4})", r"OPA\2", up)
    if up.startswith("QPA") and len(up) >= 6 and up[3:6].isdigit():
        up = "OPA" + up[3:]

    # Recover JIS part number with leading scan/refdes prefix noise (e.g. 'LO.025C1312' -> '25C1312', 'Q:2SK55' -> '2SK55')
    m_emb_jis = re.search(r"(2[S5][ABCDKJ]\d{2,4}[A-Z]{0,2})$", up)
    if m_emb_jis and len(up) > len(m_emb_jis.group(1)):
        up = m_emb_jis.group(1)

    # JIS 5<->S repair: 25A/B/C/D/K/J -> 2SA/B/C/D/K/J
    if re.match(r"^25[ABCDKJ]\d{2,4}[A-Z]{0,2}$", up):
        up = "2S" + up[2:]
    # JIS 5<->S repair: 15xxxx -> 1Sxxxx (e.g. 152473 -> 1S2473, 151885 -> 1S1885)
    elif re.match(r"^15\d{4}[A-Z]{0,2}$", up):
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
    elif re.match(r"^2[S5]A735$", up):
        up = "2SA735"
    elif re.match(r"^([ABCDKJ])(\d{4}[A-Z]?)$", up):
        # 4-digit clipped Japanese transistor shorthand (e.g. C1312 -> 2SC1312)
        pref_2s = "2S" + up
        if pref_2s in _KNOWN_PART_HINTS or pref_2s[:-1] in _KNOWN_PART_HINTS:
            up = pref_2s

    # Toshiba WZ zener hyphen normalization (WZ140 -> WZ-140)
    if re.fullmatch(r"WZ\d{2,3}[A-Z]?", up):
        up = "WZ-" + up[2:]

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
        # Reject 'I2V' / 'V5V' (voltage annotation) as RefDes
        if not (pref_u in ("I", "V") and num_u.endswith("V")):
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

    # Strip potentiometer taper suffix (e.g. '100-B', '10K-B', '100K-A', '50KB') -> resistor value
    is_pot_taper = False
    m_pot = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRr])?)-[ABC]\d?", val_cand)
    if m_pot:
        val_cand = m_pot.group(1)
        is_pot_taper = True

    # Strip power resistor wattage parenthetical (e.g. '150(5W)', '12(1/2W)')
    is_power_res = False
    m_watt = re.fullmatch(r"(\d+(?:\.\d+)?(?:[KkMmRrΩ])?)\(\d+(?:/\d+)?W\)", val_cand, re.IGNORECASE)
    if m_watt:
        val_cand = m_watt.group(1)
        is_power_res = True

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

    # Handle bare uppercase 'M' Megohm notation (e.g. '1M', '2.2M', '4.7M' without H/V/A)
    m_meg = re.fullmatch(r"(\d+(?:\.\d+)?)M(?:Ω|ohm)?", val_cand)
    if m_meg:
        v_ohm = float(m_meg.group(1)) * 1e6
        return {
            "text": format_si_value(v_ohm),
            "role": "value",
            "comp_hint": "res",
            "parsed_value": v_ohm,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {},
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

    val = parse_spice_value(val_cand)
    if val is not None and val > 0:
        # Reject single-digit bare integers 1..9 (almost always IC/op-amp pin numbers!),
        # bare numbers > 1000 without unit (garbled part numbers / years / doc numbers),
        # and bare decimals in (1.0, 10.0) without unit (document section numbers like '2.1')
        is_bare_num = bool(re.fullmatch(r"\d+(?:\.\d+)?", val_cand)) and not had_plus
        if is_bare_num:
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
        elif (
            low_v.endswith(("k", "r"))
            or "meg" in low_v
            or re.fullmatch(r"\d+[RrKkM]\d+", val_cand)
        ):
            hint = "res"
        elif low_v.endswith(("u", "n", "p")) or re.fullmatch(r"\d+[UuNnPp]\d+", val_cand):
            hint = "polcap" if (("u" in low_v) and val >= 1e-6) else "cap"
        elif had_plus and re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # '+22' on an electrolytic capacitor -> 22u
            val = val * 1e-6
            hint = "polcap"
        elif re.fullmatch(r"\d+(?:\.\d+)?", val_cand):
            # Bare number >= 10 (e.g. '47', '100', '750', '470'): neutral hint (res or polcap), unless pot/wattage
            hint = "res" if (is_pot_taper or is_power_res) else None

        norm_text = _format_normalized_value(val, raw_unit, hint)
        return {
            "text": norm_text,
            "role": "value",
            "comp_hint": hint,
            "parsed_value": val,
            "orig_refdes": None,
            "spice_model": None,
            "multiplicity": 1,
            "extra": {"raw_unit": raw_unit} if raw_unit else {},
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
    parts = [p.strip() for p in re.split(r"[,/&]+", s) if p.strip()]
    if len(parts) < 2:
        return [], None

    ref_list: List[str] = []
    last_pref: Optional[str] = None
    hint: Optional[str] = None

    for p in parts:
        p_clean = _strip_edge_noise(p)
        m_full = _RE_REFDES.fullmatch(p_clean)
        if m_full:
            last_pref = m_full.group(1).upper()
            c_ref, _, h = _canonicalize_refdes(last_pref, m_full.group(2))
            ref_list.append(c_ref)
            hint = hint or h
        elif last_pref is not None and re.fullmatch(r"\d{1,3}[A-Za-z]?", p_clean):
            c_ref, _, h = _canonicalize_refdes(last_pref, p_clean)
            ref_list.append(c_ref)
            hint = hint or h
        else:
            return [], None

    if len(ref_list) >= 2:
        return ref_list, hint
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
            if len(ref_list) >= 2:
                return {
                    "refdes_list": ref_list,
                    "part_number": pn[0],
                    "comp_hint": pn[1] or ref_hint,
                    "spice_model": pn[2],
                    "multiplicity": max(mult, len(ref_list)),
                }

    # Case B: No space between comma list and part number (common on Pioneer SX-550 OCR!)
    # e.g., 'Q3,4,2SA725', '0.4,25A725', '6,2SA735', 'Q1,Q2,2SK30AW'
    m_comma_pn = re.match(r"^(.+?),([A-Za-z0-9\-]+)$", s.replace(" ", ""))
    if m_comma_pn:
        head_s, tail_s = m_comma_pn.group(1), m_comma_pn.group(2)
        pn = _match_part_number(_strip_edge_noise(tail_s))
        if pn is not None:
            ref_list, ref_hint = _parse_refdes_sequence(head_s)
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

    # Normalize vintage scan spacing artifacts before splitting:
    # - '560 K' -> '560K', '1200 P' -> '1200P', '18 uH' -> '18uH'
    # - '10/ 25' -> '10/25', '100- B' -> '100-B'
    # - '2 2K' -> '2.2K', '3 3K' -> '3.3K', '4 7/25' -> '4.7/25'
    # - '0 068' -> '0.068', '0 01' -> '0.01'
    # - '100K A2' / '100K↑ A2' -> '100K'
    s_clean = re.sub(r"(\d)\s+([KkMmPp]|[uµμm]H|[uµμnp]F)\b", r"\1\2", s)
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
    s_no_mult = re.sub(r"(?i)\s*[x×]\s*\d\s*$", "", s).strip()
    joined_no_space = _strip_edge_noise(s_no_mult.replace(" ", ""))
    if " " in s_no_mult:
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
        if info["role"] == "other":
            glued = _split_glued_refdes_value(sp)
            if glued is not None:
                g_ref, g_val = glued
                if g_ref:
                    r_info = classify_text_token(g_ref)
                    if r_info["role"] == "refdes":
                        tokens.append(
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
                            )
                        )
                v_info = classify_text_token(g_val)
                if v_info["role"] == "value":
                    tokens.append(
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
                        )
                    )
                continue

        if not info["text"]:
            continue
        tokens.append(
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


def extract_ocr_tokens(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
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
                    tile = ocr_rgb[y0_t:y1_t, x0_t:x1_t]
                    res_t, _ = ocr(tile, box_thresh=0.35, text_score=0.35)
                    if res_t:
                        for box, txt, sc in res_t:
                            shifted = [[float(pt[0]) + x0_t, float(pt[1]) + y0_t] for pt in box]
                            raw_ocr_items.append((shifted, str(txt), float(sc)))
        else:
            res_full, _ = ocr(ocr_rgb, box_thresh=0.36, text_score=0.35)
            if res_full:
                for box, txt, sc in res_full:
                    pts = [[float(pt[0]), float(pt[1])] for pt in box]
                    raw_ocr_items.append((pts, str(txt), float(sc)))

            # 90° CW rotated pass to capture 90°-CCW vertical schematic labels (bottom-to-top)
            # common in vintage service manuals (e.g. R121 51K, C109 10/25, L2 2.2uH)
            if max(w, h) >= 340:
                rgb90 = cv2.rotate(ocr_rgb, cv2.ROTATE_90_CLOCKWISE)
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
                        # Inverse of ROTATE_90_CLOCKWISE: orig_x = ry, orig_y = (h - 1) - rx
                        orig_pts = [[float(pt[1]), float(h - 1) - float(pt[0])] for pt in box]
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
                    up_rgb = cv2.resize(
                        ocr_rgb,
                        (int(round(w * up_scale)), int(round(h * up_scale))),
                        interpolation=cv2.INTER_CUBIC,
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
    Link standalone `multi_refdes` (e.g. 'Q1, Q2') AND single-device callout `refdes`
    (e.g. 'Q3' above '2SC945A', 'D2' above '1S2473', 'Q6' beside '2SC945') with an
    immediately adjacent `part_number` token so stage-wide legends bind cleanly!
    """
    for mt in tokens:
        if mt.role != "multi_refdes" or len(mt.refdes_list) < 2:
            continue
        # Already has a companion part_number sharing the exact same refdes_list?
        if any(
            pt.role == "part_number" and pt.refdes_list == mt.refdes_list
            for pt in tokens
        ):
            continue
        best_pt: Optional[AnnotatedTextToken] = None
        best_d = 68.0
        for pt in tokens:
            if pt.role != "part_number" or pt.refdes_list:
                continue
            if not _hints_same_family(mt.comp_hint, pt.comp_hint):
                continue
            d = math.hypot(pt.cx - mt.cx, pt.cy - mt.cy)
            if d < best_d:
                best_d = d
                best_pt = pt
        if best_pt is not None:
            best_pt.refdes_list = list(mt.refdes_list)
            if best_pt.comp_hint:
                mt.comp_hint = best_pt.comp_hint

    # Also link single-device '<RefDes>' sitting right above/left of an unlinked 'part_number'
    # (e.g. 'Q3' above '2SC945A', 'D2' above '1S2473', 'Q6' beside '2SC945', 'Q1' beside '2SK55')
    for pt in tokens:
        if pt.role != "part_number" or pt.refdes_list:
            continue
        best_rt: Optional[AnnotatedTextToken] = None
        best_d = 75.0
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
                (abs(dx) <= 90.0 and -12.0 <= dy <= 62.0)
                or (-12.0 <= dx <= 95.0 and abs(dy) <= 28.0)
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

    # Neutral bare numeric values (e.g. '47', '100', '750'): allowed on resistors & capacitors only
    # (inductors, voltages, and zeners always carry explicit units H / V)
    if hint is None:
        if tok.role == "value":
            if ctype in ("res", "polcap", "cap"):
                return 1.0
            return None
        return 1.25

    # Exact type match -> strongest preference
    if hint == ctype:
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

        for j, tok in enumerate(cand_tokens):
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, is_inside = _token_element_distance(tok, el)
            if d_ce > eff_radius:
                continue

            # Guard against stealing a value/part_number that is tightly stacked directly beneath
            # a DIFFERENT unassigned RefDes label (e.g. R7L stealing R3L's stacked '10k')
            if unassigned_refdes and el.refdes is not None and d_ce > 28.0:
                belongs_to_other_ref = any(
                    uref.text.upper() != el.refdes.upper()
                    and abs(tok.cx - uref.cx) <= 18.0
                    and 4.0 <= (tok.cy - uref.cy) <= 34.0
                    for uref in unassigned_refdes
                )
                if belongs_to_other_ref:
                    continue

            c_val = (geom_d + 4.0) * compat

            # Stacked-label affinity: if value/part_number sits directly beneath/beside the element's refdes!
            if anchor is not None:
                adx = abs(tok.cx - anchor.cx)
                ady = tok.cy - anchor.cy
                if adx <= 28.0 and -10.0 <= ady <= 42.0:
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
    # Ensure stacked multi_refdes + part_number pairs are linked even if caller constructed tokens manually
    _link_stacked_multi_refdes(tokens)

    # Track assigned refdes anchor tokens per element (for stacked-label affinity!)
    refdes_anchor: Dict[str, AnnotatedTextToken] = {}
    assigned_scores: Dict[str, List[float]] = {el.id: [] for el in elements}
    el_by_id: Dict[str, DetectedElement] = {el.id: el for el in elements}

    # --- Pass 1: Single-device RefDes global assignment ---
    single_ref_toks = [t for t in tokens if t.role == "refdes" and t.assigned_element_id is None]
    ref_matches = _solve_global_assignment(
        elements,
        single_ref_toks,
        search_radius=search_radius,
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

    # --- Pass 2: Shared Multi-Device & Single-Device Callout Legends ---
    # ('Q1, Q2 2SK30AW', 'Q5, Q6 2SA726 x2', 'Q3, Q4 2SC1438 x2', 'D1, D2 1S2473',
    #  'Q1 2SK55', 'Q2 2SC535', 'Q3 2SC945A', 'Q6 2SC945', 'D2 1S2473')
    is_single_stage = len(elements) <= 45
    shared_pn_toks = [
        t for t in tokens
        if t.role == "part_number" and len(t.refdes_list) >= 2 and t.assigned_element_id is None
    ]
    for pn_tok in shared_pn_toks:
        target_refs = list(pn_tok.refdes_list)
        matched_els: List[DetectedElement] = []
        remaining_refs: List[str] = []

        # 2a. First bind directly to elements whose already-assigned refdes is in target_refs.
        # Keep radius tight on multi-board full sheets (where Q1/Q2 repeat per board!),
        # while allowing stage-wide callout legends on single-stage schematics.
        legend_name_radius = max(search_radius * 5.8, 560.0) if is_single_stage else max(search_radius * 1.8, 175.0)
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
    single_pn_toks = [t for t in tokens if t.role == "part_number" and t.assigned_element_id is None]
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
    val_toks = [t for t in tokens if t.role == "value" and t.assigned_element_id is None]
    val_matches = _solve_global_assignment(
        elements,
        val_toks,
        search_radius=search_radius,
        anchor_tokens=refdes_anchor,
        unassigned_refdes=unassigned_refs,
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


__all__ = [
    "extract_ocr_tokens",
    "annotate_elements_with_ocr",
    "classify_text_token",
    "parse_shared_legend",
]
