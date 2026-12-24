"""
Shared Vintage Electronics OCR Vocabulary, Synthetic Label Generator & `.npz` Packing Library.

Reused by `training/datagen/build_ocr_crops.py` (the canonical leak-free OCR dataset builder)
and `training/train_electronics_ocr.py`.

Glyph/font rendering lives in `ocr_glyphs.py`; crop resizing, border-stripping, scan
augmentation, and negative generation live in `ocr_augment.py`; zero-leakage exclusion
loaders live in `training/pipeline/exclusions.py`. All active symbols are re-exported here
for backward compatibility.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _load_backend_vocab_chars() -> str:
    """Import canonical `DEFAULT_VOCAB_CHARS` from `backend.ocr.electronics_ocr` (with `.venv-train` fallback)."""
    try:
        from backend.ocr.electronics_ocr import DEFAULT_VOCAB_CHARS

        return DEFAULT_VOCAB_CHARS
    except ImportError:
        src_path = REPO_ROOT / "backend" / "ocr" / "electronics_ocr.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "DEFAULT_VOCAB_CHARS":
                if node.value is not None:
                    return str(ast.literal_eval(node.value))
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "DEFAULT_VOCAB_CHARS":
                        return str(ast.literal_eval(node.value))
        raise


VOCAB_CHARS: str = _load_backend_vocab_chars()
from training.datagen.synth.ocr_augment import (
    MAX_WIDTH,
    MIN_WIDTH,
    TARGET_HEIGHT,
    _apply_gentle_real_augmentation,
    _apply_vintage_scan_augmentations,
    _can_fit_ctc_label,
    _extract_jittered_tile_crop,
    _generate_symbol_or_wire_negative,
    _strip_and_tighten_general_crop,
    _strip_red_highlights,
    generate_negative_samples,
    resize_crop_to_height,
)
from training.datagen.synth.ocr_glyphs import (
    _FONT_CACHE,
    _add_pin_enclosure,
    _arc_pts,
    _discover_italic_fonts,
    _discover_system_fonts,
    _get_pil_font,
    _render_pil_label,
    _render_vector_label,
    _split_subscript_parts,
    _vector_glyph_strokes,
    _web_gif_render_variant,
)

# ---------------------------------------------------------------------------
# Shared 47-Token Electronics-Only Vocabulary (index 0 = CTC blank)
# ---------------------------------------------------------------------------
VOCAB_LIST: List[str] = ["<blank>"] + list(VOCAB_CHARS)
VOCAB_SET: Set[str] = set(VOCAB_CHARS)

_CHAR_NORM_MAP = str.maketrans({
    "µ": "μ",
    "Μ": "M",
    "ω": "Ω",
    "Ω": "Ω",
    "×": "X",
    "÷": "/",
    "–": "-",
    "—": "-",
    "−": "-",
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "~": "-",
    "·": ".",
    "／": "/",
    "．": ".",
    "＋": "+",
    "（": "(",
    "）": ")",
    "，": ",",
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
})


def normalize_electronics_label(text: str) -> str:
    """Normalize a label strictly into the 46-char uppercase electronics vocabulary."""
    if not text:
        return ""
    s = str(text).strip().translate(_CHAR_NORM_MAP)
    out: List[str] = []
    for ch in s:
        if ch in ("μ", "Ω"):
            out.append(ch)
        else:
            u = ch.upper()
            if u in VOCAB_SET:
                out.append(u)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Zero-Leakage Exclusion Compat Wrappers (delegated to pipeline/exclusions.py)
# ---------------------------------------------------------------------------

def load_golden_exclusions(
    golden_manifest_path: Path,
    sx550_manifest_path: Path,
) -> Dict[str, Any]:
    from training.pipeline.exclusions import load_golden_and_sx550_exclusions

    return load_golden_and_sx550_exclusions(golden_manifest_path, sx550_manifest_path)


def _load_gemini_val_exclusions(
    gemini_dir: Path,
) -> Tuple[Set[str], Set[str], Dict[str, List[Tuple[int, int, int, int]]]]:
    """Load val tile_ids, crop SHA-256s, and parent-sheet rects from Gemini OCR dataset val split."""
    from training.pipeline.exclusions import load_gemini_val_exclusions

    return load_gemini_val_exclusions(gemini_dir)


# ---------------------------------------------------------------------------
# Domain-Matched Vintage Label Samplers
# ---------------------------------------------------------------------------

_REFDES_PREFIX_WEIGHTS = [
    ("R", 28), ("C", 28), ("Q", 12), ("D", 10),
    ("VR", 4), ("VC", 3), ("TC", 3), ("ZD", 3),
    ("IC", 3), ("L", 3), ("T", 2), ("U", 2),
    ("TR", 1), ("CR", 1), ("RV", 1), ("J", 1),
]
_REFDES_PREFIXES = [p for p, _ in _REFDES_PREFIX_WEIGHTS]
_REFDES_WEIGHTS = [w for _, w in _REFDES_PREFIX_WEIGHTS]

_HARD_2DIGIT_NUMS = [
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    22, 24, 25, 27, 28, 30, 31, 32, 34, 36, 37, 38, 42, 43, 46, 47, 50,
    51, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 67, 68, 69, 70, 71, 73, 75, 77,
    79, 81, 87, 94, 97,
]
_HARD_3DIGIT_NUMS = [
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 114, 115, 117, 118, 120, 121, 122, 123, 124,
    201, 207, 215, 301, 305, 307, 308, 311, 405, 406, 410, 413, 414, 415, 416, 419, 421, 423, 424, 426, 427, 428, 429, 430, 443,
    501, 502, 504, 508, 602, 701, 702, 717, 721, 723, 725, 807, 809, 902, 906, 907, 908, 911, 912,
]

_NOMINAL_VALUES_CORE = [
    "100K", "4.7M", "2.2K", "47/25", "100/35", "0.01", "47P", "3.9K", "560", "10/16", "0.47/50",
    "10K", "47K", "22K", "33K", "68K", "82K", "15K", "18K", "12K", "1.2K", "1.5K", "1.8K",
    "2.7K", "3.3K", "5.6K", "6.8K", "8.2K", "1K", "1M", "2.2M", "4.7K", "220K", "470K", "560K",
    "680K", "150K", "270K", "330K", "390K", "820K", "910K", "110K", "240K", "430K", "51K", "62K",
    "75K", "11K", "3.6K", "4.3K", "510", "300", "220", "150", "100", "470", "680", "22", "10",
    "4.7", "0.47", "0.22", "100K(B)", "50K(A)", "250K(B)", "10K(B)",
    "100KA2", "50KB1", "250KA1", "10KB", "50KA", "100KB", "15KM", "10KJ", "47KM",
    "5P0.47", "2P390", "1P4.7", "1P47", "2P10", "S100(1)", "S2.2K(1)", "S330(1)", "150(5W)",
    "100/16", "100/25", "100/50", "220/16", "220/25", "220/35", "470/25", "470/35", "47/16",
    "47/50", "10/25", "10/35", "10/50", "22/16", "22/25", "33/16", "4.7/25", "4.7/50", "3.3/50",
    "4.7/35", "4.7/35L", "10/25L", "1/50L", "0.47/35", "0.47/10", "0.33/10", "470/6", "6800/35", "0.01/500", "0.01/500X4",
    "2.2/50", "1/50", "0.47/25", "0.22/50", "0.1/50", "1000/35", "2200/50",
    "0.047", "0.022", "0.033", "0.068", "0.001", "0.0022", "0.0039", "0.0047", "0.0033", "0.1", "0.22",
    "10P", "15P", "22P", "33P", "56P", "68P", "100P", "150P", "220P", "330P", "470P", "560P", "1000P", "2200P", "5600P",
    "1N", "1.5N", "2.2N", "3.3N", "4.7N", "6.8N", "10N", "15N", "22N", "33N", "47N", "68N", "100N", "220N", "470N",
    "1K5", "2K2", "3K3", "3K9", "4K7", "6K8", "8K2", "1N5", "2N2", "4N7", "22N", "10N", "100N", "47N",
    "10μF", "4.7μF", "100μF", "0.01μF", "2.2μH", "4.7μH", "10μH", "18μH", "47μH", "100μH",
    "(K)0.01", "(K)0.047", "(M)0.022", "470/6.3", "100/6.3", "47/6.3", "470Ω", "100Ω",
    "+12V", "-12V", "+15V", "-15V", "+35V",
]

_PART_NUMBERS_CORE = [
    "2SC1312", "2SC945A", "2SC945", "2SC461", "2SC1815", "2SC1775", "2SC828", "2SC1919", "2SC1345",
    "2SA733", "2SA725", "2SA726", "2SA1015", "2SA798", "2SA872", "2SB507", "2SB541", "2SD313", "2SD388",
    "2SK30AW", "2SK30A", "2SK61", "2SK68A", "2SJ49", "3SK45", "3SK35",
    "HA1137", "HA1137W", "HA1138", "HA1156W-P", "HA1156W", "HA11211", "HA1196", "HA1201",
    "TA7136P", "TA7061AP", "TA7205P", "TA7317P", "LA1235", "LA3350", "LA1222",
    "UPC1161", "UPC1161C3", "UPC577H", "μPC577H", "μPC1161", "μPC1161C3",
    "RC4558", "RC4558P-L", "NE5532", "TL072", "LM741", "LM358", "UA741", "IG02920", "STK-463",
    "OPA2134", "OPA134", "OPA2604", "LM4562", "OP07", "OP27",
    "1S2473", "1S1555", "1S1885", "1S2076", "1S188FM", "1N4148", "1N4004", "1N4733A", "1N60",
    "WZ-140", "WZ-061", "WZ-130", "02Z15A", "02Z12A", "MZ-140", "RD13E", "EQA01-13R", "SIB01-02",
    "STV3H", "W06A", "M4C-41",
    "BC109", "BC107", "BC547B", "BC549", "BC557", "BC559", "BC548", "BC558", "BD139", "BD140",
    "2N2222", "2N3904", "2N3906", "2N5457", "TIP31C",
]

_SINGLE_TERMINAL_LETTERS = [
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "P", "N", "H", "V", "M", "T", "X", "Y", "F", "I",
]

_SHORT_TAGS_CORE = [
    "IN", "OUT", "GND", "GND", "GND", "+VE", "-VE", "+B", "-B", "B+", "B-", "T.P.", "TP", "NC", "COM",
    "VCC", "VEE", "VDD", "VSS", "AC", "DC", "AM", "FM", "IF", "RF", "AF",
    "CH", "CH1", "CH2", "AUX", "MIC", "TAPE", "PHONO", "REC", "PB", "MON",
    "ANT", "OSC", "DET", "MPX", "AGC", "AFC", "MONO", "STEREO", "SP", "PWR",
    "S.MET", "MUT", "DIN", "PLAY", "BIAS", "N.F.", "R CH", "L CH", "AM ANT",
    "FM-IF", "FM IF", "AR ANT", "VOLUME", "CONTROL", "TUNER", "POWER", "FILTER",
    "DRIVER", "BUFFER", "MUTING", "OUTPUT", "INPUT", "X2", "2/2", "1/2", "(B1)",
    "OFF", "ON", "LO", "HI", "L-CH", "R-CH", "SW", "FUSE", "LAMP", "METER",
    "1/4W", "1/2W", "1W", "2W", "5W", "3W", "1/8W", "ET", "IND",
]

_VOLTAGES_AND_CURRENTS_CORE = [
    "0V", "0.1V", "0.2V", "0.3V", "0.5V", "0.6V", "0.7V", "0.8V", "1.1V", "1.2V",
    "1.5V", "1.8V", "2.1V", "2.4V", "2.7V", "3.0V", "3.3V", "4.5V", "4.8V", "5V",
    "5.2V", "6V", "6.2V", "6.3V", "6.8V", "7.5V", "8.4V", "9V", "10V", "10.5V",
    "11.5V", "12V", "12.4V", "12.5V", "13V", "13.2V", "13.5V", "14.2V", "15V",
    "18V", "19V", "21V", "22V", "24V", "25V", "28V", "28.5V", "30V", "32V", "35V",
    "38V", "40V", "42V", "45V", "50V", "63V", "100V", "120V", "220V", "240V",
    "-0.6V", "-0.7V", "-1.2V", "-3.3V", "-5V", "-6.2V", "-12V", "-12.5V", "-13.2V",
    "-15V", "-18V", "-24V", "-28V", "-30V", "-32V", "-35V", "-40V", "-42V", "-45V",
    "+0.6V", "+1.2V", "+3.3V", "+5V", "+6.2V", "+12V", "+12.4V", "+13.2V", "+13.5V",
    "+15V", "+18V", "+24V", "+28V", "+30V", "+32V", "+35V", "+40V", "+42V", "+45V",
    "1MA", "2MA", "5MA", "10MA", "15MA", "20MA", "25MA", "30MA", "50MA", "100MA",
    "200MA", "300MA", "500MA", "1A", "1.5A", "2A", "3A", "5A", "50μA", "100μA",
    "5MV", "10MV", "50MV", "100MV", "200MV", "500MV",
    "10.7MHZ", "455KHZ", "19KHZ", "38KHZ", "1KHZ", "50HZ", "60HZ",
]

_BARE_NUMBERS_CORE = [
    "10", "12", "15", "18", "22", "27", "33", "39", "47", "51", "56", "62", "68",
    "75", "82", "91", "100", "110", "120", "130", "150", "160", "180", "200", "220",
    "240", "270", "300", "330", "360", "390", "430", "470", "510", "560", "620",
    "680", "750", "820", "910", "1000", "1200", "1500", "2200", "3300", "4700",
    "0.001", "0.0022", "0.0033", "0.0047", "0.01", "0.022", "0.033", "0.047",
    "0.068", "0.1", "0.22", "0.33", "0.47", "0.68", "1.0", "1.2", "1.5", "2.2",
    "3.3", "4.7", "6.8", "8.2", "12.4", "13.2", "28.5",
]


def _sample_pin_number_label(rng: random.Random) -> Tuple[str, bool]:
    """Return `(label, add_enclosure)` for single digits `0..9` and pin numbers `10..28`."""
    r = rng.random()
    if r < 0.56:
        lbl = str(rng.randint(0, 9))
        add_box = rng.random() < 0.34
    elif r < 0.90:
        lbl = str(rng.randint(10, 28))
        add_box = rng.random() < 0.36
    elif r < 0.96:
        lbl = str(rng.choice([30, 32, 36, 40, 42, 44, 48]))
        add_box = rng.random() < 0.25
    else:
        lbl = f"({rng.randint(1, 16)})"
        add_box = False
    return lbl, add_box


def _sample_short_tag_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.44:
        if rng.random() < 0.72:
            return rng.choice(["B", "E", "C", "G", "D", "S", "L", "R"])
        return rng.choice(_SINGLE_TERMINAL_LETTERS)
    if r < 0.84:
        return rng.choice(_SHORT_TAGS_CORE)
    pfx = rng.choice(["TP", "TP-", "SW", "S", "CN", "J", "P", "F", "B", "PL", "RY"])
    return f"{pfx}{rng.randint(1, 12)}"


def _sample_voltage_label(rng: random.Random) -> str:
    if rng.random() < 0.65:
        lbl = rng.choice(_VOLTAGES_AND_CURRENTS_CORE)
    else:
        sign = rng.choices(["", "+", "-"], weights=[45, 27, 28], k=1)[0]
        if rng.random() < 0.55:
            whole = rng.randint(0, 48)
            frac = rng.randint(0, 9)
            val = f"{whole}.{frac}" if (whole < 30 and rng.random() < 0.75) else str(whole)
            unit = "V"
        elif rng.random() < 0.75:
            val = str(rng.choice([1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 80, 100, 150, 200, 300, 500]))
            unit = rng.choice(["MA", "MV", "μA"])
            sign = ""
        else:
            val = rng.choice(["0.5", "1", "1.5", "2", "2.5", "3", "5"])
            unit = "A"
            sign = ""
        lbl = f"{sign}{val}{unit}"
    if rng.random() < 0.14:
        lbl = f"({lbl})"
    return lbl


def _sample_refdes_label(rng: random.Random) -> str:
    pref = rng.choices(_REFDES_PREFIXES, weights=_REFDES_WEIGHTS, k=1)[0]
    r = rng.random()
    if pref in ("VR", "VC", "TC", "ZD", "IC", "L", "T", "U", "TR", "CR", "RV", "J"):
        if r < 0.32:
            num = rng.randint(1, 9)
        elif r < 0.78:
            num = rng.randint(10, 99)
        else:
            num = rng.choice([101, 102, 103, 104, 201, 301, 401, 701, 702, 704, 901])
    else:
        if r < 0.22:
            num = rng.randint(1, 9)
        elif r < 0.45:
            num = rng.choice(_HARD_2DIGIT_NUMS)
        elif r < 0.68:
            num = rng.randint(10, 99)
        elif r < 0.85:
            num = rng.choice(_HARD_3DIGIT_NUMS)
        else:
            num = rng.randint(100, 999)

    suffix = ""
    if pref in ("U", "IC", "VR") and rng.random() < 0.16:
        suffix = rng.choice(["A", "B"])
    elif pref in ("R", "C") and num <= 20 and rng.random() < 0.05:
        suffix = rng.choice(["L", "R"])
    return f"{pref}{num}{suffix}"


def _sample_value_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return rng.choice(_BARE_NUMBERS_CORE)
    if r < 0.72:
        return rng.choice(_NOMINAL_VALUES_CORE)
    mode = rng.random()
    e12 = ["1", "1.2", "1.5", "1.8", "2.2", "2.7", "3.3", "3.9", "4.7", "5.6", "6.8", "8.2",
           "10", "12", "15", "18", "22", "27", "33", "39", "47", "51", "56", "62", "68", "75", "82", "91",
           "100", "120", "150", "180", "220", "270", "330", "390", "470", "510", "560", "680", "820"]
    if mode < 0.40:
        return f"{rng.choice(e12)}{rng.choice(['K', 'M', '', 'Ω'])}"
    if mode < 0.72:
        cap = rng.choice(["0.1", "0.22", "0.47", "1", "2.2", "3.3", "4.7", "10", "22", "33", "47", "100", "220", "330", "470", "1000"])
        v = rng.choice(["6", "6.3", "10", "16", "25", "35", "50", "63", "100"])
        return f"{cap}/{v}"
    if mode < 0.90:
        return f"{rng.choice(['10', '15', '22', '33', '47', '56', '68', '100', '150', '220', '330', '470', '1000'])}{rng.choice(['P', 'PF'])}"
    return f"{rng.choice(['0.001', '0.0022', '0.0033', '0.0047', '0.01', '0.022', '0.033', '0.047', '0.068', '0.1', '0.22', '0.47'])}"


def _sample_part_number_label(rng: random.Random) -> str:
    if rng.random() < 0.62:
        return rng.choice(_PART_NUMBERS_CORE)
    fam = rng.random()
    if fam < 0.45:
        letter = rng.choice(["A", "B", "C", "D", "K", "J"])
        num = rng.randint(100, 2999)
        if rng.random() < 0.24:
            suf = rng.choice(["(C,D)", "(O,Y)", "(Y,GR)", "(P,Q)", "(B,C)", "(R,O)", "(BL,GR)", "(Q,R)", "(D,E)"])
        else:
            suf = rng.choice(["", "", "A", "B", "AW", "Y", "GR", "BL", "-O", "-Y", "-GR", "-BL", "-P", "-G"])
        return f"2S{letter}{num}{suf}"
    if fam < 0.72:
        pfx = rng.choice(["HA", "TA", "LA", "LM", "NE", "RC", "UPC", "μPC", "AN", "IG", "STK-"])
        num = rng.randint(300, 12999) if pfx != "STK-" else rng.randint(400, 499)
        suf = rng.choice(["", "P", "W", "W-P", "P-L", "AP", "C", "H", "C3"])
        return f"{pfx}{num}{suf}"
    if fam < 0.90:
        return rng.choice([
            f"1S{rng.randint(1000, 2999)}{rng.choice(['', '', 'X2'])}",
            f"1S {rng.randint(1000, 2999)}X2",
            f"1N{rng.randint(4001, 5819)}{rng.choice(['', 'A'])}",
            f"WZ-{rng.randint(50, 240):03d}",
            f"02Z{rng.randint(5, 24)}{rng.choice(['A', 'B'])}",
            f"ERC{rng.randint(1, 9):02d}-{rng.randint(1, 20):02d}",
            f"RD{rng.randint(5, 24)}{rng.choice(['E', 'F', 'A'])}",
        ])
    return rng.choice([f"BC{rng.randint(107, 560)}", f"2N{rng.randint(2219, 5551)}"])


def generate_synthetic_samples(
    count: int,
    seed: int,
    font_paths: Sequence[str],
    *,
    split_tag: str = "train",
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    italic_fonts = _discover_italic_fonts()
    samples: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(count):
        r = rng.random()
        add_enclosure = False
        is_short = False
        if r < 0.26:
            label = _sample_refdes_label(rng)
            category = "synth_refdes_subscript"
            is_sub = True
            is_ref = True
        elif r < 0.38:
            label = _sample_refdes_label(rng)
            category = "synth_refdes_full"
            is_sub = False
            is_ref = True
        elif r < 0.52:
            label, add_enclosure = _sample_pin_number_label(rng)
            category = "synth_pin_number"
            is_sub = False
            is_ref = False
            is_short = True
        elif r < 0.63:
            label = _sample_short_tag_label(rng)
            category = "synth_short_tag"
            is_sub = False
            is_ref = False
            is_short = len(label) <= 2
        elif r < 0.74:
            label = _sample_voltage_label(rng)
            category = "synth_voltage"
            is_sub = False
            is_ref = False
            add_enclosure = rng.random() < 0.18
        elif r < 0.89:
            label = _sample_value_label(rng)
            category = "synth_value"
            is_sub = False
            is_ref = False
        else:
            label = _sample_part_number_label(rng)
            category = "synth_part_number"
            is_sub = False
            is_ref = False

        label = normalize_electronics_label(label)
        if not label:
            continue

        use_vector = (not font_paths) or (rng.random() < 0.50)
        if "μ" in label or "Ω" in label:
            use_vector = True

        web_italic = (
            (not use_vector)
            and bool(italic_fonts)
            and category == "synth_refdes_full"
            and (rng.random() < 0.30)
        )
        web_lower = (
            (not use_vector)
            and category in ("synth_value", "synth_short_tag")
            and (rng.random() < 0.42)
        )
        bitmap_gif = (not use_vector) and (web_italic or web_lower or (rng.random() < 0.16))

        if use_vector:
            raw_img = _render_vector_label(label, rng, is_subscript=is_sub)
        else:
            f_pool = italic_fonts if web_italic else font_paths
            r_txt = _web_gif_render_variant(label, category, rng) if web_lower else label
            raw_img = _render_pil_label(
                label,
                f_pool,
                rng,
                is_subscript=is_sub,
                render_text=r_txt,
                bitmap_gif_mode=bitmap_gif,
            )

        if add_enclosure:
            raw_img = _add_pin_enclosure(raw_img, rng, box_only=(category == "synth_voltage"))

        aug_img = _apply_vintage_scan_augmentations(raw_img, rng, is_refdes=is_ref, is_short=is_short)
        samples.append({
            "id": f"synth_{split_tag}_{i:06d}",
            "label": label,
            "category": category,
            "brand": "synthetic",
            "tile_id": f"synth_{split_tag}",
            "source": "synthetic_vector" if use_vector else "synthetic_pil",
            "image": aug_img,
        })

        if (i + 1) % 5000 == 0 or (i + 1) == count:
            print(f"[synth_{split_tag}] generated {i + 1}/{count} ({time.time() - t0:.1f}s)")

    return samples


# ---------------------------------------------------------------------------
# Fast Packed `.npz` + JSONL Manifest Writer + Visual Sanity Mosaic
# ---------------------------------------------------------------------------

def save_packed_split(
    samples: Sequence[Dict[str, Any]],
    npz_path: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """Pack variable-width `h=48` grayscale uint8 crops into a single fast `.npz` + JSONL."""
    total_cols = sum(int(s["image"].shape[1]) for s in samples)
    strip = np.empty((TARGET_HEIGHT, total_cols), dtype=np.uint8)
    offsets = np.empty(len(samples), dtype=np.int64)
    widths = np.empty(len(samples), dtype=np.int32)
    labels: List[str] = []
    categories: List[str] = []
    sources: List[str] = []

    cursor = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for i, s in enumerate(samples):
            im = s["image"]
            assert im.shape[0] == TARGET_HEIGHT and im.dtype == np.uint8
            w = int(im.shape[1])
            strip[:, cursor : cursor + w] = im
            offsets[i] = cursor
            widths[i] = w
            cursor += w
            labels.append(s["label"])
            categories.append(s["category"])
            sources.append(s["source"])
            meta = {
                "idx": i,
                "id": s["id"],
                "label": s["label"],
                "width": w,
                "category": s["category"],
                "brand": s.get("brand", ""),
                "tile_id": s.get("tile_id", ""),
                "source": s["source"],
            }
            if "png_path" in s:
                meta["png_path"] = s["png_path"]
            mf.write(json.dumps(meta, ensure_ascii=False) + "\n")

    np.savez(
        npz_path,
        pixels=strip,
        offsets=offsets,
        widths=widths,
        labels=np.array(labels, dtype=object),
        categories=np.array(categories, dtype=object),
        sources=np.array(sources, dtype=object),
        height=np.int32(TARGET_HEIGHT),
    )
    return {
        "count": len(samples),
        "total_cols": total_cols,
        "categories": dict(Counter(categories)),
        "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
    }


def write_sample_mosaic(
    real_samples: Sequence[Dict[str, Any]],
    synth_samples: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    rng = random.Random(42)
    real_pick = rng.sample(list(real_samples), min(20, len(real_samples))) if real_samples else []
    synth_sub = [s for s in synth_samples if s["category"] == "synth_refdes_subscript"]
    synth_other = [s for s in synth_samples if s["category"] != "synth_refdes_subscript"]
    synth_pick = (
        rng.sample(synth_sub, min(16, len(synth_sub)))
        + rng.sample(synth_other, min(14, len(synth_other)))
    )
    picks = real_pick + synth_pick
    if not picks:
        return

    cell_w, cell_h = 200, 70
    cols = 5
    rows = int(math.ceil(len(picks) / float(cols)))
    canvas = np.full((rows * cell_h, cols * cell_w), 242, dtype=np.uint8)
    for idx, s in enumerate(picks):
        r, c = divmod(idx, cols)
        y0, x0 = r * cell_h, c * cell_w
        im = s["image"]
        scale = min(1.0, (cell_w - 10) / float(max(1, im.shape[1])))
        nw = max(8, int(round(im.shape[1] * scale)))
        nh = max(8, int(round(im.shape[0] * scale)))
        rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas[y0 + 3 : y0 + 3 + nh, x0 + 5 : x0 + 5 + nw] = rs
        tag = f"{s['label']} [{s['category'].replace('synth_', 's_').replace('real_', 'r_')[:14]}]"
        cv2.putText(canvas, tag, (x0 + 5, y0 + cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, 30, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), 200, 1)
    cv2.imwrite(str(out_path), canvas)


__all__ = [
    "MAX_WIDTH",
    "MIN_WIDTH",
    "TARGET_HEIGHT",
    "VOCAB_CHARS",
    "VOCAB_LIST",
    "VOCAB_SET",
    "_FONT_CACHE",
    "_add_pin_enclosure",
    "_apply_gentle_real_augmentation",
    "_apply_vintage_scan_augmentations",
    "_arc_pts",
    "_can_fit_ctc_label",
    "_discover_italic_fonts",
    "_discover_system_fonts",
    "_extract_jittered_tile_crop",
    "_generate_symbol_or_wire_negative",
    "_get_pil_font",
    "_load_gemini_val_exclusions",
    "_render_pil_label",
    "_render_vector_label",
    "_sha256_file",
    "_split_subscript_parts",
    "_strip_and_tighten_general_crop",
    "_strip_red_highlights",
    "_vector_glyph_strokes",
    "_web_gif_render_variant",
    "generate_negative_samples",
    "generate_synthetic_samples",
    "load_golden_exclusions",
    "normalize_electronics_label",
    "resize_crop_to_height",
    "save_packed_split",
    "write_sample_mosaic",
]
