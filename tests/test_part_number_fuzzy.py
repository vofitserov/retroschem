"""Part-number OCR repair corpus.

Cases harvested from the docstrings/comments of the former per-part repair rules in
backend/ocr/repair.py plus negatives (values / refdes / clipped fragments that must not be
rewritten into a known part). Real-OCR pairs live in tests/data/ocr_pn_corpus.json and are
scored by tests/data/score_pn_corpus.py.
"""

import pytest

from backend.ocr.classify import classify_text_token
from backend.ocr.repair import _repair_part_number_ocr

# (raw OCR string, expected repaired part number)
REPAIR_CASES = [
    ("2SC1815x2", "2SC1815"),
    ("STK-463/2", "STK-463"),
    ("2SC458C,D", "2SC458C"),
    ("2SC1815-Y,GR", "2SC1815"),
    ("2SC1923-O", "2SC1923-O"),
    ("2SC1815-GR", "2SC1815-GR"),
    ("2SA733-P", "2SA733-P"),
    ("STV3HX", "STV3H"),
    ("1S1886K4", "1S1886"),
    ("QPA,2134", "OPA2134"),
    ("QPA2134", "OPA2134"),
    ("0PA2134", "OPA2134"),
    ("LO.025C1312", "2SC1312"),
    ("Q2SK55", "2SK55"),
    ("11S2473", "1S2473"),
    ("HA-11211", "HA11211"),
    ("HA/1211", "HA11211"),
    ("HA/211", "HA/211"),  # needs a mid-string insertion: not restored (old halftone-specific regex)
    ("PC16C", "UPC16C"),
    ("DeW06A", "W06A"),
    ("D11S2473", "1S2473"),
    ("ERCO1-02", "ERC01-02"),
    ("ERC01-O2", "ERC01-02"),
    ("ERC0I-02", "ERC01-02"),
    ("ERC0102", "ERC01-02"),
    ("WO6A", "W06A"),
    ("WO3B", "W03B"),
    ("μPC1161", "UPC1161"),
    ("µPC577H", "UPC577H"),
    ("APC577H", "UPC577H"),
    ("C577H", "UPC577H"),  # clipped stylized 'μP' with SIP package letter 'H' (not a RefDes suffix)
    ("RC4558P-I", "RC4558P-L"),
    ("1G02920", "IG02920"),
    ("602950", "IG02950"),
    ("1555", "1S1555"),  # short bare number: clipped prefix only
    ("1G02950", "IG02950"),
    ("STV-3H", "STV3H"),
    ("M4C-4D", "M4C-4D"),  # D/1 is not a glyph confusion
    ("M4C-4I", "M4C-41"),
    ("M4C41", "M4C-41"),
    ("02ZI5A", "02Z15A"),
    ("O2Z15A", "02Z15A"),
    ("02Z1SA", "02Z15A"),
    ("25A726", "2SA726"),
    ("25C1312", "2SC1312"),
    ("25K30AW", "2SK30AW"),
    ("25C1923-O", "2SC1923-O"),
    ("152473", "1S2473"),
    ("IS2473", "1S2473"),
    ("ISI885", "1S1885"),
    ("1S2413", "1S2413"),  # valid JIS shape, 7/1 not a confusion (old rule was dead code)
    ("2SC7436", "2SC7436"),  # old one-off literal; not an OCR confusion
    ("HAJI3T", "HA1137"),
    ("HAJ13T", "HA1137"),
    ("HAJ156W", "HA1156W"),
    ("1156W-P", "HA1156W-P"),
    ("0P07", "OP07"),
    ("SA725", "2SA725"),
    ("SC1312", "2SC1312"),
    ("C1312", "2SC1312"),
    ("TA7136P1", "TA7136P"),
    ("A1201", "HA1201"),  # same-kind tie (HA1201 / LA1201): earlier curated entry
    ("A7060", "TA7060"),
    ("2SC4580", "2SC458C"),
    ("2SAT33", "2SA733"),
    ("2SK3OAW", "2SK30AW"),
    ("WZ140", "WZ-140"),
    ("BZ320", "BZ-320"),
    ("1Z-140", "1Z-140"),  # 1/W is not a glyph confusion
    ("HZ61B", "HZ61B"),  # interior insertion on a 4-char part exceeds the bound
    ("HZ6IB", "HZ6IB"),
    ("C2320", "2SC2320"),
    ("2473", "1S2473"),
    ("2473X2", "1S2473"),
    ("WZ1300R", "WZ-130"),
    ("HZ6B1", "HZ6B"),
    # Clean known / family parts must pass through untouched
    ("2SC1815", "2SC1815"),
    ("2SC1816", "2SC1816"),
    ("BC547B", "BC547B"),
    ("1N4148", "1N4148"),
    ("NE5532", "NE5532"),
    ("TA7136P", "TA7136P"),
    ("HA12010", "HA12010"),  # valid 5-digit IC must not be truncated to HA1201
    ("A-7054P", "TA-7054P"),  # hyphen variants TA-7054P / TA7054P in lexicon must not self-cancel
    ("1235", "1235"),  # bare 4-digit number must not hallucinate IC LA1235
]

# Tokens that must NOT classify as a part number (values, refdes, clipped fragments)
NON_PART_TOKENS = [
    "100K", "4.7K", "47U", "0.01", "2200", "1000", "220", "1.5K", "25V", "16V", "470P",
    "R101", "C105", "L201", "L202", "100/6", "1001", "2SC49", "Q101", "D2", "VR1", "2SC13", "2SA72", "560", "22K", "33U", "1M",
]


@pytest.mark.parametrize("raw,expected", REPAIR_CASES)
def test_part_number_repair_corpus(raw, expected):
    assert _repair_part_number_ocr(raw) == expected


@pytest.mark.parametrize("tok", NON_PART_TOKENS)
def test_non_part_tokens_not_rewritten(tok):
    assert classify_text_token(tok)["role"] != "part_number"
