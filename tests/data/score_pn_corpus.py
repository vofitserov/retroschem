#!/usr/bin/env python3
"""Score part-number OCR repair on the real-OCR corpus (tests/data/ocr_pn_corpus.json).

part_acc      = GT part_number boxes whose raw OCR classifies as part_number with the GT text
part_role     = GT part_number boxes classified as part_number (any text)
false_part    = GT value/refdes/voltage/pin/number/net boxes wrongly classified as part_number
Usage: python tests/data/score_pn_corpus.py [--dump OUT.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from backend.ocr.classify import classify_text_token  # noqa: E402

NON_PART = {"value", "refdes", "voltage", "pin_number", "number", "net_label"}


def norm_pn(s: str) -> str:
    s = s.upper().replace(" ", "").replace("Μ", "U").replace("µ", "U").replace("μ", "U")
    s = re.sub(r"\([A-Z,.]+\)$", "", s)  # hFE rank list '(O,Y)'
    s = re.sub(r"[X×]\d+$", "", s)  # multiplicity
    return s


def main() -> None:
    rows = json.loads((REPO / "tests/data/ocr_pn_corpus.json").read_text())
    n_part = ok = role_ok = n_neg = false_part = 0
    dump = []
    for r in rows:
        info = classify_text_token(r["raw"])
        is_part = info.get("role") == "part_number"
        txt = norm_pn(str(info.get("text", "")))
        rec = {"raw": r["raw"], "gt": r["gt"], "cat": r["cat"], "role": info.get("role"), "text": info.get("text")}
        if r["cat"] == "part_number":
            n_part += 1
            role_ok += is_part
            good = is_part and txt == norm_pn(r["gt"])
            ok += good
            rec["ok"] = bool(good)
            dump.append(rec)
        elif r["cat"] in NON_PART:
            n_neg += 1
            false_part += is_part
            if is_part:
                rec["ok"] = False
                dump.append(rec)
    res = {
        "n_part": n_part, "part_acc": round(ok / max(1, n_part), 4), "part_role": round(role_ok / max(1, n_part), 4),
        "n_nonpart": n_neg, "false_part": false_part, "false_part_rate": round(false_part / max(1, n_neg), 4),
    }
    print(json.dumps(res))
    if "--dump" in sys.argv:
        Path(sys.argv[sys.argv.index("--dump") + 1]).write_text(json.dumps(dump, indent=0, ensure_ascii=False))


if __name__ == "__main__":
    main()
