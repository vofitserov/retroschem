"""Codemod: replace duplicated helper functions with backend.common.geometry."""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def remove_toplevel_def(src: str, name: str) -> str:
    lines = src.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith(f"def {name}("))
    end = start + 1
    while end < len(lines):
        l = lines[end]
        if l.strip() and not l.startswith((" ", "\t", ")")) and not l.startswith("#"):
            break
        end += 1
    # drop trailing blank lines belonging to the def
    return "".join(lines[:start]) + "".join(lines[end:])


def add_import(src: str, line: str) -> str:
    if line in src:
        return src
    lines = src.splitlines(keepends=True)
    # insert after the last top-level import in the import block
    last = 0
    for i, l in enumerate(lines[:200]):
        if l.startswith(("import ", "from ")) and not l.startswith("from __future__"):
            last = i
            # handle multi-line parenthesized imports
            if l.rstrip().endswith("("):
                j = i
                while not lines[j].rstrip().endswith(")"):
                    j += 1
                last = j
    lines.insert(last + 1, line + "\n")
    return "".join(lines)


EDITS = {
    "backend/vector_decomp/coil_pin_detector.py": dict(
        remove=["_estimate_local_stroke_width"],
        imp="from ..common.geometry import local_stroke_width",
        sub=[("_estimate_local_stroke_width(clean_ink, el.bbox)", "local_stroke_width(clean_ink, el.bbox, default=2.4, round_pad=True)")],
    ),
    "backend/vector_decomp/variable_passive_detector.py": dict(
        remove=["_estimate_local_stroke_width"],
        imp="from ..common.geometry import local_stroke_width",
        sub=[("_estimate_local_stroke_width(ink, el.bbox)", "local_stroke_width(ink, el.bbox, default=2.5)")],
    ),
    "backend/vector_decomp/wire_repair.py": dict(
        remove=["_estimate_stroke_width"],
        imp="from ..common.geometry import stroke_width",
        sub=[("_estimate_stroke_width(bin_u8)", "estimate_wire_stroke_width(bin_u8)")],
        append=(
            "\n\ndef estimate_wire_stroke_width(binary):\n"
            "    \"\"\"Wire-tuned stroke width (65th percentile of distance transform).\"\"\"\n"
            "    return stroke_width(binary, percentile=65, offset=-0.6, lo=1.0, hi=6.0, default=1.8, mask_size=5)\n"
        ),
    ),
    "backend/vector_decomp/external_ports.py": dict(
        sub=[
            ("from .wire_repair import _estimate_stroke_width, detect_dotted_dashed_outlines",
             "from .wire_repair import detect_dotted_dashed_outlines, estimate_wire_stroke_width"),
            ("_estimate_stroke_width(bin_u8)", "estimate_wire_stroke_width(bin_u8)"),
        ],
    ),
    "backend/vector_decomp/layers.py": dict(
        remove=["_bbox_iou_xywh"],
        imp="from ..common.geometry import iou_xywh",
        sub=[
            ("from .wire_repair import _estimate_stroke_width, detect_dotted_dashed_outlines",
             "from .wire_repair import detect_dotted_dashed_outlines, estimate_wire_stroke_width"),
            ("_estimate_stroke_width(bin_u8)", "estimate_wire_stroke_width(bin_u8)"),
            ("_bbox_iou_xywh(cand.bbox, k.bbox)", "iou_xywh(cand.bbox, k.bbox)"),
        ],
    ),
    "backend/vector_decomp/text_remover.py": dict(
        remove=["estimate_stroke_width"],
        imp="from ..common.geometry import stroke_width",
        sub=[
            ("estimate_stroke_width(bin_u8)", "stroke_width(bin_u8)"),
            ("estimate_stroke_width(bin_small)", "stroke_width(bin_small)"),
            ('    "estimate_stroke_width",\n', ""),
        ],
    ),
    "backend/vector_decomp/large_sheet_pipeline.py": dict(
        remove=["_estimate_tile_stroke_width"],
        imp="from ..common.geometry import stroke_width",
        sub=[("_estimate_tile_stroke_width(binary)", "stroke_width(binary, hi=5.5)")],
    ),
    "backend/self_improve/teacher_distiller.py": dict(
        remove=["_bbox_iou_xywh"],
        imp="from ..common.geometry import iou_xywh",
        sub=[("_bbox_iou_xywh(", "iou_xywh(")],
    ),
    "backend/self_improve/text_removal_loop.py": dict(
        remove=["_bbox_iou_xywh"],
        imp="from ..common.geometry import iou_cover_xywh",
        sub=[("_bbox_iou_xywh(", "iou_cover_xywh(")],
    ),
    "backend/self_improve/upload_harvester.py": dict(
        remove=["_rect_iou"],
        imp="from ..common.geometry import iou_xywh",
        sub=[("_rect_iou(", "iou_xywh(")],
    ),
    "backend/vision_model/tiler.py": dict(
        remove=["_box_iou_xyxy"],
        imp="from ..common.geometry import iou_xyxy",
        sub=[("_box_iou_xyxy(", "iou_xyxy(")],
    ),
}

for rel, spec in EDITS.items():
    p = REPO / rel
    src = p.read_text()
    for name in spec.get("remove", []):
        src = remove_toplevel_def(src, name)
    for old, new in spec.get("sub", []):
        if old not in src:
            raise SystemExit(f"{rel}: pattern not found: {old!r}")
        src = src.replace(old, new)
    if spec.get("imp"):
        src = add_import(src, spec["imp"])
    if spec.get("append"):
        src = src.rstrip("\n") + spec["append"]
    p.write_text(src)
    print("edited", rel)
