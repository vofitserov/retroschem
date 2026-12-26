"""Unit & architecture-invariant tests for Wave 7 shared registries and root/browser cleanups.

Verifies:
  1. `VINTAGE_MODELS` externalized to `backend/common/vintage_models.json` with exact parity
     and identity re-export in `backend/vintage_library.py`.
  2. Strict zero-upward-import invariant across ALL modules in `backend/common/`.
  3. Cold-start pure-stdlib isolation for `backend.common.{part_registry,image_headers,dataset_registry}`
     and `backend.training_browser.{parsers,catalog}`.
  4. Full unit coverage & single-source wiring for `backend/common/image_headers.py`.
  5. Full unit coverage, drift reconciliation & wiring for `backend/common/dataset_registry.py`.
  6. Unit coverage for all 5 extracted annotation parsers in `backend/training_browser/parsers.py`.
  7. Root backend dedup between `backend/netlist.py` and `backend/ltspice_asc.py`.
"""

from __future__ import annotations

import ast
import base64
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from backend import fullres_previews, ltspice_asc, netlist, storage_payments, vintage_library
from backend.common import dataset_registry, image_headers, part_registry
from backend.models import ComponentModel, WireModel
from backend.training_browser import catalog as tb_catalog
from backend.training_browser import editor as tb_editor
from backend.training_browser import images as tb_images
from backend.training_browser import parsers as tb_parsers

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_minimal_png(width: int, height: int) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + (b"\xff\xff\xff" * width)
    idat = zlib.compress(row * height, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_minimal_jpeg(
    width: int,
    height: int,
    *,
    sof_marker: int = 0xC0,
    app_padding: int = 0,
) -> bytes:
    """Build a minimal valid JPEG header with optional APP1 padding before SOF."""
    parts = [b"\xff\xd8"]
    remaining = app_padding
    while remaining > 0:
        chunk_data = min(remaining, 60000)
        seg_len = chunk_data + 2
        parts.append(b"\xff\xe1" + struct.pack(">H", seg_len) + (b"\x00" * chunk_data))
        remaining -= chunk_data
    # SOF segment: length(11), precision(8), height, width, 1 component (id, sampling, qt)
    sof_body = struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\x00"
    parts.append(bytes([0xFF, sof_marker]) + struct.pack(">H", len(sof_body) + 2) + sof_body)
    parts.append(b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00\xff\xd9")
    return b"".join(parts)


# ---------------------------------------------------------------------------
# 1. VINTAGE_MODELS JSON Externalization & Parity
# ---------------------------------------------------------------------------

def test_vintage_models_json_parity_and_reexport_identity():
    assert part_registry.VINTAGE_MODELS_JSON.is_file()
    assert part_registry.VINTAGE_MODELS_JSON == REPO_ROOT / "backend" / "common" / "vintage_models.json"

    raw_json = json.loads(part_registry.VINTAGE_MODELS_JSON.read_text(encoding="utf-8"))
    assert raw_json == part_registry.VINTAGE_MODELS
    assert list(raw_json.keys()) == list(part_registry.VINTAGE_MODELS.keys())
    assert vintage_library.VINTAGE_MODELS is part_registry.VINTAGE_MODELS

    assert len(raw_json) == 55
    expected_kinds = {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "diode", "zener", "opamp", "opamp2", "ic"}
    observed_kinds = set()
    for model_name, info in raw_json.items():
        assert set(info.keys()) == {"kind", "era", "desc", "params", "spice_card"}, f"Unexpected keys in {model_name}"
        assert info["kind"] in expected_kinds
        observed_kinds.add(info["kind"])
        assert isinstance(info["era"], str) and info["era"]
        assert isinstance(info["desc"], str) and info["desc"]
        assert isinstance(info["spice_card"], str) and info["spice_card"]
        assert isinstance(info["params"], dict) and len(info["params"]) >= 2
        for pk, pv in info["params"].items():
            assert isinstance(pv, float), f"{model_name}.params[{pk!r}] expected float, got {type(pv)}"

    assert observed_kinds == expected_kinds
    # Spot-check iconic devices across families
    assert raw_json["2N2222"]["params"]["Bf"] == pytest.approx(255.9)
    assert raw_json["1N4733A"]["params"]["Bv"] == pytest.approx(5.1)
    assert raw_json["uA741"]["params"]["Gbw"] == pytest.approx(1.0e6)
    assert raw_json["TL072"]["kind"] == "opamp2"
    assert raw_json["HA1137"]["kind"] == "ic"


# ---------------------------------------------------------------------------
# 2. backend/common/ Zero-Upward-Import & Cold-Start Invariants
# ---------------------------------------------------------------------------

def test_backend_common_has_zero_upward_imports():
    """Every module in `backend/common/` may only import stdlib, third-party, or sibling `backend.common.*`."""
    common_dir = REPO_ROOT / "backend" / "common"
    py_files = sorted(p for p in common_dir.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 6

    violations = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "training" or name.startswith("training."):
                        violations.append(f"{rel}:{node.lineno} imports {name}")
                    if name == "backend" or (name.startswith("backend.") and not name.startswith("backend.common")):
                        violations.append(f"{rel}:{node.lineno} imports {name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level >= 2:
                    violations.append(f"{rel}:{node.lineno} relative upward import level={node.level} ({node.module})")
                elif node.level == 0 and node.module:
                    mod = node.module
                    if mod == "training" or mod.startswith("training."):
                        violations.append(f"{rel}:{node.lineno} imports from {mod}")
                    if mod == "backend" or (mod.startswith("backend.") and not mod.startswith("backend.common")):
                        violations.append(f"{rel}:{node.lineno} imports from {mod}")

    assert violations == [], f"Upward imports detected in backend/common/: {violations}"


def test_pure_stdlib_cold_start_isolation():
    """Importing pure-stdlib registries & training_browser catalog must load zero CV/ML/training modules."""
    code = """
import json, sys
import backend.common.part_registry
import backend.common.image_headers
import backend.common.dataset_registry
import backend.vintage_library
import backend.training_browser.parsers
import backend.training_browser.catalog

forbidden = [
    m for m in (
        "cv2", "numpy", "scipy", "PIL", "onnxruntime", "rapidocr_onnxruntime",
        "training", "training.pipeline", "backend.vision_model", "backend.recognition",
    )
    if m in sys.modules
]
print(json.dumps({"forbidden": forbidden}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["forbidden"] == []


# ---------------------------------------------------------------------------
# 3. backend/common/image_headers.py Unit Tests & Shared Wiring
# ---------------------------------------------------------------------------

def test_image_headers_png_jpeg_data_url_and_file_reader(tmp_path: Path):
    # PNG
    png_bytes = _make_minimal_png(321, 123)
    assert image_headers.parse_png_dimensions(png_bytes) == (321, 123)
    assert image_headers.parse_png_dimensions(png_bytes[:20]) is None
    assert image_headers.parse_png_dimensions(b"NOT_A_PNG" * 4) is None
    bad_chunk = png_bytes[:12] + b"XXXX" + png_bytes[16:]
    assert image_headers.parse_png_dimensions(bad_chunk) is None

    # JPEG baseline SOF0 & progressive SOF2
    jpg_sof0 = _make_minimal_jpeg(640, 480, sof_marker=0xC0)
    assert image_headers.parse_jpeg_dimensions(jpg_sof0) == (640, 480)
    jpg_sof2 = _make_minimal_jpeg(1024, 768, sof_marker=0xC2, app_padding=128)
    assert image_headers.parse_jpeg_dimensions(jpg_sof2) == (1024, 768)
    assert image_headers.parse_jpeg_dimensions(b"\xff\xd8\xff\xda\x00\x02") is None
    assert image_headers.parse_jpeg_dimensions(b"not a jpeg") is None
    assert image_headers.parse_jpeg_dimensions(b"\xff\xd8") is None

    # Data URL decoder
    payload = b"retroschem-preview-bytes"
    b64 = base64.b64encode(payload).decode("ascii")
    assert image_headers.decode_data_url_bytes(f"data:image/png;base64,{b64}") == payload
    assert image_headers.decode_data_url_bytes("") is None
    assert image_headers.decode_data_url_bytes(None) is None
    assert image_headers.decode_data_url_bytes("no-comma-here") is None
    assert image_headers.decode_data_url_bytes("data:image/png;base64,!!!invalid!!!") is None

    # File header reader: PNG, standard JPEG, >64KB EXIF JPEG fallback, corrupt & missing
    p_png = tmp_path / "sample.png"
    p_png.write_bytes(png_bytes)
    assert image_headers.read_image_dimensions_header(p_png) == (321, 123)

    p_jpg = tmp_path / "sample.jpg"
    p_jpg.write_bytes(jpg_sof0)
    assert image_headers.read_image_dimensions_header(p_jpg) == (640, 480)

    p_exif = tmp_path / "large_exif.jpg"
    p_exif.write_bytes(_make_minimal_jpeg(800, 600, app_padding=70000))
    assert image_headers.read_image_dimensions_header(p_exif) == (800, 600)

    p_bad = tmp_path / "corrupt.bin"
    p_bad.write_bytes(b"random garbage bytes")
    assert image_headers.read_image_dimensions_header(p_bad) == (0, 0)
    assert image_headers.read_image_dimensions_header(tmp_path / "does_not_exist.png") == (0, 0)


def test_image_headers_single_source_wiring():
    assert fullres_previews.parse_png_dimensions is image_headers.parse_png_dimensions
    assert fullres_previews.parse_jpeg_dimensions is image_headers.parse_jpeg_dimensions
    assert fullres_previews.decode_data_url_bytes is image_headers.decode_data_url_bytes
    assert fullres_previews.read_image_dimensions_header is image_headers.read_image_dimensions_header

    assert storage_payments.decode_data_url_bytes is image_headers.decode_data_url_bytes
    assert not hasattr(storage_payments, "_decode_data_url_bytes")

    assert tb_images.parse_png_dimensions is image_headers.parse_png_dimensions
    assert tb_images.parse_jpeg_dimensions is image_headers.parse_jpeg_dimensions
    assert tb_images.read_image_dimensions_header is image_headers.read_image_dimensions_header
    assert not hasattr(tb_images, "_read_image_dimensions_header")


# ---------------------------------------------------------------------------
# 4. backend/common/dataset_registry.py Unit Tests & Drift Reconciliation
# ---------------------------------------------------------------------------

def test_dataset_registry_schema_helpers_and_training_config_parity():
    assert set(dataset_registry.DATASET_ORDER) == set(dataset_registry.DATASET_META.keys())
    assert set(dataset_registry.REAL_DATASETS).isdisjoint(set(dataset_registry.SYNTHETIC_DATASETS))
    assert (
        set(dataset_registry.REAL_DATASETS) | set(dataset_registry.SYNTHETIC_DATASETS)
        == set(dataset_registry.DATASET_ORDER)
    )

    # Every dataset defines a non-empty rel_dir (reconciling multi_brand_tiles, synth_* drift)
    for ds_id, meta in dataset_registry.DATASET_META.items():
        assert isinstance(meta.get("rel_dir"), str) and meta["rel_dir"], f"Missing rel_dir for {ds_id}"
        assert meta["origin"] in ("real", "synthetic")
        assert isinstance(meta["editable"], bool)

    assert dataset_registry.DATASET_META["multi_brand_tiles"]["rel_dir"] == "multi_brand_tiles"
    assert dataset_registry.DATASET_META["external_port_examples"]["rel_dir"] == "benchmarks/external_ports"
    assert dataset_registry.DATASET_META["synth_pose_circuits"]["rel_dir"] == "dataset_v7"
    assert dataset_registry.DATASET_META["synth_text_tiles"]["rel_dir"] == "dataset_text"

    # Structural parity with training.pipeline.config.DATASET_REGISTRY
    from training.pipeline import config as train_cfg

    assert tuple(train_cfg.DATASET_ORDER) == dataset_registry.DATASET_ORDER
    assert set(train_cfg.DATASET_REGISTRY.keys()) == set(dataset_registry.DATASET_META.keys())
    for ds_id in dataset_registry.DATASET_ORDER:
        for field in ("name", "origin", "task", "rel_dir", "editable"):
            assert dataset_registry.DATASET_META[ds_id][field] == train_cfg.DATASET_REGISTRY[ds_id][field], (
                f"Drift on {ds_id}.{field}"
            )

    # Brands & text classes
    assert set(dataset_registry.BRAND_ORDER) == set(dataset_registry.CANONICAL_BRAND_NAMES.keys())
    assert set(dataset_registry.BRAND_ORDER) == set(dataset_registry.BRAND_ORIGINS.keys())
    assert dataset_registry.TEXT_CLASS_ID_TO_NAME == {
        0: "text_H",
        1: "text_V",
        2: "text_sub_H",
        3: "text_sub_V",
        4: "text_prose",
    }

    # clean_str & dedupe_preserve
    assert dataset_registry.clean_str(None) is None
    assert dataset_registry.clean_str("   ") is None
    assert dataset_registry.clean_str("null") is None
    assert dataset_registry.clean_str("NULL") is None
    assert dataset_registry.clean_str(" 2SC945 ") == "2SC945"

    assert dataset_registry.dedupe_preserve(["R1", None, " ", "null", "R2", "R1", " C3 "]) == ["R1", "R2", "C3"]
    assert dataset_registry.dedupe_preserve(["A", "B", "C", "D"], limit=2) == ["A", "B"]

    # Wiring identity into training_browser
    assert tb_catalog._DATASET_META is dataset_registry.DATASET_META
    assert tb_catalog._DATASET_ORDER is dataset_registry.DATASET_ORDER
    assert tb_catalog._CANONICAL_BRAND_NAMES is dataset_registry.CANONICAL_BRAND_NAMES
    assert tb_catalog._BRAND_ORIGINS is dataset_registry.BRAND_ORIGINS
    assert tb_catalog._BRAND_ORDER is dataset_registry.BRAND_ORDER
    assert tb_catalog._clean_str is dataset_registry.clean_str
    assert tb_catalog._dedupe_preserve is dataset_registry.dedupe_preserve
    assert tb_editor._clean_str is dataset_registry.clean_str


# ---------------------------------------------------------------------------
# 5. backend/training_browser/parsers.py Unit Tests
# ---------------------------------------------------------------------------

def test_training_browser_parsers_all_five_schemas():
    # 1. YOLO-pose .txt (skips vis==0 keypoints and malformed rows)
    pose_txt = (
        "0 0.5 0.25 0.2 0.1 0.4 0.25 2 0.6 0.25 2 0 0 0 0 0 0\n"
        "bad line\n"
        "99 0.1 0.1 0.05 0.05\n"
    )
    parsed_pose = tb_parsers.parse_yolo_pose_txt(
        pose_txt,
        1000,
        500,
        id_to_class={0: "res"},
        class_pin_names={"res": ("1", "2")},
    )
    assert len(parsed_pose) == 2
    assert parsed_pose[0]["cls"] == "res"
    assert parsed_pose[0]["px_bbox"] == [400.0, 100.0, 200.0, 50.0]
    assert [kp["name"] for kp in parsed_pose[0]["keypoints"]] == ["1", "2"]
    assert parsed_pose[1]["cls"] == "class_99"
    assert parsed_pose[1]["keypoints"] == []

    # 2. Gemini JSON: 0..1000, 0..1 x0/y0/x1/y1, and tiles_1000_gt components/bbox_norm
    g1, s1, st1 = tb_parsers.parse_gemini_annotation(
        {
            "audit_summary": "Pass-2 ok",
            "added_count": 2,
            "removed_count": 1,
            "objects": [
                {"cls": "NPN", "xmin": 100, "ymin": 200, "xmax": 300, "ymax": 400, "refdes": "Q1", "part_number": "2SC945"},
                {"cls": "ic", "x0": 0.5, "y0": 0.5, "x1": 0.7, "y1": 0.8, "label": "HA1137"},
            ],
        },
        1000,
        1000,
    )
    assert s1 == "Pass-2 ok"
    assert st1 == {"added_count": 2, "removed_count": 1, "reclassified_count": 0, "adjusted_count": 0}
    assert len(g1) == 2
    assert g1[0]["cls"] == "npn" and g1[0]["px_bbox"] == [100.0, 200.0, 200.0, 200.0] and g1[0]["refdes"] == "Q1"
    assert g1[1]["value"] == "HA1137" and g1[1]["norm_bbox"] == [0.5, 0.5, 0.2, 0.3]

    g2, s2, st2 = tb_parsers.parse_gemini_annotation(
        {
            "audit": {"summary": "Nested audit"},
            "pass2_added": 3,
            "pass2_removed": 0,
            "pass2_updated": 1,
            "components": [
                {
                    "type": "res",
                    "bbox_norm": [0.1, 0.2, 0.3, 0.4],
                    "pins": [{"name": "1", "x_norm": 0.1, "y_norm": 0.3}],
                }
            ],
        },
        500,
        500,
    )
    assert s2 == "Nested audit"
    assert st2 == {"added_count": 3, "removed_count": 0, "reclassified_count": 0, "adjusted_count": 1}
    assert g2[0]["pins"][0]["x"] == 0.1 and g2[0]["pins"][0]["y"] == 0.3

    # 3. OCR tokens from JSON (bbox_norm, bbox, bbox_xyxy)
    ocr_from_texts = tb_parsers.parse_ocr_tokens_from_annotation(
        {"texts": [{"text": "R101", "category": "refdes", "orientation": "h", "bbox_norm": [0.1, 0.2, 0.3, 0.4]}]},
        200,
        100,
    )
    assert len(ocr_from_texts) == 1
    assert ocr_from_texts[0]["text"] == "R101"
    assert ocr_from_texts[0]["px_bbox"] == [20.0, 20.0, 40.0, 20.0]

    ocr_from_boxes = tb_parsers.parse_ocr_tokens_from_annotation(
        {
            "boxes": [
                {"text": "4.7K", "bbox": [10, 20, 40, 20]},
                {"text": "C5", "bbox_xyxy": [50, 20, 90, 40]},
            ]
        },
        200,
        100,
    )
    assert len(ocr_from_boxes) == 2
    assert ocr_from_boxes[0]["norm_bbox"] == [0.05, 0.2, 0.2, 0.2]
    assert ocr_from_boxes[1]["norm_bbox"] == [0.25, 0.2, 0.2, 0.2]

    # 4. YOLO-Text 5-class .txt
    ytext = tb_parsers.parse_yolo_text_txt("0 0.5 0.5 0.2 0.1\n3 0.2 0.4 0.1 0.2\n", 100, 100)
    assert len(ytext) == 2
    assert ytext[0]["category"] == "text_H" and ytext[0]["orientation"] == "H" and ytext[0]["has_subscript"] is False
    assert ytext[1]["category"] == "text_sub_V" and ytext[1]["orientation"] == "V" and ytext[1]["has_subscript"] is True

    # 5. External ports
    ports = tb_parsers.parse_external_ports(
        [
            {"x": 50, "y": 25, "label": "OUT_L", "pin_number": "12", "edge_side": "R", "radius": 6.5},
            {"bad": "entry"},
        ],
        200,
        100,
    )
    assert len(ports) == 1
    assert ports[0]["norm_x"] == 0.25 and ports[0]["norm_y"] == 0.25
    assert ports[0]["label_name"] == "OUT_L" and ports[0]["pin_number"] == "12" and ports[0]["radius"] == 6.5


# ---------------------------------------------------------------------------
# 6. Root Backend Micro-Dedup (netlist <-> ltspice_asc)
# ---------------------------------------------------------------------------

def test_netlist_and_ltspice_asc_share_helpers():
    assert ltspice_asc._spice_inst_name is netlist._spice_inst_name
    assert ltspice_asc.point_on_segment_coords is netlist.point_on_segment_coords
    assert not hasattr(ltspice_asc, "_point_on_seg_coords")

    # Verify point_on_segment_coords <-> point_on_segment exact parity
    wires = [
        WireModel(id="h", x1=16, y1=32, x2=112, y2=32),
        WireModel(id="v", x1=64, y1=16, x2=64, y2=128),
        WireModel(id="d", x1=0, y1=0, x2=64, y2=64),
        WireModel(id="z", x1=48, y1=48, x2=48, y2=48),
    ]
    probes = [(16, 32), (64, 32), (64, 34), (64, 35), (32, 32), (32, 33), (32, 40), (49, 49), (55, 55)]
    for w in wires:
        for px, py in probes:
            assert netlist.point_on_segment((px, py), w, tol=2) == netlist.point_on_segment_coords(
                px, py, w.x1, w.y1, w.x2, w.y2, tol=2
            )

    # Unique instance naming behavior
    used = set()
    sym = vintage_library.SYMBOL_LIBRARY["res"]
    c1 = ComponentModel(id="c1", refdes="R1", type="res", value="10k", x=0, y=0)
    c2 = ComponentModel(id="c2", refdes="r1", type="res", value="10k", x=64, y=0)
    c3 = ComponentModel(id="c3", refdes="", type="res", value="10k", x=128, y=0)
    assert netlist._spice_inst_name(c1, used, sym) == "R1"
    assert netlist._spice_inst_name(c2, used, sym) == "r1_2"
    assert netlist._spice_inst_name(c3, used, sym) == "R_c3"
