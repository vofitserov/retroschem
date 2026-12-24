"""Tests for the thin `backend.api` service facade, schemas, and domain router decomposition."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.api import (
    ConversionBundle,
    ExportRequest,
    ImportAscRequest,
    autofix_schematic,
    build_underlay_data_url,
    convert_image,
    export_asc,
    export_asy,
    export_cir,
    get_symbol_library,
    import_asc,
    list_samples,
    render_sample_gif,
    validate_schematic,
)
from backend.sample_circuits import SAMPLE_CIRCUITS

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_main_py_is_slim_app_assembler():
    main_lines = (REPO_ROOT / "backend" / "main.py").read_text(encoding="utf-8").splitlines()
    assert len(main_lines) <= 130, f"backend/main.py should remain a slim assembler, got {len(main_lines)} lines"


def test_backend_api_import_is_cold_start_safe():
    code = """
import json, sys
import backend.api
heavy = [
    m for m in (
        "cv2", "numpy", "scipy", "PIL", "onnxruntime", "rapidocr_onnxruntime",
        "backend.recognition.pipeline", "backend.vision_model", "backend.simulator",
    )
    if m in sys.modules
]
print(json.dumps({"heavy": heavy}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["heavy"] == []


def test_get_symbol_library_and_samples():
    lib = get_symbol_library()
    assert "symbols" in lib and "models" in lib
    assert "res" in lib["symbols"]
    assert "npn" in lib["symbols"]

    samples = list_samples()["samples"]
    assert len(samples) == len(SAMPLE_CIRCUITS)
    first_id = samples[0]["id"]
    gif = render_sample_gif(first_id)
    assert gif.startswith(b"GIF8")
    with pytest.raises(KeyError):
        render_sample_gif("does_not_exist")


def test_validate_autofix_export_import_roundtrip():
    first_info = next(iter(SAMPLE_CIRCUITS.values()))
    sch = first_info["builder"]()

    val = validate_schematic(sch)
    assert "erc" in val and "asc" in val and "cir" in val
    assert "Version 4" in val["asc"]

    fixed = autofix_schematic(sch)
    assert "schematic" in fixed and "changes" in fixed

    asc_text = export_asc(ExportRequest(schematic=sch))
    assert "Version 4" in asc_text
    asy_dict = export_asy(ExportRequest(schematic=sch))
    assert "asy_files" in asy_dict
    cir_text = export_cir(ExportRequest(schematic=sch))
    assert ".end" in cir_text.lower() or len(cir_text) > 10

    reimported = import_asc(ImportAscRequest(asc_text=asc_text, title="Roundtrip"))
    assert reimported["schematic"]["title"] == "Roundtrip"
    assert len(reimported["schematic"]["components"]) > 0


def test_convert_image_injectable_and_underlay_helper():
    first_info = next(iter(SAMPLE_CIRCUITS.values()))
    sch = first_info["builder"]()

    def fake_recognize(image_bytes, *, filename, options=None):
        assert image_bytes == b"fake-png"
        assert filename == "unit.png"
        return SimpleNamespace(
            schematic=sch,
            meta={"orig_width": 100, "orig_height": 80, "cropped": False},
            ocr_tokens=[],
            previews={"original": "data:image/png;base64,AAA"},
            vector_summary={"n_elements": len(sch.components)},
            vector_svg="<svg/>",
        )

    bundle = convert_image(b"fake-png", filename="unit.png", include_exports=False, recognize_fn=fake_recognize)
    assert isinstance(bundle, ConversionBundle)
    assert bundle.schematic is sch
    assert bundle.asc == "" and bundle.cir == "" and bundle.asy_files == {}
    assert bundle.vector_svg == "<svg/>"

    bundle_full = convert_image(b"fake-png", filename="unit.png", include_exports=True, recognize_fn=fake_recognize)
    assert "Version 4" in bundle_full.asc
    assert len(bundle_full.cir) > 0

    underlay_raw = build_underlay_data_url(
        b"abc",
        filename="unit.png",
        content_type="image/png",
        meta={"cropped": False},
        previews={"original": "data:image/png;base64,PREV"},
    )
    assert underlay_raw.startswith("data:image/png;base64,")
    assert underlay_raw != "data:image/png;base64,PREV"

    underlay_tiled = build_underlay_data_url(
        b"abc",
        filename="unit.png",
        content_type="image/png",
        meta={"large_sheet_tiled": True},
        previews={"original": "data:image/png;base64,PREV"},
    )
    assert underlay_tiled == "data:image/png;base64,PREV"
