"""
Tests for the unified training pipeline package (`training/pipeline/` & `training/cli.py`):
  - Brand & schematic model inference (`config.py`)
  - Strict separation of real vs. synthetic dataset registries
  - Unified prompt registry (15 prompts, rendering, PIN_TABLE coverage)
  - Unified catalog indexer (`catalog.py`) on isolated fixtures + refresh_catalog()
  - Unified CLI (`training/cli.py`) dry-run & inspection commands
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from training.pipeline.catalog import build_unified_catalog, load_unified_catalog
from training.pipeline.config import (
    BRAND_REGISTRY,
    DATASET_ORDER,
    DATASET_REGISTRY,
    REAL_DATASETS,
    SCHEMATIC_MODEL_NAMES,
    SYNTHETIC_DATASETS,
    infer_brand_and_model,
    load_all_exclusions,
)
from training.pipeline.prompts import PROMPT_REGISTRY, get_prompt, list_prompts, render_prompt
from training.pipeline.prompts.labeling import PIN_TABLE

_REPO_ROOT = Path(__file__).resolve().parent.parent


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


def test_dataset_registry_strictly_separates_real_and_synthetic():
    assert set(REAL_DATASETS).isdisjoint(set(SYNTHETIC_DATASETS))
    assert set(REAL_DATASETS) | set(SYNTHETIC_DATASETS) == set(DATASET_ORDER)
    assert set(DATASET_ORDER) == set(DATASET_REGISTRY.keys())
    assert "tiles_1000_gt" in REAL_DATASETS
    assert "gemini_ocr_dataset" in REAL_DATASETS
    assert "gemini_ic_tiles" in SYNTHETIC_DATASETS
    assert "synth_pose_circuits" in SYNTHETIC_DATASETS
    assert "synth_text_tiles" in SYNTHETIC_DATASETS


def test_infer_brand_and_model_covers_all_14_vintage_schematics_and_synthetic():
    assert len(SCHEMATIC_MODEL_NAMES) == 14
    for sid, (expected_brand, expected_model) in SCHEMATIC_MODEL_NAMES.items():
        b_id, b_name, out_sid, out_model = infer_brand_and_model(schematic_id=sid)
        assert b_id == expected_brand
        assert b_name == BRAND_REGISTRY[expected_brand]["name"]
        assert out_sid == sid
        assert out_model == expected_model

    # Filename resolution
    b_id, b_name, sid, m_name = infer_brand_and_model(source_schematic="schematics/360edf-tuner.png")
    assert (b_id, b_name, sid, m_name) == ("pioneer", "Pioneer", "pioneer_sx550", "Pioneer SX-550")

    # Tile ID fallback
    b_id, b_name, sid, m_name = infer_brand_and_model(tile_id="toshiba_sa500_tr_012")
    assert (b_id, b_name, sid, m_name) == ("toshiba", "Toshiba", "toshiba_sa500", "Toshiba SA-500")

    # Synthetic origin
    b_id, b_name, sid, m_name = infer_brand_and_model(origin="synthetic", schematic_id="synth_crystal", model_name="Synthetic Crystal Specialist")
    assert b_id == "synthetic"
    assert b_name == "Procedural Synthetic"
    assert sid == "synth_crystal"


def test_prompt_registry_completeness_and_rendering():
    specs = list_prompts()
    assert len(specs) >= 15
    assert len(PROMPT_REGISTRY) == len(specs)

    # PIN_TABLE must cover key 26-class symbols including crystal, ic, and varres
    assert "crystal" in PIN_TABLE
    assert "ic" in PIN_TABLE
    assert "varres" in PIN_TABLE

    # Verify EVERY registered prompt renders cleanly with its declared variables
    for spec in specs:
        kwargs = {var: f"<{var}>" for var in spec.variables}
        rendered = render_prompt(spec.id, **kwargs)
        assert isinstance(rendered, str) and len(rendered) > 40

    p_tile = render_prompt("tiles1000_components", w=1200, h=1200, model="Pioneer SX-550", pin_table=PIN_TABLE)
    assert "1200" in p_tile and "crystal" in p_tile

    p_ocr = render_prompt(
        "ocr_pass1_extract",
        brand_hint="Pioneer",
        extra_hint="",
        tile_id="pioneer_01",
        stage="FM IF",
        notes="",
    )
    assert "refdes" in p_ocr and "subscript" in p_ocr.lower()

    with pytest.raises(KeyError):
        get_prompt("nonexistent_prompt_id")


def test_load_all_exclusions_has_golden_and_eval20():
    excl = load_all_exclusions()
    assert len(excl["excluded_tile_ids"]) >= 35
    assert len(excl["excluded_sha256s"]) >= 30


def test_unified_catalog_builder_separates_real_and_synthetic_on_fixture(tmp_path: Path):
    troot = tmp_path / "training"

    # 1. Real Yamaha tile inside multi_brand_tiles
    mb = troot / "multi_brand_tiles"
    (mb / "images").mkdir(parents=True)
    (mb / "labels_distilled").mkdir(parents=True)
    (mb / "images" / "ym_01.png").write_bytes(_make_minimal_png(400, 300))
    (mb / "labels_distilled" / "ym_01.txt").write_text(
        "0 0.5 0.5 0.1 0.1 0.45 0.5 2 0.55 0.5 2 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    (mb / "manifest.json").write_text(
        json.dumps({
            "brands": {"yamaha": {"name": "Yamaha CR-620", "source_schematic": "schematics/yamaha_cr620.jpg"}},
            "tiles": [{"tile_id": "ym_01", "brand": "yamaha", "split": "train", "image_path": "images/ym_01.png"}],
        }),
        encoding="utf-8",
    )

    # 2. Synthetic 5-class text tile
    st = troot / "dataset_text"
    (st / "images" / "train").mkdir(parents=True)
    (st / "labels" / "train").mkdir(parents=True)
    (st / "images" / "train" / "synth_0001.png").write_bytes(_make_minimal_png(640, 640))
    (st / "labels" / "train" / "synth_0001.txt").write_text(
        "0 0.25 0.25 0.10 0.04\n1 0.75 0.50 0.04 0.12\n",
        encoding="utf-8",
    )

    out_json = troot / "catalog.json"
    built = build_unified_catalog(troot, include_synthetic=True, write_path=out_json)
    assert out_json.is_file()
    assert built["total_tiles"] == 2
    assert built["by_origin"] == {"real": 1, "synthetic": 1}

    reloaded = load_unified_catalog(out_json)
    assert reloaded is not None
    assert reloaded["total_tiles"] == 2

    # Also verify TrainingDataCatalog.refresh_catalog() works on this isolated fixture
    from backend.training_browser import TrainingDataCatalog

    cat = TrainingDataCatalog(training_root=troot)
    refreshed = cat.refresh_catalog()
    assert refreshed["origins"] == {"real": 1, "synthetic": 1, "all": 2}
    assert cat.get_summary(origin="real")["total_tiles"] == 1
    assert cat.get_summary(origin="synthetic")["total_tiles"] == 1
    assert cat.get_summary(origin="synthetic")["total_ocr_texts"] == 2
    assert cat.get_summary(origin="synthetic")["total_yolo_labels"] == 0


def test_unified_cli_status_prompts_and_dry_runs(tmp_path: Path):
    for args in (
        ["status"],
        ["prompts", "--list"],
        ["tiles", "--dry-run"],
        ["label", "--target", "relabel_coils", "--dry-run"],
        ["label", "--target", "verify_coils", "--dry-run"],
        ["build-dataset", "--model", "all", "--dry-run"],
        ["train", "--model", "all", "--dry-run"],
        ["eval", "--suite", "all", "--dry-run"],
        ["promote", "--help"],
        ["rollback", "--help"],
        ["rollback", "--model", "pose", "--dry-run", "--json"],
    ):
        proc = subprocess.run(
            [sys.executable, "training/cli.py", *args],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0
        assert len(proc.stdout.strip()) > 0

    # Verify rollback subcommand works end-to-end on an isolated weights_dir
    from training.pipeline.model_registry import ensure_registry, evaluate_and_promote

    iso_weights = tmp_path / "cli_weights"
    iso_weights.mkdir()
    orig = b"CLI_BASELINE_YOLO_BYTES"
    (iso_weights / "yolov11n_pose_circuit.onnx").write_bytes(orig)
    ensure_registry(weights_dir=iso_weights)
    cand = tmp_path / "cli_cand.onnx"
    cand.write_bytes(b"CLI_PROMOTED_YOLO_BYTES")
    base_m = {
        "composite_score": 0.72,
        "component_f1": 0.95,
        "rare_class_f1": 0.89,
        "connection_f1": 0.96,
        "refdes_exact_match": 0.68,
        "false_junction_on_plus_rate": 0.0,
        "hard_negative_fps": 15,
        "auto_number_violations": 0,
        "mean_latency_ms": 4000.0,
    }
    evaluate_and_promote(
        "yolo_pose",
        cand,
        eval_metrics={**base_m, "composite_score": 0.75, "rare_class_f1": 0.93},
        baseline_metrics=base_m,
        weights_dir=iso_weights,
    )
    proc_rb = subprocess.run(
        [sys.executable, "training/cli.py", "rollback", "--model", "pose", "--weights-dir", str(iso_weights), "--json"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    rb_data = json.loads(proc_rb.stdout)
    assert rb_data["rolled_back"] is True
    assert rb_data["active_version"] == "v5_baseline"
    assert (iso_weights / "yolov11n_pose_circuit.onnx").read_bytes() == orig


def test_wave8_common_registry_and_utils_wiring(tmp_path: Path):
    from backend.common import dataset_registry, geometry, image_headers
    from training.pipeline import catalog, config, golden_eval, golden_routing_audit, model_registry, utils

    assert config.DATASET_REGISTRY is dataset_registry.DATASET_META
    assert config.DATASET_ORDER is dataset_registry.DATASET_ORDER
    assert config.REAL_DATASETS is dataset_registry.REAL_DATASETS
    assert config.SYNTHETIC_DATASETS is dataset_registry.SYNTHETIC_DATASETS
    assert config.BRAND_ORDER is dataset_registry.BRAND_ORDER
    assert catalog.TEXT_CLASS_ID_TO_NAME is dataset_registry.TEXT_CLASS_ID_TO_NAME
    assert catalog._clean_str is dataset_registry.clean_str
    assert catalog._read_dims_header is image_headers.read_image_dimensions_header
    assert catalog.parse_png_dimensions is image_headers.parse_png_dimensions
    assert catalog.parse_jpeg_dimensions is image_headers.parse_jpeg_dimensions

    assert utils.iou_xyxy is geometry.iou_xyxy
    assert utils.levenshtein("R101", "R102") == 1
    assert utils.levenshtein("10K", "10K") == 0
    sample_f = tmp_path / "hash_me.bin"
    sample_f.write_bytes(b"retroschem")
    assert len(utils.sha256_file(sample_f)) == 64

    assert golden_eval.audit_schematic_routing_quality is golden_routing_audit.audit_schematic_routing_quality
    assert golden_eval._parse_si_value("4K7", "res") == pytest.approx(4700.0)
    assert golden_eval._parse_si_value("4.7M", "res") == pytest.approx(4.7e6)
    assert golden_eval._parse_si_value("100K A2", "res") == pytest.approx(100e3)
    assert golden_eval._parse_si_value("47/25", "cap") == pytest.approx(47e-6)
    assert golden_eval._parse_si_value("0.018", "cap") == pytest.approx(18e-9)
    assert golden_eval._parse_si_value("10mH", "mag") == pytest.approx(10e-3)

    # Verify wire_field cache clear hits `backend.vision_model.wire_field_infer` cleanly
    import backend.vision_model.wire_field_infer as wfi

    model_registry._clear_runtime_cache("wire_field")
    assert wfi._DEFAULT_PREDICTOR is None
