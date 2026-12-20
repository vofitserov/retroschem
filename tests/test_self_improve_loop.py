"""
Comprehensive QA & Verification Suite for the Autonomous Zero-HITL
Self-Improving Recognition Loop.

Covers all 7 subsystems end-to-end without mutating production weights,
`registry.json`, or `training/self_improve_staging/`:
  1. Anomaly Miner: all 6 physics/ERC/cross-layer signals + hard-crop extraction
     on synthetic extractions and real Pioneer SX-550 tiles (`tile_09`, `tile_12`).
  2. Upload Harvester & Zero-Leakage: strict 0px overlap with Frozen Golden Eval
     exclusions (`training/golden_eval/manifest.json`), SHA-256 dedup, opt-out
     enforcement, and idempotent `harvested_jobs.json` in isolated `tmp_path`.
  3. Selective Teacher Distiller & Strict Consensus Gate: SHA-256 disk caching,
     `max_calls_per_run` budget cap, graceful `offline_skipped` fallback,
     Teacher+Student consensus acceptance with `junction` -> `cap_plus` (class 22)
     conversion, and quarantine of uncorroborated Teacher/Student conflicts.
  4. Frozen Golden Eval Manifest Integrity: 15 tiles across Pioneer/Yamaha/Toshiba
     (12 circuit + 3 hard-negative), valid SHA-256 checksums, and strictly zero
     overlap with `training/dataset_v6/` training images.
  5. Versioned Model Registry Promotion & Atomic Rollback (isolated `tmp_path`):
     baseline snapshotting, multi-gate rejection leaving active bytes untouched,
     passing promotion updating `.onnx` + `.json` sidecar, and exact byte-level
     restoration via `rollback_model`.
  6. Active Promoted 23-Class YOLO-Pose + 2.1 MB Electronics OCR ONNX Runtime:
     `[1, 39, 8400]` output shape, native `varres` (`tile_10`), `varcap`
     (`tile_02`), `cap_plus` (`tile_12`), pure `onnxruntime` Electronics OCR on
     real vintage subscript crops, and production `registry.json` audit.
  7. Self-Improve API (`GET /api/self-improve/status`, `POST /api/self-improve/mine`,
     `POST /api/self-improve/rollback`) validation via `TestClient`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from backend.cv_pipeline import extract_schematic_from_gif
from backend.erc_validator import run_erc
from backend.main import app
from backend.models import CVOptions
from backend.self_improve.anomaly_miner import (
    analyze_extraction_anomalies,
    extract_hard_crop_images,
)
from backend.self_improve.golden_eval import (
    DEFAULT_GOLDEN_MANIFEST_PATH,
    verify_golden_manifest_integrity,
)
from backend.self_improve.model_registry import (
    DEFAULT_WEIGHTS_DIR,
    ensure_registry,
    evaluate_and_promote,
    get_registry_status,
    rollback_model,
)
from backend.self_improve.teacher_distiller import (
    TeacherDistiller,
    apply_consensus_gate,
)
from backend.self_improve.upload_harvester import (
    _rects_overlap_strict,
    _resolve_exclusion_rects_for_job,
    harvest_archive_uploads,
    load_golden_exclusions,
)
from backend.vector_decomp.electronics_ocr import (
    DEFAULT_WEIGHTS_PATH as DEFAULT_OCR_WEIGHTS_PATH,
    is_electronics_ocr_available,
    recognize_electronics_crops,
    recognize_refdes_crops,
)
from backend.vision_model import (
    CLASS_NAMES,
    DEFAULT_WEIGHTS_PATH as DEFAULT_YOLO_WEIGHTS_PATH,
    NUM_CLASSES,
    VisionDetector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HIRES_TILES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_IMAGES_DIR = REPO_ROOT / "training" / "multi_brand_tiles" / "images"
DATASET_V6_DIR = REPO_ROOT / "training" / "dataset_v6"
OCR_DATASET_DIR = REPO_ROOT / "training" / "ocr_dataset"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ===========================================================================
# 1. Anomaly Miner (all 6 signals synthetic + real Pioneer tile_09 & tile_12)
# ===========================================================================


def test_anomaly_miner_all_six_signals_synthetic(tmp_path: Path):
    """Verify all 6 physics/ERC/cross-layer signals, clean baseline, and zoomed hard crops."""
    synthetic_cv_res: Dict[str, Any] = {
        "schematic": {
            "components": [
                # Signal 1 (UNCONNECTED_PIN) + Signal 2 (unlabeled near unassigned OCR 'R57')
                {
                    "id": "c_unlabeled",
                    "type": "res",
                    "refdes": "",
                    "value": "47k",
                    "confidence": 0.91,
                    "source_bbox": [120, 140, 56, 22],
                    "annotations": {"refdes_source": "none"},
                },
                # Signal 3 (low-conf + vision_alt_class) + Signal 4 (cap_plus + suppressed junction)
                {
                    "id": "c_ambig_polcap",
                    "type": "polcap",
                    "refdes": "C12",
                    "value": "47/25",
                    "confidence": 0.44,
                    "source_bbox": [300, 140, 44, 62],
                    "annotations": {
                        "refdes_source": "ocr",
                        "vision_conf": 0.44,
                        "vision_alt_class": "diode",
                        "vision_alt_conf": 0.39,
                        "plus_mark": {
                            "x": 292.0,
                            "y": 146.0,
                            "bbox": [284, 138, 16, 16],
                            "side": "T",
                            "confidence": 0.93,
                        },
                    },
                },
                # Signal 5 (all 6 rare classes) + Signal 1 (SHORTED_COMPONENT on c_varres)
                {
                    "id": "c_varres",
                    "type": "varres",
                    "refdes": "VR1",
                    "value": "10k",
                    "confidence": 0.88,
                    "source_bbox": [120, 320, 54, 48],
                    "annotations": {"refdes_source": "ocr"},
                },
                {
                    "id": "c_varcap",
                    "type": "varcap",
                    "refdes": "VC1",
                    "value": "20p",
                    "confidence": 0.87,
                    "source_bbox": [240, 320, 46, 46],
                    "annotations": {"refdes_source": "ocr"},
                },
                {
                    "id": "c_zener",
                    "type": "zener",
                    "refdes": "ZD1",
                    "value": "",
                    "part_number": "WZ-140",
                    "confidence": 0.89,
                    "source_bbox": [360, 320, 42, 34],
                    "annotations": {"refdes_source": "ocr"},
                },
                {
                    "id": "c_opamp",
                    "type": "opamp",
                    "refdes": "IC1",
                    "value": "",
                    "part_number": "TA7136P",
                    "confidence": 0.92,
                    "source_bbox": [480, 310, 72, 64],
                    "annotations": {"refdes_source": "ocr"},
                },
                {
                    "id": "c_ic",
                    "type": "ic",
                    "refdes": "IC2",
                    "value": "",
                    "part_number": "HA1137",
                    "confidence": 0.94,
                    "source_bbox": [120, 480, 96, 70],
                    "annotations": {"refdes_source": "ocr"},
                },
                {
                    "id": "c_xfmr",
                    "type": "transformer",
                    "refdes": "T1",
                    "value": "",
                    "confidence": 0.91,
                    "source_bbox": [320, 480, 74, 82],
                    "annotations": {"refdes_source": "ocr"},
                },
            ],
            "image_transform": {"scale": 1.0, "offset_x": 0.0, "offset_y": 0.0},
        },
        "ocr_tokens": [
            # Assigned domain token
            {"text": "C12", "role": "refdes", "used": True, "bbox": [350, 142, 32, 16], "score": 0.95},
            # Unassigned domain token within 85px of c_unlabeled (triggers Signal 2 & Signal 6)
            {"text": "R57", "role": "refdes", "used": False, "bbox": [126, 112, 34, 16], "score": 0.92},
            # Extra unassigned domain tokens to push unused ratio to 3/4 = 0.75 (triggers Signal 6)
            {"text": "100K", "role": "value", "used": False, "bbox": [580, 120, 42, 16], "score": 0.89},
            {"text": "2SC1312", "role": "part_number", "used": False, "bbox": [580, 200, 68, 16], "score": 0.91},
        ],
        "meta": {
            "work_width": 800,
            "work_height": 700,
            "layers": {
                "components": {"plus_junctions_suppressed": 2},
                "lines": {"dangling_tips_remaining": 1},
            },
        },
    }
    synthetic_erc = {
        "issues": [
            {
                "id": "e1",
                "severity": "error",
                "code": "UNCONNECTED_PIN",
                "message": "Pin p1 of resistor unconnected",
                "component_id": "c_unlabeled",
            },
            {
                "id": "e2",
                "severity": "error",
                "code": "SHORTED_COMPONENT",
                "message": "VR1 terminals shorted to same net",
                "component_id": "c_varres",
            },
            {
                "id": "e3",
                "severity": "warning",
                "code": "DANGLING_WIRE",
                "message": "Dangling wire tip",
                "x": 520,
                "y": 520,
            },
        ]
    }

    report = analyze_extraction_anomalies(
        synthetic_cv_res,
        synthetic_erc,
        source_id="synth_all_six",
        tile_bbox=(0, 0, 800, 700),
    )

    assert 0.5 <= report["anomaly_score"] <= 1.0
    assert report["needs_teacher"] is True
    counts = report["counts"]
    # Signal 1: ERC
    assert counts["erc_errors"] == 2
    assert counts["unconnected_pins"] == 1
    assert counts["shorted_components"] == 1
    assert counts["dangling_wires"] == 2  # 1 ERC + 1 Layer-4 dangling tip
    # Signal 2: Unlabeled component adjacent to unassigned OCR
    assert counts["unlabeled_components"] == 1
    assert counts["unlabeled_near_ocr"] == 1
    # Signal 3: Low-conf & ambiguous vision detection
    assert counts["low_conf_detections"] == 1
    assert counts["ambiguous_vision_detections"] == 1
    # Signal 4: Cap `+` / junction collision hard negative
    assert counts["cap_plus_marks"] == 1
    assert counts["plus_junctions_suppressed"] == 2
    assert counts["cap_plus_hard_negatives"] == 1
    # Signal 5: Rare-class discoveries
    assert counts["rare_class_count"] == 6
    assert set(counts["rare_by_class"].keys()) == {
        "varres",
        "varcap",
        "zener",
        "opamp",
        "ic",
        "transformer",
    }
    # Signal 6: Layer 2 <-> Layer 3 unused domain OCR mismatch
    assert counts["total_domain_ocr_tokens"] == 4
    assert counts["unused_domain_ocr_tokens"] == 3
    assert counts["l2_l3_mismatch"] is True

    # Verify all crop kinds emitted and sorted descending by severity
    kinds = {c["kind"] for c in report["hard_crops"]}
    assert {"unconnected_pin", "ocr_refdes", "symbol_ambiguous", "cap_plus_neg", "rare_class"}.issubset(kinds)
    severities = [float(c["severity"]) for c in report["hard_crops"]]
    assert severities == sorted(severities, reverse=True)

    # Extract zoomed hard crop images + JSON metadata
    canvas = np.full((700, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (120, 140), (176, 162), (0, 0, 0), 2)
    crops_dir = tmp_path / "hard_crops"
    saved = extract_hard_crop_images(
        canvas,
        report["hard_crops"],
        crops_dir,
        pad_px=48,
        min_crop_size=160,
    )
    assert len(saved) == len(report["hard_crops"])
    for rec in saved:
        img_p = Path(rec["crop_path"])
        meta_p = Path(rec["meta_path"])
        assert img_p.is_file() and meta_p.is_file()
        loaded = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        assert loaded is not None
        assert loaded.shape[1] >= 160 and loaded.shape[0] >= 160
        lx, ly, lw, lh = rec["local_target_bbox"]
        assert 0 <= lx and 0 <= ly
        assert lx + lw <= rec["crop_width"]
        assert ly + lh <= rec["crop_height"]

    # Clean extraction baseline should yield 0.0 anomaly score and needs_teacher=False
    clean_cv_res = {
        "schematic": {
            "components": [
                {
                    "id": "r1",
                    "type": "res",
                    "refdes": "R1",
                    "value": "10k",
                    "confidence": 0.95,
                    "source_bbox": [100, 100, 50, 20],
                    "annotations": {"refdes_source": "ocr"},
                }
            ]
        },
        "ocr_tokens": [
            {"text": "R1", "role": "refdes", "used": True, "bbox": [100, 75, 25, 14], "score": 0.96},
            {"text": "10k", "role": "value", "used": True, "bbox": [100, 125, 30, 14], "score": 0.95},
        ],
        "meta": {"work_width": 400, "work_height": 400, "layers": {"components": {}, "lines": {}}},
    }
    clean_report = analyze_extraction_anomalies(clean_cv_res, {"issues": []}, source_id="clean_tile")
    assert clean_report["anomaly_score"] == 0.0
    assert clean_report["needs_teacher"] is False
    assert clean_report["hard_crops"] == []


def test_anomaly_miner_real_pioneer_tiles(tmp_path: Path):
    """Verify Anomaly Miner + hard-crop extraction on real Pioneer tile_09 & tile_12."""
    tile_09 = HIRES_TILES_DIR / "tile_09_phono_eq_rch.png"
    tile_12 = HIRES_TILES_DIR / "tile_12_psu_reg.png"
    assert tile_09.is_file() and tile_12.is_file()

    reports: Dict[str, Dict[str, Any]] = {}
    for tile_path in (tile_09, tile_12):
        raw = tile_path.read_bytes()
        bgr = cv2.imread(str(tile_path), cv2.IMREAD_COLOR)
        assert bgr is not None
        cv_res = extract_schematic_from_gif(
            raw,
            filename=tile_path.name,
            options=CVOptions(auto_deskew=False, enable_ocr=True, use_vision_model=True),
        )
        erc_rep = run_erc(cv_res["schematic"])
        rep = analyze_extraction_anomalies(
            cv_res,
            erc_rep,
            source_id=tile_path.stem,
            image_bgr=bgr,
        )
        assert 0.0 <= rep["anomaly_score"] <= 1.0
        assert rep["counts"]["components_total"] >= 10
        saved = extract_hard_crop_images(
            bgr,
            rep["hard_crops"][:5],
            tmp_path / tile_path.stem,
            pad_px=48,
        )
        if rep["hard_crops"]:
            assert len(saved) >= 1
            for rec in saved:
                assert Path(rec["crop_path"]).is_file()
                assert Path(rec["meta_path"]).is_file()
        reports[tile_path.stem] = rep

    # tile_09 contains an opamp (rare class discovery)
    assert reports["tile_09_phono_eq_rch"]["counts"]["rare_class_count"] >= 1
    # tile_12 is the PSU regulator with multiple polarized capacitors carrying '+' marks
    assert reports["tile_12_psu_reg"]["counts"]["cap_plus_marks"] >= 4


# ===========================================================================
# 2. Upload Harvester & Zero-Leakage (isolated tmp_path)
# ===========================================================================


def test_upload_harvester_zero_leakage_and_idempotency(tmp_path: Path):
    """
    Test `harvest_archive_uploads` in isolated `tmp_path` verifying:
      - Exact frozen golden tile uploads are skipped by SHA-256 / tile ID
      - Opt-out uploads (`store_for_training: False`) are never harvested
      - Large sheet uploads enforce strictly 0px overlap against both
        `training/golden_eval/manifest.json` exclusions and caller rects
      - Duplicate SHA-256 uploads are deduplicated
      - Re-running against the same `harvested_jobs.json` is 100% idempotent
    """
    exclusions = load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH)
    assert len(exclusions["excluded_sha256s"]) >= 15
    assert len(exclusions["excluded_tile_ids"]) >= 47
    assert "pioneer" in exclusions["rects_by_key"]

    golden_tile_src = HIRES_TILES_DIR / "tile_01_mic_preamp.png"
    clean_tile_src = MULTI_BRAND_IMAGES_DIR / "pioneer_tr_h01_ha1137_left.png"
    assert golden_tile_src.is_file() and clean_tile_src.is_file()

    archive_root = tmp_path / "archive"
    staging_root = tmp_path / "staging"
    archive_root.mkdir(parents=True)

    # Job 1: Exact frozen golden tile upload -> MUST be skipped
    j1 = archive_root / "job_01_golden_exact"
    j1.mkdir()
    shutil.copy2(golden_tile_src, j1 / "original.png")
    (j1 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j1.name,
                "filename": "uploaded_copy.png",
                "sha256": _sha256_file(j1 / "original.png"),
                "store_for_training": True,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    # Job 2: Opt-out upload -> MUST be skipped
    j2 = archive_root / "job_02_opt_out"
    j2.mkdir()
    shutil.copy2(clean_tile_src, j2 / "original.png")
    (j2 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j2.name,
                "filename": "private_upload.png",
                "sha256": _sha256_file(j2 / "original.png"),
                "store_for_training": False,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    # Job 3: Clean small tile upload -> harvested as 1 tile
    j3 = archive_root / "job_03_clean_single"
    j3.mkdir()
    shutil.copy2(clean_tile_src, j3 / "original.png")
    clean_sha = _sha256_file(j3 / "original.png")
    (j3 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j3.name,
                "filename": "user_non_golden_stage.png",
                "sha256": clean_sha,
                "store_for_training": True,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    # Job 4: Duplicate SHA-256 of Job 3 -> MUST be deduplicated
    j4 = archive_root / "job_04_duplicate_sha"
    j4.mkdir()
    shutil.copy2(clean_tile_src, j4 / "original.png")
    (j4 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j4.name,
                "filename": "user_non_golden_stage_copy.png",
                "sha256": clean_sha,
                "store_for_training": True,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    # Job 5: Large 1920x1920 non-brand sheet with explicit top-left golden exclusion rect
    # -> skips all tiles intersecting (0, 0, 1020, 1020) and mines clean non-overlapping tiles!
    base_bgr = cv2.imread(str(clean_tile_src), cv2.IMREAD_COLOR)
    assert base_bgr is not None
    tile960 = cv2.resize(base_bgr, (960, 960), interpolation=cv2.INTER_AREA)
    large_sheet = np.vstack([np.hstack([tile960, tile960]), np.hstack([tile960, tile960])])
    j5 = archive_root / "job_05_large_explicit_excl"
    j5.mkdir()
    cv2.imwrite(str(j5 / "original.png"), large_sheet)
    large_sha = _sha256_file(j5 / "original.png")
    (j5 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j5.name,
                "filename": "custom_vintage_receiver_sheet.png",
                "sha256": large_sha,
                "store_for_training": True,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    # Job 6: Large Pioneer-named sheet matching real `training/golden_eval/manifest.json`
    # parent-sheet exclusion rects (slightly perturbed pixel so SHA differs from Job 5)
    large_pioneer = large_sheet.copy()
    large_pioneer[0, 0] = [1, 2, 3]
    j6 = archive_root / "job_06_large_pioneer_manifest"
    j6.mkdir()
    cv2.imwrite(str(j6 / "original.png"), large_pioneer)
    pioneer_large_sha = _sha256_file(j6 / "original.png")
    (j6 / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": j6.name,
                "filename": "pioneer_sx550_large_sheet.png",
                "sha256": pioneer_large_sha,
                "store_for_training": True,
                "files": {"original": "original.png"},
            }
        ),
        encoding="utf-8",
    )

    explicit_excl: Dict[str, List[Tuple[int, int, int, int]]] = {
        j5.name: [(0, 0, 1020, 1020)],
    }

    run1 = harvest_archive_uploads(
        archive_root=archive_root,
        staging_root=staging_root,
        exclude_golden_rects=explicit_excl,
        golden_manifest_path=DEFAULT_GOLDEN_MANIFEST_PATH,
        max_jobs=10,
        max_tiles_per_job=2,
        tile_size=800,
        overlap=0.20,
    )

    assert run1["errors"] == []
    assert run1["jobs_skipped_golden"] == 1
    assert run1["jobs_skipped_opt_out"] == 1
    assert run1["jobs_skipped_duplicate_sha"] == 1
    assert run1["jobs_harvested"] == 3
    assert run1["skipped_golden_overlap_tiles"] >= 10  # Job 5 top-left + Job 6 manifest rects
    assert run1["tiles_mined_this_run"] >= 2

    # Verify strict 0px overlap for EVERY mined tile from Job 5 against explicit exclusion rect
    j5_tiles = [t for t in run1["ranked_tiles"] if t["job_id"] == j5.name]
    assert len(j5_tiles) >= 1
    for t in j5_tiles:
        tx, ty, tw, th = t["tile_bbox"]
        assert not _rects_overlap_strict((tx, ty, tw, th), (0, 0, 1020, 1020)), (
            f"Mined tile {t['tile_id']} bbox {(tx, ty, tw, th)} overlapped explicit exclusion rect"
        )

    # Verify Pioneer manifest exclusion rects resolved & enforced with 0px overlap on Job 6
    resolved_j6_rects = _resolve_exclusion_rects_for_job(
        load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH),
        job_id=j6.name,
        filename="pioneer_sx550_large_sheet.png",
        sha256=pioneer_large_sha,
        img_w=large_pioneer.shape[1],
        img_h=large_pioneer.shape[0],
    )
    assert len(resolved_j6_rects) >= 10
    j6_tiles = [t for t in run1["ranked_tiles"] if t["job_id"] == j6.name]
    for t in j6_tiles:
        tx, ty, tw, th = t["tile_bbox"]
        for ex_rect in resolved_j6_rects:
            assert not _rects_overlap_strict((tx, ty, tw, th), ex_rect), (
                f"Mined tile {t['tile_id']} bbox {(tx, ty, tw, th)} overlapped Pioneer golden rect {ex_rect}"
            )

    # Verify mined YOLO-pose labels follow valid 17-col 23-class format
    for t in run1["ranked_tiles"]:
        lbl_p = Path(t["label_path"])
        assert lbl_p.is_file() and Path(t["image_path"]).is_file()
        for raw_line in lbl_p.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            cols = raw_line.split()
            assert len(cols) == 17
            cid = int(cols[0])
            assert 0 <= cid < NUM_CLASSES

    # Verify harvested_jobs.json state & strict idempotency on second pass
    state_file = staging_root / "harvested_jobs.json"
    assert state_file.is_file()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert j1.name in state["skipped_golden_jobs"]
    assert j3.name in state["harvested_jobs"]
    assert j5.name in state["harvested_jobs"]

    run2 = harvest_archive_uploads(
        archive_root=archive_root,
        staging_root=staging_root,
        exclude_golden_rects=explicit_excl,
        golden_manifest_path=DEFAULT_GOLDEN_MANIFEST_PATH,
        max_jobs=10,
        max_tiles_per_job=2,
        tile_size=800,
        overlap=0.20,
    )
    assert run2["jobs_harvested"] == 0
    assert run2["tiles_mined_this_run"] == 0
    assert run2["jobs_skipped_already_harvested"] >= 4
    assert run2["total_mined_tiles"] == run1["total_mined_tiles"]


# ===========================================================================
# 3. Selective Teacher Distiller & Consensus Gate
# ===========================================================================


def test_teacher_distiller_cache_budget_and_offline_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify SHA-256 disk caching, max_calls_per_run budget cap, and graceful offline_skipped."""
    crop_a = np.full((160, 160, 3), 255, dtype=np.uint8)
    cv2.line(crop_a, (20, 80), (140, 80), (0, 0, 0), 3)
    crop_b = np.full((160, 160, 3), 255, dtype=np.uint8)
    cv2.circle(crop_b, (80, 80), 40, (0, 0, 0), 3)
    crop_c = np.full((160, 160, 3), 255, dtype=np.uint8)
    cv2.rectangle(crop_c, (35, 35), (125, 125), (0, 0, 0), 3)

    calls: List[str] = []

    def fake_teacher(mode: str, png_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Any]:
        calls.append(mode)
        return {
            "comp_type": "varres",
            "refdes": "VR1",
            "value": "10k",
            "part_number": "",
            "has_plus_mark": False,
            "plus_side": "",
            "is_variable": True,
            "confidence": 0.94,
        }

    # (a) SHA-256 disk caching within instance and across fresh instance
    cache_dir = tmp_path / "teacher_cache"
    d1 = TeacherDistiller(cache_dir=cache_dir, max_calls_per_run=5, teacher_fn=fake_teacher)
    r1 = d1.verify_hard_crop(crop_a, {"kind": "symbol_ambiguous", "comp_type": "res"})
    r2 = d1.verify_hard_crop(crop_a, {"kind": "symbol_ambiguous", "comp_type": "res"})
    assert r1["teacher_status"] == "ok" and r1["cached"] is False
    assert r2["teacher_status"] == "ok" and r2["cached"] is True
    assert r2["comp_type"] == "varres" and r2["refdes"] == "VR1"
    assert d1.calls_used == 1 and d1.cache_hits == 1
    assert len(calls) == 1
    assert len(list(cache_dir.glob("*.json"))) == 1

    # Brand new instance reading same SHA-256 disk cache makes 0 live calls
    d1_reload = TeacherDistiller(cache_dir=cache_dir, max_calls_per_run=5, teacher_fn=fake_teacher)
    r3 = d1_reload.verify_hard_crop(crop_a, {"kind": "symbol_ambiguous", "comp_type": "res"})
    assert r3["cached"] is True and d1_reload.calls_used == 0 and d1_reload.cache_hits == 1
    assert len(calls) == 1

    # (b) Hard max_calls_per_run budget cap
    budget_calls: List[int] = []

    def counting_teacher(mode: str, png_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Any]:
        budget_calls.append(1)
        return {"comp_type": "res", "refdes": "R10", "confidence": 0.9}

    d_cap = TeacherDistiller(
        cache_dir=tmp_path / "budget_cache",
        max_calls_per_run=2,
        teacher_fn=counting_teacher,
    )
    res_1 = d_cap.verify_hard_crop(crop_a, {"kind": "ocr_refdes"})
    res_2 = d_cap.verify_hard_crop(crop_b, {"kind": "ocr_refdes"})
    res_3 = d_cap.verify_hard_crop(crop_c, {"kind": "ocr_refdes"})
    assert res_1["teacher_status"] == "ok"
    assert res_2["teacher_status"] == "ok"
    assert res_3["teacher_status"] == "budget_exhausted"
    assert d_cap.calls_used == 2
    assert len(budget_calls) == 2

    # (c) Graceful offline_skipped fallback (both dry_run=True and unavailable Gemini client)
    d_dry = TeacherDistiller(cache_dir=tmp_path / "dry_cache", max_calls_per_run=5, dry_run=True)
    dry_crop = d_dry.verify_hard_crop(crop_a, {"kind": "ocr_refdes"})
    dry_tile = d_dry.audit_hard_tile(crop_a, {"tile_id": "t_dry"})
    assert dry_crop["teacher_status"] == "offline_skipped"
    assert dry_tile["teacher_status"] == "offline_skipped"

    import training.generate_yamaha_tiles as gyt

    def _raise_offline() -> Any:
        raise RuntimeError("No Vertex/Gemini credentials available in offline CI")

    monkeypatch.setattr(gyt, "_build_client", _raise_offline)
    d_off = TeacherDistiller(cache_dir=tmp_path / "offline_cache", max_calls_per_run=5, dry_run=False)
    off_crop = d_off.verify_hard_crop(crop_a, {"kind": "ocr_refdes"})
    off_tile = d_off.audit_hard_tile(crop_a, {"tile_id": "t_offline"})
    assert off_crop["teacher_status"] == "offline_skipped"
    assert off_tile["teacher_status"] == "offline_skipped"
    assert d_off.teacher_status == "offline_skipped"


def test_consensus_gate_accept_cap_plus_conversion_and_quarantine(tmp_path: Path):
    """
    Verify `apply_consensus_gate`:
      - Accepts Teacher+Student family consensus tiles into `accepted/` & `accepted_ocr/`
      - Converts any `junction` overlapping verified `cap_plus` into class-22 positive
        and removes the false class-18 junction while preserving clean junctions
      - Quarantines uncorroborated Teacher vs Student conflicts into `quarantine/`
    """
    staging = tmp_path / "staging"
    tile_img = np.full((640, 640, 3), 255, dtype=np.uint8)
    cv2.putText(tile_img, "C12", (270, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(tile_img, "R10", (420, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # 1) Accepted tile with overlapping false junction on cap_plus + clean distant junction
    student_comps = [
        {
            "id": "c1",
            "type": "polcap",
            "bbox": [200, 200, 60, 80],
            "confidence": 0.86,
            "refdes": "C12",
            "value": "47/25",
            "ports": [{"x": 230, "y": 200}, {"x": 230, "y": 280}],
        },
        {
            "id": "c2",
            "type": "res",
            "bbox": [400, 200, 64, 28],
            "confidence": 0.90,
            "refdes": "R10",
            "value": "10k",
            "ports": [{"x": 400, "y": 214}, {"x": 464, "y": 214}],
        },
    ]
    # Teacher boxes in 0..1000 normalized coords matching student components + cap_plus mark
    teacher_audit_ok = {
        "teacher_status": "ok",
        "objects": [
            {
                "cls": "polcap",
                "xmin": int(round(200 * 1000 / 640)),
                "ymin": int(round(200 * 1000 / 640)),
                "xmax": int(round(260 * 1000 / 640)),
                "ymax": int(round(280 * 1000 / 640)),
                "refdes": "C12",
                "value": "47/25",
                "has_plus_mark": True,
                "plus_side": "T",
                "confidence": 0.94,
            },
            {
                "cls": "res",
                "xmin": int(round(400 * 1000 / 640)),
                "ymin": int(round(200 * 1000 / 640)),
                "xmax": int(round(464 * 1000 / 640)),
                "ymax": int(round(228 * 1000 / 640)),
                "refdes": "R10",
                "value": "10k",
                "confidence": 0.95,
            },
            {
                "cls": "cap_plus",
                "xmin": int(round(184 * 1000 / 640)),
                "ymin": int(round(188 * 1000 / 640)),
                "xmax": int(round(200 * 1000 / 640)),
                "ymax": int(round(204 * 1000 / 640)),
                "confidence": 0.92,
            },
        ],
    }
    ocr_tokens = [
        {"text": "C12", "role": "refdes", "bbox": [266, 198, 42, 20], "direction": "H"},
        {"text": "R10", "role": "refdes", "bbox": [416, 174, 42, 20], "direction": "H"},
    ]
    junctions = [
        {"x": 192.0, "y": 196.0},  # Overlaps verified cap_plus -> MUST be removed!
        {"x": 520.0, "y": 500.0},  # Clean real junction -> MUST be kept!
    ]

    acc = apply_consensus_gate(
        tile_id="tile_consensus_ok",
        tile_image=tile_img,
        student_components=student_comps,
        staging_root=staging,
        teacher_audit=teacher_audit_ok,
        ocr_tokens=ocr_tokens,
        junctions=junctions,
        run_pixel_verifiers=False,
    )
    assert acc["accepted"] is True
    assert acc["status"] == "accepted"
    assert acc["cap_plus_junctions_converted"] == 1
    assert acc["class_counts"]["cap_plus"] == 1
    assert acc["class_counts"]["junction"] == 1
    assert acc["accepted_ocr_crops"] >= 2

    lbl_lines = [l.split() for l in Path(acc["label_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(len(cols) == 17 for cols in lbl_lines)
    class_ids = [int(cols[0]) for cols in lbl_lines]
    assert 22 in class_ids  # cap_plus positive emitted
    junc_rows = [cols for cols in lbl_lines if int(cols[0]) == 18]
    assert len(junc_rows) == 1
    # Remaining class-18 junction must be the clean one near (520/640, 500/640)
    assert abs(float(junc_rows[0][1]) - 520.0 / 640.0) < 0.02
    assert abs(float(junc_rows[0][2]) - 500.0 / 640.0) < 0.02

    ocr_manifest = staging / "accepted_ocr" / "manifest.jsonl"
    assert ocr_manifest.is_file()
    ocr_records = [json.loads(line) for line in ocr_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {"C12", "R10"}.issubset({r["text"] for r in ocr_records})

    # 2) Disputed Teacher vs Student conflict (res vs diode, zero corroboration) -> QUARANTINED
    teacher_audit_conflict = {
        "teacher_status": "ok",
        "objects": [
            {
                "cls": "diode",
                "xmin": int(round(400 * 1000 / 640)),
                "ymin": int(round(200 * 1000 / 640)),
                "xmax": int(round(464 * 1000 / 640)),
                "ymax": int(round(228 * 1000 / 640)),
                "confidence": 0.90,
            }
        ],
    }
    quar = apply_consensus_gate(
        tile_id="tile_disputed_conflict",
        tile_image=tile_img,
        student_components=[
            {
                "id": "c_conflict",
                "type": "res",
                "bbox": [400, 200, 64, 28],
                "confidence": 0.55,
                "refdes": "",
                "value": "",
            }
        ],
        staging_root=staging,
        teacher_audit=teacher_audit_conflict,
        ocr_tokens=[],
        run_pixel_verifiers=False,
    )
    assert quar["accepted"] is False
    assert quar["status"] == "quarantined"
    assert len(quar["disputed_items"]) == 1
    assert Path(quar["quarantine_path"]).is_file()
    assert not (staging / "accepted" / "images" / "tile_disputed_conflict.png").exists()
    assert not (staging / "accepted" / "labels" / "tile_disputed_conflict.txt").exists()


# ===========================================================================
# 4. Frozen Golden Eval Manifest Integrity & Zero Dataset v6 Overlap
# ===========================================================================


def test_frozen_golden_eval_manifest_integrity_and_zero_dataset_v6_overlap():
    """
    Verify `training/golden_eval/manifest.json`:
      - Frozen 15-tile benchmark spanning Pioneer, Yamaha, Toshiba (12 circuit + 3 hard-negative)
      - Every image & annotation SHA-256 matches on-disk bytes
      - Strictly 0 overlapping images (by SHA-256 AND excluded tile ID) inside `training/dataset_v6/`
    """
    assert DEFAULT_GOLDEN_MANIFEST_PATH.is_file()
    manifest = json.loads(DEFAULT_GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["frozen"] is True

    tiles = manifest["tiles"]
    assert len(tiles) == 15
    brands = {t["brand"] for t in tiles}
    assert brands == {"pioneer", "yamaha", "toshiba"}
    hard_negs = [t for t in tiles if t.get("hard_negative")]
    circuits = [t for t in tiles if not t.get("hard_negative")]
    assert len(circuits) == 12
    assert len(hard_negs) == 3
    assert {t["brand"] for t in hard_negs} == {"pioneer", "yamaha", "toshiba"}

    integrity = verify_golden_manifest_integrity(DEFAULT_GOLDEN_MANIFEST_PATH)
    assert integrity["valid"] is True, f"Golden manifest SHA-256 mismatches: {integrity['mismatches']}"
    assert integrity["mismatches"] == []
    assert integrity["files_checked"] >= 27

    # Zero-leakage check against training/dataset_v6/ train & val splits
    excl = manifest["exclusions"]
    excluded_shas = {s.lower() for s in excl["excluded_image_sha256s"].keys()}
    for t in tiles:
        if t.get("image_sha256"):
            excluded_shas.add(t["image_sha256"].lower())
    excluded_ids = [str(tid).lower() for tid in excl["all_excluded_tile_ids"]]
    # Ensure the 5 critical overlapping Pioneer train tiles are listed in exclusions
    for crit_id in (
        "pioneer_tr_h08_mic_preamp",
        "pioneer_tr_h09_pwr_upper_l",
        "pioneer_tr_ov_06",
        "pioneer_tr_ov_13",
        "pioneer_tr_ov_16",
    ):
        assert crit_id in excluded_ids

    train_imgs_dir = DATASET_V6_DIR / "images" / "train"
    assert train_imgs_dir.is_dir()
    train_imgs = sorted(train_imgs_dir.glob("*.*"))
    assert len(train_imgs) >= 1000

    sha_leaks: List[str] = []
    id_leaks: List[str] = []
    for img_p in train_imgs:
        stem_low = img_p.stem.lower()
        for ex_id in excluded_ids:
            if ex_id in stem_low:
                id_leaks.append(f"{img_p.name} matches excluded tile_id {ex_id}")
                break
        img_sha = _sha256_file(img_p).lower()
        if img_sha in excluded_shas:
            sha_leaks.append(f"{img_p.name} matches excluded sha256 {img_sha}")

    assert id_leaks == [], f"Dataset v6 train ID leaks detected: {id_leaks[:5]}"
    assert sha_leaks == [], f"Dataset v6 train SHA-256 leaks detected: {sha_leaks[:5]}"

    # Verify dataset_v6 data.yaml declares 23 classes matching canonical CLASS_NAMES
    data_yaml = (DATASET_V6_DIR / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 23" in data_yaml
    assert "20: varres" in data_yaml
    assert "21: varcap" in data_yaml
    assert "22: cap_plus" in data_yaml


# ===========================================================================
# 5. Versioned Model Registry Promotion & Rollback (isolated tmp_path!)
# ===========================================================================


def test_model_registry_snapshot_rejection_promotion_and_rollback(tmp_path: Path):
    """
    Verify full model registry lifecycle in isolated `tmp_path` (NEVER mutates production
    `backend/vision_model/weights/registry.json`):
      1. Baseline snapshotting (`v5_baseline` + `v0_disabled`)
      2. Multi-gate rejection keeps active weights 100% untouched
      3. Passing candidate promotion atomically replaces active `.onnx` (+ `.json` sidecar)
      4. Instant atomic `rollback_model` restores exact original bytes
    """
    tmp_weights = tmp_path / "weights"
    tmp_weights.mkdir(parents=True)

    baseline_yolo_bytes = b"ONNX_YOLO_V5_BASELINE_PAYLOAD_EXACT_BYTES_0001"
    active_yolo = tmp_weights / "yolov11n_pose_circuit.onnx"
    active_yolo.write_bytes(baseline_yolo_bytes)
    baseline_ytext_bytes = b"ONNX_YOLO_TEXT_V1_BASELINE_PAYLOAD_BYTES_0001"
    active_ytext = tmp_weights / "yolov11n_text_circuit.onnx"
    active_ytext.write_bytes(baseline_ytext_bytes)

    # 1. Baseline snapshot on initialization
    reg = ensure_registry(weights_dir=tmp_weights)
    assert (tmp_weights / "registry.json").is_file()
    assert reg["models"]["yolo_pose"]["active_version"] == "v5_baseline"
    assert reg["models"]["electronics_ocr"]["active_version"] == "v0_disabled"
    assert reg["models"]["yolo_text"]["active_version"] == "v1_baseline"
    snap_base = tmp_weights / "versions" / "yolo_pose_v5_baseline.onnx"
    assert snap_base.is_file() and snap_base.read_bytes() == baseline_yolo_bytes
    snap_ytext = tmp_weights / "versions" / "yolo_text_v1_baseline.onnx"
    assert snap_ytext.is_file() and snap_ytext.read_bytes() == baseline_ytext_bytes

    baseline_metrics = {
        "composite_score": 0.7300,
        "component_f1": 0.9580,
        "rare_class_f1": 0.8950,
        "connection_f1": 0.9680,
        "refdes_exact_match": 0.6900,
        "value_accuracy": 0.7700,
        "false_junction_on_plus_rate": 0.0,
        "hard_negative_fps": 15,
        "auto_number_violations": 0,
        "mean_latency_ms": 4000.0,
    }

    # 2. Multi-gate rejection leaves active bytes 100% untouched
    bad_cand = tmp_path / "bad_yolo_candidate.onnx"
    bad_cand.write_bytes(b"BAD_REGRESSED_CANDIDATE_BYTES")
    bad_metrics = {
        "composite_score": 0.6500,
        "component_f1": 0.9200,  # drop > 0.005
        "rare_class_f1": 0.8000,
        "connection_f1": 0.9100,  # < 0.945 and drop > 0.005
        "refdes_exact_match": 0.6400,  # drop > 0.005
        "value_accuracy": 0.7000,
        "false_junction_on_plus_rate": 0.08,  # > 0.02
        "hard_negative_fps": 22,  # +7 > +2
        "auto_number_violations": 2,  # > 0
        "mean_latency_ms": 6200.0,  # 1.55x > 1.25x
    }
    rej = evaluate_and_promote(
        "yolo_pose",
        bad_cand,
        eval_metrics=bad_metrics,
        baseline_metrics=baseline_metrics,
        weights_dir=tmp_weights,
    )
    assert rej["promoted"] is False
    expected_failed = {
        "min_connection_f1",
        "max_connection_f1_drop",
        "max_component_f1_drop",
        "max_refdes_drop",
        "max_false_junction_on_plus_rate",
        "max_hard_neg_fp_increase",
        "max_latency_ratio",
        "zero_auto_number_violations",
        "composite_or_target_improvement",
    }
    assert expected_failed.issubset(set(rej["failed_gates"]))
    assert active_yolo.read_bytes() == baseline_yolo_bytes

    # 3. Passing candidate promotion updates active `.onnx` + sidecar `.json`
    good_yolo_bytes = b"ONNX_YOLO_V6_23CLS_PROMOTED_BYTES_0002"
    good_cand = tmp_path / "good_yolo_v6.onnx"
    good_cand.write_bytes(good_yolo_bytes)
    good_metrics = {
        **baseline_metrics,
        "composite_score": 0.7570,
        "component_f1": 0.9665,
        "rare_class_f1": 0.9333,
        "connection_f1": 0.9647,  # drop 0.0033 <= 0.005 & >= 0.945
        "refdes_exact_match": 0.7017,
        "hard_negative_fps": 14,
        "mean_latency_ms": 4100.0,
    }
    prom_yolo = evaluate_and_promote(
        "yolo_pose",
        good_cand,
        eval_metrics=good_metrics,
        baseline_metrics=baseline_metrics,
        metadata={"version": "v6_test_01"},
        weights_dir=tmp_weights,
    )
    assert prom_yolo["promoted"] is True
    assert prom_yolo["failed_gates"] == []
    assert prom_yolo["version"] == "v6_test_01"
    assert active_yolo.read_bytes() == good_yolo_bytes
    assert Path(prom_yolo["snapshot_path"]).read_bytes() == good_yolo_bytes

    # Also test electronics_ocr promotion with `.json` sidecar
    ocr_onnx_bytes = b"ONNX_ELECTRONICS_OCR_V1_BYTES_0003"
    ocr_json_bytes = json.dumps({"vocab": ["<blank>", "0", "1", "R", "C"], "input_height": 48}).encode("utf-8")
    cand_ocr = tmp_path / "cand_ocr.onnx"
    cand_ocr.write_bytes(ocr_onnx_bytes)
    cand_ocr.with_suffix(".json").write_bytes(ocr_json_bytes)

    ocr_metrics = {
        **baseline_metrics,
        "composite_score": 0.7420,
        "refdes_exact_match": 0.7400,
    }
    prom_ocr = evaluate_and_promote(
        "electronics_ocr",
        cand_ocr,
        eval_metrics=ocr_metrics,
        baseline_metrics=baseline_metrics,
        metadata={"version": "v1_ocr_test"},
        weights_dir=tmp_weights,
    )
    assert prom_ocr["promoted"] is True
    active_ocr = tmp_weights / "electronics_ocr.onnx"
    active_ocr_json = tmp_weights / "electronics_ocr.json"
    assert active_ocr.read_bytes() == ocr_onnx_bytes
    assert active_ocr_json.read_bytes() == ocr_json_bytes

    # Also test yolo_text promotion & rollback
    ytext_v2_bytes = b"ONNX_YOLO_TEXT_V2_PROMOTED_BYTES_0004"
    cand_ytext = tmp_path / "cand_yolo_text.onnx"
    cand_ytext.write_bytes(ytext_v2_bytes)
    prom_ytext = evaluate_and_promote(
        "yolo_text",
        cand_ytext,
        eval_metrics=ocr_metrics,
        baseline_metrics=baseline_metrics,
        metadata={"version": "v2_ytext_test"},
        weights_dir=tmp_weights,
    )
    assert prom_ytext["promoted"] is True
    assert active_ytext.read_bytes() == ytext_v2_bytes

    # 4. Atomic rollback restores exact original bytes for all three models
    rb_yolo = rollback_model("yolo_pose", weights_dir=tmp_weights)
    assert rb_yolo["rolled_back"] is True
    assert rb_yolo["active_version"] == "v5_baseline"
    assert active_yolo.read_bytes() == baseline_yolo_bytes

    rb_ocr = rollback_model("electronics_ocr", weights_dir=tmp_weights)
    assert rb_ocr["rolled_back"] is True
    assert rb_ocr["active_version"] == "v0_disabled"
    assert not active_ocr.exists()
    assert not active_ocr_json.exists()

    rb_ytext = rollback_model("yolo_text", weights_dir=tmp_weights)
    assert rb_ytext["rolled_back"] is True
    assert rb_ytext["active_version"] == "v1_baseline"
    assert active_ytext.read_bytes() == baseline_ytext_bytes

    status = get_registry_status(weights_dir=tmp_weights, initialize=False)
    assert status["active_models"]["yolo_pose"]["active_version"] == "v5_baseline"
    assert status["active_models"]["electronics_ocr"]["active_version"] == "v0_disabled"
    assert status["active_models"]["yolo_text"]["active_version"] == "v1_baseline"
    assert any(ev["status"] == "rejected" for ev in status["history"])
    assert any(ev["status"] == "promoted" for ev in status["history"])
    assert any(ev["status"] == "rolled_back" for ev in status["history"])


# ===========================================================================
# 6. Active Promoted 23-Class YOLO + 2.1 MB Electronics OCR ONNX Runtime
# ===========================================================================


def test_active_promoted_yolo_23cls_and_electronics_ocr_runtime():
    """
    Verify BOTH promoted production ONNX models live on disk:
      - `yolov11n_pose_circuit.onnx`: 23 classes `[1, 39, 8400]`, detects `varres`
        on `tile_10`, `varcap` on `tile_02`, and `cap_plus` on `tile_12`.
      - `electronics_ocr.onnx` (~2.1 MB) + `.json`: loads in pure `onnxruntime`,
        `is_electronics_ocr_available() == True`, decodes real vintage RefDes &
        subscript crops accurately with zero CJK/lowercase characters.
      - Production `registry.json` records BOTH promoted versions with matching SHA-256s.
    """
    assert NUM_CLASSES == 26
    assert CLASS_NAMES[20:] == ("varres", "varcap", "cap_plus", "ext_port", "ic_pin", "crystal")

    # (a) Active 24-class or 26-class YOLO ONNX runtime verification
    assert DEFAULT_YOLO_WEIGHTS_PATH.is_file()
    yolo_sess = ort.InferenceSession(str(DEFAULT_YOLO_WEIGHTS_PATH), providers=["CPUExecutionProvider"])
    out_shape = yolo_sess.get_outputs()[0].shape
    assert list(out_shape) in ([1, 40, 8400], [1, 42, 8400]), f"Expected 24/26-class pose output, got {out_shape}"

    detector = VisionDetector(weights_path=DEFAULT_YOLO_WEIGHTS_PATH)
    assert detector.is_available is True

    # Pioneer tile_10 -> native varres with 3rd wiper keypoint 'W'
    img_10 = cv2.imread(str(HIRES_TILES_DIR / "tile_10_tone_controls.png"), cv2.IMREAD_COLOR)
    assert img_10 is not None
    vres_10 = detector.detect(img_10)
    assert vres_10 is not None
    varres_dets = [d for d in vres_10.detections if d.comp_type == "varres"]
    assert len(varres_dets) >= 1, "Expected native YOLO varres detection on Pioneer tile_10"
    assert any(any(kp.name == "W" for kp in d.keypoints) for d in varres_dets)

    # Pioneer tile_02 -> native varcap
    img_02 = cv2.imread(str(HIRES_TILES_DIR / "tile_02_rf_jfet.png"), cv2.IMREAD_COLOR)
    assert img_02 is not None
    vres_02 = detector.detect(img_02)
    assert vres_02 is not None
    varcap_dets = [d for d in vres_02.detections if d.comp_type == "varcap"]
    assert len(varcap_dets) >= 1, "Expected native YOLO varcap detection on Pioneer tile_02"

    # Pioneer tile_12 -> native cap_plus marks
    img_12 = cv2.imread(str(HIRES_TILES_DIR / "tile_12_psu_reg.png"), cv2.IMREAD_COLOR)
    assert img_12 is not None
    vres_12 = detector.detect(img_12)
    assert vres_12 is not None
    assert len(vres_12.cap_plus_marks) >= 3, (
        f"Expected >= 3 native YOLO cap_plus marks on Pioneer tile_12, got {len(vres_12.cap_plus_marks)}"
    )

    # (b) Active 2.1 MB Electronics OCR ONNX runtime verification
    assert DEFAULT_OCR_WEIGHTS_PATH.is_file()
    assert DEFAULT_OCR_WEIGHTS_PATH.with_suffix(".json").is_file()
    ocr_mb = DEFAULT_OCR_WEIGHTS_PATH.stat().st_size / (1024.0 * 1024.0)
    assert 0.5 <= ocr_mb <= 5.0, f"Expected compact ~2.1 MB OCR ONNX, got {ocr_mb:.2f} MB"
    assert is_electronics_ocr_available() is True

    real_val_manifest = OCR_DATASET_DIR / "real_val_manifest.jsonl"
    assert real_val_manifest.is_file()
    entries = [
        json.loads(line)
        for line in real_val_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sub_entries: List[Tuple[str, str]] = [
        (e["png_path"], str(e["label"]).strip().upper())
        for e in entries
        if e.get("category") == "real_refdes_subscript"
    ]
    gemini_val_crops = REPO_ROOT / "training" / "gemini_ocr_dataset" / "crops_val.jsonl"
    if gemini_val_crops.is_file():
        for line in gemini_val_crops.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ge = json.loads(line)
            if ge.get("has_subscript") and ge.get("category") == "refdes":
                sub_entries.append((ge["image_path"], str(ge["text"]).strip().upper()))

    ref_entries: List[Tuple[str, str]] = [
        (e["png_path"], str(e["label"]).strip().upper())
        for e in entries
        if e.get("category") == "real_refdes"
    ][:18]
    sample_entries = sub_entries + ref_entries
    assert len(sub_entries) >= 2 and len(sample_entries) >= 15

    crops: List[np.ndarray] = []
    labels: List[str] = []
    for rel_path, gt_label in sample_entries:
        p = REPO_ROOT / rel_path
        assert p.is_file(), f"Missing real OCR crop: {p}"
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert im is not None
        crops.append(im)
        labels.append(gt_label)

    raw_preds = recognize_electronics_crops(crops, strip_borders=False)
    refdes_preds = recognize_refdes_crops(crops, strip_borders=False)
    assert len(raw_preds) == len(labels) == len(refdes_preds)

    exact_matches = 0
    for (txt, conf), (rtxt, _rconf), gt in zip(raw_preds, refdes_preds, labels):
        assert all(ord(ch) < 128 or ch in ("μ", "Ω") for ch in txt), f"Unexpected non-electronics char in {txt!r}"
        assert txt == txt.upper(), f"Unexpected lowercase char in {txt!r}"
        if txt.strip().upper() == gt or (rtxt and rtxt.upper() == gt):
            exact_matches += 1

    acc = exact_matches / float(len(labels))
    assert acc >= 0.80, f"Expected >= 80% exact match on real vintage RefDes/subscript crops, got {acc:.1%}"

    # Verify lowered-subscript crops specifically decode cleanly across the full held-out set
    sub_hits = sum(
        1
        for (txt, _), (rtxt, _), gt in zip(
            raw_preds[: len(sub_entries)],
            refdes_preds[: len(sub_entries)],
            labels[: len(sub_entries)],
        )
        if txt.strip().upper() == gt or (rtxt and rtxt.upper() == gt)
    )
    min_sub_hits = max(1, len(sub_entries) - 1) if len(sub_entries) <= 5 else int(0.85 * len(sub_entries))
    assert sub_hits >= min_sub_hits, (
        f"Expected >= {min_sub_hits}/{len(sub_entries)} held-out vintage subscript crops to decode accurately, "
        f"got {sub_hits}/{len(sub_entries)}"
    )

    # (c) Production registry.json records ALL THREE models (yolo_pose, electronics_ocr, yolo_text) & valid SHA-256s
    from backend.vector_decomp.schematic_ocr_engine import (
        DEFAULT_YOLO_TEXT_WEIGHTS_PATH,
        SchematicOCREngine,
        is_yolo_text_available,
    )

    assert DEFAULT_YOLO_TEXT_WEIGHTS_PATH.is_file()
    assert is_yolo_text_available() is True
    assert SchematicOCREngine.no_downscale is True

    reg_path = DEFAULT_WEIGHTS_DIR / "registry.json"
    assert reg_path.is_file()
    reg_status = get_registry_status(initialize=False)
    active = reg_status["active_models"]

    yp = active["yolo_pose"]
    eo = active["electronics_ocr"]
    yt = active["yolo_text"]
    assert yp["active_version"] != "v5_baseline", "Expected promoted 23-class yolo_pose version"
    assert eo["active_version"] != "v0_disabled", "Expected promoted electronics_ocr version"
    assert yt["active_version"] is not None, "Expected registered yolo_text version"
    assert yp["active_file_exists"] is True
    assert eo["active_file_exists"] is True
    assert yt["active_file_exists"] is True
    assert yp["sha256"] == _sha256_file(DEFAULT_YOLO_WEIGHTS_PATH)
    assert eo["sha256"] == _sha256_file(DEFAULT_OCR_WEIGHTS_PATH)
    assert yt["sha256"] == _sha256_file(DEFAULT_YOLO_TEXT_WEIGHTS_PATH)
    assert (DEFAULT_WEIGHTS_DIR / "versions" / "yolo_pose_v5_baseline.onnx").is_file()
    assert (DEFAULT_WEIGHTS_DIR / "versions" / "yolo_text_v1_baseline.onnx").is_file()


# ===========================================================================
# 7. Self-Improve API Endpoints & Validation via TestClient
# ===========================================================================


def test_self_improve_api_endpoints_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Verify `/api/self-improve/status`, `/api/self-improve/mine`, and
    `/api/self-improve/rollback` via `TestClient` without mutating production state.
    """
    client = TestClient(app)

    # 1. GET /api/self-improve/status
    r_status = client.get("/api/self-improve/status")
    assert r_status.status_code == 200
    body = r_status.json()
    assert {"registry", "active_models", "golden_eval", "staging", "recent_cycles"}.issubset(body.keys())
    assert body["golden_eval"]["present"] is True
    assert body["golden_eval"]["frozen"] is True
    assert body["golden_eval"]["summary"]["total_tiles"] == 15
    assert body["active_models"]["yolo_pose"]["active_file_exists"] is True
    assert body["active_models"]["electronics_ocr"]["active_file_exists"] is True
    assert body["active_models"]["yolo_text"]["active_file_exists"] is True

    # 2. POST /api/self-improve/mine (isolated tmp_path archive & staging)
    import backend.self_improve.upload_harvester as uh_mod

    tmp_archive = tmp_path / "api_archive"
    tmp_staging = tmp_path / "api_staging"
    tmp_archive.mkdir()
    opt_out_job = tmp_archive / "job_api_optout"
    opt_out_job.mkdir()
    (opt_out_job / "metadata.json").write_text(
        json.dumps({"job_id": "job_api_optout", "filename": "x.png", "store_for_training": False}),
        encoding="utf-8",
    )

    monkeypatch.setattr(uh_mod, "DEFAULT_ARCHIVE_DIRS", (tmp_archive,))
    monkeypatch.setattr(uh_mod, "DEFAULT_STAGING_ROOT", tmp_staging)

    r_mine = client.post(
        "/api/self-improve/mine",
        params={"max_jobs": 2, "max_tiles_per_job": 2, "harvest_ocr_crops": False},
    )
    assert r_mine.status_code == 200, r_mine.text
    mine_body = r_mine.json()
    assert mine_body["status"] == "ok"
    assert mine_body["max_jobs"] == 2
    assert mine_body["mining"]["jobs_skipped_opt_out"] == 1
    assert mine_body["mining"]["staging_root"] == str(tmp_staging)

    # Query bounds validation
    r_mine_bad = client.post("/api/self-improve/mine", params={"max_jobs": 0})
    assert r_mine_bad.status_code == 422
    r_mine_too_big = client.post("/api/self-improve/mine", params={"max_jobs": 99})
    assert r_mine_too_big.status_code == 422

    # 3. POST /api/self-improve/rollback validation (400 invalid kind, 404 unknown version)
    r_rb_bad_kind = client.post(
        "/api/self-improve/rollback",
        json={"model_kind": "invalid_model_kind"},
    )
    assert r_rb_bad_kind.status_code == 400

    r_rb_missing_ver = client.post(
        "/api/self-improve/rollback",
        json={"model_kind": "yolo_pose", "target_version": "v999_nonexistent"},
    )
    assert r_rb_missing_ver.status_code == 404

    # Successful rollback verified against an isolated tmp_path weights directory
    import backend.self_improve.model_registry as mr_mod

    iso_weights = tmp_path / "api_weights"
    iso_weights.mkdir()
    orig_bytes = b"API_ROLLBACK_TEST_BASELINE_BYTES"
    (iso_weights / "yolov11n_pose_circuit.onnx").write_bytes(orig_bytes)
    ensure_registry(weights_dir=iso_weights)
    cand = tmp_path / "api_cand.onnx"
    cand.write_bytes(b"API_ROLLBACK_TEST_PROMOTED_BYTES")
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
        metadata={"version": "v6_api_test"},
        weights_dir=iso_weights,
    )
    monkeypatch.setattr(mr_mod, "DEFAULT_WEIGHTS_DIR", iso_weights)

    r_rb_ok = client.post(
        "/api/self-improve/rollback",
        json={"model_kind": "yolo_pose", "target_version": "v5_baseline"},
    )
    assert r_rb_ok.status_code == 200, r_rb_ok.text
    rb_body = r_rb_ok.json()
    assert rb_body["rolled_back"] is True
    assert rb_body["active_version"] == "v5_baseline"
    assert (iso_weights / "yolov11n_pose_circuit.onnx").read_bytes() == orig_bytes


# ===========================================================================
# 8. Empty-Vision Fusion Guard, Hard-Negative Staging & Orchestrator Step 1c
# ===========================================================================


def test_empty_vision_fusion_guard_hard_negatives_and_orchestrator_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Focused regression coverage for:
      1. `fusion.fuse_vision_and_vector_geometry`:
         - Active YOLO returning 0 component detections on a >=500px non-dense tile
           (even with stray wire junctions) stays `vision_active=True` and suppresses
           bare vector-fallback passives instead of falling back to unfiltered vector mode.
         - Vector-fallback passives >=55% inside multi-char Layer-2 OCR tokens are suppressed.
         - `vision_res=None` (YOLO disabled) still preserves vector fallbacks cleanly.
      2. Staged hard-negative dataset invariants (`training/self_improve_staging/hard_negatives/`):
         - Strictly empty 0-byte `.txt` labels and 0px overlap with Frozen Golden exclusions.
      3. `training/run_self_improve.py` Step 1c (`harvest_hard_negative_tiles`) wiring across
         `eval_only`, `dry_run`, disabled, and offline `--skip-teacher` autonomous cycles.
    """
    from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
    from backend.vision_model.fusion import fuse_vision_and_vector_geometry
    from backend.vision_model.schema import VisionDetection, VisionJunction, VisionResult

    # --- 1. Empty-vision & OCR-covered vector-fallback protection ---
    vg_hn = VectorGraph(width=800, height=800, is_dense_sheet=False)
    bare_vec = [
        DetectedElement(id="v_cap", comp_type="cap", bbox=(200, 200, 28, 24), cx=214.0, cy=212.0, confidence=0.92),
        DetectedElement(id="v_pol", comp_type="polcap", bbox=(320, 200, 30, 32), cx=335.0, cy=216.0, confidence=0.91),
        DetectedElement(id="v_res", comp_type="res", bbox=(440, 200, 48, 18), cx=464.0, cy=209.0, confidence=0.90),
        DetectedElement(id="v_ind", comp_type="ind", bbox=(200, 360, 44, 22), cx=222.0, cy=371.0, confidence=0.90),
        DetectedElement(id="v_gnd", comp_type="gnd", bbox=(320, 360, 24, 24), cx=332.0, cy=372.0, confidence=0.90),
    ]

    # (a) Active YOLO ran with 0 detections (even with a stray junction) -> suppress bare fallbacks
    empty_vis = VisionResult(
        detections=[],
        junctions=[VisionJunction(x=120.0, y=120.0, confidence=0.82)],
        model_name="yolov11n_pose_circuit.onnx",
        image_width=800,
        image_height=800,
    )
    res_empty = fuse_vision_and_vector_geometry(
        vision_res=empty_vis,
        vg=vg_hn,
        mag_elements=[],
        vec_elements=bare_vec,
    )
    assert res_empty.vision_active is True
    assert res_empty.elements == [], f"Expected empty-vision tile to suppress bare fallbacks, got {res_empty.elements}"
    assert res_empty.stats["vector_suppressed"] >= len(bare_vec)

    # (b) Active YOLO with a real component + OCR-covered vector-fallback passive -> keep real, suppress OCR ghost
    vis_with_real = VisionResult(
        detections=[
            VisionDetection(
                class_id=0,
                comp_type="res",
                bbox=(100, 100, 60, 24),
                cx=130.0,
                cy=112.0,
                confidence=0.91,
            )
        ],
        model_name="yolov11n_pose_circuit.onnx",
        image_width=800,
        image_height=800,
    )
    ocr_tok = AnnotatedTextToken(
        text="CAPACITORS",
        raw_text="CAPACITORS",
        cx=340.0,
        cy=212.0,
        bbox=(290, 198, 100, 28),
        score=0.93,
        role="other",
    )
    ocr_ghost_vec = [
        DetectedElement(
            id="v_ocr_cap",
            comp_type="cap",
            bbox=(300, 202, 26, 20),
            cx=313.0,
            cy=212.0,
            confidence=0.95,
        )
    ]
    res_ocr_guard = fuse_vision_and_vector_geometry(
        vision_res=vis_with_real,
        vg=vg_hn,
        mag_elements=[],
        vec_elements=ocr_ghost_vec,
        ocr_tokens_for_ghost_guard=[ocr_tok],
    )
    assert res_ocr_guard.vision_active is True
    assert len(res_ocr_guard.elements) == 1
    assert res_ocr_guard.elements[0].comp_type == "res"
    assert res_ocr_guard.stats["vector_suppressed"] >= 1

    # (c) YOLO disabled (`vision_res=None`) -> vector fallbacks remain active
    res_no_vis = fuse_vision_and_vector_geometry(
        vision_res=None,
        vg=vg_hn,
        mag_elements=[],
        vec_elements=bare_vec[:2],
    )
    assert res_no_vis.vision_active is False
    assert len(res_no_vis.elements) == 2

    # --- 2. Staged hard-negatives zero-leakage & empty-label verification ---
    hn_manifest = REPO_ROOT / "training" / "self_improve_staging" / "hard_negatives" / "manifest.json"
    if hn_manifest.is_file():
        hn_data = json.loads(hn_manifest.read_text(encoding="utf-8"))
        assert hn_data.get("golden_overlap_verified_zero") is True
        exclusions = load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH)
        excl_shas = exclusions["excluded_sha256s"]
        rects_by_key = exclusions["rects_by_key"]
        tiles_list = hn_data.get("tiles") or []
        assert len(tiles_list) >= 1
        for rec in tiles_list:
            img_p = Path(rec["image_path"])
            lbl_p = Path(rec["label_path"])
            assert img_p.is_file(), f"Missing staged hard-negative image: {img_p}"
            assert lbl_p.is_file(), f"Missing staged hard-negative label: {lbl_p}"
            assert lbl_p.stat().st_size == 0, f"Hard-negative label must be empty 0-byte file: {lbl_p}"
            assert str(rec.get("image_sha256", "")).lower() not in excl_shas
            brand = str(rec.get("brand", "")).lower()
            pbb = rec.get("pixel_bbox")
            if brand in rects_by_key and isinstance(pbb, list) and len(pbb) == 4:
                rect = (int(pbb[0]), int(pbb[1]), int(pbb[2]), int(pbb[3]))
                for er in rects_by_key[brand]:
                    assert not _rects_overlap_strict(rect, er), (
                        f"Staged hard negative {rec['tile_id']} bbox {rect} overlaps golden rect {er}"
                    )

    # --- 3. Orchestrator `run_self_improve_cycle` Step 1c wiring ---
    import backend.self_improve.golden_eval as ge_mod
    import backend.self_improve.teacher_distiller as td_mod
    import backend.self_improve.upload_harvester as uh_mod
    import training.run_self_improve as rsi_mod

    iso_weights = tmp_path / "rsi_weights"
    iso_weights.mkdir()
    (iso_weights / "yolov11n_pose_circuit.onnx").write_bytes(b"FAKE_YOLO_ACTIVE")
    iso_staging = tmp_path / "rsi_staging"
    iso_runs = tmp_path / "rsi_runs"

    fake_eval = {
        "composite_score": 0.8800,
        "component_f1": 0.9800,
        "rare_class_f1": 0.9000,
        "connection_f1": 0.9680,
        "refdes_exact_match": 0.7600,
        "value_accuracy": 0.8000,
        "cap_plus_detected": 42,
        "false_junction_on_plus_rate": 0.0,
        "hard_negative_fps": 0,
        "auto_number_violations": 0,
        "mean_latency_ms": 4000.0,
        "per_tile": [],
    }
    hn_calls: List[Dict[str, Any]] = []

    def _fake_harvest_archive(**kwargs: Any) -> Dict[str, Any]:
        return {"jobs_harvested": 0, "tiles_mined_this_run": 0}

    def _fake_harvest_ocr(**kwargs: Any) -> Dict[str, Any]:
        return {"crops_harvested_this_run": 0, "total_accepted_ocr": 0}

    def _fake_harvest_hn(**kwargs: Any) -> Dict[str, Any]:
        hn_calls.append(dict(kwargs))
        return {
            "output_dir": str(iso_staging / "hard_negatives"),
            "manifest_path": str(iso_staging / "hard_negatives" / "manifest.json"),
            "total_hard_negatives": 5,
            "by_brand": {"pioneer": 2, "yamaha": 2, "toshiba": 1},
            "golden_overlap_verified_zero": True,
            "tiles": [{"tile_id": "dummy_omitted_from_report"}],
        }

    class _FakeDistiller:
        def __init__(self, **kwargs: Any) -> None:
            self.dry_run = bool(kwargs.get("dry_run", True))
            self.teacher_status = "offline_skipped" if self.dry_run else "ok"
            self.calls_used = 0
            self.cache_hits = 0

        def distill_mined_tiles(self, **kwargs: Any) -> Dict[str, Any]:
            return {"accepted": 0, "quarantined": 0}

    monkeypatch.setattr(ge_mod, "evaluate_pipeline_on_golden_set", lambda **kw: dict(fake_eval))
    monkeypatch.setattr(uh_mod, "harvest_archive_uploads", _fake_harvest_archive)
    monkeypatch.setattr(uh_mod, "harvest_self_labeled_ocr_crops", _fake_harvest_ocr)
    monkeypatch.setattr(uh_mod, "harvest_hard_negative_tiles", _fake_harvest_hn)
    monkeypatch.setattr(td_mod, "TeacherDistiller", _FakeDistiller)

    # (a) eval_only skips Step 1c
    rep_eval = rsi_mod.run_self_improve_cycle(
        eval_only=True,
        staging_root=iso_staging,
        runs_dir=iso_runs,
        weights_dir=iso_weights,
    )
    assert rep_eval["status"] == "completed"
    assert rep_eval["steps"]["harvest_hard_negatives"]["status"] == "skipped_eval_only"
    assert len(hn_calls) == 0

    # (b) dry_run skips Step 1c without side effects
    rep_dry = rsi_mod.run_self_improve_cycle(
        dry_run=True,
        skip_teacher=True,
        staging_root=iso_staging,
        runs_dir=iso_runs,
        weights_dir=iso_weights,
    )
    assert rep_dry["status"] == "completed"
    assert rep_dry["steps"]["harvest_hard_negatives"]["status"] == "dry_run_skipped"
    assert len(hn_calls) == 0

    # (c) harvest_hard_negatives=False skips Step 1c cleanly
    rep_disabled = rsi_mod.run_self_improve_cycle(
        skip_teacher=True,
        harvest_hard_negatives=False,
        staging_root=iso_staging,
        runs_dir=iso_runs,
        weights_dir=iso_weights,
    )
    assert rep_disabled["status"] == "completed"
    assert rep_disabled["steps"]["harvest_hard_negatives"]["status"] == "skipped_disabled"
    assert len(hn_calls) == 0

    # (d) full offline autonomous cycle invokes Step 1c with zero teacher calls & compacts tiles list
    rep_auto = rsi_mod.run_self_improve_cycle(
        skip_teacher=True,
        harvest_hard_negatives=True,
        max_hard_negatives=12,
        staging_root=iso_staging,
        runs_dir=iso_runs,
        weights_dir=iso_weights,
    )
    assert rep_auto["status"] == "completed"
    assert len(hn_calls) == 1
    assert hn_calls[0]["distiller"] is None
    assert hn_calls[0]["max_teacher_verifications"] == 0
    assert hn_calls[0]["target_total"] == 12
    assert hn_calls[0]["staging_root"] == iso_staging
    hn_step = rep_auto["steps"]["harvest_hard_negatives"]
    assert hn_step["status"] == "ok"
    assert hn_step["total_hard_negatives"] == 5
    assert hn_step["golden_overlap_verified_zero"] is True
    assert "tiles" not in hn_step
    assert Path(rep_auto["report_path"]).is_file()
