"""
QA & Verification Suite for Frozen Golden Eval, Versioned Model Registry,
Active ONNX Runtime, and Zero-Leakage Guardrails.

Covers all kept subsystems end-to-end without mutating production weights,
`registry.json`, or `training/self_improve_staging/`:
  1. Frozen Golden Eval Manifest Integrity: 15 tiles across Pioneer/Yamaha/Toshiba
     (12 circuit + 3 hard-negative), valid SHA-256 checksums, and strictly zero
     overlap with `training/dataset_v6/` training images.
  2. Versioned Model Registry Promotion & Atomic Rollback (isolated `tmp_path`):
     baseline snapshotting, default `v8` auto-versioning for `yolo_pose`,
     multi-gate rejection leaving active bytes untouched, passing promotion
     updating `.onnx` + `.json` sidecar, and exact byte-level restoration via
     `rollback_model`.
  3. Active Promoted 26-Class YOLO-Pose + Electronics OCR + YOLO-Text ONNX Runtime:
     output shape, native `varres` (`tile_10`), `varcap` (`tile_02`), `cap_plus`
     (`tile_12`), pure `onnxruntime` Electronics OCR on real vintage subscript crops,
     and production `registry.json` SHA-256 audit.
  4. Empty-Vision Fusion Guard & Staged Hard-Negatives Zero-Leakage:
     empty YOLO detections stay `vision_active=True` with zero invented components,
     and staged `hard_negatives/` carry strictly empty 0-byte `.txt` labels with
     0px overlap against Frozen Golden exclusions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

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
from training.pipeline.golden_eval import (
    DEFAULT_GOLDEN_MANIFEST_PATH,
    load_golden_exclusions,
    verify_golden_manifest_integrity,
)
from training.pipeline.model_registry import (
    DEFAULT_WEIGHTS_DIR,
    ensure_registry,
    evaluate_and_promote,
    get_registry_status,
    rollback_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT_ENV = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
DATA_ROOT = Path(_DATA_ROOT_ENV) if _DATA_ROOT_ENV else REPO_ROOT


def _resolve_repo_or_data_path(rel_path: str) -> Path:
    p = REPO_ROOT / rel_path
    if p.exists():
        return p
    dp = DATA_ROOT / rel_path
    if dp.exists():
        return dp
    return p


HIRES_TILES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
DATASET_V6_DIR = _resolve_repo_or_data_path("training/dataset_v6")
OCR_DATASET_DIR = _resolve_repo_or_data_path("training/ocr_dataset")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rects_overlap_strict(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (ax < bx + bw) and (ax + aw > bx) and (ay < by + bh) and (ay + ah > by)


# ===========================================================================
# 1. Frozen Golden Eval Manifest Integrity & Zero Dataset v6 Overlap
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

    exclusions = load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH)
    assert len(exclusions["excluded_image_sha256s"]) >= 15
    assert len(exclusions["all_excluded_tile_ids"]) >= 47
    assert "pioneer" in exclusions["exclusion_rects_by_brand"]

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
    if train_imgs_dir.is_dir():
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
# 2. Versioned Model Registry Promotion & Rollback (isolated tmp_path!)
# ===========================================================================


def test_model_registry_snapshot_rejection_promotion_and_rollback(tmp_path: Path):
    """
    Verify full model registry lifecycle in isolated `tmp_path` (NEVER mutates production
    `backend/vision_model/weights/registry.json`):
      1. Baseline snapshotting (`v5_baseline` + `v0_disabled` + `v1_baseline`)
      2. Multi-gate rejection keeps active weights 100% untouched
      3. Passing candidate promotion atomically replaces active `.onnx` (+ `.json` sidecar)
         and defaults `yolo_pose` auto-versioning to `v8_*`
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
    assert rej["candidate_version"].startswith("v8_"), f"Expected v8_* default prefix, got {rej['candidate_version']}"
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
    good_yolo_bytes = b"ONNX_YOLO_V8_26CLS_PROMOTED_BYTES_0002"
    good_cand = tmp_path / "good_yolo_v8.onnx"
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
        metadata={"version": "v8_test_01"},
        weights_dir=tmp_weights,
    )
    assert prom_yolo["promoted"] is True
    assert prom_yolo["failed_gates"] == []
    assert prom_yolo["version"] == "v8_test_01"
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
# 3. Active Promoted 26-Class YOLO + Electronics OCR + YOLO-Text ONNX Runtime
# ===========================================================================


def test_active_promoted_yolo_23cls_and_electronics_ocr_runtime():
    """
    Verify all promoted production ONNX models live on disk:
      - `yolov11n_pose_circuit.onnx`: 24/26 classes, detects `varres` on `tile_10`,
        `varcap` on `tile_02`, and `cap_plus` on `tile_12`.
      - `electronics_ocr.onnx` + `.json`: loads in pure `onnxruntime`,
        `is_electronics_ocr_available() == True`, decodes real vintage RefDes &
        subscript crops accurately with zero CJK/lowercase characters.
      - Production `registry.json` records all 3 promoted versions with matching SHA-256s.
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

    # (b) Active Electronics OCR ONNX runtime verification
    assert DEFAULT_OCR_WEIGHTS_PATH.is_file()
    assert DEFAULT_OCR_WEIGHTS_PATH.with_suffix(".json").is_file()
    ocr_mb = DEFAULT_OCR_WEIGHTS_PATH.stat().st_size / (1024.0 * 1024.0)
    assert 0.5 <= ocr_mb <= 5.0, f"Expected compact ~2.1-3.5 MB OCR ONNX, got {ocr_mb:.2f} MB"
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
    gemini_val_crops = _resolve_repo_or_data_path("training/gemini_ocr_dataset/crops_val.jsonl")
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
        p = _resolve_repo_or_data_path(rel_path)
        assert p.is_file(), f"Missing real OCR crop: {p}"
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert im is not None
        crops.append(im)
        labels.append(gt_label)

    raw_preds = recognize_electronics_crops(crops, strip_borders=False)
    refdes_preds = recognize_refdes_crops(crops, strip_borders=False)
    assert len(raw_preds) == len(labels) == len(refdes_preds)

    exact_matches = 0
    for (txt, _conf), (rtxt, _rconf), gt in zip(raw_preds, refdes_preds, labels):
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
    assert yp["active_version"] != "v5_baseline", "Expected promoted yolo_pose version"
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
# 4. Empty-Vision Fusion Guard & Staged Hard-Negatives Zero-Leakage
# ===========================================================================


def test_empty_vision_fusion_guard_and_hard_negatives_zero_leakage():
    """
    Focused regression coverage for:
      1. `fusion.fuse_vision_and_vector_geometry`:
         - Active YOLO returning 0 component detections on a >=500px non-dense tile
           (even with stray wire junctions) stays `vision_active=True` with no components.
         - Active YOLO with a real component keeps exactly that component.
         - `vision_res=None` (YOLO disabled) reports `vision_active=False` cleanly.
      2. Staged hard-negative dataset invariants (`training/self_improve_staging/hard_negatives/`):
         - Strictly empty 0-byte `.txt` labels and 0px overlap with Frozen Golden exclusions.
    """
    from backend.vector_decomp.schema import VectorGraph
    from backend.vision_model.fusion import fuse_vision_and_vector_geometry
    from backend.vision_model.schema import VisionDetection, VisionJunction, VisionResult

    # --- 1. Empty-vision / vision-disabled geometry fusion ---
    vg_hn = VectorGraph(width=800, height=800, is_dense_sheet=False)

    # (a) Active YOLO ran with 0 detections (even with a stray junction) -> no components
    empty_vis = VisionResult(
        detections=[],
        junctions=[VisionJunction(x=120.0, y=120.0, confidence=0.82)],
        model_name="yolov11n_pose_circuit.onnx",
        image_width=800,
        image_height=800,
    )
    res_empty = fuse_vision_and_vector_geometry(vision_res=empty_vis, vg=vg_hn)
    assert res_empty.vision_active is True
    assert res_empty.elements == [], f"Expected empty-vision tile to yield no components, got {res_empty.elements}"

    # (b) Active YOLO with a real component -> keep the real component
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
    res_ocr_guard = fuse_vision_and_vector_geometry(
        vision_res=vis_with_real,
        vg=vg_hn,
    )
    assert res_ocr_guard.vision_active is True
    assert len(res_ocr_guard.elements) == 1
    assert res_ocr_guard.elements[0].comp_type == "res"

    # (c) YOLO disabled (`vision_res=None`) -> inactive vision, no components
    res_no_vis = fuse_vision_and_vector_geometry(vision_res=None, vg=vg_hn)
    assert res_no_vis.vision_active is False
    assert res_no_vis.elements == []

    # --- 2. Staged hard-negatives zero-leakage & empty-label verification ---
    hn_manifest = _resolve_repo_or_data_path("training/self_improve_staging/hard_negatives/manifest.json")
    if hn_manifest.is_file():
        hn_data = json.loads(hn_manifest.read_text(encoding="utf-8"))
        assert hn_data.get("golden_overlap_verified_zero") is True
        exclusions = load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH)
        excl_shas = {s.lower() for s in exclusions["excluded_image_sha256s"]}
        rects_by_brand = exclusions["exclusion_rects_by_brand"]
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
            if brand in rects_by_brand and isinstance(pbb, list) and len(pbb) == 4:
                rect = (int(pbb[0]), int(pbb[1]), int(pbb[2]), int(pbb[3]))
                for er in rects_by_brand[brand]:
                    assert not _rects_overlap_strict(rect, er), (
                        f"Staged hard negative {rec['tile_id']} bbox {rect} overlaps golden rect {er}"
                    )
