#!/usr/bin/env python3
"""
One-Command Zero-HITL Autonomous Self-Improvement Loop Orchestrator for RetroSchem.

Orchestrates the complete closed loop:
  Step 1: Mine anomalies, harvest Storefront archive uploads, self-labeled OCR crops,
          and zero-leakage hard-negative tiles respecting frozen golden exclusions.
  Step 2: Selective budget-capped Teacher distillation + Strict Multi-Signal Consensus Gate
          (skips Gemini API cleanly when `--skip-teacher`, `--dry-run`, or offline while still
          running deterministic physics + pixel-verifier + OCR self-consensus).
  Step 3: Optional Electronics OCR CRNN dataset build & MPS ONNX training (`--train-ocr`).
  Step 4: Optional 26-class YOLOv11n-pose dataset build & MPS ONNX training (`--train-yolo`).
  Step 5: Frozen Golden Eval comparing active baseline vs candidate weights + strict
          gate-checked auto-promotion (`evaluate_and_promote`) with zero-regression guarantees.
  Step 6: Persist timestamped cycle report under `data/self_improve_runs/cycle_<ts>.json`.

Examples:
  # Fast evaluation-only check of active models on the Frozen Golden Set:
  .venv/bin/python training/run_self_improve.py --eval-only

  # Dry-run full mining + offline self-consensus + gate check on staged candidates:
  .venv/bin/python training/run_self_improve.py --skip-teacher --eval-staged-candidates --dry-run

  # Evaluate and auto-promote staged OCR & YOLO candidates if every gate passes:
  .venv/bin/python training/run_self_improve.py --eval-only --eval-staged-candidates

  # Full autonomous cycle with MPS retraining of both models:
  .venv/bin/python training/run_self_improve.py --skip-teacher --train-ocr --train-yolo
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_STAGING_ROOT: Path = _REPO_ROOT / "training" / "self_improve_staging"
DEFAULT_RUNS_DIR: Path = _REPO_ROOT / "data" / "self_improve_runs"
DEFAULT_TRAIN_PYTHON: Path = _REPO_ROOT / ".venv-train" / "bin" / "python"
DEFAULT_OCR_CANDIDATE: Path = DEFAULT_STAGING_ROOT / "candidates" / "electronics_ocr_candidate.onnx"
DEFAULT_YOLO_CANDIDATE: Path = DEFAULT_STAGING_ROOT / "candidates" / "yolov11n_pose_v8_iter1.onnx"
DEFAULT_YOLO_TEXT_CANDIDATE: Path = DEFAULT_STAGING_ROOT / "candidates" / "yolov11n_text_candidate.onnx"


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    raw = json.dumps(payload, indent=2, default=str) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _compact_eval(metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(metrics, dict):
        return None
    return {k: v for k, v in metrics.items() if k != "per_tile"}


def _resolve_train_python(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    if DEFAULT_TRAIN_PYTHON.is_file():
        return DEFAULT_TRAIN_PYTHON
    return Path(sys.executable)


def _run_training_step(
    label: str,
    script_rel: str,
    *,
    train_python: Path,
    extra_args: Optional[List[str]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    script_path = _REPO_ROOT / script_rel
    cmd = [str(train_python), str(script_path)] + list(extra_args or [])
    if not script_path.is_file():
        return {
            "step": label,
            "status": "missing_script",
            "script": str(script_path),
            "command": cmd,
            "ok": False,
        }
    if dry_run:
        return {
            "step": label,
            "status": "dry_run_skipped",
            "script": str(script_path),
            "command": cmd,
            "ok": True,
        }

    t0 = time.perf_counter()
    print(f"[self-improve] Running {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    tail_out = (proc.stdout or "").splitlines()[-25:]
    tail_err = (proc.stderr or "").splitlines()[-25:]
    ok = proc.returncode == 0
    if not ok:
        print(f"[self-improve] {label} FAILED (exit={proc.returncode}, {elapsed_s}s)", flush=True)
    else:
        print(f"[self-improve] {label} completed OK ({elapsed_s}s)", flush=True)
    return {
        "step": label,
        "status": "ok" if ok else "failed",
        "ok": ok,
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "command": cmd,
        "stdout_tail": tail_out,
        "stderr_tail": tail_err,
    }


def run_self_improve_cycle(
    *,
    eval_only: bool = False,
    dry_run: bool = False,
    skip_teacher: bool = False,
    train_ocr: bool = False,
    train_yolo: bool = False,
    eval_staged_candidates: bool = False,
    harvest_hard_negatives: bool = True,
    max_hard_negatives: int = 48,
    max_tiles: Optional[int] = None,
    max_jobs: int = 10,
    max_teacher_calls: int = 12,
    yolo_candidate: Optional[Path] = None,
    ocr_candidate: Optional[Path] = None,
    yolo_text_candidate: Optional[Path] = None,
    staging_root: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    weights_dir: Optional[Path] = None,
    train_python: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one full autonomous self-improvement cycle and persist a timestamped JSON report."""
    from backend.self_improve.golden_eval import (
        DEFAULT_GOLDEN_MANIFEST_PATH,
        evaluate_ocr_model_on_golden_crops,
        evaluate_pipeline_on_golden_set,
        verify_golden_manifest_integrity,
    )
    from backend.self_improve.model_registry import (
        ensure_registry,
        evaluate_and_promote,
        get_registry_status,
        record_baseline_eval,
    )

    t_cycle_start = time.perf_counter()
    started_at = _utc_now_iso()
    cycle_id = f"cycle_{_utc_stamp()}"

    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    out_runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    m_path = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH
    t_py = _resolve_train_python(train_python)

    report: Dict[str, Any] = {
        "cycle_id": cycle_id,
        "started_at": started_at,
        "completed_at": None,
        "elapsed_s": 0.0,
        "options": {
            "eval_only": bool(eval_only),
            "dry_run": bool(dry_run),
            "skip_teacher": bool(skip_teacher),
            "train_ocr": bool(train_ocr),
            "train_yolo": bool(train_yolo),
            "eval_staged_candidates": bool(eval_staged_candidates),
            "harvest_hard_negatives": bool(harvest_hard_negatives),
            "max_hard_negatives": int(max_hard_negatives),
            "max_tiles": max_tiles,
            "max_jobs": max_jobs,
            "max_teacher_calls": max_teacher_calls,
        },
        "steps": {},
        "baseline_eval": None,
        "candidates": {},
        "promotions": [],
        "rejections": [],
        "registry_after": None,
        "status": "running",
    }

    # Step 0: Verify Frozen Golden Eval Set immutability
    integrity = verify_golden_manifest_integrity(m_path)
    report["steps"]["golden_integrity"] = integrity
    if not integrity["valid"]:
        report["status"] = "failed_golden_integrity"
        report["completed_at"] = _utc_now_iso()
        report["elapsed_s"] = round(time.perf_counter() - t_cycle_start, 2)
        report_path = out_runs_dir / f"{cycle_id}.json"
        _atomic_write_json(report_path, report)
        report["report_path"] = str(report_path)
        return report

    # Ensure model registry is initialized (unless dry_run and not yet initialized)
    if not dry_run:
        ensure_registry(weights_dir=weights_dir)

    # Step 1: Mine anomalies, harvest Storefront archive uploads, OCR crops & hard-negative tiles
    if eval_only:
        report["steps"]["mine_uploads"] = {"status": "skipped_eval_only"}
        report["steps"]["harvest_hard_negatives"] = {"status": "skipped_eval_only"}
        report["steps"]["teacher_distill"] = {"status": "skipped_eval_only"}
    else:
        if dry_run:
            report["steps"]["mine_uploads"] = {
                "status": "dry_run_skipped",
                "staging_root": str(stage_dir),
                "max_jobs": max_jobs,
            }
            report["steps"]["harvest_hard_negatives"] = {
                "status": "dry_run_skipped",
                "enabled": bool(harvest_hard_negatives),
                "staging_root": str(stage_dir),
                "target_total": int(max_hard_negatives),
            }
            report["steps"]["teacher_distill"] = {
                "status": "dry_run_skipped",
                "skip_teacher": True,
            }
        else:
            use_offline = bool(skip_teacher or dry_run)
            try:
                from backend.self_improve.upload_harvester import (
                    harvest_archive_uploads,
                    harvest_self_labeled_ocr_crops,
                )

                print(f"[self-improve] Step 1: Harvesting archive uploads (max_jobs={max_jobs})...", flush=True)
                mine_res = harvest_archive_uploads(
                    staging_root=stage_dir,
                    golden_manifest_path=m_path,
                    max_jobs=max_jobs,
                )
                ocr_harvest_res = harvest_self_labeled_ocr_crops(
                    staging_root=stage_dir,
                    golden_manifest_path=m_path,
                )
                report["steps"]["mine_uploads"] = {
                    "status": "ok",
                    "harvest": mine_res,
                    "self_labeled_ocr_crops": ocr_harvest_res,
                }
            except Exception as exc:
                report["steps"]["mine_uploads"] = {"status": "error", "error": str(exc)}

            # Prepare shared TeacherDistiller (offline when skip_teacher; budget-capped when live)
            distiller = None
            try:
                from backend.self_improve.teacher_distiller import TeacherDistiller

                distiller = TeacherDistiller(
                    cache_dir=stage_dir / "teacher_cache",
                    max_calls_per_run=0 if use_offline else int(max_teacher_calls),
                    dry_run=use_offline,
                )
            except Exception as exc:
                report["steps"]["teacher_distill"] = {"status": "error", "error": str(exc)}

            # Step 1c: Autonomous zero-leakage hard-negative tile harvesting
            if not harvest_hard_negatives:
                report["steps"]["harvest_hard_negatives"] = {"status": "skipped_disabled"}
            else:
                try:
                    from backend.self_improve.upload_harvester import harvest_hard_negative_tiles

                    hn_teacher_cap = 0 if use_offline else min(10, max(0, int(max_teacher_calls) // 2))
                    print(
                        f"[self-improve] Step 1c: Harvesting hard-negative tiles "
                        f"(target_total={max_hard_negatives}, teacher_checks<={hn_teacher_cap})...",
                        flush=True,
                    )
                    hn_res = harvest_hard_negative_tiles(
                        staging_root=stage_dir,
                        golden_manifest_path=m_path,
                        distiller=None if use_offline else distiller,
                        target_total=int(max_hard_negatives),
                        max_teacher_verifications=hn_teacher_cap,
                    )
                    report["steps"]["harvest_hard_negatives"] = {
                        "status": "ok",
                        **{k: v for k, v in hn_res.items() if k != "tiles"},
                    }
                except Exception as exc:
                    report["steps"]["harvest_hard_negatives"] = {"status": "error", "error": str(exc)}

            # Step 2: Selective Teacher distillation + Strict Multi-Signal Consensus Gate
            if "teacher_distill" not in report["steps"]:
                try:
                    assert distiller is not None
                    mode_lbl = (
                        "offline_self_consensus"
                        if use_offline
                        else f"selective_teacher(max_calls={max_teacher_calls})"
                    )
                    print(f"[self-improve] Step 2: Consensus distillation ({mode_lbl})...", flush=True)
                    distill_res = distiller.distill_mined_tiles(staging_root=stage_dir)
                    report["steps"]["teacher_distill"] = {
                        "status": "ok",
                        "teacher_status": distiller.teacher_status,
                        "calls_used": distiller.calls_used,
                        "cache_hits": distiller.cache_hits,
                        "result": distill_res,
                    }
                except Exception as exc:
                    report["steps"]["teacher_distill"] = {"status": "error", "error": str(exc)}

    # Step 3: Optional Electronics OCR dataset build & MPS training (via unified training/cli.py)
    ocr_cand_path: Optional[Path] = Path(ocr_candidate).resolve() if ocr_candidate is not None else None
    if train_ocr and not eval_only:
        s3a = _run_training_step(
            "build_ocr_dataset",
            "training/cli.py",
            train_python=Path(sys.executable),
            extra_args=["build-dataset", "--model", "ocr"],
            dry_run=dry_run,
        )
        s3b = (
            _run_training_step(
                "train_electronics_ocr",
                "training/cli.py",
                train_python=t_py,
                extra_args=["train", "--model", "ocr"],
                dry_run=dry_run,
            )
            if s3a["ok"]
            else {"step": "train_electronics_ocr", "status": "skipped_prev_failed", "ok": False}
        )
        report["steps"]["train_ocr"] = {"build_dataset": s3a, "train": s3b}
        default_ocr_c = stage_dir / "candidates" / "electronics_ocr_candidate.onnx"
        if ocr_cand_path is None and default_ocr_c.is_file():
            ocr_cand_path = default_ocr_c.resolve()
    else:
        report["steps"]["train_ocr"] = {"status": "skipped"}

    # Step 4: Optional 26-class YOLO-pose dataset build & MPS training (via unified training/cli.py)
    yolo_cand_path: Optional[Path] = Path(yolo_candidate).resolve() if yolo_candidate is not None else None
    if train_yolo and not eval_only:
        s4a = _run_training_step(
            "build_pose_dataset",
            "training/cli.py",
            train_python=Path(sys.executable),
            extra_args=["build-dataset", "--model", "pose"],
            dry_run=dry_run,
        )
        s4b = (
            _run_training_step(
                "train_yolo_pose",
                "training/cli.py",
                train_python=t_py,
                extra_args=["train", "--model", "pose"],
                dry_run=dry_run,
            )
            if s4a["ok"]
            else {"step": "train_yolo_pose", "status": "skipped_prev_failed", "ok": False}
        )
        report["steps"]["train_yolo"] = {"build_dataset": s4a, "train": s4b}
        default_yolo_c = stage_dir / "candidates" / "yolov11n_pose_v8_iter1.onnx"
        if yolo_cand_path is None and default_yolo_c.is_file():
            yolo_cand_path = default_yolo_c.resolve()
    else:
        report["steps"]["train_yolo"] = {"status": "skipped"}

    # Auto-discover staged candidates if explicitly requested
    yolo_text_cand_path: Optional[Path] = (
        Path(yolo_text_candidate).resolve() if yolo_text_candidate is not None else None
    )
    if eval_staged_candidates:
        staged_ocr = stage_dir / "candidates" / "electronics_ocr_candidate.onnx"
        staged_yolo = stage_dir / "candidates" / "yolov11n_pose_v8_iter1.onnx"
        staged_yolo_text = stage_dir / "candidates" / "yolov11n_text_candidate.onnx"
        if ocr_cand_path is None and staged_ocr.is_file():
            ocr_cand_path = staged_ocr.resolve()
        if yolo_cand_path is None and staged_yolo.is_file():
            yolo_cand_path = staged_yolo.resolve()
        if yolo_text_cand_path is None and staged_yolo_text.is_file():
            yolo_text_cand_path = staged_yolo_text.resolve()

    # Step 5: Frozen Golden Eval on active baseline + gate-checked promotion for each candidate
    print(f"[self-improve] Step 5: Running Frozen Golden Eval on active baseline (max_tiles={max_tiles})...", flush=True)
    baseline_metrics = evaluate_pipeline_on_golden_set(
        manifest_path=m_path,
        max_tiles=max_tiles,
    )
    report["baseline_eval"] = _compact_eval(baseline_metrics)
    if not dry_run and max_tiles is None:
        record_baseline_eval(baseline_metrics, weights_dir=weights_dir)
    current_baseline = baseline_metrics

    # Evaluate & gate-check Electronics OCR candidate first (if supplied/built)
    if ocr_cand_path is not None and ocr_cand_path.is_file():
        print(f"[self-improve] Evaluating Electronics OCR candidate: {ocr_cand_path.name}", flush=True)
        ocr_crop_eval = evaluate_ocr_model_on_golden_crops(ocr_cand_path, manifest_path=m_path)
        ocr_pipe_eval = evaluate_pipeline_on_golden_set(
            ocr_weights=ocr_cand_path,
            manifest_path=m_path,
            max_tiles=max_tiles,
        )
        promo_res = evaluate_and_promote(
            "electronics_ocr",
            ocr_cand_path,
            eval_metrics=ocr_pipe_eval,
            baseline_metrics=current_baseline,
            metadata={"cycle_id": cycle_id, "crop_eval": ocr_crop_eval},
            weights_dir=weights_dir,
            manifest_path=m_path,
            max_tiles=max_tiles,
            dry_run=dry_run,
        )
        report["candidates"]["electronics_ocr"] = {
            "candidate_path": str(ocr_cand_path),
            "crop_eval": ocr_crop_eval,
            "pipeline_eval": _compact_eval(ocr_pipe_eval),
            "promotion_decision": promo_res,
        }
        if promo_res.get("promoted"):
            report["promotions"].append(
                {"model_kind": "electronics_ocr", "version": promo_res.get("version")}
            )
            current_baseline = ocr_pipe_eval
        elif not dry_run:
            report["rejections"].append(
                {"model_kind": "electronics_ocr", "failed_gates": promo_res.get("failed_gates", [])}
            )
    elif ocr_cand_path is not None:
        report["candidates"]["electronics_ocr"] = {
            "candidate_path": str(ocr_cand_path),
            "status": "not_found",
        }

    # Evaluate & gate-check 26-class YOLO-pose candidate (if supplied/built)
    if yolo_cand_path is not None and yolo_cand_path.is_file():
        print(f"[self-improve] Evaluating YOLO-pose candidate: {yolo_cand_path.name}", flush=True)
        yolo_pipe_eval = evaluate_pipeline_on_golden_set(
            yolo_weights=yolo_cand_path,
            manifest_path=m_path,
            max_tiles=max_tiles,
        )
        promo_res = evaluate_and_promote(
            "yolo_pose",
            yolo_cand_path,
            eval_metrics=yolo_pipe_eval,
            baseline_metrics=current_baseline,
            metadata={"cycle_id": cycle_id},
            weights_dir=weights_dir,
            manifest_path=m_path,
            max_tiles=max_tiles,
            dry_run=dry_run,
        )
        report["candidates"]["yolo_pose"] = {
            "candidate_path": str(yolo_cand_path),
            "pipeline_eval": _compact_eval(yolo_pipe_eval),
            "promotion_decision": promo_res,
        }
        if promo_res.get("promoted"):
            report["promotions"].append(
                {"model_kind": "yolo_pose", "version": promo_res.get("version")}
            )
            current_baseline = yolo_pipe_eval
        elif not dry_run:
            report["rejections"].append(
                {"model_kind": "yolo_pose", "failed_gates": promo_res.get("failed_gates", [])}
            )
    elif yolo_cand_path is not None:
        report["candidates"]["yolo_pose"] = {
            "candidate_path": str(yolo_cand_path),
            "status": "not_found",
        }

    # Evaluate & gate-check YOLO-Text detector candidate (if supplied/built)
    if yolo_text_cand_path is not None and yolo_text_cand_path.is_file():
        print(f"[self-improve] Evaluating YOLO-Text candidate: {yolo_text_cand_path.name}", flush=True)
        ytext_pipe_eval = evaluate_pipeline_on_golden_set(
            yolo_text_weights=yolo_text_cand_path,
            manifest_path=m_path,
            max_tiles=max_tiles,
        )
        promo_res = evaluate_and_promote(
            "yolo_text",
            yolo_text_cand_path,
            eval_metrics=ytext_pipe_eval,
            baseline_metrics=current_baseline,
            metadata={"cycle_id": cycle_id},
            weights_dir=weights_dir,
            manifest_path=m_path,
            max_tiles=max_tiles,
            dry_run=dry_run,
        )
        report["candidates"]["yolo_text"] = {
            "candidate_path": str(yolo_text_cand_path),
            "pipeline_eval": _compact_eval(ytext_pipe_eval),
            "promotion_decision": promo_res,
        }
        if promo_res.get("promoted"):
            report["promotions"].append(
                {"model_kind": "yolo_text", "version": promo_res.get("version")}
            )
            current_baseline = ytext_pipe_eval
        elif not dry_run:
            report["rejections"].append(
                {"model_kind": "yolo_text", "failed_gates": promo_res.get("failed_gates", [])}
            )
    elif yolo_text_cand_path is not None:
        report["candidates"]["yolo_text"] = {
            "candidate_path": str(yolo_text_cand_path),
            "status": "not_found",
        }

    report["registry_after"] = get_registry_status(weights_dir=weights_dir, initialize=False)
    report["status"] = "completed"
    report["completed_at"] = _utc_now_iso()
    report["elapsed_s"] = round(time.perf_counter() - t_cycle_start, 2)

    report_path = out_runs_dir / f"{cycle_id}.json"
    _atomic_write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def _print_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print(f"RetroSchem Autonomous Self-Improvement Cycle: {report['cycle_id']} ({report['status']}, {report['elapsed_s']}s)")
    print("=" * 88)
    base = report.get("baseline_eval") or {}
    if base:
        print(
            "Active Baseline Golden Eval: "
            f"Composite={base.get('composite_score', 0):.4f} | "
            f"CompF1={base.get('component_f1', 0):.4f} | "
            f"ConnF1={base.get('connection_f1', 0):.4f} | "
            f"RareF1={base.get('rare_class_f1', 0):.4f} | "
            f"RefDesEM={base.get('refdes_exact_match', 0):.4f} | "
            f"ValAcc={base.get('value_accuracy', 0):.4f} | "
            f"CapPlus={base.get('cap_plus_detected', 0)} (FalseJunc={base.get('false_junction_on_plus_rate', 0):.4f}) | "
            f"HN_FP={base.get('hard_negative_fps', 0)} | "
            f"AutoNumViol={base.get('auto_number_violations', 0)} | "
            f"Lat={base.get('mean_latency_ms', 0):.0f}ms"
        )
    for kind, cinfo in (report.get("candidates") or {}).items():
        dec = cinfo.get("promotion_decision") or {}
        pe = cinfo.get("pipeline_eval") or {}
        verdict = "PROMOTED" if dec.get("promoted") else ("WOULD_PROMOTE (dry-run)" if dec.get("would_promote") else f"REJECTED ({dec.get('failed_gates')})")
        print(
            f"Candidate [{kind:15s}]: {verdict} | "
            f"Composite={pe.get('composite_score', 0):.4f} | "
            f"CompF1={pe.get('component_f1', 0):.4f} | "
            f"ConnF1={pe.get('connection_f1', 0):.4f} | "
            f"RareF1={pe.get('rare_class_f1', 0):.4f} | "
            f"RefDesEM={pe.get('refdes_exact_match', 0):.4f} | "
            f"ValAcc={pe.get('value_accuracy', 0):.4f} | "
            f"HN_FP={pe.get('hard_negative_fps', 0)} | "
            f"AutoNumViol={pe.get('auto_number_violations', 0)} | "
            f"Lat={pe.get('mean_latency_ms', 0):.0f}ms"
        )
    print(f"Cycle report saved: {report.get('report_path')}")
    print("=" * 88)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RetroSchem Zero-HITL Autonomous Self-Improvement Loop")
    p.add_argument("--eval-only", action="store_true", help="Skip mining/teacher/training; run Frozen Golden Eval only.")
    p.add_argument("--dry-run", action="store_true", help="Evaluate & check promotion gates without mutating active weights or calling teacher APIs.")
    p.add_argument("--skip-teacher", action="store_true", help="Skip Gemini teacher API calls and run deterministic offline self-consensus.")
    p.add_argument("--train-ocr", action="store_true", help="Build OCR dataset and train candidate Electronics OCR ONNX on MPS via training/cli.py.")
    p.add_argument("--train-yolo", action="store_true", help="Build 26-class YOLO-pose dataset and train candidate YOLOv11n-pose ONNX on MPS via training/cli.py.")
    p.add_argument("--eval-staged-candidates", action="store_true", help="Auto-discover staged candidate ONNX files in training/self_improve_staging/candidates/.")
    p.add_argument("--skip-hard-negatives", action="store_true", help="Skip Step 1c autonomous hard-negative tile harvesting.")
    p.add_argument("--max-hard-negatives", type=int, default=48, help="Target total hard-negative tiles to harvest in Step 1c.")
    p.add_argument("--max-tiles", type=int, default=None, help="Limit number of Frozen Golden Eval tiles (for fast smoke checks).")
    p.add_argument("--max-jobs", type=int, default=10, help="Max Storefront archive jobs to harvest per cycle.")
    p.add_argument("--max-teacher-calls", type=int, default=12, help="Max Gemini teacher API calls per cycle.")
    p.add_argument("--yolo-candidate", type=Path, default=None, help="Explicit candidate YOLO-pose ONNX weights path.")
    p.add_argument("--ocr-candidate", type=Path, default=None, help="Explicit candidate Electronics OCR ONNX weights path.")
    p.add_argument("--yolo-text-candidate", type=Path, default=None, help="Explicit candidate YOLO-Text detector ONNX weights path.")
    p.add_argument("--staging-root", type=Path, default=None, help="Override self-improvement staging directory.")
    p.add_argument("--runs-dir", type=Path, default=None, help="Override cycle report output directory.")
    p.add_argument("--manifest", type=Path, default=None, help="Override Frozen Golden Eval manifest path.")
    p.add_argument("--train-python", type=Path, default=None, help="Python executable for training scripts (defaults to .venv-train/bin/python).")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_self_improve_cycle(
        eval_only=args.eval_only,
        dry_run=args.dry_run,
        skip_teacher=args.skip_teacher,
        train_ocr=args.train_ocr,
        train_yolo=args.train_yolo,
        eval_staged_candidates=args.eval_staged_candidates,
        harvest_hard_negatives=not args.skip_hard_negatives,
        max_hard_negatives=args.max_hard_negatives,
        max_tiles=args.max_tiles,
        max_jobs=args.max_jobs,
        max_teacher_calls=args.max_teacher_calls,
        yolo_candidate=args.yolo_candidate,
        ocr_candidate=args.ocr_candidate,
        yolo_text_candidate=args.yolo_text_candidate,
        staging_root=args.staging_root,
        runs_dir=args.runs_dir,
        manifest_path=args.manifest,
        train_python=args.train_python,
    )
    _print_summary(report)
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
