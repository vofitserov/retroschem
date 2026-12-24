"""
Versioned Model Registry with Gate-Checked Auto-Promotion & Instant Atomic Rollback.

Manages active ONNX weights under `backend/vision_model/weights/`, versioned snapshots
under `backend/vision_model/weights/versions/`, and state/audit metadata in
`backend/vision_model/weights/registry.json`.

Design invariants:
- Pure-stdlib at module import time (zero eager CV/ML/ONNX imports) so status API
  calls stay <5ms and never affect server cold-start latency.
- Original baseline `yolov11n_pose_circuit.onnx` is snapshotted once on first
  initialization as `v5_baseline` and NEVER deleted.
- Active weight replacement & `registry.json` writes are strictly atomic
  (`tmp` in same directory + `fsync` + `os.replace`) with immediate ONNX Runtime
  session cache clearing on promotion or rollback.
- Any failing promotion gate keeps active weights 100% untouched.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from .utils import sha256_file as _sha256_file

ModelKind = Literal["yolo_pose", "electronics_ocr", "yolo_text", "wire_field"]

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_DIR: Path = _REPO_ROOT / "backend" / "vision_model" / "weights"

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "yolo_pose": {
        "active_filename": "yolov11n_pose_circuit.onnx",
        "baseline_version": "v5_baseline",
        "has_sidecar_json": False,
        "target_metric": "rare_class_f1",
    },
    "electronics_ocr": {
        "active_filename": "electronics_ocr.onnx",
        "baseline_version": "v0_disabled",
        "has_sidecar_json": True,
        "target_metric": "refdes_exact_match",
    },
    "yolo_text": {
        "active_filename": "yolov11n_text_circuit.onnx",
        "baseline_version": "v1_baseline",
        "has_sidecar_json": False,
        "target_metric": "refdes_exact_match",
    },
    "wire_field": {
        "active_filename": "wire_field.onnx",
        "baseline_version": "v0_disabled",
        "has_sidecar_json": False,
        "target_metric": "connection_f1",
    },
}

DEFAULT_PROMOTION_GATES: Dict[str, Any] = {
    "min_connection_f1": 0.945,
    "max_connection_f1_drop": 0.005,
    "max_component_f1_drop": 0.005,
    "max_refdes_drop": 0.005,
    "max_false_junction_on_plus_rate": 0.02,
    "max_hard_neg_fp_increase": 2,
    "max_latency_ratio": 1.25,
    "max_auto_number_violations": 0,
}


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    raw = json.dumps(payload, indent=2) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, dst)


def _sidecar_json_for(onnx_path: Path) -> Path:
    return onnx_path.with_suffix(".json")


def _clear_runtime_cache(model_kind: str) -> None:
    """Clear ONNX runtime session caches safely without eagerly importing heavy libs if unused."""
    if model_kind == "yolo_pose":
        mod = sys.modules.get("backend.vision_model.detector")
        if mod is not None:
            if hasattr(mod, "clear_session_cache"):
                mod.clear_session_cache()
            if hasattr(mod, "_DEFAULT_DETECTOR"):
                mod._DEFAULT_DETECTOR = None
    elif model_kind == "electronics_ocr":
        mod = sys.modules.get("backend.ocr.electronics_ocr")
        if mod is not None and hasattr(mod, "clear_electronics_ocr_cache"):
            mod.clear_electronics_ocr_cache()
    elif model_kind == "yolo_text":
        mod = sys.modules.get("backend.ocr.schematic_ocr_engine")
        if mod is not None and hasattr(mod, "clear_yolo_text_cache"):
            mod.clear_yolo_text_cache()
        eng_mod = sys.modules.get("backend.ocr.engine")
        if eng_mod is not None and hasattr(eng_mod, "_OCR_ENGINE"):
            eng_mod._OCR_ENGINE = None
    elif model_kind == "wire_field":
        for mod_name in ("backend.vision_model.wire_field_infer", "backend.vision_model.wire_field"):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "reset_wire_field_cache"):
                mod.reset_wire_field_cache()


def _validate_model_kind(model_kind: str) -> str:
    if model_kind not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_kind {model_kind!r}; expected one of {sorted(MODEL_SPECS)}")
    return model_kind


def _compact_metrics(metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Keep summary golden eval metrics compact for registry.json (dropping bulky per-tile logs)."""
    if not isinstance(metrics, dict):
        return None
    skip_keys = {"per_tile"}
    return {k: v for k, v in metrics.items() if k not in skip_keys}


def _registry_paths(weights_dir: Optional[Path] = None) -> Dict[str, Path]:
    wdir = Path(weights_dir).resolve() if weights_dir is not None else DEFAULT_WEIGHTS_DIR
    return {
        "weights_dir": wdir,
        "versions_dir": wdir / "versions",
        "registry_path": wdir / "registry.json",
    }


def _build_initial_registry(weights_dir: Path, *, persist_snapshots: bool = True) -> Dict[str, Any]:
    """Create initial registry state, snapshotting existing baseline ONNX weights cleanly."""
    versions_dir = weights_dir / "versions"
    if persist_snapshots:
        versions_dir.mkdir(parents=True, exist_ok=True)

    now = _utc_now_iso()
    models: Dict[str, Any] = {}

    for kind, spec in MODEL_SPECS.items():
        active_file = weights_dir / spec["active_filename"]
        base_ver = spec["baseline_version"]
        versions: Dict[str, Any] = {}

        if active_file.is_file():
            ver_name = base_ver if kind in ("yolo_pose", "yolo_text") else "v1_initial"
            snap_name = f"{kind}_{ver_name}.onnx"
            snap_path = versions_dir / snap_name
            if persist_snapshots and not snap_path.is_file():
                _atomic_copy_file(active_file, snap_path)
            sidecar_src = _sidecar_json_for(active_file)
            sidecar_snap_rel = None
            if spec["has_sidecar_json"] and sidecar_src.is_file():
                sidecar_snap = versions_dir / f"{kind}_{ver_name}.json"
                if persist_snapshots and not sidecar_snap.is_file():
                    _atomic_copy_file(sidecar_src, sidecar_snap)
                sidecar_snap_rel = f"versions/{sidecar_snap.name}"

            versions[ver_name] = {
                "version": ver_name,
                "status": "active",
                "created_at": now,
                "snapshot_relpath": f"versions/{snap_name}",
                "sidecar_relpath": sidecar_snap_rel,
                "sha256": _sha256_file(active_file),
                "size_bytes": active_file.stat().st_size,
                "eval_metrics": None,
                "metadata": {"source": "baseline_snapshot"},
            }
            active_ver = ver_name
        else:
            # Model not yet active on disk (e.g. electronics_ocr prior to first promotion)
            versions[base_ver] = {
                "version": base_ver,
                "status": "active",
                "created_at": now,
                "snapshot_relpath": None,
                "sidecar_relpath": None,
                "sha256": None,
                "size_bytes": 0,
                "eval_metrics": None,
                "metadata": {"source": "initial_disabled_baseline"},
            }
            active_ver = base_ver

        models[kind] = {
            "active_filename": spec["active_filename"],
            "active_version": active_ver,
            "baseline_version": active_ver,
            "versions": versions,
            "active_trail": [active_ver],
        }

    return {
        "schema_version": 1,
        "initialized_at": now,
        "updated_at": now,
        "promotion_gates": dict(DEFAULT_PROMOTION_GATES),
        "models": models,
        "history": [],
    }


def ensure_registry(*, weights_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load `registry.json`, initializing and snapshotting baseline weights on first use."""
    paths = _registry_paths(weights_dir)
    reg_p = paths["registry_path"]
    if reg_p.is_file():
        data = json.loads(reg_p.read_text(encoding="utf-8"))
        changed = False
        # Ensure all model kinds exist even if registry came from an older schema
        for kind, spec in MODEL_SPECS.items():
            if kind not in data.setdefault("models", {}):
                init = _build_initial_registry(paths["weights_dir"], persist_snapshots=True)
                data["models"][kind] = init["models"][kind]
                changed = True
        # Ensure baseline snapshots exist on disk for baseline-snapshotted models if active file exists
        for snap_kind in ("yolo_pose", "yolo_text"):
            km = data["models"].get(snap_kind, {})
            bver = km.get("baseline_version", MODEL_SPECS[snap_kind]["baseline_version"])
            bentry = (km.get("versions") or {}).get(bver)
            active_kf = paths["weights_dir"] / MODEL_SPECS[snap_kind]["active_filename"]
            if bentry and bentry.get("snapshot_relpath"):
                snap_p = paths["weights_dir"] / bentry["snapshot_relpath"]
                if not snap_p.is_file() and active_kf.is_file():
                    _atomic_copy_file(active_kf, snap_p)
        if changed:
            data["updated_at"] = _utc_now_iso()
            _atomic_write_json(reg_p, data)
        return data

    data = _build_initial_registry(paths["weights_dir"], persist_snapshots=True)
    _atomic_write_json(reg_p, data)
    return data


def record_baseline_eval(
    eval_metrics: Dict[str, Any],
    *,
    weights_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist full-set golden eval metrics onto the currently active versions in `registry.json`."""
    paths = _registry_paths(weights_dir)
    reg = ensure_registry(weights_dir=paths["weights_dir"])
    compact = _compact_metrics(eval_metrics)
    now = _utc_now_iso()
    for kind in MODEL_SPECS:
        m = reg["models"].get(kind)
        if not m:
            continue
        av = m.get("active_version")
        if av and av in m.get("versions", {}):
            m["versions"][av]["eval_metrics"] = compact
    reg["updated_at"] = now
    _atomic_write_json(paths["registry_path"], reg)
    return reg


def get_registry_status(
    *,
    weights_dir: Optional[Path] = None,
    initialize: bool = False,
) -> Dict[str, Any]:
    """
    Return registry status, active versions, available snapshots, and audit history.
    When `initialize=False` (default for read-only GET endpoints) and `registry.json`
    does not yet exist, returns a pure read-only snapshot without writing to disk.
    """
    paths = _registry_paths(weights_dir)
    if initialize:
        reg = ensure_registry(weights_dir=paths["weights_dir"])
        initialized_on_disk = True
    elif paths["registry_path"].is_file():
        reg = json.loads(paths["registry_path"].read_text(encoding="utf-8"))
        initialized_on_disk = True
    else:
        reg = _build_initial_registry(paths["weights_dir"], persist_snapshots=False)
        initialized_on_disk = False

    active_models: Dict[str, Any] = {}
    for kind, spec in MODEL_SPECS.items():
        m = (reg.get("models") or {}).get(kind, {})
        active_file = paths["weights_dir"] / spec["active_filename"]
        active_ver = m.get("active_version")
        ver_info = (m.get("versions") or {}).get(active_ver or "", {})
        active_models[kind] = {
            "active_version": active_ver,
            "baseline_version": m.get("baseline_version"),
            "active_file": str(active_file),
            "active_file_exists": active_file.is_file(),
            "active_file_size_bytes": active_file.stat().st_size if active_file.is_file() else 0,
            "sha256": ver_info.get("sha256"),
            "eval_metrics": ver_info.get("eval_metrics"),
            "available_versions": sorted((m.get("versions") or {}).keys()),
        }

    return {
        "initialized_on_disk": initialized_on_disk,
        "registry_path": str(paths["registry_path"]),
        "weights_dir": str(paths["weights_dir"]),
        "updated_at": reg.get("updated_at"),
        "promotion_gates": reg.get("promotion_gates", dict(DEFAULT_PROMOTION_GATES)),
        "active_models": active_models,
        "models": reg.get("models", {}),
        "history": list(reg.get("history", []))[-25:],
    }


def _check_non_regression_gates(
    candidate_metrics: Dict[str, Any],
    base: Dict[str, Any],
    g: Dict[str, Any],
    record: Callable[[str, bool, Dict[str, Any]], None],
) -> None:
    """Enforce Connection F1 floor plus Connection/Component/RefDes non-regression ceilings."""
    if "connection_f1" in candidate_metrics and candidate_metrics["connection_f1"] is not None:
        cand_cf1 = float(candidate_metrics["connection_f1"])
        min_cf1 = float(g["min_connection_f1"])
        record(
            "min_connection_f1",
            cand_cf1 >= min_cf1 - 1e-9,
            {"candidate": cand_cf1, "threshold": min_cf1},
        )
        if "connection_f1" in base and base["connection_f1"] is not None:
            base_cf1 = float(base["connection_f1"])
            drop = base_cf1 - cand_cf1
            max_drop = float(g["max_connection_f1_drop"])
            record(
                "max_connection_f1_drop",
                drop <= max_drop + 1e-9,
                {"candidate": cand_cf1, "baseline": base_cf1, "drop": round(drop, 4), "max_drop": max_drop},
            )

    if "component_f1" in candidate_metrics and "component_f1" in base:
        cand_ef1 = float(candidate_metrics["component_f1"])
        base_ef1 = float(base["component_f1"])
        drop = base_ef1 - cand_ef1
        max_drop = float(g["max_component_f1_drop"])
        record(
            "max_component_f1_drop",
            drop <= max_drop + 1e-9,
            {"candidate": cand_ef1, "baseline": base_ef1, "drop": round(drop, 4), "max_drop": max_drop},
        )

    if "refdes_exact_match" in candidate_metrics and "refdes_exact_match" in base:
        cand_rd = float(candidate_metrics["refdes_exact_match"])
        base_rd = float(base["refdes_exact_match"])
        drop = base_rd - cand_rd
        max_drop = float(g["max_refdes_drop"])
        record(
            "max_refdes_drop",
            drop <= max_drop + 1e-9,
            {"candidate": cand_rd, "baseline": base_rd, "drop": round(drop, 4), "max_drop": max_drop},
        )


def _check_safety_and_latency_gates(
    candidate_metrics: Dict[str, Any],
    base: Dict[str, Any],
    g: Dict[str, Any],
    record: Callable[[str, bool, Dict[str, Any]], None],
) -> None:
    """Enforce cap-plus false junction, hard-negative FP, latency ratio, and auto-number invariants."""
    cand_plus_rate = float(candidate_metrics.get("false_junction_on_plus_rate", 0.0))
    max_plus_rate = float(g["max_false_junction_on_plus_rate"])
    record(
        "max_false_junction_on_plus_rate",
        cand_plus_rate <= max_plus_rate + 1e-9,
        {"candidate": cand_plus_rate, "threshold": max_plus_rate},
    )

    cand_hn = int(candidate_metrics.get("hard_negative_fps", 0))
    base_hn = int(base.get("hard_negative_fps", cand_hn if not base else 0))
    hn_inc = cand_hn - base_hn
    max_hn_inc = int(g["max_hard_neg_fp_increase"])
    record(
        "max_hard_neg_fp_increase",
        hn_inc <= max_hn_inc,
        {"candidate": cand_hn, "baseline": base_hn, "increase": hn_inc, "max_increase": max_hn_inc},
    )

    cand_lat = float(candidate_metrics.get("mean_latency_ms", 0.0))
    base_lat = float(base.get("mean_latency_ms", 0.0))
    if cand_lat > 0 and base_lat > 0:
        ratio = cand_lat / base_lat
        max_ratio = float(g["max_latency_ratio"])
        record(
            "max_latency_ratio",
            ratio <= max_ratio + 1e-9,
            {"candidate_ms": cand_lat, "baseline_ms": base_lat, "ratio": round(ratio, 3), "max_ratio": max_ratio},
        )

    cand_auto = int(candidate_metrics.get("auto_number_violations", 0))
    max_auto = int(g.get("max_auto_number_violations", 0))
    record(
        "zero_auto_number_violations",
        cand_auto <= max_auto,
        {"candidate": cand_auto, "max_allowed": max_auto},
    )


def _check_improvement_gate(
    model_kind: str,
    candidate_metrics: Dict[str, Any],
    base: Dict[str, Any],
    failed_so_far: List[str],
    record: Callable[[str, bool, Dict[str, Any]], None],
) -> None:
    """Enforce composite non-inferiority OR strict target-metric improvement with zero regressions."""
    if "composite_score" not in candidate_metrics or "composite_score" not in base:
        return
    cand_comp = float(candidate_metrics["composite_score"])
    base_comp = float(base["composite_score"])
    target_key = MODEL_SPECS[model_kind]["target_metric"]
    cand_target = float(candidate_metrics.get(target_key, 0.0))
    base_target = float(base.get(target_key, 0.0))

    composite_ok = cand_comp >= base_comp - 1e-9
    target_strictly_improved = (cand_target > base_target + 1e-4) and (len(failed_so_far) == 0)
    if not target_strictly_improved and model_kind in ("electronics_ocr", "yolo_text") and len(failed_so_far) == 0:
        cand_val = float(candidate_metrics.get("value_accuracy", 0.0))
        base_val = float(base.get("value_accuracy", 0.0))
        if cand_val > base_val + 1e-4 and cand_target >= base_target - 1e-9:
            target_strictly_improved = True

    record(
        "composite_or_target_improvement",
        composite_ok or target_strictly_improved,
        {
            "candidate_composite": cand_comp,
            "baseline_composite": base_comp,
            "target_metric": target_key,
            "candidate_target": cand_target,
            "baseline_target": base_target,
            "composite_ok": composite_ok,
            "target_strictly_improved": target_strictly_improved,
        },
    )


def check_promotion_gates(
    model_kind: str,
    candidate_metrics: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Any]] = None,
    *,
    gates: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate all strict safety, non-regression, and improvement gates comparing
    `candidate_metrics` against `baseline_metrics`.
    """
    _validate_model_kind(model_kind)
    g = dict(DEFAULT_PROMOTION_GATES)
    if gates:
        g.update(gates)

    base = baseline_metrics or {}
    checks: Dict[str, Dict[str, Any]] = {}
    failed: List[str] = []

    def _record(name: str, ok: bool, detail: Dict[str, Any]) -> None:
        checks[name] = {"passed": bool(ok), **detail}
        if not ok:
            failed.append(name)

    _check_non_regression_gates(candidate_metrics, base, g, _record)
    _check_safety_and_latency_gates(candidate_metrics, base, g, _record)
    _check_improvement_gate(model_kind, candidate_metrics, base, failed, _record)

    return {
        "passed": len(failed) == 0,
        "failed_gates": failed,
        "checks": checks,
        "gates_used": g,
    }


def _next_version_id(model_kind: str, existing_versions: Dict[str, Any], requested: Optional[str] = None) -> str:
    if requested:
        clean = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in str(requested).strip())
        if clean and clean not in existing_versions:
            return clean
    if model_kind == "yolo_pose":
        prefix = "v8"
    elif model_kind == "yolo_text":
        prefix = "v2"
    else:
        prefix = "v1"
    # Count non-baseline promoted versions for clean readable numbering
    n = len(existing_versions)
    stamp = _utc_stamp()
    ver = f"{prefix}_{n:02d}_{stamp}"
    suffix = 1
    while ver in existing_versions:
        ver = f"{prefix}_{n:02d}_{stamp}_{suffix}"
        suffix += 1
    return ver


def _evaluate_model_weights(
    model_kind: str,
    weights_path: Optional[Path],
    *,
    manifest_path: Optional[Path],
    max_tiles: Optional[int],
) -> Dict[str, Any]:
    """Run Frozen Golden Eval mounting `weights_path` for the requested `model_kind`."""
    from training.pipeline.golden_eval import evaluate_pipeline_on_golden_set

    resolved = weights_path if (weights_path is not None and weights_path.is_file()) else None
    if model_kind == "yolo_pose":
        return evaluate_pipeline_on_golden_set(
            yolo_weights=resolved,
            manifest_path=manifest_path,
            max_tiles=max_tiles,
        )
    if model_kind == "yolo_text":
        return evaluate_pipeline_on_golden_set(
            yolo_text_weights=resolved,
            manifest_path=manifest_path,
            max_tiles=max_tiles,
        )
    if model_kind == "wire_field":
        prev_wf = os.environ.get("RETROSCHEM_WIRE_FIELD_WEIGHTS")
        try:
            os.environ["RETROSCHEM_WIRE_FIELD_WEIGHTS"] = str(resolved) if resolved is not None else ""
            _clear_runtime_cache("wire_field")
            return evaluate_pipeline_on_golden_set(
                manifest_path=manifest_path,
                max_tiles=max_tiles,
            )
        finally:
            if prev_wf is None:
                os.environ.pop("RETROSCHEM_WIRE_FIELD_WEIGHTS", None)
            else:
                os.environ["RETROSCHEM_WIRE_FIELD_WEIGHTS"] = prev_wf
            _clear_runtime_cache("wire_field")
    return evaluate_pipeline_on_golden_set(
        ocr_weights=resolved,
        manifest_path=manifest_path,
        max_tiles=max_tiles,
    )


def _resolve_promotion_metrics(
    model_kind: str,
    cand_p: Path,
    *,
    eval_metrics: Optional[Dict[str, Any]],
    baseline_metrics: Optional[Dict[str, Any]],
    paths: Dict[str, Path],
    reg: Dict[str, Any],
    spec: Dict[str, Any],
    active_ver_entry: Dict[str, Any],
    manifest_path: Optional[Path],
    max_tiles: Optional[int],
    dry_run: bool,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Lazily compute missing baseline and/or candidate Golden Eval metrics."""
    if baseline_metrics is None:
        stored_base = active_ver_entry.get("eval_metrics")
        if eval_metrics is not None and isinstance(stored_base, dict):
            baseline_metrics = stored_base
        else:
            active_file = paths["weights_dir"] / spec["active_filename"]
            baseline_metrics = _evaluate_model_weights(
                model_kind,
                active_file,
                manifest_path=manifest_path,
                max_tiles=max_tiles,
            )
            if not dry_run:
                active_ver_entry["eval_metrics"] = _compact_metrics(baseline_metrics)
                reg["updated_at"] = _utc_now_iso()
                _atomic_write_json(paths["registry_path"], reg)

    if eval_metrics is None:
        eval_metrics = _evaluate_model_weights(
            model_kind,
            cand_p,
            manifest_path=manifest_path,
            max_tiles=max_tiles,
        )
    return eval_metrics, baseline_metrics


def _record_rejected_promotion(
    *,
    model_kind: str,
    cand_p: Path,
    cand_sha: str,
    new_ver: str,
    active_ver: str,
    gate_result: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
    now: str,
    reg: Dict[str, Any],
    registry_path: Path,
) -> Dict[str, Any]:
    """Append a rejected evaluation audit entry without modifying active weights."""
    compact_cand = _compact_metrics(eval_metrics)
    compact_base = _compact_metrics(baseline_metrics)
    reg.setdefault("history", []).append(
        {
            "timestamp": now,
            "action": "evaluate",
            "status": "rejected",
            "model_kind": model_kind,
            "candidate_version": new_ver,
            "active_version": active_ver,
            "candidate_path": str(cand_p),
            "candidate_sha256": cand_sha,
            "failed_gates": gate_result["failed_gates"],
            "gate_checks": gate_result["checks"],
            "candidate_metrics": compact_cand,
            "baseline_metrics": compact_base,
            "metadata": dict(metadata or {}),
        }
    )
    reg["updated_at"] = now
    _atomic_write_json(registry_path, reg)
    return {
        "promoted": False,
        "dry_run": False,
        "model_kind": model_kind,
        "candidate_version": new_ver,
        "active_version": active_ver,
        "failed_gates": gate_result["failed_gates"],
        "gate_checks": gate_result["checks"],
        "candidate_metrics": compact_cand,
        "baseline_metrics": compact_base,
    }


def _swap_active_weight_files(
    cand_p: Path,
    new_ver: str,
    model_kind: str,
    spec: Dict[str, Any],
    paths: Dict[str, Path],
) -> tuple[str, Path, Path, Optional[str]]:
    """Snapshot candidate + optional sidecar, atomically swap active files, and clear runtime cache."""
    snap_name = f"{model_kind}_{new_ver}.onnx"
    snap_path = paths["versions_dir"] / snap_name
    _atomic_copy_file(cand_p, snap_path)
    active_path = paths["weights_dir"] / spec["active_filename"]
    _atomic_copy_file(snap_path, active_path)

    sidecar_snap_rel = None
    if spec["has_sidecar_json"]:
        cand_sidecar = _sidecar_json_for(cand_p)
        if cand_sidecar.is_file():
            sidecar_snap = paths["versions_dir"] / f"{model_kind}_{new_ver}.json"
            _atomic_copy_file(cand_sidecar, sidecar_snap)
            _atomic_copy_file(sidecar_snap, _sidecar_json_for(active_path))
            sidecar_snap_rel = f"versions/{sidecar_snap.name}"
    _clear_runtime_cache(model_kind)
    return snap_name, snap_path, active_path, sidecar_snap_rel


def _apply_promoted_weights(
    *,
    model_kind: str,
    cand_p: Path,
    cand_sha: str,
    cand_size: int,
    new_ver: str,
    active_ver: str,
    spec: Dict[str, Any],
    paths: Dict[str, Path],
    model_entry: Dict[str, Any],
    gate_result: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
    now: str,
    reg: Dict[str, Any],
) -> Dict[str, Any]:
    """Snapshot candidate, atomically swap active weights + sidecar, clear caches, and persist registry."""
    snap_name, snap_path, active_path, sidecar_snap_rel = _swap_active_weight_files(
        cand_p, new_ver, model_kind, spec, paths
    )
    compact_cand = _compact_metrics(eval_metrics)
    compact_base = _compact_metrics(baseline_metrics)
    if active_ver and active_ver in model_entry["versions"]:
        model_entry["versions"][active_ver]["status"] = "archived"
        if baseline_metrics is not None and not model_entry["versions"][active_ver].get("eval_metrics"):
            model_entry["versions"][active_ver]["eval_metrics"] = compact_base

    model_entry["versions"][new_ver] = {
        "version": new_ver, "status": "active", "created_at": now,
        "snapshot_relpath": f"versions/{snap_name}", "sidecar_relpath": sidecar_snap_rel,
        "sha256": cand_sha, "size_bytes": cand_size,
        "eval_metrics": compact_cand, "metadata": dict(metadata or {}),
    }
    model_entry["active_version"] = new_ver
    model_entry.setdefault("active_trail", []).append(new_ver)
    reg.setdefault("history", []).append({
        "timestamp": now, "action": "promote", "status": "promoted",
        "model_kind": model_kind, "version": new_ver, "previous_version": active_ver,
        "candidate_path": str(cand_p), "snapshot_relpath": f"versions/{snap_name}",
        "sha256": cand_sha, "failed_gates": [], "gate_checks": gate_result["checks"],
        "candidate_metrics": compact_cand, "baseline_metrics": compact_base,
        "metadata": dict(metadata or {}),
    })
    reg["updated_at"] = now
    _atomic_write_json(paths["registry_path"], reg)
    return {
        "promoted": True, "dry_run": False, "model_kind": model_kind,
        "version": new_ver, "previous_version": active_ver,
        "active_path": str(active_path), "snapshot_path": str(snap_path),
        "sha256": cand_sha, "failed_gates": [], "gate_checks": gate_result["checks"],
        "candidate_metrics": compact_cand, "baseline_metrics": compact_base,
    }


def evaluate_and_promote(
    model_kind: ModelKind,
    candidate_path: Path,
    *,
    eval_metrics: Optional[Dict[str, Any]] = None,
    baseline_metrics: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    gates: Optional[Dict[str, Any]] = None,
    weights_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    max_tiles: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a candidate ONNX model against the active baseline using the Frozen Golden
    Eval Set and strict promotion gates, atomically promoting only when all gates pass.
    """
    _validate_model_kind(model_kind)
    cand_p = Path(candidate_path).resolve()
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate ONNX weights not found: {cand_p}")

    paths = _registry_paths(weights_dir)
    reg = ensure_registry(weights_dir=paths["weights_dir"])
    spec = MODEL_SPECS[model_kind]
    model_entry = reg["models"][model_kind]
    active_ver = model_entry["active_version"]
    active_ver_entry = model_entry["versions"].get(active_ver, {})

    if eval_metrics is None or baseline_metrics is None:
        eval_metrics, baseline_metrics = _resolve_promotion_metrics(
            model_kind, cand_p, eval_metrics=eval_metrics, baseline_metrics=baseline_metrics,
            paths=paths, reg=reg, spec=spec, active_ver_entry=active_ver_entry,
            manifest_path=manifest_path, max_tiles=max_tiles, dry_run=dry_run,
        )

    gate_result = check_promotion_gates(
        model_kind, eval_metrics, baseline_metrics, gates=gates or reg.get("promotion_gates"),
    )
    now = _utc_now_iso()
    cand_sha = _sha256_file(cand_p)
    cand_size = cand_p.stat().st_size
    req_ver = (metadata or {}).get("version") if isinstance(metadata, dict) else None
    new_ver = _next_version_id(model_kind, model_entry["versions"], requested=req_ver)

    if dry_run:
        return {
            "promoted": False, "would_promote": gate_result["passed"], "dry_run": True,
            "model_kind": model_kind, "candidate_version": new_ver, "active_version": active_ver,
            "failed_gates": gate_result["failed_gates"], "gate_checks": gate_result["checks"],
            "candidate_metrics": _compact_metrics(eval_metrics),
            "baseline_metrics": _compact_metrics(baseline_metrics),
        }
    if not gate_result["passed"]:
        return _record_rejected_promotion(
            model_kind=model_kind, cand_p=cand_p, cand_sha=cand_sha, new_ver=new_ver,
            active_ver=active_ver, gate_result=gate_result, eval_metrics=eval_metrics,
            baseline_metrics=baseline_metrics, metadata=metadata, now=now, reg=reg,
            registry_path=paths["registry_path"],
        )
    return _apply_promoted_weights(
        model_kind=model_kind, cand_p=cand_p, cand_sha=cand_sha, cand_size=cand_size,
        new_ver=new_ver, active_ver=active_ver, spec=spec, paths=paths, model_entry=model_entry,
        gate_result=gate_result, eval_metrics=eval_metrics, baseline_metrics=baseline_metrics,
        metadata=metadata, now=now, reg=reg,
    )


def rollback_model(
    model_kind: str,
    target_version: Optional[str] = None,
    *,
    weights_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Atomically roll back `yolo_pose`, `electronics_ocr`, or `yolo_text` to `target_version`
    (or the most recent previous version if `target_version` is None) and clear
    ONNX Runtime caches immediately.
    """
    _validate_model_kind(model_kind)
    paths = _registry_paths(weights_dir)
    reg = ensure_registry(weights_dir=paths["weights_dir"])
    spec = MODEL_SPECS[model_kind]
    model_entry = reg["models"][model_kind]
    versions = model_entry.get("versions", {})
    current_ver = model_entry.get("active_version")

    if target_version is None:
        # Walk active_trail backwards for the most recent distinct version
        trail = list(model_entry.get("active_trail") or [])
        chosen: Optional[str] = None
        for v in reversed(trail):
            if v != current_ver and v in versions:
                chosen = v
                break
        if chosen is None:
            # Fallback to baseline version if distinct
            bver = model_entry.get("baseline_version")
            if bver and bver != current_ver and bver in versions:
                chosen = bver
        if chosen is None:
            raise ValueError(
                f"No previous version available to roll back '{model_kind}' from active version '{current_ver}'"
            )
        target_version = chosen
    else:
        if target_version not in versions:
            raise KeyError(
                f"Unknown version '{target_version}' for '{model_kind}'; available: {sorted(versions.keys())}"
            )

    target_entry = versions[target_version]
    active_path = paths["weights_dir"] / spec["active_filename"]
    snap_rel = target_entry.get("snapshot_relpath")
    sidecar_rel = target_entry.get("sidecar_relpath")
    restored_snap_path: Optional[str] = None

    if snap_rel:
        snap_path = paths["weights_dir"] / snap_rel
        if not snap_path.is_file():
            raise FileNotFoundError(
                f"Snapshot file missing for '{model_kind}' version '{target_version}': {snap_path}"
            )
        _atomic_copy_file(snap_path, active_path)
        restored_snap_path = str(snap_path)

        if spec["has_sidecar_json"]:
            active_sidecar = _sidecar_json_for(active_path)
            if sidecar_rel:
                sidecar_snap = paths["weights_dir"] / sidecar_rel
                if sidecar_snap.is_file():
                    _atomic_copy_file(sidecar_snap, active_sidecar)
            elif active_sidecar.is_file():
                active_sidecar.unlink()
    else:
        # Rolling back an optional model (e.g. electronics_ocr) to v0_disabled
        if active_path.is_file():
            active_path.unlink()
        if spec["has_sidecar_json"]:
            active_sidecar = _sidecar_json_for(active_path)
            if active_sidecar.is_file():
                active_sidecar.unlink()

    _clear_runtime_cache(model_kind)

    now = _utc_now_iso()
    if current_ver and current_ver in versions and current_ver != target_version:
        versions[current_ver]["status"] = "rolled_back"
    target_entry["status"] = "active"
    model_entry["active_version"] = target_version
    model_entry.setdefault("active_trail", []).append(target_version)

    reg.setdefault("history", []).append(
        {
            "timestamp": now,
            "action": "rollback",
            "status": "rolled_back",
            "model_kind": model_kind,
            "previous_version": current_ver,
            "version": target_version,
            "snapshot_relpath": snap_rel,
            "sha256": target_entry.get("sha256"),
        }
    )
    reg["updated_at"] = now
    _atomic_write_json(paths["registry_path"], reg)

    return {
        "rolled_back": True,
        "model_kind": model_kind,
        "previous_version": current_ver,
        "active_version": target_version,
        "active_path": str(active_path),
        "active_file_exists": active_path.is_file(),
        "snapshot_path": restored_snap_path,
        "sha256": target_entry.get("sha256"),
    }
