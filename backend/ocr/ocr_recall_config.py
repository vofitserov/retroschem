"""Centralized tunable OCR recall and text-removal configuration (`OCRRecallConfig`).

Stage: Stage 2 (Offline OCR & Text Removal — Recall, Residual Proposal & Text-Erasure Config).

Runtime resolution order:
  1. Explicit `config` kwarg passed to `extract_ocr_tokens`.
  2. Active override set via `ocr_recall_config_override(cfg)` (used during sweeps/tests).
  3. Tuned JSON file at `OCR_RECALL_CONFIG` env path or `backend/ocr/ocr_recall_tuned.json`.
  4. Built-in legacy baseline defaults (`OCRRecallConfig()`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, Iterator, Optional, Union
import logging

_log = logging.getLogger(__name__)

TUNED_CONFIG_PATH: Path = (
    Path(__file__).resolve().parent / "ocr_recall_tuned.json"
)


@dataclass
class OCRRecallConfig:
    """Dataclass holding all tunable OCR recall and wire-safe text-removal parameters.

    Stage: Stage 2 (Offline OCR & Text Removal — Configuration Schema).
    """

    # --- 1. Detection Score Gate ---
    det_text_score: float = 0.35                 # Minimum box score threshold for CC overlap masking

    # --- 2. Short-Token, Single-Char & Bare-Number Retention ---
    single_char_min_score: float = 0.72          # Acceptance threshold for 1-char tokens
    single_char_eocr_min_score: float = 0.72     # Verified electronics_ocr acceptance threshold for 1-char tokens
    bare_num_min_score: float = 0.48             # Acceptance threshold for bare unitless E24 ints
    bare_num_eocr_min_score: float = 0.65        # Verified electronics_ocr acceptance threshold for bare numbers
    allow_single_digit_tokens: bool = True
    allow_single_letter_tokens: bool = True

    # --- 3. Wire-Erased Connected-Component Residual Text Proposal Pass ---
    enable_cc_residual_pass: bool = False
    cc_min_wire_len: int = 38
    cc_min_glyph_h: int = 7
    cc_max_glyph_h: int = 44
    cc_min_glyph_w: int = 3
    cc_max_glyph_w: int = 44
    cc_min_glyph_area: int = 12
    cc_max_glyph_area: int = 750
    cc_max_cluster_chars: int = 6
    cc_max_proposals_per_tile: int = 120
    cc_min_score: float = 0.76                   # Min eOCR confidence for multi-char CC residual tokens
    cc_min_score_single: float = 0.82            # Min eOCR confidence for single-digit / single-letter CC proposals
    cc_enable_vertical: bool = True

    # --- 4. Safety Guards for Layer 3/4 `no_text_bin` Masking ---
    erase_prose_in_no_text_bin: bool = True

    # --- 5. Native YOLOv11n-Text + electronics_ocr Engine Controls ---
    yolo_text_conf_thresh: float = 0.22
    yolo_text_iou_thresh: float = 0.45
    yolo_text_include_prose: bool = True
    native_eocr_min_score: float = 0.35

    # --- 6. Wire-Safe & Symbol-Safe Schematic Text Remover Controls ---
    text_remover_erase_upscale: bool = True
    text_remover_erase_safe_single_char: bool = True
    text_remover_erase_safe_cc_residual: bool = True
    text_remover_min_det_conf: float = 0.22
    text_remover_other_min_score: float = 0.40
    text_remover_single_char_min_score: float = 0.72
    text_remover_enable_narrow_neck_cut: bool = True
    text_remover_enable_gray_red_whitening: bool = True
    text_remover_enable_pass2_cleanup: bool = True
    text_remover_pass2_conf_thresh: float = 0.28

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all configuration fields into a plain dictionary.

        Stage: Stage 2 (Offline OCR & Text Removal — Config Serialization).
        Inputs: `self` (`OCRRecallConfig` instance).
        Outputs: `Dict[str, Any]` mapping every dataclass field name to its current value.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OCRRecallConfig":
        """Construct an `OCRRecallConfig` from a dict, ignoring unknown or None keys.

        Stage: Stage 2 (Offline OCR & Text Removal — Config Deserialization).
        Inputs: `cls` (`OCRRecallConfig`), `data` (`Dict[str, Any]` raw config mapping).
        Outputs: New `OCRRecallConfig` with bool/int/float fields coerced to default types.
        """
        valid = {f.name: f for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for k, v in (data or {}).items():
            if k not in valid or v is None:
                continue
            f = valid[k]
            default_val = getattr(cls, k)
            if isinstance(default_val, bool):
                kwargs[k] = bool(v)
            elif isinstance(default_val, int):
                kwargs[k] = int(v)
            elif isinstance(default_val, float):
                kwargs[k] = float(v)
            else:
                kwargs[k] = v
        return cls(**kwargs)

    def copy_with(self, **updates: Any) -> "OCRRecallConfig":
        """Return a shallow copy of this config with selected fields overridden.

        Stage: Stage 2 (Offline OCR & Text Removal — Config Mutation Helper).
        Inputs: `self` (`OCRRecallConfig`), `**updates` (field-name keyword overrides).
        Outputs: New `OCRRecallConfig` instance with `updates` merged and type-coerced.
        """
        d = self.to_dict()
        d.update(updates)
        return OCRRecallConfig.from_dict(d)


LEGACY_BASELINE_CONFIG = OCRRecallConfig()

_CFG_LOCK = threading.RLock()
_CFG_OVERRIDE: Optional[OCRRecallConfig] = None
_CACHED_DISK_CFG: Optional[OCRRecallConfig] = None
_CACHED_DISK_MTIME: Optional[float] = None
_CACHED_DISK_PATH: Optional[str] = None


def clear_ocr_recall_config_cache() -> None:
    """Invalidate the cached on-disk config so subsequent lookups re-read JSON.

    Stage: Stage 2 (Offline OCR & Text Removal — Config Cache Management).
    Inputs: None.
    Outputs: None; resets module-level `_CACHED_DISK_CFG`, mtime, and path under `_CFG_LOCK`.
    """
    global _CACHED_DISK_CFG, _CACHED_DISK_MTIME, _CACHED_DISK_PATH
    with _CFG_LOCK:
        _CACHED_DISK_CFG = None
        _CACHED_DISK_MTIME = None
        _CACHED_DISK_PATH = None


def set_ocr_recall_config_override(cfg: Optional[OCRRecallConfig]) -> None:
    """Set or clear the process-wide runtime `OCRRecallConfig` override.

    Stage: Stage 2 (Offline OCR & Text Removal — Config Override).
    Inputs: `cfg` (`Optional[OCRRecallConfig]`; `None` clears the active override).
    Outputs: None; mutates module-level `_CFG_OVERRIDE` under `_CFG_LOCK`.
    """
    global _CFG_OVERRIDE
    with _CFG_LOCK:
        _CFG_OVERRIDE = cfg


@contextmanager
def ocr_recall_config_override(cfg: Optional[OCRRecallConfig]) -> Iterator[None]:
    """Context manager that temporarily applies an `OCRRecallConfig` override.

    Stage: Stage 2 (Offline OCR & Text Removal — Scoped Config Override).
    Inputs: `cfg` (`Optional[OCRRecallConfig]` active inside the `with` block).
    Outputs: Yields `None`; restores the previous `_CFG_OVERRIDE` on exit under `_CFG_LOCK`.
    """
    global _CFG_OVERRIDE
    with _CFG_LOCK:
        prev = _CFG_OVERRIDE
        _CFG_OVERRIDE = cfg
    try:
        yield
    finally:
        with _CFG_LOCK:
            _CFG_OVERRIDE = prev


def load_ocr_recall_config(path: Optional[Union[str, Path]] = None) -> OCRRecallConfig:
    """Load an `OCRRecallConfig` from a flat or wrapped JSON file on disk.

    Stage: Stage 2 (Offline OCR & Text Removal — Config Persistence).
    Inputs: `path` (`Optional[Union[str, Path]]`; defaults to `TUNED_CONFIG_PATH`).
    Outputs: Loaded `OCRRecallConfig`, or default `OCRRecallConfig()` if missing or invalid.
    """
    p = Path(path) if path is not None else TUNED_CONFIG_PATH
    if not p.is_file():
        return OCRRecallConfig()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            # Support either flat dict or wrapped {"config": {...}, "metrics": {...}}
            cfg_dict = raw.get("config") if isinstance(raw.get("config"), dict) else raw
            return OCRRecallConfig.from_dict(cfg_dict)
    except Exception:
        _log.warning("ocr_recall_config.load_ocr_recall_config: optional step failed", exc_info=True)
    return OCRRecallConfig()


def save_ocr_recall_config(
    cfg: OCRRecallConfig,
    path: Optional[Union[str, Path]] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically persist an `OCRRecallConfig` (and optional metadata) to JSON.

    Stage: Stage 2 (Offline OCR & Text Removal — Config Persistence).
    Inputs: `cfg` (`OCRRecallConfig`), `path` (`Optional[Union[str, Path]]`), `metadata` (`Optional[Dict[str, Any]]`).
    Outputs: Target `Path` written atomically via `.tmp` rename; invalidates the disk config cache.
    """
    p = Path(path) if path is not None else TUNED_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"config": cfg.to_dict()}
    if metadata:
        payload["metadata"] = metadata
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    clear_ocr_recall_config_cache()
    return p


def get_ocr_recall_config(
    explicit: Optional[OCRRecallConfig] = None,
) -> OCRRecallConfig:
    """Resolve the active `OCRRecallConfig` following precedence and mtime caching.

    Stage: Stage 2 (Offline OCR & Text Removal — Config Resolution).
    Inputs: `explicit` (`Optional[OCRRecallConfig]` caller-supplied override).
    Outputs: Active `OCRRecallConfig` (explicit > runtime override > env/tuned JSON > defaults); updates cache.
    """
    if explicit is not None:
        return explicit
    with _CFG_LOCK:
        if _CFG_OVERRIDE is not None:
            return _CFG_OVERRIDE

        env_p = os.environ.get("OCR_RECALL_CONFIG", "").strip()
        if env_p.lower() == "legacy":
            return LEGACY_BASELINE_CONFIG
        target = Path(env_p) if env_p else TUNED_CONFIG_PATH
        target_str = str(target)

        global _CACHED_DISK_CFG, _CACHED_DISK_MTIME, _CACHED_DISK_PATH
        if target.is_file():
            try:
                mtime = target.stat().st_mtime
                if (
                    _CACHED_DISK_CFG is not None
                    and _CACHED_DISK_PATH == target_str
                    and _CACHED_DISK_MTIME == mtime
                ):
                    return _CACHED_DISK_CFG
                loaded = load_ocr_recall_config(target)
                _CACHED_DISK_CFG = loaded
                _CACHED_DISK_MTIME = mtime
                _CACHED_DISK_PATH = target_str
                return loaded
            except Exception:
                return OCRRecallConfig()
        return OCRRecallConfig()


__all__ = [
    "LEGACY_BASELINE_CONFIG",
    "OCRRecallConfig",
    "TUNED_CONFIG_PATH",
    "clear_ocr_recall_config_cache",
    "get_ocr_recall_config",
    "load_ocr_recall_config",
    "ocr_recall_config_override",
    "save_ocr_recall_config",
    "set_ocr_recall_config_override",
]
