"""
Centralized Tunable OCR Recall Configuration (`OCRRecallConfig`).

Holds every detection, multi-scale, vertical-pass, electronics-OCR rescue,
short-token verification, connected-component residual proposal, and
`no_text_bin` safety-guard parameter for `ocr_annotator.py` and `vertical_ocr.py`.

Runtime resolution order:
  1. Explicit `config` kwarg passed to `extract_ocr_tokens` / `extract_local_ocr_for_elements`.
  2. Active override set via `ocr_recall_config_override(cfg)` (used during parameter sweeps / tests).
  3. Tuned JSON file at `backend/vector_decomp/ocr_recall_tuned.json` (if present on disk).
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

TUNED_CONFIG_PATH: Path = Path(__file__).resolve().parent / "ocr_recall_tuned.json"


@dataclass
class OCRRecallConfig:
    """All tunable OCR recall parameters across DBNet H/V, upscale, eOCR rescue, and CC proposals."""

    # --- 1. Horizontal DBNet Detection & Recognition ---
    det_db_thresh: float = 0.30          # DBNet pixel probability threshold (RapidOCR default: 0.30)
    det_db_box_thresh: float = 0.36      # DBNet polygon box threshold
    det_db_unclip_ratio: float = 1.60    # DBNet box expansion ratio
    det_text_score: float = 0.35         # Minimum final RapidOCR CRNN score (without rescue)
    det_keep_raw_score: float = 0.12     # Keep low-conf/CJK boxes down to this score for eOCR rescue

    # --- 2. Vertical 90° CW DBNet Detection & Recognition ---
    vert_det_db_thresh: float = 0.30
    vert_box_thresh: float = 0.34
    vert_unclip_ratio: float = 1.60
    vert_text_score: float = 0.35
    vert_min_aspect: float = 0.55        # Min rw/rh in 90° CW space (lowered to ~0.40 for 1-2 char vert labels)
    always_run_vertical_pass: bool = False
    run_vertical_on_dense_tiles: bool = False
    vert_whiten_h_min_score: float = 0.45  # Min score of 0° horizontal box before whitening in 90° CW pass
    vert_whiten_h_inset: int = 0           # Shrink whitened 0° box inward to protect grazed vertical glyphs

    # --- 3. Multi-Scale Upscaled Pass (for tiny numbers, pin numbers, subscripts) ---
    enable_upscale_pass: bool = False
    upscale_factor: float = 1.50
    upscale_max_dim: int = 1920
    upscale_db_thresh: float = 0.24
    upscale_box_thresh: float = 0.28
    upscale_unclip_ratio: float = 1.75
    upscale_run_vertical: bool = False
    upscale_local_crops: bool = False

    # --- 4. Short-Token, Single-Char & Bare-Number Retention ---
    single_char_min_score: float = 0.72          # RapidOCR-only acceptance threshold for 1-char tokens
    single_char_eocr_min_score: float = 0.72     # Verified electronics_ocr acceptance threshold for 1-char tokens
    bare_num_min_score: float = 0.48             # RapidOCR-only acceptance threshold for bare unitless E24 ints
    bare_num_eocr_min_score: float = 0.65        # Verified electronics_ocr acceptance threshold for bare numbers
    allow_single_digit_tokens: bool = True
    allow_single_letter_tokens: bool = True

    # --- 5. Electronics-OCR General Rescue (low-conf / CJK / empty DBNet boxes) ---
    enable_electronics_ocr_rescue: bool = False
    eocr_rescue_trigger_score: float = 0.68      # Trigger eOCR rescue whenever RapidOCR score < this, empty, or non-ASCII
    eocr_rescue_min_score: float = 0.70          # Min eOCR confidence to upgrade an ASCII box
    eocr_rescue_empty_min_score: float = 0.82    # Stricter min eOCR confidence when RapidOCR was empty or pure CJK
    eocr_rescue_upgrade_margin: float = 0.04     # Required score+bonus margin to replace a valid RapidOCR ASCII reading
    eocr_rescue_vertical: bool = True            # Also apply eOCR dual-orientation rescue on vertical crops

    # --- 6. Wire-Erased Connected-Component Residual Text Proposal Pass ---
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
    cc_cross_check_rapidocr: bool = True         # Allow high-conf RapidOCR agreement boost / verification
    cc_enable_vertical: bool = True
    cc_enable_local_crops: bool = True

    # --- 7. Safety Guards for Layer 3/4 `no_text_bin` Masking ---
    erase_single_char_in_no_text_bin: bool = False
    erase_cc_residual_in_no_text_bin: bool = False
    erase_prose_in_no_text_bin: bool = True

    # --- 8. Native YOLOv11n-Text + electronics_ocr Engine Controls ---
    yolo_text_conf_thresh: float = 0.22
    yolo_text_iou_thresh: float = 0.45
    yolo_text_snap_boxes: bool = True
    yolo_text_include_prose: bool = True
    native_eocr_min_score: float = 0.35
    native_eocr_erase_min_score: float = 0.50
    enable_merged_box_split: bool = True
    enable_component_active_rescan: bool = True
    component_active_rescan_refdes_min_score: float = 0.86
    component_active_rescan_value_min_score: float = 0.88

    # --- 9. Wire-Safe & Symbol-Safe Schematic Text Remover Controls ---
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
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OCRRecallConfig":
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
    """Invalidate cached on-disk config so updated JSON takes effect immediately."""
    global _CACHED_DISK_CFG, _CACHED_DISK_MTIME, _CACHED_DISK_PATH
    with _CFG_LOCK:
        _CACHED_DISK_CFG = None
        _CACHED_DISK_MTIME = None
        _CACHED_DISK_PATH = None


def set_ocr_recall_config_override(cfg: Optional[OCRRecallConfig]) -> None:
    """Temporarily override the active OCR recall config (e.g. during parameter sweeps)."""
    global _CFG_OVERRIDE
    with _CFG_LOCK:
        _CFG_OVERRIDE = cfg


@contextmanager
def ocr_recall_config_override(cfg: Optional[OCRRecallConfig]) -> Iterator[None]:
    """Context manager to temporarily apply a specific OCRRecallConfig without modifying disk."""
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
    """Load an OCRRecallConfig from JSON (or return defaults if missing/invalid)."""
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
    """Atomically write an OCRRecallConfig to JSON (optionally with tuning metadata)."""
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
    """Return the active OCRRecallConfig (explicit > override > env/tuned JSON > legacy defaults)."""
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
