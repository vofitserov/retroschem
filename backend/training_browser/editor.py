"""
Validation, serialization, one-time `.bak` backup, atomic persistence, and
revert logic for YOLO-pose, Gemini JSON, and external-port training labels.

Design invariant:
- Pure Python stdlib plus `backend.common.dataset_registry` and `.errors` ONLY —
  zero heavy CV/ML/API imports.
- All file mutations validate paths strictly inside `training_root` and validate
  ALL requested sections before writing a single byte to disk.

Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..common.dataset_registry import clean_str as _clean_str
from .errors import (
    BackupNotFoundError,
    InvalidItemIdError,
    InvalidLabelDataError,
)

_SAFE_PORT_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

_EXTENDED_GEMINI_CLASSES: Tuple[str, ...] = (
    "varres",
    "varcap",
    "potentiometer",
    "trimmer",
    "switch",
    "relay",
    "fuse",
    "crystal",
    "filter",
    "ceramic_filter",
    "led",
    "lamp",
    "connector",
    "jack",
    "speaker",
    "meter",
    "tube",
    "triac",
    "scr",
    "varactor",
    "thermistor",
    "photoresistor",
    "optocoupler",
    "testpoint",
    "battery",
    "unknown",
)

_VALID_EDGE_SIDES: Set[str] = {
    "",
    "PORT",
    "L",
    "R",
    "T",
    "B",
    "LEFT",
    "RIGHT",
    "TOP",
    "BOTTOM",
    "BOARD",
}


def _clamp01(val: float) -> float:
    """Clamp a floating-point coordinate value to the closed unit interval [0.0, 1.0].

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: val (float) scalar value to clamp.
    Outputs: Float clamped to [0.0, 1.0].
    """
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def _is_finite_number(val: Any) -> bool:
    """Check whether a value is a non-boolean finite int or float.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: val (Any) candidate numeric field from a JSON payload.
    Outputs: True when val is an int or float (excluding bool) and math.isfinite, else False.
    """
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _backup_path_for(path: Path) -> Path:
    """Construct the sibling `.bak` backup path for a training label or annotation file.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: path (Path) original annotation file path.
    Outputs: Path in the same directory named `<path.name>.bak`.
    """
    return path.with_name(f"{path.name}.bak")


# ---------------------------------------------------------------------------
# Path safety, atomic writes, and one-time `.bak` backup helpers
# ---------------------------------------------------------------------------

def verify_within_root(training_root: Path, path: Path) -> Path:
    """Verify a target path, its parent, and any symlink target resolve inside training_root.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: training_root (Path) resolved training root directory; path (Path) candidate path.
    Outputs: Resolved Path strictly relative to training_root; raises InvalidItemIdError on escape.
    """
    if ".." in path.parts:
        raise InvalidItemIdError(f"Path traversal rejected: {path}")
    parent_resolved = path.parent.resolve()
    if not parent_resolved.is_relative_to(training_root):
        raise InvalidItemIdError("Target directory escapes training root")
    if path.exists() or path.is_symlink():
        if not path.resolve().is_relative_to(training_root):
            raise InvalidItemIdError("Target path escapes training root")
    resolved = path.resolve()
    if not resolved.is_relative_to(training_root):
        raise InvalidItemIdError("Resolved path escapes training root")
    return resolved


def atomic_write_bytes(training_root: Path, target: Path, data: bytes) -> None:
    """Atomically persist bytes to target inside training_root using temp file, fsync, and replace.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: training_root (Path) allowed root; target (Path) destination file; data (bytes) payload.
    Outputs: None (atomically writes target and cleans up any temporary file on failure).
    """
    verify_within_root(training_root, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Re-verify after mkdir in case parent was created or traversed
    verify_within_root(training_root, target)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def ensure_backup_once(
    training_root: Path,
    target: Path,
    fallback_original: bytes = b"",
) -> None:
    """Create a one-time sibling `.bak` snapshot of target before its first destructive edit.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: training_root (Path) allowed root; target (Path) file being edited;
        fallback_original (bytes) snapshot bytes used when target does not yet exist on disk.
    Outputs: None (writes `<target.name>.bak` atomically if absent; no-op if backup already exists).
    """
    verify_within_root(training_root, target)
    bak_path = _backup_path_for(target)
    verify_within_root(training_root, bak_path)
    if bak_path.exists():
        return
    original_bytes = target.read_bytes() if target.is_file() else fallback_original
    atomic_write_bytes(training_root, bak_path, original_bytes)


# ---------------------------------------------------------------------------
# YOLO-pose validation & serialization
# ---------------------------------------------------------------------------

def _validate_yolo_class(
    box: Dict[str, Any],
    idx: int,
    class_names: Sequence[str],
    class_to_id: Dict[str, int],
    id_to_class: Dict[int, str],
) -> Tuple[int, str]:
    """Validate and resolve a YOLO box's class name and integer class_id consistently.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: box (dict) YOLO box payload; idx (int) list index for errors; class_names,
        class_to_id, and id_to_class schema lookup tables.
    Outputs: Tuple (class_id, class_name); raises InvalidLabelDataError on unknown or mismatched class.
    """
    raw_cls = box.get("cls")
    raw_cid = box.get("class_id")
    if raw_cls is not None:
        if not isinstance(raw_cls, str) or not raw_cls.strip():
            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid class name {raw_cls!r}")
        cname = raw_cls.strip().lower()
        if cname not in class_to_id:
            raise InvalidLabelDataError(
                f"yolo_boxes[{idx}]: unknown YOLO class {raw_cls!r}; expected one of {class_names}"
            )
        cid = class_to_id[cname]
        if raw_cid is not None:
            if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid class_id {raw_cid!r}")
            if raw_cid != cid:
                raise InvalidLabelDataError(
                    f"yolo_boxes[{idx}]: class_id {raw_cid} mismatches cls {cname!r} ({cid})"
                )
        return cid, cname

    if raw_cid is not None:
        if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid not in id_to_class:
            raise InvalidLabelDataError(
                f"yolo_boxes[{idx}]: class_id {raw_cid!r} out of range 0..{len(class_names) - 1}"
            )
        return raw_cid, id_to_class[raw_cid]

    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: missing 'cls' or 'class_id'")


def _parse_unit_xywh_to_xyxy(vals: Sequence[Any], ctx: str, label: str) -> Tuple[float, float, float, float]:
    """Validate normalized [x, y, w, h] box values in [0, 1] and convert to (x0, y0, x1, y1).

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: vals (Sequence) four numeric values [x, y, w, h]; ctx (str) item context; label (str) field name.
    Outputs: Clamped (x0, y0, x1, y1) float tuple in [0, 1]; raises InvalidLabelDataError if invalid.
    """
    if not all(_is_finite_number(v) for v in vals):
        raise InvalidLabelDataError(f"{ctx}: non-finite {label}")
    nx, ny, nw, nh = (float(v) for v in vals)
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
        raise InvalidLabelDataError(f"{ctx}: {label} out of [0, 1]")
    return _clamp01(nx), _clamp01(ny), _clamp01(nx + nw), _clamp01(ny + nh)


def _parse_unit_cxcywh_to_xyxy(vals: Sequence[Any], ctx: str, label: str) -> Tuple[float, float, float, float]:
    """Validate normalized center-form [cx, cy, w, h] values in [0, 1] and convert to (x0, y0, x1, y1).

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: vals (Sequence) four numeric values [cx, cy, w, h]; ctx (str) item context; label (str) field name.
    Outputs: Clamped (x0, y0, x1, y1) float tuple in [0, 1]; raises InvalidLabelDataError if invalid.
    """
    if not all(_is_finite_number(v) for v in vals):
        raise InvalidLabelDataError(f"{ctx}: non-finite {label}")
    cx_in, cy_in, bw_in, bh_in = (float(v) for v in vals)
    if not (0.0 <= cx_in <= 1.0 and 0.0 <= cy_in <= 1.0 and 0.0 < bw_in <= 1.0 and 0.0 < bh_in <= 1.0):
        raise InvalidLabelDataError(f"{ctx}: {label} out of [0, 1]")
    return (
        _clamp01(cx_in - 0.5 * bw_in),
        _clamp01(cy_in - 0.5 * bh_in),
        _clamp01(cx_in + 0.5 * bw_in),
        _clamp01(cy_in + 0.5 * bh_in),
    )


def _parse_unit_xyxy(vals: Sequence[Any], ctx: str, label: str) -> Tuple[float, float, float, float]:
    """Validate normalized corner-form [x0, y0, x1, y1] coordinates within [0, 1].

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: vals (Sequence) four numeric corner values; ctx (str) item context; label (str) field name.
    Outputs: Tuple (x0, y0, x1, y1) of floats in [0, 1]; raises InvalidLabelDataError if invalid.
    """
    if not all(_is_finite_number(v) for v in vals):
        raise InvalidLabelDataError(f"{ctx}: non-finite {label}")
    nx0, ny0, nx1, ny1 = (float(v) for v in vals)
    if not (0.0 <= nx0 <= 1.0 and 0.0 <= ny0 <= 1.0 and 0.0 <= nx1 <= 1.0 and 0.0 <= ny1 <= 1.0):
        raise InvalidLabelDataError(f"{ctx}: {label} out of [0, 1]")
    return nx0, ny0, nx1, ny1


def _parse_milli_xyxy(vals: Sequence[Any], ctx: str, label: str) -> Tuple[float, float, float, float]:
    """Validate [0, 1000] Gemini corner coordinates and rescale them to unit [0, 1] corners.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: vals (Sequence) four [x0, y0, x1, y1] values in [0, 1000]; ctx (str) context; label (str) field name.
    Outputs: Tuple (x0, y0, x1, y1) normalized to [0, 1]; raises InvalidLabelDataError if invalid.
    """
    if not all(_is_finite_number(v) for v in vals):
        raise InvalidLabelDataError(f"{ctx}: non-finite {label}")
    x0m, y0m, x1m, y1m = (float(v) for v in vals)
    if not (0.0 <= x0m <= 1000.0 and 0.0 <= y0m <= 1000.0 and 0.0 <= x1m <= 1000.0 and 0.0 <= y1m <= 1000.0):
        raise InvalidLabelDataError(f"{ctx}: {label} out of [0, 1000]")
    return x0m / 1000.0, y0m / 1000.0, x1m / 1000.0, y1m / 1000.0


def _parse_px_xywh_to_xyxy(
    vals: Sequence[Any], wf: float, hf: float, ctx: str
) -> Tuple[float, float, float, float]:
    """Validate pixel-space [x, y, w, h] coordinates against image bounds and normalize to (x0, y0, x1, y1).

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: vals (Sequence) four pixel values [x, y, w, h]; wf, hf (float) image width and height;
        ctx (str) error context string.
    Outputs: Clamped unit (x0, y0, x1, y1) float tuple; raises InvalidLabelDataError if out of bounds.
    """
    if not all(_is_finite_number(v) for v in vals):
        raise InvalidLabelDataError(f"{ctx}: non-finite px_bbox")
    px0, py0, pbw, pbh = (float(v) for v in vals)
    if not (0.0 <= px0 <= wf and 0.0 <= py0 <= hf and 0.0 < pbw <= wf and 0.0 < pbh <= hf):
        raise InvalidLabelDataError(f"{ctx}: px_bbox out of image bounds")
    return _clamp01(px0 / wf), _clamp01(py0 / hf), _clamp01((px0 + pbw) / wf), _clamp01((py0 + pbh) / hf)


def _parse_yolo_bbox(
    box: Dict[str, Any],
    idx: int,
    wf: float,
    hf: float,
) -> Tuple[float, float, float, float]:
    """Extract and validate a YOLO bounding box from any supported payload representation.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: box (dict) containing (cx,cy,w,h), (x,y,w,h), norm_bbox, bbox, or px_bbox;
        idx (int) box index; wf, hf (float) tile pixel dimensions.
    Outputs: Normalized center-form tuple (cx, cy, bw, bh) with positive area; raises InvalidLabelDataError.
    """
    ctx = f"yolo_boxes[{idx}]"
    if all(k in box and box[k] is not None for k in ("cx", "cy", "w", "h")):
        x0, y0, x1, y1 = _parse_unit_cxcywh_to_xyxy([box["cx"], box["cy"], box["w"], box["h"]], ctx, "bbox")
        for axis in ("x", "y"):
            if axis in box and box[axis] is not None:
                if not _is_finite_number(box[axis]) or not (0.0 <= float(box[axis]) <= 1.0):
                    raise InvalidLabelDataError(f"{ctx}: {axis} coordinate out of [0, 1]")
    elif all(k in box and box[k] is not None for k in ("x", "y", "w", "h")):
        x0, y0, x1, y1 = _parse_unit_xywh_to_xyxy([box["x"], box["y"], box["w"], box["h"]], ctx, "x/y/w/h")
    elif isinstance(box.get("norm_bbox"), list) and len(box["norm_bbox"]) == 4:
        x0, y0, x1, y1 = _parse_unit_xywh_to_xyxy(box["norm_bbox"], ctx, "norm_bbox")
    elif isinstance(box.get("bbox"), list) and len(box["bbox"]) == 4:
        x0, y0, x1, y1 = _parse_unit_cxcywh_to_xyxy(box["bbox"], ctx, "bbox")
    elif isinstance(box.get("px_bbox"), list) and len(box["px_bbox"]) == 4 and wf > 0 and hf > 0:
        x0, y0, x1, y1 = _parse_px_xywh_to_xyxy(box["px_bbox"], wf, hf, ctx)
    else:
        raise InvalidLabelDataError(
            f"{ctx}: missing valid bbox ((cx,cy,w,h), (x,y,w,h), norm_bbox, bbox, or px_bbox)"
        )

    bw, bh = x1 - x0, y1 - y0
    if bw <= 0.0 or bh <= 0.0:
        raise InvalidLabelDataError(f"{ctx}: clamped bounding box has zero area")

    return _clamp01(0.5 * (x0 + x1)), _clamp01(0.5 * (y0 + y1)), _clamp01(bw), _clamp01(bh)


def _parse_yolo_keypoints(
    box: Dict[str, Any],
    idx: int,
    cname: str,
    class_pin_names: Dict[str, Tuple[str, ...]],
) -> List[Tuple[float, float, int]]:
    """Validate and slot up to 4 YOLO-pose keypoints into fixed (x, y, visibility) positions.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: box (dict) optional 'keypoints' list of tuples or dicts; idx (int) box index;
        cname (str) resolved class name; class_pin_names (dict) pin-name to slot mapping.
    Outputs: 4-element list of (kx, ky, vis) tuples in [0, 1] and vis in {0, 1, 2};
        raises InvalidLabelDataError on invalid slots, visibility, or out-of-range coordinates.
    """
    slots: List[Tuple[float, float, int]] = [(0.0, 0.0, 0)] * 4
    raw_kps = box.get("keypoints")
    if raw_kps is None:
        return slots
    if not isinstance(raw_kps, list):
        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: keypoints must be a list")
    if len(raw_kps) > 4:
        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: at most 4 keypoints allowed, got {len(raw_kps)}")

    pin_names = class_pin_names.get(cname, ())
    used_slots: Set[int] = set()
    for seq_i, kp in enumerate(raw_kps):
        if isinstance(kp, (list, tuple)) and len(kp) == 3:
            kx_raw, ky_raw, kvis_raw = kp
            slot = seq_i
        elif isinstance(kp, dict):
            kx_raw = kp.get("x", 0.0)
            ky_raw = kp.get("y", 0.0)
            kvis_raw = kp.get("vis", 2)
            raw_slot = kp.get("slot")
            if raw_slot is not None:
                if isinstance(raw_slot, bool) or not isinstance(raw_slot, int):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid keypoint slot {raw_slot!r}")
                slot = raw_slot
            else:
                kname = _clean_str(kp.get("name"))
                if kname and kname in pin_names:
                    slot = pin_names.index(kname)
                else:
                    slot = seq_i
                    while slot in used_slots and slot < 4:
                        slot += 1
        else:
            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid keypoint entry at {seq_i}")

        if slot < 0 or slot >= 4 or slot in used_slots:
            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid or duplicate keypoint slot {slot}")

        if isinstance(kvis_raw, bool) or not isinstance(kvis_raw, int) or kvis_raw not in (0, 1, 2):
            raise InvalidLabelDataError(
                f"yolo_boxes[{idx}]: keypoint visibility must be 0, 1, or 2; got {kvis_raw!r}"
            )
        kvis = int(kvis_raw)
        if kvis == 0:
            if kx_raw is not None and not _is_finite_number(kx_raw):
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint x")
            if ky_raw is not None and not _is_finite_number(ky_raw):
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint y")
            slots[slot] = (0.0, 0.0, 0)
        else:
            if not _is_finite_number(kx_raw) or not _is_finite_number(ky_raw):
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint coords")
            kx = float(kx_raw)
            ky = float(ky_raw)
            if not (0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0):
                raise InvalidLabelDataError(
                    f"yolo_boxes[{idx}]: keypoint ({kx}, {ky}) out of [0, 1] range"
                )
            slots[slot] = (_clamp01(kx), _clamp01(ky), kvis)
        used_slots.add(slot)

    return slots


def serialize_yolo_boxes(
    raw_boxes: Any,
    width: int,
    height: int,
    *,
    class_names: Sequence[str],
    id_to_class: Dict[int, str],
    class_pin_names: Dict[str, Tuple[str, ...]],
) -> str:
    """Validate edited YOLO-pose box payloads and serialize them into 17-token `.txt` lines.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: raw_boxes (Any) list of box dicts; width, height (int) tile pixel dimensions;
        class_names, id_to_class, and class_pin_names schema lookup mappings.
    Outputs: Newline-terminated YOLO-pose `.txt` string (or empty string when raw_boxes is empty);
        raises InvalidLabelDataError on any validation failure.
    """
    if not isinstance(raw_boxes, list):
        raise InvalidLabelDataError("'yolo_boxes' must be a list")

    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    wf = float(width) if width > 0 else 0.0
    hf = float(height) if height > 0 else 0.0
    lines: List[str] = []

    for idx, box in enumerate(raw_boxes):
        if not isinstance(box, dict):
            raise InvalidLabelDataError(f"yolo_boxes[{idx}] must be an object")

        cid, cname = _validate_yolo_class(box, idx, class_names, class_to_id, id_to_class)
        cx, cy, bw, bh = _parse_yolo_bbox(box, idx, wf, hf)
        slots = _parse_yolo_keypoints(box, idx, cname, class_pin_names)
        kpt_str = " ".join(f"{kx:.6f} {ky:.6f} {kv}" for kx, ky, kv in slots)
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}")

    return ("\n".join(lines) + "\n") if lines else ""


# ---------------------------------------------------------------------------
# Gemini JSON object validation & serialization
# ---------------------------------------------------------------------------

def _detect_gemini_unit_xyxy(existing_data: Dict[str, Any], dataset: str) -> bool:
    """Detect whether a tile's Gemini JSON uses [0..1] x0/y0/x1/y1 or [0..1000] xmin/ymin/xmax/ymax.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: existing_data (dict) current on-disk Gemini JSON; dataset (str) dataset identifier.
    Outputs: True for unit [0..1] x0/y0/x1/y1 schema, False for [0..1000] integer corner schema.
    """
    existing_objs = existing_data.get("objects")
    if isinstance(existing_objs, list):
        for ex in existing_objs:
            if isinstance(ex, dict):
                if all(k in ex for k in ("x0", "y0", "x1", "y1")):
                    return True
                if all(k in ex for k in ("xmin", "ymin", "xmax", "ymax")):
                    return False
    return dataset == "gemini_ic_tiles"


def _parse_gemini_bbox(
    obj: Dict[str, Any],
    idx: int,
    wf: float,
    hf: float,
) -> Tuple[float, float, float, float]:
    """Parse and validate a Gemini object's bounding box into unit (x0, y0, x1, y1) corners.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: obj (dict) Gemini object payload with norm_bbox, bbox, x0/y0/x1/y1, xmin/ymin/xmax/ymax,
        or px_bbox; idx (int) object index; wf, hf (float) tile pixel dimensions.
    Outputs: Validated (nx0, ny0, nx1, ny1) tuple with positive width and height; raises InvalidLabelDataError.
    """
    ctx = f"gemini_objects[{idx}]"
    bbox_val = obj.get("bbox")
    if isinstance(obj.get("norm_bbox"), list) and len(obj["norm_bbox"]) == 4:
        nx0, ny0, nx1, ny1 = _parse_unit_xywh_to_xyxy(obj["norm_bbox"], ctx, "norm_bbox")
    elif isinstance(bbox_val, list) and len(bbox_val) == 4:
        nx0, ny0, nx1, ny1 = _parse_unit_xywh_to_xyxy(bbox_val, ctx, "bbox")
    elif isinstance(bbox_val, dict):
        if all(k in bbox_val for k in ("x", "y", "w", "h")):
            nx0, ny0, nx1, ny1 = _parse_unit_xywh_to_xyxy(
                [bbox_val["x"], bbox_val["y"], bbox_val["w"], bbox_val["h"]], ctx, "bbox"
            )
        elif all(k in bbox_val for k in ("x0", "y0", "x1", "y1")):
            nx0, ny0, nx1, ny1 = _parse_unit_xyxy(
                [bbox_val["x0"], bbox_val["y0"], bbox_val["x1"], bbox_val["y1"]], ctx, "bbox x0/y0/x1/y1"
            )
        elif all(k in bbox_val for k in ("xmin", "ymin", "xmax", "ymax")):
            nx0, ny0, nx1, ny1 = _parse_milli_xyxy(
                [bbox_val["xmin"], bbox_val["ymin"], bbox_val["xmax"], bbox_val["ymax"]],
                ctx,
                "bbox xmin/ymin/xmax/ymax",
            )
        else:
            raise InvalidLabelDataError(f"{ctx}: invalid bbox dict")
    elif all(k in obj and obj[k] is not None for k in ("x0", "y0", "x1", "y1")):
        nx0, ny0, nx1, ny1 = _parse_unit_xyxy([obj["x0"], obj["y0"], obj["x1"], obj["y1"]], ctx, "x0/y0/x1/y1")
    elif all(k in obj and obj[k] is not None for k in ("xmin", "ymin", "xmax", "ymax")):
        nx0, ny0, nx1, ny1 = _parse_milli_xyxy(
            [obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]], ctx, "xmin/ymin/xmax/ymax"
        )
    elif isinstance(obj.get("px_bbox"), list) and len(obj["px_bbox"]) == 4 and wf > 0 and hf > 0:
        nx0, ny0, nx1, ny1 = _parse_px_xywh_to_xyxy(obj["px_bbox"], wf, hf, ctx)
    else:
        raise InvalidLabelDataError(f"{ctx}: missing valid bbox")

    if nx1 <= nx0 or ny1 <= ny0:
        raise InvalidLabelDataError(f"{ctx}: bounding box must have positive width and height")
    return nx0, ny0, nx1, ny1


def serialize_gemini_objects(
    raw_objects: Any,
    existing_data: Dict[str, Any],
    dataset: str,
    width: int,
    height: int,
    *,
    class_names: Sequence[str],
) -> List[Dict[str, Any]]:
    """Validate edited Gemini object dicts and serialize them matching the tile's JSON schema.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: raw_objects (Any) list of object dicts; existing_data (dict) on-disk JSON used to
        preserve coordinate convention; dataset (str); width, height (int); class_names (Sequence[str]).
    Outputs: List of serialized Gemini object dicts ready for JSON persistence;
        raises InvalidLabelDataError on unknown class, conflicting cls/type, or invalid geometry.
    """
    if not isinstance(raw_objects, list):
        raise InvalidLabelDataError("'gemini_objects' must be a list")

    valid_classes = set(class_names) | set(_EXTENDED_GEMINI_CLASSES)
    wf = float(width) if width > 0 else 0.0
    hf = float(height) if height > 0 else 0.0
    use_unit_xyxy = _detect_gemini_unit_xyxy(existing_data, dataset)

    out_objs: List[Dict[str, Any]] = []
    for idx, obj in enumerate(raw_objects):
        if not isinstance(obj, dict):
            raise InvalidLabelDataError(f"gemini_objects[{idx}] must be an object")

        cls_str = _clean_str(obj.get("cls"))
        type_str = _clean_str(obj.get("type"))
        if cls_str and type_str and cls_str.lower() != type_str.lower():
            raise InvalidLabelDataError(
                f"gemini_objects[{idx}]: conflicting 'cls' ({cls_str!r}) and 'type' ({type_str!r})"
            )
        cname = (cls_str or type_str or "").lower()
        if not cname or cname not in valid_classes:
            raise InvalidLabelDataError(f"gemini_objects[{idx}]: invalid class/type {cname!r}")

        nx0, ny0, nx1, ny1 = _parse_gemini_bbox(obj, idx, wf, hf)

        refdes = _clean_str(obj.get("refdes"))
        value = _clean_str(obj.get("value"))
        part_number = _clean_str(obj.get("part_number"))
        notes = _clean_str(obj.get("notes"))

        raw_pins = obj.get("pins") if "pins" in obj else obj.get("ports")
        pins_out: List[Any] = []
        if raw_pins is not None:
            if not isinstance(raw_pins, list):
                raise InvalidLabelDataError(f"gemini_objects[{idx}]: pins/ports must be a list")
            pins_out = list(raw_pins)

        if use_unit_xyxy:
            entry: Dict[str, Any] = {
                "cls": cname,
                "x0": round(_clamp01(nx0), 6),
                "y0": round(_clamp01(ny0), 6),
                "x1": round(_clamp01(nx1), 6),
                "y1": round(_clamp01(ny1), 6),
                "refdes": refdes,
                "part_number": part_number,
                "pins": pins_out,
            }
        else:
            xmin_i = max(0, min(1000, int(round(nx0 * 1000.0))))
            ymin_i = max(0, min(1000, int(round(ny0 * 1000.0))))
            xmax_i = max(0, min(1000, int(round(nx1 * 1000.0))))
            ymax_i = max(0, min(1000, int(round(ny1 * 1000.0))))
            if xmax_i <= xmin_i:
                if xmin_i < 1000:
                    xmax_i = xmin_i + 1
                else:
                    xmin_i = 999
                    xmax_i = 1000
            if ymax_i <= ymin_i:
                if ymin_i < 1000:
                    ymax_i = ymin_i + 1
                else:
                    ymin_i = 999
                    ymax_i = 1000
            entry = {
                "cls": cname,
                "ymin": ymin_i,
                "xmin": xmin_i,
                "ymax": ymax_i,
                "xmax": xmax_i,
                "refdes": refdes,
                "part_number": part_number,
            }
            if pins_out:
                entry["pins"] = pins_out

        if value is not None:
            entry["value"] = value
        if notes is not None:
            entry["notes"] = notes

        out_objs.append(entry)

    return out_objs


# ---------------------------------------------------------------------------
# External port validation & serialization
# ---------------------------------------------------------------------------

def serialize_external_ports(
    raw_ports: Any,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Validate edited external terminal port entries and serialize them to pixel-space JSON dicts.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: raw_ports (Any) list of port dicts with (x, y) or (norm_x, norm_y), label/pin_number,
        edge_side, kind, and optional radius; width, height (int) tile pixel dimensions.
    Outputs: List of validated external port dicts with rounded pixel coordinates;
        raises InvalidLabelDataError on invalid coordinates, edge_side, kind, or radius.
    """
    if not isinstance(raw_ports, list):
        raise InvalidLabelDataError("'external_ports' must be a list")

    wf = float(width) if width > 0 else 0.0
    hf = float(height) if height > 0 else 0.0
    out_ports: List[Dict[str, Any]] = []

    for idx, pt in enumerate(raw_ports):
        if not isinstance(pt, dict):
            raise InvalidLabelDataError(f"external_ports[{idx}] must be an object")

        if "x" in pt and "y" in pt and pt["x"] is not None and pt["y"] is not None:
            if not _is_finite_number(pt["x"]) or not _is_finite_number(pt["y"]):
                raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite (x, y)")
            px = float(pt["x"])
            py = float(pt["y"])
            if px < 0.0 or py < 0.0 or (wf > 0 and px > wf) or (hf > 0 and py > hf):
                raise InvalidLabelDataError(
                    f"external_ports[{idx}]: coordinates ({px}, {py}) out of image bounds ({wf}, {hf})"
                )
        elif "norm_x" in pt and "norm_y" in pt and pt["norm_x"] is not None and pt["norm_y"] is not None:
            if not _is_finite_number(pt["norm_x"]) or not _is_finite_number(pt["norm_y"]):
                raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite (norm_x, norm_y)")
            nx = float(pt["norm_x"])
            ny = float(pt["norm_y"])
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                raise InvalidLabelDataError(f"external_ports[{idx}]: norm coordinates out of [0, 1]")
            px = nx * (wf if wf > 0 else 1.0)
            py = ny * (hf if hf > 0 else 1.0)
        else:
            raise InvalidLabelDataError(f"external_ports[{idx}]: missing (x, y) or (norm_x, norm_y)")

        raw_label = pt.get("label_name") if pt.get("label_name") is not None else pt.get("label")
        label_str = str(raw_label or "").strip()
        pin_number = _clean_str(pt.get("pin_number"))
        edge_side = str(pt.get("edge_side") or "").strip().upper()
        if edge_side not in _VALID_EDGE_SIDES:
            raise InvalidLabelDataError(
                f"external_ports[{idx}]: invalid edge_side {edge_side!r}; expected one of {sorted(_VALID_EDGE_SIDES)}"
            )
        kind = str(pt.get("kind") or "terminal_post").strip().lower()
        if not _SAFE_PORT_KIND_RE.match(kind):
            raise InvalidLabelDataError(f"external_ports[{idx}]: invalid port kind {kind!r}")

        entry: Dict[str, Any] = {
            "x": round(px, 2),
            "y": round(py, 2),
            "pin_number": pin_number,
            "label": label_str,
            "edge_side": edge_side,
            "kind": kind,
        }
        if pt.get("radius") is not None:
            if not _is_finite_number(pt["radius"]):
                raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite radius")
            rad = float(pt["radius"])
            max_rad = max(wf, hf, 1000.0)
            if rad <= 0.0 or rad > max_rad:
                raise InvalidLabelDataError(f"external_ports[{idx}]: radius {rad} out of valid range")
            entry["radius"] = round(rad, 2)
        out_ports.append(entry)

    return out_ports


# ---------------------------------------------------------------------------
# Transactional save & revert orchestration
# ---------------------------------------------------------------------------

def _read_existing_json_dict(path: Path, description: str) -> Dict[str, Any]:
    """Read an existing JSON file into a dict, returning an empty dict if absent.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: path (Path) JSON file path; description (str) label kind used in error messages.
    Outputs: Parsed dict (empty if file does not exist or root is non-dict); raises InvalidLabelDataError on I/O/parse errors.
    """
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError) as exc:
        raise InvalidLabelDataError(f"Existing {description} JSON is unreadable: {exc}") from exc


def _build_default_ground_truth(rec: Any) -> Dict[str, Any]:
    """Construct an initial external-ports ground-truth JSON payload from a hydrated tile record.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: rec (_TileRecord-like) holding tile metadata, notes, and existing external_ports.
    Outputs: Dict matching the external-ports ground-truth JSON schema.
    """
    return {
        "id": rec.tile_id,
        "brand": rec.brand,
        "source_schematic": rec.source_schematic,
        "width": rec.width,
        "height": rec.height,
        "notes": rec.notes,
        "ports": [
            {
                "x": p["x"],
                "y": p["y"],
                "pin_number": p.get("pin_number"),
                "label": p.get("label_name", ""),
                "edge_side": p.get("edge_side", ""),
                "kind": p.get("kind", "terminal_post"),
                **({"radius": p["radius"]} if "radius" in p else {}),
            }
            for p in rec.external_ports
        ],
    }


def validate_save_payload(payload: Any) -> Tuple[bool, bool, bool]:
    """Validate the top-level label save payload and detect which annotation layers are included.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: payload (Any) parsed HTTP JSON body.
    Outputs: Tuple (has_yolo, has_gemini, has_ports) booleans; raises InvalidLabelDataError if
        payload is not a dict or includes none of the editable label sections.
    """
    if not isinstance(payload, dict):
        raise InvalidLabelDataError("Request body must be a JSON object")

    has_yolo = ("yolo_boxes" in payload and payload["yolo_boxes"] is not None) or (
        "yolo_labels" in payload and payload["yolo_labels"] is not None
    )
    has_gemini = "gemini_objects" in payload and payload["gemini_objects"] is not None
    has_ports = "external_ports" in payload and payload["external_ports"] is not None
    if not (has_yolo or has_gemini or has_ports):
        raise InvalidLabelDataError(
            "Payload must provide at least one of 'yolo_boxes', 'gemini_objects', or 'external_ports'"
        )
    return has_yolo, has_gemini, has_ports


def persist_item_labels(
    rec: Any,
    payload: Dict[str, Any],
    *,
    has_yolo: bool,
    has_gemini: bool,
    has_ports: bool,
    training_root: Path,
    class_names: Sequence[str],
    id_to_class: Dict[int, str],
    class_pin_names: Dict[str, Tuple[str, ...]],
) -> None:
    """Validate and serialize all requested label layers, then back up once and atomically write disk files.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: rec (_TileRecord-like); payload (dict); layer flags (has_yolo, has_gemini, has_ports);
        training_root (Path); and YOLO schema mappings (class_names, id_to_class, class_pin_names).
    Outputs: None (creates one-time `.bak` backups and atomically writes all modified files;
        raises InvalidLabelDataError or InvalidItemIdError before touching disk if any check fails).
    """
    writes: List[Tuple[Path, bytes, bytes]] = []

    if has_yolo:
        if rec.label_path is None:
            raise InvalidLabelDataError(
                f"Tile {rec.item_id} belongs to dataset {rec.dataset!r} which does not use YOLO-pose .txt labels"
            )
        verify_within_root(training_root, rec.label_path)
        raw_yolo = (
            payload["yolo_boxes"]
            if "yolo_boxes" in payload and payload["yolo_boxes"] is not None
            else payload["yolo_labels"]
        )
        yolo_txt = serialize_yolo_boxes(
            raw_yolo,
            rec.width,
            rec.height,
            class_names=class_names,
            id_to_class=id_to_class,
            class_pin_names=class_pin_names,
        )
        writes.append((rec.label_path, yolo_txt.encode("utf-8"), b""))

    ann_data_cache: Optional[Dict[str, Any]] = None
    ann_dirty = False

    if has_gemini:
        if rec.annotation_path is None:
            raise InvalidLabelDataError(f"Tile {rec.item_id} does not have a Gemini annotation JSON file")
        verify_within_root(training_root, rec.annotation_path)
        ann_data_cache = _read_existing_json_dict(rec.annotation_path, "Gemini")
        serialized_gemini = serialize_gemini_objects(
            payload["gemini_objects"],
            ann_data_cache,
            rec.dataset,
            rec.width,
            rec.height,
            class_names=class_names,
        )
        ann_data_cache["objects"] = serialized_gemini
        ann_dirty = True

    if has_ports:
        serialized_ports = serialize_external_ports(
            payload["external_ports"],
            rec.width,
            rec.height,
        )
        if rec.ground_truth_path is not None:
            verify_within_root(training_root, rec.ground_truth_path)
            fallback_gt_bytes = b""
            if rec.ground_truth_path.is_file():
                gt_data = _read_existing_json_dict(rec.ground_truth_path, "external ports")
            else:
                gt_data = _build_default_ground_truth(rec)
                fallback_gt_bytes = (json.dumps(gt_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            gt_data["ports"] = serialized_ports
            if isinstance(payload.get("notes"), str):
                gt_data["notes"] = payload["notes"].strip()
            gt_bytes = (json.dumps(gt_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            writes.append((rec.ground_truth_path, gt_bytes, fallback_gt_bytes))
        elif rec.annotation_path is not None:
            verify_within_root(training_root, rec.annotation_path)
            if ann_data_cache is None:
                ann_data_cache = _read_existing_json_dict(rec.annotation_path, "Gemini")
            ann_data_cache["external_ports"] = serialized_ports
            ann_dirty = True
        else:
            raise InvalidLabelDataError(f"Tile {rec.item_id} does not support external_ports persistence")

    if ann_dirty and rec.annotation_path is not None and ann_data_cache is not None:
        ann_bytes = (json.dumps(ann_data_cache, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        writes.append((rec.annotation_path, ann_bytes, b"{}\n"))

    for target_path, raw_bytes, fallback_orig in writes:
        ensure_backup_once(training_root, target_path, fallback_original=fallback_orig)
        atomic_write_bytes(training_root, target_path, raw_bytes)


def restore_item_backups(rec: Any, *, training_root: Path) -> None:
    """Atomically restore all `.bak` backup files for a training tile and remove the backups.

    Algorithm stage: Training Data Browser (Label Validation & Atomic Editor).
    Inputs: rec (_TileRecord-like) with label/annotation/ground_truth paths; training_root (Path).
    Outputs: None (overwrites active label files from `.bak` snapshots and unlinks `.bak` files;
        raises BackupNotFoundError if no `.bak` files exist or InvalidItemIdError on path escape).
    """
    restore_pairs: List[Tuple[Path, Path]] = []
    for target in (rec.label_path, rec.annotation_path, rec.ground_truth_path):
        if target is None:
            continue
        bak = _backup_path_for(target)
        if bak.is_file():
            verify_within_root(training_root, target)
            verify_within_root(training_root, bak)
            restore_pairs.append((target, bak))

    if not restore_pairs:
        raise BackupNotFoundError(f"No .bak backup found for training tile: {rec.item_id}")

    for target, bak in restore_pairs:
        bak_bytes = bak.read_bytes()
        atomic_write_bytes(training_root, target, bak_bytes)
        bak.unlink()


__all__ = [
    "_EXTENDED_GEMINI_CLASSES",
    "_SAFE_PORT_KIND_RE",
    "_VALID_EDGE_SIDES",
    "_backup_path_for",
    "_clamp01",
    "_clean_str",
    "_is_finite_number",
    "atomic_write_bytes",
    "ensure_backup_once",
    "persist_item_labels",
    "restore_item_backups",
    "serialize_external_ports",
    "serialize_gemini_objects",
    "serialize_yolo_boxes",
    "validate_save_payload",
    "verify_within_root",
]
