#!/usr/bin/env python3
"""
I/O, hashing, strict zero-leakage guard loading, ProcessPoolExecutor workers, hard-negative
ingestion, post-build dataset auditing, and `data.yaml` emission for `build_symbol_pose.py`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CRYSTAL_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
)
from training.pipeline.config import load_all_exclusions, resolve_data_path as _resolve_data_path
from training.pipeline.golden_eval import load_golden_exclusions
from training.pipeline.utils import sha256_file as _sha256_file
from training.datagen.build_symbol_pose_labels import (
    _box_overlap_min_frac,
    _format_yolo_line,
    _objs_to_yolo_lines,
    _rotate_image_and_objs,
    convert_gt_label_to_objects,
    extract_zoom_crop,
    make_runtime_no_text_gray,
)
from training.datagen.build_symbol_pose_specialists import (
    _draw_specialist_bridge_polar_scene,
    _draw_specialist_crystal_scene,
)
from training.datagen.build_symbol_pose_specialists_ic_coil import (
    _draw_specialist_circled_ic_scene,
    _draw_specialist_long_tapped_coil_scene,
)
from training.datagen.build_symbol_pose_specialists_ports_hn import (
    _draw_erased_badge_and_hard_neg_scene,
    _draw_specialist_extport_var_scene,
)
from training.datagen.build_symbol_pose_specialists_switches import (
    _draw_specialist_switch_socket_scene,
)


# ---------------------------------------------------------------------------
# Hashing & Strict Zero-Leakage Guards
# ---------------------------------------------------------------------------


def _is_rect_blocked(sc: str, xyxy: Sequence[float], blocked_rects: Dict[str, List[Tuple[int, int, int, int]]]) -> bool:
    for br in blocked_rects.get(sc, ()):
        if _box_overlap_min_frac(xyxy, br) > 0.0:
            return True
    return False


def _load_golden_and_port_guards(
    blocked_shas: Set[str],
    blocked_tile_ids: Set[str],
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]],
) -> None:
    golden_excl = load_golden_exclusions()
    blocked_shas.update(golden_excl.get("excluded_image_sha256s") or ())
    blocked_tile_ids.update(golden_excl.get("all_excluded_tile_ids") or ())

    for schem_path, bboxes in (golden_excl.get("exclusion_rects_by_schematic") or {}).items():
        sc = Path(schem_path).stem
        for bx, by, bw, bh in bboxes:
            blocked_rects.setdefault(sc, []).append((int(bx), int(by), int(bx + bw), int(by + bh)))

    gm_path = _resolve_data_path("training/benchmarks/golden/manifest.json")
    if gm_path.is_file():
        gm_data = json.loads(gm_path.read_text(encoding="utf-8"))
        for entry in gm_data.get("tiles", []):
            if entry.get("tile_id"):
                blocked_tile_ids.add(str(entry["tile_id"]))
            if entry.get("image_sha256"):
                blocked_shas.add(str(entry["image_sha256"]))
            ip = entry.get("image_path")
            if ip:
                rp = _resolve_data_path(ip)
                if rp.is_file():
                    blocked_shas.add(_sha256_file(rp))

    # Block all port_bench images by SHA
    ep_man_p = _resolve_data_path("training/benchmarks/external_ports/manifest.json")
    if ep_man_p.is_file():
        ep_man = json.loads(ep_man_p.read_text(encoding="utf-8"))
        for ex in ep_man.get("examples", []):
            ep_img = ep_man_p.parent / ex["image"]
            if ep_img.is_file():
                blocked_shas.add(_sha256_file(ep_img))


def _load_gt_manifest_guards(
    blocked_shas: Set[str],
    blocked_tile_ids: Set[str],
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Dict[str, Any], Set[str], Set[str], Set[str], Set[str]]:
    gt_man_p = _resolve_data_path("training/sources/tile_labels/manifest.json")
    gt_man = json.loads(gt_man_p.read_text(encoding="utf-8"))
    eval_shas: Set[str] = set()
    val_shas: Set[str] = set()
    eval_tile_ids: Set[str] = set()
    val_tile_ids: Set[str] = set()
    for t in gt_man.get("tiles", []):
        sp = t.get("split")
        if sp in ("eval", "val"):
            tid = str(t["tile_id"])
            sha = str(t.get("image_sha256") or "")
            blocked_tile_ids.add(tid)
            if sha:
                blocked_shas.add(sha)
            if sp == "eval":
                eval_tile_ids.add(tid)
                if sha:
                    eval_shas.add(sha)
            else:
                val_tile_ids.add(tid)
                if sha:
                    val_shas.add(sha)
            xyxy = t.get("native_xyxy")
            sc = t.get("schematic_id", "")
            if xyxy and len(xyxy) == 4 and sc:
                blocked_rects.setdefault(sc, []).append(tuple(int(v) for v in xyxy))
    return gt_man, eval_shas, val_shas, eval_tile_ids, val_tile_ids


def _load_coil_bench_guards(
    blocked_shas: Set[str],
    blocked_tile_ids: Set[str],
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Set[str], Set[str], Dict[str, List[Tuple[int, int, int, int]]]]:
    # Track frozen coil_bench exclusions separately so we ALSO exclude coil_bench from `val`
    # (preventing YOLO `best.pt` checkpoint selection from touching ANY coil_bench tile!).
    coil_bench_tile_ids: Set[str] = set()
    coil_bench_shas: Set[str] = set()
    coil_bench_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    cb_man_p = _resolve_data_path("training/benchmarks/coils/manifest.json")
    if not cb_man_p.is_file():
        return coil_bench_tile_ids, coil_bench_shas, coil_bench_rects

    cb_man = json.loads(cb_man_p.read_text(encoding="utf-8"))
    cb_excl = cb_man.get("exclusions") or {}
    for tid in cb_excl.get("all_excluded_tile_ids") or ():
        if tid:
            coil_bench_tile_ids.add(str(tid))
            blocked_tile_ids.add(str(tid))
    cb_excl_shas = cb_excl.get("excluded_image_sha256s") or {}
    sha_iter = cb_excl_shas.keys() if isinstance(cb_excl_shas, dict) else (cb_excl_shas if isinstance(cb_excl_shas, list) else ())
    for sha in sha_iter:
        if sha:
            coil_bench_shas.add(str(sha))
            blocked_shas.add(str(sha))
    for sid, rects in (cb_excl.get("exclusion_rects_by_schematic") or {}).items():
        for bx, by, bw, bh in rects or ():
            r_xyxy = (int(bx), int(by), int(bx + bw), int(by + bh))
            coil_bench_rects.setdefault(str(sid), []).append(r_xyxy)
            blocked_rects.setdefault(str(sid), []).append(r_xyxy)
    for t in cb_man.get("tiles") or ():
        for k in ("tile_id", "source_tile_id"):
            tid = str(t.get(k) or "").strip()
            if tid:
                coil_bench_tile_ids.add(tid)
                blocked_tile_ids.add(tid)
        if t.get("image_sha256"):
            coil_bench_shas.add(str(t["image_sha256"]))
            blocked_shas.add(str(t["image_sha256"]))
        ip = t.get("image_path")
        if ip:
            rp = _resolve_data_path(ip)
            if rp.is_file():
                h_cb = _sha256_file(rp)
                coil_bench_shas.add(h_cb)
                blocked_shas.add(h_cb)
        xyxy = t.get("native_xyxy")
        sid = str(t.get("schematic_id") or "").strip()
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            r_xyxy = tuple(int(v) for v in xyxy)
            coil_bench_rects.setdefault(sid, []).append(r_xyxy)
            blocked_rects.setdefault(sid, []).append(r_xyxy)
    return coil_bench_tile_ids, coil_bench_shas, coil_bench_rects


def _load_switch_bench_guards(
    blocked_shas: Set[str],
    blocked_tile_ids: Set[str],
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Set[str], Set[str], Dict[str, List[Tuple[int, int, int, int]]]]:
    """Load frozen `switch_bench` tile IDs, SHAs, and native rects so BOTH train and val stay 100% blind."""
    sw_tile_ids: Set[str] = set()
    sw_shas: Set[str] = set()
    sw_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    sb_man_p = _resolve_data_path("training/benchmarks/switches/manifest.json")
    if not sb_man_p.is_file():
        return sw_tile_ids, sw_shas, sw_rects

    sb_man = json.loads(sb_man_p.read_text(encoding="utf-8"))
    sb_excl = sb_man.get("exclusions") or {}
    for tid in sb_excl.get("all_excluded_tile_ids") or ():
        if tid:
            sw_tile_ids.add(str(tid))
            blocked_tile_ids.add(str(tid))
    sb_shas = sb_excl.get("excluded_image_sha256s") or {}
    sha_iter = sb_shas.keys() if isinstance(sb_shas, dict) else (sb_shas if isinstance(sb_shas, list) else ())
    for sha in sha_iter:
        if sha:
            sw_shas.add(str(sha))
            blocked_shas.add(str(sha))
    for sid, rects in (sb_excl.get("exclusion_rects_by_schematic") or {}).items():
        for bx, by, bw, bh in rects or ():
            r_xyxy = (int(bx), int(by), int(bx + bw), int(by + bh))
            sw_rects.setdefault(str(sid), []).append(r_xyxy)
            blocked_rects.setdefault(str(sid), []).append(r_xyxy)
    for t in sb_man.get("tiles") or ():
        tid = str(t.get("tile_id") or "").strip()
        if tid:
            sw_tile_ids.add(tid)
            blocked_tile_ids.add(tid)
        if t.get("image_sha256"):
            sw_shas.add(str(t["image_sha256"]))
            blocked_shas.add(str(t["image_sha256"]))
        ip = t.get("image_path")
        if ip:
            rp = _resolve_data_path(ip)
            if rp.is_file():
                h_sb = _sha256_file(rp)
                sw_shas.add(h_sb)
                blocked_shas.add(h_sb)
        xyxy = t.get("native_xyxy")
        sid = str(t.get("schematic_id") or "").strip()
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            r_xyxy = tuple(int(v) for v in xyxy)
            sw_rects.setdefault(sid, []).append(r_xyxy)
            blocked_rects.setdefault(sid, []).append(r_xyxy)
    return sw_tile_ids, sw_shas, sw_rects


def load_strict_leakage_guards() -> Dict[str, Any]:
    blocked_shas: Set[str] = set()
    blocked_tile_ids: Set[str] = set()
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}

    _load_golden_and_port_guards(blocked_shas, blocked_tile_ids, blocked_rects)
    gt_man, eval_shas, val_shas, eval_tile_ids, val_tile_ids = _load_gt_manifest_guards(
        blocked_shas, blocked_tile_ids, blocked_rects
    )

    # Consume unified zero-leakage exclusions (golden_eval + eval20 + ocr_val + frozen coil_bench!)
    all_excl = load_all_exclusions(training_root=REPO_ROOT / "training")
    blocked_tile_ids.update(all_excl.get("excluded_tile_ids") or ())
    blocked_shas.update(all_excl.get("excluded_sha256s") or ())
    for sid, rects in (all_excl.get("exclusion_rects_by_schematic") or {}).items():
        for bx, by, bw, bh in rects or ():
            blocked_rects.setdefault(str(sid), []).append((int(bx), int(by), int(bx + bw), int(by + bh)))

    coil_bench_tile_ids, coil_bench_shas, coil_bench_rects = _load_coil_bench_guards(
        blocked_shas, blocked_tile_ids, blocked_rects
    )
    switch_bench_tile_ids, switch_bench_shas, switch_bench_rects = _load_switch_bench_guards(
        blocked_shas, blocked_tile_ids, blocked_rects
    )

    return {
        "blocked_shas": blocked_shas,
        "blocked_tile_ids": blocked_tile_ids,
        "blocked_rects": blocked_rects,
        "eval_shas": eval_shas,
        "val_shas": val_shas,
        "eval_tile_ids": eval_tile_ids,
        "val_tile_ids": val_tile_ids,
        "coil_bench_tile_ids": coil_bench_tile_ids,
        "coil_bench_shas": coil_bench_shas,
        "coil_bench_rects": coil_bench_rects,
        "switch_bench_tile_ids": switch_bench_tile_ids,
        "switch_bench_shas": switch_bench_shas,
        "switch_bench_rects": switch_bench_rects,
        "gt_manifest": gt_man,
    }


# ---------------------------------------------------------------------------
# ProcessPoolExecutor Workers (top-level for picklability)
# ---------------------------------------------------------------------------

def _worker_specialist(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, kind, img_out, lbl_out = task
    if kind == "crystal":
        img, lines, cids = _draw_specialist_crystal_scene(seed)
    elif kind == "bridge_polar":
        img, lines, cids = _draw_specialist_bridge_polar_scene(seed)
    elif kind == "extport_var":
        img, lines, cids = _draw_specialist_extport_var_scene(seed)
    elif kind == "circled_ic":
        img, lines, cids = _draw_specialist_circled_ic_scene(seed)
    elif kind == "switch_socket":
        img, lines, cids = _draw_specialist_switch_socket_scene(seed)
    else:
        img, lines, cids = _draw_erased_badge_and_hard_neg_scene(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _worker_patched_synth(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    """
    Generate a clean 26-class `synth_dataset.py` scene with ZERO unlabeled-class poisoning:
      - Intercepts `LocalDraw.plus_sign` so EVERY drawn `+` sign emits an exact `22: cap_plus`!
      - Disables unlabeled border terminal pads in `draw_pcb_border_and_distractors`!
    """
    seed, img_out, lbl_out, archetype = task
    import training.datagen.synth.synth_circuits as sd

    captured_plus: List[Tuple[float, float]] = []
    orig_plus = sd.LocalDraw.plus_sign
    orig_border = sd.draw_pcb_border_and_distractors

    def _wrapped_plus(self, lx: float, ly: float, arm: float = 4.5, thickness: int = 2):
        px, py = self.pt(lx, ly)
        captured_plus.append((px, py))
        return orig_plus(self, lx, ly, arm=arm, thickness=thickness)

    def _noop_border(*args, **kwargs):
        return []

    sd.LocalDraw.plus_sign = _wrapped_plus
    sd.draw_pcb_border_and_distractors = _noop_border
    try:
        img, anns = sd.generate_scene(seed, archetype=archetype)
    finally:
        sd.LocalDraw.plus_sign = orig_plus
        sd.draw_pcb_border_and_distractors = orig_border

    H, W = img.shape[:2]
    anns = [a for a in anns if a.class_id != 4]
    lines = sd.format_yolo_pose_lines(anns, W, H)
    cids = [a.class_id for a in anns]
    for px, py in captured_plus:
        if 4.0 <= px <= W - 4.0 and 4.0 <= py <= H - 4.0:
            lines.append(_format_yolo_line(CAP_PLUS_CLASS_ID, px, py, 16.0, 16.0, W, H, [(px, py, 2)]))
            cids.append(CAP_PLUS_CLASS_ID)

    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _worker_coil_specialist(task: Tuple[int, str, str, Optional[str]]) -> Tuple[str, List[int]]:
    """Generate one coil-specialist synthetic scene (2/3/4-pin windings, all 4 rotations,
    2W/3W iron/ferrite/slug/air transformers, ZERO class 4 `transformer`)."""
    seed, img_out, lbl_out, archetype = task
    import training.datagen.synth.synth_circuits as sd

    img, anns = sd.generate_coil_specialist_sample(seed, archetype=archetype, apply_augmentations=True)
    anns = [a for a in anns if a.class_id != 4]
    H, W = img.shape[:2]
    lines = sd.format_yolo_pose_lines(anns, W, H)
    cids = [a.class_id for a in anns]
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def _worker_long_coil_specialist(task: Tuple[int, str, str]) -> Tuple[str, List[int]]:
    seed, img_out, lbl_out = task
    img, lines, cids = _draw_specialist_long_tapped_coil_scene(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


# ---------------------------------------------------------------------------
# Parallel View B (`no_text_gray`) + Zoom Crops Worker for Real tiles_1000_gt
# ---------------------------------------------------------------------------

class _RealTileEmitter:
    """Tracks image/label file writes and source counters for one real tile worker."""

    def __init__(self, img_dir_out: Path, lbl_dir_out: Path) -> None:
        self.img_dir_out = img_dir_out
        self.lbl_dir_out = lbl_dir_out
        self.written = 0
        self.all_cids: List[int] = []
        self.sources: Counter = Counter()

    def emit_link(self, stem: str, src_path: Path, text: str, cids_list: List[int], src_tag: str) -> None:
        dst_i = self.img_dir_out / f"{stem}.png"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src_path.resolve(), dst_i)
        (self.lbl_dir_out / f"{stem}.txt").write_text(text, encoding="utf-8")
        self.written += 1
        self.all_cids.extend(cids_list)
        self.sources[src_tag] += 1

    def emit_img(self, stem: str, im: np.ndarray, text: str, cids_list: List[int], src_tag: str) -> Path:
        dst_i = self.img_dir_out / f"{stem}.png"
        cv2.imwrite(str(dst_i), im, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        (self.lbl_dir_out / f"{stem}.txt").write_text(text, encoding="utf-8")
        self.written += 1
        self.all_cids.extend(cids_list)
        self.sources[src_tag] += 1
        return dst_i


def _maybe_thin_thick_scan(im: np.ndarray) -> np.ndarray:
    """Thin genuine thick-stroke scans (>=42% ink survives 2x2 erosion) so 1px manuals stay crisp."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    ink_m = (g < 140).astype(np.uint8)
    n_ink = int(ink_m.sum())
    if n_ink < 50:
        return im
    eroded = cv2.erode(ink_m, np.ones((2, 2), np.uint8))
    if float(eroded.sum()) / float(n_ink) >= 0.42:
        return cv2.dilate(im, np.ones((2, 2), np.uint8))
    return im


def _emit_rare_oversamples_and_rot_coils(
    emitter: _RealTileEmitter,
    tid: str,
    ip: Path,
    no_txt_path: Path,
    bgr: np.ndarray,
    no_txt: np.ndarray,
    objs: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    lbl_text: str,
    base_cids: List[int],
) -> None:
    """Emit rare-class full-tile oversamples and 90/180/270-deg rigid rotated coil tiles."""
    cls_set: Set[int] = meta["classes"]
    extra_copies = 0
    if CRYSTAL_CLASS_ID in cls_set:
        extra_copies = max(extra_copies, 4)
    if 10 in cls_set or 12 in cls_set or 15 in cls_set:  # njf, nmos, ic (keeps slim Yamaha SIP ICs sharp!)
        extra_copies = max(extra_copies, 3)
    if 7 in cls_set or 14 in cls_set or len(meta["diag_diodes"]) >= 2:  # zener, opamp, bridge
        extra_copies = max(extra_copies, 2)
    if SWITCH_PIN_CLASS_ID in cls_set:
        extra_copies = max(extra_copies, 2)
    if 21 in cls_set or 20 in cls_set or 9 in cls_set:  # varcap, varres, pnp
        extra_copies = max(extra_copies, 1)

    for k in range(extra_copies):
        use_notxt = k % 2 == 1
        src_p = no_txt_path if use_notxt else ip
        emitter.emit_link(f"gt_ov{k}_{tid}", src_p, lbl_text, base_cids, "gt_rare_ov")

    # Rigid rotation (det=+1) preserves screen-space right-hand-rule handedness `b = (d_y, -d_x)`
    # across all 4 orientations (balancing rare R90, 3-pin, and 4-pin real coils to 25/25/25/25%).
    if meta.get("inds"):
        for rot_k in (1, 2, 3):
            src_im = bgr if (rot_k == 2) else no_txt
            r_im, r_objs = _rotate_image_and_objs(src_im, objs, rot_k)
            rH, rW = r_im.shape[:2]
            r_lines = _objs_to_yolo_lines(r_objs, rW, rH)
            emitter.emit_img(
                f"gt_rotcoil_{tid}_r{rot_k}",
                r_im,
                "\n".join(r_lines) + ("\n" if r_lines else ""),
                [o["cid"] for o in r_objs],
                "gt_rot_coil",
            )


def _emit_symbol_zoom_crops(
    emitter: _RealTileEmitter,
    tid: str,
    bgr: np.ndarray,
    no_txt: np.ndarray,
    objs: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    rng: random.Random,
) -> None:
    """Emit multi-scale zoom crops for real crystals, diagonal diode bridges, ICs, ext_ports, and BJTs."""
    # Multi-scale jittered zoom crops around every real train crystal (normal 540..760 AND tight 384..460 -> 20-30% rel size!)
    for ci, cbox in enumerate(meta["crystals"]):
        for zi, cs in enumerate((384, 540, 672, 768)):
            src_im = bgr if (zi % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, cbox, cs, rng)
            if res is None:
                continue
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zxtal_{tid}_{ci}_{zi}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_crystal")

    # Zoomed + 90/180/270-deg rotated crops around real 45-deg diagonal bridge rectifier clusters
    if len(meta["diag_diodes"]) >= 2:
        dx0 = min(b[0] for b in meta["diag_diodes"])
        dy0 = min(b[1] for b in meta["diag_diodes"])
        dx1 = max(b[2] for b in meta["diag_diodes"])
        dy1 = max(b[3] for b in meta["diag_diodes"])
        for ri, rot_k in enumerate((0, 1, 2, 3)):
            cs = rng.choice([576, 672, 768])
            src_im = bgr if (ri % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, (dx0, dy0, dx1, dy1), cs, rng)
            if res is None:
                continue
            c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zbridge_{tid}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_bridge")

    # Zoomed dense `ic_pin` crops (1-2 per IC/opamp tile)
    for ii, ibox in enumerate(meta["ic_boxes"][:2]):
        cs = rng.choice([640, 768])
        src_im = no_txt if rng.random() < 0.55 else bgr
        res = extract_zoom_crop(src_im, objs, ibox, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zic_{tid}_{ii}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ic")

    # Zoomed dense `ext_port` crops (tiles with >= 3 ext_ports, sampled ~55% -> ~180 crisp border-erased + raw port crops!)
    if len(meta["ext_ports"]) >= 3 and rng.random() < 0.55:
        focus = rng.choice(meta["ext_ports"])
        cs = rng.choice([512, 640])
        src_im = no_txt if rng.random() < 0.70 else bgr
        res = extract_zoom_crop(src_im, objs, focus, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zport_{tid}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_port")

    # Zoomed `switch_pin` crops (1-2 multi-scale crops per real switch/socket tile, raw + no_text_gray!)
    if meta.get("switch_pins"):
        sw_boxes = meta["switch_pins"]
        sx0 = min(b[0] for b in sw_boxes)
        sy0 = min(b[1] for b in sw_boxes)
        sx1 = max(b[2] for b in sw_boxes)
        sy1 = max(b[3] for b in sw_boxes)
        for zi, cs in enumerate((512, 672)):
            src_im = bgr if (zi == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, (sx0, sy0, sx1, sy1), cs, rng)
            if res is not None:
                c_im, c_objs = res
                cH, cW = c_im.shape[:2]
                c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
                emitter.emit_img(f"gt_zsw_{tid}_{zi}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_switch")

    # Large-scale zoomed BJT crops (~40% of BJT tiles -> teaches large ~220px transistors like Toshiba Q901!)
    if meta["bjts"] and rng.random() < 0.40:
        focus = rng.choice(meta["bjts"])
        cs = rng.choice([320, 420])
        src_im = no_txt if rng.random() < 0.65 else bgr
        res = extract_zoom_crop(src_im, objs, focus, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zbjt_{tid}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_bjt")


def _emit_inductor_zoom_crops(
    emitter: _RealTileEmitter,
    tid: str,
    bgr: np.ndarray,
    no_txt: np.ndarray,
    objs: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    rng: random.Random,
) -> None:
    """Emit zoomed & rigidly rotated real inductor crops for 4-pin, 3-pin tapped, and general coils."""
    # Rare 4-pin real coils: emit ALL 4 rigid rotations (0/90/180/270) of zoomed crops
    for f4i, f4box in enumerate(meta.get("ind_4pin", [])):
        span_4p = max(f4box[2] - f4box[0], f4box[3] - f4box[1])
        for rot_k in (0, 1, 2, 3):
            cs = max(rng.choice([480, 576, 640]), int(math.ceil(span_4p * 1.25)))
            src_im = bgr if (rot_k % 2 == 0) else no_txt
            res = extract_zoom_crop(src_im, objs, f4box, cs, rng)
            if res is None:
                continue
            c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
            if rot_k in (1, 3):
                c_im = _maybe_thin_thick_scan(c_im)
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zind4p_{tid}_{f4i}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind_4pin")

    # 3-pin tapped real coils (up to 3 per tile, 2 distinct rigid rotations each -> sharp tap1=2, tap2=0!)
    tapped_3p = [b for b in meta.get("ind_tapped", []) if b not in meta.get("ind_4pin", [])]
    for t3i, t3box in enumerate(tapped_3p[:3]):
        span_3p = max(t3box[2] - t3box[0], t3box[3] - t3box[1])
        rots_3p = rng.sample([0, 1, 2, 3], k=2)
        for ri_3, rot_k in enumerate(rots_3p):
            cs = max(rng.choice([480, 608]), int(math.ceil(span_3p * 1.25)))
            src_im = no_txt if (ri_3 % 2 == 0) else bgr
            res = extract_zoom_crop(src_im, objs, t3box, cs, rng)
            if res is not None:
                c_im, c_objs = _rotate_image_and_objs(res[0], res[1], rot_k)
                if ri_3 == 1 and rng.random() < 0.50:
                    c_im = _maybe_thin_thick_scan(c_im)
                cH, cW = c_im.shape[:2]
                c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
                emitter.emit_img(f"gt_zind3p_{tid}_{t3i}_r{rot_k}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind_3pin")

    # General real `ind` crops (up to 2 per tile with real coils)
    for idi, ibox in enumerate(meta.get("inds", [])[:2]):
        span_i = max(ibox[2] - ibox[0], ibox[3] - ibox[1])
        cs = max(rng.choice([480, 608]), int(math.ceil(span_i * 1.25)))
        src_im = no_txt if rng.random() < 0.55 else bgr
        res = extract_zoom_crop(src_im, objs, ibox, cs, rng)
        if res is not None:
            c_im, c_objs = res
            cH, cW = c_im.shape[:2]
            c_lines = _objs_to_yolo_lines(c_objs, cW, cH)
            emitter.emit_img(f"gt_zind_{tid}_{idi}", c_im, "\n".join(c_lines) + "\n", [o["cid"] for o in c_objs], "gt_zoom_ind")


def _worker_real_tile(task: Tuple[Dict[str, Any], str, str, str, bool, int]) -> Dict[str, Any]:
    tile_meta, gt_labels_dir, tiles_img_dir, out_dir_s, is_train, seed = task
    rng = random.Random(seed)
    out_dir = Path(out_dir_s)
    split_sub = "train" if is_train else "val"
    tid = tile_meta["tile_id"]
    lp = Path(gt_labels_dir) / f"{tid}.json"
    ip = Path(tiles_img_dir) / f"{tid}.png"
    if not lp.is_file() or not ip.is_file():
        return {"tid": tid, "written": 0, "cids": []}

    label = json.loads(lp.read_text(encoding="utf-8"))
    bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"tid": tid, "written": 0, "cids": []}
    H, W = bgr.shape[:2]
    gray_for_gt = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    objs, meta = convert_gt_label_to_objects(label, drop_low_conf_bjt=is_train, gray=gray_for_gt)
    yolo_lines = _objs_to_yolo_lines(objs, W, H)
    base_cids = [o["cid"] for o in objs]
    lbl_text = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")

    emitter = _RealTileEmitter(out_dir / "images" / split_sub, out_dir / "labels" / split_sub)

    # 1. View A: RAW text-ful scan
    emitter.emit_link(f"gt_raw_{tid}", ip, lbl_text, base_cids, "gt_raw")

    # 2. View B: Runtime-matched text-erased `no_text_gray`
    no_txt = make_runtime_no_text_gray(bgr, label, objs)
    no_txt_path = emitter.emit_img(f"gt_notxt_{tid}", no_txt, lbl_text, base_cids, "gt_notxt")

    if not is_train:
        return {"tid": tid, "written": emitter.written, "cids": emitter.all_cids, "sources": dict(emitter.sources)}

    # 3-9. Train-only oversampling, rigid coil rotations, and multi-scale symbol/inductor zoom crops
    _emit_rare_oversamples_and_rot_coils(emitter, tid, ip, no_txt_path, bgr, no_txt, objs, meta, lbl_text, base_cids)
    _emit_symbol_zoom_crops(emitter, tid, bgr, no_txt, objs, meta, rng)
    _emit_inductor_zoom_crops(emitter, tid, bgr, no_txt, objs, meta, rng)

    return {"tid": tid, "written": emitter.written, "cids": emitter.all_cids, "sources": dict(emitter.sources)}


# ---------------------------------------------------------------------------
# Hard-Negative Ingestion (Strict Zero-Leakage Check)
# ---------------------------------------------------------------------------

def _collect_v6_empty_hard_negs(
    img_dir: Path,
    lbl_dir: Path,
    collect_fn: Callable[[Path, Optional[Path], List[Path], int], None],
    target: List[Path],
    limit: int,
) -> None:
    if not (img_dir.is_dir() and lbl_dir.is_dir()):
        return
    for p in sorted(img_dir.glob("*")):
        if not p.stem.startswith(("shn_", "mhn_", "hn23_")):
            continue
        lp = lbl_dir / f"{p.stem}.txt"
        if lp.is_file() and lp.read_text(encoding="utf-8").strip():
            continue  # only ingest strictly 0-object hard negatives
        collect_fn(p, None, target, limit)


def _collect_multibrand_hard_negs(
    guards: Dict[str, Any],
    blocked_shas: Set[str],
    blocked_rects: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[List[Path], int]:
    """Collect zero-leakage real multi-brand hard-negative tiles (3D packages, switch tables, legends)."""
    mb_man_p = _resolve_data_path("training/multi_brand_tiles/manifest.json")
    mb_img_dir = _resolve_data_path("training/multi_brand_tiles/images")
    mb_hn_extra: List[Path] = []
    skipped = 0
    if not (mb_man_p.is_file() and mb_img_dir.is_dir()):
        return mb_hn_extra, skipped

    mb_man = json.loads(mb_man_p.read_text(encoding="utf-8"))
    brand_to_sc = {"toshiba": "toshiba_sa725", "pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620"}
    for entry in mb_man.get("tiles", []):
        if not entry.get("hard_negative") or entry.get("split") != "train":
            continue
        tid = str(entry.get("tile_id") or "")
        if tid in guards["blocked_tile_ids"]:
            continue
        br_sc = brand_to_sc.get(str(entry.get("brand") or ""), "")
        if br_sc and all(k in entry for k in ("x", "y", "w", "h")):
            xyxy = (float(entry["x"]), float(entry["y"]), float(entry["x"] + entry["w"]), float(entry["y"] + entry["h"]))
            if _is_rect_blocked(br_sc, xyxy, blocked_rects):
                skipped += 1
                continue
        ip = mb_img_dir / f"{tid}.png"
        if not ip.is_file():
            continue
        sha = _sha256_file(ip)
        if sha in blocked_shas:
            skipped += 1
            continue
        mb_hn_extra.append(ip)
    return mb_hn_extra, skipped


def _write_hard_neg_links_and_crops(
    out_dir: Path,
    kept_train: Sequence[Path],
    kept_val: Sequence[Path],
    mb_hn_extra: Sequence[Path],
) -> int:
    for idx, src in enumerate(kept_train):
        dst_i = out_dir / "images" / "train" / f"hn_v8_tr_{idx:04d}{src.suffix}"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src.resolve(), dst_i)
        (out_dir / "labels" / "train" / f"hn_v8_tr_{idx:04d}.txt").write_text("", encoding="utf-8")

    # Emit 4x oversampled real non-overlapping multi-brand HN tiles + multi-scale crops (kills 3D-package IC/opamp FPs!)
    mb_rng = random.Random(9091)
    mb_emitted = 0
    for idx, src in enumerate(mb_hn_extra):
        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if im is None:
            continue
        mh, mw = im.shape[:2]
        for rep in range(3):
            stem = f"hn_mb_full_{idx:02d}_{rep}"
            dst_i = out_dir / "images" / "train" / f"{stem}{src.suffix}"
            if dst_i.exists() or dst_i.is_symlink():
                dst_i.unlink()
            os.symlink(src.resolve(), dst_i)
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
            mb_emitted += 1
        # 4 random 640-960px crops matching runtime tiled inference scale on left 3D packages!
        for ci in range(4):
            cs = min(mb_rng.choice([640, 768, 896]), min(mw, mh))
            if cs < 256:
                continue
            cx0 = mb_rng.randint(0, max(0, mw - cs))
            cy0 = mb_rng.randint(0, max(0, mh - cs))
            crop = im[cy0 : cy0 + cs, cx0 : cx0 + cs]
            stem = f"hn_mb_crop_{idx:02d}_{ci}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), crop, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
            mb_emitted += 1

    for idx, src in enumerate(kept_val):
        dst_i = out_dir / "images" / "val" / f"hn_v8_va_{idx:04d}{src.suffix}"
        if dst_i.exists() or dst_i.is_symlink():
            dst_i.unlink()
        os.symlink(src.resolve(), dst_i)
        (out_dir / "labels" / "val" / f"hn_v8_va_{idx:04d}.txt").write_text("", encoding="utf-8")

    return mb_emitted


def ingest_hard_negatives(
    out_dir: Path,
    guards: Dict[str, Any],
    *,
    max_train_hn: int = 240,
    max_val_hn: int = 20,
) -> Dict[str, int]:
    blocked_shas = guards["blocked_shas"]
    blocked_rects = guards["blocked_rects"]
    seen_shas: Set[str] = set()
    kept_train: List[Path] = []
    kept_val: List[Path] = []
    skipped_leak = 0

    def _check_and_collect(img_p: Path, meta_p: Optional[Path], target: List[Path], limit: int) -> None:
        nonlocal skipped_leak
        if len(target) >= limit or not img_p.is_file():
            return
        sha = _sha256_file(img_p)
        if sha in blocked_shas:
            skipped_leak += 1
            return
        if sha in seen_shas:
            return
        if meta_p is not None and meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                sc = Path(str(m.get("source_schematic") or m.get("schematic_id") or "")).stem
                bb = m.get("source_crop_bbox") or m.get("bbox")
                if sc and bb and len(bb) == 4:
                    xyxy = (float(bb[0]), float(bb[1]), float(bb[0] + bb[2]), float(bb[1] + bb[3]))
                    if _is_rect_blocked(sc, xyxy, blocked_rects):
                        skipped_leak += 1
                        return
            except Exception:
                pass
        seen_shas.add(sha)
        target.append(img_p)

    # 1. Staged real hard negatives (`self_improve_staging/hard_negatives/`)
    staged_hn = _resolve_data_path("training/staging/hard_negatives")
    if staged_hn.is_dir():
        for p in sorted(staged_hn.glob("*.png")):
            _check_and_collect(p, p.with_suffix(".json"), kept_train, max_train_hn)

    # 2. Pure empty hard negatives from `dataset_v6` (`shn_*`, `mhn_*`, `hn23_*`)
    _collect_v6_empty_hard_negs(
        _resolve_data_path("training/dataset_v6/images/train"),
        _resolve_data_path("training/dataset_v6/labels/train"),
        _check_and_collect,
        kept_train,
        max_train_hn,
    )
    _collect_v6_empty_hard_negs(
        _resolve_data_path("training/dataset_v6/images/val"),
        _resolve_data_path("training/dataset_v6/labels/val"),
        _check_and_collect,
        kept_val,
        max_val_hn,
    )

    # 2b. Zero-leakage real multi-brand hard-negative tiles
    mb_hn_extra, mb_skipped = _collect_multibrand_hard_negs(guards, blocked_shas, blocked_rects)
    skipped_leak += mb_skipped
    mb_emitted = _write_hard_neg_links_and_crops(out_dir, kept_train, kept_val, mb_hn_extra)

    return {"train_hn": len(kept_train) + mb_emitted, "mb_hn_tiles": len(mb_hn_extra), "val_hn": len(kept_val), "skipped_leak": skipped_leak}


# ---------------------------------------------------------------------------
# Post-Build Zero-Leakage & Format Verification + data.yaml Writer
# ---------------------------------------------------------------------------

def _audit_split_labels(
    out_dir: Path,
    sp: str,
    blocked_shas: Set[str],
    val_blocked_shas: Set[str],
    errors: List[str],
    cls_counts: Counter,
    ind_pin_counts: Counter,
    ind_rot_counts: Counter,
) -> Tuple[int, int, int, int, int]:
    """Audit all images and YOLO pose labels in one dataset split (`train` or `val`)."""
    img_dir = out_dir / "images" / sp
    lbl_dir = out_dir / "labels" / sp
    imgs = sorted(img_dir.glob("*"))
    empty_cnt = 0
    train_leak = 0
    val_leak = 0
    bad_lines = 0

    for ip in imgs:
        if not ip.exists():
            errors.append(f"Broken image symlink: {ip}")
            continue
        sha = _sha256_file(ip)
        if sp == "train" and sha in blocked_shas:
            train_leak += 1
            errors.append(f"LEAKAGE in train: {ip.name}")
        if sp == "val" and sha in val_blocked_shas:
            val_leak += 1
            errors.append(f"EVAL/COIL_BENCH LEAKAGE in val: {ip.name}")
        lp = lbl_dir / f"{ip.stem}.txt"
        if not lp.is_file():
            errors.append(f"Missing label file: {lp}")
            continue
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_cnt += 1
            continue
        for ln in lines:
            toks = ln.split()
            if len(toks) != 5 + NUM_KEYPOINTS * KPT_DIMS:
                bad_lines += 1
                continue
            cid = int(toks[0])
            if not (0 <= cid < NUM_CLASSES):
                bad_lines += 1
                continue
            vals = [float(x) for x in toks[1:]]
            if any(math.isnan(v) or math.isinf(v) for v in vals):
                bad_lines += 1
                continue
            cls_counts[cid] += 1
            if cid == 3:
                # Audit ind pin-count (2/3/4) & 4-way orientation distribution
                vis = [int(round(vals[4 + 3 * k + 2])) for k in range(NUM_KEYPOINTS)]
                n_vis = sum(1 for v in vis if v > 0)
                ind_pin_counts[n_vis] += 1
                if vis[0] > 0 and vis[1] > 0:
                    dx = vals[4 + 3] - vals[4 + 0]
                    dy = vals[4 + 4] - vals[4 + 1]
                    if abs(dx) >= abs(dy):
                        rot = "R270" if dx >= 0.0 else "R90"
                    else:
                        rot = "R0" if dy >= 0.0 else "R180"
                    ind_rot_counts[rot] += 1
    return len(imgs), empty_cnt, train_leak, val_leak, bad_lines


def verify_dataset_v8(out_dir: Path, guards: Dict[str, Any]) -> Dict[str, Any]:
    blocked_shas = guards["blocked_shas"]
    eval_shas = guards["eval_shas"]
    coil_bench_shas = guards.get("coil_bench_shas") or set()
    switch_bench_shas = guards.get("switch_bench_shas") or set()
    val_blocked_shas = eval_shas | coil_bench_shas | switch_bench_shas

    errors: List[str] = []
    train_leak_hits = 0
    val_eval_leak_hits = 0
    bad_lines = 0
    cls_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    ind_pin_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    ind_rot_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    img_counts: Dict[str, int] = {"train": 0, "val": 0}
    empty_counts: Dict[str, int] = {"train": 0, "val": 0}

    for sp in ("train", "val"):
        n_imgs, n_empty, t_leak, v_leak, b_lines = _audit_split_labels(
            out_dir, sp, blocked_shas, val_blocked_shas, errors,
            cls_counts[sp], ind_pin_counts[sp], ind_rot_counts[sp],
        )
        img_counts[sp] = n_imgs
        empty_counts[sp] = n_empty
        train_leak_hits += t_leak
        val_eval_leak_hits += v_leak
        bad_lines += b_lines

    if cls_counts["train"][4] != 0 or cls_counts["val"][4] != 0:
        errors.append(
            f"Retired class 4 (transformer) MUST have 0 lines, got train={cls_counts['train'][4]} val={cls_counts['val'][4]}"
        )

    passed = (
        train_leak_hits == 0
        and val_eval_leak_hits == 0
        and bad_lines == 0
        and cls_counts["train"][4] == 0
        and cls_counts["val"][4] == 0
        and len(errors) == 0
    )
    return {
        "passed": passed,
        "train_images": img_counts["train"],
        "val_images": img_counts["val"],
        "train_empty_images": empty_counts["train"],
        "val_empty_images": empty_counts["val"],
        "train_leak_hits": train_leak_hits,
        "val_eval_leak_hits": val_eval_leak_hits,
        "bad_label_lines": bad_lines,
        "errors": errors[:20],
        "class_counts_train": {str(i): int(cls_counts["train"][i]) for i in range(NUM_CLASSES)},
        "class_counts_val": {str(i): int(cls_counts["val"][i]) for i in range(NUM_CLASSES)},
        "ind_pin_counts_train": {str(k): int(v) for k, v in sorted(ind_pin_counts["train"].items())},
        "ind_pin_counts_val": {str(k): int(v) for k, v in sorted(ind_pin_counts["val"].items())},
        "ind_rot_counts_train": dict(sorted(ind_rot_counts["train"].items())),
        "ind_rot_counts_val": dict(sorted(ind_rot_counts["val"].items())),
    }


def write_data_yaml(out_dir: Path) -> Path:
    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for i, nm in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {i}: {nm}")
    out_p = out_dir / "data.yaml"
    out_p.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return out_p
