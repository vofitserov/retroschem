#!/usr/bin/env python3
"""Greedy one-at-a-time removal of code-side heuristics.

For each candidate (in order) the candidate is switched off ON TOP OF all previously accepted
removals and scored:
  1. deterministic gate: Frozen Golden Eval + check set (training/check_set_v1),
  2. Gemini layout eval on the 20 held-out tiles (only if the deterministic gate passes).
A candidate is accepted only if both gates pass. Results are appended to
tools/ablation_results/greedy_log.jsonl so the run is resumable.

Usage: ./.venv/bin/python tools/greedy_ablate.py [--no-layout] [candidate ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.ablate import _empty, _noop, layout_score, score  # noqa: E402

IC = "backend.vector_decomp.ic_pin_extractor"
FUS = "backend.vision_model.fusion"
LAY = "backend.vector_decomp.layers"


def _keep_bbox(*a: Any, **_k: Any):
    return (False, "R", tuple(int(v) for v in a[1]))


CANDIDATES: Dict[str, List[Tuple[str, str, Callable]]] = {
    # --- op-amp rescues ---
    "tri_opamp_detector": [(LAY, "detect_triangular_opamps", _empty), (IC, "detect_triangular_opamps", _empty)],
    "ic_to_opamp_triangle": [(IC, "has_valid_opamp_triangle", _keep_bbox)],
    "promote_triangular_ic": [(IC, "_promote_triangular_multi_pin_ic", lambda *a, **k: False)],
    "boxed_opamp_to_ic": [(IC, "_maybe_reclassify_boxed_opamp_as_ic", _noop)],
    "mirrored_triangle_pin": [(IC, "_recover_mirrored_triangle_pin", _noop)],
    "nn_opamp_lead_completion": [(IC, "_complete_nn_opamp_leads", lambda *a, **k: a[2])],
    # --- IC rescues / pins ---
    "erased_dip_rescue": [(LAY, "_maybe_rescue_erased_dip_ics", _noop)],
    "legacy_circled_badges": [(IC, "_detect_circled_ic_pin_badges", lambda gray, clean_bin, frame, is_triangle=False: ([], tuple(int(v) for v in frame), None))],
    "legacy_rect_perimeter_leads": [(IC, "_detect_rect_perimeter_leads", _empty), (IC, "_discover_dip_interior_digit_pins", _empty)],
    "hybrid_dip_completion": [(IC, "_nn_dip_needs_hybrid_completion", lambda *a, **k: False)],
    "hybrid_badge_merge": [(IC, "_merge_hybrid_badge_leads", lambda gray, clean_bin, frame, leads, *, is_triangle: frame)],
    "large_badge_refine": [(IC, "_refine_large_nn_badges", _noop)],
    "dip_tb_symmetry": [(IC, "_clean_wide_dip_tb_symmetry", lambda leads, frame, clean_bin: leads)],
    "ic_frame_snap": [(IC, "snap_ic_bbox_to_frame", lambda binary, bbox: tuple(int(v) for v in bbox))],
    "unify_ic_frames": [(IC, "_unify_snapped_ic_frames", _noop)],
    "merge_collinear_ic": [("backend.vision_model.tiler", "merge_collinear_ic_detections", lambda dets, img_w, img_h, max_gap_px=22.0: list(dets))],
    # --- other pixel heuristics ---
    "var_passive_promotion": [("backend.vector_decomp.variable_passive_detector", "detect_variable_passives", lambda *a, **k: {})],
    "cap_plus_pixel": [("backend.vector_decomp.cap_polarity_detector", "detect_capacitor_plus_marks", lambda *a, **k: {})],
    "coil_refine": [(FUS, "refine_coil_ports_and_taps", lambda *a, **k: {})],
    "crystal_gnd_check": [(FUS, "_crystal_has_physical_gnd_lead", lambda binary, bbox, ports: True)],
    "deterministic_ext_posts": [("backend.vector_decomp.external_ports", "_detect_terminal_post_candidates", _empty)],
    "vector_plain_crossings": [(FUS, "_extract_vector_plain_crossings", _empty)],
    "ocr_ghost_filter": [(FUS, "_is_ocr_text_ghost_vision_fp", lambda *a, **k: False)],
    "border_distractor_filter": [(FUS, "_is_border_terminal_distractor", lambda *a, **k: False)],
}

# Tolerances: golden & check set are deterministic; the layout eval is LLM-judged and noisy.
TOL = {"golden": 0.002, "c_f1": 0.003, "n_f1": 0.003, "rare": 0.01, "refdes": 0.005, "value": 0.005}
LAYOUT_TOL = float(json.loads((REPO / "tools/ablation_results/layout_noise.json").read_text())["tolerance"]) \
    if (REPO / "tools/ablation_results/layout_noise.json").exists() else 3.0

IC_PIN_TOL = 4.0

LOG = REPO / "tools/ablation_results/greedy_log.jsonl"


def det_ok(base: Dict[str, Any], cur: Dict[str, Any]) -> Tuple[bool, str]:
    b, c = base["check"], cur["check"]
    checks = [
        ("golden", base["golden_composite"], cur["golden_composite"]),
        ("c_f1", b["component_f1"], c["component_f1"]),
        ("n_f1", b["connection_f1"], c["connection_f1"]),
        ("rare", b["rare_class_f1"], c["rare_class_f1"]),
        ("refdes", b["refdes_exact_match"], c["refdes_exact_match"]),
        ("value", b["value_accuracy"], c["value_accuracy"]),
    ]
    fails = [f"{k} {bv:.4f}->{cv:.4f}" for k, bv, cv in checks if cv < bv - TOL[k]]
    return (not fails), "; ".join(fails)


def main() -> int:
    args = sys.argv[1:]
    use_layout = "--no-layout" not in args
    names = [a for a in args if not a.startswith("--")] or list(CANDIDATES)
    LOG.parent.mkdir(exist_ok=True)

    done: Dict[str, Dict[str, Any]] = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            rec = json.loads(line)
            done[rec["name"]] = rec
    base = done.get("__baseline__")
    if base is None:
        base = {"name": "__baseline__", **score([])}
        if use_layout:
            base["layout"] = json.loads((REPO / "tools/ablation_results/layout_noise.json").read_text())["mean"]
        base.pop("check_per_tile", None)
        LOG.open("a").write(json.dumps(base, default=str) + "\n")

    accepted = [n for n, r in done.items() if r.get("accepted")]
    for name in names:
        if name in done:
            print(f"skip {name} (already {'ACCEPTED' if done[name].get('accepted') else 'rejected'})")
            continue
        spec = [p for a in accepted for p in CANDIDATES[a]] + CANDIDATES[name]
        try:
            cur = score(spec)
        except Exception as e:  # a broken patch counts as rejection
            rec = {"name": name, "accepted": False, "reason": f"error: {e!r}"}
            LOG.open("a").write(json.dumps(rec) + "\n")
            print(f"REJECT {name}: {rec['reason']}", flush=True)
            continue
        cur.pop("check_per_tile", None)
        ok, why = det_ok(base, cur)
        rec: Dict[str, Any] = {"name": name, "with": list(accepted), **cur}
        if ok and use_layout:
            lay = layout_score(f"greedy_{name}", spec)
            rec["layout"] = lay
            drop = base["layout"]["mean_overall_score"] - lay["mean_overall_score"]
            ic_drop = base["layout"]["mean_ic_pin_score"] - lay["mean_ic_pin_score"]
            if drop > LAYOUT_TOL:
                ok, why = False, f"layout overall {base['layout']['mean_overall_score']}->{lay['mean_overall_score']} (tol {LAYOUT_TOL})"
            elif ic_drop > IC_PIN_TOL:
                ok, why = False, f"layout ic_pin {base['layout']['mean_ic_pin_score']}->{lay['mean_ic_pin_score']} (tol {IC_PIN_TOL})"
        rec["accepted"], rec["reason"] = ok, why
        LOG.open("a").write(json.dumps(rec, default=str) + "\n")
        if ok:
            accepted.append(name)
        c = cur["check"]
        print(
            f"{'ACCEPT' if ok else 'REJECT'} {name:28s} gold={cur['golden_composite']} c_f1={c['component_f1']} "
            f"n_f1={c['connection_f1']} rare={c['rare_class_f1']} ref={c['refdes_exact_match']} val={c['value_accuracy']}"
            + (f" layout={rec['layout']['mean_overall_score']}" if 'layout' in rec else "")
            + (f"  [{why}]" if why else ""),
            flush=True,
        )
    print("accepted:", accepted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
