#!/usr/bin/env python3
"""Debug one transistor-bench tile: per-transistor vision ports, rim touches, chosen orientation, pin nets.

Usage: ./.venv/bin/python tools/transistor_debug.py <tile_id> [<tile_id> ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import transistor_bench as tb  # noqa: E402
from backend.recognition.layout import placement as gt_mod  # noqa: E402

_LOG = []


def _wrap(name):
    orig = getattr(gt_mod, name)

    def f(*a, **k):
        res = orig(*a, **k)
        _LOG.append((name, a, k, res))
        return res

    setattr(gt_mod, name, f)


_wrap("_bind_transistor_pins")


def main() -> int:
    import cv2

    tiles = {g["tile_id"]: g for g in tb.load_gt()}
    for tid in sys.argv[1:]:
        g = tiles[tid]
        img = REPO / g["image_path"]
        h, w = cv2.imread(str(img)).shape[:2]
        _LOG.clear()
        sch, _ = tb.run_pipeline(img)
        gts = [tb.gt_instance(t, w, h) for t in g["transistors"]]
        rows = tb.match_and_score(gts, tb.pred_list(sch), sch, {"tile_id": tid})
        print(f"=== {tid}  scale={sch.image_transform}")
        for name, a, k, res in _LOG:
            el, comp, touches = a[1], a[2], a[3]
            if comp.type not in tb.TX_TYPES:
                continue
            pol = el.polarity
            ev = {
                "vision_type": el.vision_type,
                "arrow_polarity": pol.arrow_polarity if pol is not None else None,
                "arrow_emitter": pol.arrow_emitter if pol is not None else None,
                "arrow_margin": pol.arrow_margin if pol is not None else None,
            }
            print(f" EL {comp.type} rot={comp.rotation} bbox={el.bbox} conf={el.confidence:.2f} pn={el.part_number} "
                  f"ev={ev}")
            for p in el.pins:
                print(f"    port {p.name} ({float(p.x or 0):.0f},{float(p.y or 0):.0f}) conf={float(1.0 if p.conf is None else p.conf):.2f}")
            for t in touches:
                print(f"    touch net={t.net_name} ({t.x:.0f},{t.y:.0f}) kp={t.from_keypoint} port={t.port_name} d={t.dist:.1f}")
            print(f"    assign={res}")
        for r in rows:
            print(f" GT {r['refdes']} {r['gt_type']} sides={r['gt_sides']} at ({r['gt_cx']},{r['gt_cy']}) det={r['detected']}")
            if r["detected"]:
                print(f"    pred {r['pred_type']} {r['pred_rotation']} sides={r['pred_sides']} net_ok={r['net_ok']} "
                      f"wiring={ {k: (v['wired'], v['wire_dirs']) for k, v in r['pin_wiring'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
