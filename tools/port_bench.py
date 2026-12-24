#!/usr/bin/env python3
"""External-port (terminal post) recall/precision on the hand-labelled examples in training/benchmarks/external_ports.

The golden eval and check set ignore ext_port, so run this whenever port detection changes.
Usage: ./.venv/bin/python tools/port_bench.py
"""
import json, sys, math
from pathlib import Path
sys.path.insert(0, ".")
from backend.models import CVOptions
from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
root = Path("training/benchmarks/external_ports")
m = json.load(open(root / "manifest.json"))
tot = hit = pred_tot = 0
for ex in m["examples"]:
    img = root / ex["image"]
    sch = extract_schematic_from_gif(img.read_bytes(), filename=img.name, options=CVOptions())["schematic"]
    preds = []
    for c in sch.components:
        if c.type == "ext_port" and c.source_bbox:
            x, y, w, h = c.source_bbox
            preds.append((x + w / 2, y + h / 2))
    used = set(); h_ex = 0
    for p in ex["ports"]:
        tol = max(25.0, 2.5 * float(p.get("radius") or 10))
        best = None
        for i, (px, py) in enumerate(preds):
            if i in used: continue
            d = math.hypot(px - p["x"], py - p["y"])
            if d <= tol and (best is None or d < best[0]): best = (d, i)
        if best: used.add(best[1]); h_ex += 1
    tot += len(ex["ports"]); hit += h_ex; pred_tot += len(preds)
    print(f"{ex['id']:34s} gt={len(ex['ports']):2d} hit={h_ex:2d} pred={len(preds):2d}")
print(f"TOTAL recall={hit}/{tot} precision~={hit}/{pred_tot}")
