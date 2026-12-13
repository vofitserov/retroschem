#!/usr/bin/env python3
"""
Build curated real-world external board-edge / numbered-pin connection examples
from Pioneer SX-550, Toshiba SA-725, and Yamaha CR-620 under
`training/external_port_examples/` with pixel-accurate JSON ground truth and
a visual QC overlay mosaic.

Each crop JSON follows the schema:
  {
    "id": "...",
    "brand": "pioneer" | "toshiba" | "yamaha",
    "image": "images/<id>.png",
    "source_schematic": "tests/real_circuits/...",
    "source_crop_xywh": [x, y, w, h],
    "width": w,
    "height": h,
    "ports": [
      {
        "x": float,
        "y": float,
        "radius": float,
        "pin_number": str | null,
        "label": str,
        "edge_side": "T" | "B" | "L" | "R" | "BOARD",
        "kind": "terminal_post" | "boundary_wire"
      }
    ]
  }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "training" / "external_port_examples"


EXAMPLES: List[Dict[str, Any]] = [
    {
        "id": "pioneer_mut_pins_20_26",
        "brand": "pioneer",
        "source_schematic": "tests/real_circuits/360edf-tuner.png",
        "rotate_ccw": 0,
        "crop_xywh": [2400, 2120, 2550, 560],
        "notes": "Pioneer SX-550 Tuner board top dash-dot edge pins: 25 S.MET, 26 MUT, MUT 27, 34 MET, 20 MET, T.P. 31",
        "ports": [
            {"x": 257.0, "y": 279.5, "radius": 10.0, "pin_number": "25", "label": "25 S.MET", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 647.6, "y": 279.1, "radius": 10.6, "pin_number": "26", "label": "26 MUT", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 1367.0, "y": 281.6, "radius": 10.4, "pin_number": "27", "label": "MUT 27", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 1476.6, "y": 279.5, "radius": 10.6, "pin_number": "34", "label": "34 MET", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 1650.4, "y": 281.0, "radius": 10.3, "pin_number": "20", "label": "20 MET", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 2256.9, "y": 284.0, "radius": 10.3, "pin_number": "31", "label": "T.P. 31", "edge_side": "BOARD", "kind": "terminal_post"},
        ],
    },
    {
        "id": "pioneer_af_mut_awm101",
        "brand": "pioneer",
        "source_schematic": "tests/real_circuits/360edf-tuner.png",
        "rotate_ccw": 0,
        "crop_xywh": [5980, 960, 1220, 1140],
        "notes": "Pioneer SX-550 AF MUT ASS'Y AWM-101 full dash-dot module frame with numbered pins 1..10 + lower board edge pins 3, 28",
        "ports": [
            {"x": 126.0, "y": 150.0, "radius": 10.4, "pin_number": "8", "label": "8", "edge_side": "L", "kind": "terminal_post"},
            {"x": 126.2, "y": 200.2, "radius": 10.8, "pin_number": "6", "label": "6", "edge_side": "L", "kind": "terminal_post"},
            {"x": 128.5, "y": 245.5, "radius": 10.8, "pin_number": "4", "label": "4", "edge_side": "L", "kind": "terminal_post"},
            {"x": 127.5, "y": 300.0, "radius": 10.7, "pin_number": "5", "label": "5", "edge_side": "L", "kind": "terminal_post"},
            {"x": 877.5, "y": 91.2, "radius": 9.9, "pin_number": "3", "label": "3", "edge_side": "T", "kind": "terminal_post"},
            {"x": 164.8, "y": 829.1, "radius": 11.2, "pin_number": "2", "label": "2", "edge_side": "B", "kind": "terminal_post"},
            {"x": 285.6, "y": 830.4, "radius": 10.7, "pin_number": "1", "label": "1", "edge_side": "B", "kind": "terminal_post"},
            {"x": 472.4, "y": 831.1, "radius": 10.6, "pin_number": "7", "label": "7", "edge_side": "B", "kind": "terminal_post"},
            {"x": 750.8, "y": 831.7, "radius": 10.8, "pin_number": "10", "label": "10", "edge_side": "B", "kind": "terminal_post"},
            {"x": 965.8, "y": 831.6, "radius": 10.8, "pin_number": "9", "label": "9", "edge_side": "B", "kind": "terminal_post"},
            {"x": 365.5, "y": 1032.8, "radius": 9.7, "pin_number": "3", "label": "3", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 474.6, "y": 1032.4, "radius": 10.6, "pin_number": "28", "label": "28", "edge_side": "BOARD", "kind": "terminal_post"},
        ],
    },
    {
        "id": "pioneer_left_edge_14_19",
        "brand": "pioneer",
        "source_schematic": "tests/real_circuits/360edf-tuner.png",
        "rotate_ccw": 0,
        "crop_xywh": [860, 3420, 820, 1200],
        "notes": "Pioneer SX-550 Mic Preamp left dash-dot board edge pins 15, 17, 16, 14, 19",
        "ports": [
            {"x": 310.0, "y": 147.8, "radius": 10.2, "pin_number": "15", "label": "15", "edge_side": "L", "kind": "terminal_post"},
            {"x": 311.5, "y": 219.0, "radius": 10.5, "pin_number": "17", "label": "17", "edge_side": "L", "kind": "terminal_post"},
            {"x": 312.4, "y": 275.8, "radius": 9.9, "pin_number": "16", "label": "16", "edge_side": "L", "kind": "terminal_post"},
            {"x": 310.9, "y": 907.9, "radius": 10.4, "pin_number": "14", "label": "14", "edge_side": "L", "kind": "terminal_post"},
            {"x": 314.0, "y": 961.1, "radius": 10.4, "pin_number": "19", "label": "19", "edge_side": "L", "kind": "terminal_post"},
        ],
    },
    {
        "id": "pioneer_pwr_edge_35_38",
        "brand": "pioneer",
        "source_schematic": "tests/real_circuits/360edf-tuner.png",
        "rotate_ccw": 0,
        "crop_xywh": [6680, 3720, 1240, 540],
        "notes": "Pioneer SX-550 Power Amp / AF ASS'Y dash-dot edge pins 38, 37, 36, 35 and PSU pin 19",
        "ports": [
            {"x": 184.5, "y": 411.9, "radius": 10.5, "pin_number": "19", "label": "19", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 571.1, "y": 280.4, "radius": 10.4, "pin_number": "38", "label": "38", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 758.4, "y": 278.6, "radius": 10.9, "pin_number": "37", "label": "37", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 1013.7, "y": 277.3, "radius": 10.3, "pin_number": "36", "label": "36", "edge_side": "BOARD", "kind": "terminal_post"},
            {"x": 1105.7, "y": 278.0, "radius": 11.1, "pin_number": "35", "label": "35", "edge_side": "BOARD", "kind": "terminal_post"},
        ],
    },
    {
        "id": "toshiba_ant_j001_300_75_g",
        "brand": "toshiba",
        "source_schematic": "tests/real_circuits/toshiba_sa725_schematic.jpg",
        "rotate_ccw": 0,
        "crop_xywh": [680, 1420, 1240, 1480],
        "notes": "Toshiba SA-725 J001 external antenna terminal strip (300, 300(75), G, AM-EXT) + bold dashed Front End border",
        "ports": [
            {"x": 629.0, "y": 301.0, "radius": 25.5, "pin_number": "300", "label": "300", "edge_side": "L", "kind": "terminal_post"},
            {"x": 630.1, "y": 611.4, "radius": 25.4, "pin_number": "75", "label": "300 (75)", "edge_side": "L", "kind": "terminal_post"},
            {"x": 625.6, "y": 925.0, "radius": 25.5, "pin_number": "G", "label": "G", "edge_side": "L", "kind": "terminal_post"},
            {"x": 626.4, "y": 1233.1, "radius": 25.1, "pin_number": None, "label": "AM-EXT", "edge_side": "L", "kind": "terminal_post"},
        ],
    },
    {
        "id": "toshiba_psu_n901_n904",
        "brand": "toshiba",
        "source_schematic": "tests/real_circuits/toshiba_sa725_schematic.jpg",
        "rotate_ccw": 0,
        "crop_xywh": [9100, 1220, 3300, 800],
        "notes": "Toshiba SA-725 PSU +B_FM / +B_R boundary wires & pilot lamp external rails N901..N904 + dashed enclosure lines",
        "ports": [
            {"x": 52.0, "y": 395.0, "radius": 8.0, "pin_number": None, "label": "+BR", "edge_side": "L", "kind": "boundary_wire"},
            {"x": 270.0, "y": 298.0, "radius": 8.0, "pin_number": None, "label": "+BFM", "edge_side": "BOARD", "kind": "boundary_wire"},
            {"x": 897.5, "y": 395.0, "radius": 10.0, "pin_number": "N901", "label": "N901", "edge_side": "T", "kind": "boundary_wire"},
            {"x": 1525.5, "y": 395.0, "radius": 10.0, "pin_number": "N902", "label": "N902", "edge_side": "T", "kind": "boundary_wire"},
            {"x": 2254.5, "y": 395.0, "radius": 10.0, "pin_number": "N903", "label": "N903", "edge_side": "T", "kind": "boundary_wire"},
            {"x": 2918.0, "y": 395.0, "radius": 10.0, "pin_number": "N904", "label": "N904", "edge_side": "T", "kind": "boundary_wire"},
        ],
    },
    {
        "id": "yamaha_main_right_edge_posts",
        "brand": "yamaha",
        "source_schematic": "tests/real_circuits/yamaha_schematic_2a6e70.jpg",
        "rotate_ccw": 90,
        "crop_xywh": [9400, 4680, 950, 1220],
        "notes": "Yamaha CR-620 MAIN board right edge terminal posts AL, AR, E, E + dashed SW701 gang line",
        "ports": [
            {"x": 555.3, "y": 606.0, "radius": 12.0, "pin_number": None, "label": "AL", "edge_side": "R", "kind": "terminal_post"},
            {"x": 551.6, "y": 1023.7, "radius": 11.7, "pin_number": None, "label": "AR", "edge_side": "R", "kind": "terminal_post"},
            {"x": 552.3, "y": 1080.7, "radius": 12.1, "pin_number": None, "label": "E", "edge_side": "R", "kind": "terminal_post"},
            {"x": 553.1, "y": 1133.8, "radius": 12.3, "pin_number": None, "label": "E", "edge_side": "R", "kind": "terminal_post"},
        ],
    },
    {
        "id": "yamaha_tuner_left_edge_posts",
        "brand": "yamaha",
        "source_schematic": "tests/real_circuits/yamaha_schematic_2a6e70.jpg",
        "rotate_ccw": 90,
        "crop_xywh": [580, 1500, 1040, 1450],
        "notes": "Yamaha CR-620 TUNER 2/6 module with bold dash-dot border, left antenna terminals (300, E, AM) and right edge posts (FM, FM, E, AM)",
        "ports": [
            {"x": 237.7, "y": 796.9, "radius": 11.4, "pin_number": "300", "label": "300", "edge_side": "L", "kind": "terminal_post"},
            {"x": 238.5, "y": 936.5, "radius": 11.1, "pin_number": "300", "label": "300", "edge_side": "L", "kind": "terminal_post"},
            {"x": 240.5, "y": 1072.2, "radius": 11.3, "pin_number": None, "label": "E", "edge_side": "L", "kind": "terminal_post"},
            {"x": 240.1, "y": 1208.5, "radius": 11.2, "pin_number": None, "label": "AM", "edge_side": "L", "kind": "terminal_post"},
            {"x": 880.0, "y": 643.5, "radius": 11.9, "pin_number": None, "label": "FM", "edge_side": "R", "kind": "terminal_post"},
            {"x": 881.0, "y": 794.7, "radius": 11.4, "pin_number": None, "label": "FM", "edge_side": "R", "kind": "terminal_post"},
            {"x": 880.5, "y": 917.3, "radius": 12.0, "pin_number": None, "label": "E", "edge_side": "R", "kind": "terminal_post"},
            {"x": 886.5, "y": 1297.7, "radius": 11.7, "pin_number": None, "label": "AM", "edge_side": "R", "kind": "terminal_post"},
        ],
    },
]


def _load_src(rel_path: str, rotate_ccw: int) -> np.ndarray:
    img = cv2.imread(str(REPO_ROOT / rel_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read {rel_path}")
    if rotate_ccw == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate_ccw == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rotate_ccw == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def main() -> None:
    img_dir = OUT_DIR / "images"
    gt_dir = OUT_DIR / "ground_truth"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    # Remove scratch extra crop if left over from exploration
    extra_tmp = img_dir / "toshiba_inputs_j301_j406.png"
    if extra_tmp.exists():
        extra_tmp.unlink()

    cache: Dict[str, np.ndarray] = {}
    manifest_entries: List[Dict[str, Any]] = []
    qc_cells: List[np.ndarray] = []

    for spec in EXAMPLES:
        key = f"{spec['source_schematic']}:{spec['rotate_ccw']}"
        if key not in cache:
            cache[key] = _load_src(spec["source_schematic"], int(spec["rotate_ccw"]))
        src = cache[key]
        x, y, w, h = spec["crop_xywh"]
        crop = src[y : y + h, x : x + w]
        img_rel = f"images/{spec['id']}.png"
        cv2.imwrite(str(OUT_DIR / img_rel), crop)

        record = {
            "id": spec["id"],
            "brand": spec["brand"],
            "image": img_rel,
            "source_schematic": spec["source_schematic"],
            "source_crop_xywh": [x, y, w, h],
            "width": int(crop.shape[1]),
            "height": int(crop.shape[0]),
            "notes": spec["notes"],
            "ports": spec["ports"],
        }
        gt_rel = f"ground_truth/{spec['id']}.json"
        (OUT_DIR / gt_rel).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        manifest_entries.append({**record, "ground_truth": gt_rel})

        # Render QC cell
        vis = crop.copy()
        for p in spec["ports"]:
            px, py = int(round(p["x"])), int(round(p["y"]))
            rad = max(8, int(round(p.get("radius", 10.0))))
            col = (0, 160, 0) if p["kind"] == "terminal_post" else (220, 80, 0)
            cv2.circle(vis, (px, py), rad + 4, col, 3, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 3, (0, 0, 230), -1)
            tag = f"{p['label']} [{p['edge_side']}]"
            cv2.putText(vis, tag, (px + rad + 6, max(18, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 210), 2, cv2.LINE_AA)
        cw, ch = 640, 440
        sc = min(cw / vis.shape[1], ch / vis.shape[0])
        nw, nh = max(1, int(round(vis.shape[1] * sc))), max(1, int(round(vis.shape[0] * sc)))
        resized = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        cell = np.full((ch + 32, cw, 3), 245, dtype=np.uint8)
        ox, oy = (cw - nw) // 2, 32 + (ch - nh) // 2
        cell[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(cell, f"{spec['id']} ({len(spec['ports'])} ports)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 2, cv2.LINE_AA)
        qc_cells.append(cell)

    manifest = {
        "total_examples": len(manifest_entries),
        "total_ports": sum(len(e["ports"]) for e in manifest_entries),
        "by_brand": {
            b: sum(1 for e in manifest_entries if e["brand"] == b)
            for b in ("pioneer", "toshiba", "yamaha")
        },
        "examples": manifest_entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Assemble 4x2 QC mosaic
    rows = []
    for r in range(0, len(qc_cells), 2):
        row = qc_cells[r : r + 2]
        while len(row) < 2:
            row.append(np.full_like(qc_cells[0], 245))
        rows.append(np.hstack(row))
    mosaic = np.vstack(rows)
    cv2.imwrite(str(OUT_DIR / "qc_external_ports.png"), mosaic)
    print(f"Wrote {manifest['total_examples']} examples ({manifest['total_ports']} ground-truth ports) to {OUT_DIR}")


if __name__ == "__main__":
    main()
