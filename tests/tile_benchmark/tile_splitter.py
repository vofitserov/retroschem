"""
Split a large vintage service-manual schematic into multiple overlapping small tiles
(each covering ~10-15 complete analog elements) and save cropped PNG tiles + manifest.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class TileSpec:
    tile_id: str
    name: str
    x: float  # normalized [0..1]
    y: float
    w: float
    h: float


# 12 overlapping subcircuit tiles covering ~10-15 complete analog elements each on the
# 9527x6806 Pioneer SX-550 HG schematic (tests/real_circuits/360edf-tuner.png).
PIONEER_SX550_TILES: List[TileSpec] = [
    TileSpec("tile_01_mic_preamp", "Mic Preamp (2SC1312)", 0.118, 0.545, 0.075, 0.095),
    TileSpec("tile_02_rf_jfet", "RF Input & JFET Amp (2SK55 / T1)", 0.105, 0.220, 0.090, 0.085),
    TileSpec("tile_03_rf_mixer", "RF Mixer & IF Out (2SC535 / T3)", 0.165, 0.215, 0.095, 0.095),
    TileSpec("tile_04_rf_local_osc", "RF Local Oscillator (2SC461)", 0.138, 0.300, 0.095, 0.095),
    TileSpec("tile_05_fm_if_disc", "FM IF Discriminator Transformer", 0.310, 0.355, 0.095, 0.105),
    TileSpec("tile_06_mpx_stereo_drv", "FM Stereo Indicator Driver (2SC945)", 0.475, 0.350, 0.095, 0.125),
    TileSpec("tile_07_mpx_audio_buf", "MPX Audio Buffer (2SA725 x2)", 0.420, 0.460, 0.100, 0.100),
    TileSpec("tile_08_af_muting", "AF Muting Ass'y (AWM-101)", 0.640, 0.165, 0.105, 0.115),
    TileSpec("tile_09_phono_eq_rch", "Phono Equalizer R-Ch (TA7136P)", 0.115, 0.700, 0.115, 0.078),
    TileSpec("tile_10_tone_controls", "Tone Control Network (Treble/Bass)", 0.610, 0.310, 0.085, 0.125),
    TileSpec("tile_11_pwr_diff_pair", "Power Amp Input Diff Pair (2SA798)", 0.680, 0.315, 0.095, 0.115),
    TileSpec("tile_12_psu_reg", "Regulated PSU (WZ-140 / 2SD313)", 0.615, 0.710, 0.095, 0.115),
]


def build_overlapping_grid_tiles(
    cols: int = 5,
    rows: int = 3,
    overlap: float = 0.22,
    margin: Tuple[float, float, float, float] = (0.04, 0.08, 0.96, 0.98),
) -> List[TileSpec]:
    """Generate uniform overlapping grid tiles for arbitrary large schematics."""
    x0, y0, x1, y1 = margin
    span_w = x1 - x0
    span_h = y1 - y0
    step_w = span_w / (cols - overlap * (cols - 1))
    step_h = span_h / (rows - overlap * (rows - 1))
    stride_w = step_w * (1.0 - overlap)
    stride_h = step_h * (1.0 - overlap)

    tiles: List[TileSpec] = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
            tx = min(x1 - step_w, x0 + c * stride_w)
            ty = min(y1 - step_h, y0 + r * stride_h)
            tiles.append(TileSpec(f"grid_r{r+1}_c{c+1}", f"Grid Tile R{r+1}C{c+1}", tx, ty, step_w, step_h))
            idx += 1
    return tiles


def split_schematic_into_tiles(
    source_image: Path,
    output_dir: Path,
    tiles: Optional[List[TileSpec]] = None,
    upscale_min_width: int = 640,
) -> List[dict]:
    """
    Crop overlapping tiles from source_image, save both native and upscaled PNGs
    (upscaled PNGs help both Gemini Vision and local OCR read tiny service-manual text),
    and render a visual overview map showing all overlapping tile boxes.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(source_image).convert("RGB")
    iw, ih = im.size
    specs = tiles or PIONEER_SX550_TILES

    manifest = []
    overview = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    colors = [
        (45, 166, 245), (191, 212, 45), (153, 211, 52), (250, 165, 96),
        (252, 132, 192), (113, 113, 248),
    ]

    for idx, spec in enumerate(specs):
        px0 = max(0, min(iw - 2, int(round(spec.x * iw))))
        py0 = max(0, min(ih - 2, int(round(spec.y * ih))))
        px1 = max(px0 + 2, min(iw, int(round((spec.x + spec.w) * iw))))
        py1 = max(py0 + 2, min(ih, int(round((spec.y + spec.h) * ih))))

        crop = im.crop((px0, py0, px1, py1))
        cw, ch = crop.size
        native_path = output_dir / f"{spec.tile_id}_native.png"
        crop.save(native_path, format="PNG")

        # Save clean tile PNG (only upscale if smaller than upscale_min_width; for hi-res
        # scans like 9527x6806, native tiles are already 700-1100px crisp!)
        scale = max(1.0, upscale_min_width / float(max(cw, ch)))
        if scale > 1.02:
            up_w, up_h = int(round(cw * scale)), int(round(ch * scale))
            up_img = crop.resize((up_w, up_h), Image.Resampling.BICUBIC)
        else:
            scale = 1.0
            up_img = crop
        gemini_path = output_dir / f"{spec.tile_id}.png"
        up_img.save(gemini_path, format="PNG")

        col = colors[idx % len(colors)]
        thickness = max(2, int(round(iw / 1200.0)))
        font_scale = max(0.38, iw / 2600.0)
        cv2.rectangle(overview, (px0, py0), (px1, py1), col, thickness)
        cv2.putText(
            overview,
            spec.tile_id.replace("tile_", "T"),
            (px0 + 6, max(24, py0 + int(32 * font_scale))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            col,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

        manifest.append({
            **asdict(spec),
            "source_image": str(source_image),
            "pixel_bbox": [px0, py0, px1 - px0, py1 - py0],
            "native_path": str(native_path),
            "image_path": str(gemini_path),
            "upscale_factor": round(scale, 2),
        })

    # Save overview capped at 2400px wide for fast visual review
    if iw > 2400:
        ov_scale = 2400.0 / iw
        overview = cv2.resize(overview, (2400, int(round(ih * ov_scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_dir / "tiles_overview.png"), overview)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    src = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else repo_root / "tests" / "real_circuits" / "360edf-tuner.png"
    )
    out = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / "tiles_sx550_hires")
    items = split_schematic_into_tiles(src, out)
    print(f"Generated {len(items)} overlapping tiles in {out}")
    for it in items:
        print(f"  {it['tile_id']:24s} native={it['pixel_bbox'][2]}x{it['pixel_bbox'][3]} -> {it['image_path']}")
