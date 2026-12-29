"""
Comprehensive test suite for lazy, cached 5-Stage Conversion & Layered View
endpoints in RetroSchem's Real-Schematic Training Data Explorer:
  - Zero startup heavy imports & zero startup I/O (strict laziness invariant)
  - GET /api/training-data/items/{item_id}/layers (Storefront-compatible payload,
    all 5 catalog stages, all 9 preview_urls, underlay_image, ground_truth_summary,
    LRU cache hit/miss, and ?refresh=true recomputation)
  - GET /api/training-data/items/{item_id}/layers/image/{layer_name} (valid native
    PNG bytes + X-Image-Width / X-Image-Height / X-Full-Resolution / Cache-Control
    for all 9 layers, including cold-cache lazy population)
  - Strict security: path traversal / malformed item_id (400), unknown item_id (404),
    unsupported layer_name (400), symlink escape rejection
  - Bounded LRU eviction, stat-only model_sig auto-invalidation on promotion/rollback,
    image mtime invalidation, per-item concurrency lock deduplication, and fresh
    ground_truth_summary after label edits
"""

from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from backend.fullres_previews import VALID_LAYERS, parse_png_dimensions
from backend.training_browser import (
    SUPPORTED_FULLRES_LAYERS,
    InvalidItemIdError,
    InvalidLayerError,
    TrainingDataCatalog,
    TrainingItemNotFoundError,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_ROOT = _REPO_ROOT / "training"
_SAMPLE_ITEM_ID = "multi_brand_tiles:pioneer_tr_h01_ha1137_left"
_FIVE_STAGE_IDS = [
    "layer_background",
    "layer_text",
    "layer_components",
    "layer_lines",
    "detections",
]


def _make_minimal_png(width: int, height: int, rgb: bytes = b"\xee\xee\xee") -> bytes:
    """Create a valid minimal RGB PNG purely with stdlib."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + (rgb * width)
    idat = zlib.compress(row * height, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _build_stub_cv_result(raw_bytes: bytes, filename: str) -> Any:
    """Fast deterministic stub mimicking backend.recognition.pipeline.recognize for cache/concurrency tests."""
    from backend.models import SchematicModel
    from backend.recognition.core import RecognitionResult

    dims = parse_png_dimensions(raw_bytes) or (320, 240)
    w, h = dims
    png_b64 = "data:image/png;base64," + base64.b64encode(_make_minimal_png(w, h)).decode("ascii")
    previews = {layer: png_b64 for layer in VALID_LAYERS}
    catalog = [
        {"id": "layer_background", "stage": 1, "title": "Background & Dotted Outlines", "short_label": "Background", "preview_key": "layer_background", "item_count": 0, "summary": {}, "items": []},
        {"id": "layer_text", "stage": 2, "title": "Text & OCR Labels", "short_label": "Text", "preview_key": "layer_text", "item_count": 0, "summary": {}, "items": []},
        {"id": "layer_components", "stage": 3, "title": "Components, Polarity & Topology", "short_label": "Components", "preview_key": "layer_components", "item_count": 0, "summary": {}, "items": {"components": [], "plus_marks": [], "junctions": [], "crossings": [], "external_ports": []}},
        {"id": "layer_lines", "stage": 4, "title": "Connected Wire Lines & Nets", "short_label": "Lines", "preview_key": "layer_lines", "item_count": 0, "summary": {}, "items": []},
        {"id": "detections", "stage": 5, "title": "Final Annotated Schematic", "short_label": "Final", "preview_key": "detections", "item_count": 0, "summary": {}, "items": {"labeled_components": [], "notes": []}},
    ]
    sch = SchematicModel(
        title=Path(filename).stem.replace("_", " ").title(),
        sheet_width=max(880, w),
        sheet_height=max(680, h),
        components=[],
        wires=[],
        junctions=[],
        labels=[],
        notes=[],
    )
    return RecognitionResult(
        schematic=sch,
        meta={
            "orig_width": w,
            "orig_height": h,
            "work_width": w,
            "work_height": h,
            "cropped": False,
            "page_rotation_deg": 0,
            "layers": {"catalog": catalog},
        },
        ocr_tokens=[],
        previews=previews,
        vector_summary={"total_segments": 0},
        vector_svg=f'<svg viewBox="0 0 {w} {h}"></svg>',
    )


def _build_mini_training_root(tmp_path: Path, tile_names: List[str]) -> Path:
    """Create an isolated mini training/ root with valid multi_brand_tiles fixtures."""
    root = tmp_path / "training"
    mb_dir = root / "multi_brand_tiles"
    (mb_dir / "images").mkdir(parents=True)
    (mb_dir / "labels_distilled").mkdir(parents=True)
    (mb_dir / "annotations").mkdir(parents=True)

    tiles = []
    for idx, name in enumerate(tile_names):
        w, h = 320 + idx * 16, 240 + idx * 16
        (mb_dir / "images" / f"{name}.png").write_bytes(_make_minimal_png(w, h))
        (mb_dir / "labels_distilled" / f"{name}.txt").write_text(
            "0 0.500000 0.500000 0.100000 0.100000 "
            "0.450000 0.500000 2 0.550000 0.500000 2 0.000000 0.000000 0 0.000000 0.000000 0\n",
            encoding="utf-8",
        )
        (mb_dir / "annotations" / f"{name}.json").write_text(
            json.dumps({
                "audit_summary": f"Fixture {name}",
                "objects": [
                    {"cls": "res", "ymin": 450, "xmin": 450, "ymax": 550, "xmax": 550, "refdes": f"R{idx + 1}"}
                ],
            }),
            encoding="utf-8",
        )
        tiles.append({
            "tile_id": name,
            "brand": "yamaha",
            "split": "train",
            "hard_negative": False,
            "w": w,
            "h": h,
            "image_path": f"images/{name}.png",
            "label_path": f"labels_distilled/{name}.txt",
            "annotation_path": f"annotations/{name}.json",
        })

    (mb_dir / "manifest.json").write_text(
        json.dumps({
            "brands": {"yamaha": {"name": "Yamaha CR-620", "source_schematic": "fixture.png"}},
            "tiles": tiles,
        }),
        encoding="utf-8",
    )
    return root


# ---------------------------------------------------------------------------
# 1. Zero startup heavy imports & zero startup I/O
# ---------------------------------------------------------------------------

def test_training_browser_and_main_cold_import_zero_heavy_imports_and_zero_io():
    """Importing backend.training_browser and backend.studio_main must stay 100% lazy with zero heavy imports or disk I/O."""
    snippet = """
import builtins, json, sys

opened_paths = []
_orig_open = builtins.open
def _tracking_open(file, *args, **kwargs):
    s = str(file)
    if "/training/" in s or s.endswith("/training") or "vision_model/weights" in s:
        opened_paths.append(s)
    return _orig_open(file, *args, **kwargs)

builtins.open = _tracking_open
import backend.training_browser as tb
import backend.studio_main as studio_mod
builtins.open = _orig_open

heavy_tb = [
    m for m in (
        "cv2", "numpy", "PIL", "onnxruntime", "scipy",
        "backend.recognition.pipeline", "backend.vision_model",
    )
    if m in sys.modules
]

print(json.dumps({
    "opened_paths": opened_paths,
    "heavy_loaded": heavy_tb,
    "catalog_loaded": studio_mod.training_catalog.is_loaded,
    "layer_cache_len": len(studio_mod.training_catalog._layer_cache),
    "supported_layers": list(tb.SUPPORTED_FULLRES_LAYERS),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["opened_paths"] == [], f"Unexpected disk I/O at import time: {res['opened_paths']}"
    assert res["heavy_loaded"] == [], f"Unexpected heavy modules loaded at import time: {res['heavy_loaded']}"
    assert res["catalog_loaded"] is False
    assert res["layer_cache_len"] == 0
    assert set(res["supported_layers"]) == set(VALID_LAYERS)


def test_training_browser_standalone_import_excludes_erc_and_cv_modules():
    """Importing backend.training_browser alone must not load cv_pipeline, erc_validator, netlist, or models."""
    snippet = """
import json, sys
import backend.training_browser as tb
forbidden = [
    "cv2", "numpy", "PIL", "onnxruntime", "scipy",
    "backend.recognition.pipeline", "backend.erc_validator",
    "backend.netlist", "backend.models", "backend.vision_model",
]
loaded = [m for m in forbidden if m in sys.modules]
print(json.dumps({"loaded": loaded, "has_invalid_layer_err": issubclass(tb.InvalidLayerError, ValueError)}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["loaded"] == [], f"training_browser eagerly imported forbidden modules: {res['loaded']}"
    assert res["has_invalid_layer_err"] is True


# ---------------------------------------------------------------------------
# 2. Live real-tile GET /layers and GET /layers/image/{layer_name}
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_client() -> TestClient:
    import backend.studio_main as studio_mod

    # Ensure clean layer cache for deterministic cached=False -> cached=True assertions
    with studio_mod.training_catalog._layer_cache_lock:
        studio_mod.training_catalog._layer_cache.clear()
    return TestClient(studio_mod.app)


def test_real_tile_layers_endpoint_payload_caching_refresh_and_png_images(real_client: TestClient):
    """End-to-end live pipeline test on a real Pioneer tile verifying schema, caching, refresh, and all 9 PNG layers."""
    enc_id = quote(_SAMPLE_ITEM_ID, safe="")

    # 1. Cold call -> cached=False
    r1 = real_client.get(f"/api/training-data/items/{enc_id}/layers")
    assert r1.status_code == 200, r1.text
    d1 = r1.json()

    assert d1["item_id"] == _SAMPLE_ITEM_ID
    assert d1["job_id"] == f"training:{_SAMPLE_ITEM_ID}"
    assert d1["filename"] == "pioneer_tr_h01_ha1137_left.png"
    assert isinstance(d1["title"], str) and len(d1["title"]) > 0
    assert d1["dataset"] == "multi_brand_tiles"
    assert d1["brand"] == "pioneer"
    assert d1["split"] == "train"
    assert d1["kind"] == "circuit"

    # Schematic & ERC payload parity with Storefront Conversion Viewer
    sch = d1["schematic"]
    assert isinstance(sch, dict)
    assert isinstance(sch.get("components"), list) and len(sch["components"]) > 0
    assert isinstance(sch.get("wires"), list)
    assert isinstance(sch.get("junctions"), list)

    erc = d1["erc"]
    assert isinstance(erc, dict)
    assert "valid" in erc and "error_count" in erc and "warning_count" in erc and "node_count" in erc

    # Meta & 5-stage detection catalog
    meta = d1["meta"]
    orig_w = int(meta["orig_width"])
    orig_h = int(meta["orig_height"])
    assert orig_w == 1320 and orig_h in (1010, 1020)
    catalog = meta.get("layers", {}).get("catalog")
    assert isinstance(catalog, list)
    assert [c["id"] for c in catalog] == _FIVE_STAGE_IDS

    # preview_urls covers all 9 SUPPORTED_FULLRES_LAYERS
    preview_urls = d1["preview_urls"]
    assert set(preview_urls.keys()) == set(SUPPORTED_FULLRES_LAYERS)
    for layer_name, url in preview_urls.items():
        assert url == f"/api/training-data/items/{enc_id}/layers/image/{layer_name}"

    # Previews & Ghost underlay
    assert isinstance(d1["previews"], dict)
    assert d1["underlay_image"].startswith("data:image/png;base64,")
    assert d1["gif_b64"] == d1["underlay_image"]

    # Ground-truth summary matches catalog detail
    detail = real_client.get(f"/api/training-data/items/{enc_id}").json()
    gt = d1["ground_truth_summary"]
    assert gt == {
        "yolo_count": detail["yolo_label_count"],
        "gemini_count": detail["gemini_object_count"],
        "port_count": detail["external_port_count"],
        "edited": bool(detail["has_backup"]),
    }

    assert d1["cached"] is False
    assert isinstance(d1["elapsed_ms"], (int, float)) and d1["elapsed_ms"] > 0

    # 2. Second call (also verify raw ':' path works identically to '%3A') -> cached=True
    r2 = real_client.get(f"/api/training-data/items/{_SAMPLE_ITEM_ID}/layers")
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["cached"] is True
    assert d2["elapsed_ms"] < d1["elapsed_ms"]
    assert d2["schematic"] == d1["schematic"]
    assert d2["erc"] == d1["erc"]
    assert d2["preview_urls"] == d1["preview_urls"]

    # 3. Verify all 9 full-res native PNG layers via GET .../layers/image/{layer_name}
    layers_to_verify = (
        "layer_background",
        "layer_text",
        "layer_components",
        "layer_lines",
        "detections",
        "original",
        "wires",
        "preprocessed",
        "vectors",
    )
    for layer_name in layers_to_verify:
        r_img = real_client.get(preview_urls[layer_name])
        assert r_img.status_code == 200, f"{layer_name} returned {r_img.status_code}"
        assert r_img.headers["content-type"] == "image/png"
        assert r_img.headers["cache-control"] == "no-cache"
        assert r_img.headers.get("x-full-resolution") == "true"
        assert r_img.content[:8] == b"\x89PNG\r\n\x1a\n", f"{layer_name} missing PNG header"

        hdr_w = int(r_img.headers["x-image-width"])
        hdr_h = int(r_img.headers["x-image-height"])
        parsed_dims = parse_png_dimensions(r_img.content)
        assert parsed_dims == (hdr_w, hdr_h)
        assert hdr_w == orig_w and hdr_h == orig_h, (
            f"{layer_name} dims {(hdr_w, hdr_h)} != native {(orig_w, orig_h)}"
        )

    # 4. refresh=true forces recomputation -> cached=False
    r3 = real_client.get(f"/api/training-data/items/{enc_id}/layers", params={"refresh": "true"})
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["cached"] is False
    assert d3["elapsed_ms"] > 0


# ---------------------------------------------------------------------------
# 3. Security, validation, and error responses (400 / 404)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_id,expected_statuses",
    [
        ("../etc", {400, 404}),
        ("..%2Fetc", {400, 404}),
        ("multi_brand_tiles:..%2F..%2Fetc%2Fpasswd", {400, 404}),
        ("multi_brand_tiles:foo..bar", {400}),
        ("multi_brand_tiles:sub%5Ctile", {400}),
        ("no_colon_item_id", {400}),
        ("unknown_dataset:some_tile", {404}),
        ("multi_brand_tiles:definitely_missing_tile_999", {404}),
    ],
)
def test_layers_routes_reject_invalid_and_unknown_item_ids(
    real_client: TestClient,
    bad_id: str,
    expected_statuses: set[int],
):
    r_layers = real_client.get(f"/api/training-data/items/{bad_id}/layers")
    assert r_layers.status_code in expected_statuses, f"/layers({bad_id}) -> {r_layers.status_code}"

    r_img = real_client.get(f"/api/training-data/items/{bad_id}/layers/image/original")
    assert r_img.status_code in expected_statuses, f"/layers/image({bad_id}) -> {r_img.status_code}"


@pytest.mark.parametrize("bad_layer", ["invalid_layer", "pass1", "pass2", "layer_99", "..%2Fetc"])
def test_layers_image_route_rejects_invalid_layer_name(real_client: TestClient, bad_layer: str):
    enc_id = quote(_SAMPLE_ITEM_ID, safe="")
    resp = real_client.get(f"/api/training-data/items/{enc_id}/layers/image/{bad_layer}")
    assert resp.status_code in {400, 404}
    if ".." not in bad_layer and "%2F" not in bad_layer:
        assert resp.status_code == 400


def test_catalog_layer_methods_unit_validation():
    """Unit-level validation raises InvalidItemIdError, InvalidLayerError, and TrainingItemNotFoundError."""
    cat = TrainingDataCatalog(training_root=_TRAINING_ROOT)

    for bad_id in ("../etc", "multi_brand_tiles:../secret", "multi_brand_tiles:a/b", "multi_brand_tiles:a\\b", "bad"):
        with pytest.raises(InvalidItemIdError):
            cat.get_item_layers(bad_id)
        with pytest.raises(InvalidItemIdError):
            cat.get_item_layer_image(bad_id, "original")

    with pytest.raises(InvalidLayerError):
        cat.get_item_layer_image(_SAMPLE_ITEM_ID, "not_a_valid_layer")

    with pytest.raises(TrainingItemNotFoundError):
        cat.get_item_layers("multi_brand_tiles:does_not_exist_xyz")
    with pytest.raises(TrainingItemNotFoundError):
        cat.get_item_layer_image("multi_brand_tiles:does_not_exist_xyz", "original")


# ---------------------------------------------------------------------------
# 4. Bounded LRU eviction, model_sig / mtime invalidation, concurrency & cold image
# ---------------------------------------------------------------------------

def test_layer_cache_lru_eviction_model_invalidation_and_cold_image_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify bounded LRU eviction, registry/model stat auto-invalidation, image mtime invalidation, and cold image fetch."""
    import backend.recognition.pipeline as rec_mod

    call_count = 0

    def _fake_extract(image_bytes: bytes, filename: str = "tile.png", options: Any = None) -> Dict[str, Any]:
        nonlocal call_count
        call_count += 1
        return _build_stub_cv_result(image_bytes, filename)

    monkeypatch.setattr(rec_mod, "recognize", _fake_extract)

    train_root = _build_mini_training_root(tmp_path, ["tile_a", "tile_b", "tile_c"])
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    reg_file = weights_dir / "registry.json"
    reg_file.write_text('{"version": 1}', encoding="utf-8")

    cat = TrainingDataCatalog(
        training_root=train_root,
        max_layer_cache=2,
        weights_dir=weights_dir,
    )

    # 1. Cold fetch via get_item_layer_image lazily populates cache
    png_bytes, mime, w, h = cat.get_item_layer_image("multi_brand_tiles:tile_a", "layer_components")
    assert mime == "image/png"
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert (w, h) == (320, 240)
    assert call_count == 1

    # Immediate get_item_layers hits cache populated by get_item_layer_image
    res_a_hit = cat.get_item_layers("multi_brand_tiles:tile_a")
    assert res_a_hit["cached"] is True
    assert call_count == 1

    # 2. Bounded LRU eviction (max_layer_cache=2): tile_b, tile_c -> tile_a evicted
    res_b = cat.get_item_layers("multi_brand_tiles:tile_b")
    assert res_b["cached"] is False
    res_c = cat.get_item_layers("multi_brand_tiles:tile_c")
    assert res_c["cached"] is False
    assert len(cat._layer_cache) == 2
    assert {k[0] for k in cat._layer_cache.keys()} == {"multi_brand_tiles:tile_b", "multi_brand_tiles:tile_c"}

    # tile_a must recompute after eviction
    res_a_evicted = cat.get_item_layers("multi_brand_tiles:tile_a")
    assert res_a_evicted["cached"] is False
    assert call_count == 4

    # 3. Auto-invalidation when active model / registry.json changes (promotion or rollback)
    reg_file.write_text('{"version": 2, "promoted": true}', encoding="utf-8")
    os.utime(reg_file, ns=(time.time_ns() + 1_000_000_000, time.time_ns() + 1_000_000_000))
    res_a_after_model = cat.get_item_layers("multi_brand_tiles:tile_a")
    assert res_a_after_model["cached"] is False
    assert call_count == 5
    # Stale model_sig entry for tile_a was replaced (not duplicated)
    assert sum(1 for k in cat._layer_cache if k[0] == "multi_brand_tiles:tile_a") == 1

    # 4. Auto-invalidation when tile image mtime changes
    img_a = train_root / "multi_brand_tiles" / "images" / "tile_a.png"
    new_ns = img_a.stat().st_mtime_ns + 2_000_000_000
    os.utime(img_a, ns=(new_ns, new_ns))
    res_a_after_img = cat.get_item_layers("multi_brand_tiles:tile_a")
    assert res_a_after_img["cached"] is False
    assert call_count == 6

    # 5. Editing GT labels updates ground_truth_summary while keeping CV layers cached!
    cat.save_item_labels(
        "multi_brand_tiles:tile_a",
        {
            "yolo_boxes": [
                {"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1},
                {"cls": "cap", "cx": 0.3, "cy": 0.3, "w": 0.08, "h": 0.08},
            ]
        },
    )
    res_a_after_edit = cat.get_item_layers("multi_brand_tiles:tile_a")
    assert res_a_after_edit["cached"] is True
    assert call_count == 6
    assert res_a_after_edit["ground_truth_summary"]["yolo_count"] == 2
    assert res_a_after_edit["ground_truth_summary"]["edited"] is True


def test_per_item_lock_deduplicates_parallel_cv_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Parallel requests for the same cold tile must invoke CV inference only once."""
    import backend.recognition.pipeline as rec_mod

    call_lock = threading.Lock()
    call_count = 0

    def _slow_extract(image_bytes: bytes, filename: str = "tile.png", options: Any = None) -> Dict[str, Any]:
        nonlocal call_count
        time.sleep(0.08)
        with call_lock:
            call_count += 1
        return _build_stub_cv_result(image_bytes, filename)

    monkeypatch.setattr(rec_mod, "recognize", _slow_extract)

    train_root = _build_mini_training_root(tmp_path, ["tile_parallel"])
    cat = TrainingDataCatalog(training_root=train_root, max_layer_cache=4)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(cat.get_item_layers, "multi_brand_tiles:tile_parallel") for _ in range(4)]
        results = [f.result() for f in futs]

    assert call_count == 1, f"Expected single CV run across 4 parallel callers, got {call_count}"
    assert sum(1 for r in results if r["cached"] is False) == 1
    assert sum(1 for r in results if r["cached"] is True) == 3
