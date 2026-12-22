"""
Comprehensive test suite for the Real-Schematic Training Data Browser API:
  - Lazy initialization & cold-load speed (< 300ms) with zero startup I/O
  - /api/training-data/summary totals, canonical 23 classes & pin names
  - /api/training-data/items filtering (dataset, brand, split, kind, cls, q) & pagination
  - /api/training-data/items/{item_id} uniform YOLO-pose, Gemini (0..1000 & 0..1),
    and External Port parsing
  - /api/training-data/items/{item_id}/image raw pass-through, pass1/pass2 overlays,
    proportional JPEG thumbnails, clamping, and bounded LRU cache
  - Strict path traversal & training-root containment security
  - Header-only PNG/JPEG dimension fallback when manifest omits dimensions
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.fullres_previews import parse_jpeg_dimensions, parse_png_dimensions
from backend.training_browser import (
    InvalidItemIdError,
    TrainingDataCatalog,
    TrainingItemNotFoundError,
)
from backend.vision_model.schema import CLASS_NAMES, CLASS_PIN_NAMES

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TRAINING_ROOT = _REPO_ROOT / "training"


def _make_minimal_png(width: int, height: int) -> bytes:
    """Create a valid minimal RGB PNG using pure stdlib."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + (b"\xee\xee\xee" * width)
    idat = zlib.compress(row * height, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


@pytest.fixture(scope="module")
def client() -> TestClient:
    import backend.main as main_mod

    return TestClient(main_mod.app)


# ---------------------------------------------------------------------------
# 1. Lazy initialization & performance
# ---------------------------------------------------------------------------

def test_lazy_init_zero_startup_io_and_fast_first_load():
    """Importing backend.main must not load the training catalog or touch training/, and first load < 300ms."""
    snippet = """
import builtins, json, sys, time

opened_training = []
_orig_open = builtins.open
def _tracking_open(file, *args, **kwargs):
    s = str(file)
    if "/training/" in s or s.endswith("/training"):
        opened_training.append(s)
    return _orig_open(file, *args, **kwargs)

builtins.open = _tracking_open
import backend.main as main_mod
loaded_on_import = main_mod.training_catalog.is_loaded
heavy_on_import = [m for m in ("cv2", "numpy", "PIL", "backend.vision_model") if m in sys.modules]
builtins.open = _orig_open

t0 = time.perf_counter()
summary = main_mod.training_catalog.get_summary()
first_load_ms = (time.perf_counter() - t0) * 1000.0
loaded_after_summary = main_mod.training_catalog.is_loaded
cv2_after_summary = "cv2" in sys.modules

print(json.dumps({
    "loaded_on_import": loaded_on_import,
    "opened_training": opened_training,
    "heavy_on_import": heavy_on_import,
    "first_load_ms": round(first_load_ms, 2),
    "loaded_after_summary": loaded_after_summary,
    "cv2_after_summary": cv2_after_summary,
    "total_tiles": summary["total_tiles"],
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
    assert res["loaded_on_import"] is False
    assert res["opened_training"] == []
    assert res["heavy_on_import"] == []
    assert res["loaded_after_summary"] is True
    assert res["cv2_after_summary"] is False, "Summary/metadata queries should not need cv2"
    assert res["total_tiles"] >= 5000
    assert res["first_load_ms"] < 300.0, f"First catalog load took {res['first_load_ms']} ms (> 300ms)"


# ---------------------------------------------------------------------------
# 2. GET /api/training-data/summary (unified catalog, real vs synthetic separation)
# ---------------------------------------------------------------------------

def test_summary_endpoint_schema_and_counts(client: TestClient):
    # Full catalog (origin=all)
    resp = client.get("/api/training-data/summary")
    assert resp.status_code == 200
    data = resp.json()

    assert data["origin"] == "all"
    assert data["origins"]["real"] >= 1400
    assert data["origins"]["synthetic"] >= 3900
    assert data["origins"]["all"] == data["origins"]["real"] + data["origins"]["synthetic"] == data["total_tiles"]
    assert data["total_yolo_labels"] > 100000
    assert data["total_gemini_objects"] > 15000
    assert data["total_external_ports"] >= 40
    assert data["total_ocr_texts"] > 50000

    ds_by_id = {d["id"]: d for d in data["datasets"]}
    expected_real = {
        "tiles_1000_gt",
        "multi_brand_tiles",
        "new_brand_tiles",
        "yamaha_tiles",
        "gemini_ocr_dataset",
        "external_port_examples",
        "self_improve_staging",
    }
    expected_synth = {
        "gemini_ic_tiles",
        "synth_pose_circuits",
        "synth_text_tiles",
    }
    assert expected_real.issubset(ds_by_id.keys())
    assert expected_synth.issubset(ds_by_id.keys())

    assert ds_by_id["tiles_1000_gt"]["count"] == 1000
    assert ds_by_id["tiles_1000_gt"]["train"] == 900
    assert ds_by_id["tiles_1000_gt"]["val"] == 80
    assert ds_by_id["tiles_1000_gt"]["eval"] == 20
    assert ds_by_id["tiles_1000_gt"]["origin"] == "real"

    assert ds_by_id["multi_brand_tiles"]["count"] == 172
    assert ds_by_id["multi_brand_tiles"]["train"] == 150
    assert ds_by_id["multi_brand_tiles"]["val"] == 22

    assert ds_by_id["yamaha_tiles"]["count"] == 44
    assert ds_by_id["yamaha_tiles"]["train"] == 36
    assert ds_by_id["yamaha_tiles"]["val"] == 8

    assert ds_by_id["gemini_ic_tiles"]["count"] == 12
    assert ds_by_id["gemini_ic_tiles"]["origin"] == "synthetic"

    assert ds_by_id["external_port_examples"]["count"] == 8
    assert ds_by_id["external_port_examples"]["val"] == 8

    assert ds_by_id["synth_pose_circuits"]["origin"] == "synthetic"
    assert ds_by_id["synth_pose_circuits"]["count"] >= 1900
    assert ds_by_id["synth_text_tiles"]["origin"] == "synthetic"
    assert ds_by_id["synth_text_tiles"]["count"] == 2000

    # Strict facet sum invariants across all 3 origins
    for origin_scope in ("all", "real", "synthetic"):
        sc = client.get("/api/training-data/summary", params={"origin": origin_scope}).json()
        assert sc["origin"] == origin_scope
        assert sc["total_tiles"] == sc["origins"][origin_scope]
        assert sum(d["count"] for d in sc["datasets"]) == sc["total_tiles"]
        assert sum(b["count"] for b in sc["brands"]) == sc["total_tiles"]
        assert sum(m["count"] for m in sc["models"]) == sc["total_tiles"]
        assert sum(s["count"] for s in sc["splits"]) == sc["total_tiles"]
        assert sum(k["count"] for k in sc["kinds"]) == sc["total_tiles"]
        assert sum(c["count"] for c in sc["classes"]) == sc["total_yolo_labels"]

    # Real scope keeps real brands & models cleanly separated from synthetic
    real_data = client.get("/api/training-data/summary", params={"origin": "real"}).json()
    real_brands = {b["id"]: b for b in real_data["brands"]}
    assert set(real_brands.keys()) == {"pioneer", "yamaha", "toshiba"}
    assert real_brands["pioneer"]["name"] == "Pioneer"
    assert real_brands["yamaha"]["name"] == "Yamaha"
    assert real_brands["toshiba"]["name"] == "Toshiba"
    assert len(real_brands["pioneer"]["models"]) == 6
    assert len(real_brands["yamaha"]["models"]) == 4
    assert len(real_brands["toshiba"]["models"]) == 4

    # Synthetic scope excludes real brands
    synth_data = client.get("/api/training-data/summary", params={"origin": "synthetic"}).json()
    synth_brands = {b["id"]: b for b in synth_data["brands"]}
    assert set(synth_brands.keys()) == {"gemini_ic", "synthetic"}
    assert "pioneer" not in synth_brands

    # Canonical 26 classes & pin names from backend.vision_model.schema
    classes = data["classes"]
    assert len(classes) == len(CLASS_NAMES) == 26
    for idx, cls_entry in enumerate(classes):
        assert cls_entry["id"] == idx
        assert cls_entry["name"] == CLASS_NAMES[idx]
        assert cls_entry["pin_names"] == list(CLASS_PIN_NAMES[CLASS_NAMES[idx]])
        assert isinstance(cls_entry["count"], int) and cls_entry["count"] >= 0
    assert sum(c["count"] for c in classes) == data["total_yolo_labels"]


# ---------------------------------------------------------------------------
# 3. GET /api/training-data/items (filtering, origin separation, search, pagination)
# ---------------------------------------------------------------------------

def test_items_pagination_and_item_schema(client: TestClient):
    summary = client.get("/api/training-data/summary").json()
    total_all = summary["total_tiles"]

    resp = client.get("/api/training-data/items", params={"page": 1, "page_size": 24})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == total_all
    assert body["page"] == 1
    assert body["page_size"] == 24
    expected_pages = (total_all + 23) // 24
    assert body["pages"] == expected_pages
    assert len(body["items"]) == 24

    required_keys = {
        "item_id",
        "tile_id",
        "dataset",
        "dataset_name",
        "origin",
        "task",
        "editable",
        "brand",
        "brand_name",
        "schematic_id",
        "model_name",
        "split",
        "kind",
        "source_schematic",
        "width",
        "height",
        "crop_xywh",
        "label_count",
        "yolo_label_count",
        "gemini_object_count",
        "external_port_count",
        "ocr_text_count",
        "class_counts",
        "part_numbers",
        "refdes_list",
        "audit_summary",
        "notes",
        "image_url",
        "thumb_url",
        "has_pass1_overlay",
        "has_pass2_overlay",
    }
    first = body["items"][0]
    assert required_keys.issubset(first.keys())
    assert first["item_id"] == f"{first['dataset']}:{first['tile_id']}"
    assert first["image_url"].endswith("/image?variant=raw")
    assert first["thumb_url"].endswith("/image?variant=raw&thumb=420")

    # Last page has exact remainder
    resp_last = client.get("/api/training-data/items", params={"page": expected_pages, "page_size": 24})
    assert resp_last.status_code == 200
    expected_rem = total_all - (expected_pages - 1) * 24
    assert len(resp_last.json()["items"]) == expected_rem

    # Out-of-range page returns empty items cleanly
    resp_oob = client.get("/api/training-data/items", params={"page": 999, "page_size": 24})
    assert resp_oob.status_code == 200
    assert resp_oob.json()["items"] == []
    assert resp_oob.json()["total"] == total_all

    # page_size > 100 rejected by FastAPI Query validation
    resp_bad = client.get("/api/training-data/items", params={"page_size": 500})
    assert resp_bad.status_code == 422


def test_items_filters_and_search(client: TestClient):
    # Strict origin separation: real vs synthetic
    r_real = client.get("/api/training-data/items", params={"origin": "real", "page_size": 50})
    assert r_real.status_code == 200
    assert r_real.json()["total"] >= 1400
    assert all(it["origin"] == "real" for it in r_real.json()["items"])

    r_syn = client.get("/api/training-data/items", params={"origin": "synthetic", "page_size": 50})
    assert r_syn.status_code == 200
    assert r_syn.json()["total"] >= 3900
    assert all(it["origin"] == "synthetic" for it in r_syn.json()["items"])

    # Filter by brand + receiver model
    r_model = client.get("/api/training-data/items", params={"origin": "real", "brand": "yamaha", "model": "yamaha_cr1020"})
    assert r_model.status_code == 200
    assert r_model.json()["total"] >= 100
    assert all(it["brand"] == "yamaha" and it["schematic_id"] == "yamaha_cr1020" for it in r_model.json()["items"])

    # Filter by dataset
    r_ep = client.get("/api/training-data/items", params={"dataset": "external_port_examples"})
    assert r_ep.status_code == 200
    assert r_ep.json()["total"] == 8
    assert all(it["kind"] == "external_ports" for it in r_ep.json()["items"])

    # Filter by brand + split + kind
    r_combo = client.get(
        "/api/training-data/items",
        params={"dataset": "multi_brand_tiles", "brand": "pioneer", "split": "val", "kind": "circuit"},
    )
    assert r_combo.status_code == 200
    assert r_combo.json()["total"] == 6
    for it in r_combo.json()["items"]:
        assert it["dataset"] == "multi_brand_tiles"
        assert it["brand"] == "pioneer"
        assert it["split"] == "val"
        assert it["kind"] == "circuit"

    # Filter by held-out eval split (tiles_1000_gt)
    r_eval = client.get("/api/training-data/items", params={"dataset": "tiles_1000_gt", "split": "eval"})
    assert r_eval.status_code == 200
    assert r_eval.json()["total"] == 20
    assert all(it["split"] == "eval" for it in r_eval.json()["items"])

    # Filter by hard_negative on multi_brand_tiles + yamaha_tiles
    r_hn = client.get("/api/training-data/items", params={"dataset": "multi_brand_tiles", "kind": "hard_negative", "page_size": 100})
    assert r_hn.status_code == 200
    assert r_hn.json()["total"] == 22
    assert all(it["label_count"] == 0 for it in r_hn.json()["items"])

    # Filter by component class name & numeric ID
    r_cls_name = client.get("/api/training-data/items", params={"origin": "real", "cls": "ic", "page_size": 100})
    r_cls_id = client.get("/api/training-data/items", params={"origin": "real", "cls": "15", "page_size": 100})
    assert r_cls_name.status_code == 200
    assert r_cls_id.status_code == 200
    assert r_cls_name.json()["total"] > 0
    assert r_cls_name.json()["total"] == r_cls_id.json()["total"]

    # Search by part number (case-insensitive)
    r_part = client.get("/api/training-data/items", params={"q": "ha1138"})
    assert r_part.status_code == 200
    assert r_part.json()["total"] >= 2
    assert any(it["item_id"] == "multi_brand_tiles:pioneer_val_01_am_ic_ha1138" for it in r_part.json()["items"])

    # Search by external port label (matches across external_port_examples + OCR/tiles_1000_gt)
    r_port = client.get("/api/training-data/items", params={"q": "25 S.MET"})
    assert r_port.status_code == 200
    assert r_port.json()["total"] >= 1
    assert any(it["item_id"] == "external_port_examples:pioneer_mut_pins_20_26" for it in r_port.json()["items"])

    # Non-matching query returns 0 cleanly
    r_none = client.get("/api/training-data/items", params={"q": "no_such_part_xyz_99999"})
    assert r_none.status_code == 200
    assert r_none.json() == {"total": 0, "page": 1, "page_size": 24, "pages": 0, "items": []}


# ---------------------------------------------------------------------------
# 4. GET /api/training-data/items/{item_id} uniform parsing across all 4 datasets
# ---------------------------------------------------------------------------

def test_item_detail_multi_brand_circuit_and_hard_negative(client: TestClient):
    # Real Pioneer circuit tile with YOLO-pose + Gemini [0..1000] + Pass1/Pass2 overlays
    item_id = "multi_brand_tiles:pioneer_tr_h01_ha1137_left"
    resp = client.get(f"/api/training-data/items/{item_id}")
    assert resp.status_code == 200
    d = resp.json()

    assert d["item_id"] == item_id
    assert d["origin"] == "real"
    assert d["brand"] == "pioneer"
    assert d["brand_name"] == "Pioneer"
    assert d["schematic_id"] == "pioneer_sx550"
    assert d["model_name"] == "Pioneer SX-550"
    assert d["width"] > 0 and d["height"] > 0
    assert len(d["crop_xywh"]) == 4
    assert d["has_pass1_overlay"] is True
    assert d["has_pass2_overlay"] is True
    assert set(d["overlay_urls"].keys()) == {"raw", "pass1", "pass2"}
    assert d["raw_yolo_txt"].strip() != ""
    assert d["audit_summary"] != ""
    assert set(d["audit_stats"].keys()) == {
        "added_count",
        "removed_count",
        "reclassified_count",
        "adjusted_count",
    }

    # Check YOLO-pose label parsing (both normalized and pixel coords, vis > 0 keypoints only)
    assert len(d["yolo_labels"]) == d["yolo_label_count"] > 0
    ic_lbl = next(lbl for lbl in d["yolo_labels"] if lbl["cls"] == "ic")
    assert ic_lbl["class_id"] == 15
    assert 0.0 <= ic_lbl["x"] <= 1.0 and 0.0 <= ic_lbl["y"] <= 1.0
    assert 0.0 < ic_lbl["w"] <= 1.0 and 0.0 < ic_lbl["h"] <= 1.0
    assert ic_lbl["px_bbox"][0] == pytest.approx(ic_lbl["x"] * d["width"], abs=0.5)
    assert ic_lbl["px_bbox"][1] == pytest.approx(ic_lbl["y"] * d["height"], abs=0.5)
    assert ic_lbl["px_bbox"][2] == pytest.approx(ic_lbl["w"] * d["width"], abs=0.5)
    assert ic_lbl["px_bbox"][3] == pytest.approx(ic_lbl["h"] * d["height"], abs=0.5)
    assert len(ic_lbl["px_keypoints"]) == len(ic_lbl["keypoints"]) == 4
    assert [kp["name"] for kp in ic_lbl["px_keypoints"]] == ["p0", "p1", "p2", "p3"]
    assert all(kp["vis"] > 0 for kp in ic_lbl["px_keypoints"])

    res_lbl = next(lbl for lbl in d["yolo_labels"] if lbl["cls"] == "res")
    assert len(res_lbl["px_keypoints"]) == 2  # Unused vis=0 slots filtered out!
    assert [kp["name"] for kp in res_lbl["px_keypoints"]] == ["p0", "p1"]

    # Check Gemini [0..1000] -> uniform norm_bbox [0..1] + px_bbox
    assert len(d["gemini_objects"]) == d["gemini_object_count"] >= 20
    # Verify full-IC containment (not border-clipped!)
    ic_obj = next(obj for obj in d["gemini_objects"] if obj["cls"] == "ic")
    ix, iy, iw, ih = ic_obj["norm_bbox"]
    assert ix > 0.02 and iy > 0.02 and (ix + iw) < 0.98 and (iy + ih) < 0.98
    r15 = next(obj for obj in d["gemini_objects"] if obj["refdes"] == "R15")
    assert r15["cls"] == "res"
    rx, ry, rw, rh = r15["norm_bbox"]
    assert 0.0 < rx < 1.0 and 0.0 < ry < 1.0 and 0.0 < rw < 0.2 and 0.0 < rh < 0.2
    assert r15["px_bbox"][0] == pytest.approx(rx * d["width"], abs=0.5)
    assert r15["px_bbox"][1] == pytest.approx(ry * d["height"], abs=0.5)

    # Check reused Yamaha tile in multi_brand_tiles inherits pass1/pass2 overlays cleanly
    r_reused = client.get("/api/training-data/items/multi_brand_tiles:yamaha_tr_01_ant_balun_input")
    assert r_reused.status_code == 200
    reused = r_reused.json()
    assert reused["has_pass1_overlay"] is True
    assert reused["has_pass2_overlay"] is True

    # Check hard_negative tile
    hn_list = client.get(
        "/api/training-data/items",
        params={"dataset": "multi_brand_tiles", "kind": "hard_negative", "page_size": 1},
    ).json()["items"]
    assert len(hn_list) == 1
    r_hn = client.get(f"/api/training-data/items/{hn_list[0]['item_id']}")
    assert r_hn.status_code == 200
    hn = r_hn.json()
    assert hn["kind"] == "hard_negative"
    assert hn["yolo_labels"] == []
    assert hn["gemini_objects"] == []
    assert hn["audit_stats"] is None
    assert hn["has_pass1_overlay"] is False
    assert list(hn["overlay_urls"].keys()) == ["raw"]


def test_item_detail_yamaha_gemini_ic_and_external_ports(client: TestClient):
    # 1. yamaha_tiles
    r_yt = client.get("/api/training-data/items/yamaha_tiles:tr_01_ant_balun_input")
    assert r_yt.status_code == 200
    yt = r_yt.json()
    assert yt["dataset"] == "yamaha_tiles"
    assert yt["origin"] == "real"
    assert yt["brand"] == "yamaha"
    assert yt["brand_name"] == "Yamaha"
    assert yt["model_name"] == "Yamaha CR-620"
    assert yt["width"] == 1120 and yt["height"] == 1120
    assert yt["gemini_object_count"] == 7
    assert yt["has_pass1_overlay"] is True and yt["has_pass2_overlay"] is True

    # 2. gemini_ic_tiles (0..1 x0/y0/x1/y1 schema + distilled YOLO labels)
    r_gi = client.get("/api/training-data/items/gemini_ic_tiles:gem_ic_01_dip16_fm_if")
    assert r_gi.status_code == 200
    gi = r_gi.json()
    assert gi["dataset"] == "gemini_ic_tiles"
    assert gi["width"] == 1408 and gi["height"] == 768
    assert gi["yolo_label_count"] == 65  # Prefers labels_distilled/ over raw labels/ (63)
    assert gi["gemini_object_count"] == 63
    assert "LA1235" in gi["part_numbers"]
    assert "IC1" in gi["refdes_list"]
    assert "16-pin DIP" in gi["audit_summary"]
    ic_obj = next(o for o in gi["gemini_objects"] if o["refdes"] == "IC1")
    assert ic_obj["cls"] == "ic"
    assert ic_obj["part_number"] == "LA1235"
    assert ic_obj["norm_bbox"] == pytest.approx([0.222, 0.369, 0.556, 0.277], abs=1e-4)
    assert ic_obj["px_bbox"][0] == pytest.approx(0.222 * 1408, abs=0.5)
    assert ic_obj["px_bbox"][1] == pytest.approx(0.369 * 768, abs=0.5)
    assert ic_obj["pins"] == []

    # 3. external_port_examples
    r_ep = client.get("/api/training-data/items/external_port_examples:pioneer_mut_pins_20_26")
    assert r_ep.status_code == 200
    ep = r_ep.json()
    assert ep["dataset"] == "external_port_examples"
    assert ep["origin"] == "real"
    assert ep["brand"] == "pioneer"
    assert ep["brand_name"] == "Pioneer"
    assert ep["model_name"] == "Pioneer SX-550"
    assert ep["kind"] == "external_ports"
    assert ep["width"] == 2550 and ep["height"] == 560
    assert ep["external_port_count"] == 6
    assert ep["label_count"] == 6
    assert ep["yolo_labels"] == []
    assert ep["raw_yolo_txt"] == ""
    assert "25 S.MET" in ep["notes"]

    p0 = ep["external_ports"][0]
    assert p0["index"] == 0
    assert p0["pin_number"] == "25"
    assert p0["label_name"] == "25 S.MET"
    assert p0["edge_side"] == "BOARD"
    assert p0["kind"] == "terminal_post"
    assert p0["x"] == pytest.approx(257.0, abs=0.1)
    assert p0["y"] == pytest.approx(279.5, abs=0.1)
    assert p0["norm_x"] == pytest.approx(257.0 / 2550.0, abs=1e-4)
    assert p0["norm_y"] == pytest.approx(279.5 / 560.0, abs=1e-4)


def test_item_detail_unified_new_datasets_and_readonly_protection(client: TestClient):
    # 1. tiles_1000_gt: YOLO-Pose + Gemini components/pins + OCR texts
    r_t1k = client.get("/api/training-data/items/tiles_1000_gt:pioneer_sx3700_tr_001")
    assert r_t1k.status_code == 200
    t1k = r_t1k.json()
    assert t1k["origin"] == "real"
    assert t1k["brand"] == "pioneer"
    assert t1k["brand_name"] == "Pioneer"
    assert t1k["schematic_id"] == "pioneer_sx3700"
    assert t1k["model_name"] == "Pioneer SX-3700"
    assert t1k["editable"] is True
    assert t1k["editable_layers"] == ["yolo"]
    assert len(t1k["yolo_labels"]) == t1k["yolo_label_count"] > 0
    assert len(t1k["gemini_objects"]) == t1k["gemini_object_count"] > 0
    assert len(t1k["ocr_tokens"]) == t1k["ocr_text_count"] > 0
    assert all("px_bbox" in tok and "text" in tok for tok in t1k["ocr_tokens"])

    # 2. gemini_ocr_dataset: OCR tokens hydrated, read-only enforced
    ocr_list = client.get("/api/training-data/items", params={"dataset": "gemini_ocr_dataset", "origin": "real", "page_size": 1}).json()["items"]
    assert len(ocr_list) == 1
    r_ocr = client.get(f"/api/training-data/items/{ocr_list[0]['item_id']}")
    assert r_ocr.status_code == 200
    ocr = r_ocr.json()
    assert ocr["origin"] == "real"
    assert ocr["editable"] is False
    assert ocr["editable_layers"] == []
    assert len(ocr["ocr_tokens"]) == ocr["ocr_text_count"] > 0

    # Read-only edit rejected cleanly with 400
    r_ro = client.put(f"/api/training-data/items/{ocr['item_id']}/labels", json={"yolo_boxes": []})
    assert r_ro.status_code == 400

    # 3. synth_text_tiles: 5-class YOLO-Text parsed into ocr_tokens (NOT 26-class yolo_labels!)
    st_list = client.get("/api/training-data/items", params={"dataset": "synth_text_tiles", "origin": "synthetic", "page_size": 1}).json()["items"]
    assert len(st_list) == 1
    r_st = client.get(f"/api/training-data/items/{st_list[0]['item_id']}")
    assert r_st.status_code == 200
    st = r_st.json()
    assert st["origin"] == "synthetic"
    assert st["editable"] is False
    assert st["yolo_labels"] == []
    assert len(st["ocr_tokens"]) == st["ocr_text_count"] > 0
    assert st["ocr_tokens"][0]["category"].startswith("text_")
    assert st["raw_yolo_txt"].strip() != ""

    # 4. synth_pose_circuits: synthetic 26-class pose tile
    sp_list = client.get("/api/training-data/items", params={"dataset": "synth_pose_circuits", "origin": "synthetic", "kind": "synth_circuit", "page_size": 1}).json()["items"]
    assert len(sp_list) == 1
    r_sp = client.get(f"/api/training-data/items/{sp_list[0]['item_id']}")
    assert r_sp.status_code == 200
    sp = r_sp.json()
    assert sp["origin"] == "synthetic"
    assert sp["brand"] == "synthetic"
    assert sp["editable"] is False
    assert len(sp["yolo_labels"]) == sp["yolo_label_count"] > 0


# ---------------------------------------------------------------------------
# 5. Image serving: raw bytes, overlays, thumbnails, clamping, LRU cache
# ---------------------------------------------------------------------------

def test_image_serving_raw_overlays_and_thumbnails(client: TestClient):
    item_id = "multi_brand_tiles:pioneer_tr_h01_ha1137_left"
    disk_path = _TRAINING_ROOT / "multi_brand_tiles" / "images" / "pioneer_tr_h01_ha1137_left.png"
    disk_bytes = disk_path.read_bytes()
    orig_w, orig_h = parse_png_dimensions(disk_bytes)

    # 1. Exact original PNG pass-through (thumb=0)
    r_raw = client.get(f"/api/training-data/items/{item_id}/image", params={"variant": "raw", "thumb": 0})
    assert r_raw.status_code == 200
    assert r_raw.headers["content-type"] == "image/png"
    assert r_raw.headers["cache-control"] == "public, max-age=3600"
    assert int(r_raw.headers["x-image-width"]) == orig_w
    assert int(r_raw.headers["x-image-height"]) == orig_h
    assert r_raw.content == disk_bytes

    # 2. Pass1 & Pass2 overlays
    for var in ("pass1", "pass2"):
        r_ov = client.get(f"/api/training-data/items/{item_id}/image", params={"variant": var})
        assert r_ov.status_code == 200
        assert r_ov.headers["content-type"] == "image/png"
        assert parse_png_dimensions(r_ov.content) is not None

    # 3. Missing overlay returns 404
    r_missing_ov = client.get(
        "/api/training-data/items/external_port_examples:pioneer_mut_pins_20_26/image",
        params={"variant": "pass1"},
    )
    assert r_missing_ov.status_code == 404

    # 4. Invalid variant returns 400
    r_bad_var = client.get(f"/api/training-data/items/{item_id}/image", params={"variant": "pass99"})
    assert r_bad_var.status_code == 400

    # 5. Thumbnail (thumb=420) returns proportional JPEG with exact headers
    r_th = client.get(f"/api/training-data/items/{item_id}/image", params={"variant": "raw", "thumb": 420})
    assert r_th.status_code == 200
    assert r_th.headers["content-type"] == "image/jpeg"
    assert r_th.headers["cache-control"] == "public, max-age=3600"
    tw = int(r_th.headers["x-image-width"])
    th = int(r_th.headers["x-image-height"])
    assert max(tw, th) == 420
    assert parse_jpeg_dimensions(r_th.content) == (tw, th)
    assert (tw / th) == pytest.approx(orig_w / orig_h, rel=0.02)

    # 6. Clamping: thumb=10 -> clamped to 64; thumb=5000 -> clamped to 1200 (never upscales past orig)
    r_min = client.get(f"/api/training-data/items/{item_id}/image", params={"thumb": 10})
    assert r_min.status_code == 200
    assert max(int(r_min.headers["x-image-width"]), int(r_min.headers["x-image-height"])) == 64

    r_max = client.get(
        "/api/training-data/items/external_port_examples:pioneer_mut_pins_20_26/image",
        params={"thumb": 5000},
    )
    assert r_max.status_code == 200
    assert max(int(r_max.headers["x-image-width"]), int(r_max.headers["x-image-height"])) == 1200


def test_thumbnail_lru_cache_eviction():
    """Verify bounded thumbnail LRU cache serves hits and evicts oldest entries cleanly."""
    catalog = TrainingDataCatalog(training_root=_TRAINING_ROOT, max_thumb_cache=16)
    item_id = "multi_brand_tiles:pioneer_tr_h01_ha1137_left"

    # Populate 18 distinct sizes -> bounded at 16
    for sz in range(64, 64 + 18 * 10, 10):
        jpg, mime, w, h = catalog.get_item_image(item_id, variant="raw", thumb=sz)
        assert mime == "image/jpeg"
        assert max(w, h) == sz
        assert len(jpg) > 100

    assert len(catalog._thumb_cache) == 16
    assert (item_id, "raw", 64) not in catalog._thumb_cache
    assert (item_id, "raw", 74) not in catalog._thumb_cache
    assert (item_id, "raw", 234) in catalog._thumb_cache

    # Second fetch of cached size returns identical bytes from LRU
    jpg1, _, _, _ = catalog.get_item_image(item_id, variant="raw", thumb=234)
    jpg2, _, _, _ = catalog.get_item_image(item_id, variant="raw", thumb=234)
    assert jpg1 is jpg2


# ---------------------------------------------------------------------------
# 6. Strict path safety & traversal rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_id,expected_statuses",
    [
        ("multi_brand_tiles:..%2F..%2Fetc%2Fpasswd", {400, 404}),
        ("..%2F..%2Fetc:passwd", {400, 404}),
        ("multi_brand_tiles:foo..bar", {400}),
        ("multi_brand_tiles:sub%5Ctile", {400}),
        ("no_colon_item_id", {400}),
        ("unknown_dataset:some_tile", {404}),
        ("multi_brand_tiles:definitely_missing_tile_999", {404}),
    ],
)
def test_path_traversal_and_invalid_ids_rejected(
    client: TestClient,
    bad_id: str,
    expected_statuses: set[int],
):
    r_detail = client.get(f"/api/training-data/items/{bad_id}")
    assert r_detail.status_code in expected_statuses, f"detail({bad_id}) -> {r_detail.status_code}"

    r_img = client.get(f"/api/training-data/items/{bad_id}/image")
    assert r_img.status_code in expected_statuses, f"image({bad_id}) -> {r_img.status_code}"


def test_catalog_unit_rejects_traversal_and_escaping_manifest_paths(tmp_path: Path):
    """Even a crafted manifest or symlink escaping training_root must be rejected."""
    secret_png = tmp_path / "secret.png"
    secret_png.write_bytes(_make_minimal_png(40, 30))

    train_root = tmp_path / "training"
    ds_dir = train_root / "yamaha_tiles"
    (ds_dir / "images").mkdir(parents=True)
    (ds_dir / "labels_distilled").mkdir(parents=True)

    # Good tile WITHOUT width/height in manifest (also tests header-only PNG fallback!)
    good_png = ds_dir / "images" / "good_tile.png"
    good_png.write_bytes(_make_minimal_png(320, 240))
    (ds_dir / "labels_distilled" / "good_tile.txt").write_text(
        "8 0.5 0.5 0.2 0.2 0.4 0.5 2 0.5 0.4 2 0.5 0.6 2 0.0 0.0 0\n",
        encoding="utf-8",
    )

    # Symlink inside images/ pointing OUTSIDE training_root
    escape_link = ds_dir / "images" / "escape_link.png"
    escape_link.symlink_to(secret_png)

    manifest = {
        "source_schematic": "schematics/yamaha_cr620.jpg",
        "tiles": [
            {
                "tile_id": "good_tile",
                "split": "train",
                "hard_negative": False,
                "image_path": "images/good_tile.png",
                "label_path": "labels_distilled/good_tile.txt",
                "annotation_path": None,
            },
            {
                "tile_id": "traversal_manifest",
                "split": "train",
                "hard_negative": False,
                "image_path": "../../secret.png",
                "label_path": None,
                "annotation_path": None,
            },
            {
                "tile_id": "symlink_escape",
                "split": "train",
                "hard_negative": False,
                "image_path": "images/escape_link.png",
                "label_path": None,
                "annotation_path": None,
            },
        ],
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cat = TrainingDataCatalog(training_root=train_root)
    assert cat.is_loaded is False

    summary = cat.get_summary()
    assert summary["total_tiles"] == 1  # Both traversal & symlink escape ignored!

    detail = cat.get_item("yamaha_tiles:good_tile")
    # Header-only PNG fallback resolved exact 320x240 dimensions!
    assert detail["width"] == 320
    assert detail["height"] == 240
    assert len(detail["yolo_labels"]) == 1
    npn = detail["yolo_labels"][0]
    assert npn["cls"] == "npn"
    assert [k["name"] for k in npn["px_keypoints"]] == ["B", "C", "E"]
    assert npn["px_keypoints"][0] == {"name": "B", "x": 128.0, "y": 120.0, "vis": 2}

    with pytest.raises(InvalidItemIdError):
        cat.get_item("yamaha_tiles:../secret")
    with pytest.raises(InvalidItemIdError):
        cat.get_item("yamaha_tiles:a/b")
    with pytest.raises(InvalidItemIdError):
        cat.get_item("yamaha_tiles:a\\b")
    with pytest.raises(TrainingItemNotFoundError):
        cat.get_item("yamaha_tiles:symlink_escape")
    with pytest.raises(TrainingItemNotFoundError):
        cat.get_item("yamaha_tiles:traversal_manifest")
