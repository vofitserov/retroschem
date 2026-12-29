"""End-to-end tests for the Storefront (:8000) vs R&D Studio (:8001) split:
  - Public Storefront strictly blocks training UI & training API routes (HTTP 404)
  - Storefront uploads persist silently and appear in R&D Studio's Uploads Inbox
  - R&D Studio can inspect Storefront uploads, view edited schematics, and slice them into tiles
  - R&D Studio full-schematic image upload auto-tiles large sheets & indexes them into catalog
  - R&D Studio Issue Flagger creates/lists/crops/exports Markdown briefs/updates/deletes issues
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as storefront_mod
from backend import studio_main as studio_mod
from backend.fullres_previews import FullResAssetCache
from backend.storage_payments import SchematicStore
from backend.training_browser import TrainingDataCatalog

_TILE01 = Path(__file__).resolve().parent / "tile_benchmark" / "tiles_sx550_hires" / "tile_01_mic_preamp.png"


@pytest.fixture()
def dual_apps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated Storefront + R&D Studio TestClients sharing the same tmp SQLite store."""
    shared_store = SchematicStore(data_dir=tmp_path / "data")
    shared_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    isolated_train_root = tmp_path / "training"
    isolated_train_root.mkdir(parents=True, exist_ok=True)
    isolated_catalog = TrainingDataCatalog(training_root=isolated_train_root)

    monkeypatch.setattr(storefront_mod, "schematic_store", shared_store)
    monkeypatch.setattr(storefront_mod, "asset_cache", shared_assets)
    monkeypatch.setattr(studio_mod, "schematic_store", shared_store)
    monkeypatch.setattr(studio_mod, "asset_cache", shared_assets)
    monkeypatch.setattr(studio_mod, "training_catalog", isolated_catalog)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("RETROSCHEM_BILLING_MODE", raising=False)

    return (
        TestClient(storefront_mod.app),
        TestClient(studio_mod.app),
        shared_store,
        isolated_catalog,
        isolated_train_root,
    )


def _make_large_synthetic_sheet_png(width: int = 2400, height: int = 1800) -> bytes:
    """Create a crisp large synthetic schematic sheet with dark wire ink across quadrants."""
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for y in range(220, height - 180, 260):
        cv2.line(canvas, (180, y), (width - 180, y), (15, 15, 15), 4)
    for x in range(240, width - 180, 320):
        cv2.line(canvas, (x, 180), (x, height - 180), (15, 15, 15), 4)
        cv2.rectangle(canvas, (x - 40, 420), (x + 40, 500), (15, 15, 15), 3)
        cv2.circle(canvas, (x, 960), 36, (15, 15, 15), 3)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return buf.tobytes()


def test_storefront_isolates_training_routes_and_studio_serves_root(dual_apps):
    sf_client, studio_client, *_ = dual_apps

    assert sf_client.get("/api/health").json()["app"] == "storefront"
    assert studio_client.get("/api/health").json()["app"] == "studio"

    # Storefront MUST hide training UI, training JS/CSS, and training/archive endpoints
    for forbidden_path in (
        "/training.html",
        "/js/training.js",
        "/css/training.css",
        "/api/training-data/summary",
        "/api/training-data/items",
        "/api/training-data/uploads",
        "/api/training-data/issues",
        "/api/training/archive",
        "/api/jobs",
    ):
        resp = sf_client.get(forbidden_path)
        assert resp.status_code == 404, f"Expected 404 on storefront for {forbidden_path}, got {resp.status_code}"

    # R&D Studio serves training.html directly at /
    r_root = studio_client.get("/")
    assert r_root.status_code == 200
    assert "R&amp;D Studio" in r_root.text
    assert "js/training.js" in r_root.text


def test_storefront_upload_flows_into_studio_inbox_and_slices_to_tiles(dual_apps):
    sf_client, studio_client, _, _, train_root = dual_apps
    assert _TILE01.is_file()

    # 1. User uploads on public Storefront & exports an edited schematic
    with _TILE01.open("rb") as fh:
        r_up = sf_client.post(
            "/api/jobs/upload",
            files={"file": ("mic_preamp_user.png", fh, "image/png")},
        )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    job_id = job["job_id"]

    edited_sch = dict(job["schematic"])
    edited_sch["title"] = "Customer Edited Preamp"
    r_exp = sf_client.post(f"/api/jobs/{job_id}/export/zip", json=edited_sch)
    assert r_exp.status_code == 200

    # 2. Studio's Storefront Uploads Inbox sees the upload + edited flag
    r_inbox = studio_client.get("/api/training-data/uploads")
    assert r_inbox.status_code == 200
    inbox = r_inbox.json()
    assert inbox["total_uploads"] == 1
    entry = inbox["items"][0]
    assert entry["job_id"] == job_id
    assert entry["has_edited_schematic"] is True
    assert entry["sliced_sheet_id"] is None

    # 3. Studio upload detail & image routes work
    r_det = studio_client.get(f"/api/training-data/uploads/{job_id}")
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["has_edited_schematic"] is True
    assert det["edited_schematic"]["title"] == "Customer Edited Preamp"
    assert det["preview_urls"]["original"] == f"/api/training-data/uploads/{job_id}/image/original"

    r_img = studio_client.get(det["preview_urls"]["original"])
    assert r_img.status_code == 200
    with Image.open(io.BytesIO(r_img.content)) as im:
        assert im.size == (715, 647)

    # 4. Studio slices the Storefront upload into training tiles
    r_slice = studio_client.post(
        f"/api/training-data/uploads/{job_id}/slice",
        json={"brand": "Pioneer", "model": "SX-550", "sheet_name": "Mic Preamp Upload"},
    )
    assert r_slice.status_code == 200, r_slice.text
    manifest = r_slice.json()
    assert manifest["active_tiles"] >= 1
    assert manifest["source_job_id"] == job_id
    assert (train_root / "sources" / "ingested" / manifest["sheet_id"] / "sheet_manifest.json").is_file()

    # Inbox now links the upload to the sliced sheet
    r_inbox2 = studio_client.get("/api/training-data/uploads")
    assert r_inbox2.json()["items"][0]["sliced_sheet_id"] == manifest["sheet_id"]


def test_studio_full_sheet_upload_auto_tiling_and_issue_queue_lifecycle(dual_apps):
    _, studio_client, _, _, train_root = dual_apps

    # 1. Upload a large 2400x1800 schematic image into R&D Studio -> auto-tiled into > 1 tiles
    png_bytes = _make_large_synthetic_sheet_png(2400, 1800)
    r_up = studio_client.post(
        "/api/training-data/sheets/upload",
        files={"file": ("marantz_2270_amp.png", png_bytes, "image/png")},
        data={"brand": "Marantz", "model": "2270", "sheet_name": "Main Amp Sheet"},
    )
    assert r_up.status_code == 200, r_up.text
    manifest = r_up.json()
    sheet_id = manifest["sheet_id"]
    assert manifest["width"] == 2400 and manifest["height"] == 1800
    assert manifest["active_tiles"] >= 2
    assert len(manifest["tiles"]) == manifest["active_tiles"]

    # Sheet appears in /sheets list and serves resized preview for Tile Map
    r_list = studio_client.get("/api/training-data/sheets")
    assert r_list.status_code == 200
    assert any(s["sheet_id"] == sheet_id for s in r_list.json()["sheets"])

    r_prev = studio_client.get(f"/api/training-data/sheets/{sheet_id}/image?max_dim=600")
    assert r_prev.status_code == 200
    with Image.open(io.BytesIO(r_prev.content)) as im:
        assert max(im.size) <= 600

    # Tiles are immediately searchable in TrainingDataCatalog under ingested_sheets
    r_items = studio_client.get("/api/training-data/items?dataset=ingested_sheets")
    assert r_items.status_code == 200
    items_data = r_items.json()
    assert items_data["total"] == manifest["active_tiles"]
    first_item_id = manifest["tiles"][0]["item_id"]

    # 2. Flag a recognition issue on the first sliced tile -> auto-generates crop PNG & Markdown brief
    r_iss = studio_client.post(
        "/api/training-data/issues",
        json={
            "item_id": first_item_id,
            "bbox": [100, 120, 180, 140],
            "category": "wiring",
            "note": "Secondary coil pin shorted to core line",
            "active_layer": "layer_lines",
            "sheet_id": sheet_id,
            "context": {"nearby_components": ["L101(ind)", "C12(cap)"], "erc_summary": "1 err"},
        },
    )
    assert r_iss.status_code == 200, r_iss.text
    issue = r_iss.json()
    issue_id = issue["id"]
    assert issue["status"] == "open"
    assert issue["has_crop"] is True
    assert issue["crop_url"] == f"/api/training-data/issues/{issue_id}/crop"

    # Verify crop PNG bytes & dimensions
    r_crop = studio_client.get(issue["crop_url"])
    assert r_crop.status_code == 200
    assert r_crop.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(r_crop.content)) as crop_im:
        assert crop_im.width >= 180 and crop_im.height >= 140

    # Verify Markdown brief
    r_brief = studio_client.get(issue["brief_url"])
    assert r_brief.status_code == 200
    md = r_brief.json()["markdown"]
    assert issue_id in md
    assert "WIRING" in md
    assert "Secondary coil pin shorted to core line" in md
    assert "L101(ind)" in md

    # Filter & update status -> verified
    r_q = studio_client.get("/api/training-data/issues?status=open&category=wiring")
    assert r_q.status_code == 200
    assert r_q.json()["filtered_total"] == 1

    r_patch = studio_client.patch(
        f"/api/training-data/issues/{issue_id}",
        json={"status": "verified"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["status"] == "verified"

    r_open = studio_client.get("/api/training-data/issues?status=open")
    assert r_open.json()["filtered_total"] == 0
    assert r_open.json()["open_count"] == 0

    # Delete removes issue & crop file cleanly
    r_del = studio_client.delete(f"/api/training-data/issues/{issue_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert not (train_root / "issues" / "crops" / f"{issue_id}.png").exists()
