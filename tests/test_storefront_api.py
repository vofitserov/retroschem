"""
End-to-end tests for the RetroSchem Upload -> Store for Training -> Render -> $1 Paid Download website.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as main_mod
from backend.fullres_previews import VALID_LAYERS, FullResAssetCache
from backend.storage_payments import PRICE_CENTS, SchematicStore

_TILE01 = Path(__file__).resolve().parent / "tile_benchmark" / "tiles_sx550_hires" / "tile_01_mic_preamp.png"
_FULL_SX550 = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite + training_store directory."""
    test_store = SchematicStore(data_dir=tmp_path / "data")
    test_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.setattr(main_mod, "asset_cache", test_assets)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("RETROSCHEM_BILLING_MODE", raising=False)
    return TestClient(main_mod.app), test_store


def test_storefront_homepage_and_workbench_routes(isolated_client):
    client, _ = isolated_client
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "storefront.js" in r_home.text
    assert "Free Export" in r_home.text
    assert "/training.html" not in r_home.text
    assert "Training Archive" not in r_home.text

    r_wb = client.get("/workbench.html")
    assert r_wb.status_code == 200
    assert "js/app.js" in r_wb.text


def test_default_free_storefront_exports_edited_schematic_and_persists(isolated_client):
    client, store = isolated_client
    assert _TILE01.exists(), "Expected Pioneer SX-550 hi-res tile fixture"

    with _TILE01.open("rb") as fh:
        r_up = client.post(
            "/api/jobs/upload",
            files={"file": ("tile_01_mic_preamp.png", fh, "image/png")},
        )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    job_id = job["job_id"]

    # Free mode unlocks immediately without leaking internal training archive metadata
    assert job["payment_mode"] == "free"
    assert job["price_display"] == "Free"
    assert job["paid"] is True
    assert "training_archive" not in job
    assert len(job["schematic"]["components"]) >= 12

    # Public stats expose only public billing config & demo tiles
    r_stats = client.get("/api/store/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["payment_mode"] == "free"
    assert "total_uploads" not in stats

    # Direct free download works without payment gate
    r_asc = client.get(f"/api/jobs/{job_id}/download/asc")
    assert r_asc.status_code == 200
    assert r_asc.text.startswith("Version 4\n")

    # Edited-schematic export reflects user edits AND saves edited_schematic.json for Studio
    edited_sch = json.loads(json.dumps(job["schematic"]))
    edited_sch["title"] = "User Tuned Mic Preamp"
    edited_sch["components"][0]["value"] = "47k_USER_EDIT"
    r_exp = client.post(f"/api/jobs/{job_id}/export/asc", json=edited_sch)
    assert r_exp.status_code == 200, r_exp.text
    assert "47k_USER_EDIT" in r_exp.text
    assert (store.training_dir / job_id / "edited_schematic.json").is_file()

    # Original upload was silently persisted for R&D Studio
    archive = store.list_training_archive()
    assert archive["total_uploads"] == 1
    assert archive["training_samples"] == 1


def test_upload_stores_training_data_and_enforces_1_dollar_payment_gate(isolated_client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RETROSCHEM_BILLING_MODE", "demo")
    client, store = isolated_client
    assert _TILE01.exists(), "Expected Pioneer SX-550 hi-res tile fixture"

    # 1. Upload schematic image
    with _TILE01.open("rb") as fh:
        r_up = client.post(
            "/api/jobs/upload",
            files={"file": ("tile_01_mic_preamp.png", fh, "image/png")},
        )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    job_id = job["job_id"]

    # Rendered representation is returned immediately, but downloads are locked ($1.00) in demo mode
    assert job["paid"] is False
    assert job["price_cents"] == PRICE_CENTS == 100
    assert job["download_token"] is None
    assert "asc" not in job
    assert "cir" not in job
    assert "training_archive" not in job
    assert len(job["schematic"]["components"]) >= 12

    # 2. Verify raw upload + training crop + YOLO pose labels + metadata were persisted on disk
    job_dir = store.training_dir / job_id
    assert (job_dir / "original.png").exists()
    assert (job_dir / "training_input.png").exists()
    assert (job_dir / "yolo_pose_labels.txt").exists()
    assert (job_dir / "schematic.json").exists()
    assert (job_dir / "metadata.json").exists()
    yolo_lines = [ln for ln in (job_dir / "yolo_pose_labels.txt").read_text().splitlines() if ln.strip()]
    assert len(yolo_lines) >= 12
    # Each YOLO pose label has 1 class + 4 bbox + 4*3 keypoints = 17 tokens
    assert len(yolo_lines[0].split()) == 17

    # 3. Attempting to download BEFORE payment MUST return HTTP 402 Payment Required
    for fmt in ("asc", "cir", "json", "svg", "zip"):
        r_blocked = client.get(f"/api/jobs/{job_id}/download/{fmt}")
        assert r_blocked.status_code == 402
        r_bad_tok = client.get(f"/api/jobs/{job_id}/download/{fmt}?token=forged_token")
        assert r_bad_tok.status_code == 402

    # 4. Create $1.00 checkout order and confirm local test payment
    r_chk = client.post(f"/api/jobs/{job_id}/checkout", json={"buyer_email": "test@example.com"})
    assert r_chk.status_code == 200
    chk = r_chk.json()
    assert chk["mode"] == "demo"
    assert chk["price_cents"] == 100
    assert chk["already_paid"] is False

    r_conf = client.post(
        f"/api/jobs/{job_id}/checkout/confirm",
        json={"order_id": chk["order_id"], "buyer_email": "test@example.com"},
    )
    assert r_conf.status_code == 200
    paid_job = r_conf.json()
    assert paid_job["paid"] is True
    token = paid_job["download_token"]
    assert token and len(token) >= 24

    # 5. All 5 download formats now succeed with valid token (and still reject forged tokens!)
    assert client.get(f"/api/jobs/{job_id}/download/asc?token=wrong").status_code == 402

    r_asc = client.get(f"/api/jobs/{job_id}/download/asc?token={token}")
    assert r_asc.status_code == 200
    assert r_asc.text.startswith("Version 4\n")

    r_cir = client.get(f"/api/jobs/{job_id}/download/cir?token={token}")
    assert r_cir.status_code == 200
    assert ".end" in r_cir.text

    r_json = client.get(f"/api/jobs/{job_id}/download/json?token={token}")
    assert r_json.status_code == 200
    parsed_sch = r_json.json()
    assert len(parsed_sch["components"]) >= 12

    r_svg = client.get(f"/api/jobs/{job_id}/download/svg?token={token}")
    assert r_svg.status_code == 200
    assert "<svg" in r_svg.text

    r_zip = client.get(f"/api/jobs/{job_id}/download/zip?token={token}")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = set(zf.namelist())
        assert any(n.endswith(".asc") for n in names)
        assert any(n.endswith(".cir") for n in names)
        assert any(n.endswith("_schematic.json") for n in names)
        assert any(n.endswith(".svg") for n in names)

    # 6. Internal archive store reflects stored upload and paid unlock, while public stats stay minimal
    r_stats = client.get("/api/store/stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["payment_mode"] == "demo"
    assert "total_uploads" not in r_stats.json()

    archive = store.list_training_archive()
    assert archive["total_uploads"] == 1
    assert archive["training_samples"] == 1
    assert archive["paid_downloads"] == 1
    assert archive["total_labeled_symbols"] >= 12


def test_stripe_webhook_hmac_verification_unlocks_job(isolated_client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RETROSCHEM_BILLING_MODE", "demo")
    client, store = isolated_client
    r_demo = client.post("/api/jobs/demo/tile_01_mic_preamp")
    assert r_demo.status_code == 200
    job_id = r_demo.json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}/download/asc").status_code == 402

    webhook_secret = "whsec_test_retroschem_12345"
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", webhook_secret)

    event_body = json.dumps({
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "id": "cs_test_999",
                "payment_intent": "pi_test_999",
                "payment_status": "paid",
                "customer_email": "buyer@example.com",
                "metadata": {"job_id": job_id},
            }
        },
    }).encode("utf-8")

    # Bad signature must be rejected
    r_bad = client.post(
        "/api/payments/webhook",
        content=event_body,
        headers={"Stripe-Signature": f"t={int(time.time())},v1=deadbeef"},
    )
    assert r_bad.status_code == 400

    # Valid HMAC-SHA256 Stripe signature unlocks the job cleanly
    ts = str(int(time.time()))
    sig = hmac.new(webhook_secret.encode("utf-8"), f"{ts}.".encode("utf-8") + event_body, hashlib.sha256).hexdigest()
    r_ok = client.post(
        "/api/payments/webhook",
        content=event_body,
        headers={"Stripe-Signature": f"t={ts},v1={sig}"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["unlocked_job_id"] == job_id

    row = store.get_job_row(job_id)
    assert row is not None and row["paid"] == 1 and row["payment_provider"] == "stripe"
    r_dl = client.get(f"/api/jobs/{job_id}/download/asc?token={row['download_token']}")
    assert r_dl.status_code == 200
    assert r_dl.text.startswith("Version 4\n")


def test_fullres_job_and_workbench_asset_endpoints_small_and_sample(isolated_client):
    """Verify Storefront job image endpoints and Workbench asset endpoints preserve >=1.0x native resolution."""
    client, _ = isolated_client

    # 1. Storefront job image endpoints on standard tile (715x647)
    r_demo = client.post("/api/jobs/demo/tile_01_mic_preamp")
    assert r_demo.status_code == 200
    job = r_demo.json()
    job_id = job["job_id"]
    assert "preview_urls" in job
    for layer in VALID_LAYERS:
        url = job["preview_urls"][layer]
        assert url == f"/api/jobs/{job_id}/image/{layer}"
        r_img = client.get(url)
        assert r_img.status_code == 200
        with Image.open(io.BytesIO(r_img.content)) as im:
            assert im.size[0] >= 715 and im.size[1] >= 647
            if layer == "original":
                assert im.size == (715, 647)

    # 2. Workbench /api/extract returns asset_id + preview_urls backed by /api/assets/{asset_id}/{layer}
    with _TILE01.open("rb") as fh:
        r_ext = client.post(
            "/api/extract",
            files={"file": ("tile_01_mic_preamp.png", fh, "image/png")},
            data={"enable_ocr": "true"},
        )
    assert r_ext.status_code == 200
    ext = r_ext.json()
    asset_id = ext["asset_id"]
    assert asset_id
    for layer in VALID_LAYERS:
        url = ext["preview_urls"][layer]
        assert url == f"/api/assets/{asset_id}/{layer}"
        r_img = client.get(url)
        assert r_img.status_code == 200
        with Image.open(io.BytesIO(r_img.content)) as im:
            assert im.size[0] >= 715 and im.size[1] >= 647
            if layer == "original":
                assert im.size == (715, 647)

    assert client.get(f"/api/assets/{asset_id}/invalid_layer").status_code == 400
    assert client.get("/api/assets/missing_asset/original").status_code == 404

    # 3. Workbench /api/samples/{id}/load also exposes preview_urls
    r_sam = client.post("/api/samples/ce_preamp/load?mode=reference")
    assert r_sam.status_code == 200
    sam = r_sam.json()
    assert sam.get("asset_id")
    r_orig = client.get(sam["preview_urls"]["original"])
    assert r_orig.status_code == 200
    with Image.open(io.BytesIO(r_orig.content)) as im:
        assert im.size == (sam["meta"]["orig_width"], sam["meta"]["orig_height"])


@pytest.mark.skipif(not _FULL_SX550.is_file(), reason="Full Pioneer SX-550 scan not present")
def test_workbench_extract_large_sheet_serves_full_9527x6806_assets(isolated_client):
    """Verify Workbench POST /api/extract on 9527x6806 serves all 5 diagnostic layers at exact 9527x6806 (zero 2400px cap)."""
    client, _ = isolated_client

    with _FULL_SX550.open("rb") as fh:
        r_ext = client.post(
            "/api/extract",
            files={"file": ("pioneer_sx550.png", fh, "image/png")},
            data={"enable_ocr": "false"},
        )
    assert r_ext.status_code == 200, r_ext.text
    ext = r_ext.json()
    assert ext["meta"]["orig_width"] == 9527
    assert ext["meta"]["orig_height"] == 6806
    asset_id = ext["asset_id"]
    assert ext["previews"]["detections"].startswith("data:image/png;base64,")

    for layer in VALID_LAYERS:
        url = ext["preview_urls"][layer]
        assert url == f"/api/assets/{asset_id}/{layer}"
        r_img = client.get(url)
        assert r_img.status_code == 200, f"GET {url} failed"
        assert r_img.headers.get("X-Full-Resolution") == "true"
        assert r_img.headers.get("X-Image-Width") == "9527"
        assert r_img.headers.get("X-Image-Height") == "6806"
        with Image.open(io.BytesIO(r_img.content)) as im:
            assert im.size == (9527, 6806), f"Workbench asset layer {layer} was {im.size}, expected (9527, 6806)"


def test_cropped_large_sheet_serves_exact_native_crop_above_2400px(isolated_client):
    """Verify a cropped subcircuit > 2400px (e.g. 3000x2600 from 3600x3000) is served at exact native crop pixels (zero 2400px cap)."""
    client, _ = isolated_client

    # Build a crisp 3600x3000 schematic canvas with orthogonal wires so large-sheet tiling engages quickly
    import cv2
    import numpy as np

    canvas = np.full((3000, 3600, 3), 255, dtype=np.uint8)
    cv2.line(canvas, (400, 600), (3200, 600), (0, 0, 0), 4)
    cv2.line(canvas, (400, 2200), (3200, 2200), (0, 0, 0), 4)
    cv2.line(canvas, (1200, 600), (1200, 2200), (0, 0, 0), 4)
    cv2.line(canvas, (2400, 600), (2400, 2200), (0, 0, 0), 4)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    png_bytes = buf.tobytes()

    # Crop 0.05..0.8833 (3000px wide) x 0.05..0.9166 (2600px tall)
    r_up = client.post(
        "/api/jobs/upload",
        files={"file": ("large_crop_test.png", png_bytes, "image/png")},
        data={
            "store_for_training": "true",
            "crop_x": "0.05",
            "crop_y": "0.05",
            "crop_w": str(3000 / 3600),
            "crop_h": str(2600 / 3000),
        },
    )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    expected_w = job["meta"]["orig_width"]
    expected_h = job["meta"]["orig_height"]
    assert expected_w == 3000 and expected_h == 2600

    for layer in VALID_LAYERS:
        r_img = client.get(job["preview_urls"][layer])
        assert r_img.status_code == 200
        with Image.open(io.BytesIO(r_img.content)) as im:
            assert im.size == (expected_w, expected_h), f"Cropped layer {layer} was {im.size}, expected ({expected_w}, {expected_h})"
