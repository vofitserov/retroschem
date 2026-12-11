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

from backend import main as main_mod
from backend.storage_payments import PRICE_CENTS, SchematicStore

_TILE01 = Path(__file__).resolve().parent / "tile_benchmark" / "tiles_sx550_hires" / "tile_01_mic_preamp.png"


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite + training_store directory."""
    test_store = SchematicStore(data_dir=tmp_path / "data")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    return TestClient(main_mod.app), test_store


def test_storefront_homepage_and_workbench_routes(isolated_client):
    client, _ = isolated_client
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "$1" in r_home.text
    assert "storefront.js" in r_home.text

    r_wb = client.get("/workbench.html")
    assert r_wb.status_code == 200
    assert "js/app.js" in r_wb.text


def test_upload_stores_training_data_and_enforces_1_dollar_payment_gate(isolated_client):
    client, store = isolated_client
    assert _TILE01.exists(), "Expected Pioneer SX-550 hi-res tile fixture"

    # 1. Upload schematic image with store_for_training=true
    with _TILE01.open("rb") as fh:
        r_up = client.post(
            "/api/jobs/upload",
            files={"file": ("tile_01_mic_preamp.png", fh, "image/png")},
            data={"store_for_training": "true"},
        )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    job_id = job["job_id"]

    # Rendered representation is returned immediately, but downloads are locked ($1.00)
    assert job["paid"] is False
    assert job["price_cents"] == PRICE_CENTS == 100
    assert job["download_token"] is None
    assert "asc" not in job
    assert "cir" not in job
    assert len(job["schematic"]["components"]) >= 12
    assert job["training_archive"]["stored"] is True
    assert job["training_archive"]["yolo_label_count"] >= 12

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

    # 6. Training archive stats reflect stored upload and paid unlock
    r_stats = client.get("/api/store/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["total_uploads"] == 1
    assert stats["training_samples"] == 1
    assert stats["paid_downloads"] == 1
    assert stats["total_labeled_symbols"] >= 12


def test_stripe_webhook_hmac_verification_unlocks_job(isolated_client, monkeypatch: pytest.MonkeyPatch):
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
