"""
End-to-end verification tests for Universal Zoom & Pan across all 8 schematic views
(Storefront `/` and Workbench `/workbench.html`) and the full-sheet Pioneer SX-550
demo endpoint (`POST /api/jobs/demo/full_sx550_hires`).
"""

from __future__ import annotations

import io
import re
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as main_mod
from backend.fullres_previews import VALID_LAYERS, FullResAssetCache
from backend.storage_payments import SchematicStore

_FULL_SX550 = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite + training_store."""
    test_store = SchematicStore(data_dir=tmp_path / "data")
    test_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.setattr(main_mod, "asset_cache", test_assets)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    return TestClient(main_mod.app), test_store


def _extract_html_ids(html: str) -> list[str]:
    return re.findall(r'\bid="([^"]+)"', html)


def _extract_js_dollar_ids(js_source: str) -> set[str]:
    return set(re.findall(r'\$\("([^"]+)"\)', js_source))


def test_all_frontend_pages_and_zoom_assets_serve_200(isolated_client):
    """Verify Storefront, Workbench, CSS, and all ES zoom modules serve HTTP 200 OK."""
    client, _ = isolated_client
    routes = [
        "/",
        "/workbench.html",
        "/css/tokens.css",
        "/css/layered_viewer.css",
        "/css/storefront.css",
        "/css/workbench.css",
        "/js/ui_utils.js",
        "/js/zoom_viewer.js",
        "/js/storefront.js",
        "/js/canvas.js",
        "/js/app.js",
    ]
    for route in routes:
        resp = client.get(route)
        assert resp.status_code == 200, f"GET {route} failed with {resp.status_code}"
        assert len(resp.text.strip()) > 100, f"GET {route} returned unexpectedly tiny body"


def test_zoom_viewer_and_canvas_module_apis(isolated_client):
    """Verify ImageZoomViewer, CropZoomController, and SchematicEditor expose complete zoom & pan APIs."""
    client, _ = isolated_client

    zv_js = client.get("/js/zoom_viewer.js").text
    # Reusable GPU-accelerated raster image zoom/pan controller
    assert "export class ImageZoomViewer" in zv_js
    for method in (
        "fit(",
        "zoomIn(",
        "zoomOut(",
        "setZoom(",
        "reset100(",
        "getZoom(",
        "getZoomPercent(",
        "destroy(",
    ):
        assert method in zv_js, f"Missing ImageZoomViewer method: {method}"
    for feature in (
        "transformOrigin",
        "translate(",
        "scale(",
        '"wheel"',
        "ctrlKey",
        '"pointerdown"',
        '"dblclick"',
        "ResizeObserver",
        "onZoomChange",
        "onImageLoad",
        "getNaturalSize(",
    ):
        assert feature in zv_js, f"Missing ImageZoomViewer feature: {feature}"
    assert "0.005" in zv_js, "Expected ImageZoomViewer/CropZoomController to support fitting huge 9527x6806 images"

    # Zoomable & pannable crop canvas controller + shared modal helper
    assert "export class CropZoomController" in zv_js
    assert "export function createCropModal" in zv_js
    for feature in ("togglePanMode(", "setPanMode(", '"Space"', "getSelection(", "zoomIn(", "zoomOut(", "fit("):
        assert feature in zv_js, f"Missing CropZoomController feature: {feature}"
    assert "controller.zoomIn()" in zv_js and "controller.zoomOut()" in zv_js and "controller.fit()" in zv_js

    # Interactive schematic editor canvas zoom range & public methods
    canvas_js = client.get("/js/canvas.js").text
    assert "export class SchematicEditor" in canvas_js
    for method in ("zoomIn(", "zoomOut(", "setZoom(", "resetZoom(", "getZoomPercent(", "fitToView(", "getGhostResolution("):
        assert method in canvas_js, f"Missing SchematicEditor method: {method}"
    assert "onZoomChange" in canvas_js
    assert "onGhostLoad" in canvas_js
    assert '"wheel"' in canvas_js and "ctrlKey" in canvas_js
    assert "minZoom = 0.1" in canvas_js
    assert "maxZoom = 6.0" in canvas_js


def test_storefront_has_wired_zoom_for_all_views_and_full_sheet_demo(isolated_client):
    """Verify Storefront (`/`) wires zoom controls across Rendered Canvas, 3 Raster Views, Crop Modal, and Full SX-550 chip."""
    client, _ = isolated_client
    html = client.get("/").text
    js = client.get("/js/storefront.js").text

    # No duplicate DOM IDs and all JS $("...") IDs exist in HTML
    ids = _extract_html_ids(html)
    dups = [k for k, v in Counter(ids).items() if v > 1]
    assert not dups, f"Duplicate DOM IDs in index.html: {dups}"
    missing = _extract_js_dollar_ids(js) - set(ids)
    assert not missing, f"storefront.js references missing index.html DOM IDs: {sorted(missing)}"

    # Imports & instantiations
    assert "ImageZoomViewer" in js and "createCropModal" in js and "./zoom_viewer.js" in js
    assert "SchematicEditor" in js and "./canvas.js" in js
    assert "new ImageZoomViewer" in js
    assert "createCropModal(" in js

    # Views 1-4: Rendered Schematic Canvas + Raster Layer Views (AI Detections, Wire Graph, Original)
    for dom_id in (
        "renderCanvas",
        "imageLayerWrap",
        "layerPreviewImg",
        "layerLegend",
        "viewerZoomToolbar",
        "btnViewerZoomOut",
        "btnViewerZoomReset",
        "btnViewerZoomIn",
        "btnFitCanvas",
    ):
        assert f'id="{dom_id}"' in html, f"Missing storefront viewer DOM ID: {dom_id}"
    for view_tab in ('data-view="schematic"', 'data-view="detections"', 'data-view="layer_lines"', 'data-view="original"'):
        assert view_tab in html

    # Unified toolbar routes zoom actions to both renderer and layerZoomViewer
    assert "renderer.zoomIn()" in js and "layerZoomViewer.zoomIn()" in js
    assert "renderer.zoomOut()" in js and "layerZoomViewer.zoomOut()" in js
    assert "renderer.resetZoom()" in js and "layerZoomViewer.reset100()" in js
    assert "renderer.fitToView()" in js and "layerZoomViewer.fit()" in js

    # View 5: Crop Subcircuit Dialog zoom + pan controls (wired via shared createCropModal)
    for dom_id in (
        "cropDialog",
        "cropCanvas",
        "btnCropPanMode",
        "cropZoomToolbar",
        "btnCropZoomOut",
        "btnCropZoomReset",
        "btnCropZoomIn",
        "btnCropZoomFit",
    ):
        assert f'id="{dom_id}"' in html, f"Missing storefront crop zoom DOM ID: {dom_id}"
    assert "cropModal?.open(" in js

    # Full-sheet Pioneer SX-550 demo button, tiling stats & full-resolution URL/HUD wiring
    assert 'data-demo="full_sx550_hires"' in html
    assert 'id="badgeTilingSummary"' in html
    assert 'id="layerResolutionBadge"' in html
    assert 'id="hudGhostRes"' in html
    assert "tiling_stats" in js
    assert "detected_modules" in js
    assert "preview_urls" in js
    assert "getJobLayerUrl(" in js
    assert "getJobOriginalUrl(" in js
    zv_js = client.get("/js/zoom_viewer.js").text
    assert "Full Scale" in zv_js


def test_workbench_has_wired_zoom_for_canvas_cv_inspector_lightbox_and_crop(isolated_client):
    """Verify Workbench (`/workbench.html`) wires zoom controls across Canvas, CV Inspector, Lightbox Dialog, and Crop Modal."""
    client, _ = isolated_client
    html = client.get("/workbench.html").text
    js = client.get("/js/app.js").text

    # No duplicate static DOM IDs and all JS $("...") IDs exist in HTML or dynamic templates
    ids = _extract_html_ids(html)
    dups = [k for k, v in Counter(ids).items() if v > 1]
    assert not dups, f"Duplicate DOM IDs in workbench.html: {dups}"
    dynamic_ids = set(_extract_html_ids(js))
    missing = _extract_js_dollar_ids(js) - (set(ids) | dynamic_ids)
    assert not missing, f"app.js references missing workbench.html DOM IDs: {sorted(missing)}"

    # Imports & instantiations
    assert "ImageZoomViewer" in js and "createCropModal" in js and "./zoom_viewer.js" in js
    assert "SchematicEditor" in js and "./canvas.js" in js
    assert js.count("new ImageZoomViewer") >= 2, "Expected ImageZoomViewer for both left-dock CV Inspector and full-screen Lightbox"
    assert "createCropModal(" in js

    # View 6: Main Interactive Schematic Editor Canvas zoom toolbar
    for dom_id in (
        "schematicCanvas",
        "canvasZoomToolbar",
        "btnCanvasZoomOut",
        "btnCanvasZoomReset",
        "btnCanvasZoomIn",
        "btnFitView",
    ):
        assert f'id="{dom_id}"' in html, f"Missing workbench canvas zoom DOM ID: {dom_id}"
    assert "editor.zoomOut()" in js and "editor.resetZoom()" in js and "editor.zoomIn()" in js and "editor.fitToView()" in js

    # View 7: Left-dock CV Inspector zoom bar + Full-Screen Lightbox Dialog (<dialog id="cvZoomDialog">)
    for dom_id in (
        "previewWrap",
        "cvPreviewImg",
        "cvZoomBar",
        "cvZoomToolbar",
        "btnCvZoomOut",
        "btnCvZoomReset",
        "btnCvZoomIn",
        "btnCvZoomFit",
        "btnCvExpand",
        "cvZoomDialog",
        "cvLightboxTabs",
        "cvLightboxWrap",
        "cvLightboxImg",
        "cvLightboxZoomToolbar",
        "btnLightboxZoomOut",
        "btnLightboxZoomReset",
        "btnLightboxZoomIn",
        "btnLightboxZoomFit",
        "btnCloseCvZoom",
        "btnDoneCvZoom",
    ):
        assert f'id="{dom_id}"' in html, f"Missing workbench CV inspector / lightbox DOM ID: {dom_id}"
    assert "cvZoomViewer.zoomIn()" in js and "cvZoomViewer.zoomOut()" in js and "cvZoomViewer.fit()" in js
    assert "cvLightboxZoom.zoomIn()" in js and "cvLightboxZoom.zoomOut()" in js and "cvLightboxZoom.fit()" in js

    # View 8: Workbench Crop Subcircuit Dialog zoom + pan controls (wired via shared createCropModal)
    for dom_id in (
        "cropDialog",
        "cropCanvas",
        "btnCropPanMode",
        "cropZoomToolbar",
        "btnCropZoomOut",
        "btnCropZoomReset",
        "btnCropZoomIn",
        "btnCropZoomFit",
    ):
        assert f'id="{dom_id}"' in html, f"Missing workbench crop zoom DOM ID: {dom_id}"
    assert "cropModal," in js

    # Full-resolution URL preference & resolution HUD badges across Workbench views
    for dom_id in ("cvPreviewResBadge", "cvLightboxResBadge", "hudGhostRes"):
        assert f'id="{dom_id}"' in html, f"Missing workbench resolution HUD DOM ID: {dom_id}"
    assert "preview_urls" in js
    assert "previewUrls" in js
    assert "getLayerSrc(" in js
    zv_js = client.get("/js/zoom_viewer.js").text
    assert "Full Scale" in zv_js


@pytest.mark.skipif(not _FULL_SX550.is_file(), reason="Full Pioneer SX-550 scan not present")
def test_full_sx550_hires_demo_endpoint_end_to_end(isolated_client):
    """Verify POST /api/jobs/demo/full_sx550_hires runs tiled full-sheet extraction, returns tiling metadata & $1 downloads."""
    client, _ = isolated_client

    r_demo = client.post("/api/jobs/demo/full_sx550_hires?store_for_training=true")
    assert r_demo.status_code == 200, r_demo.text
    job = r_demo.json()
    job_id = job["job_id"]

    # Native 9527x6806 dimensions preserved & large-sheet tiling engaged
    meta = job["meta"]
    assert meta["orig_width"] == 9527
    assert meta["orig_height"] == 6806
    assert meta.get("large_sheet_tiled") is True
    assert isinstance(meta.get("tiling_stats"), dict)
    tstats = meta["tiling_stats"]
    assert tstats.get("active_tiles", tstats.get("active_count", 0)) >= 10
    assert tstats.get("skipped_tiles", tstats.get("skipped_count", 0)) >= 1

    # Rich full-sheet extraction & crisp zoomable preview layers (backward-compatible base64 + full-res HTTP URLs)
    comps = job["schematic"]["components"]
    assert len(comps) >= 150, f"Expected >= 150 full-sheet components, got {len(comps)}"
    for layer in ("original", "detections", "wires"):
        assert job["previews"].get(layer, "").startswith("data:image/png;base64,"), f"Missing preview layer: {layer}"

    # Verify ALL 5 full-resolution HTTP endpoints serve EXACT 9527x6806 native pixels (ZERO 2400px downscale!)
    preview_urls = job.get("preview_urls")
    assert isinstance(preview_urls, dict)
    for layer in VALID_LAYERS:
        url = preview_urls.get(layer)
        assert url == f"/api/jobs/{job_id}/image/{layer}"
        r_img = client.get(url)
        assert r_img.status_code == 200, f"GET {url} failed: {r_img.text}"
        assert r_img.headers.get("X-Full-Resolution") == "true"
        assert r_img.headers.get("X-Image-Width") == "9527"
        assert r_img.headers.get("X-Image-Height") == "6806"
        with Image.open(io.BytesIO(r_img.content)) as im:
            assert im.size == (9527, 6806), f"Layer {layer} downscaled to {im.size}, expected (9527, 6806)"

    # Second hit should serve from fullres_cache cleanly at exact native resolution
    r_det_cached = client.get(preview_urls["detections"])
    assert r_det_cached.status_code == 200
    with Image.open(io.BytesIO(r_det_cached.content)) as im:
        assert im.size == (9527, 6806)

    # Invalid layer / unknown job error codes
    assert client.get(f"/api/jobs/{job_id}/image/nonexistent").status_code == 400
    assert client.get("/api/jobs/doesnotexist/image/original").status_code == 404

    # Stored training_input.png is also full native 9527x6806 (zero 2400px cap)
    job_dir = isolated_client[1].training_dir / job_id
    with Image.open(job_dir / "training_input.png") as im_tr:
        assert im_tr.size == (9527, 6806)

    # $1 paywall still enforced before checkout, unlocked cleanly after checkout confirmation
    assert job["paid"] is False
    assert client.get(f"/api/jobs/{job_id}/download/asc").status_code == 402

    r_chk = client.post(f"/api/jobs/{job_id}/checkout", json={"buyer_email": "zoomqa@example.com"})
    assert r_chk.status_code == 200
    order_id = r_chk.json()["order_id"]

    r_conf = client.post(
        f"/api/jobs/{job_id}/checkout/confirm",
        json={"order_id": order_id, "buyer_email": "zoomqa@example.com"},
    )
    assert r_conf.status_code == 200
    token = r_conf.json()["download_token"]
    assert token

    r_asc = client.get(f"/api/jobs/{job_id}/download/asc?token={token}")
    assert r_asc.status_code == 200
    assert r_asc.text.startswith("Version 4\n")

    r_cir = client.get(f"/api/jobs/{job_id}/download/cir?token={token}")
    assert r_cir.status_code == 200
    assert ".end" in r_cir.text
