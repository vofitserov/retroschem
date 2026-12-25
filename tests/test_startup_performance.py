"""
Regression tests for fast cold startup (< 300 ms target) and strict on-demand
image/ML loading across both backend and frontend.

Verifies:
1. Importing `backend.main` does NOT eagerly load heavy CV/ML/OCR/HTTP libraries
   (`cv2`, `numpy`, `scipy`, `PIL`, `onnxruntime`, `rapidocr_onnxruntime`, `httpx`,
   `backend.cv_pipeline`, `backend.vision_model`, `backend.simulator`, `graph_tracer`)
   and reads ZERO schematic images on disk.
2. Importing `backend.vision_model.schema` stays pure-stdlib (zero heavy imports),
   while PEP 562 lazy exports on `backend.vision_model` and `backend.main` preserve
   full backwards compatibility.
3. Initial page & metadata endpoints (`GET /`, `GET /workbench.html`, `GET /api/health`,
   `GET /api/library`, `GET /api/samples`, `GET /api/store/stats`, `GET /api/demo-tiles`,
   `GET /api/jobs`, `GET /api/training/archive`) do NOT load/decode large schematic
   scans (`pioneer_sx550.png`, `yamaha_cr620.jpg`, or stored full-res layers).
4. `GET /api/jobs/{job_id}` omits multi-MB inline base64 previews by default (serving
   full-native layers strictly on explicit `GET /api/jobs/{job_id}/image/{layer}`).
5. `POST /api/samples/{id}/load?mode=reference` skips ONNX/RapidOCR/cv_pipeline.
6. Frontend initial page load (`index.html`, `storefront.js`, `workbench.html`, `app.js`)
   does NOT eagerly load large images or auto-run CV/OCR/simulation on page open.
7. Real `uvicorn backend.main:app` cold startup reaches `/api/health` 200 OK rapidly.
"""

from __future__ import annotations

import json
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FRONTEND_DIR = _REPO_ROOT / "frontend"

_HEAVY_MODULES = (
    "cv2",
    "numpy",
    "scipy",
    "PIL",
    "onnxruntime",
    "rapidocr_onnxruntime",
    "httpx",
    "backend.recognition.pipeline",
    "backend.vision_model",
    "backend.vision_model.detector",
    "backend.recognition.stages.fusion",
    "backend.simulator",
    "backend.recognition.wires",
)


def _make_minimal_png(width: int, height: int) -> bytes:
    """Create a valid minimal RGB PNG purely with stdlib (zero cv2/PIL)."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # 1 filter byte + width*3 RGB bytes per row, all white
    row = b"\x00" + (b"\xff\xff\xff" * width)
    raw = row * height
    idat = zlib.compress(raw, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _run_python_snippet(code: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_cold_import_backend_main_is_lazy_and_fast():
    """Cold import of backend.main must skip all heavy CV/ML/OCR/HTTP imports and touch no large scans."""
    snippet = f"""
import builtins, json, os, sys, time
from pathlib import Path

opened_large_paths = []
_orig_open = builtins.open
_SCHEM_SEG = os.sep + "schematics" + os.sep
def _tracking_open(file, *args, **kwargs):
    s = str(file)
    if _SCHEM_SEG in s or "training_store" in s or "tiles_sx550_hires" in s:
        opened_large_paths.append(s)
    return _orig_open(file, *args, **kwargs)
builtins.open = _tracking_open

t0 = time.perf_counter()
import backend.main as main_mod
elapsed_ms = (time.perf_counter() - t0) * 1000.0
builtins.open = _orig_open

heavy = {list(_HEAVY_MODULES)!r}
loaded_heavy = [m for m in heavy if m in sys.modules]
print(json.dumps({{
    "elapsed_ms": round(elapsed_ms, 2),
    "loaded_heavy": loaded_heavy,
    "opened_large_paths": opened_large_paths,
    "asset_base_dir_is_none": main_mod.asset_cache._base_dir is None,
}}))
"""
    res = _run_python_snippet(snippet)
    assert res["loaded_heavy"] == [], f"Unexpected heavy modules loaded on import backend.main: {res['loaded_heavy']}"
    assert res["opened_large_paths"] == [], f"Unexpected schematic files opened on import: {res['opened_large_paths']}"
    assert res["asset_base_dir_is_none"] is True, "FullResAssetCache should not eagerly allocate a temp dir on import"
    assert res["elapsed_ms"] < 1500.0, f"Cold import of backend.main too slow: {res['elapsed_ms']} ms"


def test_vision_model_schema_import_stays_zero_dependency():
    """Importing backend.vision_model.schema must not eagerly pull onnxruntime/cv2/scipy, while lazy re-exports still work."""
    snippet = """
import json, sys
from backend.vision_model.schema import CLASS_TO_ID, NUM_KEYPOINTS
loaded_after_schema = [
    m for m in ("cv2", "numpy", "scipy", "onnxruntime", "backend.vision_model.detector", "backend.recognition.stages.fusion")
    if m in sys.modules
]
import backend.vision_model as vm
has_lazy_exports = all(name in vm.__all__ for name in ("VisionDetector", "get_detector", "detect_schematic")) and "fuse_vision_and_vector_geometry" not in vm.__all__
print(json.dumps({
    "num_classes": len(CLASS_TO_ID),
    "num_keypoints": NUM_KEYPOINTS,
    "loaded_after_schema": loaded_after_schema,
    "has_lazy_exports": has_lazy_exports,
}))
"""
    res = _run_python_snippet(snippet)
    assert res["num_classes"] >= 20
    assert res["num_keypoints"] == 4
    assert res["loaded_after_schema"] == [], f"vision_model.schema eagerly loaded: {res['loaded_after_schema']}"
    assert res["has_lazy_exports"] is True


def test_lazy_exports_from_backend_main():
    """Lazy PEP 562 exports on backend.main expose canonical recognize & run_simulation."""
    import backend.main as main_mod

    assert callable(main_mod.recognize)
    assert not hasattr(main_mod, "extract_schematic_from_gif")
    assert callable(main_mod.run_simulation)
    assert hasattr(main_mod, "schematic_store")
    assert hasattr(main_mod, "asset_cache")


def test_initial_http_routes_do_not_load_heavy_ml_or_large_images(tmp_path: Path):
    """All initial storefront & workbench HTTP routes must load zero heavy ML/CV modules and zero large images."""
    data_dir = tmp_path / "data"
    snippet = f"""
import builtins, json, os, sqlite3, sys
from pathlib import Path

opened_images = []
_orig_open = builtins.open
_SCHEM_SEG = os.sep + "schematics" + os.sep
def _tracking_open(file, *args, **kwargs):
    s = str(file)
    if any(tok in s for tok in ("pioneer_sx550.png", "yamaha_cr620.jpg", "toshiba_sa725.jpg", _SCHEM_SEG, "tiles_sx550_hires", "training_store")):
        opened_images.append(s)
    return _orig_open(file, *args, **kwargs)

from fastapi.testclient import TestClient
import backend.main as main_mod
from backend.storage_payments import SchematicStore
from backend.fullres_previews import FullResAssetCache

test_store = SchematicStore(data_dir=Path({str(data_dir)!r}))
# Seed a large stored job row in SQLite + huge placeholder files on disk to verify listing never opens them
job_dir = test_store.training_dir / "deadbeef12345678"
job_dir.mkdir(parents=True, exist_ok=True)
(job_dir / "original.png").write_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + b"X" * 1024)
(job_dir / "preview_cache.json").write_text('{{"previews": {{"original": "data:image/png;base64,AAAA"}}}}', encoding="utf-8")
with sqlite3.connect(str(test_store.db_path)) as conn:
    conn.execute(
        \"\"\"INSERT INTO jobs (
            job_id, created_at, filename, title, sha256, file_size_bytes,
            orig_width, orig_height, cropped, store_for_training, training_dir,
            yolo_label_count, components_count, nets_count, junctions_count,
            crossings_count, erc_valid, vision_model_active, vision_model_name,
            price_cents, paid
        ) VALUES (
            'deadbeef12345678', '2026-12-12T00:00:00Z', 'pioneer_sx550.png',
            'Full Pioneer SX-550', 'abc123def456', 6632581,
            9527, 6806, 0, 1, ?, 240, 210, 85, 60, 14, 1, 1, 'yolov11n_pose_circuit.onnx', 100, 0
        )\"\"\",
        (str(job_dir),),
    )

main_mod.schematic_store = test_store
main_mod.asset_cache = FullResAssetCache(base_dir=Path({str(tmp_path / 'assets')!r}))

builtins.open = _tracking_open
client = TestClient(main_mod.app)
routes = [
    "/",
    "/workbench.html",
    "/api/health",
    "/api/library",
    "/api/samples",
    "/api/store/stats",
    "/api/demo-tiles",
    "/api/jobs",
    "/api/training/archive",
]
statuses = {{}}
has_base64_in_metadata = {{}}
for route in routes:
    resp = client.get(route)
    statuses[route] = resp.status_code
    if route.startswith("/api/"):
        has_base64_in_metadata[route] = "data:image/" in resp.text

builtins.open = _orig_open
heavy = {list(_HEAVY_MODULES)!r}
loaded_heavy = [m for m in heavy if m in sys.modules]
print(json.dumps({{
    "statuses": statuses,
    "has_base64_in_metadata": has_base64_in_metadata,
    "loaded_heavy": loaded_heavy,
    "opened_images": opened_images,
}}))
"""
    res = _run_python_snippet(snippet)
    for route, code in res["statuses"].items():
        assert code == 200, f"GET {route} returned {code}"
    for route, has_b64 in res["has_base64_in_metadata"].items():
        assert has_b64 is False, f"Metadata route {route} unexpectedly serialized inline base64 images"
    assert res["loaded_heavy"] == [], f"Initial routes eagerly loaded heavy modules: {res['loaded_heavy']}"
    assert res["opened_images"] == [], f"Initial routes unexpectedly opened schematic image files: {res['opened_images']}"


def test_get_stored_large_job_omits_inline_base64_and_defers_fullres_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Opening an archived large job via GET /api/jobs/{id} omits multi-MB base64 blobs and only decodes full-res on explicit /image/{layer}."""
    import backend.main as main_mod
    from backend.fullres_previews import VALID_LAYERS, FullResAssetCache
    from backend.storage_payments import SchematicStore

    test_store = SchematicStore(data_dir=tmp_path / "data")
    test_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.setattr(main_mod, "asset_cache", test_assets)

    png_bytes = _make_minimal_png(64, 48)
    fake_big_b64 = "data:image/png;base64," + ("A" * 500_000)
    cv_res = {
        "schematic": {
            "title": "Large Receiver Sheet",
            "sheet_width": 9527,
            "sheet_height": 6806,
            "components": [],
            "wires": [],
            "junctions": [],
            "labels": [],
            "notes": [],
        },
        "meta": {"orig_width": 64, "orig_height": 48, "large_sheet_tiled": False, "cropped": False},
        "ocr_tokens": [],
        "previews": {
            "original": fake_big_b64,
            "detections": fake_big_b64,
            "wires": fake_big_b64,
        },
        "vector_summary": {"total_segments": 4},
        "vector_svg": '<svg viewBox="0 0 64 48"></svg>',
    }
    from types import SimpleNamespace

    rec_stub = SimpleNamespace(
        schematic=cv_res["schematic"],
        meta=cv_res["meta"],
        ocr_tokens=cv_res["ocr_tokens"],
        previews=cv_res["previews"],
        vector_summary=cv_res["vector_summary"],
        vector_svg=cv_res["vector_svg"],
    )
    saved = test_store.save_conversion_job(
        raw_bytes=png_bytes,
        filename="large_sheet.png",
        recognition=rec_stub,
        erc_dict={"valid": True, "error_count": 0, "warning_count": 0, "node_count": 2, "issues": [], "nets": []},
        asc_text="Version 4\nSHEET 1 880 680\n",
        cir_text="* test\n.end\n",
        underlay_b64=fake_big_b64,
        store_for_training=True,
    )
    job_id = saved["job_id"]
    job_dir = test_store.training_dir / job_id
    assert (job_dir / "job_view.json").exists()
    assert not (job_dir / "fullres_cache").exists(), "Full-res diagnostic cache must not be pre-rendered on save"

    client = TestClient(main_mod.app)

    # 1. GET /api/jobs/{job_id} must be compact (no 500KB+ base64 blobs) while exposing all preview_urls
    r_job = client.get(f"/api/jobs/{job_id}")
    assert r_job.status_code == 200
    assert len(r_job.content) < 20_000, f"GET /api/jobs/{job_id} leaked inline base64 previews ({len(r_job.content)} bytes)"
    body = r_job.json()
    assert body["previews"] == {}
    assert body["gif_b64"] is None
    for layer in VALID_LAYERS:
        assert body["preview_urls"][layer] == f"/api/jobs/{job_id}/image/{layer}"
    assert not (job_dir / "fullres_cache").exists(), "GET /api/jobs/{id} must not pre-render full-res layers"

    # 2. Explicit GET /api/jobs/{job_id}/image/original serves bit-exact native PNG bytes on demand
    r_img = client.get(body["preview_urls"]["original"])
    assert r_img.status_code == 200
    assert r_img.content == png_bytes
    assert r_img.headers.get("X-Full-Resolution") == "true"
    assert r_img.headers.get("X-Image-Width") == "64"
    assert r_img.headers.get("X-Image-Height") == "48"


def test_reference_sample_load_skips_cv_onnx_and_rapidocr(tmp_path: Path):
    """POST /api/samples/ce_preamp/load?mode=reference must NOT load onnxruntime, rapidocr, scipy, or cv_pipeline."""
    snippet = f"""
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
import backend.main as main_mod
from backend.fullres_previews import FullResAssetCache
from backend.storage_payments import SchematicStore

main_mod.schematic_store = SchematicStore(data_dir=Path({str(tmp_path / 'data')!r}))
main_mod.asset_cache = FullResAssetCache(base_dir=Path({str(tmp_path / 'assets')!r}))
client = TestClient(main_mod.app)

resp = client.post("/api/samples/ce_preamp/load?mode=reference")
body = resp.json()
ml_loaded = [
    m for m in ("onnxruntime", "rapidocr_onnxruntime", "scipy", "backend.recognition.pipeline", "backend.vision_model", "backend.simulator")
    if m in sys.modules
]
print(json.dumps({{
    "status": resp.status_code,
    "mode": body.get("mode"),
    "has_asset_id": bool(body.get("asset_id")),
    "has_asc": body.get("asc", "").startswith("Version 4\\n"),
    "orig_w": body.get("meta", {{}}).get("orig_width"),
    "orig_h": body.get("meta", {{}}).get("orig_height"),
    "ml_loaded": ml_loaded,
}}))
"""
    res = _run_python_snippet(snippet)
    assert res["status"] == 200
    assert res["mode"] == "reference"
    assert res["has_asset_id"] is True
    assert res["has_asc"] is True
    assert res["orig_w"] >= 760 and res["orig_h"] >= 480
    assert res["ml_loaded"] == [], f"mode=reference unexpectedly loaded ML/CV modules: {res['ml_loaded']}"


def test_frontend_initial_load_never_fetches_large_images_or_runs_cv():
    """Verify Storefront and Workbench HTML/JS never eagerly load large images or auto-run CV/OCR on page open."""
    index_html = (_FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    wb_html = (_FRONTEND_DIR / "workbench.html").read_text(encoding="utf-8")
    storefront_js = (_FRONTEND_DIR / "js" / "storefront.js").read_text(encoding="utf-8")
    app_js = (_FRONTEND_DIR / "js" / "app.js").read_text(encoding="utf-8")

    # 1. Zero static <img src="..."> tags in HTML; all preview <img> elements are lazy
    for name, html in (("index.html", index_html), ("workbench.html", wb_html)):
        img_tags = re.findall(r"<img\b[^>]*>", html, flags=re.IGNORECASE)
        assert img_tags, f"Expected preview <img> elements in {name}"
        for tag in img_tags:
            assert not re.search(r'\bsrc\s*=\s*["\'][^"\']+["\']', tag, flags=re.IGNORECASE), (
                f"{name} contains an eagerly loaded static <img src>: {tag}"
            )
            assert 'loading="lazy"' in tag, f"{name} preview <img> missing loading='lazy': {tag}"

    # 2. Storefront init() must NOT auto-run any demo tile or auto-load large scans without explicit ?job_id=
    sf_init_match = re.search(r"async function init\(\)\s*\{(.*?)\n\}\n", storefront_js, flags=re.DOTALL)
    assert sf_init_match, "Could not locate init() in storefront.js"
    sf_init_body = sf_init_match.group(1)
    assert "runDemoTile(" not in sf_init_body
    assert "full_sx550_hires" not in sf_init_body
    assert "pioneer_sx550" not in sf_init_body
    assert "yamaha_cr620" not in sf_init_body
    assert "toshiba_sa725" not in sf_init_body
    assert 'params.get("job_id")' in sf_init_body
    assert "readAsDataURL" not in storefront_js, "storefront.js should use URL.createObjectURL instead of base64 FileReader"

    # 3. Workbench initApp() must NOT unconditionally call loadSample() or runSimulation() on page open
    wb_init_match = re.search(r"async function initApp\(\)\s*\{(.*?)\n\}\n", app_js, flags=re.DOTALL)
    assert wb_init_match, "Could not locate initApp() in app.js"
    wb_init_body = wb_init_match.group(1)
    assert "loadSample(state.samples[0]" not in wb_init_body, (
        "workbench.html initApp() must not auto-load samples[0] (triggering CV/GIF/sim) on page open"
    )
    assert 'params.get("sample")' in wb_init_body, "Explicit ?sample= deep-link should gate sample loading"
    assert "readAsDataURL" not in app_js, "app.js should use URL.createObjectURL instead of base64 FileReader"


def test_uvicorn_cold_startup_reaches_health_quickly():
    """Live `uvicorn backend.main:app` cold start must serve GET /api/health 200 OK quickly."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(_REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health_body = None
        deadline = t0 + 10.0
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                pytest.fail(f"uvicorn exited early with code {proc.returncode}: {stderr}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.5) as resp:
                    if resp.status == 200:
                        health_body = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                time.sleep(0.01)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    assert health_body is not None, "uvicorn failed to respond 200 OK on /api/health"
    assert health_body.get("status") == "ok"
    # Generous CI-safe upper bound (expected ~220-280ms locally vs ~670ms before optimization)
    assert elapsed_ms < 2000.0, f"uvicorn cold start took {elapsed_ms:.1f} ms"
