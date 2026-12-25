"""Tests for the thin `backend.api` service facade, schemas, and domain router decomposition."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Set, Tuple

import pytest

from backend.api import (
    ConversionBundle,
    ExportRequest,
    ImportAscRequest,
    autofix_schematic,
    build_underlay_data_url,
    convert_image,
    export_asc,
    export_asy,
    export_cir,
    get_symbol_library,
    import_asc,
    list_samples,
    render_sample_gif,
    validate_schematic,
)
from backend.sample_circuits import SAMPLE_CIRCUITS

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_main_py_is_slim_app_assembler():
    main_lines = (REPO_ROOT / "backend" / "main.py").read_text(encoding="utf-8").splitlines()
    assert len(main_lines) <= 130, f"backend/main.py should remain a slim assembler, got {len(main_lines)} lines"


def test_backend_api_import_is_cold_start_safe():
    code = """
import json, sys
import backend.api
heavy = [
    m for m in (
        "cv2", "numpy", "scipy", "PIL", "onnxruntime", "rapidocr_onnxruntime",
        "backend.recognition.pipeline", "backend.vision_model", "backend.simulator",
    )
    if m in sys.modules
]
print(json.dumps({"heavy": heavy}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["heavy"] == []


def test_get_symbol_library_and_samples():
    lib = get_symbol_library()
    assert "symbols" in lib and "models" in lib
    assert "res" in lib["symbols"]
    assert "npn" in lib["symbols"]

    samples = list_samples()["samples"]
    assert len(samples) == len(SAMPLE_CIRCUITS)
    first_id = samples[0]["id"]
    gif = render_sample_gif(first_id)
    assert gif.startswith(b"GIF8")
    with pytest.raises(KeyError):
        render_sample_gif("does_not_exist")


def test_validate_autofix_export_import_roundtrip():
    first_info = next(iter(SAMPLE_CIRCUITS.values()))
    sch = first_info["builder"]()

    val = validate_schematic(sch)
    assert "erc" in val and "asc" in val and "cir" in val
    assert "Version 4" in val["asc"]

    fixed = autofix_schematic(sch)
    assert "schematic" in fixed and "changes" in fixed

    asc_text = export_asc(ExportRequest(schematic=sch))
    assert "Version 4" in asc_text
    asy_dict = export_asy(ExportRequest(schematic=sch))
    assert "asy_files" in asy_dict
    cir_text = export_cir(ExportRequest(schematic=sch))
    assert ".end" in cir_text.lower() or len(cir_text) > 10

    reimported = import_asc(ImportAscRequest(asc_text=asc_text, title="Roundtrip"))
    assert reimported["schematic"]["title"] == "Roundtrip"
    assert len(reimported["schematic"]["components"]) > 0


def test_convert_image_injectable_and_underlay_helper():
    first_info = next(iter(SAMPLE_CIRCUITS.values()))
    sch = first_info["builder"]()

    def fake_recognize(image_bytes, *, filename, options=None):
        assert image_bytes == b"fake-png"
        assert filename == "unit.png"
        return SimpleNamespace(
            schematic=sch,
            meta={"orig_width": 100, "orig_height": 80, "cropped": False},
            ocr_tokens=[],
            previews={"original": "data:image/png;base64,AAA"},
            vector_summary={"n_elements": len(sch.components)},
            vector_svg="<svg/>",
        )

    bundle = convert_image(b"fake-png", filename="unit.png", include_exports=False, recognize_fn=fake_recognize)
    assert isinstance(bundle, ConversionBundle)
    assert bundle.schematic is sch
    assert bundle.asc == "" and bundle.cir == "" and bundle.asy_files == {}
    assert bundle.vector_svg == "<svg/>"

    bundle_full = convert_image(b"fake-png", filename="unit.png", include_exports=True, recognize_fn=fake_recognize)
    assert "Version 4" in bundle_full.asc
    assert len(bundle_full.cir) > 0

    underlay_raw = build_underlay_data_url(
        b"abc",
        filename="unit.png",
        content_type="image/png",
        meta={"cropped": False},
        previews={"original": "data:image/png;base64,PREV"},
    )
    assert underlay_raw.startswith("data:image/png;base64,")
    assert underlay_raw != "data:image/png;base64,PREV"

    underlay_tiled = build_underlay_data_url(
        b"abc",
        filename="unit.png",
        content_type="image/png",
        meta={"large_sheet_tiled": True},
        previews={"original": "data:image/png;base64,PREV"},
    )
    assert underlay_tiled == "data:image/png;base64,PREV"


def _build_backend_import_graph(backend_root: Path) -> Dict[str, Set[str]]:
    """Build directed AST import graph (top-level + lazy) across all `backend/` Python modules."""
    modules: Dict[str, Tuple[Path, bool]] = {}
    for path in sorted(backend_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = list(path.relative_to(backend_root.parent).with_suffix("").parts)
        is_pkg = parts[-1] == "__init__"
        mod_name = ".".join(parts[:-1] if is_pkg else parts)
        modules[mod_name] = (path, is_pkg)

    def _resolve_prefix(name: str) -> str | None:
        if name in modules:
            return name
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            cand = ".".join(parts[:i])
            if cand in modules:
                return cand
        return None

    graph: Dict[str, Set[str]] = {mod: set() for mod in modules}
    for mod, (path, is_pkg) in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg_parts = mod.split(".") if is_pkg else mod.split(".")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = _resolve_prefix(alias.name)
                    if target is not None:
                        graph[mod].add(target)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    up = node.level - 1
                    if up > len(pkg_parts):
                        continue
                    base_parts = pkg_parts[: len(pkg_parts) - up]
                    if node.module:
                        base_parts = base_parts + node.module.split(".")
                    base = ".".join(base_parts)
                else:
                    base = node.module or ""

                for alias in node.names:
                    if alias.name != "*":
                        # Properly resolve `from . import submod` / `from pkg import submod` directly to submod.
                        submod = f"{base}.{alias.name}" if base else alias.name
                        if submod in modules:
                            graph[mod].add(submod)
                            continue
                    target = _resolve_prefix(base) if base else None
                    if target is not None:
                        graph[mod].add(target)

    return graph


def _tarjan_cyclic_sccs(graph: Dict[str, Set[str]]) -> List[List[str]]:
    """Return all cyclic strongly connected components (size > 1 or self-loop) via Tarjan's algorithm."""
    index = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    stack: List[str] = []
    on_stack: Set[str] = set()
    sccs: List[List[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for nbr in sorted(graph[node]):
            if nbr not in indices:
                strongconnect(nbr)
                lowlink[node] = min(lowlink[node], lowlink[nbr])
            elif nbr in on_stack:
                lowlink[node] = min(lowlink[node], indices[nbr])

        if lowlink[node] == indices[node]:
            comp: List[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            if len(comp) > 1 or node in graph[node]:
                sccs.append(sorted(comp))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sccs


def test_backend_import_graph_has_zero_circular_sccs():
    """AST Tarjan SCC check across all backend modules must report literally ZERO circular SCCs."""
    graph = _build_backend_import_graph(REPO_ROOT / "backend")
    assert len(graph) >= 120, f"Expected full backend module graph (>=120 modules), got {len(graph)}"

    sccs = _tarjan_cyclic_sccs(graph)
    assert sccs == [], f"Circular import SCCs detected in backend/: {sccs}"


def test_vision_model_has_zero_upward_imports():
    """`backend/vision_model/` must remain a pure ONNX leaf with zero imports from `backend.recognition` or `backend.ocr`."""
    vm_dir = REPO_ROOT / "backend" / "vision_model"
    py_files = sorted(p for p in vm_dir.rglob("*.py") if "__pycache__" not in p.parts)
    assert py_files, f"Expected Python modules under {vm_dir}"

    forbidden_prefixes = ("backend.recognition", "backend.ocr")
    violations: List[str] = []
    for path in py_files:
        rel = path.relative_to(REPO_ROOT)
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in forbidden_prefixes or alias.name.startswith(("backend.recognition.", "backend.ocr.")):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    if node.level >= 2 and (mod in ("recognition", "ocr") or mod.startswith(("recognition.", "ocr."))):
                        violations.append(f"{rel}:{node.lineno} from {'.' * node.level}{mod}")
                    elif node.level >= 2 and not mod:
                        for alias in node.names:
                            if alias.name in ("recognition", "ocr"):
                                violations.append(f"{rel}:{node.lineno} from {'.' * node.level} import {alias.name}")
                elif mod in forbidden_prefixes or mod.startswith(("backend.recognition.", "backend.ocr.")):
                    violations.append(f"{rel}:{node.lineno} from {mod}")
                elif mod == "backend":
                    for alias in node.names:
                        if alias.name in ("recognition", "ocr"):
                            violations.append(f"{rel}:{node.lineno} from backend import {alias.name}")
        if path.name == "__init__.py":
            assert "backend.recognition" not in src and "backend.ocr" not in src, (
                f"{rel} must not lazily reference backend.recognition or backend.ocr"
            )
    assert violations == [], f"Upward imports detected in backend/vision_model/: {violations}"


def test_convert_leaf_module_isolation_reexports_and_main_patch_compat(monkeypatch: pytest.MonkeyPatch):
    """`backend.api.convert` stays a pure leaf with zero state/training_browser imports and intact re-exports."""
    import backend.api as api_pkg
    import backend.api.convert as convert_mod
    import backend.api.service as service_mod

    assert convert_mod.convert_image is service_mod.convert_image is api_pkg.convert_image

    # Leaf isolation: backend.api.convert imports ONLY the minimal leaf deps + lazy recognition.pipeline
    graph = _build_backend_import_graph(REPO_ROOT / "backend")
    convert_deps = graph["backend.api.convert"]
    assert convert_deps == {
        "backend.erc_validator",
        "backend.ltspice_asc",
        "backend.models",
        "backend.netlist",
        "backend.api.schemas",
        "backend.recognition.pipeline",
    }, f"Unexpected backend.api.convert dependencies: {sorted(convert_deps)}"

    # Ensure backend.training_browser.images keeps its backend.api.convert import strictly lazy (never top-level)
    images_tree = ast.parse(
        (REPO_ROOT / "backend" / "training_browser" / "images.py").read_text(encoding="utf-8")
    )
    top_level_api_imports = [
        node
        for node in images_tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (
            (isinstance(node, ast.ImportFrom) and "api" in (node.module or ""))
            or (isinstance(node, ast.Import) and any("api" in a.name for a in node.names))
        )
    ]
    assert top_level_api_imports == [], "backend/training_browser/images.py must not import backend.api at top level"

    # Cold-start isolation: importing backend.api.convert loads zero heavy ML/CV/SPICE modules
    code = """
import json, sys
import backend.api.convert
heavy = [
    m for m in (
        "cv2", "numpy", "scipy", "PIL", "onnxruntime", "rapidocr_onnxruntime",
        "backend.recognition.pipeline", "backend.vision_model", "backend.simulator",
    )
    if m in sys.modules
]
print(json.dumps({"heavy": heavy}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["heavy"] == []

    # Backward compatibility: patching backend.main.recognize is picked up when recognize_fn is omitted
    import backend.main as main_mod

    first_info = next(iter(SAMPLE_CIRCUITS.values()))
    sch = first_info["builder"]()
    called = []

    def patched_recognize(image_bytes, *, filename, options=None):
        called.append((image_bytes, filename, options))
        return SimpleNamespace(
            schematic=sch,
            meta={"orig_width": 100, "orig_height": 80, "cropped": False},
            ocr_tokens=[],
            previews={"original": "data:image/png;base64,AAA"},
            vector_summary={},
            vector_svg="<svg/>",
        )

    monkeypatch.setattr(main_mod, "recognize", patched_recognize, raising=False)
    bundle = convert_mod.convert_image(b"patched-png", filename="patched.png", include_exports=False)
    assert bundle.schematic is sch
    assert called == [(b"patched-png", "patched.png", None)]
