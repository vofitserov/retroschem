"""
Comprehensive test suite for Feature 2: Interactive Training Data Label Editor API.

All tests operate strictly on isolated `tmp_path` copies of training fixtures so
real `training/` datasets are never modified or dirtied.

Covers:
  - Editing, adding, moving/resizing, and deleting YOLO-pose boxes + keypoints
    with exact 17-token `.txt` round-trip serialization and border clamping
  - Creating a brand-new `.txt` label file cleanly when a YOLO tile has none yet
  - Editing Gemini audited objects (`multi_brand_tiles` 0..1000 & `gemini_ic_tiles` 0..1)
    including `varres`/`varcap`, `refdes`, `value`, `part_number`, `bbox`, `ports`, `notes`
    while preserving untouched top-level JSON metadata
  - Editing `external_port_examples` ports while preserving untouched JSON metadata
  - One-time `.bak` backup creation (preserved across multiple saves) + exact `POST .../revert`
  - Transactional validation (invalid second section aborts all writes)
  - Strict path traversal, symlink escape, invalid class, and out-of-range coordinate rejection
  - Immediate live update of `/api/training-data/summary` and `/api/training-data/items`
    (counts, class filter, search) without server restart
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Tuple

import pytest
from fastapi.testclient import TestClient

from backend.training_browser import (
    BackupNotFoundError,
    InvalidItemIdError,
    InvalidLabelDataError,
    TrainingDataCatalog,
    TrainingItemNotFoundError,
)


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


def _build_fixture_training_root(tmp_path: Path) -> Path:
    """Build an isolated mini training/ root covering the editable dataset schemas."""
    root = tmp_path / "training"

    # 1. multi_brand_tiles (Pioneer circuit tile + tile with no .txt yet)
    mb_dir = root / "multi_brand_tiles"
    (mb_dir / "images").mkdir(parents=True)
    (mb_dir / "labels_distilled").mkdir(parents=True)
    (mb_dir / "annotations").mkdir(parents=True)

    (mb_dir / "images" / "pioneer_tr_01.png").write_bytes(_make_minimal_png(1000, 800))
    (mb_dir / "images" / "pioneer_tr_nolabel.png").write_bytes(_make_minimal_png(640, 480))

    orig_yolo_mb = (
        "0 0.385000 0.266000 0.028000 0.062000 "
        "0.386000 0.235000 2 0.386000 0.296000 2 0.000000 0.000000 0 0.000000 0.000000 0\n"
        "8 0.500000 0.500000 0.100000 0.120000 "
        "0.450000 0.500000 2 0.520000 0.440000 2 0.520000 0.560000 1 0.000000 0.000000 0\n"
        "18 0.200000 0.200000 0.020000 0.020000 "
        "0.200000 0.200000 2 0.000000 0.000000 0 0.000000 0.000000 0 0.000000 0.000000 0\n"
    )
    (mb_dir / "labels_distilled" / "pioneer_tr_01.txt").write_text(orig_yolo_mb, encoding="utf-8")

    orig_ann_mb = {
        "audit_summary": "Original pass-2 audit verified R15 and Q101.",
        "audit_model": "gemini-2.5-pro",
        "added_count": 1,
        "removed_count": 0,
        "reclassified_count": 0,
        "adjusted_count": 2,
        "objects": [
            {
                "cls": "res",
                "ymin": 235,
                "xmin": 371,
                "ymax": 297,
                "xmax": 399,
                "refdes": "R15",
                "part_number": None,
            },
            {
                "cls": "npn",
                "ymin": 440,
                "xmin": 450,
                "ymax": 560,
                "xmax": 550,
                "refdes": "Q101",
                "part_number": "2SC945A",
            },
        ],
    }
    (mb_dir / "annotations" / "pioneer_tr_01.json").write_text(
        json.dumps(orig_ann_mb, indent=2),
        encoding="utf-8",
    )

    (mb_dir / "images" / "tr_01_yam.png").write_bytes(_make_minimal_png(1120, 1120))
    (mb_dir / "labels_distilled" / "tr_01_yam.txt").write_text(
        "1 0.300000 0.400000 0.040000 0.030000 "
        "0.280000 0.400000 2 0.320000 0.400000 2 0.000000 0.000000 0 0.000000 0.000000 0\n",
        encoding="utf-8",
    )
    (mb_dir / "annotations" / "tr_01_yam.json").write_text(
        json.dumps({
            "audit_summary": "Yamaha C301 clean.",
            "objects": [
                {"cls": "cap", "ymin": 385, "xmin": 280, "ymax": 415, "xmax": 320, "refdes": "C301", "part_number": None}
            ],
        }),
        encoding="utf-8",
    )

    mb_manifest = {
        "brands": {
            "pioneer": {
                "name": "Pioneer SX-550",
                "source_schematic": "schematics/pioneer_sx550.png",
            },
            "yamaha": {
                "name": "Yamaha CR-620",
                "source_schematic": "schematics/yamaha_cr620.jpg",
            },
        },
        "tiles": [
            {
                "tile_id": "pioneer_tr_01",
                "brand": "pioneer",
                "split": "train",
                "hard_negative": False,
                "x": 100,
                "y": 200,
                "w": 1000,
                "h": 800,
                "notes": "Test pioneer tile",
                "image_path": "images/pioneer_tr_01.png",
                "annotation_path": "annotations/pioneer_tr_01.json",
                "label_path": "labels_distilled/pioneer_tr_01.txt",
            },
            {
                "tile_id": "pioneer_tr_nolabel",
                "brand": "pioneer",
                "split": "val",
                "hard_negative": True,
                "w": 640,
                "h": 480,
                "notes": "Tile with no .txt file yet",
                "image_path": "images/pioneer_tr_nolabel.png",
                "annotation_path": None,
                "label_path": None,
            },
            {
                "tile_id": "tr_01_yam",
                "brand": "yamaha",
                "split": "train",
                "hard_negative": False,
                "w": 1120,
                "h": 1120,
                "image_path": "images/tr_01_yam.png",
                "annotation_path": "annotations/tr_01_yam.json",
                "label_path": "labels_distilled/tr_01_yam.txt",
            },
        ],
    }
    (mb_dir / "manifest.json").write_text(json.dumps(mb_manifest, indent=2), encoding="utf-8")

    # 2. gemini_ic_tiles (0..1 x0/y0/x1/y1 schema)
    gi_dir = root / "sources" / "synth_ic_tiles"
    (gi_dir / "images").mkdir(parents=True)
    (gi_dir / "labels_distilled").mkdir(parents=True)
    (gi_dir / "annotations").mkdir(parents=True)
    (gi_dir / "images" / "gem_ic_01.png").write_bytes(_make_minimal_png(1408, 768))
    (gi_dir / "labels_distilled" / "gem_ic_01.txt").write_text(
        "15 0.500000 0.500000 0.400000 0.250000 "
        "0.300000 0.375000 2 0.700000 0.375000 2 0.700000 0.625000 2 0.300000 0.625000 2\n",
        encoding="utf-8",
    )
    (gi_dir / "annotations" / "gem_ic_01.json").write_text(
        json.dumps({
            "summary": "16-pin DIP IC1 (LA1235) schematic tile",
            "generator_version": "v3",
            "objects": [
                {
                    "cls": "ic",
                    "x0": 0.30,
                    "y0": 0.375,
                    "x1": 0.70,
                    "y1": 0.625,
                    "refdes": "IC1",
                    "part_number": "LA1235",
                    "pins": [],
                }
            ],
        }, indent=2),
        encoding="utf-8",
    )
    (gi_dir / "manifest.json").write_text(
        json.dumps([
            {
                "tile_id": "gem_ic_01",
                "size": [1408, 768],
                "image_path": "images/gem_ic_01.png",
                "label_path": "labels_distilled/gem_ic_01.txt",
            }
        ]),
        encoding="utf-8",
    )

    # 4. external_port_examples
    ep_dir = root / "benchmarks" / "external_ports"
    (ep_dir / "images").mkdir(parents=True)
    (ep_dir / "ground_truth").mkdir(parents=True)
    (ep_dir / "images" / "pioneer_edge_01.png").write_bytes(_make_minimal_png(1200, 600))
    orig_gt = {
        "id": "pioneer_edge_01",
        "brand": "pioneer",
        "image": "images/pioneer_edge_01.png",
        "source_schematic": "schematics/pioneer_sx550.png",
        "source_crop_xywh": [2400, 2120, 1200, 600],
        "width": 1200,
        "height": 600,
        "custom_reviewer": "qa-v1",
        "notes": "Board edge pins 25 and 26",
        "ports": [
            {
                "x": 257.0,
                "y": 279.5,
                "radius": 10.0,
                "pin_number": "25",
                "label": "25 S.MET",
                "edge_side": "BOARD",
                "kind": "terminal_post",
            },
            {
                "x": 647.5,
                "y": 280.0,
                "radius": 10.5,
                "pin_number": "26",
                "label": "26 MUT",
                "edge_side": "L",
                "kind": "terminal_post",
            },
        ],
    }
    (ep_dir / "ground_truth" / "pioneer_edge_01.json").write_text(
        json.dumps(orig_gt, indent=2),
        encoding="utf-8",
    )
    (ep_dir / "manifest.json").write_text(
        json.dumps({
            "total_examples": 1,
            "total_ports": 2,
            "examples": [
                {
                    "id": "pioneer_edge_01",
                    "brand": "pioneer",
                    "image": "images/pioneer_edge_01.png",
                    "width": 1200,
                    "height": 600,
                    "ground_truth": "ground_truth/pioneer_edge_01.json",
                }
            ],
        }),
        encoding="utf-8",
    )

    return root


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tuple[TestClient, TrainingDataCatalog, Path]:
    """Provide a FastAPI TestClient wired to an isolated tmp_path TrainingDataCatalog."""
    import backend.studio_main as studio_mod

    train_root = _build_fixture_training_root(tmp_path)
    cat = TrainingDataCatalog(training_root=train_root)
    monkeypatch.setattr(studio_mod, "training_catalog", cat)
    client = TestClient(studio_mod.app)
    return client, cat, train_root


# ---------------------------------------------------------------------------
# 1. Detail metadata flags (`editable`, `has_backup`, `editable_layers`)
# ---------------------------------------------------------------------------

def test_item_detail_includes_editable_and_backup_flags(isolated_env):
    client, cat, _ = isolated_env

    r1 = client.get("/api/training-data/items/multi_brand_tiles:pioneer_tr_01")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["editable"] is True
    assert d1["has_backup"] is False
    assert d1["editable_layers"] == ["yolo", "gemini"]

    # Alias method get_item_detail also works identically
    assert cat.get_item_detail("multi_brand_tiles:pioneer_tr_01")["editable"] is True

    r_ep = client.get("/api/training-data/items/external_port_examples:pioneer_edge_01")
    assert r_ep.status_code == 200
    d_ep = r_ep.json()
    assert d_ep["editable"] is True
    assert d_ep["has_backup"] is False
    assert d_ep["editable_layers"] == ["ports"]


# ---------------------------------------------------------------------------
# 2. YOLO-pose editing: modify, add, move/resize, delete, keypoints & .txt round-trip
# ---------------------------------------------------------------------------

def test_yolo_edit_add_move_resize_delete_and_txt_roundtrip(isolated_env):
    client, _, train_root = isolated_env
    item_id = "multi_brand_tiles:pioneer_tr_01"
    lbl_file = train_root / "multi_brand_tiles" / "labels_distilled" / "pioneer_tr_01.txt"
    bak_file = lbl_file.with_name(f"{lbl_file.name}.bak")
    original_txt = lbl_file.read_text(encoding="utf-8")

    # Initial summary baseline
    s_before = client.get("/api/training-data/summary").json()
    assert s_before["total_yolo_labels"] == 5  # 3 pioneer + 1 yamaha + 1 gemini_ic
    cls_before = {c["name"]: c["count"] for c in s_before["classes"]}
    assert cls_before["res"] == 1
    assert cls_before["junction"] == 1
    assert cls_before["polcap"] == 0

    # Edit:
    # - Reclassify box 0 (res -> polcap), move/resize, edit pins (pos vis=2, neg vis=1)
    # - Delete false-positive junction (box 2)
    # - Keep & shift npn box with slot-ordered keypoints (B vis=2, C vis=0, E vis=2)
    # - Add a new diode near right border (cx=0.99, w=0.04 -> clamped cleanly inside [0, 1])
    payload = {
        "yolo_boxes": [
            {
                "cls": "polcap",
                "cx": 0.410,
                "cy": 0.280,
                "w": 0.040,
                "h": 0.070,
                "keypoints": [
                    {"name": "pos", "x": 0.410, "y": 0.245, "vis": 2},
                    {"name": "neg", "x": 0.410, "y": 0.315, "vis": 1},
                ],
            },
            {
                "cls": "npn",
                "class_id": 8,
                "cx": 0.550,
                "cy": 0.520,
                "w": 0.110,
                "h": 0.130,
                "keypoints": [
                    {"slot": 0, "name": "B", "x": 0.495, "y": 0.520, "vis": 2},
                    {"slot": 1, "name": "C", "x": 0.0, "y": 0.0, "vis": 0},
                    {"slot": 2, "name": "E", "x": 0.580, "y": 0.585, "vis": 2},
                ],
            },
            {
                "cls": "diode",
                "cx": 0.990,
                "cy": 0.500,
                "w": 0.040,
                "h": 0.060,
                "keypoints": [
                    {"name": "anode", "x": 0.975, "y": 0.500, "vis": 2},
                    {"name": "cathode", "x": 0.999, "y": 0.500, "vis": 2},
                ],
            },
        ]
    }

    resp = client.put(f"/api/training-data/items/{item_id}/labels", json=payload)
    assert resp.status_code == 200
    updated = resp.json()

    assert updated["has_backup"] is True
    assert bak_file.is_file()
    assert bak_file.read_text(encoding="utf-8") == original_txt

    # Verify exact standard 17-token YOLO-pose lines written to disk
    disk_lines = lbl_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(disk_lines) == 3
    for line in disk_lines:
        tokens = line.split()
        assert len(tokens) == 17, f"Expected 17 tokens in YOLO-pose line, got {len(tokens)}: {line}"

    # Line 0: polcap (class_id 2) with pos(2), neg(1), unused(0), unused(0)
    t0 = disk_lines[0].split()
    assert t0[0] == "2"
    assert float(t0[1]) == pytest.approx(0.41, abs=1e-6)
    assert float(t0[2]) == pytest.approx(0.28, abs=1e-6)
    assert float(t0[3]) == pytest.approx(0.04, abs=1e-6)
    assert float(t0[4]) == pytest.approx(0.07, abs=1e-6)
    assert (float(t0[5]), float(t0[6]), t0[7]) == (pytest.approx(0.41), pytest.approx(0.245), "2")
    assert (float(t0[8]), float(t0[9]), t0[10]) == (pytest.approx(0.41), pytest.approx(0.315), "1")
    assert t0[11:17] == ["0.000000", "0.000000", "0", "0.000000", "0.000000", "0"]

    # Line 1: npn (class_id 8) preserves exact slot indices even when slot 1 (C) is vis=0!
    t1 = disk_lines[1].split()
    assert t1[0] == "8"
    assert t1[7] == "2"   # B at slot 0
    assert t1[10] == "0"  # C at slot 1 unused
    assert t1[13] == "2"  # E at slot 2 visible

    # Line 2: diode near right edge clamped cleanly to [0.97, 1.00] -> w=0.03, cx=0.985
    t2 = disk_lines[2].split()
    assert t2[0] == "6"
    assert float(t2[1]) == pytest.approx(0.985, abs=1e-5)
    assert float(t2[3]) == pytest.approx(0.03, abs=1e-5)

    # Verify parsed response matches disk & fresh catalog reload round-trips cleanly
    assert updated["yolo_label_count"] == 3
    assert [b["cls"] for b in updated["yolo_labels"]] == ["polcap", "npn", "diode"]
    assert [kp["name"] for kp in updated["yolo_labels"][0]["keypoints"]] == ["pos", "neg"]
    assert [kp["vis"] for kp in updated["yolo_labels"][0]["keypoints"]] == [2, 1]
    assert [kp["name"] for kp in updated["yolo_labels"][1]["keypoints"]] == ["B", "E"]

    reloaded_cat = TrainingDataCatalog(training_root=train_root)
    reloaded = reloaded_cat.get_item(item_id)
    assert reloaded["yolo_labels"] == updated["yolo_labels"]
    assert reloaded["has_backup"] is True

    # Live summary and items list immediately updated without server restart!
    s_after = client.get("/api/training-data/summary").json()
    assert s_after["total_yolo_labels"] == 5  # 3 - 1 + 1 = 3 on pioneer -> total still 5
    cls_after = {c["name"]: c["count"] for c in s_after["classes"]}
    assert cls_after["polcap"] == 1
    assert cls_after["diode"] == 1
    assert cls_after["res"] == 0
    assert cls_after["junction"] == 0

    r_polcap = client.get("/api/training-data/items", params={"cls": "polcap"})
    assert r_polcap.status_code == 200
    assert r_polcap.json()["total"] == 1
    assert r_polcap.json()["items"][0]["item_id"] == item_id
    assert r_polcap.json()["items"][0]["has_backup"] is True

    # Delete ALL boxes -> writes clean 0-byte .txt file
    r_empty = client.put(f"/api/training-data/items/{item_id}/labels", json={"yolo_boxes": []})
    assert r_empty.status_code == 200
    assert r_empty.json()["yolo_label_count"] == 0
    assert lbl_file.read_text(encoding="utf-8") == ""
    assert client.get("/api/training-data/summary").json()["total_yolo_labels"] == 2


def test_yolo_creates_missing_txt_file_cleanly_and_reverts(isolated_env):
    client, _, train_root = isolated_env
    item_id = "multi_brand_tiles:pioneer_tr_nolabel"
    expected_lbl = train_root / "multi_brand_tiles" / "labels_distilled" / "pioneer_tr_nolabel.txt"
    assert not expected_lbl.exists()

    resp = client.put(
        f"/api/training-data/items/{item_id}/labels",
        json={
            "yolo_boxes": [
                {
                    "cls": "res",
                    "x": 0.25,
                    "y": 0.25,
                    "w": 0.10,
                    "h": 0.20,
                    "keypoints": [
                        {"name": "p0", "x": 0.30, "y": 0.25, "vis": 2},
                        {"name": "p1", "x": 0.30, "y": 0.45, "vis": 2},
                    ],
                }
            ]
        },
    )
    assert resp.status_code == 200
    d = resp.json()
    assert expected_lbl.is_file()
    assert d["yolo_label_count"] == 1
    assert d["has_backup"] is True

    # Revert restores back to 0 labels cleanly
    r_rev = client.post(f"/api/training-data/items/{item_id}/revert")
    assert r_rev.status_code == 200
    rev = r_rev.json()
    assert rev["yolo_label_count"] == 0
    assert rev["has_backup"] is False
    assert expected_lbl.read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------
# 3. Gemini objects (both 0..1000 & 0..1 schemas) + untouched metadata preservation
# ---------------------------------------------------------------------------

def test_gemini_objects_edit_preserves_metadata_both_schemas(isolated_env):
    client, _, train_root = isolated_env

    # A. multi_brand_tiles (0..1000 xmin/ymin/xmax/ymax schema)
    mb_id = "multi_brand_tiles:pioneer_tr_01"
    mb_ann = train_root / "multi_brand_tiles" / "annotations" / "pioneer_tr_01.json"

    r_mb = client.put(
        f"/api/training-data/items/{mb_id}/labels",
        json={
            "gemini_objects": [
                {
                    "type": "varres",
                    "refdes": "VR101",
                    "value": "10k",
                    "part_number": "ACP-021",
                    "notes": "Bias trimmer pot",
                    "norm_bbox": [0.37, 0.23, 0.04, 0.07],
                    "ports": [{"name": "wiper", "x": 0.39, "y": 0.26}],
                },
                {
                    "type": "varcap",
                    "refdes": "VC2",
                    "value": "20pF",
                    "bbox": [0.60, 0.40, 0.05, 0.06],
                },
            ]
        },
    )
    assert r_mb.status_code == 200
    d_mb = r_mb.json()
    assert d_mb["has_backup"] is True
    assert d_mb["gemini_object_count"] == 2
    assert d_mb["gemini_objects"][0]["cls"] == "varres"
    assert d_mb["gemini_objects"][0]["refdes"] == "VR101"
    assert d_mb["gemini_objects"][0]["value"] == "10k"
    assert d_mb["gemini_objects"][0]["part_number"] == "ACP-021"
    assert d_mb["gemini_objects"][0]["notes"] == "Bias trimmer pot"
    assert d_mb["gemini_objects"][0]["pins"] == [{"name": "wiper", "x": 0.39, "y": 0.26}]
    assert d_mb["gemini_objects"][1]["cls"] == "varcap"

    # Untouched top-level metadata & 0..1000 coordinate schema preserved on disk!
    disk_mb = json.loads(mb_ann.read_text(encoding="utf-8"))
    assert disk_mb["audit_summary"] == "Original pass-2 audit verified R15 and Q101."
    assert disk_mb["audit_model"] == "gemini-2.5-pro"
    assert disk_mb["added_count"] == 1
    assert disk_mb["adjusted_count"] == 2
    assert disk_mb["objects"][0]["xmin"] == 370
    assert disk_mb["objects"][0]["ymin"] == 230
    assert disk_mb["objects"][0]["xmax"] == 410
    assert disk_mb["objects"][0]["ymax"] == 300

    # Live search index immediately finds the newly edited RefDes & Part Number!
    r_q = client.get("/api/training-data/items", params={"q": "ACP-021"})
    assert r_q.status_code == 200
    assert r_q.json()["total"] == 1
    assert r_q.json()["items"][0]["item_id"] == mb_id

    # B. gemini_ic_tiles (0..1 x0/y0/x1/y1 schema)
    gi_id = "gemini_ic_tiles:gem_ic_01"
    gi_ann = train_root / "sources" / "synth_ic_tiles" / "annotations" / "gem_ic_01.json"

    r_gi = client.put(
        f"/api/training-data/items/{gi_id}/labels",
        json={
            "gemini_objects": [
                {
                    "cls": "ic",
                    "x0": 0.25,
                    "y0": 0.35,
                    "x1": 0.75,
                    "y1": 0.65,
                    "refdes": "IC1",
                    "part_number": "HA1138",
                    "notes": "Updated DIP-16 bounds",
                },
                {
                    "cls": "varcap",
                    "norm_bbox": [0.10, 0.10, 0.05, 0.08],
                    "refdes": "VC1",
                    "value": "30pF",
                },
            ]
        },
    )
    assert r_gi.status_code == 200
    assert r_gi.json()["gemini_object_count"] == 2
    disk_gi = json.loads(gi_ann.read_text(encoding="utf-8"))
    assert disk_gi["summary"] == "16-pin DIP IC1 (LA1235) schematic tile"
    assert disk_gi["generator_version"] == "v3"
    assert "x0" in disk_gi["objects"][0] and "xmin" not in disk_gi["objects"][0]
    assert disk_gi["objects"][0]["x0"] == pytest.approx(0.25)
    assert disk_gi["objects"][0]["part_number"] == "HA1138"

    # Global summary reflects +1 gemini object (2 + 1 + 2 = 5)
    assert client.get("/api/training-data/summary").json()["total_gemini_objects"] == 5


# ---------------------------------------------------------------------------
# 4. External ports editing + untouched metadata preservation
# ---------------------------------------------------------------------------

def test_external_ports_edit_and_roundtrip(isolated_env):
    client, _, train_root = isolated_env
    ep_id = "external_port_examples:pioneer_edge_01"
    gt_file = train_root / "benchmarks" / "external_ports" / "ground_truth" / "pioneer_edge_01.json"

    resp = client.put(
        f"/api/training-data/items/{ep_id}/labels",
        json={
            "external_ports": [
                {
                    "x": 265.5,
                    "y": 281.0,
                    "pin_number": "25",
                    "label_name": "25 S.METER",
                    "edge_side": "T",
                    "kind": "terminal_post",
                    "radius": 11.5,
                },
                {
                    "norm_x": 0.95,
                    "norm_y": 0.50,
                    "pin_number": "31",
                    "label_name": "TP31",
                    "edge_side": "R",
                    "kind": "boundary_wire",
                },
                {
                    "x": 50.0,
                    "y": 550.0,
                    "pin_number": "1",
                    "label_name": "GND_EXT",
                    "edge_side": "B",
                    "kind": "terminal_post",
                },
            ]
        },
    )
    assert resp.status_code == 200
    d = resp.json()
    assert d["external_port_count"] == 3
    assert d["label_count"] == 3
    assert d["has_backup"] is True
    assert d["external_ports"][0]["label_name"] == "25 S.METER"
    assert d["external_ports"][0]["edge_side"] == "T"
    assert d["external_ports"][1]["x"] == pytest.approx(1140.0, abs=0.1)
    assert d["external_ports"][1]["y"] == pytest.approx(300.0, abs=0.1)

    # Untouched top-level metadata preserved on disk
    disk_gt = json.loads(gt_file.read_text(encoding="utf-8"))
    assert disk_gt["custom_reviewer"] == "qa-v1"
    assert disk_gt["source_crop_xywh"] == [2400, 2120, 1200, 600]
    assert disk_gt["notes"] == "Board edge pins 25 and 26"
    assert len(disk_gt["ports"]) == 3

    # Summary immediately reflects 3 external ports
    assert client.get("/api/training-data/summary").json()["total_external_ports"] == 3


# ---------------------------------------------------------------------------
# 5. One-time backup preservation across multiple edits + exact revert
# ---------------------------------------------------------------------------

def test_backup_preserved_across_multiple_edits_and_exact_revert(isolated_env):
    client, _, train_root = isolated_env
    item_id = "multi_brand_tiles:pioneer_tr_01"
    lbl_file = train_root / "multi_brand_tiles" / "labels_distilled" / "pioneer_tr_01.txt"
    ann_file = train_root / "multi_brand_tiles" / "annotations" / "pioneer_tr_01.json"

    orig_lbl_bytes = lbl_file.read_bytes()
    orig_ann_bytes = ann_file.read_bytes()
    orig_summary = client.get("/api/training-data/summary").json()

    # Edit #1: YOLO only
    r1 = client.put(
        f"/api/training-data/items/{item_id}/labels",
        json={"yolo_boxes": [{"cls": "cap", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
    )
    assert r1.status_code == 200
    assert r1.json()["yolo_label_count"] == 1

    # Edit #2: YOLO again (must NOT overwrite original .txt.bak!) + Gemini
    r2 = client.put(
        f"/api/training-data/items/{item_id}/labels",
        json={
            "yolo_boxes": [],
            "gemini_objects": [
                {"cls": "varres", "norm_bbox": [0.1, 0.1, 0.2, 0.2], "refdes": "VR99"}
            ],
        },
    )
    assert r2.status_code == 200
    assert r2.json()["yolo_label_count"] == 0
    assert r2.json()["gemini_object_count"] == 1

    lbl_bak = lbl_file.with_name(f"{lbl_file.name}.bak")
    ann_bak = ann_file.with_name(f"{ann_file.name}.bak")
    assert lbl_bak.read_bytes() == orig_lbl_bytes
    assert ann_bak.read_bytes() == orig_ann_bytes

    # Revert restores BOTH files byte-for-byte, removes .bak files, and restores summary counts
    r_rev = client.post(f"/api/training-data/items/{item_id}/revert")
    assert r_rev.status_code == 200
    reverted = r_rev.json()
    assert reverted["has_backup"] is False
    assert reverted["yolo_label_count"] == 3
    assert reverted["gemini_object_count"] == 2
    assert lbl_file.read_bytes() == orig_lbl_bytes
    assert ann_file.read_bytes() == orig_ann_bytes
    assert not lbl_bak.exists()
    assert not ann_bak.exists()
    assert client.get("/api/training-data/summary").json() == orig_summary

    # Second revert when no backup exists returns 404
    r_rev2 = client.post(f"/api/training-data/items/{item_id}/revert")
    assert r_rev2.status_code == 404


# ---------------------------------------------------------------------------
# 6. Strict path traversal, symlink escape, invalid class & out-of-range rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_id,expected_statuses",
    [
        ("multi_brand_tiles:..%2F..%2Fetc%2Fpasswd", {400, 404, 405}),
        ("multi_brand_tiles:foo..bar", {400}),
        ("multi_brand_tiles:sub%5Ctile", {400}),
        ("no_colon_id", {400}),
        ("unknown_dataset:pioneer_tr_01", {404}),
        ("multi_brand_tiles:missing_tile_xyz", {404}),
    ],
)
def test_traversal_and_unknown_ids_rejected_on_save_and_revert(isolated_env, bad_id, expected_statuses):
    client, cat, _ = isolated_env
    r_put = client.put(f"/api/training-data/items/{bad_id}/labels", json={"yolo_boxes": []})
    assert r_put.status_code in expected_statuses
    r_rev = client.post(f"/api/training-data/items/{bad_id}/revert")
    assert r_rev.status_code in expected_statuses

    # Also verify catalog method itself strictly rejects slash/traversal item_ids directly
    with pytest.raises(InvalidItemIdError):
        cat.save_item_labels("multi_brand_tiles:../../etc/passwd", {"yolo_boxes": []})
    with pytest.raises(InvalidItemIdError):
        cat.revert_item_labels("multi_brand_tiles:../../etc/passwd")


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"yolo_boxes": "not-a-list"},
        {"yolo_boxes": [{"cls": "bogus_class", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        {"yolo_boxes": [{"class_id": 99, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        {"yolo_boxes": [{"cls": "res", "class_id": 5, "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        {"yolo_boxes": [{"cls": "res", "cx": 1.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        {"yolo_boxes": [{"cls": "res", "cx": -0.2, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.0, "h": 0.1}]},
        {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": -0.1}]},
        {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "keypoints": [{"x": 0.5, "y": 0.5, "vis": 3}]}]},
        {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "keypoints": [{"x": 1.2, "y": 0.5, "vis": 2}]}]},
        {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "keypoints": [[0.1, 0.1, 2]] * 5}]},
        {"gemini_objects": [{"cls": "totally_invalid_part", "norm_bbox": [0.1, 0.1, 0.2, 0.2]}]},
        {"gemini_objects": [{"cls": "res", "norm_bbox": [-0.1, 0.1, 0.2, 0.2]}]},
        {"gemini_objects": [{"cls": "res", "x0": 0.5, "y0": 0.5, "x1": 0.4, "y1": 0.6}]},
        {"gemini_objects": [{"cls": "res", "xmin": 0, "ymin": 0, "xmax": 1200, "ymax": 200}]},
    ],
)
def test_invalid_yolo_and_gemini_payloads_rejected_without_dirtying_disk(isolated_env, bad_payload):
    client, _, train_root = isolated_env
    item_id = "multi_brand_tiles:pioneer_tr_01"
    lbl_file = train_root / "multi_brand_tiles" / "labels_distilled" / "pioneer_tr_01.txt"
    ann_file = train_root / "multi_brand_tiles" / "annotations" / "pioneer_tr_01.json"
    orig_lbl = lbl_file.read_bytes()
    orig_ann = ann_file.read_bytes()

    resp = client.put(f"/api/training-data/items/{item_id}/labels", json=bad_payload)
    assert resp.status_code == 400
    assert lbl_file.read_bytes() == orig_lbl
    assert ann_file.read_bytes() == orig_ann
    assert not lbl_file.with_name(f"{lbl_file.name}.bak").exists()
    assert not ann_file.with_name(f"{ann_file.name}.bak").exists()


def test_transactional_abort_and_external_port_validation(isolated_env):
    client, _, train_root = isolated_env

    # Valid YOLO + invalid Gemini -> neither file is written nor backed up!
    mb_id = "multi_brand_tiles:pioneer_tr_01"
    lbl_file = train_root / "multi_brand_tiles" / "labels_distilled" / "pioneer_tr_01.txt"
    orig_lbl = lbl_file.read_bytes()
    r_abort = client.put(
        f"/api/training-data/items/{mb_id}/labels",
        json={
            "yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}],
            "gemini_objects": [{"cls": "invalid_type_xyz", "norm_bbox": [0.1, 0.1, 0.1, 0.1]}],
        },
    )
    assert r_abort.status_code == 400
    assert lbl_file.read_bytes() == orig_lbl
    assert not lbl_file.with_name(f"{lbl_file.name}.bak").exists()

    # External port validation errors
    ep_id = "external_port_examples:pioneer_edge_01"
    assert client.put(
        f"/api/training-data/items/{ep_id}/labels",
        json={"external_ports": [{"x": -5, "y": 100, "edge_side": "L"}]},
    ).status_code == 400
    assert client.put(
        f"/api/training-data/items/{ep_id}/labels",
        json={"external_ports": [{"x": 1500, "y": 100, "edge_side": "L"}]},
    ).status_code == 400
    assert client.put(
        f"/api/training-data/items/{ep_id}/labels",
        json={"external_ports": [{"x": 100, "y": 100, "edge_side": "DIAGONAL"}]},
    ).status_code == 400
    # Saving YOLO boxes on external_port_examples tile rejected with 400
    assert client.put(
        f"/api/training-data/items/{ep_id}/labels",
        json={"yolo_boxes": []},
    ).status_code == 400


def test_symlink_escape_rejected_on_save(isolated_env, tmp_path: Path):
    _, cat, train_root = isolated_env
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    # Force catalog load, then replace label file with a symlink pointing outside training_root
    cat.get_summary()
    lbl_file = train_root / "multi_brand_tiles" / "labels_distilled" / "tr_01_yam.txt"
    lbl_file.unlink()
    lbl_file.symlink_to(outside_secret)

    with pytest.raises(InvalidItemIdError):
        cat.save_item_labels(
            "multi_brand_tiles:tr_01_yam",
            {"yolo_boxes": [{"cls": "res", "cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1}]},
        )
    assert outside_secret.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"


# ---------------------------------------------------------------------------
# 7. Static frontend assets expose editor UI controls
# ---------------------------------------------------------------------------

def test_training_frontend_assets_include_editor_controls(isolated_env):
    client, _, _ = isolated_env

    r_html = client.get("/training.html")
    assert r_html.status_code == 200
    html = r_html.text
    for elem_id in (
        "btnToggleEditMode",
        "btnRevertOriginal",
        "unsavedBadge",
        "editorToolbar",
        "editorLayerSelect",
        "btnToolSelect",
        "btnToolDraw",
        "editorDrawClass",
        "btnDeleteSelected",
        "btnUndo",
        "btnRedo",
        "btnSaveEdits",
        "btnCancelEdits",
        "selectedEditorPanel",
        "stagePinTooltip",
    ):
        assert f'id="{elem_id}"' in html

    r_tokens_css = client.get("/css/tokens.css")
    assert r_tokens_css.status_code == 200
    assert "--teal:" in r_tokens_css.text

    r_css = client.get("/css/training.css")
    assert r_css.status_code == 200
    assert ".editor-toolbar" in r_css.text
    assert ".ov-resize-handle-box" in r_css.text

    r_js = client.get("/js/training.js")
    assert r_js.status_code == 200
    assert "./training/label_editor.js" in r_js.text

    for submod in ("state.js", "gallery.js", "stage.js", "editor_pointer.js"):
        r_sub = client.get(f"/js/training/{submod}")
        assert r_sub.status_code == 200

    r_editor_js = client.get("/js/training/label_editor.js")
    assert r_editor_js.status_code == 200
    assert "./editor_pointer.js" in r_editor_js.text
    assert "api.training.saveLabels" in r_editor_js.text
    assert "api.training.revertLabels" in r_editor_js.text

    r_api = client.get("/js/api.js")
    assert r_api.status_code == 200
    assert "/labels" in r_api.text
    assert "/revert" in r_api.text
