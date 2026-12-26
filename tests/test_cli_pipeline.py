"""Unit and smoke tests for the standalone CLI recognition runner (`run_pipeline.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

import run_pipeline as cli


def test_parse_formats_valid_and_all() -> None:
    assert cli.parse_formats("asc,cir") == {"asc", "cir"}
    assert cli.parse_formats("all") == set(cli.ALL_FORMATS)
    assert cli.parse_formats("all,zip") == set(cli.ALL_FORMATS) | {"zip"}
    with pytest.raises(ValueError, match="Unsupported format"):
        cli.parse_formats("asc,kicad")


def test_collect_input_images_and_batch_dirs(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"png")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "a.png").write_bytes(b"png2")

    flat = cli.collect_input_images([str(tmp_path)], recursive=False)
    assert [p.name for p in flat] == ["a.png"]

    rec = cli.collect_input_images([str(tmp_path)], recursive=True)
    assert len(rec) == 2

    dirs = cli._resolve_target_dirs(rec, str(tmp_path / "out"), is_batch=True)
    assert [d.name for d in dirs] == ["a", "a_2"]

    single_dir = cli._resolve_target_dirs([flat[0]], str(tmp_path / "custom"), is_batch=False)
    assert single_dir == [tmp_path / "custom"]


def test_build_pipeline_inputs_overrides() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "schematics/esp_p06-f0.gif",
            "--crop",
            "0.1",
            "0.2",
            "0.5",
            "0.4",
            "--no-deskew",
            "--no-ocr",
            "--wire-field",
            "off",
            "--neural-outlines",
            "off",
            "--tile-min",
            "1400",
            "--workers",
            "3",
            "--strict",
        ]
    )
    opts, cfg, max_workers = cli.build_pipeline_inputs(args)
    assert opts.auto_deskew is False
    assert opts.enable_ocr is False
    assert opts.crop_x == pytest.approx(0.1)
    assert opts.crop_w == pytest.approx(0.5)
    assert cfg.wire_field_mode == "off"
    assert cfg.neural_outlines_mode == "off"
    assert cfg.tile_min_px == 1400
    assert cfg.tile_max_px == 1400
    assert cfg.tiled_workers == 3
    assert cfg.strict is True
    assert max_workers == 3


def test_cli_end_to_end_exports_and_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample = Path("schematics/esp_p06-f0.gif")
    assert sample.is_file()

    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            str(sample),
            "-o",
            str(out_dir),
            "--formats",
            "all,zip",
            "--sim-directive",
            ".op",
            "--title",
            "CLI Smoke Test",
            "--json-summary",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["title"] == "CLI Smoke Test"
    assert summary["components"] >= 1
    assert (out_dir / "esp_p06-f0.asc").is_file()
    assert (out_dir / "esp_p06-f0.cir").is_file()
    assert (out_dir / "esp_p06-f0.json").is_file()
    assert (out_dir / "esp_p06-f0.svg").is_file()
    assert (out_dir / "esp_p06-f0_erc.json").is_file()
    assert (out_dir / "esp_p06-f0_meta.json").is_file()
    assert (out_dir / "previews" / "original.png").is_file()
    assert (out_dir / "esp_p06-f0_bundle.zip").is_file()
    with zipfile.ZipFile(out_dir / "esp_p06-f0_bundle.zip") as zf:
        names = set(zf.namelist())
        assert {"esp_p06-f0.asc", "esp_p06-f0.cir", "esp_p06-f0_schematic.json", "esp_p06-f0.svg", "README.txt"} <= names

    # Missing input exits with code 1
    assert cli.main([str(tmp_path / "does_not_exist.png")]) == 1

    # --fail-on-erc exits with code 2 when ERC has errors
    if not summary["erc"]["valid"]:
        rc_erc = cli.main([str(sample), "--no-write", "--fail-on-erc", "-q"])
        assert rc_erc == 2
