"""Shared pytest configuration.

Slow full-sheet end-to-end tests (>= ~10 s each, ~6 min total) are marked `slow` and skipped
by default. Run everything with:  pytest -m "slow or not slow"
"""
import pytest

_SLOW_TESTS = {
    "test_toshiba_schematic.py::test_full_sheet_toshiba_sa725_end_to_end",
    "test_yamaha_schematic.py::test_full_sheet_yamaha_cr620_end_to_end",
    "test_zoom_ui.py::test_full_sx550_hires_demo_endpoint_end_to_end",
    "test_storefront_api.py::test_workbench_extract_large_sheet_serves_full_9527x6806_assets",
    "test_resistor_disambiguation.py::test_real_pioneer_sx550_zero_non_e24_resistor_errors_and_all_28_part_numbers",
    "test_large_schematic.py::test_full_sheet_pioneer_sx550_9527x6806_end_to_end_and_12_tile_gemini_accuracy",
    "test_refdes_recognition.py::test_full_pioneer_sx550_r57_and_ic_refdes_e2e",
    "test_fullscale_ocr.py::test_full_sheet_pioneer_sx550_zero_downscale_and_part_number_accuracy",
    "test_five_features.py::test_feature4_large_sheet_catalog_parity_with_single_tile",
    "test_vision_pipeline.py::test_pioneer_sx550_12_tile_gemini_benchmark_high_accuracy",
    "test_vector_decomp.py::test_vector_decomp_pioneer_sx550_dip_ics_and_jis_parts",
    "test_ic_pins_and_routing.py::test_toshiba_q103_ha11211_all_18_circled_pins_wired",
    "test_ic_pins_and_routing.py::test_toshiba_q201_upc1161_all_16_circled_pins_exact_ocr",
    "test_iter3_algo_fixes.py::test_real_eval_tiles_iter3_targets",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        key = f"{item.path.name}::{item.originalname}"
        if key in _SLOW_TESTS:
            item.add_marker(pytest.mark.slow)
