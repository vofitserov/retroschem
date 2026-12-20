"""
Compatibility facade for the OCR stage (implementation lives in ``backend.ocr``).

Stage 4 of the vector-first decomposition engine: local pure-ONNX schematic text extraction
and joint component annotation (RefDes + SPICE value + part number).

Public API:
- extract_ocr_tokens(gray, binary, *, is_dense_sheet=False, min_wire_length=24, bgr=None)
- annotate_elements_with_ocr(elements, tokens, *, search_radius=95.0)
- extract_local_ocr_for_elements(gray, binary, elements, *, exclude_rects=None, ...)
- annotate_large_sheet_elements(elements, tokens, *, search_radius=None)

Every name (public or private) that used to live here is re-exported. Assigning an attribute on
this module (e.g. ``ocr_annotator._OCR_ENGINE = None``) is forwarded to the defining
``backend.ocr`` submodule so monkeypatches keep reaching module-global lookups there.
"""

from __future__ import annotations

import logging
import sys
import types

from ..ocr import (
    engine,
    parts,
    common,
    repair,
    classify,
    raw_box,
    preprocess,
    extract,
    extract_local,
    rescue,
    associate,
    associate_res,
    large_sheet,
)
from ..ocr.engine import (
    _OCR_POOL_LOCK,
    _pad_crop_for_native_ocr,
    _get_ocr_engine,
    _get_ocr_worker_engines,
)
from ..ocr.parts import (
    _KNOWN_PART_HINTS,
    _DUAL_TRANSISTOR_PARTS,
    _DISPLAY_CASE_PARTS,
    _PART_FAMILY_RULES,
)
from ..ocr.common import (
    _REFDES_PREFIX_TO_HINT,
    _RE_REFDES,
    _RE_ANT_BARE,
    _RE_NET_LABEL,
    _PROSE_STOPWORDS,
    _CAP_VOLT_RATINGS,
    _E24_BASE_MANTISSAS,
    _E24_BARE_RES_VALS,
    _ELECTROLYTIC_VOLT_GUARD_INTS,
    _has_ascii_alnum,
    _strip_edge_noise,
    _canonicalize_refdes,
    _E24_RES_INT_VALS,
    _STD_CAP_P_VALS,
    _is_coil_loop_gibberish,
    _RE_NUM_OR_VOLT_LIKE,
    _get_token_extra,
    _set_token_extra,
    _is_numeric_or_voltage_like,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _STRICT_SINGLE_SCHEMATIC_LETTERS,
    _RE_SHORT_NUM_OR_VOLT,
    _has_cjk_chars,
    _TRANSISTOR_TYPES,
    _RES_TYPES,
    _CAP_TYPES,
    _DIODE_TYPES,
    _OPAMP_TYPES,
    _MAG_TYPES,
    _SOURCE_TYPES,
    _family_of,
    _hints_same_family,
    _SUBOHM_RKM_VALS,
    _RE_RES_REFDES_NUM,
    _RE_ANY_REFDES_NUM,
    _extract_res_refdes_num,
    _extract_any_refdes_num_str,
    _extract_clipped_refdes_candidate_int,
    _tokens_bbox_overlap_ratio,
    _token_element_distance,
    _median_element_span,
    _point_in_any_rect,
)
from ..ocr.repair import (
    _repair_part_number_ocr,
    _parse_refdes_sequence,
    _repair_noisy_refdes_pair,
    _split_glued_refdes_value,
)
from ..ocr.classify import (
    _match_part_number,
    _format_normalized_value,
    classify_text_token,
    parse_shared_legend,
    _is_prose_banner,
    classify_token_category,
    _quick_domain_bonus,
)
from ..ocr.raw_box import (
    _extract_tokens_from_raw_box,
    _dedup_raw_ocr_boxes,
    _should_accept_raw_box_text,
    _should_keep_bare_value_token,
    _find_ink_valley_split,
    _split_merged_raw_boxes_with_eocr,
)
from ..ocr.preprocess import (
    _build_iec_wall_protection_mask,
    _clean_stipple_for_ocr,
    _resolve_color_bgr,
    _is_red_ink_bbox,
    _apply_red_ink_dc_voltage_filter,
)
from ..ocr.extract import (
    _RE_DECIMAL_RECOVERY_CAND,
    _RE_SHORT_PORT_PROSE_KEEP,
    _run_native_schematic_ocr_pass,
    _extract_cc_residual_raw_items,
    _rescue_single_letter_subscript_probes,
    extract_ocr_tokens,
)
from ..ocr.extract_local import (
    _normalize_exclude_rects,
    _rect_excluded_fraction,
    _extract_window_bounds,
    _subdivide_large_crop,
    _plan_local_ocr_crops,
    _prepare_local_ocr_crop,
    _has_vertical_text_candidates,
    _run_selective_90cw_ocr,
    _dedup_local_tokens,
    extract_local_ocr_for_elements,
)
from ..ocr.rescue import _extract_flank_text_clusters_local, _rescue_unlabeled_component_side_refdes
from ..ocr.associate import (
    _link_stacked_multi_refdes,
    _compatibility_weight,
    _solve_global_assignment,
    _refine_comp_type_from_evidence,
    _apply_part_number_to_element,
    _detect_text_interior_vec_ghosts,
    _detect_association_ghost_tokens,
    annotate_elements_with_ocr,
)
from ..ocr.associate_res import (
    _build_res_series_bands,
    _is_in_res_series,
    _guard_adjacent_cap_voltage_tokens,
    _find_res_refdes_value_pairs,
    _resolve_contextual_rkm_subohm,
    _recover_clipped_resistor_refdes,
)
from ..ocr.large_sheet import _bisect_large_cluster, annotate_large_sheet_elements
from ..vintage_library import VINTAGE_MODELS, format_si_value, parse_spice_value
from .ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from .schema import AnnotatedTextToken, DetectedElement

_log = logging.getLogger(__name__)

# Defining submodules in dependency order: the first one holding a name is where it is defined.
_SUBMODULES = (
    engine,
    parts,
    common,
    repair,
    classify,
    raw_box,
    preprocess,
    associate_res,
    associate,
    extract,
    rescue,
    extract_local,
    large_sheet,
)
_EXTERNAL_NAMES = {
    "VINTAGE_MODELS",
    "format_si_value",
    "parse_spice_value",
    "OCRRecallConfig",
    "get_ocr_recall_config",
    "AnnotatedTextToken",
    "DetectedElement",
}


# Public API first; the rest are compatibility re-exports used by other modules and tests.
__all__ = [
    "extract_ocr_tokens",
    "annotate_elements_with_ocr",
    "extract_local_ocr_for_elements",
    "annotate_large_sheet_elements",
    "classify_text_token",
    "parse_shared_legend",
]
__all__ += [
    "_OCR_POOL_LOCK",
    "_pad_crop_for_native_ocr",
    "_get_ocr_engine",
    "_get_ocr_worker_engines",
    "_KNOWN_PART_HINTS",
    "_DUAL_TRANSISTOR_PARTS",
    "_DISPLAY_CASE_PARTS",
    "_PART_FAMILY_RULES",
    "_REFDES_PREFIX_TO_HINT",
    "_RE_REFDES",
    "_RE_ANT_BARE",
    "_RE_NET_LABEL",
    "_PROSE_STOPWORDS",
    "_CAP_VOLT_RATINGS",
    "_E24_BASE_MANTISSAS",
    "_E24_BARE_RES_VALS",
    "_ELECTROLYTIC_VOLT_GUARD_INTS",
    "_has_ascii_alnum",
    "_strip_edge_noise",
    "_canonicalize_refdes",
    "_E24_RES_INT_VALS",
    "_STD_CAP_P_VALS",
    "_is_coil_loop_gibberish",
    "_RE_NUM_OR_VOLT_LIKE",
    "_get_token_extra",
    "_set_token_extra",
    "_is_numeric_or_voltage_like",
    "_VALID_SINGLE_SCHEMATIC_LETTERS",
    "_STRICT_SINGLE_SCHEMATIC_LETTERS",
    "_RE_SHORT_NUM_OR_VOLT",
    "_has_cjk_chars",
    "_TRANSISTOR_TYPES",
    "_RES_TYPES",
    "_CAP_TYPES",
    "_DIODE_TYPES",
    "_OPAMP_TYPES",
    "_MAG_TYPES",
    "_SOURCE_TYPES",
    "_family_of",
    "_hints_same_family",
    "_SUBOHM_RKM_VALS",
    "_RE_RES_REFDES_NUM",
    "_RE_ANY_REFDES_NUM",
    "_extract_res_refdes_num",
    "_extract_any_refdes_num_str",
    "_extract_clipped_refdes_candidate_int",
    "_tokens_bbox_overlap_ratio",
    "_token_element_distance",
    "_median_element_span",
    "_point_in_any_rect",
    "_repair_part_number_ocr",
    "_parse_refdes_sequence",
    "_repair_noisy_refdes_pair",
    "_split_glued_refdes_value",
    "_match_part_number",
    "_format_normalized_value",
    "_is_prose_banner",
    "classify_token_category",
    "_quick_domain_bonus",
    "_extract_tokens_from_raw_box",
    "_dedup_raw_ocr_boxes",
    "_should_accept_raw_box_text",
    "_should_keep_bare_value_token",
    "_find_ink_valley_split",
    "_split_merged_raw_boxes_with_eocr",
    "_build_iec_wall_protection_mask",
    "_clean_stipple_for_ocr",
    "_resolve_color_bgr",
    "_is_red_ink_bbox",
    "_apply_red_ink_dc_voltage_filter",
    "_RE_DECIMAL_RECOVERY_CAND",
    "_RE_SHORT_PORT_PROSE_KEEP",
    "_run_native_schematic_ocr_pass",
    "_extract_cc_residual_raw_items",
    "_rescue_single_letter_subscript_probes",
    "_normalize_exclude_rects",
    "_rect_excluded_fraction",
    "_extract_window_bounds",
    "_subdivide_large_crop",
    "_plan_local_ocr_crops",
    "_prepare_local_ocr_crop",
    "_has_vertical_text_candidates",
    "_run_selective_90cw_ocr",
    "_dedup_local_tokens",
    "_extract_flank_text_clusters_local",
    "_rescue_unlabeled_component_side_refdes",
    "_link_stacked_multi_refdes",
    "_compatibility_weight",
    "_solve_global_assignment",
    "_refine_comp_type_from_evidence",
    "_apply_part_number_to_element",
    "_detect_text_interior_vec_ghosts",
    "_detect_association_ghost_tokens",
    "_build_res_series_bands",
    "_is_in_res_series",
    "_guard_adjacent_cap_voltage_tokens",
    "_find_res_refdes_value_pairs",
    "_resolve_contextual_rkm_subohm",
    "_recover_clipped_resistor_refdes",
    "_bisect_large_cluster",
    "VINTAGE_MODELS",
    "format_si_value",
    "parse_spice_value",
    "OCRRecallConfig",
    "get_ocr_recall_config",
    "AnnotatedTextToken",
    "DetectedElement",
]


_DEFINING_MODULE = {"_OCR_ENGINE": engine}
for _name in __all__:
    if _name not in _EXTERNAL_NAMES:
        _DEFINING_MODULE[_name] = next(m for m in _SUBMODULES if _name in vars(m))


class _OCRAnnotatorCompatModule(types.ModuleType):
    """Forward attribute writes to the defining ``backend.ocr`` submodule."""

    def __getattr__(self, name):
        if name == "_OCR_ENGINE":
            return engine._OCR_ENGINE
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        target = _DEFINING_MODULE.get(name)
        if target is not None:
            setattr(target, name, value)
        if name != "_OCR_ENGINE":
            super().__setattr__(name, value)


sys.modules[__name__].__class__ = _OCRAnnotatorCompatModule
