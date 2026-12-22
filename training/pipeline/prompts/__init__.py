"""
Unified, versioned Gemini prompt registry for RetroSchem labeling, OCR,
transistor benchmarking, teacher distillation, and side-by-side layout QA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PromptSpec:
    id: str
    category: str
    version: str
    description: str
    template: str
    variables: Tuple[str, ...] = ()

    def render(self, **kwargs: object) -> str:
        return self.template.format(**kwargs) if self.variables else self.template


from .evaluation import (  # noqa: E402
    EVALUATION_PROMPTS,
    LAYOUT_EVAL_PROMPT_TEMPLATE,
    TEACHER_CROP_VERIFY_PROMPT,
    TEACHER_TILE_AUDIT_PROMPT,
)
from .labeling import (  # noqa: E402
    CHECKSET_ADJUDICATE_PROMPT,
    CHECKSET_BASE_PROMPT,
    COIL_WINDING_RELABEL_PROMPT,
    LABELING_PROMPTS,
    PIN_TABLE,
    TILES1000_ADJ_PROMPT,
    TILES1000_COMP_PROMPT,
    TILES1000_NET_ADJ_PROMPT,
    TILES1000_TEXT_ADJ_PROMPT,
    TILES1000_TEXT_PROMPT,
    TILES1000_ZOOM_PROMPT,
)
from .ocr import (  # noqa: E402
    OCR_PASS1_PROMPT_TEMPLATE,
    OCR_PASS2_PROMPT_TEMPLATE,
    OCR_PROMPTS,
)
from .transistor import (  # noqa: E402
    TRANSISTOR_ADJUDICATE_PROMPT,
    TRANSISTOR_BASE_PROMPT,
    TRANSISTOR_PROMPTS,
    TRANSISTOR_ZOOM_PROMPT,
)

PROMPT_REGISTRY: Dict[str, PromptSpec] = {}
for _group in (LABELING_PROMPTS, OCR_PROMPTS, TRANSISTOR_PROMPTS, EVALUATION_PROMPTS):
    for _spec in _group:
        PROMPT_REGISTRY[_spec.id] = _spec


def get_prompt(prompt_id: str) -> PromptSpec:
    if prompt_id not in PROMPT_REGISTRY:
        raise KeyError(f"Unknown prompt id {prompt_id!r}. Available: {sorted(PROMPT_REGISTRY)}")
    return PROMPT_REGISTRY[prompt_id]


def render_prompt(prompt_id: str, **kwargs: object) -> str:
    return get_prompt(prompt_id).render(**kwargs)


def list_prompts(category: Optional[str] = None) -> List[PromptSpec]:
    specs = list(PROMPT_REGISTRY.values())
    if category:
        cat = category.strip().lower()
        specs = [s for s in specs if s.category.lower() == cat]
    return specs


__all__ = [
    "CHECKSET_ADJUDICATE_PROMPT",
    "CHECKSET_BASE_PROMPT",
    "COIL_WINDING_RELABEL_PROMPT",
    "LAYOUT_EVAL_PROMPT_TEMPLATE",
    "OCR_PASS1_PROMPT_TEMPLATE",
    "OCR_PASS2_PROMPT_TEMPLATE",
    "PIN_TABLE",
    "PROMPT_REGISTRY",
    "PromptSpec",
    "TEACHER_CROP_VERIFY_PROMPT",
    "TEACHER_TILE_AUDIT_PROMPT",
    "TILES1000_ADJ_PROMPT",
    "TILES1000_COMP_PROMPT",
    "TILES1000_NET_ADJ_PROMPT",
    "TILES1000_TEXT_ADJ_PROMPT",
    "TILES1000_TEXT_PROMPT",
    "TILES1000_ZOOM_PROMPT",
    "TRANSISTOR_ADJUDICATE_PROMPT",
    "TRANSISTOR_BASE_PROMPT",
    "TRANSISTOR_ZOOM_PROMPT",
    "get_prompt",
    "list_prompts",
    "render_prompt",
]
