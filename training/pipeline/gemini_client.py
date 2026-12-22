"""
Shared Gemini API Client & Structured-Output Caller for RetroSchem training,
labeling, teacher distillation, and layout QA evaluation.

Replaces duplicated `_build_client` / `_ask` helpers scattered across training and tools scripts.
Supports Vertex AI ADC (`enterprise=True`, `GOOGLE_CLOUD_PROJECT`) and `GEMINI_API_KEY` fallback.
"""

from __future__ import annotations

import base64
import os
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Type, TypeVar, Union

from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_PROJECT

T = TypeVar("T")

_SHARED_CLIENT: Any = None
_SHARED_CLIENT_KEY: Optional[tuple] = None
_SHARED_CLIENT_LOCK = threading.Lock()


def ensure_ssl_certs() -> None:
    """Point SSL_CERT_FILE at certifi's CA bundle on macOS when unset."""
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def build_gemini_client(
    project: Optional[str] = None,
    location: str = "global",
    timeout_ms: int = 90_000,
    *,
    cached: bool = True,
) -> Any:
    """
    Construct (or reuse) a `google.genai.Client` using Vertex AI ADC or `GEMINI_API_KEY`.
    Keeping a process-wide cached client prevents premature HTTP socket teardown during
    concurrent batch labeling jobs.
    """
    global _SHARED_CLIENT, _SHARED_CLIENT_KEY

    ensure_ssl_certs()
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or (None if api_key else DEFAULT_GEMINI_PROJECT)
    key = (gcp_project, location, int(timeout_ms), bool(api_key))

    if cached:
        with _SHARED_CLIENT_LOCK:
            if _SHARED_CLIENT is not None and _SHARED_CLIENT_KEY == key:
                return _SHARED_CLIENT

    from google import genai
    from google.genai import types

    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    if gcp_project and not api_key:
        client = genai.Client(enterprise=True, project=gcp_project, location=location, http_options=http_opts)
    elif api_key:
        client = genai.Client(api_key=api_key, http_options=http_opts)
    else:
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT (with Vertex AI ADC) or GEMINI_API_KEY to run Gemini calls.")

    if cached:
        with _SHARED_CLIENT_LOCK:
            _SHARED_CLIENT = client
            _SHARED_CLIENT_KEY = key
    return client


# Convenience alias for `build_gemini_client`
_build_client = build_gemini_client


def call_gemini_structured(
    prompt: str,
    images: Union[bytes, Path, Sequence[Union[bytes, Path]]],
    schema_cls: Type[T],
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    thinking: str = "high",
    resolution: Optional[str] = "ultra_high",
    project: Optional[str] = None,
    timeout_ms: int = 120_000,
    client: Any = None,
) -> T:
    """
    Run a structured-JSON Gemini Interactions call with automatic thinking-level fallback
    and exponential backoff across transient network/empty-output failures.
    """
    img_list: List[Union[bytes, Path]] = (
        [images] if isinstance(images, (bytes, bytearray, Path)) else list(images)
    )
    inputs: List[dict] = [{"type": "text", "text": prompt}]
    for item in img_list:
        raw = item.read_bytes() if isinstance(item, Path) else bytes(item)
        entry: dict = {
            "type": "image",
            "data": base64.b64encode(raw).decode("ascii"),
            "mime_type": "image/png",
        }
        if resolution:
            entry["resolution"] = resolution
        inputs.append(entry)

    levels = {
        "high": ["high", "high", "medium", "medium", "low"],
        "medium": ["medium", "medium", "low", "low"],
        "low": ["low", "low"],
    }.get(thinking, [thinking] * 3)

    cli = client or build_gemini_client(project=project, timeout_ms=timeout_ms)
    last_exc: Optional[Exception] = None
    for attempt, level in enumerate(levels):
        try:
            resp = cli.interactions.create(
                model=model,
                input=inputs,
                generation_config={"thinking_level": level},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema_cls.model_json_schema(),
                },
                store=False,
            )
            txt = getattr(resp, "output_text", None) or getattr(resp, "text", None)
            if not txt:
                raise ValueError("Empty structured response from Gemini")
            return schema_cls.model_validate_json(txt)
        except Exception as exc:
            last_exc = exc
            time.sleep(min(8.0, 1.5 * (attempt + 1)))

    raise RuntimeError(f"Gemini structured call failed after {len(levels)} attempts: {last_exc}") from last_exc
