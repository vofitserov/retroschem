"""Shared helper for backward-compatible ``backend.vector_decomp.*`` OCR shims."""

from __future__ import annotations

import sys
import types
from typing import Any, List, Optional, Sequence


class _CompatShimModule(types.ModuleType):
    """Module proxy forwarding reads, writes, and deletes to a canonical ``backend.ocr.*`` module."""

    def __getattribute__(self, name: str) -> Any:
        if (name.startswith("__") and name.endswith("__")) or name == "_impl":
            return super().__getattribute__(name)
        impl = super().__getattribute__("_impl")
        if hasattr(impl, name):
            return getattr(impl, name)
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_impl":
            super().__setattr__(name, value)
            return
        impl = super().__getattribute__("_impl")
        setattr(impl, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_impl":
            super().__delattr__(name)
            return
        impl = super().__getattribute__("_impl")
        if hasattr(impl, name):
            delattr(impl, name)
        if name in super().__getattribute__("__dict__"):
            super().__delattr__(name)

    def __dir__(self) -> List[str]:
        impl = super().__getattribute__("_impl")
        return sorted(set(super().__dir__()) | set(dir(impl)))


def install_compat_shim(
    shim_name: str,
    target_module: types.ModuleType,
    *,
    exported_all: Optional[Sequence[str]] = None,
) -> None:
    """Install a live forwarding proxy on ``sys.modules[shim_name]`` backed by ``target_module``."""
    shim = sys.modules[shim_name]
    shim.__dict__["_impl"] = target_module
    for attr_name, attr_val in vars(target_module).items():
        if not (attr_name.startswith("__") and attr_name.endswith("__")):
            shim.__dict__[attr_name] = attr_val
    if exported_all is not None:
        shim.__dict__["__all__"] = list(exported_all)
    elif hasattr(target_module, "__all__"):
        shim.__dict__["__all__"] = list(getattr(target_module, "__all__"))
    else:
        shim.__dict__["__all__"] = [
            k for k in vars(target_module) if not k.startswith("_")
        ]
    shim.__class__ = _CompatShimModule
