"""Shared path resolution, worktree data linking, and monkeypatch utilities for ``tools/``."""
from __future__ import annotations

import importlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
MAIN_CHECKOUT = Path("/Users/vofitserov/CircutConverter")

# Untracked (gitignored) image directories symlinked from RETROSCHEM_DATA_ROOT
# when evaluation/regression tools run inside a separate git worktree.
DEFAULT_UNTRACKED_DATA: Tuple[str, ...] = (
    "training/sources/tiles/images",
    "training/multi_brand_tiles/images",
)


def data_roots() -> List[Path]:
    """Return ordered deduplicated root directories for resolving untracked data files."""
    roots: List[Path] = [REPO]
    seen = {REPO.resolve()}
    env = os.environ.get("RETROSCHEM_DATA_ROOT")
    if env:
        p = Path(env)
        rp = p.resolve()
        if rp not in seen:
            roots.append(p)
            seen.add(rp)
    if MAIN_CHECKOUT.exists():
        mc = MAIN_CHECKOUT.resolve()
        if mc not in seen:
            roots.append(MAIN_CHECKOUT)
            seen.add(mc)
    return roots


def resolve(rel: str | Path, base: Optional[Path] = None) -> Path:
    """Resolve ``rel`` against ``base`` (if given), then ``data_roots()``."""
    p = Path(rel)
    if p.is_absolute():
        return p
    cands = ([base / p] if base else []) + [r / p for r in data_roots()]
    for c in cands:
        if c.exists():
            return c
    return cands[0]


def _ensure_data(rel_paths: Sequence[str] = DEFAULT_UNTRACKED_DATA) -> None:
    """Symlink untracked data dirs from ``$RETROSCHEM_DATA_ROOT`` into ``REPO`` when absent."""
    root = os.environ.get("RETROSCHEM_DATA_ROOT")
    if not root:
        return
    for rel in rel_paths:
        dst, src = REPO / rel, Path(root) / rel
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)


@contextmanager
def patched(spec: Iterable[Tuple[str, str, Any]]) -> Iterator[None]:
    """Temporarily monkeypatch ``(module_name, attr_name, replacement)`` entries."""
    saved = []
    for mod_name, attr, repl in spec:
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, attr):
            raise AttributeError(f"{mod_name}.{attr} not found")
        saved.append((mod, attr, getattr(mod, attr)))
        setattr(mod, attr, repl)
    try:
        yield
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)


__all__ = [
    "DEFAULT_UNTRACKED_DATA",
    "MAIN_CHECKOUT",
    "REPO",
    "_ensure_data",
    "data_roots",
    "patched",
    "resolve",
]
