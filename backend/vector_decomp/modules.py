"""Spatial subcircuit module clustering (cKDTree proximity + semantic naming)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .schema import DetectedElement


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        root = x
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        cur = x
        while self.parent.get(cur, cur) != root:
            nxt = self.parent[cur]
            self.parent[cur] = root
            cur = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


_TRANSISTOR_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")


def _name_module_from_composition(
    cl_els: Sequence[DetectedElement],
    mod_idx: int,
) -> str:
    """Derive a generic semantic module name from component-type composition and detected part numbers."""
    type_counts: Counter[str] = Counter(el.comp_type for el in cl_els)
    unique_pns = list(dict.fromkeys(el.part_number.upper() for el in cl_els if el.part_number))

    def _pick_pns(preferred_types: Sequence[str], limit: int = 2) -> List[str]:
        pref = list(
            dict.fromkeys(
                el.part_number.upper()
                for el in cl_els
                if el.part_number and el.comp_type in preferred_types
            )
        )
        return (pref or unique_pns)[:limit]

    has_coupled = any((el.annotations or {}).get("magnetic_group_id") for el in cl_els)
    n_ind = type_counts["ind"] + type_counts["ind_tapped"]
    n_diodes = type_counts["diode"] + type_counts["zener"]
    n_tx = sum(type_counts[t] for t in _TRANSISTOR_TYPES)

    if type_counts["antenna"] > 0:
        tags = _pick_pns(("njf", "pjf", "npn", "pnp", "ic", "crystal"))
        return f"RF Front-End Stage ({', '.join(tags)})" if tags else "RF Front-End Stage"

    if type_counts["ic"] > 0:
        tags = _pick_pns(("ic",))
        base = "RF/IF IC Stage" if (type_counts["crystal"] > 0 or n_ind >= 2 or has_coupled) else "IC Stage"
        return f"{base} ({', '.join(tags)})" if tags else f"{base} {mod_idx}"

    if type_counts["opamp"] + type_counts["opamp2"] > 0:
        tags = _pick_pns(("opamp", "opamp2"))
        return f"Op-Amp Stage ({', '.join(tags)})" if tags else f"Op-Amp Stage {mod_idx}"

    if (
        (type_counts["zener"] >= 1 and (n_diodes >= 2 or type_counts["polcap"] >= 1))
        or (type_counts["diode"] >= 4 and type_counts["polcap"] >= 1)
    ):
        tags = _pick_pns(("zener", "diode", "npn", "pnp"))
        return f"Power Supply / Regulator ({', '.join(tags)})" if tags else "Power Supply / Regulator"

    if type_counts["crystal"] >= 1 or type_counts["varcap"] >= 1 or has_coupled or n_ind >= 2:
        tags = _pick_pns(("njf", "pjf", "npn", "pnp", "crystal"))
        return f"RF / Tuned Stage ({', '.join(tags)})" if tags else f"RF / Tuned Stage {mod_idx}"

    if n_tx > 0:
        tags = _pick_pns(_TRANSISTOR_TYPES)
        return f"Transistor Stage ({', '.join(tags)})" if tags else f"Transistor Stage {mod_idx}"

    if n_diodes > 0:
        tags = _pick_pns(("zener", "diode"))
        return f"Diode Stage ({', '.join(tags)})" if tags else f"Diode Stage {mod_idx}"

    if unique_pns:
        return f"Analog Stage {mod_idx} ({', '.join(unique_pns[:2])})"

    return f"Subcircuit Module {mod_idx}"


def cluster_detected_modules(
    elements: Sequence[DetectedElement],
    img_w: int,
    img_h: int,
    *,
    estimated_symbol_px: float = 85.0,
) -> List[Dict[str, Any]]:
    """
    Cluster detected non-ground circuit elements spatially (cKDTree connected proximity)
    into high-level analog subcircuit modules with normalized bounding boxes & auto-names.
    """
    comps = [el for el in elements if el.comp_type != "gnd"]
    if not comps:
        return []

    pts = np.array([[el.cx, el.cy] for el in comps], dtype=np.float32)
    cluster_r = float(np.clip(estimated_symbol_px * 4.5, 220.0, 540.0))
    tree = cKDTree(pts)
    nbrs = tree.query_ball_point(pts, r=cluster_r)

    uf = _UnionFind()
    for i in range(len(comps)):
        uf.add(i)
    for i, js in enumerate(nbrs):
        for j in js:
            if j > i:
                uf.union(i, j)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(comps)):
        groups[uf.find(i)].append(i)

    # Merge tiny 1-2 element stragglers into nearest larger cluster if within 1.8x cluster_r
    large_roots = [r for r, idxs in groups.items() if len(idxs) >= 3]
    if large_roots:
        for r, idxs in list(groups.items()):
            if len(idxs) >= 3:
                continue
            cx_s = float(np.mean([comps[i].cx for i in idxs]))
            cy_s = float(np.mean([comps[i].cy for i in idxs]))
            best_r = None
            best_d = cluster_r * 1.8
            for lr in large_roots:
                d = min(math.hypot(comps[i].cx - cx_s, comps[i].cy - cy_s) for i in groups[lr])
                if d < best_d:
                    best_d = d
                    best_r = lr
            if best_r is not None:
                groups[best_r].extend(idxs)
                del groups[r]

    min_cluster_size = 3 if len(comps) >= 12 else 1
    valid_clusters = [idxs for idxs in groups.values() if len(idxs) >= min_cluster_size]
    if not valid_clusters:
        valid_clusters = list(groups.values())

    def _cluster_sort_key(idxs: List[int]) -> Tuple[int, float]:
        cy = float(np.mean([comps[i].cy for i in idxs]))
        cx = float(np.mean([comps[i].cx for i in idxs]))
        return (int(cy // max(400.0, img_h * 0.18)), cx)

    valid_clusters.sort(key=_cluster_sort_key)

    modules: List[Dict[str, Any]] = []
    pad = max(36.0, estimated_symbol_px * 0.55)
    for mod_idx, idxs in enumerate(valid_clusters, start=1):
        cl_els = [comps[i] for i in idxs]
        x0 = max(0.0, min(el.bbox[0] for el in cl_els) - pad)
        y0 = max(0.0, min(el.bbox[1] for el in cl_els) - pad)
        x1 = min(float(img_w), max(el.bbox[0] + el.bbox[2] for el in cl_els) + pad)
        y1 = min(float(img_h), max(el.bbox[1] + el.bbox[3] for el in cl_els) + pad)

        name = _name_module_from_composition(cl_els, mod_idx)

        modules.append(
            {
                "id": f"mod_{mod_idx}",
                "name": name,
                "bbox_norm": [
                    round(x0 / max(1, img_w), 4),
                    round(y0 / max(1, img_h), 4),
                    round((x1 - x0) / max(1, img_w), 4),
                    round((y1 - y0) / max(1, img_h), 4),
                ],
                "component_count": len(cl_els),
            }
        )

    name_counts: Dict[str, int] = defaultdict(int)
    for mod in modules:
        name_counts[mod["name"]] += 1
    seen_counts: Dict[str, int] = defaultdict(int)
    for mod in modules:
        base_name = mod["name"]
        if name_counts[base_name] > 1:
            seen_counts[base_name] += 1
            mod["name"] = f"{base_name} #{seen_counts[base_name]}"

    return modules
