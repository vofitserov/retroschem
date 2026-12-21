"""Spatial subcircuit module clustering (cKDTree proximity + semantic naming)."""

from __future__ import annotations

import math
from collections import defaultdict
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

        pns = [el.part_number.upper() for el in cl_els if el.part_number]
        types = [el.comp_type for el in cl_els]
        unique_pns = list(dict.fromkeys(pns))

        if any("TA7136" in p for p in unique_pns):
            name = "Phono EQ / Op-Amp Stage (TA7136P)"
        elif any("HA1137" in p for p in unique_pns):
            name = "FM IF Amplifier Stage (HA1137)"
        elif any("HA1156" in p for p in unique_pns):
            name = "FM MPX Stereo Decoder (HA1156)"
        elif any("HA1196" in p or "HA1138" in p for p in unique_pns):
            name = f"AM/FM Tuner IC Stage ({unique_pns[0]})"
        elif any("2SK" in p for p in unique_pns) or "antenna" in types:
            tag = next((p for p in unique_pns if "2SK" in p), None)
            name = f"RF Front-End Stage ({tag})" if tag else "RF Front-End Stage"
        elif any("WZ-" in p or "2SD313" in p or "2SB507" in p for p in unique_pns) or (
            "zener" in types and sum(1 for t in types if t in ("diode", "zener")) >= 2
        ):
            tag = next((p for p in unique_pns if "WZ-" in p or "2SD" in p), None)
            name = f"Power Supply / Regulator ({tag})" if tag else "Power Supply / Regulator"
        elif "opamp" in types or "opamp2" in types:
            name = f"Op-Amp Stage ({unique_pns[0]})" if unique_pns else f"Op-Amp Stage {mod_idx}"
        elif "transformer" in types:
            name = f"RF/IF Transformer Stage {mod_idx}"
        elif unique_pns:
            top_pns = ", ".join(unique_pns[:2])
            name = f"Analog Stage {mod_idx} ({top_pns})"
        else:
            name = f"Subcircuit Module {mod_idx}"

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
