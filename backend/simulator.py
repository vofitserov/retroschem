"""
SPICE-Grade Modified Nodal Analysis (MNA) Analog Circuit Simulator
tailored for vintage discrete solid-state electronics.

Supports:
- Linear passives: Resistors (R), Capacitors (C / PolCap), Inductors (L),
  Mutually Coupled Transformers (T / K).
- Independent Voltage (V) and Current (I) sources: DC, AC small-signal, SINE, PULSE.
- Nonlinear vintage semiconductors:
  * Diodes & Zener Diodes (Shockley + reverse breakdown)
  * NPN & PNP BJTs (Ebers-Moll + Early effect + Cje/Cjc)
  * N & P JFETs and MOSFETs (Shichman-Hodges + lambda + Cgs/Cgd)
  * Vintage Op-Amps (uA741, TL072, LM358, NE5532 with finite Aol, GBW pole, soft rail saturation)
- Analyses:
  * .op   DC Operating Point (node voltages, currents, power, transistor regions, post-DC ERC)
  * .ac   AC Small-Signal Frequency Sweep (Bode Magnitude dB, Phase deg, -3dB bandwidth, gain)
  * .tran Transient Time-Domain Waveforms (starting from DC operating point, Vpp/RMS stats)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .common.part_registry import resolve_vintage_model
from .erc_validator import run_erc
from .models import ComponentModel, SchematicModel, SimulationRequest
from .netlist import ExtractedTopology, extract_topology
from .vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    eval_source_at_time,
    get_magnetic_group_coupling_k,
    get_magnetic_group_id,
    get_tapped_ind_ordered_tap_pins,
    get_tapped_ind_tap_fraction,
    get_tapped_ind_tap_fractions,
    is_tapped_inductor,
    parse_source_spec,
    parse_spice_value,
    parse_transformer_value,
    split_multi_tapped_inductance,
    split_tapped_inductance,
)

VT = 0.02585199  # Thermal voltage at 300 K (26.85 C)
GMIN_DEFAULT = 1e-11
MAX_EXP_ARG = 38.0


def _safe_exp(x: float) -> Tuple[float, float]:
    """Compute (exp(x), d/dx exp(x)) with linear continuation above MAX_EXP_ARG to avoid overflow."""
    if x > MAX_EXP_ARG:
        e = math.exp(MAX_EXP_ARG)
        return e * (1.0 + (x - MAX_EXP_ARG)), e
    if x < -MAX_EXP_ARG:
        return math.exp(-MAX_EXP_ARG), math.exp(-MAX_EXP_ARG)
    e = math.exp(x)
    return e, e


def _pnjlim(vnew: float, vold: float, vt: float, vcrit: float) -> float:
    """SPICE-standard PN junction voltage step limiting for rock-solid Newton convergence."""
    if vnew > vcrit and abs(vnew - vold) > 2.0 * vt:
        if vold > 0.0:
            arg = 1.0 + (vnew - vold) / vt
            if arg > 0.0:
                vnew = vold + vt * math.log(arg)
            else:
                vnew = vcrit
        else:
            vnew = vt * math.log(max(vnew / vt, 1e-12))
    return vnew


@dataclass
class _CompiledDevice:
    comp: ComponentModel
    nodes: List[int]  # Node indices: -1 means Ground ("0")
    branch_idx: int = -1       # Primary branch current variable index in MNA vector
    branch_idx2: int = -1      # Secondary branch current variable index (transformers)
    val_num: float = 0.0
    params: Dict[str, Any] = None  # type: ignore[assignment]


class _StampContext:
    __slots__ = (
        "A",
        "rhs",
        "x",
        "gmin",
        "source_scale",
        "tran_dt",
        "tran_t",
        "prev_x",
        "prev_cap_i",
        "use_trap",
    )

    def __init__(
        self,
        A: np.ndarray,
        rhs: np.ndarray,
        x: np.ndarray,
        gmin: float,
        source_scale: float,
        tran_dt: Optional[float],
        tran_t: float,
        prev_x: Optional[np.ndarray],
        prev_cap_i: Optional[Dict[str, float]],
        use_trap: bool,
    ) -> None:
        self.A = A
        self.rhs = rhs
        self.x = x
        self.gmin = gmin
        self.source_scale = source_scale
        self.tran_dt = tran_dt
        self.tran_t = tran_t
        self.prev_x = prev_x
        self.prev_cap_i = prev_cap_i
        self.use_trap = use_trap


class _CompileContext:
    __slots__ = ("unconnected_keys", "magnetic_groups")

    def __init__(
        self,
        unconnected_keys: Set[Tuple[str, str]],
        magnetic_groups: Dict[str, Tuple[List[ComponentModel], List[Tuple[int, float]]]],
    ) -> None:
        self.unconnected_keys = unconnected_keys
        self.magnetic_groups = magnetic_groups


_TRANSISTOR_DEFAULTS: Dict[str, Tuple[str, float]] = {
    "npn": ("2N2222", 1.0),
    "pnp": ("2N3906", -1.0),
    "njf": ("2N5457", 1.0),
    "pjf": ("2N5460", -1.0),
    "nmos": ("2N7000", 1.0),
    "pmos": ("BS250", -1.0),
}


class _MNACircuit:
    def __init__(self, schematic: SchematicModel, topo: ExtractedTopology) -> None:
        self.schematic = schematic
        self.topo = topo

        # Map all non-ground nets to 0..n_nodes-1
        non_gnd = sorted(n for n in topo.net_to_points.keys() if n != "0")
        self.node_names: List[str] = non_gnd
        self.node_to_idx: Dict[str, int] = {n: i for i, n in enumerate(non_gnd)}
        self.node_to_idx["0"] = -1
        self.n_nodes = len(non_gnd)

        self.devices: List[_CompiledDevice] = []
        self.coupled_groups: List[Tuple[List[Tuple[int, float]], float]] = []
        self.n_branches = 0

        ctx = _CompileContext(
            unconnected_keys={(c.id, pname) for c, pname, _ in topo.unconnected_pins},
            magnetic_groups={},
        )
        for comp in schematic.components:
            sym = SYMBOL_LIBRARY.get(comp.type)
            if not sym:
                continue
            handler = self._COMPILE_HANDLERS.get(comp.type)
            if handler is None:
                continue
            pmap = topo.component_pin_nets.get(comp.id, {})
            ordered = sorted(sym.pins, key=lambda p: p.order)
            nodes = [self.node_to_idx.get(pmap.get(p.name, "0"), -1) for p in ordered]
            handler(self, comp, sym, pmap, nodes, ctx)

        for grp_comps, grp_branches in ctx.magnetic_groups.values():
            if len(grp_branches) >= 2:
                k_grp = get_magnetic_group_coupling_k(grp_comps)
                self.coupled_groups.append((grp_branches, k_grp))

        self.size = self.n_nodes + self.n_branches

    def _alloc_branch(self) -> int:
        b = self.n_nodes + self.n_branches
        self.n_branches += 1
        return b

    def _compile_res(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        r = parse_spice_value(comp.value)
        r = max(1e-3, r if r and r > 0 else 10_000.0)
        self.devices.append(_CompiledDevice(comp, nodes, val_num=r, params={}))

    def _compile_varres(
        self, comp: ComponentModel, _sym: Any, pmap: Dict[str, str], nodes: List[int], ctx: _CompileContext
    ) -> None:
        r = parse_spice_value(comp.value)
        r = max(1e-3, r if r and r > 0 else 10_000.0)
        try:
            w_pos = float((comp.params or {}).get("wiper", 0.5))
        except (TypeError, ValueError):
            w_pos = 0.5
        w_pos = max(1e-3, min(1.0 - 1e-3, w_pos))
        w_net = pmap.get("W", "")
        use_wiper = (
            len(nodes) >= 3
            and (comp.id, "W") not in ctx.unconnected_keys
            and w_net not in ("", "NC", pmap.get("1", ""), pmap.get("2", ""))
        )
        self.devices.append(
            _CompiledDevice(comp, nodes, val_num=r, params={"wiper": w_pos, "use_wiper": use_wiper})
        )

    def _compile_cap(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        if comp.type == "crystal":
            # Small-signal static holder capacitance (5pF) so AC/DC/tran simulate cleanly
            self.devices.append(_CompiledDevice(comp, nodes, val_num=5e-12, params={}))
            return
        c = parse_spice_value(comp.value)
        default_c = 50e-12 if comp.type == "varcap" else 1e-7
        c = max(1e-15, c if c and c > 0 else default_c)
        self.devices.append(_CompiledDevice(comp, nodes, val_num=c, params={}))

    def _compile_tapped_inductor(
        self,
        comp: ComponentModel,
        pmap: Dict[str, str],
        nodes: List[int],
        lval: float,
        mag_gid: Optional[str],
        ctx: _CompileContext,
    ) -> bool:
        ordered_taps = get_tapped_ind_ordered_tap_pins(comp)
        raw_fracs = get_tapped_ind_tap_fractions(comp)
        n_ord = len(ordered_taps)
        if len(raw_fracs) >= n_ord and n_ord > 0:
            paired_fracs = list(raw_fracs[:n_ord])
        elif n_ord == 1:
            paired_fracs = [raw_fracs[0] if raw_fracs else get_tapped_ind_tap_fraction(comp)]
        else:
            paired_fracs = [max(0.1, min(0.9, float(i + 1) / float(n_ord + 1))) for i in range(n_ord)]

        n1_name, n2_name = pmap.get("1", ""), pmap.get("2", "")
        active_taps: List[Tuple[str, float]] = []
        prev_net = n1_name
        for tp, tf in zip(ordered_taps, paired_fracs):
            tname = str(tp.get("name", "TAP"))
            if tname not in pmap and tname == "TAP" and "CT" in pmap:
                tname = "CT"
            tnet = pmap.get(tname, "")
            if (comp.id, tname) not in ctx.unconnected_keys and tnet not in ("", "NC", n1_name, n2_name, prev_net):
                active_taps.append((tnet, tf))
                prev_net = tnet

        if not active_taps:
            return False

        k_self = 0.99
        raw_ck = (comp.annotations or {}).get("coupling_k")
        if raw_ck is not None:
            try:
                kv = float(raw_ck)
                if 0.0 < kv < 1.0:
                    k_self = kv
            except (TypeError, ValueError):
                pass
        active_fracs = [tf for _, tf in active_taps]
        seg_ls, k_val = split_multi_tapped_inductance(lval, active_fracs, k=k_self)
        if len(seg_ls) != len(active_taps) + 1:
            active_fracs = [max(0.1, min(0.9, float(i + 1) / float(len(active_taps) + 1))) for i in range(len(active_taps))]
            seg_ls, k_val = split_multi_tapped_inductance(lval, active_fracs, k=k_self)

        pts_f = [0.0, *active_fracs, 1.0]
        node_chain = [nodes[0], *[self.node_to_idx.get(tnet, -1) for tnet, _ in active_taps], nodes[1]]
        seg_branches: List[Tuple[int, float]] = []
        for s_i, seg_l in enumerate(seg_ls):
            b_seg = self._alloc_branch()
            dt_i = max(0.05, pts_f[s_i + 1] - pts_f[s_i])
            self.devices.append(
                _CompiledDevice(
                    comp,
                    [node_chain[s_i], node_chain[s_i + 1]],
                    branch_idx=b_seg,
                    val_num=seg_l,
                    params={"rser": max(1e-3, 0.02 * dt_i)},
                )
            )
            seg_branches.append((b_seg, seg_l))

        if mag_gid:
            grp_c, grp_b = ctx.magnetic_groups.setdefault(mag_gid, ([], []))
            grp_c.append(comp)
            grp_b.extend(seg_branches)
        else:
            self.coupled_groups.append((seg_branches, k_val))
        return True

    def _compile_inductor(
        self, comp: ComponentModel, _sym: Any, pmap: Dict[str, str], nodes: List[int], ctx: _CompileContext
    ) -> None:
        lval = parse_spice_value(comp.value)
        lval = max(1e-12, lval if lval and lval > 0 else 1e-2)
        mag_gid = get_magnetic_group_id(comp)
        if is_tapped_inductor(comp) and self._compile_tapped_inductor(comp, pmap, nodes, lval, mag_gid, ctx):
            return
        b = self._alloc_branch()
        self.devices.append(_CompiledDevice(comp, nodes[:2], branch_idx=b, val_num=lval, params={"rser": 0.01}))
        if mag_gid:
            grp_c, grp_b = ctx.magnetic_groups.setdefault(mag_gid, ([], []))
            grp_c.append(comp)
            grp_b.append((b, lval))

    def _compile_transformer(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        lp, ls, k = parse_transformer_value(comp.value)
        b1 = self._alloc_branch()
        b2 = self._alloc_branch()
        m = k * math.sqrt(lp * ls)
        self.devices.append(
            _CompiledDevice(
                comp,
                nodes,
                branch_idx=b1,
                branch_idx2=b2,
                val_num=k,
                params={"lp": lp, "ls": ls, "m": m, "rp": 0.05, "rs": 0.05},
            )
        )

    def _compile_source(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        spec = parse_source_spec(comp.value, comp.params)
        b = self._alloc_branch() if comp.type == "voltage" else -1
        self.devices.append(_CompiledDevice(comp, nodes, branch_idx=b, val_num=spec["dc"], params=spec))

    def _compile_diode(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        default_m = "1N4733A" if comp.type == "zener" else "1N4148"
        mname = (comp.model or comp.value or default_m).strip()
        resolved = resolve_vintage_model(mname)
        info = resolved[1] if resolved else None
        if not info or info["kind"] not in ("diode", "zener"):
            info = VINTAGE_MODELS[default_m]
        p = dict(info["params"])
        p["is_zener"] = (comp.type == "zener" or info["kind"] == "zener")
        self.devices.append(_CompiledDevice(comp, nodes, params=p))

    def _compile_transistor(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        default_m, pol = _TRANSISTOR_DEFAULTS[comp.type]
        mname = (comp.model or comp.value or default_m).strip()
        resolved = resolve_vintage_model(mname)
        info = resolved[1] if resolved else None
        if not info or info["kind"] != comp.type:
            info = VINTAGE_MODELS[default_m]
        p = dict(info["params"])
        p["pol"] = pol
        self.devices.append(_CompiledDevice(comp, nodes, params=p))

    def _compile_opamp(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        mname = (comp.model or comp.value or "uA741").strip()
        resolved = resolve_vintage_model(mname)
        info = resolved[1] if resolved else None
        if not info or info["kind"] not in ("opamp", "opamp2"):
            info = VINTAGE_MODELS["uA741"]
        self.devices.append(_CompiledDevice(comp, nodes, params=dict(info["params"])))

    def _compile_ic(
        self, comp: ComponentModel, _sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        mname = (comp.part_number or comp.model or comp.value or "IC").strip()
        resolved = resolve_vintage_model(mname)
        info = resolved[1] if resolved else None
        p = dict(info["params"]) if (info and isinstance(info.get("params"), dict)) else {}
        p.setdefault("Rin", 100e3)
        p.setdefault("Rout", 10e3)
        self.devices.append(_CompiledDevice(comp, nodes, params=p))

    def _compile_antenna(
        self, comp: ComponentModel, sym: Any, _pmap: Dict[str, str], nodes: List[int], _ctx: _CompileContext
    ) -> None:
        raw_val = (comp.value or sym.default_value).strip()
        spec = parse_source_spec(
            raw_val if any(k in raw_val.lower() for k in ("sin", "pulse", "ac")) else sym.default_value,
            comp.params,
        )
        if spec["ac_mag"] <= 0:
            spec["ac_mag"] = 1.0
        ann_type = (comp.annotations or {}).get("antenna_type", "")
        spec["rs"] = 300.0 if ("300" in raw_val or ann_type == "dipole") else (75.0 if "75" in raw_val else 50.0)
        self.devices.append(_CompiledDevice(comp, nodes, val_num=spec["dc"], params=spec))

    _COMPILE_HANDLERS: Dict[str, Callable[..., None]] = {
        "res": _compile_res,
        "varres": _compile_varres,
        "cap": _compile_cap,
        "polcap": _compile_cap,
        "varcap": _compile_cap,
        "crystal": _compile_cap,
        "ind": _compile_inductor,
        "ind_tapped": _compile_inductor,
        "transformer": _compile_transformer,
        "voltage": _compile_source,
        "current": _compile_source,
        "diode": _compile_diode,
        "zener": _compile_diode,
        "npn": _compile_transistor,
        "pnp": _compile_transistor,
        "njf": _compile_transistor,
        "pjf": _compile_transistor,
        "nmos": _compile_transistor,
        "pmos": _compile_transistor,
        "opamp": _compile_opamp,
        "opamp2": _compile_opamp,
        "ic": _compile_ic,
        "antenna": _compile_antenna,
    }

    @staticmethod
    def _v(x: np.ndarray, idx: int) -> float:
        return 0.0 if idx < 0 else float(x[idx])

    @staticmethod
    def _stamp_g(A: np.ndarray, n1: int, n2: int, g: Any) -> None:
        if n1 >= 0:
            A[n1, n1] += g
        if n2 >= 0:
            A[n2, n2] += g
        if n1 >= 0 and n2 >= 0:
            A[n1, n2] -= g
            A[n2, n1] -= g

    @staticmethod
    def _stamp_i(rhs: np.ndarray, n1: int, n2: int, curr_n1_to_n2: Any) -> None:
        """Stamp independent current leaving n1 and entering n2."""
        if n1 >= 0:
            rhs[n1] -= curr_n1_to_n2
        if n2 >= 0:
            rhs[n2] += curr_n1_to_n2

    def _eval_diode(self, dev: _CompiledDevice, vd: float, gmin: float) -> Tuple[float, float]:
        """Return C1-continuous (Id, g_d = dId/dVd) for a silicon/germanium or Zener diode."""
        p = dev.params
        Is = p.get("Is", 2.52e-9)
        n = p.get("N", 1.75)
        nv = n * VT
        rs = max(0.2, p.get("Rs", 0.5))
        g_max = 1.0 / rs

        # C1-continuous forward Shockley curve transitioning smoothly to linear slope 1/Rs
        v_lin_f = nv * math.log(max(1.0, (nv * g_max) / max(Is, 1e-18)))
        if vd <= v_lin_f:
            ef, def_dx = _safe_exp(vd / nv)
            i_f = Is * (ef - 1.0)
            g_f = (Is / nv) * def_dx
        else:
            i_at_lin = Is * (math.exp(min(v_lin_f / nv, MAX_EXP_ARG)) - 1.0)
            i_f = i_at_lin + g_max * (vd - v_lin_f)
            g_f = g_max

        # C1-continuous reverse Zener breakdown transitioning smoothly to linear slope 1/Rz
        i_r = 0.0
        g_r = 0.0
        bv = p.get("Bv", 100.0)
        ibv = p.get("Ibv", 1e-4)
        if bv > 0 and vd < -0.4 * bv:
            nz = 1.8 * VT
            gz_max = 1.0 / max(1.0, rs)
            arg_lin = math.log(max(1.0, (nz * gz_max) / max(ibv, 1e-18)))
            arg = -(vd + bv) / nz
            if arg <= arg_lin:
                ez, dez_dx = _safe_exp(arg)
                i_r = -ibv * ez
                g_r = (ibv / nz) * dez_dx
            else:
                i_at_lin = -ibv * math.exp(min(arg_lin, MAX_EXP_ARG))
                v_z_lin = -(bv + nz * arg_lin)
                i_r = i_at_lin + gz_max * (vd - v_z_lin)
                g_r = gz_max

        return i_f + i_r + gmin * vd, g_f + g_r + gmin

    def _eval_bjt(
        self, dev: _CompiledDevice, vbe: float, vbc: float, gmin: float
    ) -> Tuple[float, float, float, float, float, float]:
        """
        Return (Ic, Ib, dIc/dvbe, dIc/dvbc, dIb/dvbe, dIb/dvbc) in NPN-normalized polarity.
        (Caller multiplies currents by pol = +1/-1 and Jacobian columns by pol.)
        """
        p = dev.params
        Is = p.get("Is", 1.4e-14)
        bf = max(1.0, p.get("Bf", 200.0))
        br = max(0.5, p.get("Br", 4.0))
        vaf = max(5.0, p.get("Vaf", 75.0))
        nv = p.get("Nf", 1.0) * VT

        ef, def_dx = _safe_exp(vbe / nv)
        er, der_dx = _safe_exp(vbc / nv)

        i_f = Is * (ef - 1.0)
        di_f = (Is / nv) * def_dx
        i_r = Is * (er - 1.0)
        di_r = (Is / nv) * der_dx

        vce = vbe - vbc
        q_e = max(0.25, 1.0 + vce / vaf)
        dq_dvbe = (1.0 / vaf) if (1.0 + vce / vaf) > 0.25 else 0.0
        dq_dvbc = -dq_dvbe

        ic = (i_f - i_r) * q_e - i_r / br - gmin * vbc
        ib = i_f / bf + i_r / br + gmin * (vbe + vbc)

        dic_dvbe = di_f * q_e + (i_f - i_r) * dq_dvbe
        dic_dvbc = -di_r * q_e + (i_f - i_r) * dq_dvbc - di_r / br - gmin
        dib_dvbe = di_f / bf + gmin
        dib_dvbc = di_r / br + gmin
        return ic, ib, dic_dvbe, dic_dvbc, dib_dvbe, dib_dvbc

    def _eval_jfet(
        self, dev: _CompiledDevice, vgs: float, vds: float, gmin: float
    ) -> Tuple[float, float, float, float, float]:
        """Return (Id, Ig, gm=dId/dvgs, gds=dId/dvds, g_gs) in N-JFET-normalized polarity."""
        p = dev.params
        vto = p.get("Vto", -1.8)  # Negative for depletion JFET
        beta = p.get("Beta", 1e-3)
        lam = p.get("Lambda", 2e-3)
        Is = p.get("Is", 1e-14)

        # Gate-channel junction diode (conducts if forward biased)
        eg, deg = _safe_exp(vgs / VT)
        ig = Is * (eg - 1.0) + gmin * vgs
        ggs = (Is / VT) * deg + gmin

        # Channel current (handle reverse Vds symmetrically)
        rev = vds < 0
        vgs_e = vgs - vds if rev else vgs
        vds_e = -vds if rev else vds

        if vgs_e <= vto:
            id_e, gm_e, gds_e = 0.0, 0.0, gmin
        else:
            vov = vgs_e - vto
            if vds_e < vov:
                # Linear (triode) region
                id_e = beta * (2.0 * vov * vds_e - vds_e * vds_e) * (1.0 + lam * vds_e)
                gm_e = 2.0 * beta * vds_e * (1.0 + lam * vds_e)
                gds_e = beta * (2.0 * vov - 2.0 * vds_e) * (1.0 + lam * vds_e) + beta * (2.0 * vov * vds_e - vds_e * vds_e) * lam + gmin
            else:
                # Saturation region
                id_e = beta * vov * vov * (1.0 + lam * vds_e)
                gm_e = 2.0 * beta * vov * (1.0 + lam * vds_e)
                gds_e = beta * vov * vov * lam + gmin

        if rev:
            # vgs_e = vgs - vds, vds_e = -vds, id = -id_e
            id_val = -id_e
            gm = -gm_e
            gds = gm_e + gds_e
        else:
            id_val, gm, gds = id_e, gm_e, gds_e
        return id_val, ig, gm, gds, ggs

    def _eval_mosfet(
        self, dev: _CompiledDevice, vgs: float, vds: float, gmin: float
    ) -> Tuple[float, float, float]:
        """Return (Id, gm=dId/dvgs, gds=dId/dvds) in N-MOSFET-normalized polarity."""
        p = dev.params
        vth = abs(p.get("Vto", 2.0))
        kp = p.get("Kp", 0.1)
        lam = p.get("Lambda", 0.01)

        rev = vds < 0
        vgs_e = vgs - vds if rev else vgs
        vds_e = -vds if rev else vds

        if vgs_e <= vth:
            id_e, gm_e, gds_e = 0.0, 0.0, gmin
        else:
            vov = vgs_e - vth
            if vds_e < vov:
                id_e = kp * (vov * vds_e - 0.5 * vds_e * vds_e) * (1.0 + lam * vds_e)
                gm_e = kp * vds_e * (1.0 + lam * vds_e)
                gds_e = kp * (vov - vds_e) * (1.0 + lam * vds_e) + kp * (vov * vds_e - 0.5 * vds_e * vds_e) * lam + gmin
            else:
                id_e = 0.5 * kp * vov * vov * (1.0 + lam * vds_e)
                gm_e = kp * vov * (1.0 + lam * vds_e)
                gds_e = 0.5 * kp * vov * vov * lam + gmin

        if rev:
            return -id_e, -gm_e, gm_e + gds_e
        return id_e, gm_e, gds_e

    def _eval_opamp(
        self, dev: _CompiledDevice, x: np.ndarray
    ) -> Tuple[float, float, float]:
        """Return (v_target, dVtarget/dVd, g_out) with smooth tanh rail saturation."""
        p = dev.params
        aol = p.get("Aol", 200_000.0)
        rout = max(1.0, p.get("Rout", 75.0))
        vp_idx, vn_idx = dev.nodes[0], dev.nodes[1]
        vd = self._v(x, vp_idx) - self._v(x, vn_idx)

        if dev.comp.type == "opamp2" and len(dev.nodes) >= 5:
            vpos_rail = self._v(x, dev.nodes[2])
            vneg_rail = self._v(x, dev.nodes[3])
            if vpos_rail - vneg_rail > 2.0:
                vsat_p = vpos_rail - 1.2
                vsat_n = vneg_rail + 1.2
            else:
                vsat_p = p.get("Vsat_pos", 13.5)
                vsat_n = p.get("Vsat_neg", -13.5)
        else:
            vsat_p = p.get("Vsat_pos", 13.5)
            vsat_n = p.get("Vsat_neg", -13.5)

        vmid = 0.5 * (vsat_p + vsat_n)
        vswing = max(0.5, 0.5 * (vsat_p - vsat_n))
        u = max(-25.0, min(25.0, (aol * vd) / vswing))
        th = math.tanh(u)
        sech2 = 1.0 - th * th
        v_target = vmid + vswing * th
        dv_dvd = aol * sech2
        return v_target, dv_dvd, 1.0 / rout

    def _stamp_mna_res(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nodes = dev.nodes
        if dev.comp.type == "varres" and dev.params.get("use_wiper") and len(nodes) >= 3:
            w_pos = dev.params["wiper"]
            r_a = max(1e-3, dev.val_num * (1.0 - w_pos))
            r_b = max(1e-3, dev.val_num * w_pos)
            self._stamp_g(ctx.A, nodes[0], nodes[2], 1.0 / r_a)
            self._stamp_g(ctx.A, nodes[2], nodes[1], 1.0 / r_b)
        else:
            self._stamp_g(ctx.A, nodes[0], nodes[1], 1.0 / dev.val_num)

    def _stamp_mna_cap(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nodes = dev.nodes
        if ctx.tran_dt is not None and ctx.prev_x is not None:
            c = dev.val_num
            v_prev = self._v(ctx.prev_x, nodes[0]) - self._v(ctx.prev_x, nodes[1])
            if ctx.use_trap and ctx.prev_cap_i is not None:
                geq = 2.0 * c / ctx.tran_dt
                iprev = ctx.prev_cap_i.get(dev.comp.id, 0.0)
                ieq = -geq * v_prev - iprev
            else:
                geq = c / ctx.tran_dt
                ieq = -geq * v_prev
            self._stamp_g(ctx.A, nodes[0], nodes[1], geq)
            self._stamp_i(ctx.rhs, nodes[0], nodes[1], ieq)
        else:
            # Open in DC (Gmin keeps floating nodes well-conditioned)
            self._stamp_g(ctx.A, nodes[0], nodes[1], ctx.gmin)

    def _stamp_mna_inductor(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        if dev.params.get("is_tapped"):
            self._stamp_mna_transformer(dev, ctx)
            return
        n1, n2 = dev.nodes[0], dev.nodes[1]
        b = dev.branch_idx
        rser = dev.params["rser"]
        if n1 >= 0:
            ctx.A[n1, b] += 1.0
            ctx.A[b, n1] += 1.0
        if n2 >= 0:
            ctx.A[n2, b] -= 1.0
            ctx.A[b, n2] -= 1.0
        if ctx.tran_dt is not None and ctx.prev_x is not None:
            req = rser + dev.val_num / ctx.tran_dt
            ctx.A[b, b] -= req
            ctx.rhs[b] -= (dev.val_num / ctx.tran_dt) * float(ctx.prev_x[b])
        else:
            ctx.A[b, b] -= rser

    def _stamp_mna_transformer(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        p1, p2, s1, s2 = dev.nodes[0], dev.nodes[1], dev.nodes[2], dev.nodes[3]
        b1, b2 = dev.branch_idx, dev.branch_idx2
        rp, rs = dev.params["rp"], dev.params["rs"]
        lp, ls, m = dev.params["lp"], dev.params["ls"], dev.params["m"]
        for na, nb, bi in ((p1, p2, b1), (s1, s2, b2)):
            if na >= 0:
                ctx.A[na, bi] += 1.0
                ctx.A[bi, na] += 1.0
            if nb >= 0:
                ctx.A[nb, bi] -= 1.0
                ctx.A[bi, nb] -= 1.0
        if ctx.tran_dt is not None and ctx.prev_x is not None:
            ctx.A[b1, b1] -= rp + lp / ctx.tran_dt
            ctx.A[b1, b2] -= m / ctx.tran_dt
            ctx.A[b2, b1] -= m / ctx.tran_dt
            ctx.A[b2, b2] -= rs + ls / ctx.tran_dt
            ip_p = float(ctx.prev_x[b1])
            is_p = float(ctx.prev_x[b2])
            ctx.rhs[b1] -= (lp / ctx.tran_dt) * ip_p + (m / ctx.tran_dt) * is_p
            ctx.rhs[b2] -= (m / ctx.tran_dt) * ip_p + (ls / ctx.tran_dt) * is_p
        else:
            ctx.A[b1, b1] -= rp
            ctx.A[b2, b2] -= rs

    def _stamp_mna_source(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nodes = dev.nodes
        val = eval_source_at_time(dev.params, ctx.tran_t) if ctx.tran_dt is not None else dev.params["dc"]
        if dev.comp.type == "voltage":
            n1, n2 = nodes[0], nodes[1]
            b = dev.branch_idx
            if n1 >= 0:
                ctx.A[n1, b] += 1.0
                ctx.A[b, n1] += 1.0
            if n2 >= 0:
                ctx.A[n2, b] -= 1.0
                ctx.A[b, n2] -= 1.0
            ctx.rhs[b] += val * ctx.source_scale
        else:
            self._stamp_i(ctx.rhs, nodes[0], nodes[1], val * ctx.source_scale)

    def _stamp_mna_diode(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        na, nk = dev.nodes[0], dev.nodes[1]
        vd = self._v(ctx.x, na) - self._v(ctx.x, nk)
        id_val, gd = self._eval_diode(dev, vd, ctx.gmin)
        ieq = id_val - gd * vd
        self._stamp_g(ctx.A, na, nk, gd)
        self._stamp_i(ctx.rhs, na, nk, ieq)

    def _stamp_mna_bjt(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nc, nb, ne = dev.nodes[0], dev.nodes[1], dev.nodes[2]
        pol = dev.params["pol"]
        vbe = pol * (self._v(ctx.x, nb) - self._v(ctx.x, ne))
        vbc = pol * (self._v(ctx.x, nb) - self._v(ctx.x, nc))
        ic, ib, dic_dbe, dic_dbc, dib_dbe, dib_dbc = self._eval_bjt(dev, vbe, vbc, ctx.gmin)

        # Linearized terminal currents entering C, B, E (since pol^2 = 1):
        ic_eq = pol * (ic - dic_dbe * vbe - dic_dbc * vbc)
        ib_eq = pol * (ib - dib_dbe * vbe - dib_dbc * vbc)
        ie_eq = -(ic_eq + ib_eq)
        A, rhs = ctx.A, ctx.rhs

        if nc >= 0:
            if nb >= 0:
                A[nc, nb] += dic_dbe + dic_dbc
            if ne >= 0:
                A[nc, ne] -= dic_dbe
            A[nc, nc] -= dic_dbc
            rhs[nc] -= ic_eq
        if nb >= 0:
            A[nb, nb] += dib_dbe + dib_dbc
            if ne >= 0:
                A[nb, ne] -= dib_dbe
            if nc >= 0:
                A[nb, nc] -= dib_dbc
            rhs[nb] -= ib_eq
        if ne >= 0:
            if nb >= 0:
                A[ne, nb] -= (dic_dbe + dic_dbc + dib_dbe + dib_dbc)
            A[ne, ne] += (dic_dbe + dib_dbe)
            if nc >= 0:
                A[ne, nc] += (dic_dbc + dib_dbc)
            rhs[ne] -= ie_eq

    def _stamp_fet_channel(
        self, ctx: _StampContext, nd: int, ng: int, ns: int, gm: float, gds: float, id_eq: float
    ) -> None:
        self._stamp_g(ctx.A, nd, ns, gds)
        if nd >= 0:
            if ng >= 0:
                ctx.A[nd, ng] += gm
            if ns >= 0:
                ctx.A[nd, ns] -= gm
            ctx.rhs[nd] -= id_eq
        if ns >= 0:
            if ng >= 0:
                ctx.A[ns, ng] -= gm
            ctx.A[ns, ns] += gm
            ctx.rhs[ns] += id_eq

    def _stamp_mna_jfet(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nd, ng, ns = dev.nodes[0], dev.nodes[1], dev.nodes[2]
        pol = dev.params["pol"]
        vgs = pol * (self._v(ctx.x, ng) - self._v(ctx.x, ns))
        vds = pol * (self._v(ctx.x, nd) - self._v(ctx.x, ns))
        id_val, ig, gm, gds, ggs = self._eval_jfet(dev, vgs, vds, ctx.gmin)

        ig_eq = pol * (ig - ggs * vgs)
        self._stamp_g(ctx.A, ng, ns, ggs)
        self._stamp_i(ctx.rhs, ng, ns, ig_eq)

        id_eq = pol * (id_val - gm * vgs - gds * vds)
        self._stamp_fet_channel(ctx, nd, ng, ns, gm, gds, id_eq)

    def _stamp_mna_mosfet(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nd, ng, ns = dev.nodes[0], dev.nodes[1], dev.nodes[2]
        pol = dev.params["pol"]
        vgs = pol * (self._v(ctx.x, ng) - self._v(ctx.x, ns))
        vds = pol * (self._v(ctx.x, nd) - self._v(ctx.x, ns))
        id_val, gm, gds = self._eval_mosfet(dev, vgs, vds, ctx.gmin)
        id_eq = pol * (id_val - gm * vgs - gds * vds)
        self._stamp_fet_channel(ctx, nd, ng, ns, gm, gds, id_eq)

    def _stamp_mna_opamp(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        nodes = dev.nodes
        vp, vn = nodes[0], nodes[1]
        vout = nodes[4] if (dev.comp.type == "opamp2" and len(nodes) >= 5) else nodes[2]
        rin = max(1e3, dev.params.get("Rin", 2e6))
        self._stamp_g(ctx.A, vp, vn, 1.0 / rin)
        # Tiny input bias resistor to ground so purely floating inputs stay conditioned
        self._stamp_g(ctx.A, vp, -1, 1e-9)
        self._stamp_g(ctx.A, vn, -1, 1e-9)

        v_target, dv_dvd, gout = self._eval_opamp(dev, ctx.x)
        vd = self._v(ctx.x, vp) - self._v(ctx.x, vn)
        gm_out = gout * dv_dvd
        v_eq = v_target - dv_dvd * vd
        if vout >= 0:
            ctx.A[vout, vout] += gout
            if vp >= 0:
                ctx.A[vout, vp] -= gm_out
            if vn >= 0:
                ctx.A[vout, vn] += gm_out
            ctx.rhs[vout] += gout * v_eq

    def _stamp_mna_ic(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        rin = max(1e3, float(dev.params.get("Rin", 100e3)))
        rout = max(100.0, float(dev.params.get("Rout", 10e3)))
        g_in, g_out = 1.0 / rin, 1.0 / rout
        for p_idx, n in enumerate(dev.nodes):
            if n >= 0:
                self._stamp_g(ctx.A, n, -1, g_in if p_idx < 2 else g_out)

    def _stamp_mna_antenna(self, dev: _CompiledDevice, ctx: _StampContext) -> None:
        n0 = dev.nodes[0]
        rs = max(1.0, float(dev.params.get("rs", 50.0)))
        self._stamp_g(ctx.A, n0, -1, 1.0 / rs)
        val = eval_source_at_time(dev.params, ctx.tran_t) if ctx.tran_dt is not None else dev.params["dc"]
        self._stamp_i(ctx.rhs, -1, n0, (val * ctx.source_scale) / rs)

    def _stamp_mna_coupled_groups(self, ctx: _StampContext) -> None:
        if ctx.tran_dt is None or ctx.prev_x is None:
            return
        for branches, k_val in self.coupled_groups:
            n_b = len(branches)
            for i in range(n_b):
                bi, li = branches[i]
                for j in range(i + 1, n_b):
                    bj, lj = branches[j]
                    m_ij = k_val * math.sqrt(li * lj)
                    ctx.A[bi, bj] -= m_ij / ctx.tran_dt
                    ctx.A[bj, bi] -= m_ij / ctx.tran_dt
                    ctx.rhs[bi] -= (m_ij / ctx.tran_dt) * float(ctx.prev_x[bj])
                    ctx.rhs[bj] -= (m_ij / ctx.tran_dt) * float(ctx.prev_x[bi])

    _MNA_STAMPERS: Dict[str, Callable[..., None]] = {
        "res": _stamp_mna_res,
        "varres": _stamp_mna_res,
        "cap": _stamp_mna_cap,
        "polcap": _stamp_mna_cap,
        "varcap": _stamp_mna_cap,
        "crystal": _stamp_mna_cap,
        "ind": _stamp_mna_inductor,
        "ind_tapped": _stamp_mna_inductor,
        "transformer": _stamp_mna_transformer,
        "voltage": _stamp_mna_source,
        "current": _stamp_mna_source,
        "diode": _stamp_mna_diode,
        "zener": _stamp_mna_diode,
        "npn": _stamp_mna_bjt,
        "pnp": _stamp_mna_bjt,
        "njf": _stamp_mna_jfet,
        "pjf": _stamp_mna_jfet,
        "nmos": _stamp_mna_mosfet,
        "pmos": _stamp_mna_mosfet,
        "opamp": _stamp_mna_opamp,
        "opamp2": _stamp_mna_opamp,
        "ic": _stamp_mna_ic,
        "antenna": _stamp_mna_antenna,
    }

    def _assemble_nonlinear_mna(
        self,
        x: np.ndarray,
        gmin: float,
        source_scale: float = 1.0,
        tran_dt: Optional[float] = None,
        tran_t: float = 0.0,
        prev_x: Optional[np.ndarray] = None,
        prev_cap_i: Optional[Dict[str, float]] = None,
        use_trap: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble linearized MNA matrix A and RHS vector b at operating point x."""
        A = np.zeros((self.size, self.size), dtype=np.float64)
        rhs = np.zeros(self.size, dtype=np.float64)

        # Tiny Gmin to ground on every node prevents singular matrices on floating nodes
        for i in range(self.n_nodes):
            A[i, i] += gmin

        ctx = _StampContext(A, rhs, x, gmin, source_scale, tran_dt, tran_t, prev_x, prev_cap_i, use_trap)
        for dev in self.devices:
            stamper = self._MNA_STAMPERS.get(dev.comp.type)
            if stamper is not None:
                stamper(self, dev, ctx)

        # Stamp N-winding mutual coupling (multi-tap coils & coupled magnetic groups) in transient
        self._stamp_mna_coupled_groups(ctx)
        return A, rhs

    def _newton_solve(
        self,
        x_init: np.ndarray,
        gmin: float = GMIN_DEFAULT,
        source_scale: float = 1.0,
        max_iter: int = 80,
        tran_dt: Optional[float] = None,
        tran_t: float = 0.0,
        prev_x: Optional[np.ndarray] = None,
        prev_cap_i: Optional[Dict[str, float]] = None,
        use_trap: bool = False,
    ) -> Tuple[np.ndarray, bool, int]:
        x = x_init.copy()
        for it in range(1, max_iter + 1):
            A, rhs = self._assemble_nonlinear_mna(
                x,
                gmin=gmin,
                source_scale=source_scale,
                tran_dt=tran_dt,
                tran_t=tran_t,
                prev_x=prev_x,
                prev_cap_i=prev_cap_i,
                use_trap=use_trap,
            )
            try:
                x_new = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                # Regularize tiny diagonal perturbation
                A_reg = A + np.eye(self.size) * 1e-9
                try:
                    x_new = np.linalg.solve(A_reg, rhs)
                except np.linalg.LinAlgError:
                    return x, False, it

            if not np.all(np.isfinite(x_new)):
                return x, False, it

            # Apply voltage step damping on nonlinear junctions to prevent oscillation
            diff = x_new - x
            max_dv = float(np.max(np.abs(diff[: self.n_nodes]))) if self.n_nodes > 0 else 0.0
            max_di = float(np.max(np.abs(diff[self.n_nodes :]))) if self.n_branches > 0 else 0.0

            # Damping factor when large node jump occurs with active semiconductors
            if max_dv > 0.6 and any(
                d.comp.type in ("diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "opamp2")
                for d in self.devices
            ):
                alpha = min(1.0, 0.6 / max_dv)
                x = x + alpha * diff
            else:
                x = x_new

            if max_dv < 1e-6 and max_di < 1e-8:
                return x, True, it

        return x, False, max_iter

    def solve_dc(self) -> Tuple[np.ndarray, bool, int]:
        """Solve DC operating point with direct Newton + Source/Gmin stepping fallback."""
        if self.size == 0:
            return np.zeros(0), True, 0

        x0 = np.zeros(self.size, dtype=np.float64)
        x, ok, iters = self._newton_solve(x0, gmin=GMIN_DEFAULT, source_scale=1.0, max_iter=80)
        if ok:
            return x, True, iters

        # Fallback: Source stepping + Gmin relaxation (SPICE standard)
        x = np.zeros(self.size, dtype=np.float64)
        total_iters = iters
        for scale, gm in (
            (0.05, 1e-5),
            (0.2, 1e-6),
            (0.5, 1e-7),
            (0.8, 1e-8),
            (1.0, 1e-9),
            (1.0, GMIN_DEFAULT),
        ):
            x_try, ok_step, it_step = self._newton_solve(x, gmin=gm, source_scale=scale, max_iter=60)
            total_iters += it_step
            if ok_step:
                x = x_try
        # Final polish
        x_fin, ok_fin, it_fin = self._newton_solve(x, gmin=GMIN_DEFAULT, source_scale=1.0, max_iter=60)
        return x_fin, ok_fin, total_iters + it_fin

    def _select_ac_sources(self, input_source_ref: Optional[str]) -> Tuple[Set[str], Optional[str]]:
        """Pick AC stimulus source (explicit ref > AC mag > SINE/PULSE > VIN/VSIG > first V/antenna)."""
        ac_devs: List[_CompiledDevice] = []
        for dev in self.devices:
            if dev.comp.type in ("voltage", "current", "antenna"):
                if input_source_ref and (dev.comp.refdes or "").upper() == input_source_ref.upper():
                    ac_devs = [dev]
                    break
                if dev.params.get("ac_mag", 0.0) > 0:
                    ac_devs.append(dev)
        if not ac_devs:
            for dev in self.devices:
                if dev.comp.type in ("voltage", "antenna") and dev.params.get("wave") in ("sine", "pulse"):
                    ac_devs = [dev]
                    break
        if not ac_devs:
            for dev in self.devices:
                if dev.comp.type == "voltage" and (dev.comp.refdes or "").upper() in ("VIN", "VSIG", "V2", "VAC"):
                    ac_devs = [dev]
                    break
        if not ac_devs:
            for dev in self.devices:
                if dev.comp.type in ("voltage", "antenna"):
                    ac_devs = [dev]
                    break
        source_used = (ac_devs[0].comp.refdes or ac_devs[0].comp.id) if ac_devs else None
        return {d.comp.id for d in ac_devs}, source_used

    def _build_ac_dc_base(self, dc_x: np.ndarray) -> np.ndarray:
        """Build base real Jacobian from DC operating point, stripping freq-dependent terms."""
        A_dc_base, _ = self._assemble_nonlinear_mna(dc_x, gmin=GMIN_DEFAULT, source_scale=1.0)
        for dev in self.devices:
            ct = dev.comp.type
            if ct in ("ind", "ind_tapped") and not dev.params.get("is_tapped"):
                A_dc_base[dev.branch_idx, dev.branch_idx] = -dev.params["rser"]
            elif ct == "transformer" or (ct in ("ind", "ind_tapped") and dev.params.get("is_tapped")):
                A_dc_base[dev.branch_idx, dev.branch_idx] = -dev.params["rp"]
                A_dc_base[dev.branch_idx2, dev.branch_idx2] = -dev.params["rs"]
            elif ct in ("opamp", "opamp2"):
                vout = dev.nodes[4] if (ct == "opamp2" and len(dev.nodes) >= 5) else dev.nodes[2]
                vp, vn = dev.nodes[0], dev.nodes[1]
                _, dv_dvd, gout = self._eval_opamp(dev, dc_x)
                gm_out = gout * dv_dvd
                if vout >= 0:
                    if vp >= 0:
                        A_dc_base[vout, vp] += gm_out
                    if vn >= 0:
                        A_dc_base[vout, vn] -= gm_out
        return A_dc_base

    def _stamp_ac_cap(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, _dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        self._stamp_g(Ac, dev.nodes[0], dev.nodes[1], jw * dev.val_num)

    def _stamp_ac_inductor(
        self, dev: _CompiledDevice, Ac: np.ndarray, rhsc: np.ndarray, jw: complex, dc_x: np.ndarray, ac_ids: Set[str]
    ) -> None:
        if dev.params.get("is_tapped"):
            self._stamp_ac_transformer(dev, Ac, rhsc, jw, dc_x, ac_ids)
            return
        Ac[dev.branch_idx, dev.branch_idx] -= jw * dev.val_num

    def _stamp_ac_transformer(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, _dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        b1, b2 = dev.branch_idx, dev.branch_idx2
        Ac[b1, b1] -= jw * dev.params["lp"]
        Ac[b2, b2] -= jw * dev.params["ls"]
        Ac[b1, b2] -= jw * dev.params["m"]
        Ac[b2, b1] -= jw * dev.params["m"]

    def _stamp_ac_diode(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, _dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        self._stamp_g(Ac, dev.nodes[0], dev.nodes[1], jw * dev.params.get("Cjo", 4e-12))

    def _stamp_ac_bjt(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, _dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        nc, nb, ne = dev.nodes[0], dev.nodes[1], dev.nodes[2]
        self._stamp_g(Ac, nb, ne, jw * dev.params.get("Cje", 10e-12))
        self._stamp_g(Ac, nb, nc, jw * dev.params.get("Cjc", 5e-12))

    def _stamp_ac_fet(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, _dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        nd, ng, ns = dev.nodes[0], dev.nodes[1], dev.nodes[2]
        self._stamp_g(Ac, ng, ns, jw * dev.params.get("Cgs", 4e-12))
        self._stamp_g(Ac, ng, nd, jw * dev.params.get("Cgd", 2e-12))

    def _stamp_ac_opamp(
        self, dev: _CompiledDevice, Ac: np.ndarray, _rhsc: np.ndarray, jw: complex, dc_x: np.ndarray, _ac_ids: Set[str]
    ) -> None:
        nodes = dev.nodes
        vp, vn = nodes[0], nodes[1]
        vout = nodes[4] if (dev.comp.type == "opamp2" and len(nodes) >= 5) else nodes[2]
        _, dv_dvd, gout = self._eval_opamp(dev, dc_x)
        aol_nom = max(100.0, dev.params.get("Aol", 200_000.0))
        gbw = max(1e4, dev.params.get("Gbw", 1e6))
        wp = 2.0 * math.pi * (gbw / aol_nom)
        gm_jw = gout * (dv_dvd / (1.0 + jw / wp))
        if vout >= 0:
            if vp >= 0:
                Ac[vout, vp] -= gm_jw
            if vn >= 0:
                Ac[vout, vn] += gm_jw

    def _stamp_ac_source(
        self, dev: _CompiledDevice, _Ac: np.ndarray, rhsc: np.ndarray, _jw: complex, _dc_x: np.ndarray, ac_ids: Set[str]
    ) -> None:
        if dev.comp.id not in ac_ids:
            return
        ct = dev.comp.type
        ph = math.radians(dev.params.get("ac_phase", 0.0))
        phasor = complex(math.cos(ph), math.sin(ph))
        if ct == "voltage":
            mag = dev.params.get("ac_mag", 0.0)
            if mag <= 0:
                mag = 1.0
            rhsc[dev.branch_idx] += mag * phasor
        elif ct == "current":
            mag = dev.params.get("ac_mag", 0.0) or 1.0
            self._stamp_i(rhsc, dev.nodes[0], dev.nodes[1], mag * phasor)
        else:
            mag = dev.params.get("ac_mag", 0.0) or 1.0
            rs = max(1.0, float(dev.params.get("rs", 50.0)))
            self._stamp_i(rhsc, -1, dev.nodes[0], (mag / rs) * phasor)

    def _stamp_ac_coupled_groups(self, Ac: np.ndarray, jw: complex) -> None:
        for branches, k_val in self.coupled_groups:
            n_b = len(branches)
            for i in range(n_b):
                bi, li = branches[i]
                for j in range(i + 1, n_b):
                    bj, lj = branches[j]
                    m_ij = k_val * math.sqrt(li * lj)
                    Ac[bi, bj] -= jw * m_ij
                    Ac[bj, bi] -= jw * m_ij

    def _compute_ac_metrics(
        self, freq_list: List[float], mag_db: Dict[str, List[float]]
    ) -> Dict[str, Dict[str, Any]]:
        metrics: Dict[str, Dict[str, Any]] = {}
        for name in self.node_names:
            mags = mag_db[name]
            if not mags:
                continue
            peak_db = max(mags)
            peak_idx = mags.index(peak_db)
            thresh = peak_db - 3.0
            f_low = next((freq_list[idx] for idx in range(peak_idx, -1, -1) if mags[idx] < thresh), None)
            f_high = next((freq_list[idx] for idx in range(peak_idx, len(mags)) if mags[idx] < thresh), None)
            metrics[name] = {
                "peak_db": round(peak_db, 2),
                "peak_freq_hz": freq_list[peak_idx],
                "f_low_3db_hz": f_low,
                "f_high_3db_hz": f_high,
            }
        return metrics

    _AC_STAMPERS: Dict[str, Callable[..., None]] = {
        "cap": _stamp_ac_cap,
        "polcap": _stamp_ac_cap,
        "varcap": _stamp_ac_cap,
        "crystal": _stamp_ac_cap,
        "ind": _stamp_ac_inductor,
        "ind_tapped": _stamp_ac_inductor,
        "transformer": _stamp_ac_transformer,
        "diode": _stamp_ac_diode,
        "zener": _stamp_ac_diode,
        "npn": _stamp_ac_bjt,
        "pnp": _stamp_ac_bjt,
        "njf": _stamp_ac_fet,
        "pjf": _stamp_ac_fet,
        "nmos": _stamp_ac_fet,
        "pmos": _stamp_ac_fet,
        "opamp": _stamp_ac_opamp,
        "opamp2": _stamp_ac_opamp,
        "voltage": _stamp_ac_source,
        "current": _stamp_ac_source,
        "antenna": _stamp_ac_source,
    }

    def solve_ac(
        self,
        dc_x: np.ndarray,
        f_start: float,
        f_stop: float,
        pts_per_dec: int,
        input_source_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Linearize circuit at DC operating point and compute complex AC frequency response."""
        f_start = max(0.1, float(f_start))
        f_stop = max(f_start * 10.0, float(f_stop))
        decades = math.log10(f_stop / f_start)
        n_pts = max(12, min(400, int(round(decades * max(5, pts_per_dec))) + 1))
        freqs = np.logspace(math.log10(f_start), math.log10(f_stop), n_pts)

        active_ac_ids, source_used = self._select_ac_sources(input_source_ref)
        A_dc_base = self._build_ac_dc_base(dc_x)

        mag_db: Dict[str, List[float]] = {n: [] for n in self.node_names}
        phase_deg: Dict[str, List[float]] = {n: [] for n in self.node_names}

        for f in freqs:
            jw = 1j * (2.0 * math.pi * float(f))
            Ac = A_dc_base.astype(np.complex128).copy()
            rhsc = np.zeros(self.size, dtype=np.complex128)

            for dev in self.devices:
                stamper = self._AC_STAMPERS.get(dev.comp.type)
                if stamper is not None:
                    stamper(self, dev, Ac, rhsc, jw, dc_x, active_ac_ids)

            self._stamp_ac_coupled_groups(Ac, jw)

            try:
                xc = np.linalg.solve(Ac, rhsc)
            except np.linalg.LinAlgError:
                xc = np.zeros(self.size, dtype=np.complex128)

            for i, name in enumerate(self.node_names):
                val = xc[i]
                mag = max(1e-12, abs(val))
                mag_db[name].append(round(20.0 * math.log10(mag), 3))
                phase_deg[name].append(round(math.degrees(math.atan2(val.imag, val.real)), 2))

        freq_list = [round(float(f), 3) for f in freqs]
        return {
            "source": source_used,
            "frequencies_hz": freq_list,
            "magnitude_db": mag_db,
            "phase_deg": phase_deg,
            "metrics": self._compute_ac_metrics(freq_list, mag_db),
        }

    def solve_transient(
        self,
        dc_x: np.ndarray,
        stop_ms: float,
        n_steps: int,
    ) -> Dict[str, Any]:
        """Run implicit time-domain transient simulation starting from DC operating point."""
        stop_s = max(1e-6, min(10.0, float(stop_ms) * 1e-3))
        steps = max(40, min(1000, int(n_steps)))
        dt = stop_s / steps

        times_ms: List[float] = [0.0]
        waveforms: Dict[str, List[float]] = {n: [round(float(dc_x[i]), 5)] for i, n in enumerate(self.node_names)}

        x_prev = dc_x.copy()
        prev_cap_i: Dict[str, float] = {
            d.comp.id: 0.0 for d in self.devices if d.comp.type in ("cap", "polcap", "varcap", "crystal")
        }

        converged_steps = 0
        for step in range(1, steps + 1):
            t = step * dt
            # Use Backward Euler on first 2 steps for numerical damping, Trapezoidal thereafter
            use_trap = (step > 2)
            x_next, ok, _ = self._newton_solve(
                x_prev,
                gmin=GMIN_DEFAULT,
                source_scale=1.0,
                max_iter=35,
                tran_dt=dt,
                tran_t=t,
                prev_x=x_prev,
                prev_cap_i=prev_cap_i,
                use_trap=use_trap,
            )
            if not ok:
                # Retry with Backward Euler (A-stable & L-stable)
                x_next, ok, _ = self._newton_solve(
                    x_prev,
                    gmin=1e-9,
                    source_scale=1.0,
                    max_iter=45,
                    tran_dt=dt,
                    tran_t=t,
                    prev_x=x_prev,
                    prev_cap_i=prev_cap_i,
                    use_trap=False,
                )
            if ok:
                converged_steps += 1
            else:
                x_next = x_prev.copy()

            # Update capacitor companion currents for next Trapezoidal step
            for d in self.devices:
                if d.comp.type in ("cap", "polcap", "varcap", "crystal"):
                    v_new = self._v(x_next, d.nodes[0]) - self._v(x_next, d.nodes[1])
                    v_old = self._v(x_prev, d.nodes[0]) - self._v(x_prev, d.nodes[1])
                    if use_trap:
                        prev_cap_i[d.comp.id] = (2.0 * d.val_num / dt) * (v_new - v_old) - prev_cap_i[d.comp.id]
                    else:
                        prev_cap_i[d.comp.id] = (d.val_num / dt) * (v_new - v_old)

            x_prev = x_next
            times_ms.append(round(t * 1e3, 5))
            for i, name in enumerate(self.node_names):
                waveforms[name].append(round(float(x_next[i]), 5))

        # Compute per-node waveform statistics (Vmin, Vmax, Vpp, Vdc, Vrms_ac)
        stats: Dict[str, Dict[str, float]] = {}
        for name, samples in waveforms.items():
            arr = np.array(samples, dtype=np.float64)
            v_mean = float(np.mean(arr))
            v_min = float(np.min(arr))
            v_max = float(np.max(arr))
            v_rms_ac = float(np.sqrt(np.mean((arr - v_mean) ** 2)))
            stats[name] = {
                "v_dc": round(v_mean, 4),
                "v_min": round(v_min, 4),
                "v_max": round(v_max, 4),
                "v_pp": round(v_max - v_min, 4),
                "v_rms_ac": round(v_rms_ac, 4),
            }

        return {
            "times_ms": times_ms,
            "waveforms": waveforms,
            "stats": stats,
            "converged_ratio": round(converged_steps / float(steps), 3),
        }

    def _summarize_res(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        nodes = dev.nodes
        v = self._v(dc_x, nodes[0]) - self._v(dc_x, nodes[1])
        curr = v / dev.val_num
        return {
            "refdes": disp_ref,
            "type": "Resistor",
            "value": dev.comp.value,
            "v_drop": round(v, 4),
            "current_ma": round(curr * 1e3, 4),
            "power_mw": round(abs(v * curr) * 1e3, 3),
            "status": "Overload (>250mW)" if abs(v * curr) > 0.25 else "Normal",
        }

    def _summarize_varres(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        nodes = dev.nodes
        w_pos = dev.params.get("wiper", 0.5)
        v12 = self._v(dc_x, nodes[0]) - self._v(dc_x, nodes[1])
        if dev.params.get("use_wiper") and len(nodes) >= 3:
            v1w = self._v(dc_x, nodes[0]) - self._v(dc_x, nodes[2])
            vw2 = self._v(dc_x, nodes[2]) - self._v(dc_x, nodes[1])
            ra = max(1e-3, dev.val_num * (1.0 - w_pos))
            rb = max(1e-3, dev.val_num * w_pos)
            ia, ib = v1w / ra, vw2 / rb
            pwr = abs(v1w * ia) + abs(vw2 * ib)
            curr = ia
        else:
            curr = v12 / dev.val_num
            pwr = abs(v12 * curr)
        return {
            "refdes": disp_ref,
            "type": "Variable Resistor",
            "value": dev.comp.value,
            "v_drop": round(v12, 4),
            "current_ma": round(curr * 1e3, 4),
            "power_mw": round(pwr * 1e3, 3),
            "status": "Overload (>250mW)" if pwr > 0.25 else f"Wiper {int(round(w_pos * 100))}%",
        }

    def _summarize_cap(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        ct = dev.comp.type
        v = self._v(dc_x, dev.nodes[0]) - self._v(dc_x, dev.nodes[1])
        cap_labels = {
            "crystal": "Crystal / Filter",
            "polcap": "Electrolytic Cap",
            "varcap": "Variable Cap",
            "cap": "Capacitor",
        }
        return {
            "refdes": disp_ref,
            "type": cap_labels[ct],
            "value": dev.comp.value,
            "v_drop": round(v, 4),
            "current_ma": 0.0,
            "power_mw": 0.0,
            "status": "REVERSE BIAS!" if (ct == "polcap" and v < -0.5) else "Charged (DC Open)",
        }

    def _summarize_branch_device(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        ct = dev.comp.type
        v = self._v(dc_x, dev.nodes[0]) - self._v(dc_x, dev.nodes[1])
        curr = float(dc_x[dev.branch_idx])
        return {
            "refdes": disp_ref,
            "type": "Voltage Source" if ct == "voltage" else "Inductor",
            "value": dev.comp.value,
            "v_drop": round(v, 4),
            "current_ma": round(curr * 1e3, 4),
            "power_mw": round(abs(v * curr) * 1e3, 3),
            "status": "Supplying" if (ct == "voltage" and v * curr < 0) else "Active",
        }

    def _summarize_diode(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        ct = dev.comp.type
        vd = self._v(dc_x, dev.nodes[0]) - self._v(dc_x, dev.nodes[1])
        id_val, _ = self._eval_diode(dev, vd, GMIN_DEFAULT)
        if vd > 0.35 and id_val > 1e-5:
            st = "Forward Conducting"
        elif ct == "zener" and id_val < -1e-4:
            st = "Zener Regulating"
        else:
            st = "Reverse Blocked"
        return {
            "refdes": disp_ref,
            "type": "Zener" if ct == "zener" else "Diode",
            "value": dev.comp.model or dev.comp.value,
            "v_drop": round(vd, 4),
            "current_ma": round(id_val * 1e3, 4),
            "power_mw": round(abs(vd * id_val) * 1e3, 3),
            "status": st,
        }

    def _summarize_bjt(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        nodes = dev.nodes
        pol = dev.params["pol"]
        vbe = pol * (self._v(dc_x, nodes[1]) - self._v(dc_x, nodes[2]))
        vbc = pol * (self._v(dc_x, nodes[1]) - self._v(dc_x, nodes[0]))
        vce = vbe - vbc
        ic, ib, *_ = self._eval_bjt(dev, vbe, vbc, GMIN_DEFAULT)
        if ic < 1e-5 and vbe < 0.45:
            region = "Cutoff"
        elif vbe >= 0.45 and vce <= 0.25:
            region = "Saturation"
        elif vbe >= 0.45 and vce > 0.25:
            region = "Forward Active"
        else:
            region = "Reverse Active"
        return {
            "refdes": disp_ref,
            "type": dev.comp.type.upper(),
            "value": dev.comp.model or dev.comp.value,
            "v_drop": round(vce, 4),
            "current_ma": round(ic * 1e3, 4),
            "power_mw": round(abs(vce * ic + vbe * ib) * 1e3, 3),
            "status": f"{region} (Vbe={vbe:.2f}V, Vce={vce:.2f}V)",
        }

    def _summarize_fet(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        ct = dev.comp.type
        nodes = dev.nodes
        pol = dev.params["pol"]
        vgs = pol * (self._v(dc_x, nodes[1]) - self._v(dc_x, nodes[2]))
        vds = pol * (self._v(dc_x, nodes[0]) - self._v(dc_x, nodes[2]))
        if ct in ("njf", "pjf"):
            id_val, *_ = self._eval_jfet(dev, vgs, vds, GMIN_DEFAULT)
            vov = vgs - dev.params.get("Vto", -1.8)
        else:
            id_val, *_ = self._eval_mosfet(dev, vgs, vds, GMIN_DEFAULT)
            vov = vgs - abs(dev.params.get("Vto", 2.0))
        region = "Cutoff" if vov <= 0 else ("Saturation" if vds >= vov else "Triode / Linear")
        return {
            "refdes": disp_ref,
            "type": ct.upper(),
            "value": dev.comp.model or dev.comp.value,
            "v_drop": round(vds, 4),
            "current_ma": round(id_val * 1e3, 4),
            "power_mw": round(abs(vds * id_val) * 1e3, 3),
            "status": f"{region} (Vgs={vgs:.2f}V, Vds={vds:.2f}V)",
        }

    def _summarize_opamp(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        nodes = dev.nodes
        vout_idx = nodes[4] if (dev.comp.type == "opamp2" and len(nodes) >= 5) else nodes[2]
        vo = self._v(dc_x, vout_idx)
        vd = self._v(dc_x, nodes[0]) - self._v(dc_x, nodes[1])
        _, dv_dvd, _ = self._eval_opamp(dev, dc_x)
        sat = abs(dv_dvd) < dev.params.get("Aol", 200_000.0) * 0.2
        return {
            "refdes": disp_ref,
            "type": "Op-Amp",
            "value": dev.comp.model or dev.comp.value,
            "v_drop": round(vo, 4),
            "current_ma": 0.0,
            "power_mw": 0.0,
            "status": f"{'Rail Saturated' if sat else 'Linear'} (Vout={vo:.2f}V, Vd={vd*1e3:.2f}mV)",
        }

    def _summarize_ic(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        v_out = self._v(dc_x, dev.nodes[2]) if len(dev.nodes) > 2 else 0.0
        return {
            "refdes": disp_ref,
            "type": "IC",
            "value": dev.comp.part_number or dev.comp.model or dev.comp.value,
            "v_drop": round(v_out, 4),
            "current_ma": 0.0,
            "power_mw": 0.0,
            "status": "Passive Behavioral Model",
        }

    def _summarize_antenna(self, dev: _CompiledDevice, dc_x: np.ndarray, disp_ref: str) -> Dict[str, Any]:
        v_rf = self._v(dc_x, dev.nodes[0])
        rs = max(1.0, float(dev.params.get("rs", 50.0)))
        curr = (dev.params.get("dc", 0.0) - v_rf) / rs
        return {
            "refdes": disp_ref,
            "type": "Antenna",
            "value": dev.comp.value,
            "v_drop": round(v_rf, 4),
            "current_ma": round(curr * 1e3, 4),
            "power_mw": round(abs(v_rf * curr) * 1e3, 3),
            "status": f"RF Port ({int(round(rs))}Ω)",
        }

    _DC_SUMMARIZERS: Dict[str, Callable[..., Dict[str, Any]]] = {
        "res": _summarize_res,
        "varres": _summarize_varres,
        "cap": _summarize_cap,
        "polcap": _summarize_cap,
        "varcap": _summarize_cap,
        "crystal": _summarize_cap,
        "ind": _summarize_branch_device,
        "voltage": _summarize_branch_device,
        "diode": _summarize_diode,
        "zener": _summarize_diode,
        "npn": _summarize_bjt,
        "pnp": _summarize_bjt,
        "njf": _summarize_fet,
        "pjf": _summarize_fet,
        "nmos": _summarize_fet,
        "pmos": _summarize_fet,
        "opamp": _summarize_opamp,
        "opamp2": _summarize_opamp,
        "ic": _summarize_ic,
        "antenna": _summarize_antenna,
    }

    def summarize_dc_devices(self, dc_x: np.ndarray) -> List[Dict[str, Any]]:
        """Compute readable DC currents, voltages, power dissipation, and operating regions."""
        rows: List[Dict[str, Any]] = []
        for dev in self.devices:
            summarizer = self._DC_SUMMARIZERS.get(dev.comp.type)
            if summarizer is not None:
                disp_ref = (dev.comp.refdes or "").strip() or f"{dev.comp.type} ({dev.comp.id})"
                rows.append(summarizer(self, dev, dc_x, disp_ref))
        return rows


def run_simulation(req: SimulationRequest) -> Dict[str, Any]:
    """Run ERC validation + DC Operating Point + AC Bode + Transient simulation."""
    topo = extract_topology(req.schematic)
    pre_erc = run_erc(req.schematic, topo)

    # Hard blockers: empty circuit, no ground, or voltage source loop
    hard_errors = [i for i in pre_erc.issues if i.code in ("EMPTY_SCHEMATIC", "NO_GROUND", "VOLTAGE_SOURCE_LOOP")]
    if hard_errors:
        return {
            "success": False,
            "error": hard_errors[0].message,
            "erc": pre_erc.model_dump(),
            "op": None,
            "ac": None,
            "tran": None,
        }

    circuit = _MNACircuit(req.schematic, topo)
    dc_x, dc_ok, dc_iters = circuit.solve_dc()
    node_voltages: Dict[str, float] = {"0": 0.0}
    for i, name in enumerate(circuit.node_names):
        node_voltages[name] = round(float(dc_x[i]), 5)

    # Re-run ERC with DC node voltages so reverse-biased electrolytic caps & resistor power warnings appear!
    post_erc = run_erc(req.schematic, topo, dc_voltages=node_voltages)

    op_result = {
        "converged": dc_ok,
        "iterations": dc_iters,
        "node_voltages": node_voltages,
        "devices": circuit.summarize_dc_devices(dc_x),
    }

    ac_result = None
    if req.analysis in ("ac", "all"):
        ac_result = circuit.solve_ac(
            dc_x,
            f_start=req.ac_start_hz,
            f_stop=req.ac_stop_hz,
            pts_per_dec=req.ac_points_per_dec,
            input_source_ref=req.ac_input_source,
        )

    tran_result = None
    if req.analysis in ("tran", "all"):
        tran_result = circuit.solve_transient(
            dc_x,
            stop_ms=req.tran_stop_ms,
            n_steps=req.tran_steps,
        )

    return {
        "success": True,
        "error": None,
        "erc": post_erc.model_dump(),
        "op": op_result,
        "ac": ac_result,
        "tran": tran_result,
        "available_nets": circuit.node_names,
    }
