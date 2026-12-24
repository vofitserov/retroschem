/**
 * RetroSchem Workbench Analog Simulation, Plot & Probe Controller
 *
 * Manages Transient oscilloscope, AC Bode plotter, DC operating-point tables,
 * voltage probe selection/coloring, and `api.workbench.simulate` execution.
 */

import { api } from "./api.js?v=20261224b";
import { escapeHtml, formatRefDesHtml } from "./layered_catalog.js?v=20261224b";
import { BodePlotter, PROBE_PALETTE, TransientScope } from "./plots.js";

const $ = (id) => document.getElementById(id);

function fmtHz(hz) {
  if (hz >= 1e6) return `${(hz / 1e6).toFixed(2)} MHz`;
  if (hz >= 1e3) return `${(hz / 1e3).toFixed(2)} kHz`;
  return `${hz.toFixed(1)} Hz`;
}

/**
 * Create the Workbench simulation/plots/probe controller wired to shared `state`
 * and `SchematicEditor` instance.
 */
export function createWorkbenchSimController({
  state,
  editor,
  renderErc,
  switchDockPane,
  showToast,
}) {
  const tranScope = new TransientScope($("tranCanvas"), $("tranReadout"));
  const bodePlotter = new BodePlotter($("bodeCanvas"), $("bodeReadout"));

  function assignProbeColors() {
    state.probeColors = {};
    state.activeProbes.forEach((net, i) => {
      state.probeColors[net] = PROBE_PALETTE[i % PROBE_PALETTE.length];
    });
  }

  function renderProbeChips() {
    const box = $("probeChips");
    box.innerHTML = "";
    const nets = (
      state.sim?.available_nets ||
      state.erc?.nets?.map((n) => n.name) ||
      []
    ).filter((n) => n !== "0");
    if (!nets.length) {
      box.innerHTML = '<span class="muted">No nets yet</span>';
      return;
    }
    for (const net of nets) {
      const active = state.activeProbes.includes(net);
      const col = state.probeColors[net] || "#68798e";
      const btn = document.createElement("button");
      btn.className = `probe-chip ${active ? "active" : ""}`;
      if (active) btn.style.color = col;
      btn.innerHTML = `<span class="probe-dot" style="background:${col}"></span>${escapeHtml(net)}`;
      btn.addEventListener("click", () => toggleProbe(net));
      box.appendChild(btn);
    }
  }

  function refreshSimPlots() {
    if (!state.sim || !state.sim.success) return;

    // Update Transient Scope & stats
    tranScope.setData(state.sim.tran, state.activeProbes, state.probeColors);
    const tBox = $("tranStatsTable");
    tBox.innerHTML = "";
    for (const net of state.activeProbes) {
      const st = state.sim.tran?.stats?.[net];
      if (!st) continue;
      const col = state.probeColors[net] || "#f5a623";
      const card = document.createElement("div");
      card.className = "stat-card";
      card.style.borderLeftColor = col;
      card.innerHTML = `
        <strong style="color:${col}">${escapeHtml(net)}</strong>
        <span>Vpp: ${st.v_pp.toFixed(3)}V</span>
        <span>Vdc: ${st.v_dc.toFixed(3)}V</span>
        <span>Vrms(ac): ${st.v_rms_ac.toFixed(3)}V</span>
      `;
      tBox.appendChild(card);
    }

    // Update AC Bode Plotter & metrics
    bodePlotter.setData(state.sim.ac, state.activeProbes, state.probeColors);
    const aBox = $("acMetricsTable");
    aBox.innerHTML = "";
    for (const net of state.activeProbes) {
      const m = state.sim.ac?.metrics?.[net];
      if (!m) continue;
      const col = state.probeColors[net] || "#2dd4bf";
      const fLo = m.f_low_3db_hz ? `${fmtHz(m.f_low_3db_hz)}` : "DC";
      const fHi = m.f_high_3db_hz ? `${fmtHz(m.f_high_3db_hz)}` : ">1MHz";
      const card = document.createElement("div");
      card.className = "stat-card";
      card.style.borderLeftColor = col;
      card.innerHTML = `
        <strong style="color:${col}">${escapeHtml(net)}</strong>
        <span>Peak: ${m.peak_db.toFixed(1)} dB</span>
        <span>-3dB BW: ${fLo} – ${fHi}</span>
      `;
      aBox.appendChild(card);
    }

    // Update DC Operating Point Tables
    const op = state.sim.op;
    if (op) {
      $("dcSummary").textContent =
        `DC Operating Point ${op.converged ? "converged" : "approximated"} in ${op.iterations} Newton iterations.`;
      const nBody = $("dcNodesTable").querySelector("tbody");
      nBody.innerHTML = "";
      for (const [net, v] of Object.entries(op.node_voltages || {})) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${escapeHtml(net)}</td><td>${v.toFixed(4)} V</td>`;
        nBody.appendChild(tr);
      }
      const dBody = $("dcDevicesTable").querySelector("tbody");
      dBody.innerHTML = "";
      for (const d of op.devices || []) {
        const tr = document.createElement("tr");
        const warn = d.status.includes("REVERSE") || d.status.includes("Overload");
        tr.innerHTML = `
          <td>${formatRefDesHtml(d.refdes)}</td>
          <td>${escapeHtml(d.value)}</td>
          <td>${d.current_ma.toFixed(2)}</td>
          <td>${d.power_mw.toFixed(1)}</td>
          <td style="${warn ? "color:#f87171;font-weight:700" : ""}">${escapeHtml(d.status)}</td>
        `;
        dBody.appendChild(tr);
      }
    }
  }

  function toggleProbe(net) {
    const idx = state.activeProbes.indexOf(net);
    if (idx >= 0) {
      state.activeProbes.splice(idx, 1);
    } else {
      if (state.activeProbes.length >= 5) state.activeProbes.shift();
      state.activeProbes.push(net);
    }
    assignProbeColors();
    renderProbeChips();
    editor.setOverlays({ activeProbes: state.activeProbes, probeColors: state.probeColors });
    refreshSimPlots();
  }

  function resetSim() {
    state.sim = null;
    editor.setOverlays({ dcVoltages: null });
    tranScope.setData(null, [], {});
    bodePlotter.setData(null, [], {});
    $("tranStatsTable").innerHTML = "";
    $("acMetricsTable").innerHTML = "";
    $("dcSummary").textContent =
      "Click Simulate to run DC Operating Point, AC Bode & Transient analysis.";
    $("dcNodesTable").querySelector("tbody").innerHTML = "";
    $("dcDevicesTable").querySelector("tbody").innerHTML = "";
  }

  function setRecommendedProbes(probes, tranStopMs) {
    if (tranStopMs) $("simTranStop").value = tranStopMs;
    if (probes?.length) {
      state.activeProbes = [...probes];
      assignProbeColors();
    }
  }

  function applyDefaultProbes(ercNets, sampleId) {
    const available = (ercNets || []).map((n) => n.name).filter((n) => n !== "0");
    if (!sampleId) {
      const preferred = available.filter((n) =>
        ["OUT", "VOUT", "IN", "VIN", "VREG"].includes(n.toUpperCase())
      );
      state.activeProbes = preferred.length ? preferred.slice(0, 3) : available.slice(0, 2);
      assignProbeColors();
    }
    renderProbeChips();
    editor.setOverlays({ activeProbes: state.activeProbes, probeColors: state.probeColors });
  }

  async function runSimulation(analysis = "all") {
    showToast("Running analog SPICE simulation (DC + AC Bode + Transient)...");
    const payload = {
      schematic: editor.schematic,
      analysis,
      ac_start_hz: parseFloat($("simAcStart").value) || 10,
      ac_stop_hz: parseFloat($("simAcStop").value) || 1000000,
      ac_points_per_dec: 25,
      tran_stop_ms: parseFloat($("simTranStop").value) || 4,
      tran_steps: parseInt($("simTranSteps").value, 10) || 360,
      probe_nets: state.activeProbes,
    };
    let data;
    try {
      data = await api.workbench.simulate(payload);
    } catch {
      showToast("Simulation request failed.");
      return;
    }
    state.sim = data;
    if (data.erc) renderErc(data.erc);

    if (!data.success) {
      switchDockPane("paneErc");
      showToast(`Simulation blocked: ${data.error}`, 4500);
      return;
    }

    // Ensure active probes exist in simulated nets
    const avail = data.available_nets || [];
    state.activeProbes = state.activeProbes.filter((n) => avail.includes(n));
    if (!state.activeProbes.length && avail.length) {
      const pref = avail.filter((n) =>
        ["IN", "OUT", "VREG", "VRECT", "DRAIN"].includes(n.toUpperCase())
      );
      state.activeProbes = pref.length ? pref.slice(0, 3) : avail.slice(0, 2);
    }
    assignProbeColors();
    editor.setOverlays({
      dcVoltages: data.op?.node_voltages || null,
      activeProbes: state.activeProbes,
      probeColors: state.probeColors,
    });
    renderProbeChips();
    switchDockPane("paneSim");
    refreshSimPlots();
    showToast(`Simulation complete! DC converged in ${data.op.iterations} iters.`);
  }

  function wireEvents() {
    document.querySelectorAll("#simSubTabs .seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("#simSubTabs .seg-tab")
          .forEach((b) => b.classList.toggle("active", b === btn));
        document
          .querySelectorAll(".sim-view")
          .forEach((v) => v.classList.toggle("active", v.id === btn.dataset.simtab));
        requestAnimationFrame(() => refreshSimPlots());
      });
    });

    $("btnSimulate").addEventListener("click", () => runSimulation("all"));
    $("btnRunTran").addEventListener("click", () => runSimulation("all"));
    $("btnRunAc").addEventListener("click", () => runSimulation("all"));
  }

  return {
    tranScope,
    bodePlotter,
    assignProbeColors,
    toggleProbe,
    renderProbeChips,
    refreshSimPlots,
    resetSim,
    setRecommendedProbes,
    applyDefaultProbes,
    runSimulation,
    wireEvents,
  };
}
