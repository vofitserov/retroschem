/**
 * RetroSchem Workbench Right-Dock & Inspector Controller
 *
 * Manages the Detection Layers & Contents explorer (including the full-screen
 * All Steps lightbox gallery), OCR token chips, ERC issue/netlist panel,
 * LTspice `.asc` / SPICE `.cir` code preview, and the selected component /
 * net-label / wire properties inspector.
 */

import {
  EXECUTION_CATALOG_ORDER,
  buildDetectionCatalog,
  escapeAttr,
  escapeHtml,
  formatBBoxText,
  getExecutionStepNum,
  getLayerMetricPills,
  orderCatalogForExecution,
  renderLayerContentsExplorer,
} from "./layered_catalog.js";
import { getWorldPins } from "./symbols.js";

export {
  EXECUTION_CATALOG_ORDER as WB_EXEC_ORDER,
  escapeAttr,
  orderCatalogForExecution as wbOrderCatalog,
};

const $ = (id) => document.getElementById(id);

function buildAnnotationBadges(comp) {
  const ann = comp.annotations;
  const badges = [];

  if (comp.type === "varres" || comp.type === "varcap" || ann?.variable_symbol) {
    const varRaw = ann?.variable_symbol;
    const varDesc =
      typeof varRaw === "object" && varRaw !== null
        ? (varRaw.kind || varRaw.method || "Variable")
        : varRaw
        ? String(varRaw)
        : "";
    const label =
      comp.type === "varres"
        ? "Variable Resistor"
        : comp.type === "varcap"
        ? "Variable Capacitor"
        : `Variable (${varDesc})`;
    badges.push({ text: label, kind: "teal" });
  }
  if (ann && typeof ann === "object") {
    if (ann.plus_mark || ann.positive_terminal_side) {
      const side = ann.plus_mark?.side || ann.positive_terminal_side || "pos";
      const conf = ann.plus_mark?.confidence != null ? ` (${Math.round(ann.plus_mark.confidence * 100)}%)` : "";
      badges.push({ text: `+ Polarity: ${side}${conf}`, kind: "orange" });
    }
    if (ann.winding_count != null || ann.core_type) {
      const parts = [];
      if (ann.winding_count != null) parts.push(`${ann.winding_count}-winding`);
      if (ann.core_type) parts.push(`${ann.core_type}-core`);
      if (comp.type === "transformer") parts.push("transformer");
      else if (comp.type === "ind") parts.push("inductor");
      badges.push({ text: parts.join(" "), kind: "amber" });
    }
    if (ann.pin_count != null) {
      const pkg = comp.type === "ic" ? "IC" : "pkg";
      badges.push({ text: `${ann.pin_count}-pin ${pkg}`, kind: "teal" });
    }
    if (ann.orig_refdes) {
      badges.push({ text: `Original label: ${ann.orig_refdes}`, kind: "blue" });
    }
  }

  return badges;
}

/**
 * Create the Workbench right-dock & inspector controller wired to shared
 * `state`, `SchematicEditor`, and coordinator callbacks.
 */
export function createWorkbenchDockController({
  state,
  editor,
  getLayerSrc,
  onShowCVLayer,
  scheduleValidate,
  showToast,
  downloadTextFile,
  safeSlug,
}) {
  function buildWorkbenchDetectionCatalog(data) {
    return buildDetectionCatalog(
      {
        meta: data?.meta || state.meta || {},
        schematic: data?.schematic || editor.schematic || {},
        ocr_tokens: Array.isArray(data?.ocr_tokens) ? data.ocr_tokens : state.ocrTokens || [],
        erc: data?.erc || state.erc || {},
      },
      state.symbolLib
    );
  }

  function renderLightboxAllLayersGrid() {
    const grid = $("cvLightboxGalleryGrid");
    if (!grid) return;
    grid.innerHTML = "";
    const catalog = state.layerCatalog || [];
    if (!catalog.length) {
      grid.innerHTML = '<div class="muted">No detection layers loaded yet.</div>';
      return;
    }
    const cards = [
      {
        viewId: "original",
        previewKey: "original",
        badge: "STEP 1",
        countText: "Input",
        title: "Original Scan (no erasure)",
        pills: [],
      },
    ];
    for (const layer of orderCatalogForExecution(catalog)) {
      const stepNum = layer.execution_step || getExecutionStepNum(layer.id);
      cards.push({
        viewId: layer.id,
        previewKey: layer.preview_key || layer.id,
        badge: `STEP ${stepNum}`,
        countText: `${layer.item_count ?? 0} items`,
        title: layer.title,
        pills: getLayerMetricPills(layer).slice(0, 4),
      });
    }
    for (const cItem of cards) {
      const key = cItem.previewKey;
      const primarySrc = getLayerSrc(key);
      const fallbackSrc = state.previews[key] || state.previews.detections || state.previews.original || "";
      const card = document.createElement("button");
      card.type = "button";
      card.className = "lb-layer-card";
      card.innerHTML = `
      <div class="lb-layer-thumb">
        ${primarySrc ? `<img alt="${escapeHtml(cItem.title)} preview" loading="lazy" decoding="async" />` : `<span class="muted">No preview</span>`}
        <span class="lb-layer-stage">${escapeHtml(cItem.badge)}</span>
        <span class="lb-layer-count">${escapeHtml(cItem.countText)}</span>
      </div>
      <div class="lb-layer-body">
        <div class="lb-layer-title">${escapeHtml(cItem.title)}</div>
        <div class="lb-layer-chips">
          ${cItem.pills.map((p) => `<span class="layer-metric-pill ${p.tone || ""}"><span>${escapeHtml(p.label)}</span><strong>${escapeHtml(String(p.value))}</strong></span>`).join("")}
        </div>
      </div>
    `;
      const img = card.querySelector("img");
      if (img && primarySrc) {
        if (fallbackSrc && fallbackSrc !== primarySrc) {
          img.onerror = () => {
            img.onerror = null;
            img.src = fallbackSrc;
          };
        }
        img.src = primarySrc;
      }
      card.addEventListener("click", () => {
        onShowCVLayer(cItem.viewId);
      });
      grid.appendChild(card);
    }
  }

  function renderWorkbenchLayersPane() {
    const catalog = state.layerCatalog || [];
    const activeKey = state.activeDockLayer || "all_layers";

    document.querySelectorAll("#wbLayerDockTabs .seg-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.dockLayer === activeKey);
    });

    const tabCountEl = $("layersTabCount");
    if (tabCountEl) tabCountEl.textContent = String(catalog.length);

    const explorerState = {
      layerCatalog: catalog,
      activeInspectorLayer: activeKey === "all_layers" ? "all" : activeKey,
      activeView: "schematic",
      layerSearchQuery: state.layerSearchQuery,
      get layerSubFilter() {
        return state.layerSubFilter;
      },
      set layerSubFilter(v) {
        state.layerSubFilter = v;
      },
      layerShowAllLimit: state.layerShowAllLimit,
      currentJob: { meta: state.meta },
    };

    renderLayerContentsExplorer({
      els: {
        layerContentsTitle: $("wbLayerTitle"),
        layerContentsSubtitle: $("wbLayerSubtitle"),
        layerMetricsStrip: $("wbLayerMetricsStrip"),
        layerSubFilters: $("wbLayerSubFilters"),
        layerContentsBody: $("wbLayerContentsBody"),
      },
      state: explorerState,
      options: {
        compact: true,
        emptyTitle: "Detection Layers & Contents",
        emptySubtitle: "Extract or load a circuit to inspect all 5 layers.",
        emptyBodyHtml:
          '<p class="muted">No extraction loaded yet. Upload a GIF/PNG or click Extract Sample GIF to explore Layers 1–5.</p>',
      },
      onFocusLayer: (target) => {
        state.activeDockLayer = target;
        state.layerSubFilter = target === "layer_components" ? "components" : "all";
        onShowCVLayer(target, { syncDock: false });
        renderWorkbenchLayersPane();
      },
      onFocusComp: (compId) => {
        const comp = editor.schematic.components.find((c) => c.id === compId);
        if (!comp) return;
        editor.selected = { kind: "comp", id: comp.id };
        editor.focusPoint(comp.x, comp.y);
        renderInspector(editor.selected);
      },
    });
  }

  function renderOcrTokens(tokens) {
    state.ocrTokens = tokens || [];
    const cntEl = $("ocrCountSpan");
    const el = $("ocrTokenList");
    if (cntEl) cntEl.textContent = String(state.ocrTokens.length);
    if (!el) return;
    el.innerHTML = "";
    if (!state.ocrTokens.length) {
      el.innerHTML = '<span class="muted">No OCR tokens extracted yet.</span>';
      return;
    }
    for (const tok of state.ocrTokens) {
      const span = document.createElement("span");
      span.className = `tok-chip ${tok.used ? "used" : ""}`;
      span.textContent = `${tok.text} (${tok.kind})`;
      span.title = `Confidence: ${Math.round(tok.score * 100)}%`;
      el.appendChild(span);
    }
  }

  function renderErc(erc) {
    state.erc = erc;
    editor.setOverlays({ erc });

    const badge = $("ercBadge");
    const tabCnt = $("ercTabCount");
    const banner = $("ercSummaryBanner");

    if (!erc) return;
    const totalFlags = erc.error_count + erc.warning_count;
    tabCnt.textContent = String(totalFlags);

    if (erc.error_count > 0) {
      badge.className = "badge badge-err";
      badge.textContent = `${erc.error_count} ERR`;
      banner.className = "erc-banner err";
      banner.textContent = `${erc.error_count} Error(s), ${erc.warning_count} Warning(s) — Fix errors before reliable SPICE simulation.`;
    } else if (erc.warning_count > 0) {
      badge.className = "badge badge-warn";
      badge.textContent = `${erc.warning_count} WARN`;
      banner.className = "erc-banner warn";
      banner.textContent = `Valid topology with ${erc.warning_count} Warning(s) across ${erc.component_count} components & ${erc.node_count} nets.`;
    } else {
      badge.className = "badge badge-ok";
      badge.textContent = "PASS";
      banner.className = "erc-banner ok";
      banner.textContent = `ERC Passed — ${erc.component_count} components, ${erc.node_count} electrical nets ready for LTspice & simulation.`;
    }

    const list = $("ercIssueList");
    list.innerHTML = "";
    if (!erc.issues.length) {
      list.innerHTML = '<div class="muted" style="padding:6px 2px;">No electrical rule issues detected.</div>';
    } else {
      for (const iss of erc.issues) {
        const card = document.createElement("div");
        card.className = `issue-card ${iss.severity}`;
        card.innerHTML = `
        <div class="issue-head">
          <span>${iss.severity.toUpperCase()} · ${iss.code}</span>
          <span>${iss.x != null ? "Locate ↗" : ""}</span>
        </div>
        <div class="issue-msg">${escapeHtml(iss.message)}</div>
        <div class="issue-sug">${escapeHtml(iss.suggestion)}</div>
      `;
        card.addEventListener("click", () => {
          if (iss.x != null && iss.y != null) {
            editor.focusPoint(iss.x, iss.y);
          }
          if (iss.component_id) {
            editor.selected = { kind: "comp", id: iss.component_id };
            editor.render();
            renderInspector(editor.selected);
          }
        });
        list.appendChild(card);
      }
    }

    // Render nets summary
    $("netCountSpan").textContent = String(erc.nets.length);
    const netBox = $("netListContainer");
    netBox.innerHTML = "";
    for (const n of erc.nets) {
      const row = document.createElement("div");
      row.className = "net-row";
      row.innerHTML = `<strong>${escapeHtml(n.name)}</strong> &rarr; ${escapeHtml(n.pins.join(", ") || "(unpinned wire)")}`;
      netBox.appendChild(row);
    }
  }

  function renderCodePreview() {
    const el = $("codePreview");
    if (el) el.textContent = state.activeCodeTab === "asc" ? state.ascText : state.cirText;
  }

  function renderInspector(sel) {
    const titleInp = $("schTitleInput");
    if (titleInp) titleInp.value = editor.schematic.title || "";
    const box = $("selectedInspector");
    if (!box) return;
    if (!sel) {
      box.innerHTML = `<p class="muted">Click any component, net flag, or wire on the canvas to inspect/edit its LTspice properties, vintage model, or waveform source.</p>`;
      return;
    }

    if (sel.kind === "wire") {
      const w = editor.schematic.wires.find((x) => x.id === sel.id);
      if (!w) return;
      const net = editor.pointToNet.get(`${w.x1},${w.y1}`) || "(unassigned)";
      box.innerHTML = `
      <div class="field"><span>Selected Wire</span><strong>Net: ${escapeHtml(net)}</strong></div>
      <div class="muted">Endpoints: (${w.x1}, ${w.y1}) &rarr; (${w.x2}, ${w.y2})</div>
      <button id="btnDelItem" class="btn btn-secondary btn-sm">Delete Wire (Del)</button>
    `;
      $("btnDelItem").onclick = () => editor.deleteSelected();
      return;
    }

    if (sel.kind === "label") {
      const l = editor.schematic.labels.find((x) => x.id === sel.id);
      if (!l) return;
      box.innerHTML = `
      <label class="field">
        <span>Net Flag Name ("0" = Ground)</span>
        <input id="inpLblName" type="text" value="${escapeAttr(l.name)}" />
      </label>
      <div class="muted">Position: (${l.x}, ${l.y})</div>
      <button id="btnDelItem" class="btn btn-secondary btn-sm">Delete Label</button>
    `;
      $("inpLblName").addEventListener("change", (e) => {
        editor.pushUndo();
        l.name = e.target.value.trim() || "0";
        editor.render();
        scheduleValidate();
      });
      $("btnDelItem").onclick = () => editor.deleteSelected();
      return;
    }

    const comp = editor.schematic.components.find((c) => c.id === sel.id);
    if (!comp) return;

    // Collect matching vintage models for this component family
    const modelKind = comp.type === "opamp2" ? "opamp" : comp.type;
    const matchingModels = Object.entries(state.modelsLib).filter(([, info]) => info.kind === modelKind);

    const typeOptions = Object.values(state.symbolLib)
      .map((s) => `<option value="${s.comp_type}" ${s.comp_type === comp.type ? "selected" : ""}>${escapeHtml(s.display_name)}</option>`)
      .join("");

    const partNumberVal = comp.part_number != null ? comp.part_number : (comp.model || "");
    const matchedPartModel = matchingModels.find(
      ([m]) => m.toUpperCase() === String(comp.part_number || "").toUpperCase()
    )?.[0];
    const selectedModelKey = comp.model || matchedPartModel || comp.value || "";

    const modelHtml = matchingModels.length
      ? `
      <label class="field">
        <span>Vintage SPICE Model</span>
        <select id="inpModel">
          ${matchingModels.map(([m, info]) => `<option value="${m}" ${selectedModelKey === m ? "selected" : ""}>${m} — ${escapeHtml(info.era)}</option>`).join("")}
        </select>
      </label>
      <div class="model-desc" id="modelDescBox">${escapeHtml(state.modelsLib[selectedModelKey]?.desc || "")}</div>
    `
      : "";

    const annotBadges = buildAnnotationBadges(comp);
    const annotBadgesHtml = annotBadges.length
      ? `
      <div class="annot-badges" aria-label="Detected component annotations">
        ${annotBadges.map((b) => `<span class="annot-badge annot-${b.kind}">${escapeHtml(b.text)}</span>`).join("")}
      </div>
    `
      : "";

    const icPins = Array.isArray(comp.annotations?.ic_pins) ? comp.annotations.ic_pins : [];
    const icPinoutHtml = icPins.length
      ? `
      <div class="field">
        <span>Identified Pinout (${icPins.length} pins)</span>
        <div style="max-height:145px;overflow:auto;border:1px solid rgba(148,163,184,0.22);border-radius:6px;padding:4px 6px;font-size:11px;font-family:monospace">
          ${icPins.map((p) => {
            const netTxt = p.net || (p.connected === false ? "NC" : "—");
            const vTxt = p.voltage ? ` · ${p.voltage}` : "";
            return `<div style="display:flex;justify-content:space-between;gap:8px;padding:1px 0"><strong>Pin ${escapeHtml(String(p.pin))} (${escapeHtml(String(p.side || ""))})</strong><span class="muted">${escapeHtml(String(netTxt))}${escapeHtml(vTxt)}</span></div>`;
          }).join("")}
        </div>
      </div>
    `
      : "";

    const varresWiperHtml = comp.type === "varres"
      ? (() => {
          const rawWiper = Number(comp.params?.wiper);
          const wiperPct = Number.isFinite(rawWiper) ? Math.max(0, Math.min(100, Math.round(rawWiper * 100))) : 50;
          return `
          <div class="wiper-control">
            <div class="wiper-control-head">
              <label for="inpWiperSlider">Potentiometer Wiper Position</label>
              <output id="outWiperPct">${wiperPct}%</output>
            </div>
            <input id="inpWiperSlider" type="range" min="0" max="100" step="1" value="${wiperPct}" />
            <div class="muted" style="font-size:10.5px;">Splits resistance between pins 1&ndash;W (${100 - wiperPct}%) and W&ndash;2 (${wiperPct}%) during SPICE simulation.</div>
          </div>
        `;
        })()
      : "";

    const polcapMetaHtml = comp.type === "polcap"
      ? (() => {
          const pm = comp.annotations?.plus_mark || null;
          const side = pm?.side || comp.annotations?.positive_terminal_side || "—";
          const wpins = getWorldPins(comp, state.symbolLib);
          const posPin = wpins.find((p) => p.name === "+") || wpins[0];
          const negPin = wpins.find((p) => p.name === "-") || wpins[1];
          const imgCoordStr = pm && pm.x != null && pm.y != null ? `(${Math.round(pm.x)}, ${Math.round(pm.y)}) px` : "Symbol default";
          const confStr = pm?.confidence != null ? `${Math.round(pm.confidence * 100)}%` : "—";
          const bboxStr = Array.isArray(pm?.bbox) ? formatBBoxText(pm.bbox) : "—";
          return `
          <div class="polarity-card">
            <div class="polarity-card-head">
              <span>Capacitor (+) Polarity Metadata</span>
              <span class="tag-pill tag-plus">+ ${escapeHtml(String(side))}</span>
            </div>
            <div class="polarity-meta-grid">
              <div>Detected + Side: <strong>${escapeHtml(String(side))}</strong></div>
              <div>Confidence: <strong>${escapeHtml(confStr)}</strong></div>
              <div>Image Coords: <strong>${escapeHtml(imgCoordStr)}</strong></div>
              <div>+ Mark BBox: <strong>${escapeHtml(bboxStr)}</strong></div>
              <div>+ Pin Grid: <strong>${posPin ? `(${posPin.x}, ${posPin.y})` : "—"}</strong></div>
              <div>&minus; Pin Grid: <strong>${negPin ? `(${negPin.x}, ${negPin.y})` : "—"}</strong></div>
            </div>
          </div>
        `;
        })()
      : "";

    const sourcePresets = comp.type === "voltage"
      ? `
      <div class="field">
        <span>Quick Source Presets</span>
        <div class="code-btns" style="flex-wrap:wrap">
          <button type="button" class="btn btn-ghost btn-sm" data-src="12">+12V DC</button>
          <button type="button" class="btn btn-ghost btn-sm" data-src="9">+9V DC</button>
          <button type="button" class="btn btn-ghost btn-sm" data-src="SINE(0 0.05 1k) AC 1">50mV 1kHz</button>
          <button type="button" class="btn btn-ghost btn-sm" data-src="SINE(0 1 1k) AC 1">1V 1kHz</button>
          <button type="button" class="btn btn-ghost btn-sm" data-src="PULSE(0 5 0 1u 1u 0.5m 1m) AC 1">5V Pulse</button>
        </div>
      </div>
    `
      : "";

    const isUnlabeledRef = !(comp.refdes || "").trim();

    box.innerHTML = `
    <div class="field-row">
      <label class="field">
        <span style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
          <span>Schematic # (RefDes)</span>
          ${isUnlabeledRef ? '<span class="badge-unlabeled">Unlabeled</span>' : ""}
        </span>
        <input id="inpRefDes" type="text" value="${escapeAttr(comp.refdes || "")}" placeholder="Unlabeled (type to assign)" />
      </label>
      <label class="field">
        <span>Component Type</span>
        <select id="inpCompType">${typeOptions}</select>
      </label>
    </div>
    <div class="field-row">
      <label class="field">
        <span>Value / SPICE Spec</span>
        <input id="inpVal" type="text" value="${escapeAttr(comp.value || "")}" />
      </label>
      <label class="field">
        <span>Part Number</span>
        <input id="inpPartNumber" type="text" value="${escapeAttr(partNumberVal)}" placeholder="e.g. BC109, NE5532" />
      </label>
    </div>
    ${annotBadgesHtml}
    ${varresWiperHtml}
    ${polcapMetaHtml}
    ${icPinoutHtml}
    ${modelHtml}
    ${sourcePresets}
    <div class="field-row">
      <div class="muted">Orientation: <strong>${comp.rotation}</strong></div>
      <div class="muted">CV Conf: <strong>${Math.round((comp.confidence ?? 1) * 100)}%</strong></div>
    </div>
    <div class="code-btns">
      <button id="btnRotProp" class="btn btn-secondary btn-sm">Rotate (R)</button>
      <button id="btnMirProp" class="btn btn-secondary btn-sm">Mirror (M)</button>
      <button id="btnDelItem" class="btn btn-ghost btn-sm">Delete</button>
    </div>
  `;

    $("inpRefDes").addEventListener("change", (e) => {
      editor.pushUndo();
      comp.refdes = e.target.value.trim();
      editor.render();
      renderInspector(sel);
      scheduleValidate();
    });
    if ($("inpWiperSlider")) {
      $("inpWiperSlider").addEventListener("input", (e) => {
        const pct = Math.max(0, Math.min(100, parseInt(e.target.value, 10) || 0));
        if ($("outWiperPct")) $("outWiperPct").textContent = `${pct}%`;
        comp.params = { ...(comp.params || {}), wiper: pct / 100 };
        editor.render();
      });
      $("inpWiperSlider").addEventListener("change", (e) => {
        const pct = Math.max(0, Math.min(100, parseInt(e.target.value, 10) || 0));
        editor.pushUndo();
        comp.params = { ...(comp.params || {}), wiper: pct / 100 };
        editor.render();
        scheduleValidate();
      });
    }
    $("inpCompType").addEventListener("change", (e) => {
      const nt = e.target.value;
      const ns = state.symbolLib[nt];
      editor.pushUndo();
      comp.type = nt;
      if (ns?.default_model) {
        comp.model = ns.default_model;
        comp.value = ns.default_model;
        comp.part_number = ns.default_model;
      } else if (ns) {
        comp.model = null;
        comp.value = ns.default_value;
        if (nt !== "ic") comp.part_number = null;
      }
      comp.confidence = 1.0;
      editor.render();
      renderInspector(sel);
      scheduleValidate();
    });
    $("inpVal").addEventListener("change", (e) => {
      editor.pushUndo();
      comp.value = e.target.value.trim();
      comp.confidence = 1.0;
      editor.render();
      scheduleValidate();
    });
    $("inpPartNumber").addEventListener("change", (e) => {
      const pn = e.target.value.trim();
      editor.pushUndo();
      comp.part_number = pn || null;
      comp.confidence = 1.0;
      const modelSel = $("inpModel");
      if (modelSel && pn) {
        const matched = matchingModels.find(([m]) => m.toUpperCase() === pn.toUpperCase());
        if (matched) {
          const [matchedKey, matchedInfo] = matched;
          comp.model = matchedKey;
          comp.part_number = matchedKey;
          e.target.value = matchedKey;
          modelSel.value = matchedKey;
          if ($("modelDescBox")) $("modelDescBox").textContent = matchedInfo.desc || "";
        }
      }
      editor.render();
      scheduleValidate();
    });
    if ($("inpModel")) {
      $("inpModel").addEventListener("change", (e) => {
        const chosen = e.target.value;
        editor.pushUndo();
        comp.model = chosen;
        comp.value = chosen;
        comp.part_number = chosen;
        comp.confidence = 1.0;
        $("inpVal").value = chosen;
        $("inpPartNumber").value = chosen;
        $("modelDescBox").textContent = state.modelsLib[chosen]?.desc || "";
        editor.render();
        scheduleValidate();
      });
    }
    box.querySelectorAll("[data-src]").forEach((btn) => {
      btn.addEventListener("click", () => {
        editor.pushUndo();
        comp.value = btn.dataset.src;
        $("inpVal").value = comp.value;
        editor.render();
        scheduleValidate();
      });
    });
    $("btnRotProp").onclick = () => editor.rotateSelected();
    $("btnMirProp").onclick = () => editor.mirrorSelected();
    $("btnDelItem").onclick = () => editor.deleteSelected();
  }

  function wireEvents() {
    document.querySelectorAll("#wbLayerDockTabs .seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.dockLayer;
        state.activeDockLayer = target;
        state.layerSubFilter = target === "layer_components" ? "components" : "all";
        if (target !== "all_layers") {
          onShowCVLayer?.(target, { syncDock: false });
        }
        renderWorkbenchLayersPane();
      });
    });

    $("wbLayerSearchInput")?.addEventListener("input", (e) => {
      state.layerSearchQuery = e.target.value || "";
      renderWorkbenchLayersPane();
    });

    $("schTitleInput")?.addEventListener("change", (e) => {
      editor.schematic.title = e.target.value.trim() || "Untitled Vintage Circuit";
      scheduleValidate();
    });

    document.querySelectorAll("#codeTabs .seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeCodeTab = btn.dataset.code;
        document.querySelectorAll("#codeTabs .seg-tab").forEach((b) => b.classList.toggle("active", b === btn));
        renderCodePreview();
      });
    });

    $("btnCopyCode")?.addEventListener("click", async () => {
      const txt = state.activeCodeTab === "asc" ? state.ascText : state.cirText;
      await navigator.clipboard.writeText(txt);
      showToast(`Copied ${state.activeCodeTab.toUpperCase()} to clipboard.`);
    });

    $("btnDownloadCode")?.addEventListener("click", () => {
      const ext = state.activeCodeTab;
      const txt = ext === "asc" ? state.ascText : state.cirText;
      downloadTextFile(`${safeSlug(editor.schematic.title)}.${ext}`, txt);
    });
  }

  return {
    buildWorkbenchDetectionCatalog,
    renderLightboxAllLayersGrid,
    renderWorkbenchLayersPane,
    renderOcrTokens,
    renderErc,
    renderCodePreview,
    renderInspector,
    wireEvents,
  };
}
