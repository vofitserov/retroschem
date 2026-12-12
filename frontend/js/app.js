/**
 * RetroSchem Workbench Controller:
 * Connects the local OpenCV GIF pipeline, Interactive Schematic Editor,
 * ERC Validator, MNA Analog Simulator (DC/AC/Transient), and LTspice .asc Exporter.
 */

import { SchematicEditor } from "./canvas.js";
import { BodePlotter, PROBE_PALETTE, TransientScope } from "./plots.js";
import { CropZoomController, ImageZoomViewer } from "./zoom_viewer.js";

const state = {
  symbolLib: {},
  modelsLib: {},
  samples: [],
  currentSampleId: null,
  uploadedFile: null,      // Original File object for re-running local OpenCV extraction
  fullImageDataUrl: null,  // Uncropped image URL for interactive Subcircuit Crop dialog
  _fullImageObjectUrl: null,
  activeCrop: null,        // { x, y, w, h } normalized 0..1
  previews: {},            // { original, preprocessed, vectors, wires, detections } base64 fallbacks
  previewUrls: {},         // { original, preprocessed, vectors, wires, detections } full native-res URLs
  meta: null,
  activeLayer: "detections",
  vectorSvg: null,
  vectorSummary: null,
  ocrTokens: [],
  erc: null,
  sim: null,
  ascText: "",
  cirText: "",
  activeCodeTab: "asc",
  activeProbes: [],
  probeColors: {},
  validateTimer: null,
};

// DOM References
const $ = (id) => document.getElementById(id);

function formatResolutionBadge(nw, nh, meta) {
  if (!nw || !nh) return "";
  const ow = meta?.orig_width || 0;
  const oh = meta?.orig_height || 0;
  if (ow > 0 && oh > 0) {
    if (nw >= ow && nh >= oh) {
      if (nw === ow && nh === oh) return `${nw}×${nh} · Full Scale`;
      const ratio = Math.max(nw / ow, nh / oh);
      return ratio >= 1.05 ? `${nw}×${nh} · ${ratio.toFixed(1)}× Scale` : `${nw}×${nh} · Full Scale`;
    }
    const pct = Math.max(1, Math.round((nw / ow) * 100));
    return `${nw}×${nh} · ${pct}%`;
  }
  return `${nw}×${nh} · Full Scale`;
}

function getLayerSrc(layer) {
  return state.previewUrls?.[layer] || state.previews?.[layer] || "";
}

const editor = new SchematicEditor($("schematicCanvas"), {
  onChange: () => {
    scheduleValidate();
  },
  onSelect: (sel) => {
    renderInspector(sel);
  },
  onToolChange: (tool, placeType) => {
    updateToolButtons(tool, placeType);
  },
  onHover: (gx, gy, net) => {
    $("hudCoords").textContent = `Grid: (${gx}, ${gy})`;
    $("hudNetHover").textContent = net ? `Net: ${net}` : "";
  },
  onToggleProbe: (net) => {
    toggleProbe(net);
  },
  onZoomChange: (pct) => {
    const el = $("btnCanvasZoomReset");
    if (el) el.textContent = `${pct}%`;
  },
  onGhostLoad: (nw, nh) => {
    const pill = $("hudGhostRes");
    if (!pill) return;
    if (nw > 0 && nh > 0) {
      pill.textContent = `Ghost: ${formatResolutionBadge(nw, nh, state.meta)}`;
      pill.hidden = false;
    } else {
      pill.hidden = true;
    }
  },
  onToast: (msg) => showToast(msg),
});

const CV_LAYER_LABELS = {
  original: "Original Scan",
  preprocessed: "Binarized",
  vectors: "Vectors",
  wires: "Wire Graph",
  detections: "Symbols & Pins",
};

const cvZoomViewer = new ImageZoomViewer($("previewWrap"), $("cvPreviewImg"), {
  padding: 4,
  onZoomChange: (pct) => {
    const el = $("btnCvZoomReset");
    if (el) el.textContent = `${pct}%`;
  },
  onImageLoad: (nw, nh) => {
    const badge = $("cvPreviewResBadge");
    if (!badge) return;
    if (nw > 0 && nh > 0) {
      badge.textContent = formatResolutionBadge(nw, nh, state.meta);
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  },
});

const cvLightboxZoom = new ImageZoomViewer($("cvLightboxWrap"), $("cvLightboxImg"), {
  padding: 12,
  onZoomChange: (pct) => {
    const el = $("btnLightboxZoomReset");
    if (el) el.textContent = `${pct}%`;
  },
  onImageLoad: (nw, nh) => {
    const badge = $("cvLightboxResBadge");
    if (!badge) return;
    if (nw > 0 && nh > 0) {
      badge.textContent = formatResolutionBadge(nw, nh, state.meta);
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  },
});

const tranScope = new TransientScope($("tranCanvas"), $("tranReadout"));
const bodePlotter = new BodePlotter($("bodeCanvas"), $("bodeReadout"));

let toastTimer = null;
function showToast(msg, ms = 3200) {
  const el = $("toastMsg");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, ms);
}

function getCVOptions() {
  return {
    threshold_offset: parseInt($("optThreshold").value, 10),
    denoise_strength: parseInt($("optDenoise").value, 10),
    min_wire_length: parseInt($("optMinWire").value, 10),
    gap_bridge: parseInt($("optGapBridge").value, 10),
    auto_deskew: $("optDeskew").checked,
    enable_ocr: $("optOcr").checked,
  };
}

function assignProbeColors() {
  state.probeColors = {};
  state.activeProbes.forEach((net, i) => {
    state.probeColors[net] = PROBE_PALETTE[i % PROBE_PALETTE.length];
  });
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

function updateToolButtons(tool, placeType) {
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tool === tool);
  });
  document.querySelectorAll(".pal-btn").forEach((btn) => {
    btn.classList.toggle("active", tool === "place" && btn.dataset.type === placeType);
  });
  const label = tool === "place" && placeType
    ? `Place: ${state.symbolLib[placeType]?.display_name || placeType} (R rotate, Esc cancel)`
    : `Mode: ${tool.toUpperCase()}${tool === "wire" ? " (Space flips bend)" : ""}`;
  $("hudToolStatus").textContent = label;
}

function buildPalette() {
  const container = $("componentPalette");
  container.innerHTML = "";
  const order = [
    "res", "cap", "polcap", "ind", "transformer",
    "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos",
    "opamp", "opamp2", "ic", "antenna", "voltage", "current",
  ];
  for (const key of order) {
    const sym = state.symbolLib[key];
    if (!sym) continue;
    const btn = document.createElement("button");
    btn.className = "pal-btn";
    btn.dataset.type = key;
    btn.title = `${sym.display_name} (${sym.ltspice_symbol}) · Default: ${sym.default_value}`;
    btn.innerHTML = `<span class="pal-tag">${sym.prefix}</span><span>${sym.display_name}</span>`;
    btn.addEventListener("click", () => {
      editor.setTool("place", key);
    });
    container.appendChild(btn);
  }
}

function setCVPreviews(previews, meta, gifB64, vectorSummary = null, previewUrls = null) {
  state.previews = previews || {};
  state.previewUrls = previewUrls || {};
  state.meta = meta || null;
  // ALWAYS prefer full native-resolution HTTP URL for Ghost Underlay (zero 2400px downscaling!)
  const ghostSrc = state.previewUrls.original || gifB64 || state.previews.original || null;
  const ghostFallback = gifB64 || state.previews.original || null;
  if (ghostSrc) {
    editor.setGhostImage(ghostSrc, ghostFallback);
  }
  const hasPreview = Boolean(
    getLayerSrc("original") ||
    getLayerSrc("preprocessed") ||
    getLayerSrc("vectors") ||
    getLayerSrc("wires") ||
    getLayerSrc("detections")
  );
  $("dropzoneEmpty").hidden = hasPreview;
  $("previewWrap").hidden = !hasPreview;
  $("cvMetaStrip").hidden = !hasPreview;
  $("cvZoomBar").hidden = !hasPreview;
  $("gifDropZone").classList.toggle("has-preview", hasPreview);
  if (hasPreview) {
    showCVLayer(state.activeLayer);
    const vs = vectorSummary ?? state.vectorSummary;
    const metaParts = [];
    if (meta) {
      metaParts.push(`${meta.format || "GIF"} ${meta.orig_width}×${meta.orig_height}${meta.cropped ? " (crop)" : ""}`);
      metaParts.push(`${meta.components_detected ?? 0} parts`);
      metaParts.push(`${meta.wire_segments_detected ?? 0} wires`);
      metaParts.push(`${meta.ocr_tokens_detected ?? 0} OCR`);
      const ts = meta.tiling_stats;
      if (ts && typeof ts === "object") {
        const active = ts.active_tiles ?? ts.active_count ?? 0;
        const total = ts.total_tiles ?? (active + (ts.skipped_tiles ?? ts.skipped_count ?? 0));
        metaParts.push(`tiled ${active}/${total}`);
      }
      if (Array.isArray(meta.detected_modules) && meta.detected_modules.length) {
        metaParts.push(`${meta.detected_modules.length} mod`);
      }
    }
    if (vs && typeof vs === "object") {
      const totalSegs = vs.total_segments ?? ((vs.wire_segments || 0) + (vs.symbol_segments || 0));
      if (totalSegs > 0) metaParts.push(`${totalSegs} vec`);
      if ((vs.arcs || 0) > 0) metaParts.push(`${vs.arcs} arcs`);
      const shapes = (vs.circles || 0) + (vs.rects || 0) + (vs.triangles || 0);
      if (shapes > 0) metaParts.push(`${shapes} shapes`);
      if ((vs.junctions || 0) > 0) metaParts.push(`${vs.junctions} junc`);
    }
    if (metaParts.length) {
      $("cvMetaStrip").textContent = metaParts.join(" · ");
      $("cvMetaStrip").title = vs && typeof vs === "object"
        ? `Vectors: ${vs.total_segments ?? 0} segs (${vs.wire_segments ?? 0} wire, ${vs.symbol_segments ?? 0} symbol), ` +
          `${vs.arcs ?? 0} arcs, ${vs.circles ?? 0} circles, ${vs.rects ?? 0} rects, ` +
          `${vs.triangles ?? 0} triangles, ${vs.junctions ?? 0} junctions`
        : "";
      if ($("cvLightboxMeta")) $("cvLightboxMeta").textContent = $("cvMetaStrip").textContent;
    }
    if (meta?.quality_warning) {
      $("cvQualityWarnText").textContent = meta.quality_warning;
      $("cvQualityWarn").hidden = false;
    } else {
      $("cvQualityWarn").hidden = true;
    }
  } else {
    showCVLayer(state.activeLayer);
  }
}

function showCVLayer(layer) {
  const validLayers = ["original", "preprocessed", "vectors", "wires", "detections"];
  const fallbackOrder = ["detections", "vectors", "wires", "preprocessed", "original"];
  const hasAny = validLayers.some((k) => Boolean(getLayerSrc(k)));
  let target = validLayers.includes(layer) ? layer : "detections";
  if (hasAny && !getLayerSrc(target)) {
    target = fallbackOrder.find((k) => Boolean(getLayerSrc(k))) || target;
  }
  state.activeLayer = target;
  document.querySelectorAll("#cvLayerTabs .seg-tab, #cvLightboxTabs .seg-tab").forEach((b) => {
    const l = b.dataset.layer;
    b.classList.toggle("active", l === target);
    b.disabled = hasAny && !getLayerSrc(l);
  });
  const src = getLayerSrc(target) || getLayerSrc("original");
  const fallbackSrc = state.previews[target] || state.previews.original || "";
  if (src) {
    const img = $("cvPreviewImg");
    const sameSrc = img.getAttribute("src") === src && img.complete && img.naturalWidth > 0;
    if (!sameSrc) {
      if (state.meta?.orig_width && state.meta?.orig_height) {
        const badge = $("cvPreviewResBadge");
        if (badge) {
          badge.textContent = `Loading ${state.meta.orig_width}×${state.meta.orig_height}…`;
          badge.hidden = false;
        }
      }
      img.onerror = fallbackSrc && fallbackSrc !== src
        ? () => {
            img.onerror = null;
            img.src = fallbackSrc;
          }
        : null;
      img.src = src;
    } else {
      const badge = $("cvPreviewResBadge");
      if (badge) {
        badge.textContent = formatResolutionBadge(img.naturalWidth, img.naturalHeight, state.meta);
        badge.hidden = false;
      }
    }
    requestAnimationFrame(() => cvZoomViewer.fit());

    const lbDlg = $("cvZoomDialog");
    if (lbDlg?.open) {
      $("cvZoomTitle").textContent = `CV Layer Inspector — ${CV_LAYER_LABELS[target] || target}`;
      const lbImg = $("cvLightboxImg");
      const sameLb = lbImg.getAttribute("src") === src && lbImg.complete && lbImg.naturalWidth > 0;
      if (!sameLb) {
        if (state.meta?.orig_width && state.meta?.orig_height) {
          const lbBadge = $("cvLightboxResBadge");
          if (lbBadge) {
            lbBadge.textContent = `Loading ${state.meta.orig_width}×${state.meta.orig_height}…`;
            lbBadge.hidden = false;
          }
        }
        lbImg.onerror = fallbackSrc && fallbackSrc !== src
          ? () => {
              lbImg.onerror = null;
              lbImg.src = fallbackSrc;
            }
          : null;
        lbImg.src = src;
      } else {
        const lbBadge = $("cvLightboxResBadge");
        if (lbBadge) {
          lbBadge.textContent = formatResolutionBadge(lbImg.naturalWidth, lbImg.naturalHeight, state.meta);
          lbBadge.hidden = false;
        }
      }
      requestAnimationFrame(() => cvLightboxZoom.fit());
    }
  }
}

function renderOcrTokens(tokens) {
  state.ocrTokens = tokens || [];
  $("ocrCountSpan").textContent = String(state.ocrTokens.length);
  const el = $("ocrTokenList");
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
  $("codePreview").textContent = state.activeCodeTab === "asc" ? state.ascText : state.cirText;
}

function buildAnnotationBadges(comp) {
  const ann = comp.annotations;
  if (!ann || typeof ann !== "object") return [];
  const badges = [];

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

  return badges;
}

function renderInspector(sel) {
  $("schTitleInput").value = editor.schematic.title || "";
  const box = $("selectedInspector");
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

  box.innerHTML = `
    <div class="field-row">
      <label class="field">
        <span>Schematic # (RefDes)</span>
        <input id="inpRefDes" type="text" value="${escapeAttr(comp.refdes || "")}" />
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
    comp.refdes = e.target.value.trim() || comp.refdes;
    editor.render();
    scheduleValidate();
  });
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

function renderProbeChips() {
  const box = $("probeChips");
  box.innerHTML = "";
  const nets = (state.sim?.available_nets || state.erc?.nets?.map((n) => n.name) || []).filter((n) => n !== "0");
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
        <td><strong>${escapeHtml(d.refdes)}</strong></td>
        <td>${escapeHtml(d.value)}</td>
        <td>${d.current_ma.toFixed(2)}</td>
        <td>${d.power_mw.toFixed(1)}</td>
        <td style="${warn ? "color:#f87171;font-weight:700" : ""}">${escapeHtml(d.status)}</td>
      `;
      dBody.appendChild(tr);
    }
  }
}

function fmtHz(hz) {
  if (hz >= 1e6) return `${(hz / 1e6).toFixed(2)} MHz`;
  if (hz >= 1e3) return `${(hz / 1e3).toFixed(2)} kHz`;
  return `${hz.toFixed(1)} Hz`;
}

// --- API CALLS ---

async function initApp() {
  const [libRes, samRes] = await Promise.all([
    fetch("/api/library").then((r) => r.json()),
    fetch("/api/samples").then((r) => r.json()),
  ]);
  state.symbolLib = libRes.symbols;
  state.modelsLib = libRes.models;
  state.samples = samRes.samples || [];

  editor.setLibrary(state.symbolLib);
  buildPalette();

  const sel = $("sampleSelect");
  sel.innerHTML = "";
  for (const s of state.samples) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.name;
    sel.appendChild(opt);
  }

  // Do NOT auto-load sample GIFs or run CV/ONNX/RapidOCR/SPICE on initial page open;
  // load only when the user explicitly clicks a button, uploads a file, or passes ?sample=<id>.
  const params = new URLSearchParams(window.location.search);
  const requestedSample = params.get("sample");
  if (requestedSample && state.samples.some((s) => s.id === requestedSample)) {
    sel.value = requestedSample;
    const requestedMode = params.get("mode") === "cv" ? "cv" : "reference";
    await loadSample(requestedSample, requestedMode, requestedMode === "reference");
  } else {
    editor.render();
    $("hudToolStatus").textContent = "Ready — Upload a GIF or click Extract Sample / Load Verified";
  }
}

async function loadSample(sampleId, mode = "cv", autoSim = false) {
  state.currentSampleId = sampleId;
  state.uploadedFile = null;
  if (state._fullImageObjectUrl) {
    URL.revokeObjectURL(state._fullImageObjectUrl);
    state._fullImageObjectUrl = null;
  }
  state.fullImageDataUrl = null;
  state.activeLayer = mode === "reference" ? "original" : "detections";
  const opts = getCVOptions();
  const qs = new URLSearchParams({
    mode,
    threshold_offset: String(opts.threshold_offset),
    denoise_strength: String(opts.denoise_strength),
    min_wire_length: String(opts.min_wire_length),
    gap_bridge: String(opts.gap_bridge),
    auto_deskew: String(opts.auto_deskew),
    enable_ocr: String(opts.enable_ocr),
  });

  showToast(mode === "cv" ? "Running local OpenCV + RapidOCR on vintage GIF..." : "Loading verified vintage schematic & GIF...");
  const resp = await fetch(`/api/samples/${encodeURIComponent(sampleId)}/load?${qs}`, { method: "POST" });
  if (!resp.ok) {
    showToast("Failed to load sample circuit.");
    return;
  }
  const data = await resp.json();
  applyLoadedPayload(data, sampleId);
  $("btnReExtract").disabled = false;
  $("btnDownloadSampleGif").hidden = false;
  $("btnDownloadSampleGif").href = `/api/samples/${encodeURIComponent(sampleId)}/gif`;
  $("btnDownloadSampleGif").download = `${sampleId}.gif`;

  if (data.tran_stop_ms) $("simTranStop").value = data.tran_stop_ms;
  if (data.recommended_probes?.length) {
    state.activeProbes = [...data.recommended_probes];
    assignProbeColors();
  }
  if (autoSim) {
    await runSimulation();
  } else {
    renderProbeChips();
    editor.setOverlays({ activeProbes: state.activeProbes, probeColors: state.probeColors });
    showToast(
      mode === "cv"
        ? `Local CV extracted ${data.meta.components_detected} components & ${data.meta.wire_segments_detected} wires from GIF! Use Ghost GIF underlay to fine-tune.`
        : `Loaded ${data.schematic.title}.`
    );
  }
}

async function uploadAndExtractFile(file, cropRect = null) {
  state.uploadedFile = file;
  state.currentSampleId = null;
  state.activeCrop = cropRect;
  $("btnDownloadSampleGif").hidden = true;
  $("btnReExtract").disabled = false;
  $("btnCropSubcircuit").disabled = false;
  $("btnClearCrop").hidden = !cropRect;

  if (!cropRect) {
    if (state._fullImageObjectUrl) {
      URL.revokeObjectURL(state._fullImageObjectUrl);
    }
    state._fullImageObjectUrl = URL.createObjectURL(file);
    state.fullImageDataUrl = state._fullImageObjectUrl;
  }

  const opts = getCVOptions();
  const fd = new FormData();
  fd.append("file", file);
  Object.entries(opts).forEach(([k, v]) => fd.append(k, String(v)));
  if (cropRect) {
    fd.append("crop_x", String(cropRect.x));
    fd.append("crop_y", String(cropRect.y));
    fd.append("crop_w", String(cropRect.w));
    fd.append("crop_h", String(cropRect.h));
  }

  showToast(cropRect ? `Extracting cropped subcircuit from ${file.name}...` : `Running local OpenCV + OCR on ${file.name}...`);
  const resp = await fetch("/api/extract", { method: "POST", body: fd });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    showToast(err.detail || "Extraction failed.");
    return;
  }
  const data = await resp.json();
  applyLoadedPayload(data, null);
  showToast(
    `Extracted ${data.meta.components_detected} components, ${data.meta.wire_segments_detected} wires (${data.meta.ocr_tokens_detected} OCR tokens).`
  );
}

function applyLoadedPayload(data, sampleId) {
  state.vectorSvg = data.vector_svg || null;
  state.vectorSummary = data.vector_summary || null;
  const btnSvg = $("btnDownloadVectorSvg");
  if (btnSvg) btnSvg.hidden = !state.vectorSvg;

  editor.setSchematic(data.schematic, { fit: true });
  setCVPreviews(data.previews, data.meta, data.gif_b64, state.vectorSummary, data.preview_urls);
  if (!state.fullImageDataUrl && data.preview_urls?.original) {
    state.fullImageDataUrl = data.preview_urls.original;
  }
  renderOcrTokens(data.ocr_tokens || []);
  state.ascText = data.asc || "";
  state.cirText = data.cir || "";
  state.sim = null;
  editor.setOverlays({ dcVoltages: null });
  tranScope.setData(null, [], {});
  bodePlotter.setData(null, [], {});
  $("tranStatsTable").innerHTML = "";
  $("acMetricsTable").innerHTML = "";
  $("dcSummary").textContent = "Click Simulate to run DC Operating Point, AC Bode & Transient analysis.";
  $("dcNodesTable").querySelector("tbody").innerHTML = "";
  $("dcDevicesTable").querySelector("tbody").innerHTML = "";
  renderErc(data.erc);
  renderCodePreview();
  renderInspector(null);

  // Pick default probes if none set
  const available = (data.erc?.nets || []).map((n) => n.name).filter((n) => n !== "0");
  if (!sampleId) {
    const preferred = available.filter((n) => ["OUT", "VOUT", "IN", "VIN", "VREG"].includes(n.toUpperCase()));
    state.activeProbes = preferred.length ? preferred.slice(0, 3) : available.slice(0, 2);
    assignProbeColors();
  }
  renderProbeChips();
  editor.setOverlays({ activeProbes: state.activeProbes, probeColors: state.probeColors });
}

function scheduleValidate() {
  clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(() => validateNow(), 220);
}

async function validateNow(showNotice = false) {
  const resp = await fetch("/api/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(editor.schematic),
  });
  if (!resp.ok) return;
  const data = await resp.json();
  state.ascText = data.asc;
  state.cirText = data.cir;
  renderErc(data.erc);
  renderCodePreview();
  renderProbeChips();
  if (showNotice) {
    showToast(
      data.erc.valid
        ? `ERC passed (${data.erc.warning_count} warnings).`
        : `ERC found ${data.erc.error_count} error(s) and ${data.erc.warning_count} warning(s).`
    );
  }
}

async function runAutoFix() {
  const resp = await fetch("/api/autofix", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(editor.schematic),
  });
  if (!resp.ok) return;
  const data = await resp.json();
  if (data.changes?.length) {
    editor.setSchematic(data.schematic, { pushHistory: true, fit: false });
    state.ascText = data.asc;
    state.cirText = data.cir;
    renderErc(data.erc);
    renderCodePreview();
    showToast(`Auto-fixed: ${data.changes.join("; ")}`);
  } else {
    showToast("No auto-fixable issues found.");
  }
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
  const resp = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    showToast("Simulation request failed.");
    return;
  }
  const data = await resp.json();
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
    const pref = avail.filter((n) => ["IN", "OUT", "VREG", "VRECT", "DRAIN"].includes(n.toUpperCase()));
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

function downloadTextFile(filename, text, mimeType = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mimeType });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function safeSlug(title) {
  return (title || "vintage_circuit").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "circuit";
}

function switchDockPane(paneId) {
  document.querySelectorAll(".dock-tab").forEach((b) => b.classList.toggle("active", b.dataset.pane === paneId));
  document.querySelectorAll(".dock-pane").forEach((p) => p.classList.toggle("active", p.id === paneId));
  if (paneId === "paneSim") {
    requestAnimationFrame(() => refreshSimPlots());
  }
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/'/g, "&#39;");
}

// --- EVENT WIRING ---

$("btnLoadSampleCV").addEventListener("click", () => {
  const sid = $("sampleSelect").value;
  if (sid) loadSample(sid, "cv", false);
});

$("btnLoadSampleRef").addEventListener("click", () => {
  const sid = $("sampleSelect").value;
  if (sid) loadSample(sid, "reference", true);
});

$("gifFileInput").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) uploadAndExtractFile(file);
  e.target.value = "";
});

const dropZone = $("gifDropZone");
dropZone.addEventListener("click", (e) => {
  if (!$("dropzoneEmpty").hidden) {
    $("gifFileInput").click();
  }
});
dropZone.addEventListener("keydown", (e) => {
  if (!$("dropzoneEmpty").hidden && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    $("gifFileInput").click();
  }
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadAndExtractFile(file);
});

document.querySelectorAll("#cvLayerTabs .seg-tab, #cvLightboxTabs .seg-tab").forEach((btn) => {
  btn.addEventListener("click", () => showCVLayer(btn.dataset.layer));
});

// Left-dock CV Inspector Zoom & Full-Screen Lightbox Controls
$("btnCvZoomOut").addEventListener("click", () => cvZoomViewer.zoomOut());
$("btnCvZoomReset").addEventListener("click", () => cvZoomViewer.reset100());
$("btnCvZoomIn").addEventListener("click", () => cvZoomViewer.zoomIn());
$("btnCvZoomFit").addEventListener("click", () => cvZoomViewer.fit());

const cvZoomDlg = $("cvZoomDialog");
function openCvLightbox() {
  const src = getLayerSrc(state.activeLayer) || getLayerSrc("original");
  const fallbackSrc = state.previews[state.activeLayer] || state.previews.original || "";
  if (!src) return;
  $("cvZoomTitle").textContent = `CV Layer Inspector — ${CV_LAYER_LABELS[state.activeLayer] || state.activeLayer}`;
  $("cvLightboxMeta").textContent = $("cvMetaStrip").textContent || "";
  const lbImg = $("cvLightboxImg");
  const sameLb = lbImg.getAttribute("src") === src && lbImg.complete && lbImg.naturalWidth > 0;
  if (!sameLb) {
    if (state.meta?.orig_width && state.meta?.orig_height) {
      const lbBadge = $("cvLightboxResBadge");
      if (lbBadge) {
        lbBadge.textContent = `Loading ${state.meta.orig_width}×${state.meta.orig_height}…`;
        lbBadge.hidden = false;
      }
    }
    lbImg.onerror = fallbackSrc && fallbackSrc !== src
      ? () => {
          lbImg.onerror = null;
          lbImg.src = fallbackSrc;
        }
      : null;
    lbImg.src = src;
  } else {
    const lbBadge = $("cvLightboxResBadge");
    if (lbBadge) {
      lbBadge.textContent = formatResolutionBadge(lbImg.naturalWidth, lbImg.naturalHeight, state.meta);
      lbBadge.hidden = false;
    }
  }
  cvZoomDlg.showModal();
  requestAnimationFrame(() => cvLightboxZoom.fit());
}

$("btnCvExpand").addEventListener("click", () => openCvLightbox());
$("btnCloseCvZoom").addEventListener("click", () => cvZoomDlg.close());
$("btnDoneCvZoom").addEventListener("click", () => cvZoomDlg.close());
$("btnLightboxZoomOut").addEventListener("click", () => cvLightboxZoom.zoomOut());
$("btnLightboxZoomReset").addEventListener("click", () => cvLightboxZoom.reset100());
$("btnLightboxZoomIn").addEventListener("click", () => cvLightboxZoom.zoomIn());
$("btnLightboxZoomFit").addEventListener("click", () => cvLightboxZoom.fit());
cvZoomDlg.addEventListener("click", (e) => {
  if (e.target === cvZoomDlg) cvZoomDlg.close();
});

window.addEventListener("keydown", (e) => {
  if (!cvZoomDlg.open) return;
  const tag = (e.target?.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable) return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "+" || e.key === "=") {
    e.preventDefault();
    cvLightboxZoom.zoomIn();
  } else if (e.key === "-" || e.key === "_") {
    e.preventDefault();
    cvLightboxZoom.zoomOut();
  } else if (e.key === "0") {
    e.preventDefault();
    cvLightboxZoom.reset100();
  }
});

$("btnDownloadVectorSvg").addEventListener("click", () => {
  if (!state.vectorSvg) return;
  const slug = safeSlug(editor.schematic.title || state.currentSampleId);
  downloadTextFile(`${slug}_vectors.svg`, state.vectorSvg, "image/svg+xml;charset=utf-8");
  showToast(`Saved ${slug}_vectors.svg!`);
});

[
  ["optThreshold", "outThreshold"],
  ["optDenoise", "outDenoise"],
  ["optMinWire", "outMinWire"],
  ["optGapBridge", "outGapBridge"],
].forEach(([inpId, outId]) => {
  $(inpId).addEventListener("input", (e) => {
    $(outId).textContent = e.target.value;
  });
});

$("btnReExtract").addEventListener("click", () => {
  if (state.uploadedFile) {
    uploadAndExtractFile(state.uploadedFile, state.activeCrop);
  } else if (state.currentSampleId) {
    loadSample(state.currentSampleId, "cv", false);
  }
});

// Interactive Subcircuit Region Cropper Dialog (Zoomable & Pannable)
const cropDlg = $("cropDialog");
const cropZoom = new CropZoomController($("cropCanvas"), {
  strokeColor: "#f5a623",
  minPixelSpan: 24,
  onZoomChange: (pct) => {
    $("btnCropZoomReset").textContent = `${pct}%`;
  },
  onModeChange: (isPan) => {
    const btn = $("btnCropPanMode");
    btn.classList.toggle("active", isPan);
    btn.setAttribute("aria-pressed", isPan ? "true" : "false");
  },
  onSelectionChange: (validRect, img, rawRect) => {
    if (rawRect && img) {
      const pw = Math.round(rawRect.w * (img.naturalWidth || img.width));
      const ph = Math.round(rawRect.h * (img.naturalHeight || img.height));
      $("cropDimsLabel").textContent = `Selection: ${pw}×${ph} px`;
    } else if (img) {
      $("cropDimsLabel").textContent = `Full sheet: ${img.naturalWidth}×${img.naturalHeight} px — drag to select a subcircuit block`;
    }
    $("btnApplyCrop").disabled = !validRect;
  },
});

$("btnCropSubcircuit").addEventListener("click", () => {
  const cropSrc = state.fullImageDataUrl || getLayerSrc("original");
  if (!state.uploadedFile || !cropSrc) return;
  $("btnApplyCrop").disabled = true;
  $("cropDimsLabel").textContent = "Drag on image to select a subcircuit block";
  const img = new Image();
  img.onload = () => {
    $("cropDimsLabel").textContent = `Full sheet: ${img.naturalWidth}×${img.naturalHeight} px · Full Scale — drag to select a subcircuit block`;
    cropDlg.showModal();
    requestAnimationFrame(() => cropZoom.setImage(img));
  };
  img.src = cropSrc;
});

$("btnCropPanMode").addEventListener("click", () => cropZoom.togglePanMode());
$("btnCropZoomOut").addEventListener("click", () => cropZoom.zoomOut());
$("btnCropZoomReset").addEventListener("click", () => cropZoom.reset100());
$("btnCropZoomIn").addEventListener("click", () => cropZoom.zoomIn());
$("btnCropZoomFit").addEventListener("click", () => cropZoom.fit());
$("btnCloseCrop").onclick = () => cropDlg.close();
$("btnCancelCrop").onclick = () => cropDlg.close();
cropDlg.addEventListener("click", (e) => {
  if (e.target === cropDlg) cropDlg.close();
});
$("btnApplyCrop").onclick = () => {
  const norm = cropZoom.getSelection();
  if (!norm || !state.uploadedFile) return;
  cropDlg.close();
  uploadAndExtractFile(state.uploadedFile, norm);
};
$("btnClearCrop").addEventListener("click", () => {
  if (state.uploadedFile) uploadAndExtractFile(state.uploadedFile, null);
});

// Canvas toolbar
document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
  btn.addEventListener("click", () => editor.setTool(btn.dataset.tool));
});
$("btnRotate").addEventListener("click", () => editor.rotateSelected());
$("btnMirror").addEventListener("click", () => editor.mirrorSelected());
$("btnDelete").addEventListener("click", () => editor.deleteSelected());
$("btnUndo").addEventListener("click", () => editor.undo());
$("btnRedo").addEventListener("click", () => editor.redo());
$("btnCanvasZoomOut").addEventListener("click", () => editor.zoomOut());
$("btnCanvasZoomReset").addEventListener("click", () => editor.resetZoom());
$("btnCanvasZoomIn").addEventListener("click", () => editor.zoomIn());
$("btnFitView").addEventListener("click", () => editor.fitToView());
$("btnClearCanvas").addEventListener("click", () => {
  editor.setSchematic(
    {
      title: "New Vintage Circuit",
      sheet_width: 880,
      sheet_height: 600,
      components: [],
      wires: [],
      junctions: [],
      labels: [],
      notes: [],
      image_transform: null,
    },
    { pushHistory: true, fit: true }
  );
  state.sim = null;
  editor.setOverlays({ dcVoltages: null });
  validateNow();
});

$("ghostOpacity").addEventListener("input", (e) => {
  const v = parseInt(e.target.value, 10);
  $("outGhost").textContent = `${v}%`;
  editor.setGhostOpacity(v / 100);
});
$("toggleDcOverlay").addEventListener("change", (e) => {
  editor.showDcOverlay = e.target.checked;
  editor.render();
});
$("toggleLightCanvas").addEventListener("change", (e) => {
  editor.lightMode = e.target.checked;
  editor.render();
});

// Right dock tabs
document.querySelectorAll(".dock-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchDockPane(btn.dataset.pane));
});

document.querySelectorAll("#simSubTabs .seg-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#simSubTabs .seg-tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".sim-view").forEach((v) => v.classList.toggle("active", v.id === btn.dataset.simtab));
    requestAnimationFrame(() => refreshSimPlots());
  });
});

$("btnValidate").addEventListener("click", () => {
  switchDockPane("paneErc");
  validateNow(true);
});
$("btnRunErcPane").addEventListener("click", () => validateNow(true));
$("btnAutoFix").addEventListener("click", () => runAutoFix());

$("btnSimulate").addEventListener("click", () => runSimulation("all"));
$("btnRunTran").addEventListener("click", () => runSimulation("all"));
$("btnRunAc").addEventListener("click", () => runSimulation("all"));

$("schTitleInput").addEventListener("change", (e) => {
  editor.schematic.title = e.target.value.trim() || "Untitled Vintage Circuit";
  scheduleValidate();
});

// Export & Code Tabs
document.querySelectorAll("#codeTabs .seg-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeCodeTab = btn.dataset.code;
    document.querySelectorAll("#codeTabs .seg-tab").forEach((b) => b.classList.toggle("active", b === btn));
    renderCodePreview();
  });
});

$("btnDownloadAsc").addEventListener("click", async () => {
  await validateNow();
  downloadTextFile(`${safeSlug(editor.schematic.title)}.asc`, state.ascText);
  showToast("Exported authentic LTspice .asc schematic!");
});

$("btnCopyCode").addEventListener("click", async () => {
  const txt = state.activeCodeTab === "asc" ? state.ascText : state.cirText;
  await navigator.clipboard.writeText(txt);
  showToast(`Copied ${state.activeCodeTab.toUpperCase()} to clipboard.`);
});

$("btnDownloadCode").addEventListener("click", () => {
  const ext = state.activeCodeTab;
  const txt = ext === "asc" ? state.ascText : state.cirText;
  downloadTextFile(`${safeSlug(editor.schematic.title)}.${ext}`, txt);
});

// Native <dialog> Import LTspice .asc
const importDlg = $("importAscDialog");
$("btnImportAsc").addEventListener("click", () => {
  $("ascPasteArea").value = "";
  importDlg.showModal();
});
$("ascFileInput").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  $("ascPasteArea").value = await f.text();
  e.target.value = "";
});
$("btnConfirmImportAsc").addEventListener("click", async () => {
  const ascText = $("ascPasteArea").value.trim();
  if (!ascText) {
    showToast("Paste or choose an LTspice .asc file first.");
    return;
  }
  const resp = await fetch("/api/import/asc", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ asc_text: ascText, title: "Imported LTspice Schematic" }),
  });
  if (!resp.ok) {
    showToast("Could not parse LTspice .asc file.");
    return;
  }
  const data = await resp.json();
  importDlg.close();
  editor.setGhostImage(null);
  applyLoadedPayload(
    {
      schematic: data.schematic,
      erc: data.erc,
      asc: data.asc,
      cir: data.cir,
      previews: {},
      preview_urls: {},
      ocr_tokens: [],
    },
    null
  );
  showToast(`Imported ${data.schematic.components.length} components from LTspice .asc!`);
});

initApp();
