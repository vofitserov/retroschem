/**
 * RetroSchem Workbench Controller:
 * Connects the local OpenCV GIF pipeline, Interactive Schematic Editor,
 * ERC Validator, MNA Analog Simulator (DC/AC/Transient), and LTspice .asc Exporter.
 */

import { api } from "./api.js?v=20261224b";
import { SchematicEditor } from "./canvas.js";
import {
  buildDetectionCatalog,
  escapeHtml,
  formatResolutionBadge,
} from "./layered_catalog.js?v=20261224b";
import { getWorldPins } from "./symbols.js";
import { createWorkbenchSimController } from "./workbench_sim.js?v=20261224b";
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
  previews: {},            // { original, preprocessed, vectors, wires, detections, layer_* } base64 fallbacks
  previewUrls: {},         // { original, preprocessed, vectors, wires, detections, layer_* } full native-res URLs
  meta: null,
  activeLayer: "detections",
  activeDockLayer: "all_layers", // all_layers | layer_background | layer_text | layer_components | layer_lines | detections
  layerCatalog: [],
  layerSearchQuery: "",
  layerSubFilter: "all",
  layerShowAllLimit: {},
  lightboxGalleryMode: false,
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
    simCtrl.toggleProbe(net);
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
  original: "Step 1 · Original Scan",
  preprocessed: "Aux · Binarized",
  vectors: "Aux · Vectors",
  wires: "Aux · Wire Graph Overlay",
  detections: "Step 6 · Labeled Schematic",
  layer_background: "Step 4 · Neural Non-Wire Outlines (Soft-Blocked)",
  layer_text: "Step 2 · Text & OCR (Original Scan)",
  layer_text_removed: "Aux · Text-Masked YOLO Input",
  layer_components: "Step 3 · Components, Pins & Topology",
  layer_lines: "Step 5 · Wire Tracing & Nets",
};

const WB_EXEC_ORDER = ["layer_text", "layer_components", "layer_background", "layer_lines", "detections"];
function wbOrderCatalog(catalog) {
  return [...(catalog || [])].sort((a, b) => {
    const ia = WB_EXEC_ORDER.indexOf(a?.id);
    const ib = WB_EXEC_ORDER.indexOf(b?.id);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  });
}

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

const simCtrl = createWorkbenchSimController({
  state,
  editor,
  renderErc,
  switchDockPane,
  showToast,
});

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
    "res", "varres", "cap", "polcap", "varcap", "ind", "transformer", "crystal",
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
    getLayerSrc("detections") ||
    getLayerSrc("layer_background") ||
    getLayerSrc("layer_text") ||
    getLayerSrc("layer_components") ||
    getLayerSrc("layer_lines")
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

function showCVLayer(layer, { syncDock = true } = {}) {
  const lbDlg = $("cvZoomDialog");
  if (layer === "all_layers") {
    state.lightboxGalleryMode = true;
    document.querySelectorAll("#cvLightboxTabs .seg-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.layer === "all_layers");
    });
    if (lbDlg?.open) {
      $("cvZoomTitle").textContent = "CV Layer Inspector — All Steps";
      $("cvLightboxWrap").hidden = true;
      $("cvLightboxZoomToolbar").hidden = true;
      $("cvLightboxGalleryWrap").hidden = false;
      renderLightboxAllLayersGrid();
    }
    if (syncDock) {
      state.activeDockLayer = "all_layers";
      state.layerSubFilter = "all";
      renderWorkbenchLayersPane();
    }
    return;
  }

  state.lightboxGalleryMode = false;
  const validLayers = [
    "original",
    "preprocessed",
    "vectors",
    "wires",
    "detections",
    "layer_background",
    "layer_text",
    "layer_text_removed",
    "layer_components",
    "layer_lines",
  ];
  const fallbackOrder = [
    "detections",
    "layer_components",
    "vectors",
    "wires",
    "layer_lines",
    "layer_text_removed",
    "layer_text",
    "layer_background",
    "preprocessed",
    "original",
  ];
  const hasAny = validLayers.some((k) => Boolean(getLayerSrc(k)));
  let target = validLayers.includes(layer) ? layer : "detections";
  if (hasAny && !getLayerSrc(target)) {
    target = fallbackOrder.find((k) => Boolean(getLayerSrc(k))) || target;
  }
  state.activeLayer = target;
  document.querySelectorAll("#cvLayerTabs .seg-tab, #cvLightboxTabs .seg-tab").forEach((b) => {
    const l = b.dataset.layer;
    b.classList.toggle("active", l === target);
    if (l !== "all_layers") {
      b.disabled = hasAny && !getLayerSrc(l);
    }
  });

  if (syncDock) {
    if (["layer_background", "layer_text", "layer_components", "layer_lines", "detections"].includes(target)) {
      if (state.activeDockLayer !== target) {
        state.activeDockLayer = target;
        state.layerSubFilter = target === "layer_components" ? "components" : "all";
      }
      renderWorkbenchLayersPane();
    } else if (target === "layer_text_removed") {
      state.activeDockLayer = "layer_text";
      state.layerSubFilter = "all";
      renderWorkbenchLayersPane();
    } else if (target === "wires") {
      state.activeDockLayer = "layer_lines";
      state.layerSubFilter = "all";
      renderWorkbenchLayersPane();
    }
  }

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

    if (lbDlg?.open) {
      $("cvLightboxGalleryWrap").hidden = true;
      $("cvLightboxWrap").hidden = false;
      $("cvLightboxZoomToolbar").hidden = false;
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

// --- WORKBENCH DETECTION LAYERS & CONTENTS EXPLORER ---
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

function wbFormatRefDes(refdes) {
  const clean = (refdes || "").trim();
  if (!clean) return '<span class="badge-unlabeled" title="Not labeled in diagram">Unlabeled</span>';
  return `<strong>${escapeHtml(clean)}</strong>`;
}

function wbFormatType(compType) {
  const t = String(compType || "part").toLowerCase();
  const extra = t === "varres" || t === "varcap" ? " tag-var" : t === "polcap" ? " tag-plus" : "";
  return `<span class="wb-tag${extra}">${escapeHtml(t.toUpperCase())}</span>`;
}

function wbFormatBBox(bbox) {
  if (!Array.isArray(bbox) || bbox.length < 4) return "—";
  return `[${bbox.slice(0, 4).map((v) => Math.round(Number(v) || 0)).join(",")}]`;
}

function wbLayerMetricPills(layer) {
  const s = layer.summary || {};
  if (layer.id === "layer_background") {
    return [
      { label: "Tracks", value: s.dotted_tracks ?? 0, tone: "tone-teal" },
      { label: "Borders", value: s.border_segments ?? 0 },
      { label: "Soft-Blocked", value: s.dotted_pixels_masked ?? 0, tone: (s.dotted_pixels_masked ?? 0) > 0 ? "tone-amber" : "" },
      { label: "Blocks", value: s.excluded_blocks ?? 0, tone: (s.excluded_blocks ?? 0) > 0 ? "tone-purple" : "" },
    ];
  }
  if (layer.id === "layer_text") {
    const bd = s.by_direction || {};
    const vCount = (bd.V || 0) + (bd.V_DOWN || 0);
    return [
      { label: "OCR", value: s.total ?? 0, tone: "tone-teal" },
      { label: "H", value: bd.H ?? 0 },
      { label: "V", value: vCount, tone: vCount > 0 ? "tone-purple" : "" },
      { label: "Bound", value: s.used ?? 0, tone: "tone-green" },
      { label: "Unassigned", value: s.unassigned ?? 0 },
    ];
  }
  if (layer.id === "layer_components") {
    return [
      { label: "Parts", value: s.components ?? 0, tone: "tone-teal" },
      { label: "VR", value: s.varres ?? 0, tone: (s.varres ?? 0) > 0 ? "tone-teal" : "" },
      { label: "VC", value: s.varcap ?? 0, tone: (s.varcap ?? 0) > 0 ? "tone-teal" : "" },
      { label: "(+) Marks", value: s.cap_plus_marks ?? 0, tone: (s.cap_plus_marks ?? 0) > 0 ? "tone-amber" : "" },
      { label: "Suppr (+)-Junc", value: s.plus_junctions_suppressed ?? 0, tone: (s.plus_junctions_suppressed ?? 0) > 0 ? "tone-green" : "" },
      { label: "Junc", value: (s.dot_junctions ?? 0) + (s.t_junctions ?? 0) },
      { label: "Cross", value: s.plain_crossings ?? 0 },
      { label: "Ports", value: s.external_ports ?? 0, tone: (s.external_ports ?? 0) > 0 ? "tone-purple" : "" },
    ];
  }
  if (layer.id === "layer_lines") {
    return [
      { label: "Nets", value: s.nets ?? 0, tone: "tone-teal" },
      { label: "Segs", value: s.segments ?? 0 },
      { label: "Wires", value: s.wires ?? 0 },
      { label: "Dangling", value: s.dangling_endpoints ?? 0, tone: (s.dangling_endpoints ?? 0) === 0 ? "tone-green" : "tone-amber" },
    ];
  }
  return [
    { label: "Parts", value: s.total_components ?? 0, tone: "tone-teal" },
    { label: "RefDes", value: s.labeled_refdes ?? 0, tone: "tone-green" },
    { label: "Unlabeled", value: s.unlabeled_refdes ?? 0, tone: (s.unlabeled_refdes ?? 0) > 0 ? "tone-amber" : "" },
    { label: "Values", value: s.values_assigned ?? 0 },
    { label: "Part #s", value: s.part_numbers_assigned ?? 0, tone: "tone-purple" },
    { label: "Notes", value: s.notes_emitted ?? 0 },
  ];
}

function wbSubFiltersForLayer(layer) {
  if (!layer) return [];
  if (layer.id === "layer_background") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    return [
      { key: "all", label: "All", count: arr.length },
      { key: "dotted_track", label: "Dotted", count: arr.filter((i) => i.kind === "dotted_track").length },
      { key: "border_segment", label: "Borders", count: arr.filter((i) => i.kind === "border_segment").length },
      { key: "excluded_block", label: "Blocks", count: arr.filter((i) => i.kind === "excluded_block").length },
    ];
  }
  if (layer.id === "layer_text") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    const out = [
      { key: "all", label: "All", count: arr.length },
      { key: "dir:H", label: "H", count: arr.filter((i) => (i.direction || "H") === "H").length },
      { key: "dir:V", label: "V", count: arr.filter((i) => (i.direction || "H") !== "H").length },
      { key: "used", label: "Bound", count: arr.filter((i) => i.used).length },
      { key: "unused", label: "Notes", count: arr.filter((i) => !i.used).length },
    ];
    const cats = new Map();
    for (const t of arr) {
      const c = t.category || "other";
      cats.set(c, (cats.get(c) || 0) + 1);
    }
    for (const [cat, cnt] of [...cats.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4)) {
      out.push({ key: `cat:${cat}`, label: cat, count: cnt });
    }
    return out;
  }
  if (layer.id === "layer_components") {
    const obj = layer.items || {};
    return [
      { key: "components", label: "Parts", count: (obj.components || []).length },
      { key: "plus_marks", label: "(+) Marks", count: (obj.plus_marks || []).length },
      { key: "junctions", label: "Junc", count: (obj.junctions || []).length },
      { key: "crossings", label: "Cross", count: (obj.crossings || []).length },
      { key: "external_ports", label: "Ports", count: (obj.external_ports || []).length },
    ];
  }
  if (layer.id === "layer_lines") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    return [
      { key: "all", label: "All Nets", count: arr.length },
      { key: "ground", label: "GND", count: arr.filter((n) => n.is_ground).length },
      { key: "signal", label: "Signal", count: arr.filter((n) => !n.is_ground).length },
    ];
  }
  if (layer.id === "detections") {
    const obj = layer.items || {};
    const comps = obj.labeled_components || [];
    const notes = obj.notes || [];
    return [
      { key: "all", label: "All", count: comps.length },
      { key: "labeled", label: "RefDes", count: comps.filter((c) => (c.refdes || "").trim()).length },
      { key: "unlabeled", label: "Unlabeled", count: comps.filter((c) => !(c.refdes || "").trim()).length },
      { key: "notes", label: "Notes", count: notes.length },
    ];
  }
  return [];
}

function wbBuildLayerTableHtml(layer, query, subFilter, limitKey, defaultLimit = 80) {
  const q = (query || "").trim().toLowerCase();
  const showAll = Boolean(state.layerShowAllLimit[limitKey]);
  const matchAny = (fields) => !q || fields.some((f) => String(f ?? "").toLowerCase().includes(q));

  const renderTable = (headers, rows, emptyMsg) => {
    if (!rows.length) {
      return `<div class="wb-table-wrap"><table class="wb-layer-table"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody><tr><td colspan="${headers.length}" class="wb-empty-cell">${escapeHtml(emptyMsg)}</td></tr></tbody></table></div>`;
    }
    const vis = showAll ? rows : rows.slice(0, defaultLimit);
    const more =
      !showAll && rows.length > defaultLimit
        ? `<div class="wb-show-more-bar"><span>${vis.length} / ${rows.length} items</span><button type="button" class="btn btn-ghost btn-xs" data-wb-show-all="${escapeHtml(limitKey)}">Show all</button></div>`
        : "";
    return `<div class="wb-table-wrap"><table class="wb-layer-table"><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${vis.join("")}</tbody></table>${more}</div>`;
  };

  if (layer.id === "layer_background") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter && subFilter !== "all") items = items.filter((i) => i.kind === subFilter);
    items = items.filter((i) => matchAny([i.kind, i.subtype, i.orient, i.label]));
    const rows = items.map(
      (i) => `<tr>
        <td><span class="wb-tag">${escapeHtml(i.kind || "outline")}</span></td>
        <td>${escapeHtml(i.subtype || i.orient || "—")}</td>
        <td>${escapeHtml(i.label || (i.length != null ? `${Math.round(i.length)}px` : "—"))}</td>
        <td class="muted">${escapeHtml(wbFormatBBox(i.bbox))}</td>
      </tr>`
    );
    return renderTable(["Kind", "Type", "Info", "BBox"], rows, "No dotted outlines or excluded blocks.");
  }

  if (layer.id === "layer_text") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter === "dir:H") items = items.filter((t) => (t.direction || "H") === "H");
    else if (subFilter === "dir:V") items = items.filter((t) => (t.direction || "H") !== "H");
    else if (subFilter === "used") items = items.filter((t) => t.used);
    else if (subFilter === "unused") items = items.filter((t) => !t.used);
    else if (subFilter && subFilter.startsWith("cat:")) {
      const cat = subFilter.slice(4);
      items = items.filter((t) => (t.category || "other") === cat);
    }
    items = items.filter((t) => matchAny([t.text, t.raw_text, t.role, t.category, t.direction]));
    const rows = items.map((t) => {
      const dir = t.direction || "H";
      const cls = dir === "H" ? "tag-dir-h" : "tag-dir-v";
      return `<tr>
        <td><strong>${escapeHtml(t.text || "")}</strong></td>
        <td><span class="wb-tag">${escapeHtml(t.category || t.role || "text")}</span></td>
        <td><span class="wb-tag ${cls}">${escapeHtml(dir)}</span></td>
        <td>${Math.round((t.score ?? 0) * 100)}%</td>
      </tr>`;
    });
    return renderTable(["Text", "Category", "Dir", "Conf"], rows, "No OCR tokens match.");
  }

  if (layer.id === "layer_components") {
    const obj = layer.items || {};
    const tab = ["components", "plus_marks", "junctions", "crossings", "external_ports"].includes(subFilter)
      ? subFilter
      : "components";

    if (tab === "plus_marks") {
      const items = (obj.plus_marks || []).filter((pm) => matchAny([pm.refdes, pm.side, pm.comp_id]));
      const rows = items.map(
        (pm) => `<tr${pm.comp_id ? ` class="is-clickable" data-wb-focus-comp="${escapeHtml(pm.comp_id)}"` : ""}>
          <td>${wbFormatRefDes(pm.refdes)}</td>
          <td><span class="wb-tag tag-plus">+ ${escapeHtml(pm.side || "?")}</span></td>
          <td>(${Math.round(pm.x ?? 0)}, ${Math.round(pm.y ?? 0)})</td>
          <td>${Math.round((pm.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderTable(["Cap", "+ Side", "Coords", "Conf"], rows, "No capacitor (+) marks detected.");
    }
    if (tab === "junctions") {
      const items = (obj.junctions || []).filter((j) => matchAny([j.kind, j.source, j.x, j.y]));
      const rows = items.map(
        (j) => `<tr>
          <td><span class="wb-tag tag-gnd">${escapeHtml((j.kind || "dot").toUpperCase())}</span></td>
          <td>(${Math.round(j.x ?? 0)}, ${Math.round(j.y ?? 0)})</td>
          <td>${escapeHtml(j.source || "fused")}</td>
          <td>${Math.round((j.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderTable(["Kind", "Coords", "Src", "Conf"], rows, "No wire junctions detected.");
    }
    if (tab === "crossings") {
      const items = (obj.crossings || []).filter((x) => matchAny([x.kind, x.source, x.x, x.y]));
      const rows = items.map(
        (x) => `<tr>
          <td><span class="wb-tag tag-amber">CROSS</span></td>
          <td>(${Math.round(x.x ?? 0)}, ${Math.round(x.y ?? 0)})</td>
          <td>${escapeHtml(x.source || "fused")}</td>
          <td>${Math.round((x.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderTable(["Kind", "Coords", "Src", "Conf"], rows, "No crossings detected.");
    }
    if (tab === "external_ports") {
      const items = (obj.external_ports || []).filter((ep) => matchAny([ep.name, ep.pin_number, "ext_port"]));
      const rows = items.map(
        (ep) => `<tr>
          <td><strong>${escapeHtml(ep.name || ep.pin_number || "PORT")}</strong></td>
          <td><span class="wb-tag">ext_port</span></td>
          <td>pin (${Math.round(ep.x ?? 0)}, ${Math.round(ep.y ?? 0)})</td>
          <td>${Math.round((ep.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderTable(["Port", "Type", "Pin Coords", "Conf"], rows, "No external ports detected.");
    }

    const items = (obj.components || []).filter((c) =>
      matchAny([c.refdes || "unlabeled", c.type, c.value, c.part_number, c.plus_side])
    );
    const rows = items.map((c) => {
      const badges = [];
      if (c.plus_side || c.has_plus_mark) badges.push(`<span class="wb-tag tag-plus">+${escapeHtml(c.plus_side || "")}</span>`);
      if (c.variable_symbol) badges.push(`<span class="wb-tag tag-var">VAR</span>`);
      return `<tr${c.id ? ` class="is-clickable" data-wb-focus-comp="${escapeHtml(c.id)}"` : ""}>
        <td>${wbFormatRefDes(c.refdes)}</td>
        <td>${wbFormatType(c.type)}</td>
        <td>${escapeHtml(c.part_number || c.value || "—")} ${badges.join(" ")}</td>
        <td>${Math.round((c.confidence ?? 0) * 100)}%</td>
      </tr>`;
    });
    return renderTable(["RefDes", "Type", "Value / +", "Conf"], rows, "No components match.");
  }

  if (layer.id === "layer_lines") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter === "ground") items = items.filter((n) => n.is_ground);
    else if (subFilter === "signal") items = items.filter((n) => !n.is_ground);
    items = items.filter((n) =>
      matchAny([n.net_name, ...(n.connected_pins || []).map((p) => `${p.refdes || p.comp_type}.${p.pin}`)])
    );
    const rows = items.map((n) => {
      const pins = (n.connected_pins || [])
        .map((p) => {
          const own = (p.refdes || "").trim() || (p.comp_type || "PART").toUpperCase();
          return `<span class="wb-pin-chip">${escapeHtml(p.pin ? `${own}.${p.pin}` : own)}</span>`;
        })
        .join("");
      return `<tr>
        <td>${n.is_ground ? '<span class="wb-tag tag-gnd">GND</span> ' : ""}<strong>${escapeHtml(n.net_name || "NET")}</strong></td>
        <td>${n.segment_count ?? 0}</td>
        <td><div class="wb-pin-chips">${pins || '<span class="muted">—</span>'}</div></td>
      </tr>`;
    });
    return renderTable(["Net", "Segs", "Connected Pins"], rows, "No traced nets match.");
  }

  const obj = layer.items || {};
  if (subFilter === "notes") {
    const notes = (obj.notes || []).filter((n) => matchAny([n.text, n.x, n.y]));
    const rows = notes.map(
      (n) => `<tr><td><strong>${escapeHtml(n.text || "")}</strong></td><td class="muted">(${Math.round(n.x ?? 0)}, ${Math.round(n.y ?? 0)})</td></tr>`
    );
    return renderTable(["Note", "Pos"], rows, "No diagram notes.");
  }
  let comps = obj.labeled_components || [];
  if (subFilter === "labeled") comps = comps.filter((c) => (c.refdes || "").trim());
  else if (subFilter === "unlabeled") comps = comps.filter((c) => !(c.refdes || "").trim());
  comps = comps.filter((c) => matchAny([c.refdes || "unlabeled", c.type, c.value, c.part_number, c.model, c.plus_side]));
  const rows = comps.map((c) => {
    const badges = [];
    if (c.plus_side) badges.push(`<span class="wb-tag tag-plus">+${escapeHtml(c.plus_side)}</span>`);
    if (c.variable_symbol) badges.push(`<span class="wb-tag tag-var">VAR</span>`);
    return `<tr${c.id ? ` class="is-clickable" data-wb-focus-comp="${escapeHtml(c.id)}"` : ""}>
      <td>${wbFormatRefDes(c.refdes)}</td>
      <td>${wbFormatType(c.type)}</td>
      <td>${escapeHtml(c.part_number || c.value || "—")} ${badges.join(" ")}</td>
      <td>${escapeHtml(c.rotation || "R0")}</td>
    </tr>`;
  });
  return renderTable(["RefDes", "Type", "Value / Part", "Rot"], rows, "No components match.");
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
  for (const layer of wbOrderCatalog(catalog)) {
    const stepNum = layer.execution_step || (WB_EXEC_ORDER.indexOf(layer.id) + 2);
    cards.push({
      viewId: layer.id,
      previewKey: layer.preview_key || layer.id,
      badge: `STEP ${stepNum}`,
      countText: `${layer.item_count ?? 0} items`,
      title: layer.title,
      pills: wbLayerMetricPills(layer).slice(0, 4),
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
          ${cItem.pills.map((p) => `<span class="wb-metric-pill ${p.tone || ""}"><span>${escapeHtml(p.label)}</span><strong>${escapeHtml(String(p.value))}</strong></span>`).join("")}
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
      showCVLayer(cItem.viewId);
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

  const metricsEl = $("wbLayerMetricsStrip");
  const subEl = $("wbLayerSubFilters");
  const bodyEl = $("wbLayerContentsBody");
  if (!catalog.length) {
    $("wbLayerTitle").textContent = "Detection Layers & Contents";
    $("wbLayerSubtitle").textContent = "Extract or load a circuit to inspect all 5 layers.";
    metricsEl.innerHTML = "";
    subEl.hidden = true;
    bodyEl.innerHTML = '<p class="muted">No extraction loaded yet. Upload a GIF/PNG or click Extract Sample GIF to explore Layers 1–5.</p>';
    return;
  }

  if (activeKey === "all_layers") {
    const totalItems = catalog.reduce((a, l) => a + (Number(l.item_count) || 0), 0);
    $("wbLayerTitle").textContent = "Pipeline Steps (Execution Order)";
    $("wbLayerSubtitle").textContent = `${totalItems} total items across Steps 2–6 · Expand any step or click View.`;
    const l2 = catalog.find((l) => l.id === "layer_text")?.summary || {};
    const l3 = catalog.find((l) => l.id === "layer_components")?.summary || {};
    const l4 = catalog.find((l) => l.id === "layer_lines")?.summary || {};
    const l5 = catalog.find((l) => l.id === "detections")?.summary || {};
    const ov = [
      { label: "OCR", value: l2.total ?? 0, tone: "tone-teal" },
      { label: "Parts", value: l3.components ?? 0, tone: "tone-teal" },
      { label: "Cap (+)", value: l3.cap_plus_marks ?? 0, tone: (l3.cap_plus_marks ?? 0) > 0 ? "tone-amber" : "" },
      { label: "Nets", value: l4.nets ?? 0, tone: "tone-purple" },
      { label: "RefDes", value: `${l5.labeled_refdes ?? 0}/${(l5.labeled_refdes ?? 0) + (l5.unlabeled_refdes ?? 0)}`, tone: "tone-green" },
    ];
    metricsEl.innerHTML = ov
      .map((p) => `<span class="wb-metric-pill ${p.tone || ""}"><span>${escapeHtml(p.label)}</span><strong>${escapeHtml(String(p.value))}</strong></span>`)
      .join("");
    subEl.hidden = true;

    const q = state.layerSearchQuery;
    bodyEl.innerHTML = wbOrderCatalog(catalog)
      .map((layer) => {
        const stepNum = layer.execution_step || (WB_EXEC_ORDER.indexOf(layer.id) + 2);
        const pills = wbLayerMetricPills(layer)
          .map((p) => `<span class="wb-metric-pill ${p.tone || ""}"><span>${escapeHtml(p.label)}</span><strong>${escapeHtml(String(p.value))}</strong></span>`)
          .join("");
        const defSub = layer.id === "layer_components" ? "components" : "all";
        const tbl = wbBuildLayerTableHtml(layer, q, defSub, `wb_acc_${layer.id}`, 30);
        const openAttr = layer.id === "layer_components" || Boolean(q.trim()) ? " open" : "";
        return `
          <details class="wb-layer-accordion"${openAttr}>
            <summary>
              <span class="wb-acc-left">
                <span class="wb-acc-stage">STEP ${stepNum}</span>
                <span class="wb-acc-title">${escapeHtml(layer.title)}</span>
              </span>
              <span class="wb-acc-right">
                <span class="wb-tag">${layer.item_count ?? 0}</span>
                <button type="button" class="btn btn-ghost btn-xs" data-wb-preview-layer="${escapeHtml(layer.id)}">View</button>
              </span>
            </summary>
            <div class="wb-acc-body">
              <div class="wb-metrics-strip">${pills}</div>
              ${tbl}
            </div>
          </details>
        `;
      })
      .join("");
    wireWorkbenchLayerInteractions(bodyEl);
    return;
  }

  const layer = catalog.find((l) => l.id === activeKey) || catalog[0];
  const stepNum = layer.execution_step || (WB_EXEC_ORDER.indexOf(layer.id) + 2);
  $("wbLayerTitle").textContent = `Step ${stepNum} · ${layer.title}`;
  $("wbLayerSubtitle").textContent = layer.description || `${layer.item_count ?? 0} items detected in this step.`;
  metricsEl.innerHTML = wbLayerMetricPills(layer)
    .map((p) => `<span class="wb-metric-pill ${p.tone || ""}"><span>${escapeHtml(p.label)}</span><strong>${escapeHtml(String(p.value))}</strong></span>`)
    .join("");

  const subFilters = wbSubFiltersForLayer(layer);
  if (subFilters.length) {
    if (!subFilters.some((sf) => sf.key === state.layerSubFilter)) {
      state.layerSubFilter = subFilters[0].key;
    }
    subEl.hidden = false;
    subEl.innerHTML = subFilters
      .map(
        (sf) => `<button type="button" class="wb-subfilter-btn${sf.key === state.layerSubFilter ? " active" : ""}" data-wb-subfilter="${escapeHtml(sf.key)}">${escapeHtml(sf.label)} <span>${sf.count}</span></button>`
      )
      .join("");
    subEl.querySelectorAll(".wb-subfilter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerSubFilter = btn.dataset.wbSubfilter;
        renderWorkbenchLayersPane();
      });
    });
  } else {
    subEl.hidden = true;
  }

  bodyEl.innerHTML = wbBuildLayerTableHtml(
    layer,
    state.layerSearchQuery,
    state.layerSubFilter,
    `wb_single_${layer.id}_${state.layerSubFilter}`,
    80
  );
  wireWorkbenchLayerInteractions(bodyEl);
}

function wireWorkbenchLayerInteractions(container) {
  container.querySelectorAll("[data-wb-preview-layer]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const target = btn.dataset.wbPreviewLayer;
      state.activeDockLayer = target;
      state.layerSubFilter = target === "layer_components" ? "components" : "all";
      showCVLayer(target, { syncDock: false });
      renderWorkbenchLayersPane();
    });
  });
  container.querySelectorAll("[data-wb-show-all]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.layerShowAllLimit[btn.dataset.wbShowAll] = true;
      renderWorkbenchLayersPane();
    });
  });
  container.querySelectorAll("[data-wb-focus-comp]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const comp = editor.schematic.components.find((c) => c.id === tr.dataset.wbFocusComp);
      if (!comp) return;
      editor.selected = { kind: "comp", id: comp.id };
      editor.focusPoint(comp.x, comp.y);
      renderInspector(editor.selected);
    });
  });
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
        const bboxStr = Array.isArray(pm?.bbox) ? wbFormatBBox(pm.bbox) : "—";
        return `
          <div class="polarity-card">
            <div class="polarity-card-head">
              <span>Capacitor (+) Polarity Metadata</span>
              <span class="wb-tag tag-plus">+ ${escapeHtml(String(side))}</span>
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

// --- API CALLS ---

async function initApp() {
  const [libRes, samRes] = await Promise.all([api.library(), api.workbench.samples()]);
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

  showToast(mode === "cv" ? "Running local OpenCV + RapidOCR on vintage GIF..." : "Loading verified vintage schematic & GIF...");
  let data;
  try {
    data = await api.workbench.loadSample(sampleId, {
      mode,
      threshold_offset: opts.threshold_offset,
      denoise_strength: opts.denoise_strength,
      min_wire_length: opts.min_wire_length,
      gap_bridge: opts.gap_bridge,
      auto_deskew: opts.auto_deskew,
      enable_ocr: opts.enable_ocr,
    });
  } catch {
    showToast("Failed to load sample circuit.");
    return;
  }
  applyLoadedPayload(data, sampleId);
  $("btnReExtract").disabled = false;
  $("btnDownloadSampleGif").hidden = false;
  $("btnDownloadSampleGif").href = api.workbench.sampleGifUrl(sampleId);
  $("btnDownloadSampleGif").download = `${sampleId}.gif`;

  simCtrl.setRecommendedProbes(data.recommended_probes, data.tran_stop_ms);
  if (autoSim) {
    await simCtrl.runSimulation();
  } else {
    simCtrl.renderProbeChips();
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

  showToast(cropRect ? `Extracting cropped subcircuit from ${file.name}...` : `Running local OpenCV + OCR on ${file.name}...`);
  let data;
  try {
    data = await api.workbench.extract(file, { options: opts, crop: cropRect });
  } catch (err) {
    showToast(err?.message || "Extraction failed.");
    return;
  }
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
  renderOcrTokens(data.ocr_tokens || []);
  state.erc = data.erc || null;
  state.layerCatalog = buildWorkbenchDetectionCatalog(data);
  state.layerSearchQuery = "";
  state.layerSubFilter = "all";
  state.layerShowAllLimit = {};
  if ($("wbLayerSearchInput")) $("wbLayerSearchInput").value = "";

  setCVPreviews(data.previews, data.meta, data.gif_b64, state.vectorSummary, data.preview_urls);
  if (!state.fullImageDataUrl && data.preview_urls?.original) {
    state.fullImageDataUrl = data.preview_urls.original;
  }
  renderWorkbenchLayersPane();
  state.ascText = data.asc || "";
  state.cirText = data.cir || "";
  simCtrl.resetSim();
  renderErc(data.erc);
  renderCodePreview();
  renderInspector(null);

  // Pick default probes if none set
  simCtrl.applyDefaultProbes(data.erc?.nets, sampleId);
}

function scheduleValidate() {
  clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(() => validateNow(), 220);
}

async function validateNow(showNotice = false) {
  let data;
  try {
    data = await api.workbench.validate(editor.schematic);
  } catch {
    return;
  }
  state.ascText = data.asc;
  state.cirText = data.cir;
  renderErc(data.erc);
  renderCodePreview();
  simCtrl.renderProbeChips();
  if (showNotice) {
    showToast(
      data.erc.valid
        ? `ERC passed (${data.erc.warning_count} warnings).`
        : `ERC found ${data.erc.error_count} error(s) and ${data.erc.warning_count} warning(s).`
    );
  }
}

async function runAutoFix() {
  let data;
  try {
    data = await api.workbench.autofix(editor.schematic);
  } catch {
    return;
  }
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
    requestAnimationFrame(() => simCtrl.refreshSimPlots());
  }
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
function openCvLightbox(initialLayer = null) {
  $("cvLightboxMeta").textContent = $("cvMetaStrip").textContent || "";
  if (initialLayer === "all_layers") {
    cvZoomDlg.showModal();
    showCVLayer("all_layers");
    return;
  }
  const target = initialLayer || state.activeLayer;
  const src = getLayerSrc(target) || getLayerSrc("original");
  if (!src && !state.layerCatalog.length) return;
  cvZoomDlg.showModal();
  showCVLayer(target);
}

$("btnCvAllLayers").addEventListener("click", () => openCvLightbox("all_layers"));
$("btnOpenAllLayersModal").addEventListener("click", () => openCvLightbox("all_layers"));
$("btnCvExpand").addEventListener("click", () => openCvLightbox());

document.querySelectorAll("#wbLayerDockTabs .seg-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.dockLayer;
    state.activeDockLayer = target;
    state.layerSubFilter = target === "layer_components" ? "components" : "all";
    if (target !== "all_layers") {
      showCVLayer(target, { syncDock: false });
    }
    renderWorkbenchLayersPane();
  });
});

$("wbLayerSearchInput").addEventListener("input", (e) => {
  state.layerSearchQuery = e.target.value || "";
  renderWorkbenchLayersPane();
});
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
  if (!cvZoomDlg.open || state.lightboxGalleryMode) return;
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
  state.layerCatalog = [];
  renderWorkbenchLayersPane();
  simCtrl.resetSim();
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

simCtrl.wireEvents();

$("btnValidate").addEventListener("click", () => {
  switchDockPane("paneErc");
  validateNow(true);
});
$("btnRunErcPane").addEventListener("click", () => validateNow(true));
$("btnAutoFix").addEventListener("click", () => runAutoFix());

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
  let data;
  try {
    data = await api.workbench.importAsc({ ascText, title: "Imported LTspice Schematic" });
  } catch {
    showToast("Could not parse LTspice .asc file.");
    return;
  }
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
