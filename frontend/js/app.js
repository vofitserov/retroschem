/**
 * RetroSchem Workbench Coordinator:
 * Connects the local OpenCV GIF pipeline (`workbench_extract.js`), Interactive
 * Schematic Editor (`canvas.js`), Right-Dock Layer/ERC/Inspector UI
 * (`workbench_dock.js`), MNA Analog Simulator (`workbench_sim.js`), and
 * LTspice `.asc` Import/Export.
 */

import { api } from "./api.js?v=20261224b";
import { SchematicEditor } from "./canvas.js";
import { formatResolutionBadge } from "./layered_catalog.js?v=20261224b";
import { createWorkbenchDockController } from "./workbench_dock.js?v=20261224c";
import { createWorkbenchExtractController } from "./workbench_extract.js?v=20261224c";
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

const $ = (id) => document.getElementById(id);

function getLayerSrc(layer) {
  return state.previewUrls?.[layer] || state.previews?.[layer] || "";
}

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

// --- CANVAS & ZOOM CONTROLLERS ---

const editor = new SchematicEditor($("schematicCanvas"), {
  onChange: () => {
    scheduleValidate();
  },
  onSelect: (sel) => {
    dockCtrl.renderInspector(sel);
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
      $("cropDimsLabel").textContent = `Full sheet: ${img.naturalWidth}×${img.naturalHeight} px · Full Scale — drag to select a subcircuit block`;
    }
    $("btnApplyCrop").disabled = !validRect;
  },
});

// --- SUB-CONTROLLERS ---

const dockCtrl = createWorkbenchDockController({
  state,
  editor,
  getLayerSrc,
  onShowCVLayer: (layer, opts) => extractCtrl.showCVLayer(layer, opts),
  scheduleValidate,
  showToast,
  downloadTextFile,
  safeSlug,
});

const simCtrl = createWorkbenchSimController({
  state,
  editor,
  renderErc: (erc) => dockCtrl.renderErc(erc),
  switchDockPane,
  showToast,
});

const extractCtrl = createWorkbenchExtractController({
  state,
  editor,
  cvZoomViewer,
  cvLightboxZoom,
  cropZoom,
  dockCtrl,
  simCtrl,
  showToast,
  getLayerSrc,
  downloadTextFile,
  safeSlug,
});

// --- TOOLBAR & PALETTE ---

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

// --- ERC VALIDATION & AUTOFIX ---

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
  dockCtrl.renderErc(data.erc);
  dockCtrl.renderCodePreview();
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
    dockCtrl.renderErc(data.erc);
    dockCtrl.renderCodePreview();
    showToast(`Auto-fixed: ${data.changes.join("; ")}`);
  } else {
    showToast("No auto-fixable issues found.");
  }
}

// --- INITIALIZATION ---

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
    await extractCtrl.loadSample(requestedSample, requestedMode, requestedMode === "reference");
  } else {
    editor.render();
    $("hudToolStatus").textContent = "Ready — Upload a GIF or click Extract Sample / Load Verified";
  }
}

// --- COORDINATOR EVENT WIRING ---

// Left-dock CV Inspector & Full-Screen Lightbox Zoom Controls
$("btnCvZoomOut").addEventListener("click", () => cvZoomViewer.zoomOut());
$("btnCvZoomReset").addEventListener("click", () => cvZoomViewer.reset100());
$("btnCvZoomIn").addEventListener("click", () => cvZoomViewer.zoomIn());
$("btnCvZoomFit").addEventListener("click", () => cvZoomViewer.fit());

$("btnLightboxZoomOut").addEventListener("click", () => cvLightboxZoom.zoomOut());
$("btnLightboxZoomReset").addEventListener("click", () => cvLightboxZoom.reset100());
$("btnLightboxZoomIn").addEventListener("click", () => cvLightboxZoom.zoomIn());
$("btnLightboxZoomFit").addEventListener("click", () => cvLightboxZoom.fit());

const cvZoomDlg = $("cvZoomDialog");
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

// Crop Dialog Zoom & Pan Controls
$("btnCropPanMode").addEventListener("click", () => cropZoom.togglePanMode());
$("btnCropZoomOut").addEventListener("click", () => cropZoom.zoomOut());
$("btnCropZoomReset").addEventListener("click", () => cropZoom.reset100());
$("btnCropZoomIn").addEventListener("click", () => cropZoom.zoomIn());
$("btnCropZoomFit").addEventListener("click", () => cropZoom.fit());

// Canvas Toolbar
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
  dockCtrl.renderWorkbenchLayersPane();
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

// Right Dock Tabs, ERC & Export Controls
document.querySelectorAll(".dock-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchDockPane(btn.dataset.pane));
});

$("btnValidate").addEventListener("click", () => {
  switchDockPane("paneErc");
  validateNow(true);
});
$("btnRunErcPane").addEventListener("click", () => validateNow(true));
$("btnAutoFix").addEventListener("click", () => runAutoFix());

$("btnDownloadAsc").addEventListener("click", async () => {
  await validateNow();
  downloadTextFile(`${safeSlug(editor.schematic.title)}.asc`, state.ascText);
  showToast("Exported authentic LTspice .asc schematic!");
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
  extractCtrl.applyLoadedPayload(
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

simCtrl.wireEvents();
dockCtrl.wireEvents();
extractCtrl.wireEvents();

initApp();
