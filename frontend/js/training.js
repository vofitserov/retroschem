/**
 * RetroSchem Real-Schematic Training Data Explorer
 * - Summary KPIs & clickable dataset quick-filters
 * - URL-synced multi-facet filter bar + debounced search + pagination
 * - Native <dialog> Full-Viewport Split Interactive Label Inspector:
 *   - GPU-accelerated zoom/pan stage (25%..800% + Fit) with pixel-aligned SVG vector overlays
 *   - Layer modes: YOLO-Pose, Gemini Audited, External Ports, Pass 1 PNG, Pass 2 PNG
 *   - Overlay toggles, clickable per-class color legend chips, bidirectional hover/click sync
 *   - Metadata, Gemini audit diff badges, searchable table, collapsible raw YOLO .txt copy
 */

import { createLayeredConversionViewer } from "./layered_viewer.js?v=20261223f";

const SVG_NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

const NUM_FMT = new Intl.NumberFormat();
const DEFAULT_STAGE_HUD_TEXT = "Hover or click any box or port · Drag to pan · Scroll to zoom";

const CLASS_COLORS = Object.freeze({
  res: "#38bdf8",
  cap: "#2dd4bf",
  polcap: "#06b6d4",
  ind: "#a78bfa",
  transformer: "#c084fc",
  antenna: "#f472b6",
  diode: "#fb923c",
  zener: "#f59e0b",
  npn: "#f43f5e",
  pnp: "#e879f9",
  njf: "#ec4899",
  pjf: "#d946ef",
  nmos: "#fb7185",
  pmos: "#e11d48",
  opamp: "#facc15",
  ic: "#6366f1",
  voltage: "#ef4444",
  gnd: "#4ade80",
  junction: "#22c55e",
  crossing: "#ef4444",
  varres: "#22d3ee",
  varcap: "#14b8a6",
  cap_plus: "#f59e0b",
  ext_port: "#f5a623",
  ic_pin: "#818cf8",
  potentiometer: "#0ea5e9",
  trimmer: "#2dd4bf",
  switch: "#fbbf24",
  relay: "#a855f7",
  fuse: "#f87171",
  crystal: "#34d399",
  filter: "#818cf8",
  ceramic_filter: "#818cf8",
  led: "#fb923c",
  lamp: "#fde047",
  connector: "#f472b6",
  jack: "#f472b6",
  speaker: "#c084fc",
  meter: "#38bdf8",
  tube: "#fb7185",
  battery: "#ef4444",
  // OCR token & 5-class text detector categories
  refdes: "#38bdf8",
  value: "#34d399",
  part_number: "#f59e0b",
  voltage: "#f43f5e",
  pin: "#c084fc",
  label: "#2dd4bf",
  text_h: "#38bdf8",
  text_v: "#f59e0b",
  text_sub_h: "#34d399",
  text_sub_v: "#f472b6",
  text_prose: "#94a3b8",
  other: "#94a3b8",
});

const YOLO_CLASSES = Object.freeze([
  "res",
  "cap",
  "polcap",
  "ind",
  "transformer",
  "antenna",
  "diode",
  "zener",
  "npn",
  "pnp",
  "njf",
  "pjf",
  "nmos",
  "pmos",
  "opamp",
  "ic",
  "voltage",
  "gnd",
  "junction",
  "crossing",
  "varres",
  "varcap",
  "cap_plus",
  "ext_port",
  "ic_pin",
  "crystal",
]);

const YOLO_PIN_NAMES = Object.freeze({
  gnd: ["gnd"],
  antenna: ["p0"],
  ext_port: ["pin"],
  ic_pin: ["pin", "exit"],
  junction: ["center"],
  crossing: ["center"],
  cap_plus: ["center"],
  res: ["p0", "p1"],
  varres: ["p0", "p1", "W"],
  cap: ["p0", "p1"],
  varcap: ["p0", "p1"],
  polcap: ["pos", "neg"],
  ind: ["p0", "p1", "tap1", "tap2"],
  crystal: ["p0", "p1", "gnd"],
  diode: ["anode", "cathode"],
  zener: ["anode", "cathode"],
  voltage: ["pos", "neg"],
  npn: ["B", "C", "E"],
  pnp: ["B", "C", "E"],
  njf: ["G", "D", "S"],
  pjf: ["G", "D", "S"],
  nmos: ["G", "D", "S"],
  pmos: ["G", "D", "S"],
  opamp: ["in_pos", "in_neg", "out"],
  transformer: ["pri1", "pri2", "sec1", "sec2"],
  ic: ["p0", "p1", "p2", "p3"],
});

const GEMINI_CLASSES = Object.freeze([
  ...YOLO_CLASSES,
  "varres",
  "varcap",
  "potentiometer",
  "trimmer",
  "switch",
  "relay",
  "fuse",
  "crystal",
  "filter",
  "ceramic_filter",
  "led",
  "lamp",
  "connector",
  "jack",
  "speaker",
  "meter",
  "tube",
  "triac",
  "scr",
  "varactor",
  "thermistor",
  "photoresistor",
  "optocoupler",
  "testpoint",
  "battery",
  "unknown",
]);

const EDGE_SIDES = Object.freeze(["L", "R", "T", "B", "BOARD", "LEFT", "RIGHT", "TOP", "BOTTOM"]);
const PORT_KINDS = Object.freeze(["terminal_post", "boundary_wire", "module_pin", "connector_pin"]);

const RESIZE_HANDLES = Object.freeze([
  { id: "nw", fx: 0, fy: 0, cursor: "nwse-resize" },
  { id: "n", fx: 0.5, fy: 0, cursor: "ns-resize" },
  { id: "ne", fx: 1, fy: 0, cursor: "nesw-resize" },
  { id: "e", fx: 1, fy: 0.5, cursor: "ew-resize" },
  { id: "se", fx: 1, fy: 1, cursor: "nwse-resize" },
  { id: "s", fx: 0.5, fy: 1, cursor: "ns-resize" },
  { id: "sw", fx: 0, fy: 1, cursor: "nesw-resize" },
  { id: "w", fx: 0, fy: 0.5, cursor: "ew-resize" },
]);

const EXT_PORT_COLOR = CLASS_COLORS.ext_port;

const KIND_LABELS = Object.freeze({
  circuit: "Circuit",
  hard_negative: "Hard Negative",
  external_ports: "External Ports",
  ocr_text: "OCR Text",
  synth_circuit: "Synthetic Circuit",
  synth_text: "Synthetic Text",
});

const SPLIT_LABELS = Object.freeze({
  train: "Train",
  val: "Val",
  eval: "Eval",
});

const TASK_LABELS = Object.freeze({
  pose: "26-Class Pose",
  ocr: "OCR GT",
  external_ports: "External Ports",
  text_det: "5-Class Text",
});

function shortModelLabel(brandName, modelName) {
  if (!modelName) return "";
  const m = String(modelName).trim();
  const b = String(brandName || "").trim();
  if (!m || m.toLowerCase() === b.toLowerCase()) return "";
  if (b && m.toLowerCase().startsWith(b.toLowerCase() + " ")) {
    return m.slice(b.length).trim();
  }
  return m.replace(/^Synthetic\s+/i, "");
}

function classColor(cls) {
  return CLASS_COLORS[String(cls || "").toLowerCase()] || "#60a5fa";
}

// Unified external port color — all external ports share one consistent component color
// regardless of which board/module edge they sit on.
function edgeColor(_side) {
  return EXT_PORT_COLOR;
}

function formatKind(kind) {
  if (!kind) return "—";
  return KIND_LABELS[kind] || kind.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function formatSplit(split) {
  if (!split) return "—";
  return SPLIT_LABELS[split] || split.toUpperCase();
}

function brandBadgeClass(brand) {
  const b = String(brand || "").toLowerCase();
  if (b.includes("pioneer")) return "badge-brand-pioneer";
  if (b.includes("yamaha")) return "badge-brand-yamaha";
  if (b.includes("toshiba")) return "badge-brand-toshiba";
  return "badge-brand-other";
}

function basename(path) {
  if (!path) return "—";
  const parts = String(path).split("/");
  return parts[parts.length - 1] || path;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------

const state = {
  summary: null,
  filters: {
    origin: "real", // "real" | "synthetic" | "all"
    dataset: "",
    brand: "",
    model: "",
    split: "",
    kind: "",
    cls: "",
    q: "",
    page: 1,
    page_size: 24,
  },
  total: 0,
  pages: 1,
  items: [],
  itemsAbort: null,
  detailAbort: null,
  detailCache: new Map(),

  // Inspector state
  currentIndex: -1,
  activeItemId: null,
  currentDetail: null,
  activeWorkspace: "labels", // "labels" | "layers"
  lastLayeredView: "schematic", // Remembered view tab across Prev/Next stepping
  layersCache: new Map(), // item_id -> GET .../layers payload
  layersAbort: null,
  symbolLib: null,
  symbolLibPromise: null,
  activeMode: "yolo", // "yolo" | "gemini" | "ports" | "pass1" | "pass2"
  overlays: {
    boxes: true,
    keypoints: true,
    tags: true,
    junctions: true,
  },
  hiddenClasses: new Set(),
  hoveredIdx: null,
  selectedIdx: null,
  tableSearch: "",
  tableClass: "",
  lastOpenerEl: null,
  spacePan: false,

  // Interactive label editor state
  editor: {
    active: false,
    tool: "select", // "select" | "draw" | "place-kp"
    drawClass: "res",
    placingKpSlot: null,
    dirty: false,
    saving: false,
    modifiedLayers: new Set(),
    draft: null,
    undoStack: [],
    redoStack: [],
    drag: null,
    suppressClickOnce: false,
  },
};

let toastTimer = null;
function showToast(msg, ms = 2800, isError = false) {
  const node = $("toast");
  node.textContent = msg;
  node.classList.toggle("toast-error", Boolean(isError));
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    node.hidden = true;
  }, ms);
}

// ---------------------------------------------------------------------------
// URL Sync Helpers
// ---------------------------------------------------------------------------

function readFiltersFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const rawOrigin = (params.get("origin") || "real").toLowerCase();
  state.filters.origin = ["real", "synthetic", "all"].includes(rawOrigin) ? rawOrigin : "real";
  state.filters.dataset = params.get("dataset") || "";
  state.filters.brand = params.get("brand") || "";
  state.filters.model = params.get("model") || "";
  state.filters.split = params.get("split") || "";
  state.filters.kind = params.get("kind") || "";
  state.filters.cls = params.get("cls") || "";
  state.filters.q = params.get("q") || "";
  const page = parseInt(params.get("page") || "1", 10);
  state.filters.page = Number.isFinite(page) && page >= 1 ? page : 1;
  const pageSize = parseInt(params.get("page_size") || "24", 10);
  state.filters.page_size = pageSize === 48 ? 48 : 24;
  return {
    itemId: params.get("item") || "",
    workspace: params.get("workspace") === "layers" ? "layers" : "labels",
  };
}

function writeFiltersToUrl(openItemId = null) {
  const params = new URLSearchParams();
  if (state.filters.origin && state.filters.origin !== "real") {
    params.set("origin", state.filters.origin);
  }
  if (state.filters.dataset) params.set("dataset", state.filters.dataset);
  if (state.filters.brand) params.set("brand", state.filters.brand);
  if (state.filters.model) params.set("model", state.filters.model);
  if (state.filters.split) params.set("split", state.filters.split);
  if (state.filters.kind) params.set("kind", state.filters.kind);
  if (state.filters.cls) params.set("cls", state.filters.cls);
  if (state.filters.q) params.set("q", state.filters.q);
  if (state.filters.page > 1) params.set("page", String(state.filters.page));
  if (state.filters.page_size !== 24) params.set("page_size", String(state.filters.page_size));
  const itemId =
    openItemId !== null
      ? openItemId
      : $("inspectorDialog").open
      ? state.activeItemId || state.currentDetail?.item_id
      : "";
  if (itemId) {
    params.set("item", itemId);
    if (state.activeWorkspace === "layers") {
      params.set("workspace", "layers");
    }
  }
  const qs = params.toString();
  const nextUrl = qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
  window.history.replaceState(null, "", nextUrl);
}

function populateModelSelectForCurrentBrand() {
  const models = state.summary?.models || [];
  const filteredModels = state.filters.brand
    ? models.filter((m) => m.brand === state.filters.brand)
    : models;
  populateSelect(
    $("filterModel"),
    state.filters.origin === "synthetic" ? "All Subtypes" : "All Models",
    filteredModels.map((m) => ({
      value: m.id,
      label: `${m.name} (${NUM_FMT.format(m.count || 0)})`,
    }))
  );
  if (state.filters.model && !filteredModels.some((m) => m.id === state.filters.model)) {
    state.filters.model = "";
  }
  $("filterModel").value = state.filters.model;
}

function syncFilterControls() {
  // Sync Origin scope tabs
  for (const tab of $("originTabs").querySelectorAll(".origin-tab")) {
    const active = tab.dataset.origin === state.filters.origin;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  }

  $("filterSearch").value = state.filters.q;
  $("filterDataset").value = state.filters.dataset;
  $("filterBrand").value = state.filters.brand;
  populateModelSelectForCurrentBrand();
  $("filterSplit").value = state.filters.split;
  $("filterKind").value = state.filters.kind;
  $("filterClass").value = state.filters.cls;
  $("pageSizeSelect").value = String(state.filters.page_size);

  const hasActive = Boolean(
    state.filters.dataset ||
    state.filters.brand ||
    state.filters.model ||
    state.filters.split ||
    state.filters.kind ||
    state.filters.cls ||
    state.filters.q.trim()
  );
  $("btnResetFilters").disabled = !hasActive;

  // Sync Brand Explorer active states
  for (const card of $("brandExplorer").querySelectorAll(".brand-card")) {
    const isBrandActive = card.dataset.brand === state.filters.brand && state.filters.brand !== "";
    card.classList.toggle("is-active", isBrandActive);
    const hdrBtn = card.querySelector(".brand-card-header-btn");
    if (hdrBtn) hdrBtn.setAttribute("aria-pressed", isBrandActive ? "true" : "false");
  }
  for (const chip of $("brandExplorer").querySelectorAll(".model-chip")) {
    const active = chip.dataset.model === state.filters.model && state.filters.model !== "";
    chip.setAttribute("aria-pressed", active ? "true" : "false");
  }

  // Sync dataset quick-filter card active states
  for (const btn of $("datasetCards").querySelectorAll(".dataset-card")) {
    const active = btn.dataset.dataset === state.filters.dataset && state.filters.dataset !== "";
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  }

  renderActiveFilterChips();
}

function renderActiveFilterChips() {
  const wrap = $("activeFilterChips");
  wrap.textContent = "";

  const entries = [];
  if (state.filters.dataset) {
    const ds = state.summary?.datasets?.find((d) => d.id === state.filters.dataset);
    entries.push({ key: "dataset", label: `Dataset: ${ds ? ds.name : state.filters.dataset}` });
  }
  if (state.filters.brand) {
    const br = state.summary?.brands?.find((b) => b.id === state.filters.brand);
    entries.push({ key: "brand", label: `Brand: ${br ? br.name : state.filters.brand}` });
  }
  if (state.filters.model) {
    const md = state.summary?.models?.find((m) => m.id === state.filters.model);
    entries.push({ key: "model", label: `Model: ${md ? md.name : state.filters.model}` });
  }
  if (state.filters.split) {
    entries.push({ key: "split", label: `Split: ${formatSplit(state.filters.split)}` });
  }
  if (state.filters.kind) {
    entries.push({ key: "kind", label: `Kind: ${formatKind(state.filters.kind)}` });
  }
  if (state.filters.cls) {
    entries.push({ key: "cls", label: `Class: ${state.filters.cls}` });
  }
  if (state.filters.q.trim()) {
    entries.push({ key: "q", label: `Search: "${state.filters.q.trim()}"` });
  }

  for (const { key, label } of entries) {
    const chip = el("button", "active-chip", `${label} ×`);
    chip.type = "button";
    chip.title = `Remove ${label} filter`;
    chip.addEventListener("click", () => {
      state.filters[key] = "";
      if (key === "brand") state.filters.model = "";
      state.filters.page = 1;
      syncFilterControls();
      writeFiltersToUrl();
      loadItems();
    });
    wrap.appendChild(chip);
  }
}

// ---------------------------------------------------------------------------
// Summary, Brand Explorer & Dataset Cards
// ---------------------------------------------------------------------------

async function loadSummary(originOverride = null) {
  const origin = originOverride || state.filters.origin || "real";
  try {
    const resp = await fetch(`/api/training-data/summary?origin=${encodeURIComponent(origin)}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.summary = data;
    renderSummary(data);
    syncFilterControls();
  } catch (err) {
    $("datasetCards").textContent = "";
    const msg = el("div", "state-card state-error");
    msg.style.gridColumn = "1 / -1";
    msg.appendChild(el("strong", "", "Could not load training dataset summary"));
    msg.appendChild(el("p", "muted", String(err.message || err)));
    $("datasetCards").appendChild(msg);
  }
}

async function switchOrigin(nextOrigin) {
  if (!["real", "synthetic", "all"].includes(nextOrigin) || nextOrigin === state.filters.origin) return;
  state.filters.origin = nextOrigin;
  state.filters.dataset = "";
  state.filters.brand = "";
  state.filters.model = "";
  state.filters.kind = "";
  state.filters.split = "";
  state.filters.page = 1;
  syncFilterControls();
  writeFiltersToUrl();
  await Promise.all([loadSummary(nextOrigin), loadItems()]);
}

async function refreshCatalogFromServer() {
  const btn = $("btnRefreshCatalog");
  btn.disabled = true;
  btn.textContent = "Refreshing…";
  try {
    const resp = await fetch("/api/training-data/catalog/refresh", { method: "POST" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.detailCache.clear();
    await Promise.all([loadSummary(state.filters.origin), loadItems()]);
    showToast("Training catalog rebuilt from disk", 2600);
  } catch (err) {
    showToast(`Catalog refresh failed: ${err.message || err}`, 3600, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "↻ Refresh Catalog";
  }
}

function populateSelect(selectEl, defaultLabel, options) {
  const prevValue = selectEl.value;
  selectEl.textContent = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = defaultLabel;
  selectEl.appendChild(def);

  for (const opt of options) {
    const o = document.createElement("option");
    o.value = opt.value;
    o.textContent = opt.label;
    selectEl.appendChild(o);
  }
  if (prevValue) selectEl.value = prevValue;
}

function brandCardAccentClass(brandId, origin) {
  if (origin === "synthetic" || brandId === "gemini_ic" || brandId === "synthetic") return "brand-synth";
  if (brandId === "pioneer") return "brand-pioneer";
  if (brandId === "yamaha") return "brand-yamaha";
  if (brandId === "toshiba") return "brand-toshiba";
  return "";
}

function renderBrandExplorer(brands) {
  const wrap = $("brandExplorer");
  wrap.textContent = "";
  if (!brands || !brands.length) {
    wrap.appendChild(el("p", "muted", "No brands in current scope."));
    return;
  }

  for (const br of brands) {
    const card = el("div", `brand-card ${brandCardAccentClass(br.id, br.origin)}`);
    card.dataset.brand = br.id;
    const isBrandActive = state.filters.brand === br.id;
    card.classList.toggle("is-active", isBrandActive);

    const hdrBtn = el("button", "brand-card-header-btn");
    hdrBtn.type = "button";
    hdrBtn.setAttribute("aria-pressed", isBrandActive ? "true" : "false");

    const titleWrap = el("span", "brand-card-title-wrap");
    titleWrap.appendChild(el("span", "brand-card-name", br.name || br.id));
    if (br.origin === "synthetic") {
      titleWrap.appendChild(el("span", "split-mini-pill origin-pill-synth", "Synthetic"));
    } else if (state.filters.origin === "all") {
      titleWrap.appendChild(el("span", "split-mini-pill origin-pill-real", "Real"));
    }
    hdrBtn.appendChild(titleWrap);
    hdrBtn.appendChild(el("span", "brand-card-count tabular-nums", `${NUM_FMT.format(br.count || 0)} tiles`));

    hdrBtn.addEventListener("click", () => {
      if (state.filters.brand === br.id && !state.filters.model) {
        state.filters.brand = "";
      } else {
        state.filters.brand = br.id;
        state.filters.model = "";
      }
      state.filters.page = 1;
      syncFilterControls();
      writeFiltersToUrl();
      loadItems();
    });
    card.appendChild(hdrBtn);

    const models = Array.isArray(br.models) ? br.models : [];
    if (models.length > 0) {
      const chipsRow = el("div", "brand-model-chips");
      for (const m of models) {
        const chip = el("button", "model-chip");
        chip.type = "button";
        chip.dataset.model = m.id;
        chip.setAttribute("aria-pressed", state.filters.model === m.id ? "true" : "false");
        const shortName = shortModelLabel(br.name, m.name) || m.name;
        chip.appendChild(document.createTextNode(shortName));
        chip.appendChild(el("span", "model-chip-cnt tabular-nums", NUM_FMT.format(m.count || 0)));
        chip.title = `Filter by ${m.name} (${m.count} tiles)`;
        chip.addEventListener("click", () => {
          if (state.filters.model === m.id) {
            state.filters.model = "";
          } else {
            state.filters.brand = br.id;
            state.filters.model = m.id;
          }
          state.filters.page = 1;
          syncFilterControls();
          writeFiltersToUrl();
          loadItems();
        });
        chipsRow.appendChild(chip);
      }
      card.appendChild(chipsRow);
    }

    wrap.appendChild(card);
  }
}

function renderSummary(data) {
  const origins = data.origins || {};
  $("originCountReal").textContent = NUM_FMT.format(origins.real ?? 0);
  $("originCountSynthetic").textContent = NUM_FMT.format(origins.synthetic ?? 0);
  $("originCountAll").textContent = NUM_FMT.format(origins.all ?? data.total_tiles ?? 0);
  $("navTotalTiles").textContent = NUM_FMT.format(origins.all ?? data.total_tiles ?? 0);

  // Scope-aware headings & KPI copy
  const scope = data.origin || state.filters.origin || "real";
  if (scope === "synthetic") {
    $("heroEyebrow").textContent = "Synthetically Generated Datasets · Separated from Real Vintage Scans";
    $("heroSubtitle").textContent =
      "Inspect programmatically synthesized 26-class schematic scenes, crystal/bridge specialists, 5-class YOLO-Text tiles, and Gemini AI-generated DIP/SIP IC tiles — kept strictly isolated from real schematics.";
    $("kpiTotalLabel").textContent = "Synthetic Tiles";
    $("kpiTotalSub").textContent = "Procedural + Gemini AI generated";
    $("brandExplorerHeading").textContent = "Synthetic Generators & Subtypes";
    $("brandExplorerHint").textContent = "Click a synthetic source or specialist subtype to filter";
    $("datasetCardsHeading").textContent = "Synthetic Datasets";
  } else if (scope === "all") {
    $("heroEyebrow").textContent = "Unified Training Data Catalog · Real Schematics + Synthetic Datasets";
    $("heroSubtitle").textContent =
      "Viewing the combined catalog across all real vintage receiver schematics and synthetically generated datasets. Switch to Real Schematics or Synthetic Datasets above to isolate either source.";
    $("kpiTotalLabel").textContent = "All Catalog Tiles";
    $("kpiTotalSub").textContent = `${NUM_FMT.format(origins.real ?? 0)} real + ${NUM_FMT.format(origins.synthetic ?? 0)} synthetic`;
    $("brandExplorerHeading").textContent = "Brands & Synthetic Sources";
    $("brandExplorerHint").textContent = "Real receiver brands and synthetic generators labeled separately";
    $("datasetCardsHeading").textContent = "All Datasets (Real & Synthetic)";
  } else {
    $("heroEyebrow").textContent = "Real Vintage Service Manuals · 14 Schematics · Pioneer · Yamaha · Toshiba";
    $("heroSubtitle").textContent =
      "Browse every labeled real-schematic training tile across Pioneer, Yamaha, and Toshiba models, with synthetically generated datasets kept cleanly separate. Open any tile to inspect YOLO-Pose keypoints, Gemini audits, OCR text boxes, external ports, or the step-by-step live conversion pipeline.";
    $("kpiTotalLabel").textContent = "Real Schematic Tiles";
    $("kpiTotalSub").textContent = "Train, val & held-out eval";
    $("brandExplorerHeading").textContent = "Explore by Brand & Receiver Model";
    $("brandExplorerHint").textContent = "Click a brand or specific receiver model to filter tiles";
    $("datasetCardsHeading").textContent = "Real-Schematic Datasets";
  }

  $("kpiTotalTiles").textContent = NUM_FMT.format(data.total_tiles || 0);
  $("kpiYoloLabels").textContent = NUM_FMT.format(data.total_yolo_labels || 0);
  $("kpiOcrTexts").textContent = NUM_FMT.format(data.total_ocr_texts || 0);
  $("kpiGeminiObjects").textContent = NUM_FMT.format(data.total_gemini_objects || 0);
  $("kpiExternalPorts").textContent = NUM_FMT.format(data.total_external_ports || 0);

  // Brand & Model Explorer
  renderBrandExplorer(data.brands || []);

  // Dataset quick-filter cards
  const cardsWrap = $("datasetCards");
  cardsWrap.textContent = "";
  for (const ds of data.datasets || []) {
    const btn = el("button", "dataset-card");
    btn.type = "button";
    btn.dataset.dataset = ds.id;
    btn.setAttribute("aria-pressed", state.filters.dataset === ds.id ? "true" : "false");

    const top = el("div", "dataset-card-top");
    top.appendChild(el("span", "dataset-card-name", ds.name || ds.id));
    top.appendChild(el("span", "dataset-card-count tabular-nums", `${NUM_FMT.format(ds.count || 0)} tiles`));
    btn.appendChild(top);

    if (ds.description) {
      btn.appendChild(el("p", "dataset-card-desc", ds.description));
    }

    const splits = el("div", "dataset-card-splits");
    if (ds.origin === "synthetic") {
      splits.appendChild(el("span", "split-mini-pill origin-pill-synth", "Synthetic"));
    } else if (scope === "all") {
      splits.appendChild(el("span", "split-mini-pill origin-pill-real", "Real"));
    }
    if (ds.task && TASK_LABELS[ds.task]) {
      splits.appendChild(el("span", "split-mini-pill", TASK_LABELS[ds.task]));
    }
    if ((ds.train || 0) > 0) {
      splits.appendChild(el("span", "split-mini-pill split-train tabular-nums", `${ds.train} train`));
    }
    if ((ds.val || 0) > 0) {
      splits.appendChild(el("span", "split-mini-pill split-val tabular-nums", `${ds.val} val`));
    }
    if ((ds.eval || 0) > 0) {
      splits.appendChild(el("span", "split-mini-pill split-eval tabular-nums", `${ds.eval} eval`));
    }
    btn.appendChild(splits);

    btn.addEventListener("click", () => {
      state.filters.dataset = state.filters.dataset === ds.id ? "" : ds.id;
      state.filters.page = 1;
      syncFilterControls();
      writeFiltersToUrl();
      loadItems();
    });

    cardsWrap.appendChild(btn);
  }

  // Filter dropdowns
  populateSelect(
    $("filterDataset"),
    "All Datasets",
    (data.datasets || []).map((d) => ({
      value: d.id,
      label: `${d.name || d.id} (${NUM_FMT.format(d.count || 0)})`,
    }))
  );

  populateSelect(
    $("filterBrand"),
    scope === "synthetic" ? "All Generators" : "All Brands",
    (data.brands || []).map((b) => ({
      value: b.id,
      label: `${b.name || b.id} (${NUM_FMT.format(b.count || 0)})`,
    }))
  );

  populateModelSelectForCurrentBrand();

  populateSelect(
    $("filterSplit"),
    "All Splits",
    (data.splits || []).map((s) => ({
      value: s.id,
      label: `${formatSplit(s.id)} (${NUM_FMT.format(s.count || 0)})`,
    }))
  );

  populateSelect(
    $("filterKind"),
    "All Kinds",
    (data.kinds || []).map((k) => ({
      value: k.id,
      label: `${formatKind(k.id)} (${NUM_FMT.format(k.count || 0)})`,
    }))
  );

  populateSelect(
    $("filterClass"),
    "All Classes",
    (data.classes || []).map((c) => ({
      value: c.name,
      label: `${c.name} (${NUM_FMT.format(c.count || 0)})`,
    }))
  );
}

// ---------------------------------------------------------------------------
// Gallery Grid & Pagination
// ---------------------------------------------------------------------------

function renderSkeletons(count = 12) {
  const grid = $("tileGrid");
  grid.setAttribute("aria-busy", "true");
  grid.textContent = "";
  const frag = document.createDocumentFragment();
  for (let i = 0; i < count; i++) {
    const card = el("div", "tile-skeleton");
    card.setAttribute("aria-hidden", "true");
    card.appendChild(el("div", "tile-skeleton-thumb"));
    const lines = el("div", "tile-skeleton-lines");
    lines.appendChild(el("div", "skel-line w-75"));
    lines.appendChild(el("div", "skel-line w-50"));
    lines.appendChild(el("div", "skel-line w-90"));
    card.appendChild(lines);
    frag.appendChild(card);
  }
  grid.appendChild(frag);
}

async function loadItems() {
  if (state.itemsAbort) {
    state.itemsAbort.abort();
  }
  const controller = new AbortController();
  state.itemsAbort = controller;

  $("galleryError").hidden = true;
  $("galleryEmpty").hidden = true;
  renderSkeletons(Math.min(12, state.filters.page_size));

  const params = new URLSearchParams();
  if (state.filters.origin) params.set("origin", state.filters.origin);
  if (state.filters.dataset) params.set("dataset", state.filters.dataset);
  if (state.filters.brand) params.set("brand", state.filters.brand);
  if (state.filters.model) params.set("model", state.filters.model);
  if (state.filters.split) params.set("split", state.filters.split);
  if (state.filters.kind) params.set("kind", state.filters.kind);
  if (state.filters.cls) params.set("cls", state.filters.cls);
  if (state.filters.q.trim()) params.set("q", state.filters.q.trim());
  params.set("page", String(state.filters.page));
  params.set("page_size", String(state.filters.page_size));

  try {
    const resp = await fetch(`/api/training-data/items?${params.toString()}`, {
      signal: controller.signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    state.total = data.total || 0;
    state.pages = Math.max(1, data.pages || 1);
    state.filters.page = data.page || 1;
    state.items = Array.isArray(data.items) ? data.items : [];

    renderGallery();
    renderPagination();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    $("tileGrid").textContent = "";
    $("tileGrid").setAttribute("aria-busy", "false");
    $("paginationBar").hidden = true;
    $("galleryErrorMsg").textContent = `Request failed: ${err.message || err}`;
    $("galleryError").hidden = false;
    $("resultsStatus").textContent = "Failed to load tiles.";
  }
}

function renderGallery() {
  const grid = $("tileGrid");
  grid.textContent = "";
  grid.setAttribute("aria-busy", "false");

  if (!state.items.length) {
    $("galleryEmpty").hidden = false;
    $("paginationBar").hidden = true;
    $("resultsStatus").textContent = "0 matching tiles";
    return;
  }

  $("galleryEmpty").hidden = true;
  const start = (state.filters.page - 1) * state.filters.page_size + 1;
  const end = Math.min(state.total, start + state.items.length - 1);
  $("resultsStatus").textContent = `Showing ${NUM_FMT.format(start)}–${NUM_FMT.format(end)} of ${NUM_FMT.format(state.total)} tiles`;

  const frag = document.createDocumentFragment();
  state.items.forEach((item, idx) => {
    frag.appendChild(buildTileCard(item, idx));
  });
  grid.appendChild(frag);
}

function buildTileCard(item, index) {
  const article = el("article", "tile-card");
  const btn = el("button", "tile-card-btn");
  btn.type = "button";
  btn.setAttribute("aria-label", `Inspect ${item.tile_id}, ${item.brand_name || item.brand || ""}, ${item.label_count || 0} labels`);

  // Thumbnail stage
  const thumbWrap = el("div", "tile-thumb-wrap");
  const img = document.createElement("img");
  img.src = item.thumb_url || item.image_url || "";
  img.alt = `${item.brand_name || "Schematic"} tile ${item.tile_id}`;
  img.loading = "lazy";
  img.decoding = "async";
  img.addEventListener("error", () => {
    if (item.image_url && img.src !== item.image_url && !img.dataset.fallbackTried) {
      img.dataset.fallbackTried = "1";
      img.src = item.image_url;
    }
  });
  thumbWrap.appendChild(img);

  // Top badges overlay
  const topOverlay = el("div", "thumb-overlay-top");
  const leftBadges = el("div", "thumb-badges-left");
  if (item.brand_name || item.brand) {
    leftBadges.appendChild(el("span", `badge ${brandBadgeClass(item.brand)}`, item.brand_name || item.brand));
  }
  const shortModel = shortModelLabel(item.brand_name, item.model_name);
  if (shortModel) {
    leftBadges.appendChild(el("span", "badge badge-model-mini", shortModel));
  }
  topOverlay.appendChild(leftBadges);

  const rightBadges = el("div", "thumb-badges-right");
  if (item.origin === "synthetic" && state.filters.origin === "all") {
    rightBadges.appendChild(el("span", "badge badge-origin-synth", "Synth"));
  }
  if (item.split) {
    const splitCls =
      item.split === "eval"
        ? "badge-split-eval"
        : item.split === "val"
          ? "badge-split-val"
          : "badge-split-train";
    rightBadges.appendChild(el("span", `badge ${splitCls}`, formatSplit(item.split)));
  }
  if (item.kind === "hard_negative") {
    rightBadges.appendChild(el("span", "badge badge-kind-hn", "Hard Neg"));
  } else if (item.kind === "external_ports") {
    rightBadges.appendChild(el("span", "badge badge-kind-ports", "Ext Ports"));
  } else if (item.kind === "ocr_text" || item.kind === "synth_text") {
    rightBadges.appendChild(el("span", "badge badge-kind-ocr", item.kind === "synth_text" ? "5-Cls Text" : "OCR"));
  }
  if (item.has_backup) {
    rightBadges.appendChild(el("span", "badge badge-edited", "Edited"));
  }
  topOverlay.appendChild(rightBadges);
  thumbWrap.appendChild(topOverlay);

  // Bottom badges overlay
  const botOverlay = el("div", "thumb-overlay-bottom");
  let countText = "";
  if (item.kind === "external_ports" || ((item.external_port_count || 0) > 0 && (item.yolo_label_count || 0) === 0)) {
    const pCount = item.external_port_count || item.label_count || 0;
    countText = `${pCount} port${pCount === 1 ? "" : "s"}`;
  } else if (item.kind === "hard_negative" && (item.label_count || 0) === 0) {
    countText = "0 labels (HN)";
  } else if ((item.yolo_label_count || 0) === 0 && (item.ocr_text_count || 0) > 0) {
    const oCount = item.ocr_text_count || 0;
    countText = `${oCount} text box${oCount === 1 ? "" : "es"}`;
  } else {
    const lCount = item.yolo_label_count ?? item.label_count ?? 0;
    countText = `${lCount} label${lCount === 1 ? "" : "s"}`;
  }
  botOverlay.appendChild(el("span", "badge badge-count tabular-nums", countText));

  if (item.width && item.height) {
    botOverlay.appendChild(el("span", "badge badge-res tabular-nums", `${item.width}×${item.height}`));
  }
  thumbWrap.appendChild(botOverlay);
  btn.appendChild(thumbWrap);

  // Card body
  const body = el("div", "tile-body");
  const titleRow = el("div", "tile-title-row");
  const title = el("h3", "tile-title", item.tile_id);
  title.title = item.tile_id;
  titleRow.appendChild(title);
  body.appendChild(titleRow);

  const submeta = el("div", "tile-submeta");
  submeta.appendChild(el("span", "", item.dataset_name || item.dataset || ""));
  if ((item.gemini_object_count || 0) > 0) {
    submeta.appendChild(el("span", "mono", `· ${item.gemini_object_count} audited`));
  }
  if ((item.ocr_text_count || 0) > 0 && (item.yolo_label_count || 0) > 0) {
    submeta.appendChild(el("span", "mono", `· ${item.ocr_text_count} OCR`));
  }
  if (item.has_pass1_overlay || item.has_pass2_overlay) {
    const label =
      item.has_pass1_overlay && item.has_pass2_overlay
        ? "Pass 1/2"
        : item.has_pass2_overlay
          ? "Audit PNG"
          : "Pass 1";
    submeta.appendChild(el("span", "overlay-tag-mini", label));
  }
  body.appendChild(submeta);

  // Top class breakdown pills
  const classEntries = Object.entries(item.class_counts || {})
    .filter(([, cnt]) => cnt > 0)
    .sort((a, b) => b[1] - a[1]);

  if (classEntries.length > 0) {
    const row = el("div", "pill-row");
    const maxShow = 5;
    for (const [cls, cnt] of classEntries.slice(0, maxShow)) {
      const pill = el("span", "cls-pill tabular-nums");
      const dot = el("span", "cls-dot");
      dot.style.background = classColor(cls);
      pill.appendChild(dot);
      pill.appendChild(document.createTextNode(`${cls} ${cnt}`));
      row.appendChild(pill);
    }
    if (classEntries.length > maxShow) {
      row.appendChild(el("span", "cls-pill", `+${classEntries.length - maxShow}`));
    }
    body.appendChild(row);
  }

  // Part numbers
  const parts = Array.isArray(item.part_numbers) ? item.part_numbers.filter(Boolean) : [];
  if (parts.length > 0) {
    const row = el("div", "pill-row");
    const maxParts = 4;
    for (const pn of parts.slice(0, maxParts)) {
      row.appendChild(el("span", "part-pill", pn));
    }
    if (parts.length > maxParts) {
      row.appendChild(el("span", "cls-pill", `+${parts.length - maxParts} parts`));
    }
    body.appendChild(row);
  }

  // Note or audit summary preview
  const excerpt = item.notes || item.audit_summary || "";
  if (excerpt) {
    body.appendChild(el("p", "tile-note", excerpt));
  }

  btn.appendChild(body);
  btn.addEventListener("click", () => {
    state.lastOpenerEl = btn;
    openInspectorAtIndex(index, { initialWorkspace: "labels" });
  });

  article.appendChild(btn);

  // Quick-action footer bar with 1-click jump straight into the step-by-step pipeline view
  const footer = el("div", "tile-card-footer");
  footer.appendChild(el("span", "tile-card-footer-hint", "Labels"));
  const layersBtn = el("button", "tile-layers-btn", "Pipeline");
  layersBtn.type = "button";
  layersBtn.title = "Open step-by-step pipeline viewer for this tile";
  layersBtn.setAttribute("aria-label", `Inspect pipeline steps for ${item.tile_id}`);
  layersBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state.lastOpenerEl = layersBtn;
    openInspectorAtIndex(index, { initialWorkspace: "layers" });
  });
  footer.appendChild(layersBtn);
  article.appendChild(footer);

  return article;
}

function renderPagination() {
  const bar = $("paginationBar");
  bar.hidden = state.total === 0;

  $("btnPrevPage").disabled = state.filters.page <= 1;
  $("btnNextPage").disabled = state.filters.page >= state.pages;
  $("paginationInfo").textContent = `Page ${state.filters.page} of ${state.pages}`;

  const pagesWrap = $("paginationPages");
  pagesWrap.textContent = "";

  const totalPages = state.pages;
  const curr = state.filters.page;
  const nums = new Set([1, totalPages, curr - 1, curr, curr + 1]);
  const sorted = [...nums].filter((n) => n >= 1 && n <= totalPages).sort((a, b) => a - b);

  let prev = 0;
  for (const n of sorted) {
    if (prev && n - prev > 1) {
      pagesWrap.appendChild(el("span", "page-ellipsis", "…"));
    }
    const b = el("button", `page-num-btn${n === curr ? " active" : ""}`, String(n));
    b.type = "button";
    b.setAttribute("aria-label", `Go to page ${n}`);
    if (n === curr) b.setAttribute("aria-current", "page");
    b.addEventListener("click", () => {
      if (n !== state.filters.page) {
        state.filters.page = n;
        writeFiltersToUrl();
        loadItems();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
    pagesWrap.appendChild(b);
    prev = n;
  }
}

// ---------------------------------------------------------------------------
// Zoom & Pan Stage Controller (Image + Pixel-Aligned SVG)
// ---------------------------------------------------------------------------

class StageController {
  constructor(viewport, layer, img, svg, callbacks = {}) {
    this.viewport = viewport;
    this.layer = layer;
    this.img = img;
    this.svg = svg;
    this.cb = callbacks;

    this.width = 0;
    this.height = 0;
    this.zoom = 1;
    this.tx = 0;
    this.ty = 0;
    this.fitZoom = 1;
    this.isFit = true;
    this.minZoom = 0.25;
    this.maxZoom = 8.0;
    this.panning = null;
    this.didDrag = false;

    this._bindEvents();
  }

  _bindEvents() {
    this.viewport.addEventListener("wheel", (e) => {
      if (!this.width || !this.height) return;
      e.preventDefault();
      let factor;
      if (e.ctrlKey) {
        const clamped = Math.max(-60, Math.min(60, e.deltaY));
        factor = Math.exp(-clamped * 0.012);
      } else {
        const delta = e.deltaMode === 1 ? e.deltaY * 18 : e.deltaY;
        const clamped = Math.max(-120, Math.min(120, delta));
        factor = Math.exp(-clamped * 0.0024);
      }
      this.setZoom(this.zoom * factor, e.clientX, e.clientY);
    }, { passive: false });

    this.viewport.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.button !== 1) return;
      if (!this.width || !this.height) return;
      if (e.button === 0 && this.cb.shouldAllowPan && !this.cb.shouldAllowPan(e)) {
        return;
      }
      this.didDrag = false;
      this.panning = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        origTx: this.tx,
        origTy: this.ty,
        active: false,
      };
    });

    window.addEventListener("pointermove", (e) => {
      if (this.width && this.height) {
        const rect = this.viewport.getBoundingClientRect();
        if (
          e.clientX >= rect.left &&
          e.clientX <= rect.right &&
          e.clientY >= rect.top &&
          e.clientY <= rect.bottom
        ) {
          const ix = Math.round((e.clientX - rect.left - this.tx) / this.zoom);
          const iy = Math.round((e.clientY - rect.top - this.ty) / this.zoom);
          if (ix >= 0 && iy >= 0 && ix <= this.width && iy <= this.height) {
            this.cb.onCoords?.(ix, iy);
          } else {
            this.cb.onCoords?.(null, null);
          }
        }
      }

      if (!this.panning || e.pointerId !== this.panning.pointerId) return;
      const dx = e.clientX - this.panning.startX;
      const dy = e.clientY - this.panning.startY;
      if (!this.panning.active && Math.hypot(dx, dy) >= 4) {
        this.panning.active = true;
        this.didDrag = true;
        this.viewport.classList.add("is-panning");
        try {
          this.viewport.setPointerCapture(e.pointerId);
        } catch {
          // Ignore pointer capture errors
        }
      }
      if (this.panning.active) {
        this.isFit = false;
        this.tx = this.panning.origTx + dx;
        this.ty = this.panning.origTy + dy;
        this._applyTransform();
      }
    });

    const endPan = (e) => {
      if (!this.panning || e.pointerId !== this.panning.pointerId) return;
      if (this.panning.active) {
        this.viewport.classList.remove("is-panning");
        try {
          this.viewport.releasePointerCapture(e.pointerId);
        } catch {
          // Ignore
        }
      }
      this.panning = null;
    };
    window.addEventListener("pointerup", endPan);
    window.addEventListener("pointercancel", endPan);

    this.viewport.addEventListener("dblclick", (e) => {
      if (!this.width || !this.height) return;
      if (state.editor.active && (state.editor.tool !== "select" || e.target.closest?.(".ov-item, .ov-resize-handle-group, .ov-pin-handle"))) {
        return;
      }
      if (e.target.closest?.(".ov-item")) return;
      if (this.isFit || this.zoom < Math.max(1.5, this.fitZoom * 1.8)) {
        this.setZoom(Math.min(this.maxZoom, Math.max(2.0, this.fitZoom * 2.4)), e.clientX, e.clientY);
      } else {
        this.fit();
      }
    });

    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => {
        if (this.width > 0 && this.height > 0 && this.isFit) {
          this.fit();
        }
      });
      this._ro.observe(this.viewport);
    }
  }

  setDimensions(w, h) {
    if (!w || !h) return;
    this.width = w;
    this.height = h;
    this.layer.style.width = `${w}px`;
    this.layer.style.height = `${h}px`;
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.svg.setAttribute("width", String(w));
    this.svg.setAttribute("height", String(h));
  }

  _minAllowedZoom() {
    return Math.min(this.minZoom, Math.max(0.08, this.fitZoom * 0.85));
  }

  _applyTransform() {
    this.layer.style.transform = `translate3d(${this.tx}px, ${this.ty}px, 0) scale(${this.zoom})`;
    const uiScale = Math.max(0.28, Math.min(1.85, 1 / this.zoom));
    this.svg.style.setProperty("--ui-scale", uiScale.toFixed(4));
    this.cb.onZoomChange?.(Math.round(this.zoom * 100));
  }

  fit() {
    if (!this.width || !this.height) return;
    const vw = this.viewport.clientWidth;
    const vh = this.viewport.clientHeight;
    if (!vw || !vh) return;
    const pad = 22;
    const availW = Math.max(60, vw - pad * 2);
    const availH = Math.max(60, vh - pad * 2);
    const z = Math.min(availW / this.width, availH / this.height, 2.5);
    this.fitZoom = z;
    this.zoom = Math.max(0.08, Math.min(this.maxZoom, z));
    this.tx = Math.round((vw - this.width * this.zoom) / 2);
    this.ty = Math.round((vh - this.height * this.zoom) / 2);
    this.isFit = true;
    this._applyTransform();
  }

  setZoom(nextZoom, anchorClientX = null, anchorClientY = null) {
    if (!this.width || !this.height) return;
    const rect = this.viewport.getBoundingClientRect();
    const minZ = this._minAllowedZoom();
    const clamped = Math.max(minZ, Math.min(this.maxZoom, nextZoom));
    const ax = anchorClientX !== null ? anchorClientX - rect.left : rect.width / 2;
    const ay = anchorClientY !== null ? anchorClientY - rect.top : rect.height / 2;
    const imgX = (ax - this.tx) / this.zoom;
    const imgY = (ay - this.ty) / this.zoom;
    this.zoom = clamped;
    this.tx = ax - imgX * this.zoom;
    this.ty = ay - imgY * this.zoom;
    this.isFit = false;
    this._applyTransform();
  }

  zoomIn() {
    this.setZoom(this.zoom * 1.28);
  }

  zoomOut() {
    this.setZoom(this.zoom / 1.28);
  }

  reset100() {
    if (!this.width || !this.height) return;
    const vw = this.viewport.clientWidth;
    const vh = this.viewport.clientHeight;
    this.zoom = 1.0;
    this.tx = Math.round((vw - this.width) / 2);
    this.ty = Math.round((vh - this.height) / 2);
    this.isFit = false;
    this._applyTransform();
  }

  clientToImage(clientX, clientY) {
    const rect = this.viewport.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.tx) / this.zoom,
      y: (clientY - rect.top - this.ty) / this.zoom,
    };
  }

  panToImagePoint(ix, iy) {
    if (!this.width || !this.height) return;
    const vw = this.viewport.clientWidth;
    const vh = this.viewport.clientHeight;
    const sx = ix * this.zoom + this.tx;
    const sy = iy * this.zoom + this.ty;
    const margin = 70;
    if (sx < margin || sx > vw - margin || sy < margin || sy > vh - margin) {
      this.tx = Math.round(vw / 2 - ix * this.zoom);
      this.ty = Math.round(vh / 2 - iy * this.zoom);
      this.isFit = false;
      this._applyTransform();
    }
  }
}

const stage = new StageController(
  $("stageViewport"),
  $("stageTransformLayer"),
  $("stageImage"),
  $("stageSvg"),
  {
    onZoomChange: (pct) => {
      layeredViewer?.setCustomZoomPercent(pct);
    },
    onCoords: (ix, iy) => {
      $("stageHudCoords").textContent = ix !== null ? `(${ix}, ${iy}) px` : "";
    },
    shouldAllowPan: (e) => {
      if (!state.editor.active) return true;
      if (state.spacePan) return true;
      if (state.editor.tool === "draw" || state.editor.tool === "place-kp") return false;
      if (e.target.closest?.(".ov-item, .ov-resize-handle-group, .ov-pin-handle")) return false;
      return true;
    },
  }
);

// ---------------------------------------------------------------------------
// Shared Conversion & Pipeline Layered Viewer Workspace
// ---------------------------------------------------------------------------

let layeredViewer = null;

function ensureLayeredViewer() {
  if (layeredViewer) return layeredViewer;
  layeredViewer = createLayeredConversionViewer({
    mode: "render",
    containerEl: $("inspectorLayeredWorkspace"),
    defaultView: state.activeWorkspace === "layers" ? (state.lastLayeredView || "schematic") : "labeled_data",
    detailsLayout: "right",
    showSummaryBar: true,
    showPartsDrawer: false,
    scrollToStageOnFocus: false,
    customLayer: {
      viewId: "labeled_data",
      label: "Labels",
      position: "start",
      title: "Ground-truth labels (YOLO-Pose, Gemini, External Ports, OCR)",
      panelEl: $("inspectorSplit"),
      zoom: {
        zoomIn: () => stage.zoomIn(),
        zoomOut: () => stage.zoomOut(),
        resetZoom: () => stage.reset100(),
        fit: () => stage.fit(),
        getZoomPercent: () => Math.round((stage.zoom || 1) * 100),
        onResize: () => {
          if (stage.width > 0 && stage.height > 0 && stage.isFit) {
            stage.fit();
          }
        },
      },
    },
    onViewChange: (mode) => {
      if (mode === "labeled_data") {
        state.activeWorkspace = "labels";
        writeFiltersToUrl();
        requestAnimationFrame(() => {
          if (stage.width > 0 && stage.height > 0 && stage.isFit) {
            stage.fit();
          }
          layeredViewer?.setCustomZoomPercent(Math.round((stage.zoom || 1) * 100));
        });
        return;
      }
      state.lastLayeredView = mode;
      state.activeWorkspace = "layers";
      writeFiltersToUrl();
      ensureSymbolLibrary();
      const targetId = state.activeItemId || state.currentDetail?.item_id;
      const curJobId = layeredViewer?.getState()?.jobId;
      if (targetId && curJobId !== `training:${targetId}` && !state.layersAbort) {
        loadLayersForTile(targetId, { refresh: false });
      } else {
        requestAnimationFrame(() => layeredViewer?.resize());
      }
    },
    onRerun: () => {
      const targetId = state.activeItemId || state.currentDetail?.item_id;
      if (!targetId) return;
      if (state.activeWorkspace !== "layers") {
        state.activeWorkspace = "layers";
        syncWorkspaceUI();
        writeFiltersToUrl();
      }
      loadLayersForTile(targetId, { refresh: true });
    },
  });
  if (state.symbolLib) {
    layeredViewer.setLibrary(state.symbolLib);
  }
  return layeredViewer;
}

async function ensureSymbolLibrary() {
  if (state.symbolLib) return state.symbolLib;
  if (!state.symbolLibPromise) {
    state.symbolLibPromise = fetch("/api/library")
      .then((resp) => (resp.ok ? resp.json() : {}))
      .then((data) => {
        state.symbolLib = data?.symbols || {};
        if (layeredViewer) layeredViewer.setLibrary(state.symbolLib);
        return state.symbolLib;
      })
      .catch((err) => {
        console.error("Failed loading symbol library:", err);
        state.symbolLibPromise = null;
        return {};
      });
  }
  return state.symbolLibPromise;
}

function buildGtSummaryFromDetail(detail) {
  if (!detail) return null;
  return {
    yolo_count: detail.yolo_label_count ?? (detail.yolo_labels || []).length,
    gemini_count: detail.gemini_object_count ?? (detail.gemini_objects || []).length,
    port_count: detail.external_port_count ?? (detail.external_ports || []).length,
    edited: Boolean(detail.has_backup),
  };
}

function syncWorkspaceUI() {
  const viewer = ensureLayeredViewer();
  $("inspectorLayeredWorkspace").hidden = false;
  const targetView =
    state.activeWorkspace === "layers"
      ? state.lastLayeredView || "schematic"
      : "labeled_data";
  viewer.setViewMode(targetView, { silent: true });
}

function setInspectorWorkspace(nextWorkspace, { skipFetch = false } = {}) {
  const normalized = nextWorkspace === "layers" ? "layers" : "labels";
  state.activeWorkspace = normalized;
  syncWorkspaceUI();
  writeFiltersToUrl();

  if (normalized === "labels") {
    requestAnimationFrame(() => {
      if (stage.width > 0 && stage.height > 0 && stage.isFit) {
        stage.fit();
      }
    });
    return;
  }

  ensureLayeredViewer();
  ensureSymbolLibrary();
  const targetId = state.activeItemId || state.currentDetail?.item_id;
  if (!skipFetch && targetId) {
    loadLayersForTile(targetId, { refresh: false });
  } else {
    requestAnimationFrame(() => layeredViewer?.resize());
  }
}

async function loadLayersForTile(itemId, { refresh = false } = {}) {
  if (!itemId) return;
  const viewer = ensureLayeredViewer();

  if (state.layersAbort) {
    state.layersAbort.abort();
    state.layersAbort = null;
  }

  const gtFromDetail =
    state.currentDetail?.item_id === itemId
      ? buildGtSummaryFromDetail(state.currentDetail)
      : null;

  if (!refresh && state.layersCache.has(itemId)) {
    const cached = state.layersCache.get(itemId);
    if (gtFromDetail) {
      cached.ground_truth_summary = gtFromDetail;
    }
    await ensureSymbolLibrary();
    if (state.activeItemId !== itemId || state.activeWorkspace !== "layers") return;
    viewer.loadJob(cached, {
      initialView: state.lastLayeredView || "schematic",
      groundTruthSummary: gtFromDetail || cached.ground_truth_summary,
    });
    requestAnimationFrame(() => viewer.resize());
    return;
  }

  if (refresh) {
    state.layersCache.delete(itemId);
  }

  const controller = new AbortController();
  state.layersAbort = controller;
  viewer.setLoading(
    true,
    refresh
      ? "Re-running live YOLOv11n-pose + OCR + step-by-step wire tracer…"
      : "Running live YOLOv11n-pose + OCR + step-by-step wire tracer…"
  );

  try {
    const qs = refresh ? "?refresh=true" : "";
    const [resp] = await Promise.all([
      fetch(`/api/training-data/items/${encodeURIComponent(itemId)}/layers${qs}`, {
        signal: controller.signal,
      }),
      ensureSymbolLibrary(),
    ]);
    if (!resp.ok) {
      let detailMsg = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        if (errBody?.detail) detailMsg = String(errBody.detail);
      } catch {
        // Ignore non-JSON error body
      }
      throw new Error(detailMsg);
    }
    const data = await resp.json();
    if (controller.signal.aborted || state.activeItemId !== itemId) return;

    // Cache cleanly with bounded client-side LRU cap
    if (state.layersCache.size >= 24) {
      const oldestKey = state.layersCache.keys().next().value;
      state.layersCache.delete(oldestKey);
    }
    state.layersCache.set(itemId, data);

    const latestGt =
      state.currentDetail?.item_id === itemId
        ? buildGtSummaryFromDetail(state.currentDetail)
        : null;

    if (state.activeWorkspace === "layers") {
      viewer.loadJob(data, {
        initialView: state.lastLayeredView || "schematic",
        groundTruthSummary: latestGt || data.ground_truth_summary,
        forceReload: refresh,
        cacheBust: refresh ? Date.now() : null,
      });
      requestAnimationFrame(() => viewer.resize());
    }
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (state.activeItemId !== itemId) return;
    viewer.setError(`Could not compute pipeline layers: ${err.message || err}`, () => {
      loadLayersForTile(itemId, { refresh });
    });
  } finally {
    if (state.layersAbort === controller) {
      state.layersAbort = null;
    }
  }
}

// ---------------------------------------------------------------------------
// Interactive Label Inspector
// ---------------------------------------------------------------------------

async function openInspectorAtIndex(index, opts = {}) {
  if (index < 0 || index >= state.items.length) return;
  if (!confirmDiscardUnsavedChanges("switch to another tile")) return;
  if (state.editor.active) exitEditMode(true);
  const item = state.items[index];
  state.currentIndex = index;
  await openInspectorById(item.item_id, item, opts);
}

async function openInspectorById(itemId, summaryItem = null, opts = {}) {
  const dialog = $("inspectorDialog");
  if (!dialog.open) {
    dialog.showModal();
  }

  if (state.detailAbort) {
    state.detailAbort.abort();
  }
  if (state.layersAbort) {
    state.layersAbort.abort();
    state.layersAbort = null;
  }
  const controller = new AbortController();
  state.detailAbort = controller;
  state.activeItemId = itemId;

  if (opts.initialWorkspace === "layers" || opts.initialWorkspace === "labels") {
    state.activeWorkspace = opts.initialWorkspace;
  }
  const viewer = ensureLayeredViewer();
  if (viewer.getState().jobId !== `training:${itemId}`) {
    viewer.reset();
  }
  if (summaryItem) {
    viewer.setGroundTruthSummary(buildGtSummaryFromDetail(summaryItem));
  }
  syncWorkspaceUI();

  state.hoveredIdx = null;
  state.selectedIdx = null;
  state.hiddenClasses.clear();
  state.tableSearch = "";
  state.tableClass = "";
  $("tableFilterSearch").value = "";
  $("tableFilterClass").value = "";
  $("labelsTableWrap").scrollTop = 0;
  $("stageHudHover").textContent = DEFAULT_STAGE_HUD_TEXT;
  $("stageHudCoords").textContent = "";
  $("stageLoading").hidden = false;
  $("inspectorTitle").textContent = summaryItem?.tile_id || itemId;
  updateStepperUI();

  // Start lazy/cached 5-stage layers fetch immediately in parallel when already in layers workspace
  if (state.activeWorkspace === "layers") {
    loadLayersForTile(itemId, { refresh: false });
  }

  try {
    let detail = state.detailCache.get(itemId);
    if (!detail) {
      const resp = await fetch(`/api/training-data/items/${encodeURIComponent(itemId)}`, {
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      detail = await resp.json();
      if (state.detailCache.size >= 60) {
        const firstKey = state.detailCache.keys().next().value;
        state.detailCache.delete(firstKey);
      }
      state.detailCache.set(itemId, detail);
    }

    if (controller.signal.aborted || state.activeItemId !== itemId) return;
    state.currentDetail = detail;
    writeFiltersToUrl(detail.item_id);
    applyInspectorDetail(detail);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    $("stageLoading").hidden = true;
    showToast(`Failed to load tile details: ${err.message || err}`, 3600);
  }
}

function updateStepperUI() {
  const total = state.items.length;
  const idx = state.currentIndex;
  if (idx >= 0 && total > 0) {
    $("inspectorCounter").textContent = `${idx + 1} / ${total}`;
    $("btnPrevTile").disabled = idx <= 0;
    $("btnNextTile").disabled = idx >= total - 1;
  } else {
    $("inspectorCounter").textContent = "—";
    $("btnPrevTile").disabled = true;
    $("btnNextTile").disabled = true;
  }
}

function chooseDefaultMode(detail) {
  const yoloCount = (detail.yolo_labels || []).length;
  const geminiCount = (detail.gemini_objects || []).length;
  const portCount = (detail.external_ports || []).length;
  const ocrCount = (detail.ocr_tokens || []).length;
  if (detail.dataset === "external_port_examples" || (portCount > 0 && yoloCount === 0)) {
    return "ports";
  }
  if (yoloCount > 0) return "yolo";
  if (ocrCount > 0) return "ocr";
  if (geminiCount > 0) return "gemini";
  return "yolo";
}

function applyInspectorDetail(detail) {
  // Header title & badges
  $("inspectorTitle").textContent = detail.tile_id;
  $("inspectorTitle").title = detail.item_id;

  const badges = $("inspectorBadges");
  badges.textContent = "";
  if (detail.origin === "synthetic") {
    badges.appendChild(el("span", "badge badge-origin-synth", "Synthetic"));
  }
  if (detail.brand_name || detail.brand) {
    badges.appendChild(el("span", `badge ${brandBadgeClass(detail.brand)}`, detail.brand_name || detail.brand));
  }
  const shortModel = shortModelLabel(detail.brand_name, detail.model_name);
  if (shortModel) {
    badges.appendChild(el("span", "badge badge-model-mini", shortModel));
  }
  if (detail.split) {
    const splitCls =
      detail.split === "eval"
        ? "badge-split-eval"
        : detail.split === "val"
          ? "badge-split-val"
          : "badge-split-train";
    badges.appendChild(el("span", `badge ${splitCls}`, formatSplit(detail.split)));
  }
  if (detail.kind === "hard_negative") {
    badges.appendChild(el("span", "badge badge-kind-hn", "Hard Negative"));
  } else if (detail.kind === "external_ports") {
    badges.appendChild(el("span", "badge badge-kind-ports", "External Ports"));
  } else if (detail.kind === "ocr_text" || detail.kind === "synth_text") {
    badges.appendChild(el("span", "badge badge-kind-ocr", formatKind(detail.kind)));
  }
  if (detail.width && detail.height) {
    badges.appendChild(el("span", "badge badge-res tabular-nums", `${detail.width}×${detail.height} px`));
  }

  const rawUrl = detail.overlay_urls?.raw || detail.image_url || "";
  $("btnOpenRawImg").href = rawUrl || "#";
  layeredViewer?.setGroundTruthSummary(buildGtSummaryFromDetail(detail));

  // Edit & Revert header buttons
  const editableLayers = getEditableLayers(detail);
  const toggleBtn = $("btnToggleEditMode");
  toggleBtn.hidden = editableLayers.length === 0;
  toggleBtn.disabled = editableLayers.length === 0;
  $("btnRevertOriginal").hidden = !detail.has_backup;
  $("unsavedBadge").hidden = true;

  // Mode tab counts & availability
  updateTabCountsUI();

  const pass1Tab = $("layerModeTabs").querySelector('[data-mode="pass1"]');
  const pass2Tab = $("layerModeTabs").querySelector('[data-mode="pass2"]');
  pass1Tab.hidden = !detail.overlay_urls?.pass1;
  pass2Tab.hidden = !detail.overlay_urls?.pass2;
  if (pass2Tab) {
    pass2Tab.textContent = detail.overlay_urls?.pass1 ? "Pass 2 PNG" : "Audit PNG";
  }

  // Sidebar metadata
  renderSidebarMetadata(detail);

  // Raw YOLO .txt preview
  updateRawYoloPreview();

  // Select initial layer mode
  state.activeMode = chooseDefaultMode(detail);
  syncModeTabsUI();
  updateSidebarForMode();
  $("labelsTableWrap").scrollTop = 0;
  $("stageHudHover").textContent = DEFAULT_STAGE_HUD_TEXT;

  // Load image into stage and fit cleanly
  loadStageImageForMode(true);
}

function renderSidebarMetadata(detail) {
  const dl = $("inspectorMetaDl");
  dl.textContent = "";

  const fields = [
    ["Origin", detail.origin === "synthetic" ? "Synthetic Dataset" : "Real Schematic Scan"],
    ["Dataset", detail.dataset_name || detail.dataset || "—"],
    ["Brand / Model", detail.model_name && detail.model_name !== detail.brand_name
      ? `${detail.brand_name} · ${detail.model_name}`
      : (detail.brand_name || detail.brand || "—")],
    ["Split / Kind", `${formatSplit(detail.split)} · ${formatKind(detail.kind)}`],
    ["Resolution", detail.width && detail.height ? `${detail.width} × ${detail.height} px` : "—"],
    ["Source Schematic", basename(detail.source_schematic)],
  ];
  if (detail.held_out_reason) {
    fields.push(["Held-Out Reason", detail.held_out_reason]);
  }
  if (Array.isArray(detail.crop_xywh) && detail.crop_xywh.length === 4) {
    const [cx, cy, cw, ch] = detail.crop_xywh;
    fields.push(["Crop Rect", `(${cx}, ${cy}) ${cw}×${ch}`]);
  }

  for (const [k, v] of fields) {
    const wrap = document.createElement("div");
    wrap.appendChild(el("dt", "", k));
    const dd = el("dd", k === "Resolution" || k === "Crop Rect" || k === "Source Schematic" ? "mono" : "", v);
    dd.title = String(v);
    wrap.appendChild(dd);
    dl.appendChild(wrap);
  }

  // Gemini Audit Summary + diff badges
  const stats = detail.audit_stats || null;
  const hasAuditText = Boolean(detail.audit_summary && detail.audit_summary.trim());
  const auditBox = $("inspectorAuditBox");
  const diffWrap = $("auditDiffBadges");
  diffWrap.textContent = "";

  if (hasAuditText || stats) {
    auditBox.hidden = false;
    const summaryStr = detail.audit_summary || "Gemini audit stats recorded for this tile.";
    const summaryEl = $("auditSummaryText");
    const toggleBtn = $("btnToggleAuditExpand");
    summaryEl.textContent = summaryStr;
    summaryEl.classList.add("is-clamped");
    toggleBtn.textContent = "More";
    toggleBtn.setAttribute("aria-expanded", "false");
    toggleBtn.hidden = summaryStr.length < 155;
    if (stats) {
      const added = stats.added_count ?? stats.added ?? 0;
      const removed = stats.removed_count ?? stats.removed ?? 0;
      const reclass = stats.reclassified_count ?? stats.reclassified ?? 0;
      const adjusted = stats.adjusted_count ?? stats.adjusted ?? 0;

      if (added > 0) diffWrap.appendChild(el("span", "diff-pill diff-added", `+${added} added`));
      if (removed > 0) diffWrap.appendChild(el("span", "diff-pill diff-removed", `-${removed} removed`));
      if (reclass > 0) diffWrap.appendChild(el("span", "diff-pill diff-reclass", `${reclass} reclass`));
      if (adjusted > 0) diffWrap.appendChild(el("span", "diff-pill diff-adjusted", `${adjusted} adjusted`));
      if (added === 0 && removed === 0 && reclass === 0 && adjusted === 0) {
        diffWrap.appendChild(el("span", "diff-pill diff-clean", "Verified clean"));
      }
    }
  } else {
    auditBox.hidden = true;
  }

  // Tile Notes
  const notesBox = $("inspectorNotesBox");
  if (detail.notes && detail.notes.trim() && detail.notes.trim() !== (detail.audit_summary || "").trim()) {
    notesBox.hidden = false;
    $("inspectorNotesText").textContent = detail.notes;
  } else {
    notesBox.hidden = true;
  }

  // Part numbers
  const parts = Array.isArray(detail.part_numbers) ? detail.part_numbers.filter(Boolean) : [];
  const partsBox = $("inspectorPartsBox");
  const partsChips = $("inspectorPartsChips");
  partsChips.textContent = "";
  if (parts.length > 0) {
    partsBox.hidden = false;
    for (const pn of parts) {
      const b = el("button", "part-chip-btn", pn);
      b.type = "button";
      b.title = `Filter table for ${pn}`;
      b.addEventListener("click", () => {
        if ((detail.gemini_objects || []).length > 0 && state.activeMode !== "gemini") {
          setInspectorMode("gemini");
        }
        state.tableSearch = pn;
        $("tableFilterSearch").value = pn;
        renderLabelsTable();
      });
      partsChips.appendChild(b);
    }
  } else {
    partsBox.hidden = true;
  }
}

function syncModeTabsUI() {
  const editableLayers = state.editor.active ? getEditableLayers(state.currentDetail) : null;
  for (const tab of $("layerModeTabs").querySelectorAll(".seg-tab")) {
    const mode = tab.dataset.mode;
    const active = mode === state.activeMode;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.disabled = Boolean(editableLayers && !editableLayers.includes(mode));
  }

  const isBakedPng = state.activeMode === "pass1" || state.activeMode === "pass2";
  $("overlayControlsBar").hidden = isBakedPng;

  // Toggle visibility of mode-specific overlay toggles
  $("toggleKeypoints").hidden = state.activeMode === "ports" || state.activeMode === "ocr";
  const geminiHasJC = (getActiveDataSource()?.gemini_objects || []).some(
    (o) => o.cls === "junction" || o.cls === "crossing"
  );
  $("toggleJunctions").hidden = !(state.activeMode === "yolo" || (state.activeMode === "gemini" && geminiHasJC));
}

function setInspectorMode(nextMode) {
  if (!state.currentDetail || state.activeMode === nextMode) return;
  if (state.editor.active) {
    const editableLayers = getEditableLayers(state.currentDetail);
    if (!editableLayers.includes(nextMode)) {
      showToast("Switch out of Edit Mode to inspect baked Pass 1/2 overlays or non-editable layers.", 2600);
      return;
    }
    setEditorTool("select");
  }
  const prevWasBaked = state.activeMode === "pass1" || state.activeMode === "pass2";
  const nextIsBaked = nextMode === "pass1" || nextMode === "pass2";

  state.activeMode = nextMode;
  state.hoveredIdx = null;
  state.selectedIdx = null;
  state.hiddenClasses.clear();
  state.tableClass = "";
  $("tableFilterClass").value = "";
  $("stageHudHover").textContent = getIdleHudText();

  syncModeTabsUI();
  if (state.editor.active) {
    syncEditorToolbarUI();
    renderSelectedEditorPanel();
  }
  updateSidebarForMode();
  $("labelsTableWrap").scrollTop = 0;

  if (prevWasBaked || nextIsBaked) {
    loadStageImageForMode(false);
  } else {
    renderSvgOverlay();
  }
}

function getStageImageUrlForMode(detail, mode) {
  if (!detail) return "";
  if (mode === "pass1" && detail.overlay_urls?.pass1) return detail.overlay_urls.pass1;
  if (mode === "pass2" && detail.overlay_urls?.pass2) return detail.overlay_urls.pass2;
  return detail.overlay_urls?.raw || detail.image_url || "";
}

function loadStageImageForMode(shouldFit) {
  const detail = state.currentDetail;
  if (!detail) return;
  const url = getStageImageUrlForMode(detail, state.activeMode);
  const img = $("stageImage");

  const w = detail.width || 0;
  const h = detail.height || 0;
  if (w > 0 && h > 0) {
    stage.setDimensions(w, h);
  }

  $("stageLoading").hidden = false;

  const onDone = () => {
    $("stageLoading").hidden = true;
    const nw = detail.width || img.naturalWidth;
    const nh = detail.height || img.naturalHeight;
    if (nw > 0 && nh > 0) {
      stage.setDimensions(nw, nh);
    }
    if (shouldFit) {
      requestAnimationFrame(() => stage.fit());
    }
    renderSvgOverlay();
  };

  if (img.dataset.currentUrl === url && img.complete && img.naturalWidth > 0) {
    onDone();
    return;
  }

  img.dataset.currentUrl = url;
  img.onload = onDone;
  img.onerror = () => {
    $("stageLoading").hidden = true;
    renderSvgOverlay();
    showToast("Could not load schematic image.", 3000);
  };
  img.src = url;
}

// ---------------------------------------------------------------------------
// Data Normalization for Current Mode
// ---------------------------------------------------------------------------

function getBBoxPx(item, imgW, imgH) {
  if (Array.isArray(item.px_bbox) && item.px_bbox.length === 4) {
    const [x0, y0, bw, bh] = item.px_bbox.map(Number);
    return [x0, y0, Math.max(2, bw), Math.max(2, bh)];
  }
  if (Array.isArray(item.norm_bbox) && item.norm_bbox.length === 4) {
    const [nx, ny, nw, nh] = item.norm_bbox.map(Number);
    return [nx * imgW, ny * imgH, Math.max(2, nw * imgW), Math.max(2, nh * imgH)];
  }
  if (typeof item.x === "number" && typeof item.y === "number" && typeof item.w === "number" && typeof item.h === "number") {
    return [item.x * imgW, item.y * imgH, Math.max(2, item.w * imgW), Math.max(2, item.h * imgH)];
  }
  return [0, 0, 10, 10];
}

function getYoloKeypointsPx(item, imgW, imgH) {
  if (Array.isArray(item.px_keypoints) && item.px_keypoints.length > 0) {
    return item.px_keypoints
      .filter((k) => k && (k.vis === undefined || k.vis > 0))
      .map((k, i) => ({
        name: k.name || `p${i}`,
        x: Number(k.x),
        y: Number(k.y),
        vis: k.vis ?? 2,
      }));
  }
  if (Array.isArray(item.keypoints) && item.keypoints.length > 0) {
    return item.keypoints
      .filter((k) => k && (k.vis === undefined || k.vis > 0))
      .map((k, i) => ({
        name: k.name || `p${i}`,
        x: Number(k.x) <= 1 ? Number(k.x) * imgW : Number(k.x),
        y: Number(k.y) <= 1 ? Number(k.y) * imgH : Number(k.y),
        vis: k.vis ?? 2,
      }));
  }
  return [];
}

function getGeminiPinsPx(item, imgW, imgH) {
  if (!Array.isArray(item.pins) || !item.pins.length) return [];
  const out = [];
  for (let i = 0; i < item.pins.length; i++) {
    const p = item.pins[i];
    if (!p || typeof p !== "object") continue;
    let x = Number(p.x ?? p.px ?? NaN);
    let y = Number(p.y ?? p.py ?? NaN);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1) {
      x *= imgW;
      y *= imgH;
    }
    out.push({
      name: String(p.name || p.pin_number || p.pin || `p${i + 1}`),
      x,
      y,
      vis: 2,
    });
  }
  return out;
}

function getEffectiveTableMode() {
  if (state.activeMode === "pass1" || state.activeMode === "pass2") {
    const d = state.currentDetail;
    if ((d?.gemini_objects || []).length > 0) return "gemini";
    if ((d?.ocr_tokens || []).length > 0 && (d?.yolo_labels || []).length === 0) return "ocr";
    return "yolo";
  }
  return state.activeMode;
}

function getActiveDataSource() {
  if (state.editor.active && state.editor.draft) {
    return state.editor.draft;
  }
  return state.currentDetail;
}

function getCurrentModeItems() {
  const src = getActiveDataSource();
  if (!src) return [];
  const mode = getEffectiveTableMode();
  if (mode === "yolo") return src.yolo_labels || [];
  if (mode === "gemini") return src.gemini_objects || [];
  if (mode === "ports") return src.external_ports || [];
  if (mode === "ocr") return state.currentDetail?.ocr_tokens || [];
  return [];
}

function getItemGroupKey(item, mode) {
  if (mode === "ports") {
    return "ext_port";
  }
  if (mode === "ocr") {
    return String(item.category || "other").toLowerCase();
  }
  return String(item.cls || "unknown");
}

function isItemVisibleOnCanvas(item, mode) {
  const grp = getItemGroupKey(item, mode);
  if ((mode === "yolo" || mode === "gemini") && !state.overlays.junctions && (grp === "junction" || grp === "crossing")) {
    return false;
  }
  if (state.hiddenClasses.has(grp)) {
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-Class Color Legend & Right-Hand Table
// ---------------------------------------------------------------------------

function updateSidebarForMode() {
  const mode = getEffectiveTableMode();
  const items = getCurrentModeItems();

  const headingMap = {
    yolo: "YOLO-Pose Labels",
    gemini: "Gemini Audited Objects",
    ports: "External Ports",
    ocr: "OCR Text Tokens",
  };
  $("labelsTableHeading").textContent = headingMap[mode] || "Labels";

  // Build counts by class (or edge_side for ports)
  const counts = new Map();
  for (const it of items) {
    const k = getItemGroupKey(it, mode);
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  const sortedGroups = [...counts.entries()].sort((a, b) => b[1] - a[1]);

  // Populate right-hand table class filter select
  populateSelect(
    $("tableFilterClass"),
    mode === "ports" ? "All ports" : mode === "ocr" ? "All categories" : "All classes",
    sortedGroups.map(([k, cnt]) => ({ value: k, label: `${k} (${cnt})` }))
  );
  $("tableFilterClass").value = state.tableClass;

  renderClassLegend(sortedGroups, mode);
  renderLabelsTable();
}

function renderClassLegend(sortedGroups, mode) {
  const legend = $("classLegend");
  legend.textContent = "";
  $("btnShowAllClasses").hidden = state.hiddenClasses.size === 0;

  for (const [grp, cnt] of sortedGroups) {
    const hidden = state.hiddenClasses.has(grp);
    const chip = el("button", "legend-chip tabular-nums");
    chip.type = "button";
    chip.setAttribute("aria-pressed", hidden ? "false" : "true");
    chip.title = `Click to toggle ${grp} · Shift+click to isolate only ${grp}`;

    const dot = el("span", "cls-dot");
    dot.style.background = mode === "ports" ? edgeColor(grp) : classColor(grp);
    chip.appendChild(dot);
    chip.appendChild(document.createTextNode(`${grp} (${cnt})`));

    chip.addEventListener("click", (e) => {
      if (e.shiftKey) {
        // Isolate this class (or restore all if already isolated)
        const allOthersHidden = sortedGroups.every(([g]) => g === grp || state.hiddenClasses.has(g));
        state.hiddenClasses.clear();
        if (!allOthersHidden) {
          for (const [g] of sortedGroups) {
            if (g !== grp) state.hiddenClasses.add(g);
          }
        }
      } else {
        if (state.hiddenClasses.has(grp)) {
          state.hiddenClasses.delete(grp);
        } else {
          state.hiddenClasses.add(grp);
        }
      }
      renderClassLegend(sortedGroups, mode);
      renderSvgOverlay();
    });

    legend.appendChild(chip);
  }
}

function renderLabelsTable() {
  const mode = getEffectiveTableMode();
  const detail = state.currentDetail;
  const items = getCurrentModeItems();
  const imgW = detail?.width || 1000;
  const imgH = detail?.height || 1000;

  const thead = $("labelsTableHead");
  const tbody = $("labelsTableBody");
  thead.textContent = "";
  tbody.textContent = "";

  // Table headers per mode
  const headRow = document.createElement("tr");
  const cols =
    mode === "ports"
      ? ["#", "Pin #", "Label", "Type", "Pin (px)"]
      : mode === "ocr"
        ? ["#", "Text", "Category", "Dir", "BBox (px)"]
        : mode === "gemini"
          ? ["#", "Class", "RefDes / Value / Part #", "BBox (px)"]
          : ["#", "Class", "BBox (px)", "Pins"];
  for (const c of cols) {
    headRow.appendChild(el("th", "", c));
  }
  thead.appendChild(headRow);

  const q = state.tableSearch.trim().toLowerCase();
  const clsFilter = state.tableClass;

  const filtered = [];
  items.forEach((item, arrIdx) => {
    const idx = item.index ?? arrIdx;
    const grp = getItemGroupKey(item, mode);
    if (clsFilter && grp !== clsFilter) return;

    if (q) {
      let haystack = `${idx} ${grp} `;
      if (mode === "gemini") {
        haystack += `${item.refdes || ""} ${item.value || ""} ${item.part_number || ""}`;
      } else if (mode === "ports") {
        haystack += `${item.pin_number || ""} ${item.label_name || item.label || ""} ${item.edge_side || ""} ${item.kind || ""}`;
      } else if (mode === "ocr") {
        haystack += `${item.text || ""} ${item.category || ""} ${item.orientation || ""} ${item.owner_component_id || ""}`;
      } else {
        const kps = getYoloKeypointsPx(item, imgW, imgH);
        haystack += kps.map((k) => k.name).join(" ");
      }
      if (!haystack.toLowerCase().includes(q)) return;
    }

    filtered.push({ item, idx });
  });

  $("labelsTableCount").textContent = filtered.length === items.length
    ? String(items.length)
    : `${filtered.length} / ${items.length}`;

  if (!filtered.length) {
    const tr = document.createElement("tr");
    const td = el("td", "tbl-empty", items.length === 0 ? "No annotations in this layer." : "No annotations match the table filter.");
    td.colSpan = cols.length;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const { item, idx } of filtered) {
    const tr = document.createElement("tr");
    tr.dataset.idx = String(idx);
    tr.tabIndex = 0;
    if (state.selectedIdx === idx) tr.classList.add("is-selected");
    if (state.hoveredIdx === idx) tr.classList.add("is-hovered");

    tr.appendChild(el("td", "tbl-idx tabular-nums", String(idx)));

    if (mode === "ports") {
      tr.appendChild(el("td", "tbl-refdes", item.pin_number || "—"));
      tr.appendChild(el("td", "mono", item.label_name || item.label || "—"));
      const edgeTd = document.createElement("td");
      const badge = el("span", "tbl-cls-badge");
      const dot = el("span", "cls-dot");
      dot.style.background = EXT_PORT_COLOR;
      badge.appendChild(dot);
      badge.appendChild(document.createTextNode("ext_port"));
      edgeTd.appendChild(badge);
      tr.appendChild(edgeTd);
      tr.appendChild(el("td", "tbl-bbox tabular-nums", `pin (${Math.round(item.x || 0)}, ${Math.round(item.y || 0)})`));
    } else if (mode === "ocr") {
      tr.appendChild(el("td", "tbl-refdes mono", item.text || "—"));
      const catTd = document.createElement("td");
      const badge = el("span", "tbl-cls-badge");
      const dot = el("span", "cls-dot");
      dot.style.background = classColor(item.category);
      badge.appendChild(dot);
      badge.appendChild(document.createTextNode(item.category || "other"));
      catTd.appendChild(badge);
      tr.appendChild(catTd);
      tr.appendChild(el("td", "mono", `${item.orientation || "H"}${item.has_subscript ? " sub" : ""}`));
      const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
      tr.appendChild(el("td", "tbl-bbox tabular-nums", `${Math.round(x0)},${Math.round(y0)} ${Math.round(bw)}×${Math.round(bh)}`));
    } else if (mode === "gemini") {
      const clsTd = document.createElement("td");
      const badge = el("span", "tbl-cls-badge");
      const dot = el("span", "cls-dot");
      dot.style.background = classColor(item.cls);
      badge.appendChild(dot);
      badge.appendChild(document.createTextNode(item.cls || "?"));
      clsTd.appendChild(badge);
      tr.appendChild(clsTd);

      const metaTd = document.createElement("td");
      if (item.refdes) metaTd.appendChild(el("span", "tbl-refdes", item.refdes));
      if (item.value) metaTd.appendChild(el("span", "tbl-val", item.value));
      if (item.part_number) metaTd.appendChild(el("span", "tbl-part", item.part_number));
      if (!item.refdes && !item.value && !item.part_number) {
        metaTd.appendChild(el("span", "muted", "—"));
      }
      tr.appendChild(metaTd);

      const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
      tr.appendChild(el("td", "tbl-bbox tabular-nums", `${Math.round(x0)},${Math.round(y0)} ${Math.round(bw)}×${Math.round(bh)}`));
    } else {
      // YOLO-Pose
      const clsTd = document.createElement("td");
      const badge = el("span", "tbl-cls-badge");
      const dot = el("span", "cls-dot");
      dot.style.background = classColor(item.cls);
      badge.appendChild(dot);
      badge.appendChild(document.createTextNode(item.cls || "?"));
      clsTd.appendChild(badge);
      tr.appendChild(clsTd);

      const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
      tr.appendChild(el("td", "tbl-bbox tabular-nums", `${Math.round(x0)},${Math.round(y0)} ${Math.round(bw)}×${Math.round(bh)}`));

      const kps = getYoloKeypointsPx(item, imgW, imgH);
      const pinTd = el("td", "tbl-pins tabular-nums");
      pinTd.appendChild(document.createTextNode(`${kps.length}`));
      if (kps.length > 0) {
        pinTd.appendChild(el("small", "", kps.map((k) => k.name).join(", ")));
      }
      tr.appendChild(pinTd);
    }

    tr.addEventListener("mouseenter", () => setHoveredItem(idx, "table"));
    tr.addEventListener("mouseleave", () => {
      if (state.hoveredIdx === idx) setHoveredItem(null, "table");
    });
    tr.addEventListener("click", () => selectItem(idx, "table"));
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectItem(idx, "table");
      }
    });

    frag.appendChild(tr);
  }
  tbody.appendChild(frag);
}

// ---------------------------------------------------------------------------
// Pixel-Aligned Interactive SVG Vector Overlay
// ---------------------------------------------------------------------------

function renderSvgOverlay() {
  const svg = $("stageSvg");
  svg.textContent = "";

  const detail = state.currentDetail;
  const src = getActiveDataSource();
  if (!detail || !src) return;
  if (state.activeMode === "pass1" || state.activeMode === "pass2") {
    $("stageHudHover").textContent = `Viewing pre-rendered ${state.activeMode === "pass1" ? "Pass 1" : "Pass 2"} audit overlay PNG · Scroll to zoom · Drag to pan`;
    return;
  }

  const imgW = detail.width || stage.width || 1000;
  const imgH = detail.height || stage.height || 1000;
  const mode = state.activeMode;

  if (mode === "yolo") {
    renderYoloSvg(svg, src.yolo_labels || [], imgW, imgH);
  } else if (mode === "gemini") {
    renderGeminiSvg(svg, src.gemini_objects || [], imgW, imgH);
  } else if (mode === "ports") {
    renderPortsSvg(svg, src.external_ports || [], imgW, imgH);
  } else if (mode === "ocr") {
    renderOcrSvg(svg, detail.ocr_tokens || [], imgW, imgH);
  }

  // Re-apply current hover/selected highlight
  if (state.selectedIdx !== null) {
    applySvgStateClass(state.selectedIdx, "is-selected", true);
  }
  if (state.hoveredIdx !== null) {
    applySvgStateClass(state.hoveredIdx, "is-hovered", true);
  }

  // Render interactive resize & keypoint drag handles on top when editing
  if (state.editor.active) {
    renderEditHandlesSvg(svg, imgW, imgH);
  }
}

function buildTagGroup(x, y, text, borderColor, placeBelow = false, hoverOnly = false) {
  const anchor = svgEl("g", {
    class: hoverOnly ? "ov-tag-hover-only" : undefined,
    transform: `translate(${x.toFixed(1)}, ${y.toFixed(1)})`,
  });
  const scaled = svgEl("g", { class: "ov-scale" });

  const padX = 5;
  const h = 17;
  const estW = Math.max(24, text.length * 6.7 + padX * 2);
  const ry = placeBelow ? 4 : -(h + 3);

  scaled.appendChild(svgEl("rect", {
    class: "ov-tag-bg",
    x: 0,
    y: ry,
    width: estW.toFixed(1),
    height: h,
    stroke: borderColor,
  }));

  const label = svgEl("text", {
    class: "ov-tag-text",
    x: padX,
    y: ry + h / 2,
  });
  label.textContent = text;
  scaled.appendChild(label);
  anchor.appendChild(scaled);
  return anchor;
}

function buildKeypointMarker(kp, color, showTag) {
  const anchor = svgEl("g", { transform: `translate(${kp.x.toFixed(1)}, ${kp.y.toFixed(1)})` });
  const scaled = svgEl("g", { class: "ov-scale" });

  const isOccluded = kp.vis === 1;
  scaled.appendChild(svgEl("circle", {
    class: isOccluded ? "ov-pin-occluded" : "ov-pin-dot",
    cx: 0,
    cy: 0,
    r: 4.2,
    fill: isOccluded ? "#0a0e14" : "#facc15",
    stroke: isOccluded ? color : "#0a0e14",
  }));

  if (showTag && kp.name && kp.name !== "center") {
    const txt = String(kp.name);
    const w = Math.max(15, txt.length * 5.8 + 6);
    scaled.appendChild(svgEl("rect", {
      class: "ov-pin-label-bg",
      x: 6,
      y: -7.5,
      width: w.toFixed(1),
      height: 13,
    }));
    const t = svgEl("text", {
      class: "ov-pin-label",
      x: 9,
      y: -1,
    });
    t.textContent = txt;
    scaled.appendChild(t);
  }

  anchor.appendChild(scaled);
  return anchor;
}

function attachSvgItemListeners(g, idx) {
  g.addEventListener("mouseenter", () => {
    if (!state.editor.drag) setHoveredItem(idx, "svg");
  });
  g.addEventListener("mouseleave", () => {
    if (!state.editor.drag && state.hoveredIdx === idx) setHoveredItem(null, "svg");
  });
  g.addEventListener("click", (e) => {
    if (stage.didDrag || state.editor.suppressClickOnce) return;
    if (state.editor.active && state.editor.tool !== "select") return;
    e.stopPropagation();
    selectItem(idx, "svg");
  });
}

function appendJunctionOrCrossingVisuals(g, idx, cls, color, x0, y0, bw, bh, cx, cy) {
  if (state.overlays.boxes) {
    g.appendChild(svgEl("rect", {
      class: "ov-box-halo",
      x: x0, y: y0, width: bw, height: bh, rx: 2,
    }));
    g.appendChild(svgEl("rect", {
      class: "ov-box ov-jc-box",
      x: x0, y: y0, width: bw, height: bh,
      fill: color,
      stroke: color, "stroke-dasharray": "4 3", rx: 2,
    }));
  }

  const markerAnchor = svgEl("g", { transform: `translate(${cx.toFixed(1)}, ${cy.toFixed(1)})` });
  const markerScale = svgEl("g", { class: "ov-scale" });
  if (cls === "junction") {
    markerScale.appendChild(svgEl("circle", {
      cx: 0, cy: 0, r: 5.5,
      fill: color, "fill-opacity": "0.45",
      stroke: color, "stroke-width": 2,
    }));
    markerScale.appendChild(svgEl("circle", {
      cx: 0, cy: 0, r: 2, fill: "#ffffff",
    }));
  } else {
    // Insulated crossing X marker
    markerScale.appendChild(svgEl("circle", {
      cx: 0, cy: 0, r: 6,
      fill: "rgba(239, 68, 68, 0.2)",
      stroke: color, "stroke-width": 1.8,
    }));
    markerScale.appendChild(svgEl("path", {
      d: "M -3.8 -3.8 L 3.8 3.8 M 3.8 -3.8 L -3.8 3.8",
      stroke: color, "stroke-width": 2, "stroke-linecap": "round",
    }));
  }
  markerAnchor.appendChild(markerScale);
  g.appendChild(markerAnchor);

  if (state.overlays.tags) {
    const tagStr = cls === "junction" ? `J#${idx} junction` : `X#${idx} crossing`;
    g.appendChild(buildTagGroup(cx, cy - 8, tagStr, color, cy < 32, true));
  }
}

function renderYoloSvg(svg, labels, imgW, imgH) {
  const jcFrag = document.createDocumentFragment();
  const compFrag = document.createDocumentFragment();
  labels.forEach((item, arrIdx) => {
    if (!isItemVisibleOnCanvas(item, "yolo")) return;
    const idx = item.index ?? arrIdx;
    const cls = item.cls || "unknown";
    const color = classColor(cls);
    const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
    const kps = getYoloKeypointsPx(item, imgW, imgH);

    const g = svgEl("g", { class: "ov-item", "data-idx": String(idx) });
    const isJC = cls === "junction" || cls === "crossing";

    if (isJC) {
      const cx = kps[0]?.x ?? (x0 + bw / 2);
      const cy = kps[0]?.y ?? (y0 + bh / 2);
      appendJunctionOrCrossingVisuals(g, idx, cls, color, x0, y0, bw, bh, cx, cy);
    } else {
      // Standard circuit component
      if (state.overlays.boxes) {
        g.appendChild(svgEl("rect", {
          class: "ov-box-halo",
          x: x0, y: y0, width: bw, height: bh, rx: 3,
        }));
        g.appendChild(svgEl("rect", {
          class: "ov-box",
          x: x0, y: y0, width: bw, height: bh,
          fill: color, "fill-opacity": "0.11",
          stroke: color, rx: 3,
        }));
      }

      if (state.overlays.keypoints && kps.length > 0) {
        for (const kp of kps) {
          g.appendChild(buildKeypointMarker(kp, color, state.overlays.tags));
        }
      }

      if (state.overlays.tags) {
        g.appendChild(buildTagGroup(x0, y0, `#${idx} ${cls}`, color, y0 < 24));
      }
    }

    attachSvgItemListeners(g, idx);
    (isJC ? jcFrag : compFrag).appendChild(g);
  });
  svg.appendChild(jcFrag);
  svg.appendChild(compFrag);
}

function renderGeminiSvg(svg, objects, imgW, imgH) {
  const jcFrag = document.createDocumentFragment();
  const compFrag = document.createDocumentFragment();
  objects.forEach((item, arrIdx) => {
    if (!isItemVisibleOnCanvas(item, "gemini")) return;
    const idx = item.index ?? arrIdx;
    const cls = item.cls || "unknown";
    const color = classColor(cls);
    const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
    const pins = getGeminiPinsPx(item, imgW, imgH);

    const g = svgEl("g", { class: "ov-item", "data-idx": String(idx) });
    const isJC = cls === "junction" || cls === "crossing";

    if (isJC) {
      appendJunctionOrCrossingVisuals(g, idx, cls, color, x0, y0, bw, bh, x0 + bw / 2, y0 + bh / 2);
    } else {
      if (state.overlays.boxes) {
        g.appendChild(svgEl("rect", {
          class: "ov-box-halo",
          x: x0, y: y0, width: bw, height: bh, rx: 3,
        }));
        g.appendChild(svgEl("rect", {
          class: "ov-box",
          x: x0, y: y0, width: bw, height: bh,
          fill: color, "fill-opacity": "0.12",
          stroke: color, rx: 3,
        }));
      }

      if (state.overlays.keypoints && pins.length > 0) {
        for (const kp of pins) {
          g.appendChild(buildKeypointMarker(kp, color, state.overlays.tags));
        }
      }

      if (state.overlays.tags) {
        const parts = [];
        if (item.refdes) parts.push(item.refdes);
        if (item.part_number) parts.push(item.part_number);
        else if (item.value) parts.push(item.value);
        const tagText = parts.length ? `${parts.join(" · ")} (${cls})` : `#${idx} ${cls}`;
        g.appendChild(buildTagGroup(x0, y0, tagText, color, y0 < 26));
      }
    }

    attachSvgItemListeners(g, idx);
    (isJC ? jcFrag : compFrag).appendChild(g);
  });
  svg.appendChild(jcFrag);
  svg.appendChild(compFrag);
}

function renderPortsSvg(svg, ports) {
  const frag = document.createDocumentFragment();
  // Sort by x to alternate above/below labels cleanly when horizontal ports are dense
  const placed = [];

  ports.forEach((port, arrIdx) => {
    if (!isItemVisibleOnCanvas(port, "ports")) return;
    const idx = port.index ?? arrIdx;
    const x = Number(port.x || 0);
    const y = Number(port.y || 0);
    const color = EXT_PORT_COLOR;

    const g = svgEl("g", { class: "ov-item", "data-idx": String(idx) });

    // Alternate label placement if another port is nearby horizontally
    const nearAbove = placed.some((p) => !p.below && Math.abs(p.x - x) < 170 && Math.abs(p.y - y) < 80);
    const placeBelow = y < 56 || nearAbove;
    placed.push({ x, y, below: placeBelow });

    // Optional exact pixel-space post radius ring if annotated
    if (state.overlays.boxes && typeof port.radius === "number" && port.radius > 0) {
      g.appendChild(svgEl("circle", {
        class: "ov-box",
        cx: x.toFixed(1),
        cy: y.toFixed(1),
        r: port.radius.toFixed(1),
        fill: color,
        "fill-opacity": "0.14",
        stroke: color,
      }));
    }

    // Target reticle + core marker
    const anchor = svgEl("g", { transform: `translate(${x.toFixed(1)}, ${y.toFixed(1)})` });
    const scaled = svgEl("g", { class: "ov-scale" });

    if (state.overlays.boxes) {
      scaled.appendChild(svgEl("circle", {
        class: "ov-box-halo",
        cx: 0, cy: 0, r: 15,
      }));
      scaled.appendChild(svgEl("circle", {
        class: "ov-port-ring ov-box",
        cx: 0, cy: 0, r: 12,
        stroke: color,
        fill: color,
        "fill-opacity": "0.14",
      }));
      scaled.appendChild(svgEl("path", {
        d: "M -16 0 H -9 M 9 0 H 16 M 0 -16 V -9 M 0 9 V 16",
        stroke: color,
        "stroke-width": 1.6,
        "stroke-linecap": "round",
      }));
    }

    scaled.appendChild(svgEl("circle", {
      class: "ov-port-core",
      cx: 0, cy: 0, r: 4.5,
      fill: color,
    }));

    if (state.overlays.tags) {
      const pin = port.pin_number ? `[${port.pin_number}] ` : "";
      const lbl = port.label_name || port.label || `Port ${idx}`;
      const tagStr = `${pin}${lbl}`;
      const padX = 6;
      const h = 19;
      const w = Math.max(46, tagStr.length * 6.7 + padX * 2);
      const yOff = placeBelow ? 24 : -(24 + h);

      scaled.appendChild(svgEl("line", {
        class: "ov-port-leader",
        x1: 0,
        y1: placeBelow ? 12 : -12,
        x2: 0,
        y2: placeBelow ? 24 : -24,
        stroke: color,
      }));

      scaled.appendChild(svgEl("rect", {
        class: "ov-tag-bg",
        x: (-w / 2).toFixed(1),
        y: yOff,
        width: w.toFixed(1),
        height: h,
        stroke: color,
      }));

      const t = svgEl("text", {
        class: "ov-tag-text",
        x: (-w / 2 + padX).toFixed(1),
        y: yOff + h / 2,
      });
      t.textContent = tagStr;
      scaled.appendChild(t);
    }

    anchor.appendChild(scaled);
    g.appendChild(anchor);

    attachSvgItemListeners(g, idx);
    frag.appendChild(g);
  });

  svg.appendChild(frag);
}

function renderOcrSvg(svg, tokens, imgW, imgH) {
  const frag = document.createDocumentFragment();
  tokens.forEach((tok, arrIdx) => {
    if (!isItemVisibleOnCanvas(tok, "ocr")) return;
    const idx = tok.index ?? arrIdx;
    const cat = String(tok.category || "other").toLowerCase();
    const color = classColor(cat);
    const [x0, y0, bw, bh] = getBBoxPx(tok, imgW, imgH);

    const g = svgEl("g", { class: "ov-item", "data-idx": String(idx) });
    if (state.overlays.boxes) {
      g.appendChild(svgEl("rect", {
        class: "ov-box-halo",
        x: x0, y: y0, width: bw, height: bh, rx: 2,
      }));
      g.appendChild(svgEl("rect", {
        class: "ov-box",
        x: x0, y: y0, width: bw, height: bh,
        fill: color, "fill-opacity": "0.14",
        stroke: color, rx: 2,
      }));
    }
    if (state.overlays.tags) {
      const dir = tok.orientation === "V" ? "[V] " : "";
      const txt = tok.text && tok.text !== cat ? `${dir}${tok.text}` : `${dir}${cat}`;
      g.appendChild(buildTagGroup(x0, y0, txt, color, y0 < 22));
    }
    attachSvgItemListeners(g, idx);
    frag.appendChild(g);
  });
  svg.appendChild(frag);
}

// ---------------------------------------------------------------------------
// Bidirectional Hover & Click Sync (SVG <-> Right-Hand Table)
// ---------------------------------------------------------------------------

function applySvgStateClass(idx, clsName, enabled) {
  const svg = $("stageSvg");
  for (const prev of svg.querySelectorAll(`.${clsName}`)) {
    prev.classList.remove(clsName);
  }
  if (!enabled || idx === null || idx === undefined) return null;
  const target = svg.querySelector(`.ov-item[data-idx="${idx}"]`);
  if (target) {
    target.classList.add(clsName);
    const editLayer = svg.querySelector(".ov-edit-controls");
    if (editLayer) {
      svg.insertBefore(target, editLayer);
    } else {
      svg.appendChild(target); // Raise to top so labels/pins are unobstructed
    }
  }
  return target;
}

function applyTableStateClass(idx, clsName, enabled) {
  const tbody = $("labelsTableBody");
  for (const prev of tbody.querySelectorAll(`tr.${clsName}`)) {
    prev.classList.remove(clsName);
  }
  if (!enabled || idx === null || idx === undefined) return null;
  const row = tbody.querySelector(`tr[data-idx="${idx}"]`);
  if (row) {
    row.classList.add(clsName);
  }
  return row;
}

function describeItem(idx) {
  const mode = getEffectiveTableMode();
  const detail = state.currentDetail;
  const items = getCurrentModeItems();
  const item = items.find((it, i) => (it.index ?? i) === idx);
  if (!item || !detail) return "";

  const imgW = detail.width || 1000;
  const imgH = detail.height || 1000;

  if (mode === "ports") {
    return `External Port #${idx}: pin ${item.pin_number || "—"} · ${item.label_name || item.label || "unnamed"} · pin (${Math.round(item.x || 0)}, ${Math.round(item.y || 0)} px)`;
  }
  if (mode === "ocr") {
    const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
    return `OCR #${idx}: "${item.text || ""}" (${item.category || "other"}, ${item.orientation || "H"}) · bbox (${Math.round(x0)}, ${Math.round(y0)}, ${Math.round(bw)}×${Math.round(bh)} px)`;
  }
  if (mode === "gemini") {
    const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
    const meta = [item.refdes, item.value, item.part_number].filter(Boolean).join(" · ");
    return `#${idx} ${String(item.cls || "").toUpperCase()}${meta ? ` · ${meta}` : ""} · bbox (${Math.round(x0)}, ${Math.round(y0)}, ${Math.round(bw)}×${Math.round(bh)} px)`;
  }
  const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
  const kps = getYoloKeypointsPx(item, imgW, imgH);
  const pinStr = kps.length ? ` · ${kps.length} pins (${kps.map((k) => k.name).join(", ")})` : "";
  return `#${idx} ${String(item.cls || "").toUpperCase()} · bbox (${Math.round(x0)}, ${Math.round(y0)}, ${Math.round(bw)}×${Math.round(bh)} px)${pinStr}`;
}

function setHoveredItem(idx, source) {
  state.hoveredIdx = idx;
  applySvgStateClass(idx, "is-hovered", idx !== null);
  applyTableStateClass(idx, "is-hovered", idx !== null);

  const hud = $("stageHudHover");
  if (idx !== null) {
    hud.textContent = describeItem(idx);
  } else if (state.selectedIdx !== null) {
    hud.textContent = `Selected: ${describeItem(state.selectedIdx)}`;
  } else {
    hud.textContent = getIdleHudText();
  }
  void source;
}

function selectItem(idx, source) {
  const prevIdx = state.selectedIdx;
  state.selectedIdx = idx;

  // Cancel pin-placement mode if selection changed
  if (state.editor.active && state.editor.tool === "place-kp" && prevIdx !== idx) {
    setEditorTool("select");
  }

  // If clicked from table while its class/junction layer was hidden on canvas, reveal it so highlight is visible
  if (idx !== null && source === "table" && state.activeMode !== "pass1" && state.activeMode !== "pass2") {
    const mode = getEffectiveTableMode();
    const items = getCurrentModeItems();
    const item = items.find((it, i) => (it.index ?? i) === idx);
    if (item && !isItemVisibleOnCanvas(item, mode)) {
      const grp = getItemGroupKey(item, mode);
      state.hiddenClasses.delete(grp);
      if ((mode === "yolo" || mode === "gemini") && (grp === "junction" || grp === "crossing") && !state.overlays.junctions) {
        state.overlays.junctions = true;
        $("toggleJunctions").setAttribute("aria-pressed", "true");
      }
      updateSidebarForMode();
      renderSvgOverlay();
    }
  }

  applySvgStateClass(idx, "is-selected", idx !== null);
  const row = applyTableStateClass(idx, "is-selected", idx !== null);

  if (state.editor.active) {
    renderSvgOverlay();
    syncEditorToolbarUI();
    renderSelectedEditorPanel();
  }

  if (idx !== null) {
    $("stageHudHover").textContent = `Selected: ${describeItem(idx)}`;
    if (source === "svg" && row) {
      row.scrollIntoView({ block: "nearest", behavior: "smooth" });
    } else if (source === "table") {
      // Pan canvas to center the selected box/port if currently outside viewport
      const detail = state.currentDetail;
      const mode = getEffectiveTableMode();
      const items = getCurrentModeItems();
      const item = items.find((it, i) => (it.index ?? i) === idx);
      if (item && detail) {
        if (mode === "ports") {
          stage.panToImagePoint(Number(item.x || 0), Number(item.y || 0));
        } else {
          const [x0, y0, bw, bh] = getBBoxPx(item, detail.width || 1000, detail.height || 1000);
          stage.panToImagePoint(x0 + bw / 2, y0 + bh / 2);
        }
      }
    }
  } else {
    $("stageHudHover").textContent = getIdleHudText();
  }
}

// ---------------------------------------------------------------------------
// Interactive Visual Label Editor (Move, Resize, Keypoints, Draw, Save/Revert)
// ---------------------------------------------------------------------------

function clampNum(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function getYoloClasses() {
  if (Array.isArray(state.summary?.classes) && state.summary.classes.length > 0) {
    return state.summary.classes.map((c) => c.name);
  }
  return [...YOLO_CLASSES];
}

function getPinNamesForClass(cls) {
  const key = String(cls || "").toLowerCase();
  const fromSummary = state.summary?.classes?.find((c) => c.name === key)?.pin_names;
  if (Array.isArray(fromSummary) && fromSummary.length > 0) {
    return fromSummary;
  }
  return YOLO_PIN_NAMES[key] || ["p0", "p1", "p2", "p3"];
}

function getEditableLayers(detail) {
  if (!detail || detail.editable === false) return [];
  if (Array.isArray(detail.editable_layers)) {
    return detail.editable_layers;
  }
  const layers = [];
  if (detail.dataset !== "external_port_examples") {
    layers.push("yolo");
  }
  if ((detail.gemini_objects || []).length > 0) {
    layers.push("gemini");
  }
  if (detail.dataset === "external_port_examples" || (detail.external_ports || []).length > 0) {
    layers.push("ports");
  }
  return layers;
}

function getIdleHudText() {
  if (!state.editor.active) return DEFAULT_STAGE_HUD_TEXT;
  if (state.editor.tool === "draw") {
    if (state.activeMode === "ports") {
      return "Click anywhere on schematic to place a new external port · Esc to cancel";
    }
    return `Click & drag on canvas to draw a new "${state.editor.drawClass}" box · Esc to cancel`;
  }
  if (state.editor.tool === "place-kp") {
    const item = getSelectedDraftItem();
    const slot = state.editor.placingKpSlot;
    const pinName = item?.kp_slots?.[slot]?.name || `p${slot}`;
    return `Click on schematic to place pin "${pinName}" · Esc to cancel`;
  }
  if (state.activeMode === "ports") {
    return "Edit Mode: drag ports to move · click + Add Port to add · Del removes · Space+drag pans";
  }
  return "Edit Mode: drag box to move · 8 handles resize · drag yellow pins (click toggles vis) · Del removes";
}

function updateTabCountsUI() {
  const src = getActiveDataSource();
  $("tabCountYolo").textContent = String((src?.yolo_labels || []).length);
  $("tabCountGemini").textContent = String((src?.gemini_objects || []).length);
  $("tabCountPorts").textContent = String((src?.external_ports || []).length);
  const ocrBadge = $("tabCountOcr");
  if (ocrBadge) {
    ocrBadge.textContent = String((state.currentDetail?.ocr_tokens || []).length);
  }
}

function formatDraftRawYoloTxt() {
  const detail = state.currentDetail;
  const draft = state.editor.draft;
  if (!detail || !draft) return "";
  const imgW = detail.width || stage.width || 1000;
  const imgH = detail.height || stage.height || 1000;
  const classes = getYoloClasses();
  const lines = [];
  for (const item of draft.yolo_labels || []) {
    const cid = Math.max(0, classes.indexOf(item.cls));
    const cx = clampNum(Number(item.cx ?? 0), 0, 1);
    const cy = clampNum(Number(item.cy ?? 0), 0, 1);
    const bw = clampNum(Number(item.w ?? 0), 0, 1);
    const bh = clampNum(Number(item.h ?? 0), 0, 1);
    const kptParts = [];
    for (let s = 0; s < 4; s++) {
      const slot = item.kp_slots?.[s];
      if (slot && slot.vis > 0) {
        const kx = clampNum(Number(slot.x) / imgW, 0, 1);
        const ky = clampNum(Number(slot.y) / imgH, 0, 1);
        kptParts.push(`${kx.toFixed(6)} ${ky.toFixed(6)} ${slot.vis}`);
      } else {
        kptParts.push("0.000000 0.000000 0");
      }
    }
    lines.push(`${cid} ${cx.toFixed(6)} ${cy.toFixed(6)} ${bw.toFixed(6)} ${bh.toFixed(6)} ${kptParts.join(" ")}`);
  }
  return lines.length ? `${lines.join("\n")}\n` : "";
}

function updateRawYoloPreview() {
  const detail = state.currentDetail;
  if (!detail) return;
  const rawTxt = state.editor.active
    ? formatDraftRawYoloTxt()
    : (typeof detail.raw_yolo_txt === "string" ? detail.raw_yolo_txt : "");
  const lines = rawTxt ? rawTxt.trim().split(/\r?\n/).filter(Boolean) : [];
  $("rawYoloLineCount").textContent = `(${lines.length} line${lines.length === 1 ? "" : "s"})`;
  $("rawYoloPre").textContent = rawTxt.trim()
    ? rawTxt
    : (detail.kind === "hard_negative"
      ? "# Empty 0-byte label file (verified hard negative tile — 0 objects)"
      : "# No YOLO-Pose .txt label file for this tile");
  $("btnCopyRawYolo").disabled = !rawTxt.trim();
}

function syncYoloGeomFromPx(item, imgW, imgH) {
  const wf = Math.max(1, imgW);
  const hf = Math.max(1, imgH);
  let [x0, y0, bw, bh] = item.px_bbox.map(Number);
  bw = clampNum(bw, 2, wf);
  bh = clampNum(bh, 2, hf);
  x0 = clampNum(x0, 0, Math.max(0, wf - bw));
  y0 = clampNum(y0, 0, Math.max(0, hf - bh));
  item.px_bbox = [
    Math.round(x0 * 100) / 100,
    Math.round(y0 * 100) / 100,
    Math.round(bw * 100) / 100,
    Math.round(bh * 100) / 100,
  ];
  item.x = Number((x0 / wf).toFixed(6));
  item.y = Number((y0 / hf).toFixed(6));
  item.w = Number((bw / wf).toFixed(6));
  item.h = Number((bh / hf).toFixed(6));
  item.cx = Number(((x0 + bw / 2) / wf).toFixed(6));
  item.cy = Number(((y0 + bh / 2) / hf).toFixed(6));
}

function syncYoloKeypointsFromSlots(item, imgW, imgH) {
  const wf = Math.max(1, imgW);
  const hf = Math.max(1, imgH);
  const pinNames = getPinNamesForClass(item.cls);
  const pxKps = [];
  const normKps = [];
  for (let s = 0; s < 4; s++) {
    const slot = item.kp_slots[s];
    slot.slot = s;
    slot.name = pinNames[s] || `k${s}`;
    if (slot.vis > 0) {
      slot.x = Math.round(clampNum(Number(slot.x) || 0, 0, wf) * 100) / 100;
      slot.y = Math.round(clampNum(Number(slot.y) || 0, 0, hf) * 100) / 100;
      pxKps.push({ name: slot.name, x: slot.x, y: slot.y, vis: slot.vis, slot: s });
      normKps.push({
        name: slot.name,
        x: Number((slot.x / wf).toFixed(6)),
        y: Number((slot.y / hf).toFixed(6)),
        vis: slot.vis,
        slot: s,
      });
    }
  }
  item.px_keypoints = pxKps;
  item.keypoints = normKps;
}

function syncGeminiGeomFromPx(item, imgW, imgH) {
  const wf = Math.max(1, imgW);
  const hf = Math.max(1, imgH);
  let [x0, y0, bw, bh] = item.px_bbox.map(Number);
  bw = clampNum(bw, 2, wf);
  bh = clampNum(bh, 2, hf);
  x0 = clampNum(x0, 0, Math.max(0, wf - bw));
  y0 = clampNum(y0, 0, Math.max(0, hf - bh));
  item.px_bbox = [
    Math.round(x0 * 100) / 100,
    Math.round(y0 * 100) / 100,
    Math.round(bw * 100) / 100,
    Math.round(bh * 100) / 100,
  ];
  item.norm_bbox = [
    Number((x0 / wf).toFixed(6)),
    Number((y0 / hf).toFixed(6)),
    Number((bw / wf).toFixed(6)),
    Number((bh / hf).toFixed(6)),
  ];
}

function syncPortGeom(port, imgW, imgH) {
  const wf = Math.max(1, imgW);
  const hf = Math.max(1, imgH);
  port.x = Math.round(clampNum(Number(port.x) || 0, 0, wf) * 100) / 100;
  port.y = Math.round(clampNum(Number(port.y) || 0, 0, hf) * 100) / 100;
  port.norm_x = Number((port.x / wf).toFixed(6));
  port.norm_y = Number((port.y / hf).toFixed(6));
}

function cloneDetailToDraft(detail) {
  const imgW = detail.width || stage.width || 1000;
  const imgH = detail.height || stage.height || 1000;
  const classes = getYoloClasses();

  const yolo_labels = (detail.yolo_labels || []).map((lbl, idx) => {
    const cls = String(lbl.cls || "res").toLowerCase();
    const pinNames = getPinNamesForClass(cls);
    const kpSlots = Array.from({ length: 4 }, (_, s) => ({
      slot: s,
      name: pinNames[s] || `k${s}`,
      x: 0,
      y: 0,
      vis: 0,
    }));
    const existingKps = getYoloKeypointsPx(lbl, imgW, imgH);
    const usedSlots = new Set();
    existingKps.forEach((kp, seqIdx) => {
      let slotIdx = pinNames.indexOf(kp.name);
      if (slotIdx < 0 || usedSlots.has(slotIdx)) {
        slotIdx = seqIdx;
        while (usedSlots.has(slotIdx) && slotIdx < 4) slotIdx += 1;
      }
      if (slotIdx >= 0 && slotIdx < 4) {
        kpSlots[slotIdx] = {
          slot: slotIdx,
          name: pinNames[slotIdx] || kp.name || `k${slotIdx}`,
          x: Number(kp.x) || 0,
          y: Number(kp.y) || 0,
          vis: kp.vis === 1 ? 1 : 2,
        };
        usedSlots.add(slotIdx);
      }
    });

    const [x0, y0, bw, bh] = getBBoxPx(lbl, imgW, imgH);
    const item = {
      index: idx,
      class_id: classes.indexOf(cls) >= 0 ? classes.indexOf(cls) : (lbl.class_id ?? 0),
      cls,
      px_bbox: [x0, y0, bw, bh],
      kp_slots: kpSlots,
      px_keypoints: [],
      keypoints: [],
    };
    syncYoloGeomFromPx(item, imgW, imgH);
    syncYoloKeypointsFromSlots(item, imgW, imgH);
    return item;
  });

  const gemini_objects = (detail.gemini_objects || []).map((obj, idx) => {
    const [x0, y0, bw, bh] = getBBoxPx(obj, imgW, imgH);
    const item = {
      index: idx,
      cls: String(obj.cls || "res").toLowerCase(),
      px_bbox: [x0, y0, bw, bh],
      norm_bbox: [0, 0, 0, 0],
      refdes: obj.refdes || "",
      value: obj.value || "",
      part_number: obj.part_number || "",
      notes: obj.notes || "",
      pins: Array.isArray(obj.pins) ? structuredClone(obj.pins) : [],
    };
    syncGeminiGeomFromPx(item, imgW, imgH);
    return item;
  });

  const external_ports = (detail.external_ports || []).map((pt, idx) => {
    const port = {
      index: idx,
      x: Number(pt.x || 0),
      y: Number(pt.y || 0),
      norm_x: Number(pt.norm_x || 0),
      norm_y: Number(pt.norm_y || 0),
      pin_number: pt.pin_number || "",
      label_name: pt.label_name || pt.label || "",
      edge_side: String(pt.edge_side || "BOARD").toUpperCase(),
      kind: pt.kind || "terminal_post",
      radius: pt.radius !== undefined && pt.radius !== null ? Number(pt.radius) : null,
    };
    syncPortGeom(port, imgW, imgH);
    return port;
  });

  return { yolo_labels, gemini_objects, external_ports };
}

function reindexLayerItems(layer) {
  const draft = state.editor.draft;
  if (!draft) return;
  const arr = layer === "yolo" ? draft.yolo_labels : layer === "gemini" ? draft.gemini_objects : draft.external_ports;
  arr.forEach((it, i) => {
    it.index = i;
  });
}

function captureEditorSnapshot() {
  return {
    draft: structuredClone(state.editor.draft),
    selectedIdx: state.selectedIdx,
    modifiedLayers: [...state.editor.modifiedLayers],
    dirty: state.editor.dirty,
  };
}

function pushUndoSnapshot(beforeSnap, modifiedLayer) {
  state.editor.undoStack.push(beforeSnap);
  if (state.editor.undoStack.length > 80) {
    state.editor.undoStack.shift();
  }
  state.editor.redoStack = [];
  if (modifiedLayer) {
    state.editor.modifiedLayers.add(modifiedLayer);
  }
  state.editor.dirty = true;
  syncEditorToolbarUI();
}

function applyEditorSnapshot(snap) {
  state.editor.draft = structuredClone(snap.draft);
  state.selectedIdx = snap.selectedIdx;
  state.editor.modifiedLayers = new Set(snap.modifiedLayers);
  state.editor.dirty = snap.dirty;
  if (state.editor.tool === "place-kp") {
    setEditorTool("select");
  }
  refreshAfterEditorMutation();
}

function undoEdit() {
  if (!state.editor.active || state.editor.undoStack.length === 0) return;
  const currentSnap = captureEditorSnapshot();
  const prevSnap = state.editor.undoStack.pop();
  state.editor.redoStack.push(currentSnap);
  applyEditorSnapshot(prevSnap);
  showToast("Undid last change", 1400);
}

function redoEdit() {
  if (!state.editor.active || state.editor.redoStack.length === 0) return;
  const currentSnap = captureEditorSnapshot();
  const nextSnap = state.editor.redoStack.pop();
  state.editor.undoStack.push(currentSnap);
  applyEditorSnapshot(nextSnap);
  showToast("Redid change", 1400);
}

function getSelectedDraftItem() {
  if (!state.editor.active || state.selectedIdx === null) return null;
  const items = getCurrentModeItems();
  return items.find((it, i) => (it.index ?? i) === state.selectedIdx) || null;
}

function confirmDiscardUnsavedChanges(actionDesc = "continue") {
  if (!state.editor.active || !state.editor.dirty) return true;
  return window.confirm(`You have unsaved label edits. Discard changes and ${actionDesc}?`);
}

function setEditorTool(tool, kpSlot = null) {
  state.editor.tool = tool;
  state.editor.placingKpSlot = tool === "place-kp" ? kpSlot : null;
  const vp = $("stageViewport");
  vp.classList.toggle("is-draw-mode", state.editor.active && tool === "draw");
  vp.classList.toggle("is-place-kp-mode", state.editor.active && tool === "place-kp");
  syncEditorToolbarUI();
  if (state.editor.active && tool !== "select") {
    $("stageHudHover").textContent = getIdleHudText();
  } else if (state.editor.active) {
    $("stageHudHover").textContent = state.selectedIdx !== null
      ? `Selected: ${describeItem(state.selectedIdx)}`
      : getIdleHudText();
  }
  if (state.editor.active) {
    renderSelectedEditorPanel();
  }
}

function populateEditorSelectors() {
  const detail = state.currentDetail;
  if (!detail) return;
  const layerLabels = {
    yolo: "YOLO-Pose Labels",
    gemini: "Gemini Audited Objects",
    ports: "External Ports",
  };
  const editableLayers = getEditableLayers(detail);
  const layerSelect = $("editorLayerSelect");
  layerSelect.textContent = "";
  for (const layer of editableLayers) {
    const opt = document.createElement("option");
    opt.value = layer;
    opt.textContent = layerLabels[layer] || layer;
    layerSelect.appendChild(opt);
  }
  if (editableLayers.includes(state.activeMode)) {
    layerSelect.value = state.activeMode;
  }

  const drawClsWrap = $("editorDrawClassWrap");
  const drawClsSel = $("editorDrawClass");
  if (state.activeMode === "ports") {
    drawClsWrap.hidden = true;
  } else {
    drawClsWrap.hidden = false;
    const list = state.activeMode === "gemini" ? GEMINI_CLASSES : getYoloClasses();
    drawClsSel.textContent = "";
    for (const clsName of list) {
      const opt = document.createElement("option");
      opt.value = clsName;
      opt.textContent = clsName;
      drawClsSel.appendChild(opt);
    }
    if (!list.includes(state.editor.drawClass)) {
      state.editor.drawClass = list[0] || "res";
    }
    drawClsSel.value = state.editor.drawClass;
  }
}

function syncEditorToolbarUI() {
  const ed = state.editor;
  const active = ed.active;
  $("editorToolbar").hidden = !active;
  $("selectedEditorPanel").hidden = !active;
  $("inspectorDialog").classList.toggle("is-editing", active);
  $("stageViewport").classList.toggle("is-edit-mode", active);

  const toggleBtn = $("btnToggleEditMode");
  toggleBtn.setAttribute("aria-pressed", active ? "true" : "false");
  toggleBtn.textContent = active ? "Done Editing" : "Edit Labels";

  $("unsavedBadge").hidden = !(active && ed.dirty);
  $("btnRevertOriginal").hidden = !state.currentDetail?.has_backup;

  if (!active) return;

  populateEditorSelectors();

  const isPorts = state.activeMode === "ports";
  const drawBtn = $("btnToolDraw");
  drawBtn.textContent = isPorts ? "+ Add Port" : "+ Draw Box";
  drawBtn.title = isPorts
    ? "Click on canvas to place a new external port (B)"
    : "Click and drag to draw a new bounding box (B)";

  $("btnToolSelect").classList.toggle("active", ed.tool === "select");
  $("btnToolSelect").setAttribute("aria-pressed", ed.tool === "select" ? "true" : "false");
  drawBtn.classList.toggle("active", ed.tool === "draw");
  drawBtn.setAttribute("aria-pressed", ed.tool === "draw" ? "true" : "false");

  $("btnDeleteSelected").disabled = state.selectedIdx === null;
  $("btnUndo").disabled = ed.undoStack.length === 0;
  $("btnRedo").disabled = ed.redoStack.length === 0;
  $("btnSaveEdits").disabled = !ed.dirty || ed.saving;
  $("btnSaveEdits").textContent = ed.saving ? "Saving…" : "Save Changes";
}

function enterEditMode() {
  const detail = state.currentDetail;
  if (!detail) return;
  if (state.activeWorkspace !== "labels") {
    setInspectorWorkspace("labels");
  }
  const editableLayers = getEditableLayers(detail);
  if (!editableLayers.length) {
    showToast("This tile has no editable label layers.", 2600, true);
    return;
  }

  state.editor.draft = cloneDetailToDraft(detail);
  state.editor.active = true;
  state.editor.tool = "select";
  state.editor.placingKpSlot = null;
  state.editor.dirty = false;
  state.editor.saving = false;
  state.editor.modifiedLayers = new Set();
  state.editor.undoStack = [];
  state.editor.redoStack = [];
  state.editor.drag = null;

  // Ensure active mode is an editable vector layer on the raw schematic
  const wasBaked = state.activeMode === "pass1" || state.activeMode === "pass2";
  if (!editableLayers.includes(state.activeMode)) {
    state.activeMode = editableLayers[0];
    state.selectedIdx = null;
    state.hiddenClasses.clear();
  }
  if (!state.overlays.boxes) {
    state.overlays.boxes = true;
    $("toggleBoxes").setAttribute("aria-pressed", "true");
  }

  syncModeTabsUI();
  syncEditorToolbarUI();
  updateTabCountsUI();
  updateSidebarForMode();
  updateRawYoloPreview();
  renderSelectedEditorPanel();
  $("stageHudHover").textContent = getIdleHudText();

  if (wasBaked) {
    loadStageImageForMode(false);
  } else {
    renderSvgOverlay();
  }
}

function exitEditMode(force = false) {
  if (!state.editor.active) return;
  if (!force && !confirmDiscardUnsavedChanges("exit edit mode")) return;

  state.editor.active = false;
  state.editor.tool = "select";
  state.editor.placingKpSlot = null;
  state.editor.dirty = false;
  state.editor.saving = false;
  state.editor.modifiedLayers = new Set();
  state.editor.draft = null;
  state.editor.undoStack = [];
  state.editor.redoStack = [];
  state.editor.drag = null;
  hidePinTooltip();

  $("stageViewport").classList.remove("is-edit-mode", "is-draw-mode", "is-place-kp-mode");
  syncModeTabsUI();
  syncEditorToolbarUI();
  updateTabCountsUI();
  updateSidebarForMode();
  updateRawYoloPreview();
  renderSvgOverlay();
  $("stageHudHover").textContent = state.selectedIdx !== null
    ? `Selected: ${describeItem(state.selectedIdx)}`
    : DEFAULT_STAGE_HUD_TEXT;
}

function refreshAfterEditorMutation() {
  updateTabCountsUI();
  updateSidebarForMode();
  updateRawYoloPreview();
  renderSvgOverlay();
  syncEditorToolbarUI();
  renderSelectedEditorPanel();
  $("stageHudHover").textContent = state.selectedIdx !== null
    ? `Selected: ${describeItem(state.selectedIdx)}`
    : getIdleHudText();
}

function deleteSelectedAnnotation() {
  if (!state.editor.active || state.selectedIdx === null) return;
  const layer = state.activeMode;
  const draft = state.editor.draft;
  if (!draft) return;

  const list = layer === "yolo"
    ? draft.yolo_labels
    : layer === "gemini"
      ? draft.gemini_objects
      : draft.external_ports;
  const pos = list.findIndex((it, i) => (it.index ?? i) === state.selectedIdx);
  if (pos < 0) return;

  const beforeSnap = captureEditorSnapshot();
  const removed = list.splice(pos, 1)[0];
  reindexLayerItems(layer);
  state.selectedIdx = null;
  state.hoveredIdx = null;
  if (state.editor.tool === "place-kp") {
    setEditorTool("select");
  }
  pushUndoSnapshot(beforeSnap, layer);
  refreshAfterEditorMutation();
  const labelDesc = layer === "ports"
    ? `port "${removed.label_name || removed.pin_number || pos}"`
    : `${removed.cls || "annotation"}`;
  showToast(`Deleted ${labelDesc} (Ctrl/Cmd+Z to undo)`, 2200);
}

// ---------------------------------------------------------------------------
// Interactive SVG Resize & Keypoint Handles
// ---------------------------------------------------------------------------

function showPinTooltip(clientX, clientY, text) {
  const tip = $("stagePinTooltip");
  const rect = $("stageViewport").getBoundingClientRect();
  tip.textContent = text;
  tip.style.left = `${Math.round(clientX - rect.left)}px`;
  tip.style.top = `${Math.round(clientY - rect.top)}px`;
  tip.hidden = false;
}

function hidePinTooltip() {
  $("stagePinTooltip").hidden = true;
}

function renderEditHandlesSvg(svg, imgW, imgH) {
  const old = svg.querySelector(".ov-edit-controls");
  if (old) old.remove();

  const item = getSelectedDraftItem();
  if (!item) return;

  const controls = svgEl("g", { class: "ov-edit-controls" });
  const mode = state.activeMode;

  if (mode === "yolo" || mode === "gemini") {
    const [x0, y0, bw, bh] = getBBoxPx(item, imgW, imgH);
    const color = classColor(item.cls);

    // Crisp selection dashed frame
    controls.appendChild(svgEl("rect", {
      class: "ov-edit-selection-frame",
      x: x0,
      y: y0,
      width: bw,
      height: bh,
      rx: 2,
    }));

    // 8 Corner & Edge Resize Handles (inverse-scaled so always crisp & grabbable)
    for (const h of RESIZE_HANDLES) {
      const hx = x0 + h.fx * bw;
      const hy = y0 + h.fy * bh;
      const anchor = svgEl("g", {
        class: "ov-resize-handle-group",
        "data-handle": h.id,
        transform: `translate(${hx.toFixed(1)}, ${hy.toFixed(1)})`,
        style: `cursor:${h.cursor}`,
      });
      const scaled = svgEl("g", { class: "ov-scale" });
      scaled.appendChild(svgEl("rect", {
        class: "ov-resize-handle-hit",
        x: -9,
        y: -9,
        width: 18,
        height: 18,
      }));
      scaled.appendChild(svgEl("rect", {
        class: "ov-resize-handle-box",
        x: -4.5,
        y: -4.5,
        width: 9,
        height: 9,
      }));
      anchor.appendChild(scaled);
      controls.appendChild(anchor);
    }

    // Draggable Keypoint Handles for Selected YOLO Box
    if (mode === "yolo" && Array.isArray(item.kp_slots)) {
      for (const kp of item.kp_slots) {
        if (!kp || kp.vis <= 0) continue;
        const anchor = svgEl("g", {
          class: "ov-pin-handle",
          "data-kp-slot": String(kp.slot),
          transform: `translate(${kp.x.toFixed(1)}, ${kp.y.toFixed(1)})`,
        });
        const scaled = svgEl("g", { class: "ov-scale" });
        const isOccluded = kp.vis === 1;
        scaled.appendChild(svgEl("circle", {
          class: "ov-pin-handle-hit",
          cx: 0,
          cy: 0,
          r: 12,
        }));
        scaled.appendChild(svgEl("circle", {
          class: isOccluded ? "ov-pin-occluded" : "ov-pin-dot",
          cx: 0,
          cy: 0,
          r: 5.5,
          fill: isOccluded ? "#0a0e14" : "#facc15",
          stroke: isOccluded ? color : "#0a0e14",
        }));

        const txt = kp.name || `k${kp.slot}`;
        const labelW = Math.max(18, txt.length * 6.2 + 8);
        scaled.appendChild(svgEl("rect", {
          class: "ov-pin-label-bg",
          x: 8,
          y: -8,
          width: labelW.toFixed(1),
          height: 14,
          stroke: "#facc15",
          "stroke-width": 0.9,
        }));
        const label = svgEl("text", {
          class: "ov-pin-label",
          x: 11,
          y: -1,
        });
        label.textContent = txt;
        scaled.appendChild(label);

        anchor.addEventListener("pointerenter", (ev) => {
          if (!state.editor.drag) {
            const visTxt = kp.vis === 2 ? "visible" : "occluded";
            showPinTooltip(
              ev.clientX,
              ev.clientY,
              `Pin ${txt} (${visTxt}) · (${Math.round(kp.x)}, ${Math.round(kp.y)}) px · Drag or click`
            );
          }
        });
        anchor.addEventListener("pointerleave", () => {
          if (!state.editor.drag) hidePinTooltip();
        });

        anchor.appendChild(scaled);
        controls.appendChild(anchor);
      }
    }
  }

  svg.appendChild(controls);
}

function renderDrawPreviewSvg(x0, y0, bw, bh, clsName) {
  const svg = $("stageSvg");
  let preview = svg.querySelector("#ovDrawPreview");
  if (!preview) {
    preview = svgEl("g", { id: "ovDrawPreview" });
    svg.appendChild(preview);
  }
  preview.textContent = "";
  const color = classColor(clsName);
  preview.appendChild(svgEl("rect", {
    class: "ov-draw-preview-rect",
    x: x0,
    y: y0,
    width: Math.max(1, bw),
    height: Math.max(1, bh),
    fill: color,
    stroke: color,
    rx: 2,
  }));
  preview.appendChild(buildTagGroup(x0, y0, `+ ${clsName} (${Math.round(bw)}×${Math.round(bh)})`, color, y0 < 24));
}

function clearDrawPreviewSvg() {
  const preview = $("stageSvg").querySelector("#ovDrawPreview");
  if (preview) preview.remove();
}

// ---------------------------------------------------------------------------
// Canvas Drag / Resize / Keypoint Drag / Draw Box Pointer Engine
// ---------------------------------------------------------------------------

function inferEdgeSideFromPoint(px, py, imgW, imgH) {
  const dL = px / Math.max(1, imgW);
  const dR = (imgW - px) / Math.max(1, imgW);
  const dT = py / Math.max(1, imgH);
  const dB = (imgH - py) / Math.max(1, imgH);
  const minD = Math.min(dL, dR, dT, dB);
  if (minD > 0.18) return "BOARD";
  if (minD === dL) return "L";
  if (minD === dR) return "R";
  if (minD === dT) return "T";
  return "B";
}

function createNewBoxInDraft(x0, y0, bw, bh) {
  const detail = state.currentDetail;
  const draft = state.editor.draft;
  if (!detail || !draft) return;
  const imgW = detail.width || stage.width || 1000;
  const imgH = detail.height || stage.height || 1000;
  const mode = state.activeMode;
  const cls = state.editor.drawClass || "res";

  if (mode === "yolo") {
    const classes = getYoloClasses();
    const pinNames = getPinNamesForClass(cls);
    const kpSlots = Array.from({ length: 4 }, (_, s) => ({
      slot: s,
      name: pinNames[s] || `k${s}`,
      x: 0,
      y: 0,
      vis: 0,
    }));
    // Automatically place center keypoint for 1-pin junction/crossing
    if (cls === "junction" || cls === "crossing") {
      kpSlots[0].x = x0 + bw / 2;
      kpSlots[0].y = y0 + bh / 2;
      kpSlots[0].vis = 2;
    }
    const newItem = {
      index: draft.yolo_labels.length,
      class_id: Math.max(0, classes.indexOf(cls)),
      cls,
      px_bbox: [x0, y0, bw, bh],
      kp_slots: kpSlots,
      px_keypoints: [],
      keypoints: [],
    };
    syncYoloGeomFromPx(newItem, imgW, imgH);
    syncYoloKeypointsFromSlots(newItem, imgW, imgH);
    draft.yolo_labels.push(newItem);
    return newItem.index;
  }

  if (mode === "gemini") {
    const newItem = {
      index: draft.gemini_objects.length,
      cls,
      px_bbox: [x0, y0, bw, bh],
      norm_bbox: [0, 0, 0, 0],
      refdes: "",
      value: "",
      part_number: "",
      notes: "",
      pins: [],
    };
    syncGeminiGeomFromPx(newItem, imgW, imgH);
    draft.gemini_objects.push(newItem);
    return newItem.index;
  }

  return null;
}

function wireCanvasEditorEvents() {
  const viewport = $("stageViewport");

  viewport.addEventListener("pointerdown", (e) => {
    if (!state.editor.active || e.button !== 0 || state.spacePan) return;
    const detail = state.currentDetail;
    const draft = state.editor.draft;
    if (!detail || !draft || !stage.width || !stage.height) return;

    const imgW = detail.width || stage.width;
    const imgH = detail.height || stage.height;
    const rawPt = stage.clientToImage(e.clientX, e.clientY);
    const pt = {
      x: clampNum(rawPt.x, 0, imgW),
      y: clampNum(rawPt.y, 0, imgH),
    };

    // 1. Place Keypoint mode
    if (state.editor.tool === "place-kp" && state.activeMode === "yolo") {
      const item = getSelectedDraftItem();
      const slotIdx = state.editor.placingKpSlot;
      if (item && slotIdx !== null && item.kp_slots?.[slotIdx]) {
        e.preventDefault();
        e.stopPropagation();
        const beforeSnap = captureEditorSnapshot();
        item.kp_slots[slotIdx].x = pt.x;
        item.kp_slots[slotIdx].y = pt.y;
        item.kp_slots[slotIdx].vis = 2;
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "yolo");
        state.editor.suppressClickOnce = true;
        setEditorTool("select");
        refreshAfterEditorMutation();
        showToast(`Placed pin "${item.kp_slots[slotIdx].name}" at (${Math.round(pt.x)}, ${Math.round(pt.y)})`, 1800);
        setTimeout(() => { state.editor.suppressClickOnce = false; }, 50);
      }
      return;
    }

    // 2. Draw Box / Add Port mode
    if (state.editor.tool === "draw") {
      e.preventDefault();
      e.stopPropagation();
      if (state.activeMode === "ports") {
        const beforeSnap = captureEditorSnapshot();
        const newPort = {
          index: draft.external_ports.length,
          x: pt.x,
          y: pt.y,
          norm_x: 0,
          norm_y: 0,
          pin_number: "",
          label_name: `P${draft.external_ports.length + 1}`,
          edge_side: inferEdgeSideFromPoint(pt.x, pt.y, imgW, imgH),
          kind: "terminal_post",
          radius: 10,
        };
        syncPortGeom(newPort, imgW, imgH);
        draft.external_ports.push(newPort);
        state.selectedIdx = newPort.index;
        pushUndoSnapshot(beforeSnap, "ports");
        state.editor.suppressClickOnce = true;
        setEditorTool("select");
        refreshAfterEditorMutation();
        showToast(`Added external port at (${Math.round(pt.x)}, ${Math.round(pt.y)})`, 1800);
        setTimeout(() => { state.editor.suppressClickOnce = false; }, 50);
        return;
      }

      state.editor.drag = {
        kind: "draw-box",
        pointerId: e.pointerId,
        startImg: pt,
        curImg: pt,
        beforeSnap: captureEditorSnapshot(),
        moved: false,
      };
      try { viewport.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      renderDrawPreviewSvg(pt.x, pt.y, 1, 1, state.editor.drawClass);
      return;
    }

    // 3. Resize Handle hit (highest priority over box body)
    const resizeEl = e.target.closest?.(".ov-resize-handle-group");
    if (resizeEl && state.selectedIdx !== null) {
      const item = getSelectedDraftItem();
      if (item && Array.isArray(item.px_bbox)) {
        e.preventDefault();
        e.stopPropagation();
        state.editor.drag = {
          kind: "resize-box",
          pointerId: e.pointerId,
          handle: resizeEl.dataset.handle,
          idx: state.selectedIdx,
          startClient: { x: e.clientX, y: e.clientY },
          startImg: pt,
          origBBox: [...item.px_bbox],
          beforeSnap: captureEditorSnapshot(),
          moved: false,
        };
        try { viewport.setPointerCapture(e.pointerId); } catch { /* ignore */ }
        return;
      }
    }

    // 4. Keypoint Handle hit
    const kpEl = e.target.closest?.(".ov-pin-handle");
    if (kpEl && state.selectedIdx !== null && state.activeMode === "yolo") {
      const slotIdx = Number(kpEl.dataset.kpSlot);
      const item = getSelectedDraftItem();
      if (item && item.kp_slots?.[slotIdx]) {
        e.preventDefault();
        e.stopPropagation();
        state.editor.drag = {
          kind: "drag-kp",
          pointerId: e.pointerId,
          slot: slotIdx,
          idx: state.selectedIdx,
          startClient: { x: e.clientX, y: e.clientY },
          startImg: pt,
          origKp: { ...item.kp_slots[slotIdx] },
          beforeSnap: captureEditorSnapshot(),
          moved: false,
        };
        try { viewport.setPointerCapture(e.pointerId); } catch { /* ignore */ }
        return;
      }
    }

    // 5. Box or External Port hit -> select & prepare move drag
    const itemEl = e.target.closest?.(".ov-item");
    if (itemEl) {
      const idx = Number(itemEl.dataset.idx);
      if (Number.isFinite(idx)) {
        e.preventDefault();
        e.stopPropagation();
        if (state.selectedIdx !== idx) {
          selectItem(idx, "svg");
        }
        const item = getSelectedDraftItem();
        if (!item) return;

        if (state.activeMode === "ports") {
          state.editor.drag = {
            kind: "move-port",
            pointerId: e.pointerId,
            idx,
            startClient: { x: e.clientX, y: e.clientY },
            startImg: pt,
            origX: Number(item.x || 0),
            origY: Number(item.y || 0),
            beforeSnap: captureEditorSnapshot(),
            moved: false,
          };
        } else {
          state.editor.drag = {
            kind: "move-box",
            pointerId: e.pointerId,
            idx,
            startClient: { x: e.clientX, y: e.clientY },
            startImg: pt,
            origBBox: [...item.px_bbox],
            origKps: item.kp_slots ? structuredClone(item.kp_slots) : null,
            beforeSnap: captureEditorSnapshot(),
            moved: false,
          };
        }
        try { viewport.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      }
    }
  });

  window.addEventListener("pointermove", (e) => {
    const drag = state.editor.drag;
    if (!drag || e.pointerId !== drag.pointerId) return;
    const detail = state.currentDetail;
    if (!detail) return;
    const imgW = detail.width || stage.width || 1000;
    const imgH = detail.height || stage.height || 1000;
    const rawPt = stage.clientToImage(e.clientX, e.clientY);
    const pt = {
      x: clampNum(rawPt.x, 0, imgW),
      y: clampNum(rawPt.y, 0, imgH),
    };

    if (drag.kind === "draw-box") {
      drag.curImg = pt;
      drag.moved = true;
      const rx = Math.min(drag.startImg.x, pt.x);
      const ry = Math.min(drag.startImg.y, pt.y);
      const rw = Math.abs(pt.x - drag.startImg.x);
      const rh = Math.abs(pt.y - drag.startImg.y);
      renderDrawPreviewSvg(rx, ry, rw, rh, state.editor.drawClass);
      return;
    }

    const screenDist = Math.hypot(e.clientX - drag.startClient.x, e.clientY - drag.startClient.y);
    if (!drag.moved && screenDist < 2.5) return;
    drag.moved = true;

    const item = getSelectedDraftItem();
    if (!item) return;

    if (drag.kind === "move-box") {
      const [ox, oy, ow, oh] = drag.origBBox;
      const dx = pt.x - drag.startImg.x;
      const dy = pt.y - drag.startImg.y;
      const nx = clampNum(ox + dx, 0, Math.max(0, imgW - ow));
      const ny = clampNum(oy + dy, 0, Math.max(0, imgH - oh));
      const actualDx = nx - ox;
      const actualDy = ny - oy;
      item.px_bbox = [nx, ny, ow, oh];
      if (state.activeMode === "yolo") {
        syncYoloGeomFromPx(item, imgW, imgH);
        if (drag.origKps && item.kp_slots) {
          for (let s = 0; s < 4; s++) {
            const orig = drag.origKps[s];
            if (orig && orig.vis > 0) {
              item.kp_slots[s].x = clampNum(orig.x + actualDx, 0, imgW);
              item.kp_slots[s].y = clampNum(orig.y + actualDy, 0, imgH);
            }
          }
          syncYoloKeypointsFromSlots(item, imgW, imgH);
        }
      } else {
        syncGeminiGeomFromPx(item, imgW, imgH);
      }
      renderSvgOverlay();
      updateLiveCoordInputs(item);
      return;
    }

    if (drag.kind === "resize-box") {
      const [ox, oy, ow, oh] = drag.origBBox;
      let x0 = ox;
      let y0 = oy;
      let x1 = ox + ow;
      let y1 = oy + oh;
      const minSize = 4;
      const h = drag.handle;
      if (h.includes("w")) x0 = clampNum(pt.x, 0, x1 - minSize);
      if (h.includes("e")) x1 = clampNum(pt.x, x0 + minSize, imgW);
      if (h.includes("n")) y0 = clampNum(pt.y, 0, y1 - minSize);
      if (h.includes("s")) y1 = clampNum(pt.y, y0 + minSize, imgH);
      item.px_bbox = [x0, y0, x1 - x0, y1 - y0];
      if (state.activeMode === "yolo") {
        syncYoloGeomFromPx(item, imgW, imgH);
        if ((item.cls === "junction" || item.cls === "crossing") && item.kp_slots?.[0]?.vis > 0) {
          item.kp_slots[0].x = x0 + (x1 - x0) / 2;
          item.kp_slots[0].y = y0 + (y1 - y0) / 2;
          syncYoloKeypointsFromSlots(item, imgW, imgH);
        }
      } else {
        syncGeminiGeomFromPx(item, imgW, imgH);
      }
      renderSvgOverlay();
      updateLiveCoordInputs(item);
      return;
    }

    if (drag.kind === "drag-kp") {
      const slot = item.kp_slots?.[drag.slot];
      if (!slot) return;
      slot.x = pt.x;
      slot.y = pt.y;
      syncYoloKeypointsFromSlots(item, imgW, imgH);
      renderSvgOverlay();
      updateLiveCoordInputs(item);
      const visTxt = slot.vis === 2 ? "visible" : "occluded";
      showPinTooltip(
        e.clientX,
        e.clientY,
        `Pin ${slot.name} (${visTxt}) · (${Math.round(slot.x)}, ${Math.round(slot.y)}) px`
      );
      return;
    }

    if (drag.kind === "move-port") {
      item.x = clampNum(drag.origX + (pt.x - drag.startImg.x), 0, imgW);
      item.y = clampNum(drag.origY + (pt.y - drag.startImg.y), 0, imgH);
      syncPortGeom(item, imgW, imgH);
      renderSvgOverlay();
      updateLiveCoordInputs(item);
    }
  });

  const endDrag = (e) => {
    const drag = state.editor.drag;
    if (!drag || e.pointerId !== drag.pointerId) return;
    state.editor.drag = null;
    try { viewport.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
    hidePinTooltip();

    if (drag.kind === "draw-box") {
      clearDrawPreviewSvg();
      const rx = Math.min(drag.startImg.x, drag.curImg.x);
      const ry = Math.min(drag.startImg.y, drag.curImg.y);
      const rw = Math.abs(drag.curImg.x - drag.startImg.x);
      const rh = Math.abs(drag.curImg.y - drag.startImg.y);
      if (rw >= 4 && rh >= 4) {
        const newIdx = createNewBoxInDraft(rx, ry, rw, rh);
        if (newIdx !== null) {
          state.selectedIdx = newIdx;
          pushUndoSnapshot(drag.beforeSnap, state.activeMode);
          state.editor.suppressClickOnce = true;
          setEditorTool("select");
          refreshAfterEditorMutation();
          const row = $("labelsTableBody").querySelector(`tr[data-idx="${newIdx}"]`);
          row?.scrollIntoView({ block: "nearest", behavior: "smooth" });
          showToast(`Added ${state.editor.drawClass} box #${newIdx}`, 1800);
          setTimeout(() => { state.editor.suppressClickOnce = false; }, 50);
        }
      }
      return;
    }

    if (drag.kind === "drag-kp" && !drag.moved) {
      // Single click on a keypoint toggles visible(2) <-> occluded(1)
      const detail = state.currentDetail;
      const item = getSelectedDraftItem();
      const slot = item?.kp_slots?.[drag.slot];
      if (slot && detail) {
        slot.vis = slot.vis === 2 ? 1 : 2;
        syncYoloKeypointsFromSlots(item, detail.width || stage.width, detail.height || stage.height);
        pushUndoSnapshot(drag.beforeSnap, "yolo");
        state.editor.suppressClickOnce = true;
        refreshAfterEditorMutation();
        showToast(`Pin "${slot.name}" set to ${slot.vis === 2 ? "visible (2)" : "occluded (1)"}`, 1600);
        setTimeout(() => { state.editor.suppressClickOnce = false; }, 50);
      }
      return;
    }

    if (drag.moved) {
      pushUndoSnapshot(drag.beforeSnap, state.activeMode);
      state.editor.suppressClickOnce = true;
      refreshAfterEditorMutation();
      setTimeout(() => { state.editor.suppressClickOnce = false; }, 50);
    }
  };

  window.addEventListener("pointerup", endDrag);
  window.addEventListener("pointercancel", endDrag);
}

// ---------------------------------------------------------------------------
// Inline Selected Annotation Attribute Editor (Right Sidebar)
// ---------------------------------------------------------------------------

function updateLiveCoordInputs(item) {
  const body = $("selectedEditorBody");
  if (!body || !item) return;
  const setVal = (sel, val) => {
    const inp = body.querySelector(sel);
    if (inp && document.activeElement !== inp) {
      inp.value = String(val);
    }
  };
  if (state.activeMode === "ports") {
    setVal('[data-attr="port-x"]', Math.round(item.x * 10) / 10);
    setVal('[data-attr="port-y"]', Math.round(item.y * 10) / 10);
    return;
  }
  if (Array.isArray(item.px_bbox)) {
    setVal('[data-attr="bbox-x"]', Math.round(item.px_bbox[0] * 10) / 10);
    setVal('[data-attr="bbox-y"]', Math.round(item.px_bbox[1] * 10) / 10);
    setVal('[data-attr="bbox-w"]', Math.round(item.px_bbox[2] * 10) / 10);
    setVal('[data-attr="bbox-h"]', Math.round(item.px_bbox[3] * 10) / 10);
  }
  const normEl = body.querySelector("[data-norm-readout]");
  if (normEl) {
    if (state.activeMode === "yolo") {
      normEl.textContent = `norm: cx=${item.cx.toFixed(4)} cy=${item.cy.toFixed(4)} w=${item.w.toFixed(4)} h=${item.h.toFixed(4)}`;
    } else if (Array.isArray(item.norm_bbox)) {
      const [nx, ny, nw, nh] = item.norm_bbox;
      normEl.textContent = `norm: x=${nx.toFixed(4)} y=${ny.toFixed(4)} w=${nw.toFixed(4)} h=${nh.toFixed(4)}`;
    }
  }
  if (state.activeMode === "yolo" && Array.isArray(item.kp_slots)) {
    for (const kp of item.kp_slots) {
      if (kp.vis > 0) {
        setVal(`[data-kp-x="${kp.slot}"]`, Math.round(kp.x * 10) / 10);
        setVal(`[data-kp-y="${kp.slot}"]`, Math.round(kp.y * 10) / 10);
      }
    }
  }
}

function makeLabeledInput(labelText, attrs, onChange) {
  const wrap = el("label", "attr-field");
  wrap.appendChild(el("span", "", labelText));
  const inp = document.createElement("input");
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) inp.setAttribute(k, String(v));
  }
  if (attrs.value !== undefined) inp.value = String(attrs.value);
  inp.addEventListener("change", () => onChange(inp.value));
  wrap.appendChild(inp);
  return wrap;
}

function makeLabeledSelect(labelText, options, currentVal, onChange) {
  const wrap = el("label", "attr-field");
  wrap.appendChild(el("span", "", labelText));
  const sel = document.createElement("select");
  for (const optVal of options) {
    const o = document.createElement("option");
    o.value = optVal;
    o.textContent = optVal;
    sel.appendChild(o);
  }
  if (currentVal && !options.includes(currentVal)) {
    const custom = document.createElement("option");
    custom.value = currentVal;
    custom.textContent = currentVal;
    sel.appendChild(custom);
  }
  sel.value = currentVal || "";
  sel.addEventListener("change", () => onChange(sel.value));
  wrap.appendChild(sel);
  return wrap;
}

function renderSelectedEditorPanel() {
  if (!state.editor.active) return;
  const body = $("selectedEditorBody");
  const titleEl = $("selectedEditorTitle");
  const dotEl = $("selectedEditorDot");
  const delBtn = $("btnDeleteAttr");
  body.textContent = "";

  const item = getSelectedDraftItem();
  const detail = state.currentDetail;
  if (!item || !detail) {
    dotEl.hidden = true;
    delBtn.hidden = true;
    titleEl.textContent = "Selected Annotation";
    const hint = state.activeMode === "ports"
      ? "Click any external port on the canvas (or table row below) to edit its pin number, label, edge side, or drag to reposition. Use + Add Port to add a new terminal post."
      : "Click any bounding box on the canvas (or row below) to move, resize, edit attributes & pin keypoints, or press Delete to remove false positives. Use + Draw Box to add a new component.";
    body.appendChild(el("p", "attr-empty-hint", hint));
    return;
  }

  const imgW = detail.width || stage.width || 1000;
  const imgH = detail.height || stage.height || 1000;
  const mode = state.activeMode;

  dotEl.hidden = false;
  delBtn.hidden = false;

  if (mode === "yolo") {
    dotEl.style.background = classColor(item.cls);
    titleEl.textContent = `YOLO #${item.index} · ${item.cls}`;

    // Class dropdown (all 20 canonical YOLO classes)
    const classes = getYoloClasses();
    body.appendChild(
      makeLabeledSelect("Component Class", classes, item.cls, (nextCls) => {
        if (nextCls === item.cls) return;
        const beforeSnap = captureEditorSnapshot();
        item.cls = nextCls;
        item.class_id = Math.max(0, classes.indexOf(nextCls));
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "yolo");
        refreshAfterEditorMutation();
      })
    );

    // BBox px coordinates
    const bboxGrid = el("div", "attr-grid-4");
    const commitBBox = (slotIdx, rawVal) => {
      const num = parseFloat(rawVal);
      if (!Number.isFinite(num)) return;
      const beforeSnap = captureEditorSnapshot();
      item.px_bbox[slotIdx] = num;
      syncYoloGeomFromPx(item, imgW, imgH);
      pushUndoSnapshot(beforeSnap, "yolo");
      refreshAfterEditorMutation();
    };
    bboxGrid.appendChild(makeLabeledInput("X (px)", { type: "number", step: "0.5", "data-attr": "bbox-x", value: Math.round(item.px_bbox[0] * 10) / 10 }, (v) => commitBBox(0, v)));
    bboxGrid.appendChild(makeLabeledInput("Y (px)", { type: "number", step: "0.5", "data-attr": "bbox-y", value: Math.round(item.px_bbox[1] * 10) / 10 }, (v) => commitBBox(1, v)));
    bboxGrid.appendChild(makeLabeledInput("W (px)", { type: "number", step: "0.5", min: "2", "data-attr": "bbox-w", value: Math.round(item.px_bbox[2] * 10) / 10 }, (v) => commitBBox(2, v)));
    bboxGrid.appendChild(makeLabeledInput("H (px)", { type: "number", step: "0.5", min: "2", "data-attr": "bbox-h", value: Math.round(item.px_bbox[3] * 10) / 10 }, (v) => commitBBox(3, v)));
    body.appendChild(bboxGrid);

    const normReadout = el(
      "div",
      "attr-norm-readout mono tabular-nums",
      `norm: cx=${item.cx.toFixed(4)} cy=${item.cy.toFixed(4)} w=${item.w.toFixed(4)} h=${item.h.toFixed(4)}`
    );
    normReadout.setAttribute("data-norm-readout", "1");
    body.appendChild(normReadout);

    // Keypoint table with visibility toggles & canvas placement
    const pinNames = getPinNamesForClass(item.cls);
    const highestActive = item.kp_slots.reduce((mx, k) => (k.vis > 0 ? Math.max(mx, k.slot) : mx), -1);
    const numSlots = Math.min(4, Math.max(pinNames.length, highestActive + 1));

    const kpSection = el("div", "kp-editor-section");
    const kpHead = el("div", "kp-editor-head");
    kpHead.appendChild(el("span", "", `Pin Keypoints (${numSlots} slot${numSlots === 1 ? "" : "s"})`));
    kpHead.appendChild(el("span", "", "Vis: 2=Vis · 1=Occ · 0=Off"));
    kpSection.appendChild(kpHead);

    const kpList = el("div", "kp-editor-list");
    for (let s = 0; s < numSlots; s++) {
      const kp = item.kp_slots[s];
      const isPlacingThis = state.editor.tool === "place-kp" && state.editor.placingKpSlot === s;
      const row = el("div", `kp-row${kp.vis === 0 ? " is-unused" : ""}${isPlacingThis ? " is-placing" : ""}`);

      row.appendChild(el("span", "kp-name-pill", kp.name));

      const xInp = document.createElement("input");
      xInp.type = "number";
      xInp.step = "0.5";
      xInp.className = "kp-coord-input tabular-nums";
      xInp.setAttribute("data-kp-x", String(s));
      xInp.setAttribute("aria-label", `${kp.name} X pixel`);
      xInp.disabled = kp.vis === 0;
      xInp.value = kp.vis > 0 ? String(Math.round(kp.x * 10) / 10) : "";
      xInp.placeholder = "x";
      xInp.addEventListener("change", () => {
        const num = parseFloat(xInp.value);
        if (!Number.isFinite(num)) return;
        const beforeSnap = captureEditorSnapshot();
        kp.x = clampNum(num, 0, imgW);
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "yolo");
        refreshAfterEditorMutation();
      });
      row.appendChild(xInp);

      const yInp = document.createElement("input");
      yInp.type = "number";
      yInp.step = "0.5";
      yInp.className = "kp-coord-input tabular-nums";
      yInp.setAttribute("data-kp-y", String(s));
      yInp.setAttribute("aria-label", `${kp.name} Y pixel`);
      yInp.disabled = kp.vis === 0;
      yInp.value = kp.vis > 0 ? String(Math.round(kp.y * 10) / 10) : "";
      yInp.placeholder = "y";
      yInp.addEventListener("change", () => {
        const num = parseFloat(yInp.value);
        if (!Number.isFinite(num)) return;
        const beforeSnap = captureEditorSnapshot();
        kp.y = clampNum(num, 0, imgH);
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "yolo");
        refreshAfterEditorMutation();
      });
      row.appendChild(yInp);

      const visLabels = { 2: "2 Vis", 1: "1 Occ", 0: "0 Off" };
      const visBtn = el("button", `kp-vis-btn vis-${kp.vis}`, visLabels[kp.vis] || "0 Off");
      visBtn.type = "button";
      visBtn.title = "Cycle keypoint visibility: Visible (2) → Occluded (1) → Unused (0)";
      visBtn.addEventListener("click", () => {
        const beforeSnap = captureEditorSnapshot();
        const nextVis = kp.vis === 2 ? 1 : kp.vis === 1 ? 0 : 2;
        kp.vis = nextVis;
        if (nextVis > 0 && kp.x === 0 && kp.y === 0) {
          kp.x = item.px_bbox[0] + item.px_bbox[2] / 2;
          kp.y = item.px_bbox[1] + item.px_bbox[3] / 2;
        }
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "yolo");
        refreshAfterEditorMutation();
      });
      row.appendChild(visBtn);

      const placeBtn = el("button", `kp-place-btn${isPlacingThis ? " active" : ""}`, isPlacingThis ? "Click…" : "Place");
      placeBtn.type = "button";
      placeBtn.title = `Click schematic canvas to place pin "${kp.name}"`;
      placeBtn.addEventListener("click", () => {
        if (isPlacingThis) {
          setEditorTool("select");
        } else {
          setEditorTool("place-kp", s);
        }
      });
      row.appendChild(placeBtn);

      kpList.appendChild(row);
    }
    kpSection.appendChild(kpList);
    body.appendChild(kpSection);
    return;
  }

  if (mode === "gemini") {
    dotEl.style.background = classColor(item.cls);
    titleEl.textContent = `Gemini #${item.index} · ${item.refdes || item.cls}`;

    const row1 = el("div", "attr-grid-2");
    row1.appendChild(
      makeLabeledSelect("Type / Class", [...GEMINI_CLASSES], item.cls, (val) => {
        if (val === item.cls) return;
        const beforeSnap = captureEditorSnapshot();
        item.cls = val;
        pushUndoSnapshot(beforeSnap, "gemini");
        refreshAfterEditorMutation();
      })
    );
    row1.appendChild(
      makeLabeledInput("RefDes", { type: "text", placeholder: "R15, Q101, VR101…", value: item.refdes || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.refdes = val.trim();
        pushUndoSnapshot(beforeSnap, "gemini");
        refreshAfterEditorMutation();
      })
    );
    body.appendChild(row1);

    const row2 = el("div", "attr-grid-2");
    row2.appendChild(
      makeLabeledInput("Value", { type: "text", placeholder: "10k, 47uF, 22pF…", value: item.value || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.value = val.trim();
        pushUndoSnapshot(beforeSnap, "gemini");
        refreshAfterEditorMutation();
      })
    );
    row2.appendChild(
      makeLabeledInput("Part Number", { type: "text", placeholder: "HA1138, 2SC945A…", value: item.part_number || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.part_number = val.trim();
        pushUndoSnapshot(beforeSnap, "gemini");
        refreshAfterEditorMutation();
      })
    );
    body.appendChild(row2);

    body.appendChild(
      makeLabeledInput("Notes", { type: "text", placeholder: "Optional audit / component note…", value: item.notes || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.notes = val.trim();
        pushUndoSnapshot(beforeSnap, "gemini");
        refreshAfterEditorMutation();
      })
    );

    const bboxGrid = el("div", "attr-grid-4");
    const commitBBox = (slotIdx, rawVal) => {
      const num = parseFloat(rawVal);
      if (!Number.isFinite(num)) return;
      const beforeSnap = captureEditorSnapshot();
      item.px_bbox[slotIdx] = num;
      syncGeminiGeomFromPx(item, imgW, imgH);
      pushUndoSnapshot(beforeSnap, "gemini");
      refreshAfterEditorMutation();
    };
    bboxGrid.appendChild(makeLabeledInput("X (px)", { type: "number", step: "0.5", "data-attr": "bbox-x", value: Math.round(item.px_bbox[0] * 10) / 10 }, (v) => commitBBox(0, v)));
    bboxGrid.appendChild(makeLabeledInput("Y (px)", { type: "number", step: "0.5", "data-attr": "bbox-y", value: Math.round(item.px_bbox[1] * 10) / 10 }, (v) => commitBBox(1, v)));
    bboxGrid.appendChild(makeLabeledInput("W (px)", { type: "number", step: "0.5", min: "2", "data-attr": "bbox-w", value: Math.round(item.px_bbox[2] * 10) / 10 }, (v) => commitBBox(2, v)));
    bboxGrid.appendChild(makeLabeledInput("H (px)", { type: "number", step: "0.5", min: "2", "data-attr": "bbox-h", value: Math.round(item.px_bbox[3] * 10) / 10 }, (v) => commitBBox(3, v)));
    body.appendChild(bboxGrid);

    const [nx, ny, nw, nh] = item.norm_bbox;
    const normReadout = el(
      "div",
      "attr-norm-readout mono tabular-nums",
      `norm: x=${nx.toFixed(4)} y=${ny.toFixed(4)} w=${nw.toFixed(4)} h=${nh.toFixed(4)}`
    );
    normReadout.setAttribute("data-norm-readout", "1");
    body.appendChild(normReadout);
    return;
  }

  if (mode === "ports") {
    dotEl.style.background = EXT_PORT_COLOR;
    titleEl.textContent = `External Port #${item.index}`;

    const row1 = el("div", "attr-grid-2");
    row1.appendChild(
      makeLabeledInput("Pin Number", { type: "text", placeholder: "25, 8, 300…", value: item.pin_number || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.pin_number = val.trim();
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    row1.appendChild(
      makeLabeledInput("Label", { type: "text", placeholder: "25 S.MET, +BR…", value: item.label_name || "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.label_name = val.trim();
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    body.appendChild(row1);

    const row2 = el("div", "attr-grid-2");
    row2.appendChild(
      makeLabeledSelect("Port Kind", [...PORT_KINDS], item.kind || "terminal_post", (val) => {
        const beforeSnap = captureEditorSnapshot();
        item.kind = val;
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    row2.appendChild(
      makeLabeledInput("Radius (px)", { type: "number", step: "0.5", min: "1", value: item.radius ?? "" }, (val) => {
        const beforeSnap = captureEditorSnapshot();
        const num = parseFloat(val);
        item.radius = Number.isFinite(num) && num > 0 ? num : null;
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    body.appendChild(row2);

    const row3 = el("div", "attr-grid-2");
    row3.appendChild(
      makeLabeledInput("Pin X (px)", { type: "number", step: "0.5", "data-attr": "port-x", value: Math.round(item.x * 10) / 10 }, (val) => {
        const num = parseFloat(val);
        if (!Number.isFinite(num)) return;
        const beforeSnap = captureEditorSnapshot();
        item.x = clampNum(num, 0, imgW);
        syncPortGeom(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    row3.appendChild(
      makeLabeledInput("Pin Y (px)", { type: "number", step: "0.5", "data-attr": "port-y", value: Math.round(item.y * 10) / 10 }, (val) => {
        const num = parseFloat(val);
        if (!Number.isFinite(num)) return;
        const beforeSnap = captureEditorSnapshot();
        item.y = clampNum(num, 0, imgH);
        syncPortGeom(item, imgW, imgH);
        pushUndoSnapshot(beforeSnap, "ports");
        refreshAfterEditorMutation();
      })
    );
    body.appendChild(row3);
  }
}

// ---------------------------------------------------------------------------
// Save Changes (PUT) & Revert Original (POST) + Live Gallery Sync
// ---------------------------------------------------------------------------

function syncSavedDetailIntoGallery(updatedDetail) {
  state.detailCache.set(updatedDetail.item_id, updatedDetail);
  if (state.layersCache.has(updatedDetail.item_id)) {
    const cachedLayers = state.layersCache.get(updatedDetail.item_id);
    cachedLayers.ground_truth_summary = buildGtSummaryFromDetail(updatedDetail);
  }
  const idx = state.items.findIndex((it) => it.item_id === updatedDetail.item_id);
  if (idx >= 0) {
    state.items[idx] = {
      ...state.items[idx],
      label_count: updatedDetail.label_count,
      yolo_label_count: updatedDetail.yolo_label_count,
      gemini_object_count: updatedDetail.gemini_object_count,
      external_port_count: updatedDetail.external_port_count,
      class_counts: updatedDetail.class_counts,
      part_numbers: updatedDetail.part_numbers,
      refdes_list: updatedDetail.refdes_list,
      notes: updatedDetail.notes,
      audit_summary: updatedDetail.audit_summary,
      has_backup: updatedDetail.has_backup,
    };
    renderGallery();
  }
  loadSummary();
}

async function saveEdits() {
  const ed = state.editor;
  const detail = state.currentDetail;
  if (!ed.active || !ed.dirty || ed.saving || !detail || !ed.draft) return;

  const imgW = Math.max(1, detail.width || stage.width || 1000);
  const imgH = Math.max(1, detail.height || stage.height || 1000);
  const payload = {};

  if (ed.modifiedLayers.has("yolo")) {
    payload.yolo_boxes = ed.draft.yolo_labels.map((item) => {
      syncYoloGeomFromPx(item, imgW, imgH);
      return {
        cls: item.cls,
        class_id: item.class_id,
        cx: item.cx,
        cy: item.cy,
        w: item.w,
        h: item.h,
        keypoints: (item.kp_slots || []).map((kp) => ({
          slot: kp.slot,
          name: kp.name,
          x: kp.vis > 0 ? Number(clampNum(kp.x / imgW, 0, 1).toFixed(6)) : 0,
          y: kp.vis > 0 ? Number(clampNum(kp.y / imgH, 0, 1).toFixed(6)) : 0,
          vis: kp.vis,
        })),
      };
    });
  }

  if (ed.modifiedLayers.has("gemini")) {
    payload.gemini_objects = ed.draft.gemini_objects.map((item) => {
      syncGeminiGeomFromPx(item, imgW, imgH);
      return {
        cls: item.cls,
        norm_bbox: item.norm_bbox,
        refdes: item.refdes || null,
        value: item.value || null,
        part_number: item.part_number || null,
        notes: item.notes || null,
        pins: Array.isArray(item.pins) ? item.pins : [],
      };
    });
  }

  if (ed.modifiedLayers.has("ports")) {
    payload.external_ports = ed.draft.external_ports.map((pt) => {
      syncPortGeom(pt, imgW, imgH);
      const out = {
        x: pt.x,
        y: pt.y,
        pin_number: pt.pin_number || null,
        label_name: pt.label_name || "",
        edge_side: pt.edge_side || "BOARD",
        kind: pt.kind || "terminal_post",
      };
      if (pt.radius !== null && pt.radius !== undefined && pt.radius > 0) {
        out.radius = pt.radius;
      }
      return out;
    });
  }

  if (Object.keys(payload).length === 0) return;

  ed.saving = true;
  syncEditorToolbarUI();

  try {
    const resp = await fetch(`/api/training-data/items/${encodeURIComponent(detail.item_id)}/labels`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      let errDetail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        if (errBody?.detail) errDetail = String(errBody.detail);
      } catch {
        // Ignore non-JSON error body
      }
      throw new Error(errDetail);
    }

    const updated = await resp.json();
    state.currentDetail = updated;
    ed.draft = cloneDetailToDraft(updated);
    ed.dirty = false;
    ed.modifiedLayers.clear();
    ed.undoStack = [];
    ed.redoStack = [];
    ed.saving = false;

    if (state.selectedIdx !== null) {
      const currItems = getCurrentModeItems();
      if (state.selectedIdx >= currItems.length) {
        state.selectedIdx = null;
      }
    }

    renderSidebarMetadata(updated);
    refreshAfterEditorMutation();
    syncSavedDetailIntoGallery(updated);

    const savedParts = [];
    if (payload.yolo_boxes) savedParts.push(`${updated.yolo_label_count} YOLO`);
    if (payload.gemini_objects) savedParts.push(`${updated.gemini_object_count} Gemini`);
    if (payload.external_ports) savedParts.push(`${updated.external_port_count} ports`);
    showToast(`Saved ${savedParts.join(" + ")} to disk (.bak backup preserved)`, 3200);
  } catch (err) {
    ed.saving = false;
    syncEditorToolbarUI();
    showToast(`Save failed: ${err.message || err}`, 4200, true);
  }
}

async function revertOriginal() {
  const detail = state.currentDetail;
  if (!detail || !detail.has_backup) return;
  const ok = window.confirm(
    `Revert "${detail.tile_id}" to its original unedited labels from the .bak backup? Any current edits will be lost.`
  );
  if (!ok) return;

  const btn = $("btnRevertOriginal");
  btn.disabled = true;
  try {
    const resp = await fetch(`/api/training-data/items/${encodeURIComponent(detail.item_id)}/revert`, {
      method: "POST",
    });
    if (!resp.ok) {
      let errDetail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        if (errBody?.detail) errDetail = String(errBody.detail);
      } catch {
        // ignore
      }
      throw new Error(errDetail);
    }

    const restored = await resp.json();
    state.currentDetail = restored;
    state.selectedIdx = null;
    state.hoveredIdx = null;

    if (state.editor.active) {
      state.editor.draft = cloneDetailToDraft(restored);
      state.editor.dirty = false;
      state.editor.modifiedLayers.clear();
      state.editor.undoStack = [];
      state.editor.redoStack = [];
      setEditorTool("select");
    }

    renderSidebarMetadata(restored);
    updateTabCountsUI();
    updateSidebarForMode();
    updateRawYoloPreview();
    renderSvgOverlay();
    syncEditorToolbarUI();
    if (state.editor.active) renderSelectedEditorPanel();
    syncSavedDetailIntoGallery(restored);
    showToast("Reverted tile labels to original .bak backup", 3000);
  } catch (err) {
    showToast(`Revert failed: ${err.message || err}`, 4000, true);
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Clipboard Copy Helper
// ---------------------------------------------------------------------------

async function copyText(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back below
    }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  ta.remove();
  return ok;
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------

function resetAllFilters() {
  state.filters.dataset = "";
  state.filters.brand = "";
  state.filters.model = "";
  state.filters.split = "";
  state.filters.kind = "";
  state.filters.cls = "";
  state.filters.q = "";
  state.filters.page = 1;
  syncFilterControls();
  writeFiltersToUrl();
  loadItems();
}

function wireEvents() {
  // Origin Scope Tabs (Real Schematics | Synthetic Datasets | All Data)
  $("originTabs").addEventListener("click", (e) => {
    const tab = e.target.closest(".origin-tab");
    if (!tab || !tab.dataset.origin) return;
    switchOrigin(tab.dataset.origin);
  });
  $("btnRefreshCatalog").addEventListener("click", refreshCatalogFromServer);

  // Prevent form submission reload
  $("filterForm").addEventListener("submit", (e) => {
    e.preventDefault();
  });

  // Debounced live search
  let searchTimer = null;
  $("filterSearch").addEventListener("input", (e) => {
    const val = e.target.value;
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.filters.q = val;
      state.filters.page = 1;
      syncFilterControls();
      writeFiltersToUrl();
      loadItems();
    }, 220);
  });

  // Select filters
  const selectBindings = [
    ["filterDataset", "dataset"],
    ["filterBrand", "brand"],
    ["filterModel", "model"],
    ["filterSplit", "split"],
    ["filterKind", "kind"],
    ["filterClass", "cls"],
  ];
  for (const [id, key] of selectBindings) {
    $(id).addEventListener("change", (e) => {
      state.filters[key] = e.target.value;
      if (key === "brand") {
        state.filters.model = "";
      } else if (key === "model" && e.target.value) {
        const md = state.summary?.models?.find((m) => m.id === e.target.value);
        if (md && md.brand) state.filters.brand = md.brand;
      }
      state.filters.page = 1;
      syncFilterControls();
      writeFiltersToUrl();
      loadItems();
    });
  }

  $("pageSizeSelect").addEventListener("change", (e) => {
    const val = parseInt(e.target.value, 10);
    state.filters.page_size = val === 48 ? 48 : 24;
    state.filters.page = 1;
    writeFiltersToUrl();
    loadItems();
  });

  $("btnResetFilters").addEventListener("click", resetAllFilters);
  $("btnEmptyReset").addEventListener("click", resetAllFilters);
  $("btnRetryLoad").addEventListener("click", () => {
    if (!state.summary) loadSummary();
    loadItems();
  });

  // Pagination
  $("btnPrevPage").addEventListener("click", () => {
    if (state.filters.page > 1) {
      state.filters.page -= 1;
      writeFiltersToUrl();
      loadItems();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });
  $("btnNextPage").addEventListener("click", () => {
    if (state.filters.page < state.pages) {
      state.filters.page += 1;
      writeFiltersToUrl();
      loadItems();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  // Inspector dialog controls
  const dialog = $("inspectorDialog");

  const tryCloseInspector = () => {
    if (!confirmDiscardUnsavedChanges("close the inspector")) return;
    if (state.editor.active) exitEditMode(true);
    dialog.close();
  };

  $("btnCloseInspector").addEventListener("click", tryCloseInspector);
  dialog.addEventListener("click", (e) => {
    // Backdrop click fallback for browsers without native closedby="any"
    if (e.target === dialog) {
      tryCloseInspector();
    }
  });
  dialog.addEventListener("cancel", (e) => {
    if (state.editor.active && state.editor.tool !== "select") {
      e.preventDefault();
      setEditorTool("select");
      return;
    }
    if (state.editor.active && state.editor.dirty) {
      if (!confirmDiscardUnsavedChanges("close the inspector")) {
        e.preventDefault();
        return;
      }
      exitEditMode(true);
    }
  });
  dialog.addEventListener("close", () => {
    if (state.layersAbort) {
      state.layersAbort.abort();
      state.layersAbort = null;
    }
    if (state.editor.active) {
      exitEditMode(true);
    }
    state.activeItemId = null;
    writeFiltersToUrl("");
    if (state.lastOpenerEl && document.contains(state.lastOpenerEl)) {
      state.lastOpenerEl.focus({ preventScroll: true });
    }
  });

  // Unified viewer owns the tablist (including the Labels tab).

  $("btnPrevTile").addEventListener("click", () => {
    if (state.currentIndex > 0) openInspectorAtIndex(state.currentIndex - 1);
  });
  $("btnNextTile").addEventListener("click", () => {
    if (state.currentIndex >= 0 && state.currentIndex < state.items.length - 1) {
      openInspectorAtIndex(state.currentIndex + 1);
    }
  });

  // Interactive Label Editor buttons & controls
  $("btnToggleEditMode").addEventListener("click", () => {
    if (state.activeWorkspace !== "labels") {
      setInspectorWorkspace("labels");
      if (!state.editor.active) enterEditMode();
      return;
    }
    if (state.editor.active) {
      exitEditMode(false);
    } else {
      enterEditMode();
    }
  });
  $("btnRevertOriginal").addEventListener("click", () => {
    revertOriginal();
  });
  $("editorLayerSelect").addEventListener("change", (e) => {
    setInspectorMode(e.target.value);
  });
  $("btnToolSelect").addEventListener("click", () => setEditorTool("select"));
  $("btnToolDraw").addEventListener("click", () => {
    setEditorTool(state.editor.tool === "draw" ? "select" : "draw");
  });
  $("editorDrawClass").addEventListener("change", (e) => {
    state.editor.drawClass = e.target.value;
    if (state.editor.tool === "draw") {
      $("stageHudHover").textContent = getIdleHudText();
    }
  });
  $("btnDeleteSelected").addEventListener("click", deleteSelectedAnnotation);
  $("btnDeleteAttr").addEventListener("click", deleteSelectedAnnotation);
  $("btnUndo").addEventListener("click", undoEdit);
  $("btnRedo").addEventListener("click", redoEdit);
  $("btnCancelEdits").addEventListener("click", () => exitEditMode(false));
  $("btnSaveEdits").addEventListener("click", () => saveEdits());

  wireCanvasEditorEvents();

  // Layer mode tabs + Arrow key tab navigation
  const tabsWrap = $("layerModeTabs");
  tabsWrap.addEventListener("click", (e) => {
    const tab = e.target.closest(".seg-tab");
    if (!tab || tab.hidden || tab.disabled) return;
    setInspectorMode(tab.dataset.mode);
  });
  tabsWrap.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const visibleTabs = [...tabsWrap.querySelectorAll(".seg-tab")].filter((t) => !t.hidden && !t.disabled);
    const i = visibleTabs.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    e.stopPropagation();
    const next = visibleTabs[(i + (e.key === "ArrowRight" ? 1 : -1) + visibleTabs.length) % visibleTabs.length];
    next.focus();
    setInspectorMode(next.dataset.mode);
  });

  // Click empty canvas to clear selection
  $("stageViewport").addEventListener("click", (e) => {
    if (stage.didDrag || state.editor.suppressClickOnce) return;
    if (state.editor.active && state.editor.tool !== "select") return;
    if (!e.target.closest?.(".ov-item, .ov-resize-handle-group, .ov-pin-handle") && state.selectedIdx !== null) {
      selectItem(null, "svg");
    }
  });

  // Overlay toggles
  const toggleMap = [
    ["toggleBoxes", "boxes"],
    ["toggleKeypoints", "keypoints"],
    ["toggleTextTags", "tags"],
    ["toggleJunctions", "junctions"],
  ];
  for (const [id, key] of toggleMap) {
    $(id).addEventListener("click", () => {
      state.overlays[key] = !state.overlays[key];
      $(id).setAttribute("aria-pressed", state.overlays[key] ? "true" : "false");
      renderSvgOverlay();
    });
  }

  $("btnShowAllClasses").addEventListener("click", () => {
    state.hiddenClasses.clear();
    updateSidebarForMode();
    renderSvgOverlay();
  });

  // Expand / collapse Gemini audit summary
  $("btnToggleAuditExpand").addEventListener("click", () => {
    const summaryEl = $("auditSummaryText");
    const btn = $("btnToggleAuditExpand");
    const clamped = summaryEl.classList.toggle("is-clamped");
    btn.textContent = clamped ? "More" : "Less";
    btn.setAttribute("aria-expanded", clamped ? "false" : "true");
  });

  // Right-hand table filters
  $("tableFilterSearch").addEventListener("input", (e) => {
    state.tableSearch = e.target.value;
    renderLabelsTable();
  });
  $("tableFilterClass").addEventListener("change", (e) => {
    state.tableClass = e.target.value;
    renderLabelsTable();
  });

  // Copy raw YOLO .txt
  $("btnCopyRawYolo").addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    const raw = state.editor.active ? formatDraftRawYoloTxt() : (state.currentDetail?.raw_yolo_txt || "");
    if (!raw.trim()) return;
    const ok = await copyText(raw);
    if (ok) {
      const btn = $("btnCopyRawYolo");
      btn.textContent = "Copied!";
      showToast("Copied raw YOLO-Pose .txt to clipboard");
      setTimeout(() => {
        btn.textContent = "Copy";
      }, 1600);
    } else {
      showToast("Could not access clipboard");
    }
  });

  // Spacebar temporary pan while in Edit Mode
  document.addEventListener("keyup", (e) => {
    if (e.code === "Space" && state.spacePan) {
      state.spacePan = false;
      $("stageViewport").classList.remove("is-panning");
    }
  });

  // Inspector Keyboard Shortcuts (Undo/Redo/Save, Delete, V/B/E, ArrowLeft/Right, +/-/0, F)
  document.addEventListener("keydown", (e) => {
    if (!dialog.open) return;

    const tag = document.activeElement?.tagName;
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

    // Modifier shortcuts in Edit Mode (only when Ground-Truth Labels workspace is visible)
    if (state.activeWorkspace === "labels" && state.editor.active && (e.metaKey || e.ctrlKey) && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === "z" && !inInput) {
        e.preventDefault();
        if (e.shiftKey) redoEdit();
        else undoEdit();
        return;
      }
      if (k === "y" && !inInput) {
        e.preventDefault();
        redoEdit();
        return;
      }
      if (k === "s") {
        e.preventDefault();
        saveEdits();
        return;
      }
    }

    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (inInput) return;

    if (e.key === "e" || e.key === "E") {
      if (!$("btnToggleEditMode").hidden && !$("btnToggleEditMode").disabled) {
        e.preventDefault();
        if (state.activeWorkspace !== "labels") {
          setInspectorWorkspace("labels");
          if (!state.editor.active) enterEditMode();
        } else if (state.editor.active) {
          exitEditMode(false);
        } else {
          enterEditMode();
        }
      }
      return;
    }

    if (state.activeWorkspace === "layers") {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (state.currentIndex > 0) openInspectorAtIndex(state.currentIndex - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (state.currentIndex >= 0 && state.currentIndex < state.items.length - 1) {
          openInspectorAtIndex(state.currentIndex + 1);
        }
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        layeredViewer?.zoomIn();
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        layeredViewer?.zoomOut();
      } else if (e.key === "0") {
        e.preventDefault();
        layeredViewer?.resetZoom();
      } else if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        layeredViewer?.fit();
      }
      return;
    }

    if (e.code === "Space" && state.editor.active) {
      e.preventDefault();
      state.spacePan = true;
      return;
    }

    if (e.key === "Escape" && state.editor.active && state.editor.tool !== "select") {
      e.preventDefault();
      setEditorTool("select");
      return;
    }

    if ((e.key === "Delete" || e.key === "Backspace") && state.editor.active && state.selectedIdx !== null) {
      e.preventDefault();
      deleteSelectedAnnotation();
      return;
    }

    if (state.editor.active && (e.key === "v" || e.key === "V")) {
      e.preventDefault();
      setEditorTool("select");
      return;
    }

    if (state.editor.active && (e.key === "b" || e.key === "B")) {
      e.preventDefault();
      setEditorTool(state.editor.tool === "draw" ? "select" : "draw");
      return;
    }

    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (state.currentIndex > 0) openInspectorAtIndex(state.currentIndex - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (state.currentIndex >= 0 && state.currentIndex < state.items.length - 1) {
        openInspectorAtIndex(state.currentIndex + 1);
      }
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      stage.zoomIn();
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      stage.zoomOut();
    } else if (e.key === "0") {
      e.preventDefault();
      stage.reset100();
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      stage.fit();
    }
  });
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

async function init() {
  const initialRoute = readFiltersFromUrl();
  wireEvents();
  syncFilterControls();

  await Promise.all([loadSummary(), loadItems()]);

  if (initialRoute.itemId) {
    const idx = state.items.findIndex((it) => it.item_id === initialRoute.itemId);
    state.currentIndex = idx;
    await openInspectorById(
      initialRoute.itemId,
      idx >= 0 ? state.items[idx] : null,
      { initialWorkspace: initialRoute.workspace }
    );
  }
}

init();
