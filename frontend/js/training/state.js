/**
 * RetroSchem Training Data Explorer — Shared State, Constants, DOM & URL Helpers
 *
 * Leaf module (zero imports from sibling training modules) holding canonical
 * class palettes/pin schemas, shared reactive state, DOM/SVG element helpers,
 * URL query sync helpers, and annotation geometry/visibility accessors.
 */

import { showToast } from "../ui_utils.js";
export { showToast };

export const SVG_NS = "http://www.w3.org/2000/svg";
export const $ = (id) => document.getElementById(id);

export const NUM_FMT = new Intl.NumberFormat();
export const DEFAULT_STAGE_HUD_TEXT = "Hover or click any box or port · Drag to pan · Scroll to zoom";

export const CLASS_COLORS = Object.freeze({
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
  nmos_dg: "#f43f5e",
  opamp: "#facc15",
  ic: "#6366f1",
  gnd: "#4ade80",
  junction: "#22c55e",
  crossing: "#ef4444",
  varres: "#22d3ee",
  varcap: "#14b8a6",
  cap_plus: "#f59e0b",
  ext_port: "#f5a623",
  ic_pin: "#818cf8",
  switch_pin: "#fbbf24",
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

// Initial static fallback synced live from `/api/training-data/summary` via `syncSchemaFromSummary`.
export const YOLO_CLASSES = [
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
  "switch_pin",
];

export const YOLO_PIN_NAMES = {
  gnd: ["gnd"],
  antenna: ["p0"],
  ext_port: ["pin"],
  ic_pin: ["pin", "exit"],
  switch_pin: ["pin", "exit"],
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
  nmos_dg: ["D", "G2", "G1", "S"],
  opamp: ["in_pos", "in_neg", "out"],
  transformer: ["pri1", "pri2", "sec1", "sec2"],
  ic: ["p0", "p1", "p2", "p3"],
};

const _GEMINI_EXTRA_CLASSES = Object.freeze([
  "potentiometer",
  "trimmer",
  "switch",
  "relay",
  "fuse",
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

export const GEMINI_CLASSES = [...new Set([...YOLO_CLASSES, ..._GEMINI_EXTRA_CLASSES])];

/**
 * Sync `YOLO_CLASSES`, `YOLO_PIN_NAMES`, and `GEMINI_CLASSES` in-place from
 * the backend's canonical `/api/training-data/summary` schema payload.
 */
export function syncSchemaFromSummary(summary) {
  if (!Array.isArray(summary?.classes) || summary.classes.length === 0) return;
  const ordered = [...summary.classes].sort((a, b) => (a.id ?? 0) - (b.id ?? 0));
  YOLO_CLASSES.splice(0, YOLO_CLASSES.length, ...ordered.map((c) => c.name));
  for (const key of Object.keys(YOLO_PIN_NAMES)) {
    delete YOLO_PIN_NAMES[key];
  }
  for (const c of ordered) {
    if (c?.name && Array.isArray(c.pin_names) && c.pin_names.length > 0) {
      YOLO_PIN_NAMES[c.name] = [...c.pin_names];
    }
  }
  const mergedGemini = [...new Set([...YOLO_CLASSES, ..._GEMINI_EXTRA_CLASSES])];
  GEMINI_CLASSES.splice(0, GEMINI_CLASSES.length, ...mergedGemini);
}

export const EDGE_SIDES = Object.freeze(["L", "R", "T", "B", "BOARD", "LEFT", "RIGHT", "TOP", "BOTTOM"]);
export const PORT_KINDS = Object.freeze(["terminal_post", "boundary_wire", "module_pin", "connector_pin"]);

export const RESIZE_HANDLES = Object.freeze([
  { id: "nw", fx: 0, fy: 0, cursor: "nwse-resize" },
  { id: "n", fx: 0.5, fy: 0, cursor: "ns-resize" },
  { id: "ne", fx: 1, fy: 0, cursor: "nesw-resize" },
  { id: "e", fx: 1, fy: 0.5, cursor: "ew-resize" },
  { id: "se", fx: 1, fy: 1, cursor: "nwse-resize" },
  { id: "s", fx: 0.5, fy: 1, cursor: "ns-resize" },
  { id: "sw", fx: 0, fy: 1, cursor: "nesw-resize" },
  { id: "w", fx: 0, fy: 0.5, cursor: "ew-resize" },
]);

export const EXT_PORT_COLOR = CLASS_COLORS.ext_port;

export const KIND_LABELS = Object.freeze({
  circuit: "Circuit",
  hard_negative: "Hard Negative",
  external_ports: "External Ports",
  ocr_text: "OCR Text",
  synth_circuit: "Synthetic Circuit",
  synth_text: "Synthetic Text",
});

export const SPLIT_LABELS = Object.freeze({
  train: "Train",
  val: "Val",
  eval: "Eval",
});

export const TASK_LABELS = Object.freeze({
  pose: "26-Class Pose",
  ocr: "OCR GT",
  external_ports: "External Ports",
  text_det: "5-Class Text",
});

// ---------------------------------------------------------------------------
// Formatting & DOM Helpers
// ---------------------------------------------------------------------------

export function shortModelLabel(brandName, modelName) {
  if (!modelName) return "";
  const m = String(modelName).trim();
  const b = String(brandName || "").trim();
  if (!m || m.toLowerCase() === b.toLowerCase()) return "";
  if (b && m.toLowerCase().startsWith(b.toLowerCase() + " ")) {
    return m.slice(b.length).trim();
  }
  return m.replace(/^Synthetic\s+/i, "");
}

export function classColor(cls) {
  return CLASS_COLORS[String(cls || "").toLowerCase()] || "#60a5fa";
}

// Unified external port color — all external ports share one consistent component color
// regardless of which board/module edge they sit on.
export function edgeColor(_side) {
  return EXT_PORT_COLOR;
}

export function formatKind(kind) {
  if (!kind) return "—";
  return KIND_LABELS[kind] || kind.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatSplit(split) {
  if (!split) return "—";
  return SPLIT_LABELS[split] || split.toUpperCase();
}

export function brandBadgeClass(brand) {
  const b = String(brand || "").toLowerCase();
  if (b.includes("pioneer")) return "badge-brand-pioneer";
  if (b.includes("yamaha")) return "badge-brand-yamaha";
  if (b.includes("toshiba")) return "badge-brand-toshiba";
  return "badge-brand-other";
}

export function basename(path) {
  if (!path) return "—";
  const parts = String(path).split("/");
  return parts[parts.length - 1] || path;
}

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

export function clampNum(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function populateSelect(selectEl, defaultLabel, options) {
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

export async function copyText(text) {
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
// Shared Reactive Application State
// ---------------------------------------------------------------------------

export const state = {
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

  // Inspector state (unified single-canvas multi-layer architecture)
  currentIndex: -1,
  activeItemId: null,
  currentDetail: null,
  activeWorkspace: "labels", // kept for backward compat with label_editor.js
  inspectorMode: "inspect", // "inspect" | "diff" | "edit"
  layers: {
    gtParts: false,
    gtOcr: false,
    gtPorts: false,
    liveSchematic: true,
    liveParts: false,
    liveOcr: false,
    liveOutlines: false,
    liveWires: false,
  },
  showOriginalScan: false,
  gtVariant: "merged", // "merged" | "yolo" | "gemini" | "pass1" | "pass2"
  scanOpacity: 22,
  paperTheme: false,
  liveData: null,
  liveLoading: false,
  liveError: null,
  diffFilter: "all", // "all" | "missed" | "mismatched" | "extra" | "matched"
  listSourceFilter: "all", // "all" | "gt" | "live"
  selectedUKey: null,
  hoveredUKey: null,
  lastLayeredView: "schematic",
  layersCache: new Map(), // item_id -> GET .../layers payload
  layersAbort: null,
  symbolLib: null,
  symbolLibPromise: null,
  activeMode: "yolo", // Active GT edit target: "yolo" | "gemini" | "ports" | "ocr" | "pass1" | "pass2"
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

// ---------------------------------------------------------------------------
// URL Sync Helpers
// ---------------------------------------------------------------------------

export function readFiltersFromUrl() {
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

export function writeFiltersToUrl(openItemId = null) {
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

// ---------------------------------------------------------------------------
// Data Normalization & Schema Accessors
// ---------------------------------------------------------------------------

export function getBBoxPx(item, imgW, imgH) {
  if (Array.isArray(item.px_bbox) && item.px_bbox.length === 4) {
    const [x0, y0, bw, bh] = item.px_bbox.map(Number);
    return [x0, y0, Math.max(2, bw), Math.max(2, bh)];
  }
  if (Array.isArray(item.norm_bbox) && item.norm_bbox.length === 4) {
    const [nx, ny, nw, nh] = item.norm_bbox.map(Number);
    return [nx * imgW, ny * imgH, Math.max(2, nw * imgW), Math.max(2, nh * imgH)];
  }
  if (
    typeof item.x === "number" &&
    typeof item.y === "number" &&
    typeof item.w === "number" &&
    typeof item.h === "number"
  ) {
    return [item.x * imgW, item.y * imgH, Math.max(2, item.w * imgW), Math.max(2, item.h * imgH)];
  }
  return [0, 0, 10, 10];
}

export function getYoloKeypointsPx(item, imgW, imgH) {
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

export function getGeminiPinsPx(item, imgW, imgH) {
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

export function getEffectiveTableMode() {
  if (state.activeMode === "pass1" || state.activeMode === "pass2") {
    const d = state.currentDetail;
    if ((d?.gemini_objects || []).length > 0) return "gemini";
    if ((d?.ocr_tokens || []).length > 0 && (d?.yolo_labels || []).length === 0) return "ocr";
    return "yolo";
  }
  return state.activeMode;
}

export function getActiveDataSource() {
  if (state.editor.active && state.editor.draft) {
    return state.editor.draft;
  }
  return state.currentDetail;
}

export function getCurrentModeItems() {
  const src = getActiveDataSource();
  if (!src) return [];
  const mode = getEffectiveTableMode();
  if (mode === "yolo") return src.yolo_labels || [];
  if (mode === "gemini") return src.gemini_objects || [];
  if (mode === "ports") return src.external_ports || [];
  if (mode === "ocr") return state.currentDetail?.ocr_tokens || [];
  return [];
}

export function getItemGroupKey(item, mode) {
  if (mode === "ports") {
    return "ext_port";
  }
  if (mode === "ocr") {
    return String(item.category || "other").toLowerCase();
  }
  return String(item.cls || "unknown");
}

export function isItemVisibleOnCanvas(item, mode) {
  const grp = getItemGroupKey(item, mode);
  if (
    (mode === "yolo" || mode === "gemini") &&
    !state.overlays.junctions &&
    (grp === "junction" || grp === "crossing")
  ) {
    return false;
  }
  if (state.hiddenClasses.has(grp)) {
    return false;
  }
  return true;
}

export function getYoloClasses() {
  if (Array.isArray(state.summary?.classes) && state.summary.classes.length > 0) {
    return state.summary.classes.map((c) => c.name);
  }
  return [...YOLO_CLASSES];
}

export function getPinNamesForClass(cls) {
  const key = String(cls || "").toLowerCase();
  const fromSummary = state.summary?.classes?.find((c) => c.name === key)?.pin_names;
  if (Array.isArray(fromSummary) && fromSummary.length > 0) {
    return fromSummary;
  }
  return YOLO_PIN_NAMES[key] || ["p0", "p1", "p2", "p3"];
}

export function getEditableLayers(detail) {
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

export function getSelectedDraftItem() {
  if (!state.editor.active || state.selectedIdx === null) return null;
  const items = getCurrentModeItems();
  return items.find((it, i) => (it.index ?? i) === state.selectedIdx) || null;
}

export function getIdleHudText() {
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

export function updateTabCountsUI() {
  const src = getActiveDataSource();
  const yoloN = (src?.yolo_labels || []).length;
  const gemN = (src?.gemini_objects || []).length;
  const portN = (src?.external_ports || []).length;
  const ocrN = (state.currentDetail?.ocr_tokens || []).length;

  const gtPartsEl = $("cntGtParts");
  if (gtPartsEl) gtPartsEl.textContent = String(Math.max(yoloN, gemN));
  const gtOcrEl = $("cntGtOcr");
  if (gtOcrEl) gtOcrEl.textContent = String(ocrN);
  const gtPortsEl = $("cntGtPorts");
  if (gtPortsEl) gtPortsEl.textContent = String(portN);

  // Legacy IDs (guarded if absent)
  if ($("tabCountYolo")) $("tabCountYolo").textContent = String(yoloN);
  if ($("tabCountGemini")) $("tabCountGemini").textContent = String(gemN);
  if ($("tabCountPorts")) $("tabCountPorts").textContent = String(portN);
  if ($("tabCountOcr")) $("tabCountOcr").textContent = String(ocrN);
}

export function buildGtSummaryFromDetail(detail) {
  if (!detail) return null;
  return {
    yolo_count: detail.yolo_label_count ?? (detail.yolo_labels || []).length,
    gemini_count: detail.gemini_object_count ?? (detail.gemini_objects || []).length,
    port_count: detail.external_port_count ?? (detail.external_ports || []).length,
    edited: Boolean(detail.has_backup),
  };
}

export function chooseDefaultMode(detail) {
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

export function getStageImageUrlForMode(detail, mode) {
  if (!detail) return "";
  if (mode === "pass1" && detail.overlay_urls?.pass1) return detail.overlay_urls.pass1;
  if (mode === "pass2" && detail.overlay_urls?.pass2) return detail.overlay_urls.pass2;
  return detail.overlay_urls?.raw || detail.image_url || "";
}
