/**
 * RetroSchem Real-Schematic Training Data Explorer — Coordinator
 *
 * Orchestrates the modular Training Explorer submodules:
 *   - `./training/state.js`        (constants, shared state, DOM & URL helpers)
 *   - `./training/gallery.js`      (summary KPIs, brand explorer, filters, gallery)
 *   - `./training/stage.js`        (GPU zoom/pan stage, SVG overlays, legend & table sync)
 *   - `./training/label_editor.js` (interactive draw/move/resize/keypoint editor + save/revert)
 *   - `./layered_viewer.js`        (shared live conversion & step-by-step pipeline workspace)
 */

import { api } from "./api.js?v=20261224b";
import { createLayeredConversionViewer } from "./layered_viewer.js?v=20261224b";
import { createGalleryController } from "./training/gallery.js?v=20261224b";
import { createLabelEditor } from "./training/label_editor.js?v=20261224b";
import { createStageView } from "./training/stage.js?v=20261224b";
import {
  $,
  DEFAULT_STAGE_HUD_TEXT,
  brandBadgeClass,
  buildGtSummaryFromDetail,
  chooseDefaultMode,
  el,
  formatKind,
  formatSplit,
  getActiveDataSource,
  getEditableLayers,
  getIdleHudText,
  readFiltersFromUrl,
  shortModelLabel,
  showToast,
  state,
  updateTabCountsUI,
  writeFiltersToUrl,
} from "./training/state.js?v=20261224b";

// ---------------------------------------------------------------------------
// Module Controllers & Cross-Hooks
// ---------------------------------------------------------------------------

let layeredViewer = null;

const stageView = createStageView({
  onZoomChange: (pct) => {
    layeredViewer?.setCustomZoomPercent(pct);
  },
});
const { stage } = stageView;

const gallery = createGalleryController({
  onOpenTile: (index, opts) => openInspectorAtIndex(index, opts),
});

const labelEditor = createLabelEditor({
  stageView,
  syncModeTabsUI,
  setInspectorMode,
  setInspectorWorkspace,
  renderSidebarMetadata,
  syncSavedDetailIntoGallery,
});

stageView.setEditorHooks({
  renderEditHandles: (svg, imgW, imgH) => labelEditor.renderEditHandlesSvg(svg, imgW, imgH),
  onSelectionChanged: () => {
    labelEditor.syncEditorToolbarUI();
    labelEditor.renderSelectedEditorPanel();
  },
  onCancelPlaceKp: () => labelEditor.setEditorTool("select"),
});

// ---------------------------------------------------------------------------
// Shared Conversion & Pipeline Layered Viewer Workspace
// ---------------------------------------------------------------------------

function ensureLayeredViewer() {
  if (layeredViewer) return layeredViewer;
  layeredViewer = createLayeredConversionViewer({
    mode: "render",
    containerEl: $("inspectorLayeredWorkspace"),
    defaultView:
      state.activeWorkspace === "layers"
        ? state.lastLayeredView || "schematic"
        : "labeled_data",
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
    state.symbolLibPromise = api
      .library()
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
    const [data] = await Promise.all([
      api.training.getItemLayers(itemId, { refresh, signal: controller.signal }),
      ensureSymbolLibrary(),
    ]);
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
// Interactive Label Inspector Dialog Lifecycle
// ---------------------------------------------------------------------------

async function openInspectorAtIndex(index, opts = {}) {
  if (index < 0 || index >= state.items.length) return;
  if (!labelEditor.confirmDiscardUnsavedChanges("switch to another tile")) return;
  if (state.editor.active) labelEditor.exitEditMode(true);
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
      detail = await api.training.getItem(itemId, { signal: controller.signal });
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

function applyInspectorDetail(detail) {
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

  updateTabCountsUI();

  const pass1Tab = $("layerModeTabs").querySelector('[data-mode="pass1"]');
  const pass2Tab = $("layerModeTabs").querySelector('[data-mode="pass2"]');
  pass1Tab.hidden = !detail.overlay_urls?.pass1;
  pass2Tab.hidden = !detail.overlay_urls?.pass2;
  if (pass2Tab) {
    pass2Tab.textContent = detail.overlay_urls?.pass1 ? "Pass 2 PNG" : "Audit PNG";
  }

  renderSidebarMetadata(detail);
  labelEditor.updateRawYoloPreview();

  state.activeMode = chooseDefaultMode(detail);
  syncModeTabsUI();
  stageView.updateSidebarForMode();
  $("labelsTableWrap").scrollTop = 0;
  $("stageHudHover").textContent = DEFAULT_STAGE_HUD_TEXT;

  stageView.loadStageImageForMode(true);
}

function renderSidebarMetadata(detail) {
  stageView.renderSidebarMetadata(detail, {
    onPartClick: (_pn, d) => {
      if ((d.gemini_objects || []).length > 0 && state.activeMode !== "gemini") {
        setInspectorMode("gemini");
      }
    },
  });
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

  $("toggleKeypoints").hidden = state.activeMode === "ports" || state.activeMode === "ocr";
  const geminiHasJC = (getActiveDataSource()?.gemini_objects || []).some(
    (o) => o.cls === "junction" || o.cls === "crossing"
  );
  $("toggleJunctions").hidden = !(
    state.activeMode === "yolo" || (state.activeMode === "gemini" && geminiHasJC)
  );
}

function setInspectorMode(nextMode) {
  if (!state.currentDetail || state.activeMode === nextMode) return;
  if (state.editor.active) {
    const editableLayers = getEditableLayers(state.currentDetail);
    if (!editableLayers.includes(nextMode)) {
      showToast("Switch out of Edit Mode to inspect baked Pass 1/2 overlays or non-editable layers.", 2600);
      return;
    }
    labelEditor.setEditorTool("select");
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
    labelEditor.syncEditorToolbarUI();
    labelEditor.renderSelectedEditorPanel();
  }
  stageView.updateSidebarForMode();
  $("labelsTableWrap").scrollTop = 0;

  if (prevWasBaked || nextIsBaked) {
    stageView.loadStageImageForMode(false);
  } else {
    stageView.renderSvgOverlay();
  }
}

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
    gallery.renderGallery();
  }
  gallery.loadSummary();
}

// ---------------------------------------------------------------------------
// Top-Level Event Wiring
// ---------------------------------------------------------------------------

function wireEvents() {
  gallery.wireGalleryEvents();
  stageView.wireStageEvents();
  labelEditor.wireEditorControls();

  // Inspector dialog controls
  const dialog = $("inspectorDialog");

  const tryCloseInspector = () => {
    if (!labelEditor.confirmDiscardUnsavedChanges("close the inspector")) return;
    if (state.editor.active) labelEditor.exitEditMode(true);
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
      labelEditor.setEditorTool("select");
      return;
    }
    if (state.editor.active && state.editor.dirty) {
      if (!labelEditor.confirmDiscardUnsavedChanges("close the inspector")) {
        e.preventDefault();
        return;
      }
      labelEditor.exitEditMode(true);
    }
  });
  dialog.addEventListener("close", () => {
    if (state.layersAbort) {
      state.layersAbort.abort();
      state.layersAbort = null;
    }
    if (state.editor.active) {
      labelEditor.exitEditMode(true);
    }
    state.activeItemId = null;
    writeFiltersToUrl("");
    if (state.lastOpenerEl && document.contains(state.lastOpenerEl)) {
      state.lastOpenerEl.focus({ preventScroll: true });
    }
  });

  $("btnPrevTile").addEventListener("click", () => {
    if (state.currentIndex > 0) openInspectorAtIndex(state.currentIndex - 1);
  });
  $("btnNextTile").addEventListener("click", () => {
    if (state.currentIndex >= 0 && state.currentIndex < state.items.length - 1) {
      openInspectorAtIndex(state.currentIndex + 1);
    }
  });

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

  // Inspector Keyboard Shortcuts (editor shortcuts delegated to labelEditor; tile stepper & zoom here)
  document.addEventListener("keydown", (e) => {
    if (!dialog.open) return;

    const tag = document.activeElement?.tagName;
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

    if (labelEditor.handleEditorKeydown(e, { inInput })) return;
    if (e.metaKey || e.ctrlKey || e.altKey || inInput) return;

    const zoomTarget = state.activeWorkspace === "layers" ? layeredViewer : stage;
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
      zoomTarget?.zoomIn();
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      zoomTarget?.zoomOut();
    } else if (e.key === "0") {
      e.preventDefault();
      if (state.activeWorkspace === "layers") layeredViewer?.resetZoom();
      else stage.reset100();
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      zoomTarget?.fit();
    }
  });
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

async function init() {
  const initialRoute = readFiltersFromUrl();
  wireEvents();
  gallery.syncFilterControls();

  await Promise.all([gallery.loadSummary(), gallery.loadItems()]);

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
