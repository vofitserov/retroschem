/**
 * RetroSchem R&D Studio — Unified Single-Canvas Inspector & Explorer Coordinator
 *
 * Unifies Ground-Truth training exploration, Live recognition inspection,
 * GT-vs-Live Diff validation, interactive Label Editing, Sheet Tiling,
 * Storefront Uploads Inbox, and Recognition Issues Queue inside one clean UI.
 */

import { api } from "./api.js";
import { createGalleryController } from "./training/gallery.js";
import { createLabelEditor } from "./training/label_editor.js";
import { createStageView } from "./training/stage.js";
import {
  $,
  DEFAULT_STAGE_HUD_TEXT,
  brandBadgeClass,
  chooseDefaultMode,
  el,
  formatKind,
  formatSplit,
  getEditableLayers,
  getIdleHudText,
  readFiltersFromUrl,
  shortModelLabel,
  showToast,
  state,
  updateTabCountsUI,
  writeFiltersToUrl,
} from "./training/state.js";
import { createStudioController } from "./training/studio.js";

// ---------------------------------------------------------------------------
// Module Controllers & Cross-Hooks
// ---------------------------------------------------------------------------

let activeUploadJob = null;

const stageView = createStageView({
  onZoomChange: (pct) => {
    const elZoom = $("btnStageZoomReset");
    if (elZoom) elZoom.textContent = `${pct}%`;
  },
  onFlagDiffItem: (prefill) => {
    studio.openFlagIssueModal(prefill);
  },
});
const { stage } = stageView;

const gallery = createGalleryController({
  onOpenTile: (index, opts) => openInspectorAtIndex(index, opts),
});

const labelEditor = createLabelEditor({
  stageView,
  syncModeTabsUI: syncInspectorControlsUI,
  setInspectorMode: setEditSubLayer,
  setInspectorWorkspace: () => {},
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

const studio = createStudioController({
  openTileById: async (itemId, opts = {}) => {
    const idx = state.items.findIndex((it) => it.item_id === itemId);
    state.currentIndex = idx;
    await openInspectorById(itemId, idx >= 0 ? state.items[idx] : null, opts);
    if (opts.forceRefreshLayers) {
      loadLiveLayersForTile(itemId, { refresh: true });
    }
  },
  openUploadInInspector: (jobId) => openUploadInspector(jobId),
  getCurrentInspectorContext: () => {
    const activeLayersList = Object.entries(state.layers)
      .filter(([, on]) => on)
      .map(([k]) => k);
    const activeLayer =
      state.inspectorMode === "diff"
        ? "diff"
        : activeLayersList.join("+") || "scan";

    if (activeUploadJob) {
      const jid = activeUploadJob.job_id;
      const rawUrl = `/api/training-data/uploads/${encodeURIComponent(jid)}/image/original`;
      const layerUrl =
        (state.layers.liveWires && activeUploadJob.preview_urls?.layer_lines) ||
        (state.layers.liveOutlines && activeUploadJob.preview_urls?.layer_background) ||
        (state.layers.liveParts && activeUploadJob.preview_urls?.layer_components) ||
        activeUploadJob.preview_urls?.detections ||
        rawUrl;
      return {
        itemId: `upload:${jid}`,
        tileId: activeUploadJob.filename || jid,
        dataset: "storefront_uploads",
        jobId: jid,
        activeLayer,
        rawImageUrl: rawUrl,
        layerImageUrl: layerUrl,
        extraContext: {
          erc_summary: activeUploadJob.erc
            ? `${activeUploadJob.erc.error_count} err / ${activeUploadJob.erc.warning_count} warn`
            : "",
          nearby_components: (activeUploadJob.schematic?.components || [])
            .slice(0, 12)
            .map((c) => `${c.refdes || c.id}(${c.type})`),
        },
      };
    }

    const detail = state.currentDetail;
    const itemId = state.activeItemId || detail?.item_id;
    if (!itemId) return null;
    const rawUrl =
      detail?.overlay_urls?.raw ||
      detail?.image_url ||
      `/api/training-data/items/${encodeURIComponent(itemId)}/image?variant=raw`;
    const live = state.liveData;
    const layerUrl =
      (state.layers.liveWires && live?.preview_urls?.layer_lines) ||
      (state.layers.liveOutlines && live?.preview_urls?.layer_background) ||
      (state.layers.liveParts && live?.preview_urls?.layer_components) ||
      live?.preview_urls?.detections ||
      rawUrl;
    return {
      itemId,
      tileId: detail?.tile_id || itemId,
      dataset: detail?.dataset || "",
      sheetId: detail?.dataset === "ingested_sheets" ? detail?.schematic_id || null : null,
      activeLayer,
      rawImageUrl: rawUrl,
      layerImageUrl: layerUrl,
      extraContext: {
        erc_summary: live?.erc
          ? `${live.erc.error_count} err / ${live.erc.warning_count} warn`
          : "",
        nearby_components: (live?.schematic?.components || [])
          .slice(0, 12)
          .map((c) => `${c.refdes || c.id}(${c.type})`),
      },
    };
  },
  onCatalogUpdated: async () => {
    await Promise.all([gallery.loadSummary(), gallery.loadItems()]);
  },
});

// ---------------------------------------------------------------------------
// Symbol Library & Lazy Live Recognition Loader
// ---------------------------------------------------------------------------

async function ensureSymbolLibrary() {
  if (state.symbolLib) return state.symbolLib;
  if (!state.symbolLibPromise) {
    state.symbolLibPromise = api
      .library()
      .then((data) => {
        state.symbolLib = data?.symbols || {};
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

function anyLiveLayerEnabled() {
  return Boolean(
    state.layers.liveSchematic ||
      state.layers.liveParts ||
      state.layers.liveOcr ||
      state.layers.liveOutlines ||
      state.layers.liveWires ||
      state.inspectorMode === "diff"
  );
}

async function loadLiveLayersForTile(itemId, { refresh = false } = {}) {
  if (!itemId || activeUploadJob) return;

  if (state.layersAbort) {
    state.layersAbort.abort();
    state.layersAbort = null;
  }

  if (!refresh && state.layersCache.has(itemId)) {
    await ensureSymbolLibrary();
    if (state.activeItemId !== itemId) return;
    state.liveData = state.layersCache.get(itemId);
    state.liveLoading = false;
    state.liveError = null;
    syncInspectorControlsUI();
    stageView.renderAll();
    return;
  }

  if (refresh) {
    state.layersCache.delete(itemId);
  }

  const controller = new AbortController();
  state.layersAbort = controller;
  state.liveLoading = true;
  state.liveError = null;
  syncInspectorControlsUI();

  try {
    const [data] = await Promise.all([
      api.training.getItemLayers(itemId, { refresh, signal: controller.signal }),
      ensureSymbolLibrary(),
    ]);
    if (controller.signal.aborted || state.activeItemId !== itemId) return;

    if (state.layersCache.size >= 24) {
      const oldestKey = state.layersCache.keys().next().value;
      state.layersCache.delete(oldestKey);
    }
    state.layersCache.set(itemId, data);
    state.liveData = data;
    state.liveLoading = false;
    state.liveError = null;
    syncInspectorControlsUI();
    stageView.renderAll();
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (state.activeItemId !== itemId) return;
    state.liveLoading = false;
    state.liveError = err.message || String(err);
    syncInspectorControlsUI();
    showToast(`Live recognition error: ${state.liveError}`, 4000, true);
  } finally {
    if (state.layersAbort === controller) {
      state.layersAbort = null;
    }
  }
}

// ---------------------------------------------------------------------------
// Unified Mode Switch & Layer Toggle Controls
// ---------------------------------------------------------------------------

function setEditSubLayer(nextSubLayer) {
  if (!state.currentDetail || state.activeMode === nextSubLayer) return;
  if (state.editor.active) {
    const editableLayers = getEditableLayers(state.currentDetail);
    if (!editableLayers.includes(nextSubLayer)) {
      showToast("This layer is read-only.", 2400);
      return;
    }
    labelEditor.setEditorTool("select");
  }
  state.activeMode = nextSubLayer;
  state.hoveredIdx = null;
  state.selectedIdx = null;
  state.tableClass = "";
  $("tableFilterClass").value = "";
  $("stageHudHover").textContent = getIdleHudText();

  syncInspectorControlsUI();
  if (state.editor.active) {
    labelEditor.syncEditorToolbarUI();
    labelEditor.renderSelectedEditorPanel();
  }
  stageView.updateSidebarForMode();
  stageView.renderSvgOverlay();
}

function setUnifiedMode(nextMode) {
  state.showOriginalScan = false;
  if (nextMode === "edit") {
    if (activeUploadJob) return;
    if (!state.editor.active) {
      labelEditor.enterEditMode();
    }
    state.inspectorMode = "edit";
    syncInspectorControlsUI();
    return;
  }

  if (state.editor.active) {
    if (!labelEditor.confirmDiscardUnsavedChanges(`switch to ${nextMode} mode`)) return;
    labelEditor.exitEditMode(true);
  }

  state.inspectorMode = nextMode === "diff" ? "diff" : "inspect";
  state.selectedUKey = null;
  state.hoveredUKey = null;
  state.tableClass = "";
  $("tableFilterClass").value = "";
  syncInspectorControlsUI();

  if (state.inspectorMode === "diff" && !state.liveData && !activeUploadJob) {
    const targetId = state.activeItemId || state.currentDetail?.item_id;
    if (targetId) loadLiveLayersForTile(targetId, { refresh: false });
  }
  stageView.renderAll();
}

function toggleOriginalScan() {
  state.showOriginalScan = !state.showOriginalScan;
  syncInspectorControlsUI();
  stageView.renderAll();
}

function toggleLayer(layerKey) {
  if (!(layerKey in state.layers)) return;

  // Clicking any layer toggle exits Original Scan view cleanly
  if (state.showOriginalScan) {
    state.showOriginalScan = false;
  }

  // If user clicks a layer toggle while in Diff mode, switch cleanly to Inspect mode
  if (state.inspectorMode === "diff") {
    state.inspectorMode = "inspect";
  }

  const nextVal = !state.layers[layerKey];
  state.layers[layerKey] = nextVal;

  syncInspectorControlsUI();

  if (nextVal && layerKey.startsWith("live") && !state.liveData && !activeUploadJob) {
    const targetId = state.activeItemId || state.currentDetail?.item_id;
    if (targetId) {
      loadLiveLayersForTile(targetId, { refresh: false });
      return;
    }
  }

  stageView.renderAll();
}

function syncInspectorControlsUI() {
  const isUpload = Boolean(activeUploadJob);
  const detail = state.currentDetail;

  // If Edit GT was exited via Cancel/Done inside labelEditor, restore inspectorMode cleanly
  if (!state.editor.active && state.inspectorMode === "edit") {
    state.inspectorMode = "inspect";
  }

  // Mode switch sync
  const effMode = state.editor.active ? "edit" : state.inspectorMode;
  $("btnModeInspect").classList.toggle("active", effMode === "inspect");
  $("btnModeInspect").setAttribute("aria-selected", effMode === "inspect" ? "true" : "false");

  const diffBtn = $("btnModeDiff");
  diffBtn.hidden = isUpload;
  diffBtn.classList.toggle("active", effMode === "diff");
  diffBtn.setAttribute("aria-selected", effMode === "diff" ? "true" : "false");

  const editBtn = $("btnToggleEditMode");
  const editableLayers = !isUpload && detail ? getEditableLayers(detail) : [];
  editBtn.hidden = isUpload || editableLayers.length === 0;
  editBtn.disabled = isUpload || editableLayers.length === 0;
  editBtn.classList.toggle("active", effMode === "edit");
  editBtn.setAttribute("aria-selected", effMode === "edit" ? "true" : "false");

  // GT group visibility & counts
  $("ulbGtGroup").hidden = isUpload;
  $("ulbSep").hidden = isUpload;
  if ($("rawYoloDrawer")) $("rawYoloDrawer").hidden = isUpload;

  if (!isUpload && detail) {
    updateTabCountsUI();
    const portN = (detail.external_ports || []).length;
    const ocrN = (detail.ocr_tokens || []).length;
    const portChip = $("ulbGtGroup").querySelector('[data-layer="gtPorts"]');
    const ocrChip = $("ulbGtGroup").querySelector('[data-layer="gtOcr"]');
    if (portChip) portChip.hidden = portN === 0 && detail.dataset !== "external_port_examples";
    if (ocrChip) ocrChip.classList.toggle("is-empty", ocrN === 0);
  }

  // Live group counts & loading indicator
  const livePartsN = state.liveData?.schematic?.components?.length;
  const liveOcrN = state.liveData?.ocr_tokens?.length;
  $("cntLiveParts").textContent = livePartsN != null ? String(livePartsN) : "—";
  $("cntLiveOcr").textContent = liveOcrN != null ? String(liveOcrN) : "—";

  const statusPill = $("liveStatusPill");
  if (state.liveLoading) {
    statusPill.hidden = false;
    statusPill.textContent = "Identifying…";
    statusPill.className = "ulb-live-status mono is-loading";
  } else if (state.liveError) {
    statusPill.hidden = false;
    statusPill.textContent = "Error";
    statusPill.className = "ulb-live-status mono is-error";
  } else {
    statusPill.hidden = true;
  }

  const rerunBtn = $("btnRerunLive");
  rerunBtn.hidden = isUpload;
  rerunBtn.disabled = state.liveLoading;
  rerunBtn.textContent = state.liveLoading
    ? "Identifying…"
    : state.liveData
      ? "↻ Re-run"
      : "▶ Identify";

  // Original Scan button state
  const origBtn = $("btnOriginalScan");
  if (origBtn) {
    origBtn.classList.toggle("active", Boolean(state.showOriginalScan));
    origBtn.setAttribute("aria-pressed", state.showOriginalScan ? "true" : "false");
  }

  // Toggle chip states (appear visually off while Original Scan is active)
  for (const chip of $("unifiedLayerBar").querySelectorAll(".layer-chip[data-layer]")) {
    const key = chip.dataset.layer;
    const on = !state.showOriginalScan && Boolean(state.layers[key]) && effMode !== "diff";
    chip.classList.toggle("active", on);
    chip.setAttribute("aria-pressed", on ? "true" : "false");
    chip.classList.toggle("is-loading", Boolean(state.liveLoading && key.startsWith("live") && state.layers[key]));
  }
}

// ---------------------------------------------------------------------------
// Inspector Dialog Lifecycle (Catalog Tiles & Storefront Uploads)
// ---------------------------------------------------------------------------

async function openInspectorAtIndex(index, opts = {}) {
  if (index < 0 || index >= state.items.length) return;
  if (!labelEditor.confirmDiscardUnsavedChanges("switch to another tile")) return;
  if (state.editor.active) labelEditor.exitEditMode(true);
  const item = state.items[index];
  state.currentIndex = index;
  await openInspectorById(item.item_id, item, opts);
}

async function openUploadInspector(jobId) {
  const dialog = $("inspectorDialog");
  if (!dialog.open) dialog.showModal();
  if (state.detailAbort) state.detailAbort.abort();
  if (state.layersAbort) state.layersAbort.abort();
  if (state.editor.active) labelEditor.exitEditMode(true);

  activeUploadJob = null;
  state.activeItemId = `upload:${jobId}`;
  state.currentDetail = null;
  state.liveData = null;
  state.liveLoading = true;
  state.liveError = null;
  state.currentIndex = -1;
  state.inspectorMode = "inspect";
  state.selectedUKey = null;
  state.hoveredUKey = null;

  // For Storefront uploads, preserve user's Labels toggle preferences for catalog tiles (Labels are simply
  // ignored while currentDetail === null) and ensure Identified Schematic is visible immediately
  state.showOriginalScan = false;
  state.layers.liveSchematic = true;
  $("scanOpacitySlider").value = String(state.scanOpacity);

  updateStepperUI();
  syncInspectorControlsUI();

  $("inspectorTitle").textContent = `Storefront Upload #${jobId}`;
  $("inspectorBadges").innerHTML = '<span class="badge badge-split-val">Storefront Upload</span>';
  $("btnRevertOriginal").hidden = true;
  $("unsavedBadge").hidden = true;
  $("btnOpenRawImg").href = `/api/training-data/uploads/${encodeURIComponent(jobId)}/image/original`;
  studio.updateInspectorIssueCount(`upload:${jobId}`);

  $("stageLoading").hidden = false;
  try {
    const [job] = await Promise.all([api.training.getUpload(jobId), ensureSymbolLibrary()]);
    activeUploadJob = job;
    state.liveData = job;
    state.liveLoading = false;

    $("inspectorTitle").textContent = job.title || job.filename || `Upload #${jobId}`;
    const badges = $("inspectorBadges");
    badges.innerHTML = `<span class="badge badge-split-val">Storefront #${jobId}</span>`;
    if (job.has_edited_schematic) {
      badges.innerHTML += '<span class="badge badge-split-train">User Edited</span>';
    }
    if (job.meta?.orig_width && job.meta?.orig_height) {
      badges.innerHTML += `<span class="badge badge-res tabular-nums">${job.meta.orig_width}×${job.meta.orig_height} px</span>`;
    }

    syncInspectorControlsUI();
    stageView.loadStageImageForMode(
      true,
      `/api/training-data/uploads/${encodeURIComponent(jobId)}/image/original`,
      [job.meta?.orig_width || 0, job.meta?.orig_height || 0]
    );
    stageView.updateSidebarForMode();
  } catch (err) {
    state.liveLoading = false;
    state.liveError = err.message || String(err);
    $("stageLoading").hidden = true;
    syncInspectorControlsUI();
    showToast(`Could not load upload #${jobId}: ${state.liveError}`, 4000, true);
  }
}

async function openInspectorById(itemId, summaryItem = null, opts = {}) {
  activeUploadJob = null;
  const dialog = $("inspectorDialog");
  if (!dialog.open) {
    dialog.showModal();
  }

  if (state.detailAbort) state.detailAbort.abort();
  if (state.layersAbort) {
    state.layersAbort.abort();
    state.layersAbort = null;
  }

  const controller = new AbortController();
  state.detailAbort = controller;
  state.activeItemId = itemId;
  state.liveData = state.layersCache.get(itemId) || null;
  state.liveLoading = false;
  state.liveError = null;
  state.showOriginalScan = false;
  state.hoveredIdx = null;
  state.selectedIdx = null;
  state.selectedUKey = null;
  state.hoveredUKey = null;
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
  studio.updateInspectorIssueCount(itemId);
  updateStepperUI();

  // If opened from Sheet Tile Map or Issues Queue with initialWorkspace === "layers", enable Identified Schematic
  if (opts.initialWorkspace === "layers") {
    state.layers.liveSchematic = true;
  }
  $("scanOpacitySlider").value = String(state.scanOpacity);

  syncInspectorControlsUI();

  // Fetch cached/live layers immediately in parallel if any Live layer or Diff mode is active
  if (anyLiveLayerEnabled()) {
    loadLiveLayersForTile(itemId, { refresh: Boolean(opts.forceRefreshLayers) });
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
  $("btnRevertOriginal").hidden = !detail.has_backup;
  $("unsavedBadge").hidden = true;

  // Update Audit PNG availability in Display Options GT Source selector
  const gtSel = $("gtVariantSelect");
  const optP1 = gtSel?.querySelector('option[value="pass1"]');
  const optP2 = gtSel?.querySelector('option[value="pass2"]');
  if (optP1) optP1.hidden = !detail.overlay_urls?.pass1;
  if (optP2) {
    optP2.hidden = !detail.overlay_urls?.pass2;
    optP2.textContent = detail.overlay_urls?.pass1 ? "Pass 2 Audit PNG" : "Audit PNG";
  }
  if (
    (state.gtVariant === "pass1" && !detail.overlay_urls?.pass1) ||
    (state.gtVariant === "pass2" && !detail.overlay_urls?.pass2)
  ) {
    state.gtVariant = "merged";
    if (gtSel) gtSel.value = "merged";
  }

  // Ensure sensible GT layer defaults for OCR-only or Port-only datasets
  const yoloN = (detail.yolo_labels || []).length;
  const gemN = (detail.gemini_objects || []).length;
  const ocrN = (detail.ocr_tokens || []).length;
  const portN = (detail.external_ports || []).length;
  if (detail.dataset === "external_port_examples" && portN > 0 && yoloN === 0) {
    state.layers.gtParts = false;
    state.layers.gtPorts = true;
  } else if (ocrN > 0 && yoloN === 0 && gemN === 0 && !state.layers.gtOcr && !anyLiveLayerEnabled()) {
    state.layers.gtParts = false;
    state.layers.gtOcr = true;
  } else if (yoloN + gemN > 0 && !state.layers.gtParts && !state.layers.gtOcr && !state.layers.gtPorts && !anyLiveLayerEnabled()) {
    state.layers.gtParts = true;
  }

  state.activeMode = chooseDefaultMode(detail);

  renderSidebarMetadata(detail);
  labelEditor.updateRawYoloPreview();
  syncInspectorControlsUI();
  stageView.updateSidebarForMode();
  $("labelsTableWrap").scrollTop = 0;

  stageView.loadStageImageForMode(true);
}

function renderSidebarMetadata(detail) {
  stageView.renderSidebarMetadata(detail, {
    onPartClick: () => {},
  });
}

function syncSavedDetailIntoGallery(updatedDetail) {
  state.detailCache.set(updatedDetail.item_id, updatedDetail);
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
  studio.wireEvents();

  const dialog = $("inspectorDialog");

  const tryCloseInspector = () => {
    if (!labelEditor.confirmDiscardUnsavedChanges("close the inspector")) return;
    if (state.editor.active) labelEditor.exitEditMode(true);
    dialog.close();
  };

  $("btnCloseInspector").addEventListener("click", tryCloseInspector);
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) tryCloseInspector();
    // Dismiss Display Options popover when clicking outside it
    const optsMenu = $("displayOptionsMenu");
    if (optsMenu?.open && !e.target.closest("#displayOptionsMenu")) {
      optsMenu.open = false;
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
    activeUploadJob = null;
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

  // 3-Way Mode Switch (Inspect | Diff; Edit GT is handled via btnToggleEditMode in labelEditor)
  $("btnModeInspect").addEventListener("click", () => setUnifiedMode("inspect"));
  $("btnModeDiff").addEventListener("click", () => setUnifiedMode("diff"));

  // Unified Layer Toggle Bar switches + Original Scan button
  $("unifiedLayerBar").addEventListener("click", (e) => {
    const chip = e.target.closest(".layer-chip[data-layer]");
    if (!chip || chip.disabled) return;
    toggleLayer(chip.dataset.layer);
  });
  $("btnOriginalScan")?.addEventListener("click", () => toggleOriginalScan());

  // Run / Re-run Identification button
  $("btnRerunLive").addEventListener("click", () => {
    const targetId = state.activeItemId || state.currentDetail?.item_id;
    if (!targetId || activeUploadJob) return;
    state.showOriginalScan = false;
    const isForceRefresh = Boolean(state.liveData);
    if (!anyLiveLayerEnabled()) {
      state.layers.liveSchematic = true;
    }
    loadLiveLayersForTile(targetId, { refresh: isForceRefresh });
  });

  // Scan opacity, Zoom, Paper theme & GT Source options
  $("scanOpacitySlider").addEventListener("input", (e) => {
    state.scanOpacity = parseInt(e.target.value, 10) || 0;
    stageView.renderRasterLayers();
  });

  $("btnStageZoomOut").addEventListener("click", () => stage.zoomOut());
  $("btnStageZoomReset").addEventListener("click", () => stage.reset100());
  $("btnStageZoomIn").addEventListener("click", () => stage.zoomIn());
  $("btnStageZoomFit").addEventListener("click", () => stage.fit());

  $("chkStagePaperTheme").addEventListener("change", (e) => {
    state.paperTheme = Boolean(e.target.checked);
    stageView.renderRasterLayers();
    stageView.renderSchematicLayer();
  });

  $("gtVariantSelect").addEventListener("change", (e) => {
    state.gtVariant = e.target.value || "merged";
    if (state.gtVariant === "pass1" || state.gtVariant === "pass2") {
      stageView.loadStageImageForMode(false);
    } else {
      stageView.loadStageImageForMode(false);
      stageView.renderAll();
    }
  });

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (!dialog.open) return;
    if ($("flagIssueDialog")?.open || $("uploadSheetDialog")?.open || $("sheetMapDialog")?.open) return;

    const tag = document.activeElement?.tagName;
    const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

    if (labelEditor.handleEditorKeydown(e, { inInput })) return;
    if (e.metaKey || e.ctrlKey || e.altKey || inInput) return;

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
  gallery.syncFilterControls();

  await Promise.all([gallery.loadSummary(), gallery.loadItems(), studio.refreshStudioBadges()]);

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
