/**
 * RetroSchem Training Data Explorer — Interactive Visual Label Editor
 *
 * Owns pointer engine (draw box, move box/port, 8-handle resize, drag/toggle
 * keypoints), undo/redo snapshot stack, right-hand attribute editor sidebar,
 * raw YOLO-Pose `.txt` draft serializer, and atomic save/revert via
 * `api.training.saveLabels` & `api.training.revertLabels`.
 */

import { api } from "../api.js?v=20261224b";
import { buildTagGroup } from "./stage.js?v=20261224b";
import {
  $,
  DEFAULT_STAGE_HUD_TEXT,
  EXT_PORT_COLOR,
  GEMINI_CLASSES,
  PORT_KINDS,
  RESIZE_HANDLES,
  clampNum,
  classColor,
  copyText,
  el,
  getBBoxPx,
  getCurrentModeItems,
  getEditableLayers,
  getIdleHudText,
  getPinNamesForClass,
  getSelectedDraftItem,
  getYoloClasses,
  getYoloKeypointsPx,
  showToast,
  state,
  svgEl,
  updateTabCountsUI,
} from "./state.js?v=20261224b";

export function createLabelEditor({
  stageView,
  syncModeTabsUI,
  setInspectorMode,
  setInspectorWorkspace,
  renderSidebarMetadata,
  syncSavedDetailIntoGallery,
}) {
  const { stage } = stageView;

  // -------------------------------------------------------------------------
  // Draft Geometry & Raw YOLO Serializer
  // -------------------------------------------------------------------------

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
    const arr =
      layer === "yolo"
        ? draft.yolo_labels
        : layer === "gemini"
          ? draft.gemini_objects
          : draft.external_ports;
    arr.forEach((it, i) => {
      it.index = i;
    });
  }

  // -------------------------------------------------------------------------
  // Undo / Redo Stack
  // -------------------------------------------------------------------------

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

  function confirmDiscardUnsavedChanges(actionDesc = "continue") {
    if (!state.editor.active || !state.editor.dirty) return true;
    return window.confirm(`You have unsaved label edits. Discard changes and ${actionDesc}?`);
  }

  // -------------------------------------------------------------------------
  // Tool & Edit Mode Lifecycle
  // -------------------------------------------------------------------------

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
        ? `Selected: ${stageView.describeItem(state.selectedIdx)}`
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
    stageView.updateSidebarForMode();
    updateRawYoloPreview();
    renderSelectedEditorPanel();
    $("stageHudHover").textContent = getIdleHudText();

    if (wasBaked) {
      stageView.loadStageImageForMode(false);
    } else {
      stageView.renderSvgOverlay();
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
    stageView.updateSidebarForMode();
    updateRawYoloPreview();
    stageView.renderSvgOverlay();
    $("stageHudHover").textContent = state.selectedIdx !== null
      ? `Selected: ${stageView.describeItem(state.selectedIdx)}`
      : DEFAULT_STAGE_HUD_TEXT;
  }

  function refreshAfterEditorMutation() {
    updateTabCountsUI();
    stageView.updateSidebarForMode();
    updateRawYoloPreview();
    stageView.renderSvgOverlay();
    syncEditorToolbarUI();
    renderSelectedEditorPanel();
    $("stageHudHover").textContent = state.selectedIdx !== null
      ? `Selected: ${stageView.describeItem(state.selectedIdx)}`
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

  // -------------------------------------------------------------------------
  // Interactive SVG Resize & Keypoint Handles
  // -------------------------------------------------------------------------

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

  // -------------------------------------------------------------------------
  // Canvas Drag / Resize / Keypoint Drag / Draw Box Pointer Engine
  // -------------------------------------------------------------------------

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
    if (!detail || !draft) return null;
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
            stageView.selectItem(idx, "svg");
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
        stageView.renderSvgOverlay();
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
        stageView.renderSvgOverlay();
        updateLiveCoordInputs(item);
        return;
      }

      if (drag.kind === "drag-kp") {
        const slot = item.kp_slots?.[drag.slot];
        if (!slot) return;
        slot.x = pt.x;
        slot.y = pt.y;
        syncYoloKeypointsFromSlots(item, imgW, imgH);
        stageView.renderSvgOverlay();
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
        stageView.renderSvgOverlay();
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

  // -------------------------------------------------------------------------
  // Inline Selected Annotation Attribute Editor (Right Sidebar)
  // -------------------------------------------------------------------------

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

  // -------------------------------------------------------------------------
  // Save Changes (PUT) & Revert Original (POST) via api.training.*
  // -------------------------------------------------------------------------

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
      const updated = await api.training.saveLabels(detail.item_id, payload);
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
      const restored = await api.training.revertLabels(detail.item_id);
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
      stageView.updateSidebarForMode();
      updateRawYoloPreview();
      stageView.renderSvgOverlay();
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

  function wireEditorControls() {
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

    // Copy raw YOLO .txt
    $("btnCopyRawYolo").addEventListener("click", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      const raw = state.editor.active
        ? formatDraftRawYoloTxt()
        : (state.currentDetail?.raw_yolo_txt || "");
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

    wireCanvasEditorEvents();
  }

  function handleEditorKeydown(e, { inInput }) {
    // Modifier shortcuts in Edit Mode (only when Ground-Truth Labels workspace is visible)
    if (state.activeWorkspace === "labels" && state.editor.active && (e.metaKey || e.ctrlKey) && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === "z" && !inInput) {
        e.preventDefault();
        if (e.shiftKey) redoEdit();
        else undoEdit();
        return true;
      }
      if (k === "y" && !inInput) {
        e.preventDefault();
        redoEdit();
        return true;
      }
      if (k === "s") {
        e.preventDefault();
        saveEdits();
        return true;
      }
    }

    if (e.metaKey || e.ctrlKey || e.altKey || inInput) return false;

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
      return true;
    }

    if (state.activeWorkspace !== "labels" || !state.editor.active) return false;

    if (e.code === "Space") {
      e.preventDefault();
      state.spacePan = true;
      return true;
    }
    if (e.key === "Escape" && state.editor.tool !== "select") {
      e.preventDefault();
      setEditorTool("select");
      return true;
    }
    if ((e.key === "Delete" || e.key === "Backspace") && state.selectedIdx !== null) {
      e.preventDefault();
      deleteSelectedAnnotation();
      return true;
    }
    if (e.key === "v" || e.key === "V") {
      e.preventDefault();
      setEditorTool("select");
      return true;
    }
    if (e.key === "b" || e.key === "B") {
      e.preventDefault();
      setEditorTool(state.editor.tool === "draw" ? "select" : "draw");
      return true;
    }
    return false;
  }

  return {
    formatDraftRawYoloTxt,
    updateRawYoloPreview,
    confirmDiscardUnsavedChanges,
    setEditorTool,
    syncEditorToolbarUI,
    enterEditMode,
    exitEditMode,
    deleteSelectedAnnotation,
    undoEdit,
    redoEdit,
    renderEditHandlesSvg,
    renderSelectedEditorPanel,
    saveEdits,
    revertOriginal,
    wireEditorControls,
    handleEditorKeydown,
  };
}
