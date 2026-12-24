/**
 * RetroSchem Training Data Explorer — SVG Handles & Canvas Pointer Engine
 *
 * Owns interactive SVG resize/keypoint handles, draw-box preview overlay,
 * pin coordinate tooltip, and pointer-driven drag / 8-handle resize /
 * keypoint drag-or-toggle / box-and-port creation on the label stage.
 */

import { buildTagGroup } from "./stage.js?v=20261224b";
import {
  $,
  RESIZE_HANDLES,
  clampNum,
  classColor,
  getBBoxPx,
  getPinNamesForClass,
  getSelectedDraftItem,
  getYoloClasses,
  showToast,
  state,
  svgEl,
} from "./state.js?v=20261224b";

export function createEditorPointerEngine({
  stageView,
  captureEditorSnapshot,
  pushUndoSnapshot,
  setEditorTool,
  refreshAfterEditorMutation,
  updateLiveCoordInputs,
  syncYoloGeomFromPx,
  syncYoloKeypointsFromSlots,
  syncGeminiGeomFromPx,
  syncPortGeom,
}) {
  const { stage } = stageView;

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

  return {
    showPinTooltip,
    hidePinTooltip,
    renderEditHandlesSvg,
    wireCanvasEditorEvents,
  };
}
