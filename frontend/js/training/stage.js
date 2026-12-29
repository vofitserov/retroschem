/**
 * RetroSchem Training Data Explorer — GPU Zoom/Pan Stage, SVG Overlay & Table Sync
 *
 * Owns `StageController` (25%..800% GPU zoom/pan + coordinate projection),
 * pixel-aligned SVG vector overlay rendering (YOLO-Pose, Gemini Audited,
 * External Ports, OCR Text), clickable per-class color legend, and
 * bidirectional hover/click sync with the right-hand annotations table.
 */

import {
  $,
  EXT_PORT_COLOR,
  basename,
  classColor,
  edgeColor,
  el,
  formatKind,
  formatSplit,
  getActiveDataSource,
  getBBoxPx,
  getCurrentModeItems,
  getEffectiveTableMode,
  getGeminiPinsPx,
  getIdleHudText,
  getItemGroupKey,
  getStageImageUrlForMode,
  getYoloKeypointsPx,
  isItemVisibleOnCanvas,
  populateSelect,
  showToast,
  state,
  svgEl,
} from "./state.js";
import {
  DIFF_COLORS,
  appendDiffSvg,
  appendLiveOcrSvg,
  appendLivePartsSvg,
  buildMergedGtComponents,
  computeGtLiveDiff,
  extractLiveComponents,
  extractLiveOcrTokens,
  renderSchematicToCanvas,
} from "./unified_layers.js";

// ---------------------------------------------------------------------------
// Zoom & Pan Stage Controller (Image + Pixel-Aligned SVG)
// ---------------------------------------------------------------------------

export class StageController {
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
      if (
        state.editor.active &&
        (state.editor.tool !== "select" ||
          e.target.closest?.(".ov-item, .ov-resize-handle-group, .ov-pin-handle"))
      ) {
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
    // Do not shift the schematic if the point is already visible in the viewport
    if (sx >= 4 && sx <= vw - 4 && sy >= 4 && sy <= vh - 4) {
      return;
    }
    this.tx = Math.round(vw / 2 - ix * this.zoom);
    this.ty = Math.round(vh / 2 - iy * this.zoom);
    this.isFit = false;
    this._applyTransform();
  }

  panToBBoxIfOutOfView(x0, y0, bw, bh) {
    if (!this.width || !this.height) return;
    const vw = this.viewport.clientWidth;
    const vh = this.viewport.clientHeight;
    const sx0 = x0 * this.zoom + this.tx;
    const sy0 = y0 * this.zoom + this.ty;
    const sx1 = (x0 + bw) * this.zoom + this.tx;
    const sy1 = (y0 + bh) * this.zoom + this.ty;
    // If component bbox is already in view, never shift the schematic
    if (sx1 > 4 && sx0 < vw - 4 && sy1 > 4 && sy0 < vh - 4) {
      return;
    }
    const cx = x0 + bw * 0.5;
    const cy = y0 + bh * 0.5;
    this.tx = Math.round(vw / 2 - cx * this.zoom);
    this.ty = Math.round(vh / 2 - cy * this.zoom);
    this.isFit = false;
    this._applyTransform();
  }
}

// ---------------------------------------------------------------------------
// Shared SVG Overlay Primitive Helpers
// ---------------------------------------------------------------------------

export function buildTagGroup(x, y, text, borderColor, placeBelow = false, hoverOnly = false) {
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

// ---------------------------------------------------------------------------
// Stage + Legend + Table Bidirectional View Factory
// ---------------------------------------------------------------------------

export function createStageView({ onZoomChange, onFlagDiffItem } = {}) {
  let editorHooks = {
    renderEditHandles: null,
    onSelectionChanged: null,
    onCancelPlaceKp: null,
  };
  let lastUnifiedItems = new Map(); // ukey -> { bbox, label, liveCompId }
  let lastDiffResult = null;

  const stage = new StageController(
    $("stageViewport"),
    $("stageTransformLayer"),
    $("stageImage"),
    $("stageSvg"),
    {
      onZoomChange: (pct) => {
        onZoomChange?.(pct);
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

  function setEditorHooks(hooks = {}) {
    editorHooks = { ...editorHooks, ...hooks };
  }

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

  function getStageDims() {
    const img = $("stageImage");
    const w =
      state.currentDetail?.width ||
      state.liveData?.meta?.orig_width ||
      stage.width ||
      img?.naturalWidth ||
      1000;
    const h =
      state.currentDetail?.height ||
      state.liveData?.meta?.orig_height ||
      stage.height ||
      img?.naturalHeight ||
      1000;
    return [w, h];
  }

  function renderRedSelectionOutline(svg, bbox) {
    for (const prev of svg.querySelectorAll(".ov-selection-red-group")) prev.remove();
    if (!bbox || bbox.length !== 4) return;
    const pad = 4;
    const x0 = Math.max(0, bbox[0] - pad);
    const y0 = Math.max(0, bbox[1] - pad);
    const bw = Math.max(8, bbox[2] + pad * 2);
    const bh = Math.max(8, bbox[3] + pad * 2);

    const g = svgEl("g", { class: "ov-selection-red-group", "pointer-events": "none" });
    g.appendChild(
      svgEl("rect", {
        class: "ov-selected-red-halo",
        x: x0,
        y: y0,
        width: bw,
        height: bh,
        rx: 4,
      })
    );
    g.appendChild(
      svgEl("rect", {
        class: "ov-selected-red-box",
        x: x0,
        y: y0,
        width: bw,
        height: bh,
        rx: 4,
      })
    );
    const editLayer = svg.querySelector(".ov-edit-controls");
    if (editLayer) svg.insertBefore(g, editLayer);
    else svg.appendChild(g);
  }

  function applyUnifiedSelectionVisuals() {
    const svg = $("stageSvg");
    for (const prev of svg.querySelectorAll(".is-selected")) prev.classList.remove("is-selected");
    for (const prev of svg.querySelectorAll(".is-hovered")) prev.classList.remove("is-hovered");
    for (const prev of svg.querySelectorAll(".ov-selection-red-group")) prev.remove();
    const tbody = $("labelsTableBody");
    for (const prev of tbody.querySelectorAll("tr.is-selected")) prev.classList.remove("is-selected");
    for (const prev of tbody.querySelectorAll("tr.is-hovered")) prev.classList.remove("is-hovered");

    if (state.selectedUKey) {
      const g = svg.querySelector(`.ov-item[data-ukey="${CSS.escape(state.selectedUKey)}"]`);
      if (g) {
        g.classList.add("is-selected");
        svg.appendChild(g);
      }
      const row = tbody.querySelector(`tr[data-ukey="${CSS.escape(state.selectedUKey)}"]`);
      if (row) row.classList.add("is-selected");
      const entry = lastUnifiedItems.get(state.selectedUKey);
      if (entry?.bbox) {
        renderRedSelectionOutline(svg, entry.bbox);
      }
    }
    if (state.hoveredUKey) {
      const g = svg.querySelector(`.ov-item[data-ukey="${CSS.escape(state.hoveredUKey)}"]`);
      if (g) {
        g.classList.add("is-hovered");
        svg.appendChild(g);
      }
      const row = tbody.querySelector(`tr[data-ukey="${CSS.escape(state.hoveredUKey)}"]`);
      if (row) row.classList.add("is-hovered");
    }
  }

  function setUnifiedHover(ukey, infoText = "") {
    state.hoveredUKey = ukey;
    applyUnifiedSelectionVisuals();
    renderSchematicLayer();
    const hud = $("stageHudHover");
    if (ukey && infoText) {
      hud.textContent = infoText;
    } else if (state.selectedUKey && lastUnifiedItems.has(state.selectedUKey)) {
      hud.textContent = `Selected: ${lastUnifiedItems.get(state.selectedUKey).summary}`;
    } else {
      hud.textContent = "Toggle Labels or Identified layers above · Drag to pan · Scroll to zoom";
    }
  }

  function selectUnifiedItem(ukey, source = "svg") {
    state.selectedUKey = ukey;
    applyUnifiedSelectionVisuals();
    renderSchematicLayer();
    const entry = ukey ? lastUnifiedItems.get(ukey) : null;
    if (entry) {
      $("stageHudHover").textContent = `Selected: ${entry.summary}`;
      if (source === "svg") {
        const row = $("labelsTableBody").querySelector(`tr[data-ukey="${CSS.escape(ukey)}"]`);
        row?.scrollIntoView({ block: "nearest", behavior: "smooth" });
      } else if (source === "table" && entry.bbox) {
        const [x0, y0, bw, bh] = entry.bbox;
        stage.panToBBoxIfOutOfView(x0, y0, bw, bh);
      }
    } else {
      $("stageHudHover").textContent = "Toggle Labels or Identified layers above · Drag to pan · Scroll to zoom";
    }
  }

  function renderMergedGtPartsSvg(svg, gtParts) {
    const jcFrag = document.createDocumentFragment();
    const compFrag = document.createDocumentFragment();
    for (const item of gtParts) {
      if (item.isAux && !state.overlays.junctions) continue;
      if (state.hiddenClasses.has(item.cls)) continue;
      const [x0, y0, bw, bh] = item.bbox;
      const color = classColor(item.cls);
      const g = svgEl("g", { class: "ov-item", "data-ukey": item.key });

      if (item.cls === "junction" || item.cls === "crossing") {
        const cx = item.keypoints[0]?.x ?? (x0 + bw / 2);
        const cy = item.keypoints[0]?.y ?? (y0 + bh / 2);
        appendJunctionOrCrossingVisuals(g, item.yoloIdx ?? item.geminiIdx ?? 0, item.cls, color, x0, y0, bw, bh, cx, cy);
      } else {
        if (state.overlays.boxes) {
          g.appendChild(svgEl("rect", { class: "ov-box-halo", x: x0, y: y0, width: bw, height: bh, rx: 3 }));
          g.appendChild(svgEl("rect", {
            class: "ov-box",
            x: x0, y: y0, width: bw, height: bh,
            fill: color, "fill-opacity": "0.11",
            stroke: color, rx: 3,
          }));
        }
        if (state.overlays.keypoints && item.keypoints.length > 0) {
          for (const kp of item.keypoints) {
            g.appendChild(buildKeypointMarker(kp, color, state.overlays.tags));
          }
        }
        if (state.overlays.tags) {
          const meta = [item.refdes, item.part_number || item.value].filter(Boolean);
          const tagText = meta.length ? `${meta.join(" · ")} (${item.cls})` : item.cls;
          g.appendChild(buildTagGroup(x0, y0, tagText, color, y0 < 24));
        }
      }

      const summary = `${item.cls.toUpperCase()}${item.refdes ? ` · ${item.refdes}` : ""}${item.value || item.part_number ? ` · ${item.value || item.part_number}` : ""} (Label)`;
      lastUnifiedItems.set(item.key, { bbox: item.bbox, summary, liveCompId: null });
      g.addEventListener("mouseenter", () => setUnifiedHover(item.key, summary));
      g.addEventListener("mouseleave", () => { if (state.hoveredUKey === item.key) setUnifiedHover(null); });
      g.addEventListener("click", (e) => {
        if (stage.didDrag) return;
        e.stopPropagation();
        selectUnifiedItem(item.key, "svg");
      });
      (item.isAux ? jcFrag : compFrag).appendChild(g);
    }
    svg.appendChild(jcFrag);
    svg.appendChild(compFrag);
  }

  function renderRasterLayers() {
    const img = $("stageImage");
    const vp = $("stageViewport");
    const isOrig = Boolean(state.showOriginalScan);
    const isDarkBg = Boolean(!isOrig && !state.paperTheme);

    vp.classList.toggle("is-original-scan", isOrig);
    vp.classList.toggle("is-dark-schematic", isDarkBg);
    vp.classList.toggle("is-paper-theme", Boolean(!isOrig && state.paperTheme));
    img.style.opacity = isOrig
      ? "1"
      : String(Math.max(0, Math.min(1, Number(state.scanOpacity ?? 22) / 100)));

    const outImg = $("stageOverlayOutlines");
    const wireImg = $("stageOverlayWires");
    const urls = state.liveData?.preview_urls || {};
    const showOutlines = Boolean(!isOrig && state.layers.liveOutlines && urls.layer_background);
    const showWires = Boolean(!isOrig && state.layers.liveWires && urls.layer_lines);

    if (outImg) {
      outImg.hidden = !showOutlines;
      if (showOutlines && outImg.dataset.src !== urls.layer_background) {
        outImg.dataset.src = urls.layer_background;
        outImg.src = urls.layer_background;
      }
    }
    if (wireImg) {
      wireImg.hidden = !showWires;
      wireImg.classList.toggle("blend-lighten", showOutlines && showWires);
      if (showWires && wireImg.dataset.src !== urls.layer_lines) {
        wireImg.dataset.src = urls.layer_lines;
        wireImg.src = urls.layer_lines;
      }
    }

    const ercEl = $("stageHudErc");
    if (ercEl) {
      const erc = state.liveData?.erc;
      if (erc) {
        const compsN = state.liveData?.schematic?.components?.length ?? 0;
        const netsN = erc.nets?.length ?? erc.node_count ?? 0;
        ercEl.hidden = false;
        ercEl.textContent =
          erc.error_count > 0
            ? `Identified: ${compsN} parts · ${netsN} nets · ERC ${erc.error_count} Err`
            : `Identified: ${compsN} parts · ${netsN} nets · ERC OK`;
        ercEl.classList.toggle("is-err", erc.error_count > 0);
      } else {
        ercEl.hidden = true;
      }
    }
  }

  function renderSchematicLayer() {
    const canvas = $("stageSchematicCanvas");
    if (!canvas) return;
    const showSch = Boolean(!state.showOriginalScan && state.layers.liveSchematic && state.liveData?.schematic);
    canvas.hidden = !showSch;
    if (!showSch) return;
    const [imgW, imgH] = getStageDims();
    const selEntry = state.selectedUKey ? lastUnifiedItems.get(state.selectedUKey) : null;
    const hovEntry = state.hoveredUKey ? lastUnifiedItems.get(state.hoveredUKey) : null;
    renderSchematicToCanvas(canvas, state.liveData, state.symbolLib, imgW, imgH, {
      lightMode: Boolean(state.paperTheme),
      selectedId: selEntry?.liveCompId || null,
      hoveredId: hovEntry?.liveCompId || null,
    });
  }

  function renderSvgOverlay() {
    const svg = $("stageSvg");
    svg.textContent = "";

    if (state.showOriginalScan) {
      $("stageHudHover").textContent = "Viewing unmodified original scan (all layers off) · Click Original Scan or any layer to restore";
      return;
    }
    if (!state.hoveredUKey && !state.selectedUKey && !state.editor.active) {
      $("stageHudHover").textContent = "Toggle Labels or Identified layers above · Drag to pan · Scroll to zoom";
    }

    const detail = state.currentDetail;
    const [imgW, imgH] = getStageDims();

    // 1. Edit GT Mode: exact single-layer editable canvas with drag/resize/keypoint handles
    if (state.editor.active) {
      const src = getActiveDataSource();
      if (!detail || !src) return;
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
      if (state.selectedIdx !== null) applySvgStateClass(state.selectedIdx, "is-selected", true);
      if (state.hoveredIdx !== null) applySvgStateClass(state.hoveredIdx, "is-hovered", true);
      editorHooks.renderEditHandles?.(svg, imgW, imgH);
      return;
    }

    lastUnifiedItems.clear();

    // 2. Diff Mode: automatic IoU comparison between Ground Truth & Live Recognition
    if (state.inspectorMode === "diff") {
      const gtParts = detail ? buildMergedGtComponents(detail, imgW, imgH, { variant: state.gtVariant === "gemini" ? "gemini" : state.gtVariant === "yolo" ? "yolo" : "merged" }) : [];
      const liveInfo = extractLiveComponents(state.liveData, imgW, imgH);
      const diff = computeGtLiveDiff(gtParts, liveInfo.components);
      lastDiffResult = diff;

      for (const it of diff.items) {
        const desc =
          it.status === "missed"
            ? `MISSED: ${it.cls.toUpperCase()}${it.gt?.refdes ? ` (${it.gt.refdes})` : ""}`
            : it.status === "mismatched"
              ? `CLASS MISMATCH: Label ${it.cls} vs Identified ${it.liveCls} (IoU ${Math.round(it.iou * 100)}%)`
              : it.status === "extra"
                ? `EXTRA Identified: ${it.liveCls.toUpperCase()}${it.live?.refdes ? ` (${it.live.refdes})` : ""}`
                : `MATCHED: ${it.cls.toUpperCase()} (IoU ${Math.round(it.iou * 100)}%)`;
        lastUnifiedItems.set(it.key, {
          bbox: it.bbox,
          summary: desc,
          liveCompId: it.live?.id || null,
        });
      }

      appendDiffSvg(svg, diff, {
        filter: state.diffFilter || "all",
        overlays: state.overlays,
        onHover: (k) => setUnifiedHover(k, k ? lastUnifiedItems.get(k)?.summary || "" : ""),
        onClick: (k) => { if (!stage.didDrag) selectUnifiedItem(k, "svg"); },
      });
      applyUnifiedSelectionVisuals();
      return;
    }

    // 3. Inspect Mode: stack every enabled GT and Live vector layer simultaneously!
    if (detail && state.gtVariant !== "pass1" && state.gtVariant !== "pass2") {
      if (state.layers.gtParts) {
        const gtParts = buildMergedGtComponents(detail, imgW, imgH, { variant: state.gtVariant });
        renderMergedGtPartsSvg(svg, gtParts);
      }
      if (state.layers.gtOcr) {
        const ocrItems = detail.ocr_tokens || [];
        renderOcrSvg(svg, ocrItems, imgW, imgH);
        ocrItems.forEach((tok, i) => {
          const idx = tok.index ?? i;
          const g = svg.querySelector(`.ov-item[data-idx="${idx}"]:not([data-ukey])`);
          if (g) {
            const uk = `gt_ocr_${idx}`;
            g.setAttribute("data-ukey", uk);
            lastUnifiedItems.set(uk, { bbox: getBBoxPx(tok, imgW, imgH), summary: `Label OCR: "${tok.text || ""}" (${tok.category || "other"})`, liveCompId: null });
          }
        });
      }
      if (state.layers.gtPorts) {
        renderPortsSvg(svg, detail.external_ports || []);
      }
    }

    if (state.liveData) {
      if (state.layers.liveParts) {
        const liveInfo = extractLiveComponents(state.liveData, imgW, imgH);
        for (const c of liveInfo.components) {
          const meta = [c.refdes, c.value || c.part_number].filter(Boolean).join(" · ");
          lastUnifiedItems.set(c.key, {
            bbox: c.bbox,
            summary: `Identified ${c.cls.toUpperCase()}${meta ? ` · ${meta}` : ""} (${Math.round((c.confidence ?? 1) * 100)}%)`,
            liveCompId: c.id,
          });
        }
        appendLivePartsSvg(svg, liveInfo, {
          overlays: state.overlays,
          hiddenClasses: state.hiddenClasses,
          onHover: (k) => setUnifiedHover(k, k ? lastUnifiedItems.get(k)?.summary || "" : ""),
          onClick: (k) => { if (!stage.didDrag) selectUnifiedItem(k, "svg"); },
        });
      }
      if (state.layers.liveOcr) {
        const liveOcr = extractLiveOcrTokens(state.liveData, imgW, imgH);
        for (const t of liveOcr) {
          lastUnifiedItems.set(t.key, {
            bbox: t.bbox,
            summary: `Identified OCR: "${t.text}" (${t.category}, ${Math.round(t.score * 100)}%)`,
            liveCompId: null,
          });
        }
        appendLiveOcrSvg(svg, liveOcr, {
          overlays: state.overlays,
          onHover: (k) => setUnifiedHover(k, k ? lastUnifiedItems.get(k)?.summary || "" : ""),
          onClick: (k) => { if (!stage.didDrag) selectUnifiedItem(k, "svg"); },
        });
      }
    }

    applyUnifiedSelectionVisuals();
  }

  function loadStageImageForMode(shouldFit, explicitUrl = null, explicitDims = null) {
    const detail = state.currentDetail;
    const url =
      explicitUrl ||
      (detail
        ? getStageImageUrlForMode(
            detail,
            state.gtVariant === "pass1" || state.gtVariant === "pass2" ? state.gtVariant : "raw"
          )
        : "");
    if (!url) return;
    const img = $("stageImage");

    const w = explicitDims?.[0] || detail?.width || state.liveData?.meta?.orig_width || 0;
    const h = explicitDims?.[1] || detail?.height || state.liveData?.meta?.orig_height || 0;
    if (w > 0 && h > 0) {
      stage.setDimensions(w, h);
    }

    $("stageLoading").hidden = false;

    const onDone = () => {
      $("stageLoading").hidden = true;
      const nw = explicitDims?.[0] || detail?.width || state.liveData?.meta?.orig_width || img.naturalWidth;
      const nh = explicitDims?.[1] || detail?.height || state.liveData?.meta?.orig_height || img.naturalHeight;
      if (nw > 0 && nh > 0) {
        stage.setDimensions(nw, nh);
      }
      if (shouldFit) {
        requestAnimationFrame(() => stage.fit());
      }
      renderRasterLayers();
      renderSchematicLayer();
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

  function renderClassLegend(_sortedGroups, _mode) {
    const legend = $("classLegend");
    if (!legend) return;
    legend.textContent = "";
    if ($("btnShowAllClasses")) $("btnShowAllClasses").hidden = true;
  }

  function buildUnifiedTableModel() {
    const detail = state.currentDetail;
    const [imgW, imgH] = getStageDims();
    const gtParts = detail
      ? buildMergedGtComponents(detail, imgW, imgH, {
          variant: state.gtVariant === "yolo" || state.gtVariant === "gemini" ? state.gtVariant : "merged",
        })
      : [];
    const liveInfo = state.liveData ? extractLiveComponents(state.liveData, imgW, imgH) : null;
    const liveComps = liveInfo ? liveInfo.components : [];
    const diff = detail && state.liveData ? computeGtLiveDiff(gtParts, liveComps) : null;
    lastDiffResult = diff;

    // Diff Mode
    if (state.inspectorMode === "diff") {
      return { kind: "diff", diff, gtParts, liveComps };
    }

    // Inspect Mode: assemble rows from toggled layers
    const wantGtParts = Boolean(detail && state.layers.gtParts);
    const wantLiveParts = Boolean(state.liveData && (state.layers.liveParts || state.layers.liveSchematic));
    const wantGtOcr = Boolean(detail && state.layers.gtOcr);
    const wantLiveOcr = Boolean(state.liveData && state.layers.liveOcr);
    const wantPorts = Boolean(detail && state.layers.gtPorts);

    if (wantGtParts || wantLiveParts) {
      const rows = [];
      if (wantGtParts) {
        for (const g of gtParts) {
          const st = diff?.gtStatusMap?.get(g.key)?.status || null;
          rows.push({
            ukey: g.key,
            src: "gt",
            cls: g.cls,
            refdes: g.refdes,
            value: g.part_number || g.value,
            pins: g.keypoints.length,
            conf: null,
            matchStatus: st,
            bbox: g.bbox,
            liveCompId: null,
          });
        }
      }
      if (wantLiveParts) {
        for (const l of liveComps) {
          const st = diff?.liveStatusMap?.get(l.key)?.status || null;
          rows.push({
            ukey: l.key,
            src: "live",
            cls: l.cls,
            refdes: l.refdes,
            value: l.part_number || l.value,
            pins: l.pins.length,
            conf: l.confidence,
            matchStatus: st,
            bbox: l.bbox,
            liveCompId: l.id,
          });
        }
      }
      return { kind: "components", rows, hasBothSources: wantGtParts && wantLiveParts };
    }

    if (wantGtOcr || wantLiveOcr) {
      const rows = [];
      if (wantGtOcr) {
        (detail.ocr_tokens || []).forEach((t, i) => {
          const idx = t.index ?? i;
          rows.push({
            ukey: `gt_ocr_${idx}`,
            src: "gt",
            text: t.text || "—",
            cls: String(t.category || "other").toLowerCase(),
            orientation: t.orientation || "H",
            bbox: getBBoxPx(t, imgW, imgH),
          });
        });
      }
      if (wantLiveOcr) {
        for (const t of extractLiveOcrTokens(state.liveData, imgW, imgH)) {
          rows.push({
            ukey: t.key,
            src: "live",
            text: t.text || "—",
            cls: t.category,
            orientation: t.orientation,
            bbox: t.bbox,
          });
        }
      }
      return { kind: "ocr", rows, hasBothSources: wantGtOcr && wantLiveOcr };
    }

    if (wantPorts) {
      const rows = (detail.external_ports || []).map((p, i) => ({
        ukey: `gt_port_${p.index ?? i}`,
        src: "gt",
        cls: "ext_port",
        pin: p.pin_number || "—",
        label: p.label_name || p.label || "—",
        x: Math.round(p.x || 0),
        y: Math.round(p.y || 0),
        bbox: [Number(p.x || 0) - 14, Number(p.y || 0) - 14, 28, 28],
      }));
      return { kind: "ports", rows, hasBothSources: false };
    }

    return { kind: "components", rows: [], hasBothSources: false };
  }

  function renderUnifiedSidebarTable() {
    const model = buildUnifiedTableModel();
    const thead = $("labelsTableHead");
    const tbody = $("labelsTableBody");
    const diffBar = $("diffFilterBar");
    const srcPills = $("listSourcePills");
    thead.textContent = "";
    tbody.textContent = "";

    const q = state.tableSearch.trim().toLowerCase();
    const clsFilter = state.tableClass;

    if (model.kind === "diff") {
      diffBar.hidden = false;
      srcPills.hidden = true;
      $("labelsTableHeading").textContent = "Labels vs. Identified Diff";

      const diff = model.diff;
      const cnts = diff?.counts || { all: 0, missed: 0, mismatched: 0, extra: 0, matched: 0 };
      $("diffCntAll").textContent = String(cnts.all);
      $("diffCntMissed").textContent = String(cnts.missed);
      $("diffCntMismatch").textContent = String(cnts.mismatched);
      $("diffCntExtra").textContent = String(cnts.extra);
      $("diffCntMatched").textContent = String(cnts.matched);

      const headRow = document.createElement("tr");
      for (const c of ["Status", "Component", "IoU", ""]) headRow.appendChild(el("th", "", c));
      thead.appendChild(headRow);

      if (!state.liveData) {
        const tr = document.createElement("tr");
        const td = el("td", "tbl-empty", state.liveLoading ? "Running identification to compute diff…" : "Click Re-run to compare Labels against Identified components.");
        td.colSpan = 4;
        tr.appendChild(td);
        tbody.appendChild(tr);
        $("labelsTableCount").textContent = "0";
        return;
      }

      const items = (diff?.items || []).filter((it) => {
        if (state.diffFilter !== "all" && it.status !== state.diffFilter) return false;
        if (clsFilter && it.cls !== clsFilter && it.liveCls !== clsFilter) return false;
        if (q) {
          const hay = `${it.status} ${it.cls} ${it.liveCls} ${it.label} ${it.gt?.value || ""} ${it.live?.value || ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      $("labelsTableCount").textContent = String(items.length);
      if (!items.length) {
        const tr = document.createElement("tr");
        const td = el("td", "tbl-empty", "No diff items in this filter.");
        td.colSpan = 4;
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }

      const frag = document.createDocumentFragment();
      for (const it of items) {
        const tr = document.createElement("tr");
        tr.dataset.ukey = it.key;
        tr.tabIndex = 0;
        if (state.selectedUKey === it.key) tr.classList.add("is-selected");

        const stTd = document.createElement("td");
        const stBadge = el("span", `diff-status-badge st-${it.status}`, it.status === "mismatched" ? "MISMATCH" : it.status.toUpperCase());
        stTd.appendChild(stBadge);
        tr.appendChild(stTd);

        const compTd = document.createElement("td");
        const nameLine =
          it.status === "mismatched"
            ? `${it.cls} → ${it.liveCls}`
            : `${it.cls}${it.label && it.label !== it.cls.toUpperCase() ? ` · ${it.label}` : ""}`;
        compTd.appendChild(el("strong", "mono", nameLine));
        const valSub = it.gt?.part_number || it.gt?.value || it.live?.part_number || it.live?.value || "";
        if (valSub) compTd.appendChild(el("div", "muted small", valSub));
        tr.appendChild(compTd);

        tr.appendChild(el("td", "mono tabular-nums muted", it.iou > 0 ? `${Math.round(it.iou * 100)}%` : "—"));

        const actTd = document.createElement("td");
        if (it.status !== "matched") {
          const flagBtn = el("button", "btn-inline-flag", "⚑");
          flagBtn.type = "button";
          flagBtn.title = "Flag this discrepancy in the Issues Queue";
          flagBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            const note =
              it.status === "missed"
                ? `Missed ${it.cls}${it.gt?.refdes ? ` (${it.gt.refdes})` : ""}`
                : it.status === "mismatched"
                  ? `Misclassified ${it.cls} as ${it.liveCls}${it.gt?.refdes ? ` (${it.gt.refdes})` : ""}`
                  : `False positive ${it.liveCls}${it.live?.refdes ? ` (${it.live.refdes})` : ""}`;
            onFlagDiffItem?.({ bbox: it.bbox, category: "symbol", note });
          });
          actTd.appendChild(flagBtn);
        }
        tr.appendChild(actTd);

        tr.addEventListener("mouseenter", () => setUnifiedHover(it.key, lastUnifiedItems.get(it.key)?.summary || ""));
        tr.addEventListener("mouseleave", () => { if (state.hoveredUKey === it.key) setUnifiedHover(null); });
        tr.addEventListener("click", () => selectUnifiedItem(it.key, "table"));
        frag.appendChild(tr);
      }
      tbody.appendChild(frag);
      return;
    }

    diffBar.hidden = true;
    srcPills.hidden = !model.hasBothSources;

    if (model.kind === "ocr") {
      $("labelsTableHeading").textContent = "OCR Text Tokens";
      const headRow = document.createElement("tr");
      for (const c of ["Src", "Text", "Category", "Dir"]) headRow.appendChild(el("th", "", c));
      thead.appendChild(headRow);
      const filtered = model.rows.filter((r) => {
        if (model.hasBothSources && state.listSourceFilter !== "all" && r.src !== state.listSourceFilter) return false;
        if (clsFilter && r.cls !== clsFilter) return false;
        if (q && !`${r.text} ${r.cls} ${r.src}`.toLowerCase().includes(q)) return false;
        return true;
      });
      $("labelsTableCount").textContent = String(filtered.length);
      if (!filtered.length) {
        const tr = document.createElement("tr");
        const td = el("td", "tbl-empty", "No OCR tokens in active layers.");
        td.colSpan = 4;
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }
      const frag = document.createDocumentFragment();
      for (const r of filtered) {
        const tr = document.createElement("tr");
        tr.dataset.ukey = r.ukey;
        tr.appendChild(el("td", "", ""));
        tr.lastChild.appendChild(el("span", `src-pill src-${r.src}`, r.src === "gt" ? "LBL" : "ID"));
        tr.appendChild(el("td", "tbl-refdes mono", r.text));
        tr.appendChild(el("td", "mono small", r.cls));
        tr.appendChild(el("td", "mono muted", r.orientation));
        tr.addEventListener("click", () => selectUnifiedItem(r.ukey, "table"));
        frag.appendChild(tr);
      }
      tbody.appendChild(frag);
      return;
    }

    if (model.kind === "ports") {
      $("labelsTableHeading").textContent = "External Ports";
      const headRow = document.createElement("tr");
      for (const c of ["Pin #", "Label", "Pos (px)"]) headRow.appendChild(el("th", "", c));
      thead.appendChild(headRow);
      const filtered = model.rows.filter((r) => !q || `${r.pin} ${r.label}`.toLowerCase().includes(q));
      $("labelsTableCount").textContent = String(filtered.length);
      const frag = document.createDocumentFragment();
      for (const r of filtered) {
        const tr = document.createElement("tr");
        tr.dataset.ukey = r.ukey;
        tr.appendChild(el("td", "tbl-refdes", r.pin));
        tr.appendChild(el("td", "mono", r.label));
        tr.appendChild(el("td", "tbl-bbox tabular-nums", `${r.x}, ${r.y}`));
        tr.addEventListener("click", () => {
          stage.panToImagePoint(r.x, r.y);
        });
        frag.appendChild(tr);
      }
      tbody.appendChild(frag);
      return;
    }

    // Unified Components list (Labels merged, Identified, or Both!)
    $("labelsTableHeading").textContent =
      model.hasBothSources
        ? "Components (Labels + Identified)"
        : state.layers.liveParts || state.layers.liveSchematic
          ? (state.layers.gtParts ? "Components" : "Identified Components")
          : "Labeled Components";

    const headRow = document.createElement("tr");
    const cols = model.hasBothSources
      ? ["Src", "Class", "RefDes / Value", "Info"]
      : ["Class", "RefDes / Value", "Info"];
    for (const c of cols) headRow.appendChild(el("th", "", c));
    thead.appendChild(headRow);

    const filtered = model.rows.filter((r) => {
      if (model.hasBothSources && state.listSourceFilter !== "all" && r.src !== state.listSourceFilter) return false;
      if (clsFilter && r.cls !== clsFilter) return false;
      if (q && !`${r.cls} ${r.refdes || ""} ${r.value || ""} ${r.src}`.toLowerCase().includes(q)) return false;
      return true;
    });

    $("labelsTableCount").textContent =
      filtered.length === model.rows.length
        ? String(model.rows.length)
        : `${filtered.length} / ${model.rows.length}`;

    if (!filtered.length) {
      const tr = document.createElement("tr");
      const td = el("td", "tbl-empty", state.liveLoading ? "Identifying components…" : "Toggle Labels or Identified layers above to inspect components.");
      td.colSpan = cols.length;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    const frag = document.createDocumentFragment();
    for (const r of filtered) {
      if (!lastUnifiedItems.has(r.ukey)) {
        const srcTag = r.src === "gt" ? "Label" : "Identified";
        lastUnifiedItems.set(r.ukey, {
          bbox: r.bbox,
          summary: `${srcTag} ${r.cls.toUpperCase()}${r.refdes ? ` · ${r.refdes}` : ""}`,
          liveCompId: r.liveCompId,
        });
      }
      const tr = document.createElement("tr");
      tr.dataset.ukey = r.ukey;
      tr.tabIndex = 0;
      if (state.selectedUKey === r.ukey) tr.classList.add("is-selected");

      if (model.hasBothSources) {
        const srcTd = document.createElement("td");
        const pill = el("span", `src-pill src-${r.src}`, r.src === "gt" ? "LBL" : "ID");
        pill.title = r.src === "gt" ? "Ground-truth label" : "Identified by algorithm";
        srcTd.appendChild(pill);
        tr.appendChild(srcTd);
      }

      const clsTd = document.createElement("td");
      const badge = el("span", "tbl-cls-badge");
      const dot = el("span", "cls-dot");
      dot.style.background = classColor(r.cls);
      badge.appendChild(dot);
      badge.appendChild(document.createTextNode(r.cls || "?"));
      clsTd.appendChild(badge);
      tr.appendChild(clsTd);

      const metaTd = document.createElement("td");
      if (r.refdes) metaTd.appendChild(el("span", "tbl-refdes", r.refdes));
      if (r.value) metaTd.appendChild(el("span", "tbl-val", r.value));
      if (!r.refdes && !r.value) metaTd.appendChild(el("span", "muted", "—"));
      tr.appendChild(metaTd);

      const infoTd = document.createElement("td");
      infoTd.className = "tbl-pins tabular-nums";
      if (r.matchStatus) {
        const mDot = el("span", `match-dot match-${r.matchStatus}`);
        mDot.title = `vs ${r.src === "gt" ? "Identified" : "Labels"}: ${r.matchStatus}`;
        infoTd.appendChild(mDot);
      }
      if (r.conf != null) {
        infoTd.appendChild(document.createTextNode(`${Math.round(r.conf * 100)}%`));
      } else {
        infoTd.appendChild(document.createTextNode(`${r.pins}p`));
      }
      tr.appendChild(infoTd);

      tr.addEventListener("mouseenter", () => setUnifiedHover(r.ukey, lastUnifiedItems.get(r.ukey)?.summary || ""));
      tr.addEventListener("mouseleave", () => { if (state.hoveredUKey === r.ukey) setUnifiedHover(null); });
      tr.addEventListener("click", () => selectUnifiedItem(r.ukey, "table"));
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectUnifiedItem(r.ukey, "table");
        }
      });
      frag.appendChild(tr);
    }
    tbody.appendChild(frag);
  }

  function renderLabelsTable() {
    if (!state.editor.active) {
      renderUnifiedSidebarTable();
      return;
    }
    $("diffFilterBar").hidden = true;
    $("listSourcePills").hidden = true;

    const mode = getEffectiveTableMode();
    const detail = state.currentDetail;
    const items = getCurrentModeItems();
    const imgW = detail?.width || 1000;
    const imgH = detail?.height || 1000;

    const thead = $("labelsTableHead");
    const tbody = $("labelsTableBody");
    thead.textContent = "";
    tbody.textContent = "";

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
      const td = el(
        "td",
        "tbl-empty",
        items.length === 0 ? "No annotations in this layer." : "No annotations match the table filter."
      );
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

  function updateSidebarForMode() {
    if (!state.editor.active) {
      const model = buildUnifiedTableModel();
      const counts = new Map();
      const sourceList = model.kind === "diff" ? (model.diff?.items || []) : (model.rows || []);
      for (const it of sourceList) {
        const k = it.cls || "unknown";
        counts.set(k, (counts.get(k) || 0) + 1);
      }
      const sortedGroups = [...counts.entries()].sort((a, b) => b[1] - a[1]);
      populateSelect(
        $("tableFilterClass"),
        model.kind === "ocr" ? "All categories" : "All classes",
        sortedGroups.map(([k, cnt]) => ({ value: k, label: `${k} (${cnt})` }))
      );
      $("tableFilterClass").value = state.tableClass;
      renderUnifiedSidebarTable();
      return;
    }

    const mode = getEffectiveTableMode();
    const items = getCurrentModeItems();

    const headingMap = {
      yolo: "Edit YOLO-Pose",
      gemini: "Edit Gemini Objects",
      ports: "Edit External Ports",
      ocr: "OCR Text Tokens",
    };
    $("labelsTableHeading").textContent = headingMap[mode] || "Labels";

    const counts = new Map();
    for (const it of items) {
      const k = getItemGroupKey(it, mode);
      counts.set(k, (counts.get(k) || 0) + 1);
    }
    const sortedGroups = [...counts.entries()].sort((a, b) => b[1] - a[1]);

    populateSelect(
      $("tableFilterClass"),
      mode === "ports" ? "All ports" : mode === "ocr" ? "All categories" : "All classes",
      sortedGroups.map(([k, cnt]) => ({ value: k, label: `${k} (${cnt})` }))
    );
    $("tableFilterClass").value = state.tableClass;

    renderClassLegend(sortedGroups, mode);
    renderLabelsTable();
  }

  function renderAll() {
    renderRasterLayers();
    renderSchematicLayer();
    renderSvgOverlay();
    updateSidebarForMode();
  }

  function selectItem(idx, source) {
    const prevIdx = state.selectedIdx;
    state.selectedIdx = idx;

    // Cancel pin-placement mode if selection changed
    if (state.editor.active && state.editor.tool === "place-kp" && prevIdx !== idx) {
      editorHooks.onCancelPlaceKp?.();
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
      editorHooks.onSelectionChanged?.(idx);
    }

    if (idx !== null) {
      $("stageHudHover").textContent = `Selected: ${describeItem(idx)}`;
      if (source === "svg" && row) {
        row.scrollIntoView({ block: "nearest", behavior: "smooth" });
      } else if (source === "table") {
        const detail = state.currentDetail;
        const mode = getEffectiveTableMode();
        const items = getCurrentModeItems();
        const item = items.find((it, i) => (it.index ?? i) === idx);
        if (item && detail) {
          if (mode === "ports") {
            stage.panToImagePoint(Number(item.x || 0), Number(item.y || 0));
          } else {
            const [x0, y0, bw, bh] = getBBoxPx(item, detail.width || 1000, detail.height || 1000);
            stage.panToBBoxIfOutOfView(x0, y0, bw, bh);
          }
        }
      }
    } else {
      $("stageHudHover").textContent = getIdleHudText();
    }
  }

  function renderSidebarMetadata(detail, { onPartClick } = {}) {
    const dl = $("inspectorMetaDl");
    dl.textContent = "";

    const fields = [
      ["Origin", detail.origin === "synthetic" ? "Synthetic Dataset" : "Real Schematic Scan"],
      ["Dataset", detail.dataset_name || detail.dataset || "—"],
      [
        "Brand / Model",
        detail.model_name && detail.model_name !== detail.brand_name
          ? `${detail.brand_name} · ${detail.model_name}`
          : (detail.brand_name || detail.brand || "—"),
      ],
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
      const dd = el(
        "dd",
        k === "Resolution" || k === "Crop Rect" || k === "Source Schematic" ? "mono" : "",
        v
      );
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
          onPartClick?.(pn, detail);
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

  function wireStageEvents() {
    // Click empty canvas to clear selection
    $("stageViewport").addEventListener("click", (e) => {
      if (stage.didDrag || state.editor.suppressClickOnce) return;
      if (state.editor.active && state.editor.tool !== "select") return;
      if (!e.target.closest?.(".ov-item, .ov-resize-handle-group, .ov-pin-handle")) {
        if (state.editor.active && state.selectedIdx !== null) selectItem(null, "svg");
        else if (state.selectedUKey !== null) selectUnifiedItem(null, "svg");
      }
    });

    // Overlay toggles (inside compact Display Options popover)
    const toggleMap = [
      ["toggleBoxes", "boxes"],
      ["toggleKeypoints", "keypoints"],
      ["toggleTextTags", "tags"],
      ["toggleJunctions", "junctions"],
    ];
    for (const [id, key] of toggleMap) {
      $(id)?.addEventListener("click", () => {
        state.overlays[key] = !state.overlays[key];
        $(id).setAttribute("aria-pressed", state.overlays[key] ? "true" : "false");
        renderSvgOverlay();
      });
    }

    $("btnShowAllClasses")?.addEventListener("click", () => {
      state.hiddenClasses.clear();
      updateSidebarForMode();
      renderSvgOverlay();
    });

    // Diff filter chips
    $("diffFilterBar")?.addEventListener("click", (e) => {
      const chip = e.target.closest(".diff-chip");
      if (!chip) return;
      state.diffFilter = chip.dataset.diff || "all";
      for (const b of $("diffFilterBar").querySelectorAll(".diff-chip")) {
        b.classList.toggle("active", b === chip);
      }
      renderSvgOverlay();
      renderUnifiedSidebarTable();
    });

    // Source filter pills (All | GT | Live) when both GT and Live components are shown
    $("listSourcePills")?.addEventListener("click", (e) => {
      const pill = e.target.closest(".mini-pill");
      if (!pill) return;
      state.listSourceFilter = pill.dataset.src || "all";
      for (const b of $("listSourcePills").querySelectorAll(".mini-pill")) {
        b.classList.toggle("active", b === pill);
      }
      renderUnifiedSidebarTable();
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
  }

  return {
    stage,
    setEditorHooks,
    loadStageImageForMode,
    updateSidebarForMode,
    renderSidebarMetadata,
    renderClassLegend,
    renderLabelsTable,
    renderSvgOverlay,
    renderRasterLayers,
    renderSchematicLayer,
    renderAll,
    applySvgStateClass,
    applyTableStateClass,
    describeItem,
    setHoveredItem,
    selectItem,
    wireStageEvents,
  };
}
