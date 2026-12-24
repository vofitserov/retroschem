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
} from "./state.js?v=20261224b";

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
    const margin = 70;
    if (sx < margin || sx > vw - margin || sy < margin || sy > vh - margin) {
      this.tx = Math.round(vw / 2 - ix * this.zoom);
      this.ty = Math.round(vh / 2 - iy * this.zoom);
      this.isFit = false;
      this._applyTransform();
    }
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

export function createStageView({ onZoomChange } = {}) {
  let editorHooks = {
    renderEditHandles: null,
    onSelectionChanged: null,
    onCancelPlaceKp: null,
  };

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
      editorHooks.renderEditHandles?.(svg, imgW, imgH);
    }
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
    const mode = getEffectiveTableMode();
    const items = getCurrentModeItems();

    const headingMap = {
      yolo: "YOLO-Pose Labels",
      gemini: "Gemini Audited Objects",
      ports: "External Ports",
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
            stage.panToImagePoint(x0 + bw / 2, y0 + bh / 2);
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
    applySvgStateClass,
    applyTableStateClass,
    describeItem,
    setHoveredItem,
    selectItem,
    wireStageEvents,
  };
}
