/**
 * Interactive Vintage Schematic Canvas Editor:
 * - Ghost GIF Underlay aligned behind editable vector schematic
 * - LTspice 16-unit grid snapping, Zoom/Pan, Fit-to-View
 * - Tools: Select/Move, Orthogonal Wire (L-bend), Junction Dot, GND/Net Flag,
 *          Component Placement (with R/M preview), Oscilloscope Voltage Probe
 * - Live DC Bias voltage overlays, ERC error indicators, Low-confidence CV borders
 * - Undo/Redo history stack
 */

import {
  GRID_SIZE,
  drawComponent,
  drawNetLabel,
  getWorldBBox,
  getWorldPins,
  mirrorToggle,
  rotateNext,
  snap,
} from "./symbols.js";

function distPointToSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

export class SchematicEditor {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.cb = callbacks;

    this.symbolLib = {};
    this.schematic = {
      title: "Untitled Vintage Circuit",
      sheet_width: 880,
      sheet_height: 680,
      components: [],
      wires: [],
      junctions: [],
      labels: [],
      notes: [],
      image_transform: null,
    };

    // Viewport camera transform (world -> screen: sx = wx * zoom + panX)
    this.zoom = 1.0;
    this.minZoom = 0.1;
    this.maxZoom = 6.0;
    this.panX = 40;
    this.panY = 30;

    // Ghost GIF underlay
    this.ghostImg = null;
    this.ghostOpacity = 0.22;

    // Overlays
    this.lightMode = false;
    this.showDcOverlay = true;
    this.dcVoltages = null;     // { netName: voltage }
    this.netsInfo = [];         // [{ name, pins, points }]
    this.pointToNet = new Map();
    this.ercIssues = [];
    this.highlightPoint = null; // Temporary ping marker from clicking an ERC issue
    this.activeProbes = [];
    this.probeColors = {};

    // Tool & interaction state
    this.tool = "select"; // select | wire | junction | gnd | label | probe | place
    this.placeType = null;
    this.placeRotation = "R0";
    this.wireStart = null;
    this.wireFlipBend = false;

    this.selected = null; // { kind: "comp"|"wire"|"label", id }
    this.hoveredCompId = null;
    this.mouseWorld = { x: 0, y: 0 };
    this.mouseGrid = { x: 0, y: 0 };
    this.dragging = null;
    this.panning = null;
    this.spaceDown = false;

    this.undoStack = [];
    this.redoStack = [];
    this._idSeq = 1000;

    this._bindEvents();
    this.resize();
    this._notifyZoom();
  }

  nextId(prefix) {
    this._idSeq += 1;
    return `${prefix}${this._idSeq}`;
  }

  setLibrary(symbolLib) {
    this.symbolLib = symbolLib || {};
    this.render();
  }

  setSchematic(sch, { pushHistory = false, fit = false } = {}) {
    if (pushHistory) this.pushUndo();
    this.schematic = structuredClone(sch);
    this.selected = null;
    this.wireStart = null;
    if (fit) this.fitToView();
    this.render();
  }

  setGhostImage(dataUrl) {
    if (!dataUrl) {
      this.ghostImg = null;
      this.render();
      return;
    }
    const img = new Image();
    img.onload = () => {
      this.ghostImg = img;
      this.render();
    };
    img.src = dataUrl;
  }

  setGhostOpacity(alpha) {
    this.ghostOpacity = Math.max(0, Math.min(1, alpha));
    this.render();
  }

  setOverlays({ erc, dcVoltages, activeProbes, probeColors }) {
    if (erc !== undefined) {
      this.ercIssues = erc?.issues || [];
      this.netsInfo = erc?.nets || [];
      this.pointToNet.clear();
      for (const n of this.netsInfo) {
        for (const pt of n.points || []) {
          this.pointToNet.set(`${pt[0]},${pt[1]}`, n.name);
        }
      }
    }
    if (dcVoltages !== undefined) this.dcVoltages = dcVoltages;
    if (activeProbes !== undefined) this.activeProbes = activeProbes;
    if (probeColors !== undefined) this.probeColors = probeColors;
    this.render();
  }

  focusPoint(x, y) {
    if (x == null || y == null) return;
    const rect = this.canvas.getBoundingClientRect();
    this.panX = rect.width / 2 - x * this.zoom;
    this.panY = rect.height / 2 - y * this.zoom;
    this.highlightPoint = { x, y, until: performance.now() + 2400 };
    this.render();
    setTimeout(() => this.render(), 2500);
  }

  setTool(tool, placeType = null) {
    this.tool = tool;
    this.placeType = placeType;
    this.placeRotation = "R0";
    this.wireStart = null;
    this.canvas.style.cursor = tool === "select" ? "default" : "crosshair";
    this.cb.onToolChange?.(tool, placeType);
    this.render();
  }

  pushUndo() {
    this.undoStack.push(JSON.stringify(this.schematic));
    if (this.undoStack.length > 50) this.undoStack.shift();
    this.redoStack.length = 0;
  }

  undo() {
    if (!this.undoStack.length) return;
    this.redoStack.push(JSON.stringify(this.schematic));
    this.schematic = JSON.parse(this.undoStack.pop());
    this.selected = null;
    this.cb.onChange?.(this.schematic);
    this.cb.onSelect?.(null);
    this.render();
  }

  redo() {
    if (!this.redoStack.length) return;
    this.undoStack.push(JSON.stringify(this.schematic));
    this.schematic = JSON.parse(this.redoStack.pop());
    this.selected = null;
    this.cb.onChange?.(this.schematic);
    this.cb.onSelect?.(null);
    this.render();
  }

  rotateSelected() {
    if (this.tool === "place" && this.placeType) {
      this.placeRotation = rotateNext(this.placeRotation);
      this.render();
      return;
    }
    if (this.selected?.kind === "comp") {
      const comp = this.schematic.components.find((c) => c.id === this.selected.id);
      if (!comp) return;
      this.pushUndo();
      comp.rotation = rotateNext(comp.rotation);
      this.cb.onChange?.(this.schematic);
      this.cb.onSelect?.(this.selected);
      this.render();
    }
  }

  mirrorSelected() {
    if (this.tool === "place" && this.placeType) {
      this.placeRotation = mirrorToggle(this.placeRotation);
      this.render();
      return;
    }
    if (this.selected?.kind === "comp") {
      const comp = this.schematic.components.find((c) => c.id === this.selected.id);
      if (!comp) return;
      this.pushUndo();
      comp.rotation = mirrorToggle(comp.rotation);
      this.cb.onChange?.(this.schematic);
      this.cb.onSelect?.(this.selected);
      this.render();
    }
  }

  deleteSelected() {
    if (!this.selected) return;
    this.pushUndo();
    const { kind, id } = this.selected;
    if (kind === "comp") {
      this.schematic.components = this.schematic.components.filter((c) => c.id !== id);
    } else if (kind === "wire") {
      this.schematic.wires = this.schematic.wires.filter((w) => w.id !== id);
    } else if (kind === "label") {
      this.schematic.labels = this.schematic.labels.filter((l) => l.id !== id);
    }
    this.selected = null;
    this.cb.onChange?.(this.schematic);
    this.cb.onSelect?.(null);
    this.render();
  }

  _notifyZoom() {
    this.cb.onZoomChange?.(this.getZoomPercent());
  }

  getZoomPercent() {
    return Math.max(1, Math.round(this.zoom * 100));
  }

  setZoom(z, pivotScreenX = null, pivotScreenY = null) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = pivotScreenX != null ? pivotScreenX : rect.width / 2;
    const sy = pivotScreenY != null ? pivotScreenY : rect.height / 2;
    const before = this.screenToWorld(sx, sy);
    this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom, z));
    this.panX = sx - before.x * this.zoom;
    this.panY = sy - before.y * this.zoom;
    this.render();
    this._notifyZoom();
  }

  zoomIn(pivotScreenX = null, pivotScreenY = null) {
    this.setZoom(this.zoom * 1.25, pivotScreenX, pivotScreenY);
  }

  zoomOut(pivotScreenX = null, pivotScreenY = null) {
    this.setZoom(this.zoom / 1.25, pivotScreenX, pivotScreenY);
  }

  resetZoom() {
    this.setZoom(1.0);
  }

  fitToView() {
    const rect = this.canvas.getBoundingClientRect();
    const vw = Math.max(300, rect.width);
    const vh = Math.max(240, rect.height);

    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const c of this.schematic.components) {
      const bb = getWorldBBox(c, this.symbolLib);
      x0 = Math.min(x0, bb.x0); y0 = Math.min(y0, bb.y0);
      x1 = Math.max(x1, bb.x1); y1 = Math.max(y1, bb.y1);
    }
    for (const w of this.schematic.wires) {
      x0 = Math.min(x0, w.x1, w.x2); y0 = Math.min(y0, w.y1, w.y2);
      x1 = Math.max(x1, w.x1, w.x2); y1 = Math.max(y1, w.y1, w.y2);
    }
    if (!isFinite(x0)) {
      x0 = 0; y0 = 0; x1 = this.schematic.sheet_width || 880; y1 = this.schematic.sheet_height || 560;
    }
    const pad = 72;
    const bw = Math.max(200, x1 - x0 + pad * 2);
    const bh = Math.max(200, y1 - y0 + pad * 2);
    this.zoom = Math.max(this.minZoom, Math.min(1.65, Math.min(vw / bw, vh / bh)));
    this.panX = (vw - (x1 - x0) * this.zoom) / 2 - x0 * this.zoom;
    this.panY = (vh - (y1 - y0) * this.zoom) / 2 - y0 * this.zoom;
    this.render();
    this._notifyZoom();
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(240, Math.floor(rect.height));
    this.canvas.width = Math.floor(w * dpr);
    this.canvas.height = Math.floor(h * dpr);
    this.render();
  }

  screenToWorld(sx, sy) {
    return {
      x: (sx - this.panX) / this.zoom,
      y: (sy - this.panY) / this.zoom,
    };
  }

  _hitTest(wx, wy) {
    // 1. Labels
    for (let i = this.schematic.labels.length - 1; i >= 0; i--) {
      const l = this.schematic.labels[i];
      if (Math.hypot(wx - l.x, wy - l.y) <= 18 || (Math.abs(wx - l.x) <= 24 && wy >= l.y - 24 && wy <= l.y + 20)) {
        return { kind: "label", id: l.id, item: l };
      }
    }
    // 2. Components
    for (let i = this.schematic.components.length - 1; i >= 0; i--) {
      const c = this.schematic.components[i];
      const bb = getWorldBBox(c, this.symbolLib);
      if (wx >= bb.x0 - 8 && wx <= bb.x1 + 8 && wy >= bb.y0 - 8 && wy <= bb.y1 + 8) {
        return { kind: "comp", id: c.id, item: c };
      }
    }
    // 3. Wires
    let bestWire = null;
    let bestD = 9 / this.zoom;
    for (const w of this.schematic.wires) {
      const d = distPointToSeg(wx, wy, w.x1, w.y1, w.x2, w.y2);
      if (d < bestD) {
        bestD = d;
        bestWire = w;
      }
    }
    if (bestWire) return { kind: "wire", id: bestWire.id, item: bestWire };
    return null;
  }

  _findNetAt(wx, wy) {
    // Check nearest mapped net point within 18 units or wire belonging to a net
    let bestNet = null;
    let bestD = 20;
    for (const n of this.netsInfo) {
      for (const pt of n.points || []) {
        const d = Math.hypot(wx - pt[0], wy - pt[1]);
        if (d < bestD) {
          bestD = d;
          bestNet = n.name;
        }
      }
    }
    if (bestNet) return bestNet;
    for (const w of this.schematic.wires) {
      if (distPointToSeg(wx, wy, w.x1, w.y1, w.x2, w.y2) <= 10) {
        const n1 = this.pointToNet.get(`${w.x1},${w.y1}`);
        if (n1) return n1;
      }
    }
    return null;
  }

  _buildConnectedPinSet() {
    // Fast visual check: pin is connected if a wire touches it, a label sits on it, or another pin shares it
    const pinCount = new Map();
    for (const c of this.schematic.components) {
      for (const p of getWorldPins(c, this.symbolLib)) {
        const k = `${p.x},${p.y}`;
        pinCount.set(k, (pinCount.get(k) || 0) + 1);
      }
    }
    const labelSet = new Set(this.schematic.labels.map((l) => `${l.x},${l.y}`));
    const connected = new Set();
    for (const c of this.schematic.components) {
      for (const p of getWorldPins(c, this.symbolLib)) {
        const k = `${p.x},${p.y}`;
        if ((pinCount.get(k) || 0) > 1 || labelSet.has(k)) {
          connected.add(k);
          continue;
        }
        for (const w of this.schematic.wires) {
          if (distPointToSeg(p.x, p.y, w.x1, w.y1, w.x2, w.y2) <= 2) {
            connected.add(k);
            break;
          }
        }
      }
    }
    return connected;
  }

  _autoNextRefDes(compType) {
    const sym = this.symbolLib[compType];
    const pref = sym?.prefix || "X";
    const used = new Set(this.schematic.components.map((c) => c.refdes.toUpperCase()));
    let n = 1;
    while (used.has(`${pref}${n}`)) n += 1;
    return `${pref}${n}`;
  }

  _bindEvents() {
    window.addEventListener("resize", () => this.resize());

    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const factor = e.ctrlKey
        ? Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * 0.012)
        : (e.deltaY < 0 ? 1.12 : 0.89);
      this.setZoom(this.zoom * factor, sx, sy);
    }, { passive: false });

    this.canvas.addEventListener("mousedown", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const wpt = this.screenToWorld(sx, sy);
      const gx = snap(wpt.x);
      const gy = snap(wpt.y);

      // Middle mouse or Space+drag -> pan viewport
      if (e.button === 1 || (e.button === 0 && this.spaceDown)) {
        this.panning = { startX: sx, startY: sy, origPanX: this.panX, origPanY: this.panY };
        this.canvas.style.cursor = "grabbing";
        return;
      }

      // Right-click cancels active wire/placement
      if (e.button === 2) {
        if (this.wireStart) {
          this.wireStart = null;
          this.render();
        } else if (this.tool !== "select") {
          this.setTool("select");
        }
        return;
      }

      if (this.tool === "wire") {
        if (!this.wireStart) {
          this.wireStart = { x: gx, y: gy };
        } else {
          const sx0 = this.wireStart.x;
          const sy0 = this.wireStart.y;
          if (sx0 !== gx || sy0 !== gy) {
            this.pushUndo();
            if (sx0 === gx || sy0 === gy) {
              this.schematic.wires.push({ id: this.nextId("w"), x1: sx0, y1: sy0, x2: gx, y2: gy });
            } else {
              // Orthogonal L-bend routing
              const mx = this.wireFlipBend ? sx0 : gx;
              const my = this.wireFlipBend ? gy : sy0;
              this.schematic.wires.push({ id: this.nextId("w"), x1: sx0, y1: sy0, x2: mx, y2: my });
              this.schematic.wires.push({ id: this.nextId("w"), x1: mx, y1: my, x2: gx, y2: gy });
            }
            this.cb.onChange?.(this.schematic);
          }
          // Continue chained wire or finish if clicking a pin/wire
          this.wireStart = null;
        }
        this.render();
        return;
      }

      if (this.tool === "junction") {
        this.pushUndo();
        const existingIdx = this.schematic.junctions.findIndex(
          (j) => Math.hypot(j.x - gx, j.y - gy) <= 10
        );
        if (existingIdx >= 0) {
          this.schematic.junctions.splice(existingIdx, 1);
        } else {
          this.schematic.junctions.push({ x: gx, y: gy });
        }
        this.cb.onChange?.(this.schematic);
        this.render();
        return;
      }

      if (this.tool === "gnd" || this.tool === "label") {
        let name = "0";
        if (this.tool === "label") {
          const input = window.prompt("Net Label Name (e.g. VCC, IN, OUT, +12V, 0 for GND):", "OUT");
          if (!input || !input.trim()) return;
          name = input.trim();
        }
        this.pushUndo();
        const lbl = { id: this.nextId("lbl"), name, x: gx, y: gy };
        this.schematic.labels.push(lbl);
        this.selected = { kind: "label", id: lbl.id };
        this.cb.onChange?.(this.schematic);
        this.cb.onSelect?.(this.selected);
        this.render();
        return;
      }

      if (this.tool === "probe") {
        const net = this._findNetAt(wpt.x, wpt.y);
        if (net && net !== "0") {
          this.cb.onToggleProbe?.(net);
        } else {
          this.cb.onToast?.("Click on any non-ground wire or pin to toggle a voltage probe.");
        }
        return;
      }

      if (this.tool === "place" && this.placeType) {
        const sym = this.symbolLib[this.placeType];
        if (!sym) return;
        this.pushUndo();
        const comp = {
          id: this.nextId("c"),
          refdes: this._autoNextRefDes(this.placeType),
          type: this.placeType,
          value: sym.default_value,
          model: sym.default_model || null,
          x: gx,
          y: gy,
          rotation: this.placeRotation,
          confidence: 1.0,
          params: {},
        };
        this.schematic.components.push(comp);
        this.selected = { kind: "comp", id: comp.id };
        this.cb.onChange?.(this.schematic);
        this.cb.onSelect?.(this.selected);
        this.render();
        return;
      }

      // Select / Move mode
      const hit = this._hitTest(wpt.x, wpt.y);
      if (hit) {
        this.selected = { kind: hit.kind, id: hit.id };
        this.cb.onSelect?.(this.selected);
        if (hit.kind === "comp" || hit.kind === "label") {
          this.dragging = {
            kind: hit.kind,
            id: hit.id,
            offsetX: wpt.x - hit.item.x,
            offsetY: wpt.y - hit.item.y,
            moved: false,
          };
        }
      } else {
        this.selected = null;
        this.cb.onSelect?.(null);
        // Dragging empty canvas pans smoothly!
        this.panning = { startX: sx, startY: sy, origPanX: this.panX, origPanY: this.panY };
        this.canvas.style.cursor = "grabbing";
      }
      this.render();
    });

    this.canvas.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      if (this.panning) {
        this.panX = this.panning.origPanX + (sx - this.panning.startX);
        this.panY = this.panning.origPanY + (sy - this.panning.startY);
        this.render();
        return;
      }

      const wpt = this.screenToWorld(sx, sy);
      this.mouseWorld = wpt;
      this.mouseGrid = { x: snap(wpt.x), y: snap(wpt.y) };

      if (this.dragging) {
        const nx = snap(wpt.x - this.dragging.offsetX);
        const ny = snap(wpt.y - this.dragging.offsetY);
        const list = this.dragging.kind === "comp" ? this.schematic.components : this.schematic.labels;
        const item = list.find((it) => it.id === this.dragging.id);
        if (item && (item.x !== nx || item.y !== ny)) {
          if (!this.dragging.moved) {
            this.pushUndo();
            this.dragging.moved = true;
          }
          item.x = nx;
          item.y = ny;
          this.render();
        }
        return;
      }

      const hit = this._hitTest(wpt.x, wpt.y);
      this.hoveredCompId = hit?.kind === "comp" ? hit.id : null;
      const hoverNet = this._findNetAt(wpt.x, wpt.y);
      this.cb.onHover?.(this.mouseGrid.x, this.mouseGrid.y, hoverNet);
      this.render();
    });

    window.addEventListener("mouseup", () => {
      if (this.panning) {
        this.panning = null;
        this.canvas.style.cursor = this.tool === "select" ? "default" : "crosshair";
      }
      if (this.dragging) {
        const moved = this.dragging.moved;
        this.dragging = null;
        if (moved) {
          this.cb.onChange?.(this.schematic);
        }
      }
    });

    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    window.addEventListener("keydown", (e) => {
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable) return;
      if (this.canvas.offsetParent === null || document.querySelector("dialog[open]")) return;

      if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "+" || e.key === "=") {
          e.preventDefault();
          this.zoomIn();
          return;
        } else if (e.key === "-" || e.key === "_") {
          e.preventDefault();
          this.zoomOut();
          return;
        } else if (e.key === "0") {
          e.preventDefault();
          this.resetZoom();
          return;
        }
      }

      if (e.code === "Space") {
        if (this.tool === "wire" && this.wireStart) {
          e.preventDefault();
          this.wireFlipBend = !this.wireFlipBend;
          this.render();
        } else {
          this.spaceDown = true;
        }
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) this.redo();
        else this.undo();
        return;
      }
      const k = e.key.toLowerCase();
      if (k === "escape") {
        this.wireStart = null;
        this.setTool("select");
      } else if (k === "v") {
        this.setTool("select");
      } else if (k === "w") {
        this.setTool("wire");
      } else if (k === "j") {
        this.setTool("junction");
      } else if (k === "g") {
        this.setTool("gnd");
      } else if (k === "l") {
        this.setTool("label");
      } else if (k === "p") {
        this.setTool("probe");
      } else if (k === "r") {
        this.rotateSelected();
      } else if (k === "m") {
        this.mirrorSelected();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        this.deleteSelected();
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") this.spaceDown = false;
    });
  }

  render() {
    const ctx = this.ctx;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const vw = this.canvas.width / dpr;
    const vh = this.canvas.height / dpr;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = this.lightMode ? "#faf8f2" : "#0a0f15";
    ctx.fillRect(0, 0, vw, vh);

    // Subtle LTspice dot grid
    const step = GRID_SIZE * this.zoom;
    if (step >= 7) {
      ctx.fillStyle = this.lightMode ? "rgba(30, 41, 59, 0.16)" : "rgba(148, 163, 184, 0.16)";
      const ox = ((this.panX % step) + step) % step;
      const oy = ((this.panY % step) + step) % step;
      for (let x = ox; x < vw; x += step) {
        for (let y = oy; y < vh; y += step) {
          ctx.fillRect(x - 0.7, y - 0.7, 1.4, 1.4);
        }
      }
    }

    ctx.save();
    ctx.translate(this.panX, this.panY);
    ctx.scale(this.zoom, this.zoom);

    // 1. Ghost Vintage GIF Underlay (aligned behind schematic for human-in-the-loop verification!)
    if (this.ghostImg && this.ghostOpacity > 0.01) {
      const tf = this.schematic.image_transform || {
        scale: 1.0,
        offset_x: 0,
        offset_y: 0,
        img_width: this.ghostImg.naturalWidth,
        img_height: this.ghostImg.naturalHeight,
      };
      ctx.save();
      ctx.globalAlpha = this.ghostOpacity;
      if (!this.lightMode) {
        ctx.filter = "invert(0.88) hue-rotate(180deg) contrast(1.15)";
      }
      ctx.drawImage(
        this.ghostImg,
        tf.offset_x || 0,
        tf.offset_y || 0,
        (tf.img_width || this.ghostImg.naturalWidth) * (tf.scale || 1.0),
        (tf.img_height || this.ghostImg.naturalHeight) * (tf.scale || 1.0)
      );
      ctx.restore();
    }

    // 2. Wires
    const wireBaseColor = this.lightMode ? "#0b6b45" : "#2dd4bf";
    for (const w of this.schematic.wires) {
      const isSel = this.selected?.kind === "wire" && this.selected.id === w.id;
      const net = this.pointToNet.get(`${w.x1},${w.y1}`);
      const probeCol = net && this.activeProbes.includes(net) ? this.probeColors[net] : null;
      ctx.save();
      ctx.strokeStyle = isSel ? "#fbbf24" : probeCol || wireBaseColor;
      ctx.lineWidth = isSel ? 3.2 : probeCol ? 2.8 : 2.1;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(w.x1, w.y1);
      ctx.lineTo(w.x2, w.y2);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Explicit Junction Dots (+ automatic T-junction dots for visual clarity)
    ctx.save();
    ctx.fillStyle = wireBaseColor;
    for (const j of this.schematic.junctions) {
      ctx.beginPath();
      ctx.arc(j.x, j.y, 4.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // 4. Components
    const connectedPins = this._buildConnectedPinSet();
    for (const comp of this.schematic.components) {
      drawComponent(ctx, comp, this.symbolLib, {
        selected: this.selected?.kind === "comp" && this.selected.id === comp.id,
        hovered: this.hoveredCompId === comp.id,
        lightMode: this.lightMode,
        lowConf: (comp.confidence ?? 1.0) < 0.72,
        connectedPinSet: connectedPins,
      });
    }

    // 5. Net & Ground Labels
    for (const lbl of this.schematic.labels) {
      drawNetLabel(ctx, lbl, {
        selected: this.selected?.kind === "label" && this.selected.id === lbl.id,
        lightMode: this.lightMode,
      });
    }

    // 6. ERC Issue Badges on Canvas
    for (const iss of this.ercIssues) {
      if (iss.x == null || iss.y == null || iss.severity === "info") continue;
      ctx.save();
      ctx.strokeStyle = iss.severity === "error" ? "#f87171" : "#f5a623";
      ctx.fillStyle = iss.severity === "error" ? "rgba(248,113,113,0.18)" : "rgba(245,166,35,0.18)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(iss.x, iss.y, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 7. Live DC Bias Node Voltage Overlays & Oscilloscope Probe Badges
    if (this.netsInfo.length) {
      for (const n of this.netsInfo) {
        if (n.name === "0" || !n.points?.length) continue;
        // Anchor badge at a label point if present, otherwise first wire/pin point
        const lblPt = this.schematic.labels.find((l) => l.name === n.name);
        const ax = lblPt ? lblPt.x : n.points[0][0];
        const ay = lblPt ? lblPt.y - 26 : n.points[0][1] - 12;

        const isProbed = this.activeProbes.includes(n.name);
        const vdc = this.dcVoltages ? this.dcVoltages[n.name] : undefined;

        if (isProbed) {
          const col = this.probeColors[n.name] || "#f5a623";
          ctx.save();
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(ax, ay + 12, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '700 10px "SFMono-Regular", Menlo, monospace';
          const tag = vdc !== undefined && this.showDcOverlay ? `${n.name} ${vdc.toFixed(2)}V` : `PROBE ${n.name}`;
          const tw = ctx.measureText(tag).width;
          ctx.fillStyle = "#0b0f14";
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.roundRect(ax - tw / 2 - 5, ay - 13, tw + 10, 15, 4);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = col;
          ctx.textAlign = "center";
          ctx.fillText(tag, ax, ay - 2);
          ctx.restore();
        } else if (this.showDcOverlay && vdc !== undefined && Math.abs(vdc) > 1e-3) {
          ctx.save();
          ctx.font = '600 10px "SFMono-Regular", Menlo, monospace';
          const tag = `${vdc >= 0 ? "+" : ""}${vdc.toFixed(2)}V`;
          const tw = ctx.measureText(tag).width;
          ctx.fillStyle = this.lightMode ? "rgba(255,255,255,0.88)" : "rgba(13, 22, 32, 0.86)";
          ctx.strokeStyle = "rgba(52, 211, 153, 0.5)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(ax - tw / 2 - 4, ay - 8, tw + 8, 14, 3);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = this.lightMode ? "#047857" : "#34d399";
          ctx.textAlign = "center";
          ctx.fillText(tag, ax, ay + 2);
          ctx.restore();
        }
      }
    }

    // 8. Temporary ERC Focus Ring
    if (this.highlightPoint && performance.now() < this.highlightPoint.until) {
      ctx.save();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.arc(this.highlightPoint.x, this.highlightPoint.y, 24, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // 9. Ghost Wire Rubber-band Preview
    if (this.tool === "wire" && this.wireStart) {
      const { x: x1, y: y1 } = this.wireStart;
      const { x: x2, y: y2 } = this.mouseGrid;
      ctx.save();
      ctx.strokeStyle = "#f5a623";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      if (x1 === x2 || y1 === y2) {
        ctx.lineTo(x2, y2);
      } else {
        const mx = this.wireFlipBend ? x1 : x2;
        const my = this.wireFlipBend ? y2 : y1;
        ctx.lineTo(mx, my);
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 10. Ghost Component Placement Preview
    if (this.tool === "place" && this.placeType && this.symbolLib[this.placeType]) {
      ctx.save();
      ctx.globalAlpha = 0.65;
      const sym = this.symbolLib[this.placeType];
      drawComponent(
        ctx,
        {
          id: "ghost",
          refdes: sym.prefix + "?",
          type: this.placeType,
          value: sym.default_value,
          model: sym.default_model,
          x: this.mouseGrid.x,
          y: this.mouseGrid.y,
          rotation: this.placeRotation,
        },
        this.symbolLib,
        { lightMode: this.lightMode }
      );
      ctx.restore();
    }

    ctx.restore();
  }
}
