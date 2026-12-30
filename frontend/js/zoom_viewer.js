/**
 * Reusable zero-dependency Zoom & Pan controllers for RetroSchem:
 * - ImageZoomViewer: GPU-accelerated CSS transform pan/zoom (0.15x..12.0x) for raster CV/vision images.
 * - CropZoomController: Zoomable & pannable DPR-aware canvas crop selector for huge full-sheet schematics.
 */

export class ImageZoomViewer {
  /**
   * @param {HTMLElement} containerEl Viewport container (clips overflow, captures pointer & wheel events)
   * @param {HTMLImageElement} imgEl  Target raster image element inside containerEl
   * @param {object} [callbacks]
   * @param {(percent: number) => void} [callbacks.onZoomChange]
   * @param {number} [callbacks.minZoom=0.15]
   * @param {number} [callbacks.maxZoom=12.0]
   * @param {number} [callbacks.zoomStep=1.25]
   * @param {number} [callbacks.dblClickZoom=2.5]
   * @param {number} [callbacks.padding=10]
   */
  constructor(containerEl, imgEl, callbacks = {}) {
    this.container = containerEl;
    this.img = imgEl;
    this.cb = callbacks || {};

    this.minZoom = this.cb.minZoom ?? 0.15;
    this.maxZoom = this.cb.maxZoom ?? 12.0;
    this.zoomStep = this.cb.zoomStep ?? 1.25;
    this.dblClickZoom = this.cb.dblClickZoom ?? 2.5;
    this.padding = this.cb.padding ?? 10;

    this.zoom = 1.0;
    this.tx = 0;
    this.ty = 0;
    this._fitZoom = 1.0;
    this._isFit = true;
    this._needsFit = true;
    this._panning = null;
    this._destroyed = false;
    this._lastNotifiedPct = null;

    // Ensure clean GPU-accelerated transform positioning regardless of outer CSS
    this.container.classList.add("izv-container");
    this.img.classList.add("izv-img");
    this.img.draggable = false;
    this.img.style.transformOrigin = "0 0";
    this.img.style.position = "absolute";
    this.img.style.left = "0";
    this.img.style.top = "0";
    this.img.style.maxWidth = "none";
    this.img.style.maxHeight = "none";
    this.img.style.willChange = "transform";

    this._onWheel = this._handleWheel.bind(this);
    this._onPointerDown = this._handlePointerDown.bind(this);
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerUp = this._handlePointerUp.bind(this);
    this._onDblClick = this._handleDblClick.bind(this);
    this._onImgLoad = this._handleImgLoad.bind(this);
    this._onDragStart = (e) => e.preventDefault();

    this.container.addEventListener("wheel", this._onWheel, { passive: false });
    this.container.addEventListener("pointerdown", this._onPointerDown);
    this.container.addEventListener("pointermove", this._onPointerMove);
    this.container.addEventListener("pointerup", this._onPointerUp);
    this.container.addEventListener("pointercancel", this._onPointerUp);
    this.container.addEventListener("dblclick", this._onDblClick);
    this.img.addEventListener("load", this._onImgLoad);
    this.img.addEventListener("dragstart", this._onDragStart);

    this._resizeObserver = null;
    if (typeof ResizeObserver !== "undefined") {
      this._resizeObserver = new ResizeObserver(() => {
        if (this._destroyed) return;
        const cw = this.container.clientWidth;
        const ch = this.container.clientHeight;
        if (cw > 0 && ch > 0 && this.img.naturalWidth > 0) {
          if (this._needsFit || this._isFit) {
            this.fit();
          }
        }
      });
      this._resizeObserver.observe(this.container);
    }

    if (this.img.complete && this.img.naturalWidth > 0) {
      this._syncNaturalSize();
      this.cb.onImageLoad?.(this.img.naturalWidth, this.img.naturalHeight);
      requestAnimationFrame(() => {
        if (!this._destroyed) this.fit();
      });
    }
  }

  _isInteractiveTarget(target) {
    if (!target || typeof target.closest !== "function") return false;
    return Boolean(
      target.closest("button, a, input, select, textarea, .izv-ignore, .zoom-toolbar, .layer-legend")
    );
  }

  _syncNaturalSize() {
    const nw = this.img.naturalWidth;
    const nh = this.img.naturalHeight;
    if (nw > 0 && nh > 0) {
      this.img.style.width = `${nw}px`;
      this.img.style.height = `${nh}px`;
    }
  }

  _minAllowedZoom() {
    // Allow fitting full native-resolution scans (e.g. 9527x6806) inside compact dock previews while preserving 0.15x floor otherwise
    return Math.min(this.minZoom, Math.max(0.005, this._fitZoom * 0.85));
  }

  _applyTransform() {
    this.img.style.transform = `translate(${this.tx}px, ${this.ty}px) scale(${this.zoom})`;
  }

  _notifyZoom(force = false) {
    const pct = this.getZoomPercent();
    if (force || pct !== this._lastNotifiedPct) {
      this._lastNotifiedPct = pct;
      this.cb.onZoomChange?.(pct);
    }
  }

  _handleImgLoad() {
    if (this._destroyed) return;
    this._syncNaturalSize();
    this._needsFit = true;
    this.cb.onImageLoad?.(this.img.naturalWidth, this.img.naturalHeight);
    this.fit();
  }

  _handleWheel(e) {
    if (!this.img.naturalWidth || this._isInteractiveTarget(e.target)) return;
    e.preventDefault();
    let factor;
    if (e.ctrlKey) {
      // Trackpad pinch gesture
      const clamped = Math.max(-60, Math.min(60, e.deltaY));
      factor = Math.exp(-clamped * 0.012);
    } else {
      const delta = e.deltaMode === 1 ? e.deltaY * 18 : e.deltaY;
      const clamped = Math.max(-120, Math.min(120, delta));
      factor = Math.exp(-clamped * 0.0024);
    }
    this.setZoom(this.zoom * factor, e.clientX, e.clientY);
  }

  _handlePointerDown(e) {
    if (e.button !== 0 && e.button !== 1) return;
    if (!this.img.naturalWidth || this._isInteractiveTarget(e.target)) return;
    e.preventDefault();
    this._panning = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origTx: this.tx,
      origTy: this.ty,
    };
    this.container.classList.add("is-panning");
    try {
      this.container.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without active pointerId
    }
  }

  _handlePointerMove(e) {
    if (!this._panning) return;
    const dx = e.clientX - this._panning.startX;
    const dy = e.clientY - this._panning.startY;
    this.tx = this._panning.origTx + dx;
    this.ty = this._panning.origTy + dy;
    this._isFit = false;
    this._applyTransform();
  }

  _handlePointerUp(e) {
    if (!this._panning) return;
    try {
      this.container.releasePointerCapture(this._panning.pointerId);
    } catch {
      // Ignore if pointer was not captured
    }
    this._panning = null;
    this.container.classList.remove("is-panning");
  }

  _handleDblClick(e) {
    if (!this.img.naturalWidth || this._isInteractiveTarget(e.target)) return;
    e.preventDefault();
    const nearFit = this._isFit || this.zoom <= this._fitZoom * 1.15;
    if (nearFit) {
      const targetZoom = Math.min(this.maxZoom, Math.max(this.dblClickZoom, this._fitZoom * 2.5));
      this.setZoom(targetZoom, e.clientX, e.clientY);
    } else {
      this.fit();
    }
  }

  fit() {
    const cw = this.container.clientWidth;
    const ch = this.container.clientHeight;
    const nw = this.img.naturalWidth;
    const nh = this.img.naturalHeight;
    if (!cw || !ch || !nw || !nh) {
      this._needsFit = true;
      return;
    }
    this._syncNaturalSize();
    const availW = Math.max(24, cw - this.padding * 2);
    const availH = Math.max(24, ch - this.padding * 2);
    const rawFit = Math.min(availW / nw, availH / nh);
    this._fitZoom = Math.min(this.maxZoom, Math.max(0.005, rawFit));
    this.zoom = this._fitZoom;
    this.tx = (cw - nw * this.zoom) / 2;
    this.ty = (ch - nh * this.zoom) / 2;
    this._isFit = true;
    this._needsFit = false;
    this._applyTransform();
    this._notifyZoom(true);
  }

  setZoom(z, pivotClientX = null, pivotClientY = null) {
    const cw = this.container.clientWidth;
    const ch = this.container.clientHeight;
    if (!cw || !ch || !this.img.naturalWidth) return;

    const rect = this.container.getBoundingClientRect();
    const px = pivotClientX != null ? pivotClientX - rect.left : cw / 2;
    const py = pivotClientY != null ? pivotClientY - rect.top : ch / 2;

    const ix = (px - this.tx) / this.zoom;
    const iy = (py - this.ty) / this.zoom;

    const nextZoom = Math.max(this._minAllowedZoom(), Math.min(this.maxZoom, z));
    this.tx = px - ix * nextZoom;
    this.ty = py - iy * nextZoom;
    this.zoom = nextZoom;
    this._isFit = false;
    this._applyTransform();
    this._notifyZoom();
  }

  zoomIn(pivotClientX = null, pivotClientY = null) {
    this.setZoom(this.zoom * this.zoomStep, pivotClientX, pivotClientY);
  }

  zoomOut(pivotClientX = null, pivotClientY = null) {
    this.setZoom(this.zoom / this.zoomStep, pivotClientX, pivotClientY);
  }

  reset100() {
    this.setZoom(1.0);
  }

  getZoom() {
    return this.zoom;
  }

  getZoomPercent() {
    return Math.max(1, Math.round(this.zoom * 100));
  }

  getNaturalSize() {
    return {
      width: this.img.naturalWidth || 0,
      height: this.img.naturalHeight || 0,
    };
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.container.removeEventListener("wheel", this._onWheel);
    this.container.removeEventListener("pointerdown", this._onPointerDown);
    this.container.removeEventListener("pointermove", this._onPointerMove);
    this.container.removeEventListener("pointerup", this._onPointerUp);
    this.container.removeEventListener("pointercancel", this._onPointerUp);
    this.container.removeEventListener("dblclick", this._onDblClick);
    this.img.removeEventListener("load", this._onImgLoad);
    this.img.removeEventListener("dragstart", this._onDragStart);
    this.container.classList.remove("izv-container", "is-panning");
    this.img.classList.remove("izv-img");
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
  }
}

/**
 * Zoomable & pannable Subcircuit Crop Canvas Controller.
 * Supports wheel/pinch zoom centered on cursor, - / 100% / + / Fit controls,
 * Pan Mode toggle, Space + left-drag / middle-mouse panning, and normalized crop selection.
 */
export class CropZoomController {
  /**
   * @param {HTMLCanvasElement} canvasEl
   * @param {object} [options]
   * @param {(rect: {x:number,y:number,w:number,h:number}|null, img: HTMLImageElement|null) => void} [options.onSelectionChange]
   * @param {(percent: number) => void} [options.onZoomChange]
   * @param {(panMode: boolean) => void} [options.onModeChange]
   * @param {string} [options.strokeColor="#2dd4bf"]
   * @param {number} [options.minPixelSpan=24]
   */
  constructor(canvasEl, options = {}) {
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.opts = options || {};
    this.strokeColor = this.opts.strokeColor || "#2dd4bf";
    this.minPixelSpan = this.opts.minPixelSpan ?? 24;

    this.img = null;
    this.zoom = 1.0;
    this.tx = 0;
    this.ty = 0;
    this._fitZoom = 1.0;
    this._isFit = true;
    this.minZoom = 0.05;
    this.maxZoom = 12.0;

    this.panMode = false;
    this.spaceDown = false;
    this.cropRect = null; // Normalized { x, y, w, h } in [0..1]
    this._panning = null;
    this._drawing = null;
    this._destroyed = false;

    this._onWheel = this._handleWheel.bind(this);
    this._onPointerDown = this._handlePointerDown.bind(this);
    this._onPointerMove = this._handlePointerMove.bind(this);
    this._onPointerUp = this._handlePointerUp.bind(this);
    this._onKeyDown = this._handleKeyDown.bind(this);
    this._onKeyUp = this._handleKeyUp.bind(this);

    this.canvas.addEventListener("wheel", this._onWheel, { passive: false });
    this.canvas.addEventListener("pointerdown", this._onPointerDown);
    this.canvas.addEventListener("pointermove", this._onPointerMove);
    this.canvas.addEventListener("pointerup", this._onPointerUp);
    this.canvas.addEventListener("pointercancel", this._onPointerUp);
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    window.addEventListener("keydown", this._onKeyDown);
    window.addEventListener("keyup", this._onKeyUp);

    this._resizeObserver = null;
    if (typeof ResizeObserver !== "undefined" && this.canvas.parentElement) {
      this._resizeObserver = new ResizeObserver(() => {
        if (this._destroyed) return;
        this.resize();
      });
      this._resizeObserver.observe(this.canvas.parentElement);
    }

    this._updateCursor();
  }

  _isVisible() {
    return this.canvas.offsetParent !== null && this.canvas.clientWidth > 0 && this.canvas.clientHeight > 0;
  }

  _updateCursor() {
    if (this._panning) {
      this.canvas.style.cursor = "grabbing";
    } else if (this.panMode || this.spaceDown) {
      this.canvas.style.cursor = "grab";
    } else {
      this.canvas.style.cursor = "crosshair";
    }
  }

  setImage(img) {
    this.img = img;
    this.cropRect = null;
    this._drawing = null;
    this._panning = null;
    this.panMode = false;
    this.opts.onModeChange?.(false);
    this._updateCursor();
    this.resize(true);
    this.opts.onSelectionChange?.(null, this.img);
  }

  /**
   * Swap backing image (e.g. toggling between scan and layer overlay) while
   * keeping the current zoom, pan offset, and drawn selection rectangle intact.
   */
  swapImagePreservingView(img) {
    if (!img) return;
    if (!this.img) {
      this.setImage(img);
      return;
    }
    this.img = img;
    this.render();
  }

  /**
   * Pre-populate a selection rectangle from native image pixel coordinates and
   * optionally zoom/pan to frame it cleanly with surrounding context.
   */
  setSelectionPx(x, y, w, h, { frame = false } = {}) {
    if (!this.img) return;
    const nw = Math.max(1, this.img.naturalWidth || this.img.width || 1);
    const nh = Math.max(1, this.img.naturalHeight || this.img.height || 1);
    const cx0 = Math.max(0, Math.min(nw - 1, Number(x) || 0));
    const cy0 = Math.max(0, Math.min(nh - 1, Number(y) || 0));
    const cwPx = Math.max(2, Math.min(nw - cx0, Number(w) || 2));
    const chPx = Math.max(2, Math.min(nh - cy0, Number(h) || 2));
    const norm = {
      x: cx0 / nw,
      y: cy0 / nh,
      w: cwPx / nw,
      h: chPx / nh,
      valid: cwPx >= this.minPixelSpan && chPx >= this.minPixelSpan,
    };
    this.cropRect = norm;
    if (frame) {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const vw = this.canvas.width / dpr;
      const vh = this.canvas.height / dpr;
      if (vw > 0 && vh > 0) {
        const padFactor = 3.2;
        const targetZ = Math.min(
          4.0,
          Math.max(this._fitZoom, Math.min(vw / (cwPx * padFactor), vh / (chPx * padFactor)))
        );
        const cx = cx0 + cwPx * 0.5;
        const cy = cy0 + chPx * 0.5;
        this.zoom = Math.max(this.minZoom, Math.min(this.maxZoom, targetZ));
        this.tx = vw / 2 - cx * this.zoom;
        this.ty = vh / 2 - cy * this.zoom;
        this._isFit = false;
        this.opts.onZoomChange?.(this.getZoomPercent());
      }
    }
    this.opts.onSelectionChange?.(
      norm.valid ? { x: norm.x, y: norm.y, w: norm.w, h: norm.h } : null,
      this.img,
      norm
    );
    this.render();
  }

  setPanMode(enabled) {
    this.panMode = Boolean(enabled);
    this._updateCursor();
    this.opts.onModeChange?.(this.panMode);
  }

  togglePanMode() {
    this.setPanMode(!this.panMode);
  }

  clearSelection() {
    this.cropRect = null;
    this.opts.onSelectionChange?.(null, this.img);
    this.render();
  }

  getSelection() {
    if (!this.cropRect || !this.cropRect.valid) return null;
    const { x, y, w, h } = this.cropRect;
    return { x, y, w, h };
  }

  getZoom() {
    return this.zoom;
  }

  getZoomPercent() {
    return Math.max(1, Math.round(this.zoom * 100));
  }

  getNaturalSize() {
    return {
      width: this.img.naturalWidth || 0,
      height: this.img.naturalHeight || 0,
    };
  }

  resize(forceFit = false) {
    const wrap = this.canvas.parentElement;
    if (!wrap) return;
    const w = Math.floor(wrap.clientWidth);
    const h = Math.floor(wrap.clientHeight);
    if (w <= 0 || h <= 0) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.floor(w * dpr);
    const targetH = Math.floor(h * dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    if (this.img && (forceFit || this._isFit)) {
      this.fit();
    } else {
      this.render();
    }
  }

  fit() {
    if (!this.img) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = this.canvas.width / dpr;
    const ch = this.canvas.height / dpr;
    const nw = this.img.naturalWidth || this.img.width;
    const nh = this.img.naturalHeight || this.img.height;
    if (!cw || !ch || !nw || !nh) return;

    const pad = 12;
    const rawFit = Math.min((cw - pad * 2) / nw, (ch - pad * 2) / nh);
    this._fitZoom = Math.min(this.maxZoom, Math.max(0.005, rawFit));
    this.zoom = this._fitZoom;
    this.tx = (cw - nw * this.zoom) / 2;
    this.ty = (ch - nh * this.zoom) / 2;
    this._isFit = true;
    this.opts.onZoomChange?.(this.getZoomPercent());
    this.render();
  }

  setZoom(z, pivotClientX = null, pivotClientY = null) {
    if (!this.img) return;
    const rect = this.canvas.getBoundingClientRect();
    const cw = rect.width;
    const ch = rect.height;
    if (!cw || !ch) return;

    const px = pivotClientX != null ? pivotClientX - rect.left : cw / 2;
    const py = pivotClientY != null ? pivotClientY - rect.top : ch / 2;

    const ix = (px - this.tx) / this.zoom;
    const iy = (py - this.ty) / this.zoom;

    const minAllowed = Math.min(this.minZoom, Math.max(0.005, this._fitZoom * 0.8));
    const nextZoom = Math.max(minAllowed, Math.min(this.maxZoom, z));
    this.tx = px - ix * nextZoom;
    this.ty = py - iy * nextZoom;
    this.zoom = nextZoom;
    this._isFit = false;
    this.opts.onZoomChange?.(this.getZoomPercent());
    this.render();
  }

  zoomIn(pivotClientX = null, pivotClientY = null) {
    this.setZoom(this.zoom * 1.25, pivotClientX, pivotClientY);
  }

  zoomOut(pivotClientX = null, pivotClientY = null) {
    this.setZoom(this.zoom / 1.25, pivotClientX, pivotClientY);
  }

  reset100() {
    this.setZoom(1.0);
  }

  _clientToNormImage(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const nw = this.img.naturalWidth || this.img.width;
    const nh = this.img.naturalHeight || this.img.height;
    const ix = (sx - this.tx) / this.zoom;
    const iy = (sy - this.ty) / this.zoom;
    return {
      x: Math.max(0, Math.min(1, ix / Math.max(1, nw))),
      y: Math.max(0, Math.min(1, iy / Math.max(1, nh))),
    };
  }

  _handleWheel(e) {
    if (!this.img) return;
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
  }

  _handlePointerDown(e) {
    if (!this.img) return;
    if (e.button !== 0 && e.button !== 1) return;
    e.preventDefault();
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events
    }

    const shouldPan = e.button === 1 || this.panMode || this.spaceDown;
    if (shouldPan) {
      this._panning = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        origTx: this.tx,
        origTy: this.ty,
      };
      this._updateCursor();
      return;
    }

    const pt = this._clientToNormImage(e.clientX, e.clientY);
    this._drawing = { pointerId: e.pointerId, startX: pt.x, startY: pt.y };
    this.cropRect = null;
    this.opts.onSelectionChange?.(null, this.img);
    this.render();
  }

  _handlePointerMove(e) {
    if (!this.img) return;
    if (this._panning) {
      this.tx = this._panning.origTx + (e.clientX - this._panning.startX);
      this.ty = this._panning.origTy + (e.clientY - this._panning.startY);
      this._isFit = false;
      this.render();
      return;
    }

    if (this._drawing) {
      const cur = this._clientToNormImage(e.clientX, e.clientY);
      const x = Math.min(this._drawing.startX, cur.x);
      const y = Math.min(this._drawing.startY, cur.y);
      const w = Math.abs(cur.x - this._drawing.startX);
      const h = Math.abs(cur.y - this._drawing.startY);
      const nw = this.img.naturalWidth || this.img.width;
      const nh = this.img.naturalHeight || this.img.height;
      const valid = w * nw >= this.minPixelSpan && h * nh >= this.minPixelSpan;
      this.cropRect = w > 0.002 && h > 0.002 ? { x, y, w, h, valid } : null;
      this.opts.onSelectionChange?.(this.cropRect && valid ? { x, y, w, h } : null, this.img, this.cropRect);
      this.render();
    }
  }

  _handlePointerUp(e) {
    if (this._panning) {
      try {
        this.canvas.releasePointerCapture(this._panning.pointerId);
      } catch {
        // Ignore
      }
      this._panning = null;
      this._updateCursor();
    }
    if (this._drawing) {
      try {
        this.canvas.releasePointerCapture(this._drawing.pointerId);
      } catch {
        // Ignore
      }
      this._drawing = null;
      if (this.cropRect && !this.cropRect.valid) {
        this.cropRect = null;
        this.opts.onSelectionChange?.(null, this.img);
        this.render();
      }
    }
  }

  _handleKeyDown(e) {
    if (!this._isVisible()) return;
    const tag = (e.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;

    if (e.code === "Space") {
      e.preventDefault();
      if (!this.spaceDown) {
        this.spaceDown = true;
        this._updateCursor();
      }
      return;
    }

    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        this.zoomIn();
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        this.zoomOut();
      } else if (e.key === "0") {
        e.preventDefault();
        this.reset100();
      }
    }
  }

  _handleKeyUp(e) {
    if (e.code === "Space" && this.spaceDown) {
      this.spaceDown = false;
      this._updateCursor();
    }
  }

  render() {
    const ctx = this.ctx;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = this.canvas.width / dpr;
    const ch = this.canvas.height / dpr;
    if (!cw || !ch) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#070b10";
    ctx.fillRect(0, 0, cw, ch);

    if (!this.img) return;
    const nw = this.img.naturalWidth || this.img.width;
    const nh = this.img.naturalHeight || this.img.height;
    const dw = nw * this.zoom;
    const dh = nh * this.zoom;

    // Viewport-clipped 9-arg drawImage keeps 9527x6806 full-scale cropping buttery smooth at any zoom
    const dx0 = Math.max(this.tx, 0);
    const dy0 = Math.max(this.ty, 0);
    const dx1 = Math.min(this.tx + dw, cw);
    const dy1 = Math.min(this.ty + dh, ch);
    if (dx1 > dx0 && dy1 > dy0 && dw > 0 && dh > 0) {
      const sx = Math.max(0, ((dx0 - this.tx) / dw) * nw);
      const sy = Math.max(0, ((dy0 - this.ty) / dh) * nh);
      const sw = Math.min(nw - sx, ((dx1 - dx0) / dw) * nw);
      const sh = Math.min(nh - sy, ((dy1 - dy0) / dh) * nh);
      if (sw > 0 && sh > 0) {
        ctx.imageSmoothingEnabled = true;
        if ("imageSmoothingQuality" in ctx) ctx.imageSmoothingQuality = "high";
        ctx.drawImage(this.img, sx, sy, sw, sh, dx0, dy0, dx1 - dx0, dy1 - dy0);
      }
    }

    // Subtle image frame border
    ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
    ctx.lineWidth = 1;
    ctx.strokeRect(this.tx, this.ty, dw, dh);

    if (this.cropRect) {
      const rx = this.tx + this.cropRect.x * dw;
      const ry = this.ty + this.cropRect.y * dh;
      const rw = this.cropRect.w * dw;
      const rh = this.cropRect.h * dh;

      // Dim outside region using 4 non-overlapping rects over the image footprint
      ctx.fillStyle = "rgba(6, 10, 16, 0.52)";
      const imgRight = this.tx + dw;
      const imgBottom = this.ty + dh;
      ctx.fillRect(this.tx, this.ty, dw, Math.max(0, ry - this.ty));
      ctx.fillRect(this.tx, ry + rh, dw, Math.max(0, imgBottom - (ry + rh)));
      ctx.fillRect(this.tx, ry, Math.max(0, rx - this.tx), rh);
      ctx.fillRect(rx + rw, ry, Math.max(0, imgRight - (rx + rw)), rh);

      // Crisp selection rectangle & corner brackets
      ctx.strokeStyle = this.strokeColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(rx, ry, rw, rh);

      const handle = 5;
      ctx.fillStyle = this.strokeColor;
      for (const [hx, hy] of [
        [rx, ry],
        [rx + rw, ry],
        [rx, ry + rh],
        [rx + rw, ry + rh],
      ]) {
        ctx.fillRect(hx - handle / 2, hy - handle / 2, handle, handle);
      }

      // Live pixel dimensions pill when box is large enough
      const pw = Math.round(this.cropRect.w * nw);
      const ph = Math.round(this.cropRect.h * nh);
      const tag = `${pw}×${ph}px`;
      ctx.font = '600 11px "SFMono-Regular", Menlo, monospace';
      const tw = ctx.measureText(tag).width;
      const pillX = Math.max(6, Math.min(cw - tw - 16, rx));
      const pillY = ry >= 26 ? ry - 22 : ry + 6;
      ctx.fillStyle = "rgba(8, 12, 18, 0.88)";
      ctx.fillRect(pillX, pillY, tw + 10, 18);
      ctx.strokeStyle = this.strokeColor;
      ctx.lineWidth = 1;
      ctx.strokeRect(pillX, pillY, tw + 10, 18);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(tag, pillX + 5, pillY + 13);
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.canvas.removeEventListener("wheel", this._onWheel);
    this.canvas.removeEventListener("pointerdown", this._onPointerDown);
    this.canvas.removeEventListener("pointermove", this._onPointerMove);
    this.canvas.removeEventListener("pointerup", this._onPointerUp);
    this.canvas.removeEventListener("pointercancel", this._onPointerUp);
    window.removeEventListener("keydown", this._onKeyDown);
    window.removeEventListener("keyup", this._onKeyUp);
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
  }
}

/**
 * Wire a native `<dialog>` subcircuit cropper backed by `CropZoomController`,
 * sharing zoom/pan toolbar buttons, backdrop dismiss, dimension readout, and
 * image-load framing across Storefront and Simulator Workbench.
 *
 * @param {object} config
 * @param {HTMLDialogElement} config.dialogEl
 * @param {HTMLCanvasElement} config.canvasEl
 * @param {HTMLElement} [config.dimsLabelEl]
 * @param {HTMLButtonElement} [config.applyBtnEl]
 * @param {HTMLButtonElement} [config.closeBtnEl]
 * @param {HTMLButtonElement} [config.cancelBtnEl]
 * @param {HTMLButtonElement} [config.panBtnEl]
 * @param {HTMLButtonElement} [config.zoomOutBtnEl]
 * @param {HTMLButtonElement} [config.zoomResetBtnEl]
 * @param {HTMLButtonElement} [config.zoomInBtnEl]
 * @param {HTMLButtonElement} [config.zoomFitBtnEl]
 * @param {string} [config.strokeColor="#2dd4bf"]
 * @param {number} [config.minPixelSpan=24]
 * @param {string} [config.fullLabelPrefix="Full image"]
 * @param {string} [config.selectedLabelPrefix="Selected"]
 * @param {string} [config.idlePrompt="drag to crop a stage"]
 * @param {(rect: {x:number,y:number,w:number,h:number}) => void} [config.onApply]
 */
export function createCropModal({
  dialogEl,
  canvasEl,
  dimsLabelEl = null,
  applyBtnEl = null,
  closeBtnEl = null,
  cancelBtnEl = null,
  panBtnEl = null,
  zoomOutBtnEl = null,
  zoomResetBtnEl = null,
  zoomInBtnEl = null,
  zoomFitBtnEl = null,
  strokeColor = "#2dd4bf",
  minPixelSpan = 24,
  fullLabelPrefix = "Full image",
  selectedLabelPrefix = "Selected",
  idlePrompt = "drag to crop a stage",
  onApply = null,
}) {
  const formatFullDims = (img) =>
    `${fullLabelPrefix}: ${img.naturalWidth}×${img.naturalHeight} px · Full Scale — ${idlePrompt}`;

  const controller = new CropZoomController(canvasEl, {
    strokeColor,
    minPixelSpan,
    onZoomChange: (pct) => {
      if (zoomResetBtnEl) zoomResetBtnEl.textContent = `${pct}%`;
    },
    onModeChange: (isPan) => {
      if (!panBtnEl) return;
      panBtnEl.classList.toggle("active", isPan);
      panBtnEl.setAttribute("aria-pressed", isPan ? "true" : "false");
    },
    onSelectionChange: (validRect, img, rawRect) => {
      if (dimsLabelEl) {
        if (rawRect && img) {
          const pw = Math.round(rawRect.w * (img.naturalWidth || img.width));
          const ph = Math.round(rawRect.h * (img.naturalHeight || img.height));
          dimsLabelEl.textContent = `${selectedLabelPrefix}: ${pw}×${ph} px`;
        } else if (img) {
          dimsLabelEl.textContent = formatFullDims(img);
        }
      }
      if (applyBtnEl) applyBtnEl.disabled = !validRect;
    },
  });

  const close = () => {
    if (dialogEl?.open) dialogEl.close();
  };

  const onPanClick = () => controller.togglePanMode();
  const onZoomOut = () => controller.zoomOut();
  const onZoomReset = () => controller.reset100();
  const onZoomIn = () => controller.zoomIn();
  const onZoomFit = () => controller.fit();
  const onBackdropClick = (e) => {
    if (e.target === dialogEl) close();
  };
  const onApplyClick = () => {
    const sel = controller.getSelection();
    if (!sel) return;
    close();
    onApply?.(sel);
  };

  panBtnEl?.addEventListener("click", onPanClick);
  zoomOutBtnEl?.addEventListener("click", onZoomOut);
  zoomResetBtnEl?.addEventListener("click", onZoomReset);
  zoomInBtnEl?.addEventListener("click", onZoomIn);
  zoomFitBtnEl?.addEventListener("click", onZoomFit);
  closeBtnEl?.addEventListener("click", close);
  cancelBtnEl?.addEventListener("click", close);
  dialogEl?.addEventListener("click", onBackdropClick);
  applyBtnEl?.addEventListener("click", onApplyClick);

  function open(imageSrc) {
    if (!imageSrc || !dialogEl) return;
    if (applyBtnEl) applyBtnEl.disabled = true;
    const img = new Image();
    img.onload = () => {
      if (dimsLabelEl) dimsLabelEl.textContent = formatFullDims(img);
      dialogEl.showModal();
      requestAnimationFrame(() => controller.setImage(img));
    };
    img.src = imageSrc;
  }

  function destroy() {
    panBtnEl?.removeEventListener("click", onPanClick);
    zoomOutBtnEl?.removeEventListener("click", onZoomOut);
    zoomResetBtnEl?.removeEventListener("click", onZoomReset);
    zoomInBtnEl?.removeEventListener("click", onZoomIn);
    zoomFitBtnEl?.removeEventListener("click", onZoomFit);
    closeBtnEl?.removeEventListener("click", close);
    cancelBtnEl?.removeEventListener("click", close);
    dialogEl?.removeEventListener("click", onBackdropClick);
    applyBtnEl?.removeEventListener("click", onApplyClick);
    controller.destroy();
  }

  return { controller, open, close, destroy };
}
