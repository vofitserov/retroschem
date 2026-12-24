/**
 * RetroSchem Shared Conversion & Pipeline Layered Viewer Component
 *
 * Reusable controller + markup renderer mounted by BOTH:
 *   1. Storefront Conversion Viewer (`/`, `mode: "bind"`, stacked details, no Labels tab)
 *   2. Training Data Explorer (`/training.html`, `mode: "render"`, `detailsLayout: "right"`,
 *      unified Labels + pipeline view with right-hand details sidebar)
 *
 * Features:
 *   - Interactive Schematic Canvas (`SchematicEditor`: Ghost underlay slider, Paper theme, click-to-inspect)
 *   - Native-resolution GPU pan/zoom raster layer views (`ImageZoomViewer`, dynamic legends, res badges)
 *   - Step Contents Explorer & parts drawer delegated to `layered_catalog.js`
 *   - Optional Training Live-vs-GT summary bar with Re-run button
 */

import { SchematicEditor } from "./canvas.js";
import {
  AUX_STEP_VIEWS,
  LAYER_LEGENDS,
  PIPELINE_STEPS,
  buildDetectionCatalog,
  escapeHtml,
  formatResolutionBadge,
  getJobLayerUrl,
  getJobOriginalUrl,
  renderLayerContentsExplorer,
  renderPartsTable,
} from "./layered_catalog.js?v=20261224b";
import { ImageZoomViewer } from "./zoom_viewer.js";

export {
  PIPELINE_STEPS,
  LAYER_LEGENDS,
  escapeHtml,
  formatResolutionBadge,
  getJobLayerUrl,
  getJobOriginalUrl,
  buildDetectionCatalog,
} from "./layered_catalog.js?v=20261224b";

let _instanceSeq = 0;

const DEFAULT_HUD_HINT =
  "Scroll to zoom · Drag canvas to pan · Click any component to inspect";

/**
 * Render a fresh, self-contained Conversion & 5-Stage Layered Viewer DOM tree into `containerEl`
 * with zero duplicate IDs across multiple instances.
 */
export function renderLayeredViewerMarkup(containerEl, options = {}) {
  const uid = ++_instanceSeq;
  const showSummaryBar = Boolean(options.showSummaryBar);
  const showPartsDrawer = options.showPartsDrawer !== false;
  const detailsLayout = options.detailsLayout === "right" ? "right" : "bottom";
  const customLayer = options.customLayer && options.customLayer.viewId ? options.customLayer : null;
  const customAtStart = Boolean(customLayer && customLayer.position === "start");
  const searchId = `lvSearchInput_${uid}`;
  const titleId = `lvContentsTitle_${uid}`;
  const customTabBtnHtml = customLayer
    ? `<button type="button" class="seg-tab seg-tab-gt" data-view="${escapeHtml(customLayer.viewId)}" role="tab" aria-selected="false" tabindex="-1" title="${escapeHtml(customLayer.title || customLayer.label)}">${escapeHtml(customLayer.label)}</button>`
    : "";
  const customStartHtml = customAtStart ? `\n          ${customTabBtnHtml}` : "";
  const customEndHtml = customLayer && !customAtStart ? `\n          <span class="tab-sep" aria-hidden="true"></span>\n          ${customTabBtnHtml}` : "";

  const summaryHtml = showSummaryBar
    ? `
      <div class="lv-summary-bar" data-lv="summaryBar">
        <div class="lv-summary-left">
          <span class="lv-summary-pill pill-live" data-lv="summaryLive">Live Pipeline: &mdash;</span>
          <span class="lv-summary-pill pill-gt" data-lv="summaryGt" hidden>Ground Truth: &mdash;</span>
          <span class="status-badge badge-neutral" data-lv="summaryErc" hidden>ERC --</span>
        </div>
        <div class="lv-summary-right">
          <span class="lv-summary-pill" data-lv="summaryMeta" hidden></span>
          <button type="button" class="btn btn-secondary btn-xs" data-lv="btnRerun" title="Force fresh step-by-step CV/OCR pipeline execution (bypass cache)">
            Re-run Detection
          </button>
        </div>
      </div>`
    : "";

  const partsDrawerHtml = showPartsDrawer
    ? `
      <details class="parts-drawer" data-lv="partsDrawer">
        <summary>Recognized Analog Components (<span data-lv="partsCountSpan">0</span>)</summary>
        <div class="table-wrap">
          <table class="parts-table">
            <thead>
              <tr>
                <th>Diagram RefDes</th>
                <th>Type</th>
                <th>Value / Part # / Polarity</th>
                <th>Rotation</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody data-lv="partsTableBody"></tbody>
          </table>
        </div>
      </details>`
    : "";

  const stageHtml = `
      <div class="lv-step-banner" data-lv="stepBanner" hidden></div>

      <div class="viewer-stage" data-lv="viewerStage">
        <div class="lv-state-overlay" data-lv="loadingOverlay" hidden role="status" aria-live="polite">
          <div class="lv-loading-pill">
            <div class="lv-spinner" aria-hidden="true"></div>
            <span data-lv="loadingMessage">Running detection pipeline…</span>
          </div>
        </div>

        <div class="lv-state-overlay is-error" data-lv="errorOverlay" hidden role="alert">
          <div class="lv-error-card">
            <strong>Unable to run conversion pipeline</strong>
            <p data-lv="errorMessage"></p>
            <button type="button" class="btn btn-secondary btn-xs" data-lv="btnRetry">Retry</button>
          </div>
        </div>

        <div class="canvas-wrap" data-lv="schematicCanvasWrap">
          <canvas data-lv="renderCanvas"></canvas>
          <div class="viewer-hud">
            <span data-lv="hudHoverInfo">${DEFAULT_HUD_HINT}</span>
            <span class="viewer-hud-right">
              <span data-lv="hudGhostRes" class="hud-res-pill mono" hidden></span>
              <span data-lv="hudGridCoords" class="mono"></span>
            </span>
          </div>
        </div>

        <div class="image-layer-wrap" data-lv="imageLayerWrap" hidden>
          <img data-lv="layerPreviewImg" alt="Vision layer preview" loading="lazy" decoding="async" />
          <div class="layer-zoom-hint">Scroll / pinch to zoom &middot; Drag to pan &middot; Double-click 2.5&times; / Fit</div>
          <div data-lv="layerResolutionBadge" class="layer-res-badge mono" hidden></div>
          <div data-lv="layerLegend" class="layer-legend">
            <span class="leg-item"><i class="sw sw-blue"></i>Component</span>
            <span class="leg-item"><i class="sw sw-yellow"></i>Pin Keypoint</span>
            <span class="leg-item"><i class="sw sw-green"></i>Junction</span>
            <span class="leg-item"><i class="sw sw-red"></i>Insulated Crossing</span>
          </div>
        </div>
      </div>`;

  const contentsHtml = `
      <section class="layer-contents-panel" data-lv="layerContentsPanel" aria-labelledby="${titleId}">
        <div class="layer-contents-head">
          <div class="layer-contents-title-row">
            <span data-lv="layerContentsStagePill" class="stage-pill">STEPS 2–6</span>
            <div>
              <h3 id="${titleId}" data-lv="layerContentsTitle">Pipeline Contents</h3>
              <p data-lv="layerContentsSubtitle" class="muted">Inspect extracted tokens, parts, outlines, nets, and values.</p>
            </div>
          </div>
          <div class="layer-contents-controls">
            <div data-lv="layerQuickJump" class="layer-quick-jump" role="group" aria-label="Jump to pipeline step">
              <button type="button" class="lq-btn active" data-jump="all">All</button>
              <button type="button" class="lq-btn" data-jump="layer_text">OCR</button>
              <button type="button" class="lq-btn" data-jump="layer_components">Components</button>
              <button type="button" class="lq-btn" data-jump="layer_background">Outlines</button>
              <button type="button" class="lq-btn" data-jump="layer_lines">Wires</button>
              <button type="button" class="lq-btn" data-jump="detections">Values</button>
            </div>
            <search class="layer-search-wrap">
              <label for="${searchId}" class="sr-only">Filter detected items</label>
              <input id="${searchId}" data-lv="layerSearchInput" type="search" class="layer-search-input" placeholder="Search RefDes, OCR text, type, net…" autocomplete="off" />
            </search>
          </div>
        </div>

        <div data-lv="layerMetricsStrip" class="layer-metrics-strip"></div>
        <div data-lv="layerSubFilters" class="layer-subfilters" hidden></div>
        <div data-lv="layerContentsBody" class="layer-contents-body"></div>
      </section>

      ${partsDrawerHtml}`;

  const bodyHtml =
    detailsLayout === "right"
      ? `
      <div class="lv-workspace" data-lv="workspace">
        <div class="lv-stage-col" data-lv="stageCol">${stageHtml}
        </div>
        <aside class="lv-details-col" data-lv="detailsCol" aria-label="Layer details">${contentsHtml}
        </aside>
      </div>`
      : `${stageHtml}${contentsHtml}`;

  const rootCls = detailsLayout === "right" ? "viewer-panel lv-root lv-layout-split" : "viewer-panel lv-root";

  containerEl.innerHTML = `
    <div class="${rootCls}" data-lv="root">
      ${summaryHtml}
      <div class="viewer-toolbar" data-lv="toolbar">
        <div class="seg-tabs viewer-layer-tabs" data-lv="viewModeTabs" role="tablist" aria-label="Views and pipeline steps">${customStartHtml}
          <button type="button" class="seg-tab active" data-view="schematic" role="tab" aria-selected="true" tabindex="0">Schematic</button>
          <span class="tab-sep" aria-hidden="true"></span>
          <button type="button" class="seg-tab" data-view="original" role="tab" aria-selected="false" tabindex="-1" title="Step 1: Original deskewed scan (no dotted lines or text removed)"><span class="step-num" aria-hidden="true">1</span>Scan</button>
          <button type="button" class="seg-tab" data-view="layer_text" role="tab" aria-selected="false" tabindex="-1" title="Step 2: Multi-orientation OCR on original scan + wire-safe text mask"><span class="step-num" aria-hidden="true">2</span>OCR</button>
          <button type="button" class="seg-tab" data-view="layer_components" role="tab" aria-selected="false" tabindex="-1" title="Step 3: YOLOv11n-pose on text-masked grayscale (dotted lines intact) + IC pins &amp; ports"><span class="step-num" aria-hidden="true">3</span>Components</button>
          <button type="button" class="seg-tab" data-view="layer_background" role="tab" aria-selected="false" tabindex="-1" title="Step 4: Post-YOLO 6-ch wire_field.onnx non-wire outline segmentation (soft-blocked, never erased before OCR/YOLO)"><span class="step-num" aria-hidden="true">4</span>Outlines</button>
          <button type="button" class="seg-tab" data-view="layer_lines" role="tab" aria-selected="false" tabindex="-1" title="Step 5: Crossing-aware wire tracing fusing cached 6-ch wire_field + text-masked binary"><span class="step-num" aria-hidden="true">5</span>Wires</button>
          <button type="button" class="seg-tab" data-view="detections" role="tab" aria-selected="false" tabindex="-1" title="Step 6: Final RefDes, nominal value, part # &amp; net association"><span class="step-num" aria-hidden="true">6</span>Values</button>${customEndHtml}
        </div>

        <div class="viewer-toolbar-right">
          <div class="canvas-controls" data-lv="canvasControls">
            <label class="slider-mini" title="Blend original scan behind the rendered schematic">
              <span>Ghost</span>
              <input data-lv="ghostSlider" type="range" min="0" max="80" value="18" />
            </label>
            <label class="check-mini">
              <input data-lv="chkPaperTheme" type="checkbox" />
              <span>Paper</span>
            </label>
          </div>

          <div class="zoom-group" data-lv="zoomToolbar" role="group" aria-label="Zoom controls">
            <button data-lv="btnZoomOut" type="button" class="zoom-btn" title="Zoom Out (-)" aria-label="Zoom out">&minus;</button>
            <button data-lv="btnZoomReset" type="button" class="zoom-readout" title="Reset Zoom to 100% (0)" aria-label="Reset zoom to 100%">100%</button>
            <button data-lv="btnZoomIn" type="button" class="zoom-btn" title="Zoom In (+)" aria-label="Zoom in">+</button>
            <button data-lv="btnZoomFit" type="button" class="zoom-btn zoom-fit" title="Fit to View" aria-label="Fit view">Fit</button>
          </div>
        </div>
      </div>
      ${bodyHtml}
    </div>
  `;

  return containerEl.querySelector('[data-lv="root"]');
}

/**
 * Mount a fully interactive Conversion & 5-Stage Layered Viewer.
 *
 * @param {object} options
 * @param {"bind"|"render"} [options.mode]
 * @param {HTMLElement} [options.rootEl] Existing root element when mode === "bind"
 * @param {HTMLElement} [options.containerEl] Target container when mode === "render"
 * @param {object} [options.symbolLib]
 * @param {string} [options.defaultView="schematic"]
 * @param {boolean} [options.showSummaryBar=false]
 * @param {boolean} [options.showPartsDrawer=true]
 * @param {boolean} [options.wireZoomControls=true]
 * @param {boolean} [options.scrollToStageOnFocus=false]
 * @param {(canvas: HTMLCanvasElement, callbacks: object) => SchematicEditor} [options.createRenderer]
 * @param {(wrap: HTMLElement, img: HTMLImageElement, callbacks: object) => ImageZoomViewer} [options.createZoomViewer]
 * @param {(mode: string) => void} [options.onViewChange]
 * @param {() => void} [options.onRerun]
 */
export function createLayeredConversionViewer(options = {}) {
  const mode =
    options.mode ||
    (options.rootEl?.querySelector?.('[data-lv="viewerStage"]') ? "bind" : "render");

  const customLayer = options.customLayer && options.customLayer.viewId ? options.customLayer : null;
  const detailsLayout = options.detailsLayout === "right" ? "right" : "bottom";

  let rootEl;
  if (mode === "bind") {
    rootEl = options.rootEl || options.containerEl;
    if (!rootEl) {
      throw new Error("createLayeredConversionViewer(mode='bind') requires rootEl");
    }
    rootEl.classList.add("lv-root");
  } else {
    const host = options.containerEl || options.rootEl;
    if (!host) {
      throw new Error("createLayeredConversionViewer(mode='render') requires containerEl");
    }
    rootEl = renderLayeredViewerMarkup(host, {
      showSummaryBar: options.showSummaryBar,
      showPartsDrawer: options.showPartsDrawer,
      detailsLayout,
      customLayer,
    });
  }

  const q = (name) => rootEl.querySelector(`[data-lv="${name}"]`);

  if (customLayer?.panelEl) {
    const workspaceEl = q("workspace");
    const stageAnchor = q("viewerStage");
    if (workspaceEl) {
      workspaceEl.prepend(customLayer.panelEl);
    } else if (stageAnchor) {
      stageAnchor.before(customLayer.panelEl);
    } else {
      rootEl.appendChild(customLayer.panelEl);
    }
  }

  const els = {
    summaryBar: q("summaryBar"),
    summaryLive: q("summaryLive"),
    summaryGt: q("summaryGt"),
    summaryErc: q("summaryErc"),
    summaryMeta: q("summaryMeta"),
    btnRerun: q("btnRerun"),
    viewModeTabs: q("viewModeTabs"),
    toolbarRight: rootEl.querySelector(".viewer-toolbar-right"),
    canvasControls: q("canvasControls"),
    ghostSlider: q("ghostSlider"),
    chkPaperTheme: q("chkPaperTheme"),
    zoomToolbar: q("zoomToolbar"),
    btnZoomOut: q("btnZoomOut"),
    btnZoomReset: q("btnZoomReset"),
    btnZoomIn: q("btnZoomIn"),
    btnZoomFit: q("btnZoomFit"),
    workspace: q("workspace"),
    stageCol: q("stageCol"),
    detailsCol: q("detailsCol"),
    viewerStage: q("viewerStage"),
    stepBanner: q("stepBanner"),
    loadingOverlay: q("loadingOverlay"),
    loadingMessage: q("loadingMessage"),
    errorOverlay: q("errorOverlay"),
    errorMessage: q("errorMessage"),
    btnRetry: q("btnRetry"),
    schematicCanvasWrap: q("schematicCanvasWrap"),
    renderCanvas: q("renderCanvas"),
    hudHoverInfo: q("hudHoverInfo"),
    hudGhostRes: q("hudGhostRes"),
    hudGridCoords: q("hudGridCoords"),
    imageLayerWrap: q("imageLayerWrap"),
    layerPreviewImg: q("layerPreviewImg"),
    layerResolutionBadge: q("layerResolutionBadge"),
    layerLegend: q("layerLegend"),
    layerContentsPanel: q("layerContentsPanel"),
    layerContentsStagePill: q("layerContentsStagePill"),
    layerContentsTitle: q("layerContentsTitle"),
    layerContentsSubtitle: q("layerContentsSubtitle"),
    layerQuickJump: q("layerQuickJump"),
    layerSearchInput: q("layerSearchInput"),
    layerMetricsStrip: q("layerMetricsStrip"),
    layerSubFilters: q("layerSubFilters"),
    layerContentsBody: q("layerContentsBody"),
    partsDrawer: q("partsDrawer"),
    partsCountSpan: q("partsCountSpan"),
    partsTableBody: q("partsTableBody"),
  };

  const state = {
    symbolLib: options.symbolLib || {},
    currentJob: null,
    groundTruthSummary: null,
    cacheBust: null,
    activeView: options.defaultView === "all_layers" ? "schematic" : (options.defaultView || "schematic"),
    activeInspectorLayer: "all",
    layerSearchQuery: "",
    layerSubFilter: "all",
    layerShowAllLimit: {},
    layerCatalog: [],
    pendingGhostSrc: null,
    pendingGhostFallback: null,
    needsCanvasFit: false,
    loading: false,
    retryHandler: null,
  };

  const rendererCallbacks = {
    onSelect: (sel) => {
      if (!sel || sel.kind !== "comp" || !state.currentJob?.schematic || !els.hudHoverInfo) {
        return;
      }
      const comp = state.currentJob.schematic.components.find((c) => c.id === sel.id);
      if (!comp) return;
      const refLabel = (comp.refdes || "").trim() || "Unlabeled";
      const icPins = Array.isArray(comp.annotations?.ic_pins) ? comp.annotations.ic_pins : [];
      const pinStr = icPins.length
        ? ` · Pins (${icPins.length}): ${icPins
            .map(
              (pin) =>
                pin.pin +
                (pin.net && pin.net !== "NC"
                  ? `→${pin.net}`
                  : pin.connected === false
                  ? "(NC)"
                  : "")
            )
            .join(", ")}`
        : "";
      const plusMark = comp.annotations?.plus_mark;
      const plusStr = plusMark
        ? ` · + Polarity: ${plusMark.side || "pos"}${
            plusMark.x != null && plusMark.y != null
              ? ` (${Math.round(plusMark.x)}, ${Math.round(plusMark.y)})`
              : ""
          }`
        : "";
      const wiperStr =
        comp.type === "varres"
          ? ` · Wiper: ${Math.round((comp.params?.wiper ?? 0.5) * 100)}%`
          : "";
      els.hudHoverInfo.textContent = `Selected: ${refLabel} (${comp.type.toUpperCase()}) · Value: ${
        comp.value || "—"
      }${comp.part_number ? ` · Part: ${comp.part_number}` : ""}${plusStr}${wiperStr}${pinStr} · Conf: ${Math.round(
        (comp.confidence || 0) * 100
      )}%`;
    },
    onHover: (gx, gy, net) => {
      if (els.hudGridCoords) {
        els.hudGridCoords.textContent = net ? `(${gx}, ${gy}) · Net ${net}` : `(${gx}, ${gy})`;
      }
    },
    onZoomChange: (pct) => {
      if (state.activeView === "schematic" && els.btnZoomReset) {
        els.btnZoomReset.textContent = `${pct}%`;
      }
    },
    onGhostLoad: (nw, nh) => {
      const pill = els.hudGhostRes;
      if (!pill) return;
      if (nw > 0 && nh > 0) {
        pill.textContent = `Ghost: ${formatResolutionBadge(nw, nh, state.currentJob?.meta)}`;
        pill.hidden = false;
      } else {
        pill.hidden = true;
      }
    },
  };

  const zoomCallbacks = {
    onZoomChange: (pct) => {
      if (
        state.activeView !== "schematic" &&
        !(customLayer && state.activeView === customLayer.viewId) &&
        els.btnZoomReset
      ) {
        els.btnZoomReset.textContent = `${pct}%`;
      }
    },
    onImageLoad: (nw, nh) => {
      const badge = els.layerResolutionBadge;
      if (!badge) return;
      if (nw > 0 && nh > 0) {
        badge.textContent = formatResolutionBadge(nw, nh, state.currentJob?.meta);
        badge.hidden = false;
      } else {
        badge.hidden = true;
      }
    },
  };

  const renderer = options.createRenderer
    ? options.createRenderer(els.renderCanvas, rendererCallbacks)
    : new SchematicEditor(els.renderCanvas, rendererCallbacks);

  const layerZoomViewer = options.createZoomViewer
    ? options.createZoomViewer(els.imageLayerWrap, els.layerPreviewImg, zoomCallbacks)
    : new ImageZoomViewer(els.imageLayerWrap, els.layerPreviewImg, zoomCallbacks);

  if (Object.keys(state.symbolLib).length > 0) {
    renderer.setLibrary(state.symbolLib);
  }

  function updateLayerLegend(viewMode) {
    const legend = els.layerLegend;
    if (!legend) return;
    const defs = LAYER_LEGENDS[viewMode];
    if (!defs || viewMode === "original") {
      legend.hidden = true;
      return;
    }
    legend.hidden = false;
    legend.innerHTML = defs
      .map(
        (d) =>
          `<span class="leg-item"><i class="sw ${d.sw}"></i>${escapeHtml(d.label)}</span>`
      )
      .join("");
  }

  function renderSummaryBar() {
    if (!els.summaryBar) return;
    const job = state.currentJob;
    const gt = state.groundTruthSummary || job?.ground_truth_summary || null;

    if (els.summaryGt) {
      if (gt && typeof gt === "object") {
        const bits = [];
        const yoloCnt = gt.yolo_count ?? gt.yolo_label_count ?? 0;
        const gemCnt = gt.gemini_count ?? gt.gemini_object_count ?? 0;
        const portCnt = gt.port_count ?? gt.external_port_count ?? 0;
        if (portCnt > 0 && yoloCnt === 0 && gemCnt === 0) {
          bits.push(`<strong>${portCnt}</strong> Ext Ports`);
        } else {
          bits.push(`<strong>${yoloCnt}</strong> YOLO`);
          if (gemCnt > 0 || gt.gemini_count != null) {
            bits.push(`<strong>${gemCnt}</strong> Gemini`);
          }
          if (portCnt > 0) {
            bits.push(`<strong>${portCnt}</strong> Ports`);
          }
        }
        if (gt.edited) {
          bits.push(`<span class="tag-pill tag-var">Edited</span>`);
        }
        els.summaryGt.innerHTML = `GT: ${bits.join(" &middot; ")}`;
        els.summaryGt.hidden = false;
      } else {
        els.summaryGt.hidden = true;
      }
    }

    if (!job) {
      if (els.summaryLive) els.summaryLive.textContent = "Live: not run yet";
      if (els.summaryErc) els.summaryErc.hidden = true;
      if (els.summaryMeta) els.summaryMeta.hidden = true;
      if (els.btnRerun && !state.loading) els.btnRerun.textContent = "Run Detection";
      return;
    }

    if (els.btnRerun && !state.loading) els.btnRerun.textContent = "Re-run Detection";
    const comps = job.schematic?.components || [];
    const erc = job.erc || {};
    const l2 = state.layerCatalog.find((l) => l.id === "layer_text")?.summary || {};
    const l4 = state.layerCatalog.find((l) => l.id === "layer_lines")?.summary || {};
    const netsCount = erc.node_count ?? l4.nets ?? 0;
    const ocrCount = l2.total ?? job.meta?.ocr_tokens_detected ?? 0;

    if (els.summaryLive) {
      els.summaryLive.innerHTML = `Live: <strong>${comps.length}</strong> parts &middot; <strong>${netsCount}</strong> nets &middot; <strong>${ocrCount}</strong> OCR`;
    }

    if (els.summaryErc) {
      if ((erc.error_count ?? 0) > 0) {
        els.summaryErc.textContent = `ERC: ${erc.error_count} Err / ${erc.warning_count ?? 0} Warn`;
        els.summaryErc.className = "status-badge badge-red";
      } else if ((erc.warning_count ?? 0) > 0) {
        els.summaryErc.textContent = `ERC: ${erc.warning_count} Warning(s)`;
        els.summaryErc.className = "status-badge badge-amber";
      } else {
        els.summaryErc.textContent = "ERC: PASS";
        els.summaryErc.className = "status-badge badge-green";
      }
      els.summaryErc.hidden = false;
    }

    if (els.summaryMeta) {
      if (typeof job.cached === "boolean" || typeof job.elapsed_ms === "number") {
        const ms = typeof job.elapsed_ms === "number" ? job.elapsed_ms : null;
        const durStr =
          ms == null ? "" : ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
        if (job.cached) {
          els.summaryMeta.textContent = durStr ? `Cached · ${durStr}` : "Cached";
          els.summaryMeta.className = "lv-summary-pill pill-cached";
        } else {
          els.summaryMeta.textContent = durStr ? `Fresh · ${durStr}` : "Fresh";
          els.summaryMeta.className = "lv-summary-pill pill-fresh";
        }
        els.summaryMeta.hidden = false;
      } else {
        els.summaryMeta.hidden = true;
      }
    }
  }

  function parkCanvasControls() {
    if (!els.canvasControls) return;
    els.canvasControls.hidden = true;
    if (els.toolbarRight && els.canvasControls.parentElement !== els.toolbarRight) {
      els.toolbarRight.prepend(els.canvasControls);
    }
  }

  function closeStepInfoPopover() {
    const openDetails = els.stepBanner?.querySelector(".lv-step-info[open]");
    if (openDetails) {
      openDetails.open = false;
      return true;
    }
    return false;
  }

  function customAtStartOrNull(cl) {
    return Boolean(cl && cl.position === "start");
  }

  function renderStepBanner(viewMode) {
    const banner = els.stepBanner;
    parkCanvasControls();
    if (!banner) return;
    const isCustom = Boolean(customLayer && viewMode === customLayer.viewId);
    if (isCustom) {
      banner.hidden = true;
      banner.innerHTML = "";
      return;
    }

    if (viewMode === "schematic") {
      const prevLabelsHtml = customAtStartOrNull(customLayer)
        ? `<button type="button" class="lv-step-btn" data-step-goto="${escapeHtml(customLayer.viewId)}" title="Back to ${escapeHtml(customLayer.label)}" aria-label="Go to ${escapeHtml(customLayer.label)}">&larr; ${escapeHtml(customLayer.label)}</button>`
        : "";
      banner.innerHTML = `
        <div class="lv-step-banner-main">
          <span class="lv-step-badge is-final">OUTPUT</span>
          <strong class="lv-step-title">Rendered Schematic</strong>
          <span class="lv-step-brief">Interactive vector canvas</span>
        </div>
        <div class="lv-step-banner-actions">
          ${prevLabelsHtml}
          <button type="button" class="lv-step-btn is-primary" data-step-goto="original" title="Step 1: Original Scan" aria-label="Go to Step 1: Scan">Scan &rarr;</button>
        </div>
      `;
      const actions = banner.querySelector(".lv-step-banner-actions");
      if (actions && els.canvasControls) {
        actions.prepend(els.canvasControls);
        els.canvasControls.hidden = false;
      }
      banner.hidden = false;
      banner.querySelectorAll("[data-step-goto]").forEach((btn) => {
        btn.addEventListener("click", () => setViewMode(btn.dataset.stepGoto));
      });
      return;
    }

    const stepIdx = PIPELINE_STEPS.findIndex((s) => s.viewId === viewMode);
    if (stepIdx >= 0) {
      const def = PIPELINE_STEPS[stepIdx];
      const prev = stepIdx > 0 ? PIPELINE_STEPS[stepIdx - 1] : null;
      const next = stepIdx < PIPELINE_STEPS.length - 1 ? PIPELINE_STEPS[stepIdx + 1] : null;
      const infoHtml = `
        <details class="lv-step-info">
          <summary class="lv-step-btn" title="Show input, engine, and diagnostic hint">Info</summary>
          <div class="lv-step-info-popover">
            <div><strong>Engine:</strong> ${escapeHtml(def.engine)}</div>
            <div><strong>Input:</strong> ${escapeHtml(def.input)}</div>
            <div><strong>Diagnose:</strong> ${escapeHtml(def.diagnose)}</div>
          </div>
        </details>
      `;
      const showAux = Boolean(def.auxView && (next || def.auxView.viewId !== "schematic"));
      const auxBtnHtml = showAux
        ? `<button type="button" class="lv-step-btn is-aux" data-step-goto="${escapeHtml(def.auxView.viewId)}">${escapeHtml(def.auxView.label)}</button>`
        : "";
      const prevBtnHtml = prev
        ? `<button type="button" class="lv-step-btn" data-step-goto="${escapeHtml(prev.viewId)}" title="Step ${prev.step}: ${escapeHtml(prev.short)}" aria-label="Previous: Step ${prev.step}, ${escapeHtml(prev.short)}">&larr; ${prev.step}</button>`
        : `<button type="button" class="lv-step-btn" data-step-goto="schematic" title="Rendered Schematic" aria-label="Previous: Schematic">&larr; Schematic</button>`;
      const nextBtnHtml = next
        ? `<button type="button" class="lv-step-btn is-primary" data-step-goto="${escapeHtml(next.viewId)}" title="Step ${next.step}: ${escapeHtml(next.short)}" aria-label="Next: Step ${next.step}, ${escapeHtml(next.short)}">${next.step} &rarr;</button>`
        : `<button type="button" class="lv-step-btn is-primary" data-step-goto="schematic" title="Open rendered schematic" aria-label="Open rendered schematic">Schematic &rarr;</button>`;

      banner.innerHTML = `
        <div class="lv-step-banner-main">
          <span class="lv-step-badge">STEP ${def.step}/${PIPELINE_STEPS.length}</span>
          <strong class="lv-step-title">${escapeHtml(def.title)}</strong>
          <span class="lv-step-brief" title="${escapeHtml(def.engine)}">${escapeHtml(def.engine)}</span>
        </div>
        <div class="lv-step-banner-actions">
          ${infoHtml}
          ${auxBtnHtml}
          ${prevBtnHtml}
          ${nextBtnHtml}
        </div>
      `;
      banner.hidden = false;
      banner.querySelectorAll("[data-step-goto]").forEach((btn) => {
        btn.addEventListener("click", () => setViewMode(btn.dataset.stepGoto));
      });
      return;
    }

    const aux = AUX_STEP_VIEWS[viewMode];
    if (aux) {
      banner.innerHTML = `
        <div class="lv-step-banner-main">
          <span class="lv-step-badge is-aux">${escapeHtml(aux.badge)}</span>
          <strong class="lv-step-title">${escapeHtml(aux.title)}</strong>
          <span class="lv-step-brief" title="${escapeHtml(aux.engine)}">${escapeHtml(aux.engine)}</span>
        </div>
        <div class="lv-step-banner-actions">
          <details class="lv-step-info">
            <summary class="lv-step-btn" title="Show input, engine, and diagnostic hint">Info</summary>
            <div class="lv-step-info-popover">
              <div><strong>Engine:</strong> ${escapeHtml(aux.engine)}</div>
              <div><strong>Input:</strong> ${escapeHtml(aux.input)}</div>
              <div><strong>Diagnose:</strong> ${escapeHtml(aux.diagnose)}</div>
            </div>
          </details>
          <button type="button" class="lv-step-btn" data-step-goto="${escapeHtml(aux.prevView.viewId)}">${escapeHtml(aux.prevView.label)}</button>
          <button type="button" class="lv-step-btn is-primary" data-step-goto="${escapeHtml(aux.nextView.viewId)}">${escapeHtml(aux.nextView.label)}</button>
        </div>
      `;
      banner.hidden = false;
      banner.querySelectorAll("[data-step-goto]").forEach((btn) => {
        btn.addEventListener("click", () => setViewMode(btn.dataset.stepGoto));
      });
      return;
    }

    banner.hidden = true;
    banner.innerHTML = "";
  }

  function focusComponentOnCanvas(compId) {
    if (!compId || !state.currentJob?.schematic) return;
    const comp = state.currentJob.schematic.components.find((c) => c.id === compId);
    if (!comp) return;
    if (state.activeView !== "schematic") {
      setViewMode("schematic");
    }
    requestAnimationFrame(() => {
      renderer.resize();
      renderer.selected = { kind: "comp", id: comp.id };
      renderer.focusPoint(comp.x, comp.y);
      renderer.cb.onSelect?.(renderer.selected);
      if (options.scrollToStageOnFocus && els.viewerStage) {
        els.viewerStage.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  }

  function refreshLayerContents() {
    renderLayerContentsExplorer({
      els,
      state,
      onFocusLayer: (layerId) => {
        setViewMode(layerId);
        if (options.scrollToStageOnFocus) {
          rootEl.scrollTo?.({ top: 0, behavior: "smooth" });
          els.viewerStage?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      },
      onFocusComp: focusComponentOnCanvas,
    });
  }

  function setViewMode(rawMode, { silent = false } = {}) {
    const nextMode = rawMode === "all_layers" ? "schematic" : rawMode;
    state.activeView = nextMode;
    if (els.viewModeTabs) {
      const auxDef = AUX_STEP_VIEWS[nextMode];
      const tabMatch = auxDef ? auxDef.defaultParent : nextMode;
      els.viewModeTabs.querySelectorAll(".seg-tab").forEach((btn) => {
        const active = btn.dataset.view === tabMatch;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
        btn.setAttribute("tabindex", active ? "0" : "-1");
      });
    }

    const isCustom = Boolean(customLayer && nextMode === customLayer.viewId);
    rootEl.classList.toggle("is-custom-layer", isCustom);
    if (customLayer?.panelEl) {
      customLayer.panelEl.hidden = !isCustom;
    }

    if (isCustom) {
      parkCanvasControls();
      if (els.stepBanner) {
        els.stepBanner.hidden = true;
        els.stepBanner.innerHTML = "";
      }
      if (els.stageCol) els.stageCol.hidden = true;
      if (els.detailsCol) els.detailsCol.hidden = true;
      if (els.viewerStage) els.viewerStage.hidden = true;
      if (els.layerContentsPanel) els.layerContentsPanel.hidden = true;
      if (els.partsDrawer) els.partsDrawer.hidden = true;
      const hasCustomZoom = Boolean(customLayer?.zoom);
      if (els.zoomToolbar) els.zoomToolbar.hidden = !hasCustomZoom;
      if (hasCustomZoom && els.btnZoomReset && typeof customLayer.zoom.getZoomPercent === "function") {
        els.btnZoomReset.textContent = `${customLayer.zoom.getZoomPercent()}%`;
      }
      if (!silent) {
        options.onViewChange?.(nextMode);
      }
      return;
    }

    if (els.stageCol) els.stageCol.hidden = false;
    if (els.detailsCol) els.detailsCol.hidden = false;
    if (els.viewerStage) els.viewerStage.hidden = false;
    if (els.layerContentsPanel) els.layerContentsPanel.hidden = false;
    if (els.partsDrawer) els.partsDrawer.hidden = false;

    renderStepBanner(nextMode);

    const isCanvas = nextMode === "schematic";
    const isRaster = !isCanvas;

    if (els.schematicCanvasWrap) els.schematicCanvasWrap.hidden = !isCanvas;
    if (els.imageLayerWrap) els.imageLayerWrap.hidden = !isRaster;
    if (els.zoomToolbar) els.zoomToolbar.hidden = false;

    // Sync Layer Contents Explorer to the selected view
    if (
      [
        "layer_background",
        "layer_text",
        "layer_components",
        "layer_lines",
        "detections",
      ].includes(nextMode)
    ) {
      if (state.activeInspectorLayer !== nextMode) {
        state.activeInspectorLayer = nextMode;
        state.layerSubFilter = nextMode === "layer_components" ? "components" : "all";
      }
    } else if (nextMode === "layer_text_removed") {
      state.activeInspectorLayer = "layer_components";
      state.layerSubFilter = "components";
    } else if (nextMode === "wires") {
      state.activeInspectorLayer = "layer_lines";
      state.layerSubFilter = "all";
    } else if (nextMode === "schematic" || nextMode === "original") {
      state.activeInspectorLayer = "all";
      state.layerSubFilter = "all";
    }
    refreshLayerContents();

    if (isCanvas) {
      if (els.btnZoomReset) {
        els.btnZoomReset.textContent = `${renderer.getZoomPercent()}%`;
      }
      requestAnimationFrame(() => {
        renderer.resize();
        renderer.fitToView();
        state.needsCanvasFit = false;
      });
    } else if (
      state.currentJob &&
      (state.currentJob.preview_urls || state.currentJob.previews)
    ) {
      const src =
        getJobLayerUrl(state.currentJob, nextMode, state.cacheBust) ||
        getJobLayerUrl(state.currentJob, "detections", state.cacheBust) ||
        getJobLayerUrl(state.currentJob, "original", state.cacheBust) ||
        "";
      const fallbackSrc =
        state.currentJob.previews?.[nextMode] ||
        state.currentJob.previews?.detections ||
        state.currentJob.previews?.original ||
        "";
      const img = els.layerPreviewImg;
      const badge = els.layerResolutionBadge;
      const sameSrc =
        img.getAttribute("src") === src && img.complete && img.naturalWidth > 0;
      updateLayerLegend(nextMode);
      if (!sameSrc) {
        if (
          badge &&
          state.currentJob.meta?.orig_width &&
          state.currentJob.meta?.orig_height
        ) {
          badge.textContent = `Loading ${state.currentJob.meta.orig_width}×${state.currentJob.meta.orig_height}…`;
          badge.hidden = false;
        }
        img.onerror =
          fallbackSrc && fallbackSrc !== src
            ? () => {
                img.onerror = null;
                img.src = fallbackSrc;
              }
            : null;
        img.src = src;
      } else if (badge) {
        badge.textContent = formatResolutionBadge(
          img.naturalWidth,
          img.naturalHeight,
          state.currentJob.meta
        );
        badge.hidden = false;
      }
      requestAnimationFrame(() => {
        layerZoomViewer.fit();
        if (els.btnZoomReset) {
          els.btnZoomReset.textContent = `${layerZoomViewer.getZoomPercent()}%`;
        }
      });
    }

    if (!silent) {
      options.onViewChange?.(nextMode);
    }
  }

  function setLoading(isLoading, message = "Running step-by-step detection pipeline…") {
    state.loading = Boolean(isLoading);
    if (els.loadingOverlay) {
      els.loadingOverlay.hidden = !state.loading;
    }
    if (els.loadingMessage && message) {
      els.loadingMessage.textContent = message;
    }
    if (state.loading && els.errorOverlay) {
      els.errorOverlay.hidden = true;
    }
    if (els.btnRerun) {
      els.btnRerun.disabled = state.loading;
      els.btnRerun.textContent = state.loading
        ? "Running…"
        : state.currentJob
          ? "Re-run Detection"
          : "Run Detection";
    }
  }

  function setError(errorMessage, onRetry = null) {
    setLoading(false);
    state.retryHandler = typeof onRetry === "function" ? onRetry : null;
    if (els.errorOverlay) {
      els.errorOverlay.hidden = !errorMessage;
    }
    if (els.errorMessage && errorMessage) {
      els.errorMessage.textContent = String(errorMessage);
    }
    if (els.btnRetry) {
      els.btnRetry.hidden = !state.retryHandler;
    }
  }

  function loadJob(jobData, loadOpts = {}) {
    if (!jobData) return;
    const forceReload = Boolean(loadOpts.forceReload);
    const isNewJob = forceReload || state.currentJob?.job_id !== jobData.job_id;
    state.currentJob = jobData;
    state.groundTruthSummary =
      loadOpts.groundTruthSummary !== undefined
        ? loadOpts.groundTruthSummary
        : jobData.ground_truth_summary || null;
    state.cacheBust = loadOpts.cacheBust || (forceReload ? Date.now() : null);

    setLoading(false);
    setError(null);

    if (isNewJob) {
      state.activeInspectorLayer = "all";
      state.layerSearchQuery = "";
      state.layerSubFilter = "all";
      state.layerShowAllLimit = {};
      if (els.layerSearchInput) els.layerSearchInput.value = "";
      if (els.layerPreviewImg) els.layerPreviewImg.removeAttribute("src");
      if (els.hudHoverInfo) els.hudHoverInfo.textContent = DEFAULT_HUD_HINT;
      if (els.hudGridCoords) els.hudGridCoords.textContent = "";
      if (els.hudGhostRes) els.hudGhostRes.hidden = true;
      if (els.layerResolutionBadge) els.layerResolutionBadge.hidden = true;
    }

    state.layerCatalog = buildDetectionCatalog(jobData, state.symbolLib);

    if (jobData.schematic) {
      renderer.setLibrary(state.symbolLib);
      const ghostAlpha = els.ghostSlider ? parseInt(els.ghostSlider.value, 10) / 100 : 0.18;
      const ghostPrimary = getJobOriginalUrl(jobData, state.cacheBust);
      const ghostFallback =
        jobData.gif_b64 || jobData.underlay_image || jobData.previews?.original || null;
      renderer.setGhostOpacity(ghostAlpha);
      if (ghostAlpha > 0) {
        state.pendingGhostSrc = null;
        state.pendingGhostFallback = null;
        renderer.setGhostImage(ghostPrimary, ghostFallback);
      } else {
        state.pendingGhostSrc = ghostPrimary;
        state.pendingGhostFallback = ghostFallback;
        renderer.setGhostImage(null);
      }
      renderer.setOverlays({ erc: jobData.erc || {} });
      renderer.setSchematic(jobData.schematic, { fit: true });
      state.needsCanvasFit = true;
    }

    const targetView =
      loadOpts.initialView ||
      (isNewJob ? options.defaultView || "schematic" : state.activeView);

    renderSummaryBar();
    setViewMode(targetView, { silent: true });
    renderPartsTable({
      els,
      comps: jobData.schematic?.components || [],
      onFocusComp: focusComponentOnCanvas,
    });
  }

  function setLibrary(symbolLib) {
    state.symbolLib = symbolLib || {};
    renderer.setLibrary(state.symbolLib);
  }

  function setGroundTruthSummary(gtSummary) {
    state.groundTruthSummary = gtSummary || null;
    renderSummaryBar();
  }

  function isCustomActive() {
    return Boolean(customLayer && state.activeView === customLayer.viewId);
  }

  function setCustomZoomPercent(pct) {
    if (isCustomActive() && els.btnZoomReset) {
      els.btnZoomReset.textContent = `${pct}%`;
    }
  }

  function resize() {
    if (isCustomActive()) {
      customLayer.zoom?.onResize?.();
    } else if (state.activeView === "schematic") {
      renderer.resize();
      if (state.needsCanvasFit && els.renderCanvas?.clientWidth > 0) {
        renderer.fitToView();
        state.needsCanvasFit = false;
      }
    } else {
      layerZoomViewer.fit();
      if (els.btnZoomReset) {
        els.btnZoomReset.textContent = `${layerZoomViewer.getZoomPercent()}%`;
      }
    }
  }

  function reset() {
    state.currentJob = null;
    state.groundTruthSummary = null;
    state.cacheBust = null;
    state.layerCatalog = [];
    state.layerSearchQuery = "";
    state.layerSubFilter = "all";
    state.layerShowAllLimit = {};
    state.pendingGhostSrc = null;
    state.pendingGhostFallback = null;
    state.needsCanvasFit = false;
    setLoading(false);
    setError(null);
    if (els.layerSearchInput) els.layerSearchInput.value = "";
    if (els.layerPreviewImg) els.layerPreviewImg.removeAttribute("src");
    parkCanvasControls();
    if (els.stepBanner) {
      els.stepBanner.hidden = true;
      els.stepBanner.innerHTML = "";
    }
    if (els.partsTableBody) els.partsTableBody.innerHTML = "";
    if (els.partsCountSpan) els.partsCountSpan.textContent = "0";
    renderSummaryBar();
    refreshLayerContents();
  }

  function zoomIn() {
    if (isCustomActive()) customLayer.zoom?.zoomIn?.();
    else if (state.activeView === "schematic") renderer.zoomIn();
    else layerZoomViewer.zoomIn();
  }

  function zoomOut() {
    if (isCustomActive()) customLayer.zoom?.zoomOut?.();
    else if (state.activeView === "schematic") renderer.zoomOut();
    else layerZoomViewer.zoomOut();
  }

  function resetZoom() {
    if (isCustomActive()) customLayer.zoom?.resetZoom?.();
    else if (state.activeView === "schematic") renderer.resetZoom();
    else layerZoomViewer.reset100();
  }

  function fit() {
    if (isCustomActive()) customLayer.zoom?.fit?.();
    else if (state.activeView === "schematic") renderer.fitToView();
    else layerZoomViewer.fit();
  }

  // --- INTERNAL EVENT WIRING ---
  if (els.viewModeTabs) {
    const tabBtns = Array.from(els.viewModeTabs.querySelectorAll(".seg-tab"));
    tabBtns.forEach((btn, idx) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.view));
      btn.addEventListener("keydown", (e) => {
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabBtns.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabBtns.length) % tabBtns.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabBtns.length - 1;
        if (nextIdx >= 0) {
          e.preventDefault();
          e.stopPropagation();
          tabBtns[nextIdx].focus();
          setViewMode(tabBtns[nextIdx].dataset.view);
        }
      });
    });
  }

  if (els.layerQuickJump) {
    els.layerQuickJump.querySelectorAll(".lq-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.jump === "all_layers" ? "all" : btn.dataset.jump;
        state.activeInspectorLayer = target;
        state.layerSubFilter = target === "layer_components" ? "components" : "all";
        if (state.activeView !== "schematic") {
          setViewMode(target === "all" ? "schematic" : target);
        } else {
          refreshLayerContents();
        }
      });
    });
  }

  if (els.layerSearchInput) {
    els.layerSearchInput.addEventListener("input", (e) => {
      state.layerSearchQuery = e.target.value || "";
      refreshLayerContents();
    });
  }

  if (els.ghostSlider) {
    els.ghostSlider.addEventListener("input", () => {
      const alpha = parseInt(els.ghostSlider.value, 10) / 100;
      renderer.setGhostOpacity(alpha);
      if (alpha > 0 && state.pendingGhostSrc) {
        const src = state.pendingGhostSrc;
        const fb = state.pendingGhostFallback;
        state.pendingGhostSrc = null;
        state.pendingGhostFallback = null;
        renderer.setGhostImage(src, fb);
      }
    });
  }

  if (els.chkPaperTheme) {
    els.chkPaperTheme.addEventListener("change", () => {
      renderer.lightMode = els.chkPaperTheme.checked;
      renderer.render();
    });
  }

  if (options.wireZoomControls !== false) {
    els.btnZoomOut?.addEventListener("click", () => zoomOut());
    els.btnZoomReset?.addEventListener("click", () => resetZoom());
    els.btnZoomIn?.addEventListener("click", () => zoomIn());
    els.btnZoomFit?.addEventListener("click", () => fit());
  }

  if (els.btnRerun) {
    els.btnRerun.addEventListener("click", () => {
      if (!state.loading) options.onRerun?.();
    });
  }

  if (els.btnRetry) {
    els.btnRetry.addEventListener("click", () => {
      state.retryHandler?.();
    });
  }

  let canvasResizeObserver = null;
  if (typeof ResizeObserver !== "undefined" && els.schematicCanvasWrap) {
    canvasResizeObserver = new ResizeObserver(() => {
      if (
        state.activeView === "schematic" &&
        els.schematicCanvasWrap.clientWidth > 0 &&
        els.schematicCanvasWrap.clientHeight > 0
      ) {
        renderer.resize();
        if (state.needsCanvasFit && state.currentJob?.schematic) {
          renderer.fitToView();
          state.needsCanvasFit = false;
        }
      }
    });
    canvasResizeObserver.observe(els.schematicCanvasWrap);
  }

  // Close step Info popover on outside click or Escape (without dismissing parent dialog)
  const onRootPointerDown = (e) => {
    const openDetails = els.stepBanner?.querySelector(".lv-step-info[open]");
    if (openDetails && !openDetails.contains(e.target)) {
      openDetails.open = false;
    }
  };
  const onRootKeyDown = (e) => {
    if (e.key === "Escape" && closeStepInfoPopover()) {
      e.preventDefault();
      e.stopPropagation();
    }
  };
  rootEl.addEventListener("pointerdown", onRootPointerDown);
  rootEl.addEventListener("keydown", onRootKeyDown);

  return {
    rootEl,
    renderer,
    layerZoomViewer,
    setLibrary,
    setGroundTruthSummary,
    setCustomZoomPercent,
    loadJob,
    setViewMode,
    setLoading,
    setError,
    focusComponentOnCanvas,
    zoomIn,
    zoomOut,
    resetZoom,
    fit,
    resize,
    reset,
    getActiveView: () => state.activeView,
    getState: () => ({
      activeView: state.activeView,
      activeInspectorLayer: state.activeInspectorLayer,
      layerSearchQuery: state.layerSearchQuery,
      layerSubFilter: state.layerSubFilter,
      loading: state.loading,
      hasJob: Boolean(state.currentJob),
      jobId: state.currentJob?.job_id || null,
      catalogCount: state.layerCatalog.length,
    }),
    destroy: () => {
      rootEl.removeEventListener("pointerdown", onRootPointerDown);
      rootEl.removeEventListener("keydown", onRootKeyDown);
      canvasResizeObserver?.disconnect();
      layerZoomViewer?.destroy?.();
    },
  };
}
