/**
 * RetroSchem Workbench Extraction, Upload, Crop Modal & CV Preview Controller
 *
 * Manages built-in sample loading, local GIF/image upload & subcircuit cropping,
 * OpenCV tuning parameters, CV layer preview switching (dock & lightbox), and
 * schematic/layer/ERC payload hydration into the workbench state.
 */

import { api } from "./api.js?v=20261224b";
import { formatResolutionBadge } from "./layered_catalog.js?v=20261224b";

const $ = (id) => document.getElementById(id);

export const CV_LAYER_LABELS = {
  original: "Step 1 · Original Scan",
  preprocessed: "Aux · Binarized",
  vectors: "Aux · Vectors",
  wires: "Aux · Wire Graph Overlay",
  detections: "Step 6 · Labeled Schematic",
  layer_background: "Step 4 · Neural Non-Wire Outlines (Soft-Blocked)",
  layer_text: "Step 2 · Text & OCR (Original Scan)",
  layer_text_removed: "Aux · Text-Masked YOLO Input",
  layer_components: "Step 3 · Components, Pins & Topology",
  layer_lines: "Step 5 · Wire Tracing & Nets",
};

/**
 * Create the Workbench extraction, crop-modal, and CV-preview controller.
 */
export function createWorkbenchExtractController({
  state,
  editor,
  cvZoomViewer,
  cvLightboxZoom,
  cropZoom,
  dockCtrl,
  simCtrl,
  showToast,
  getLayerSrc,
  downloadTextFile,
  safeSlug,
}) {
  function getCVOptions() {
    return {
      threshold_offset: parseInt($("optThreshold").value, 10),
      denoise_strength: parseInt($("optDenoise").value, 10),
      min_wire_length: parseInt($("optMinWire").value, 10),
      gap_bridge: parseInt($("optGapBridge").value, 10),
      auto_deskew: $("optDeskew").checked,
      enable_ocr: $("optOcr").checked,
    };
  }

  function setCVPreviews(previews, meta, gifB64, vectorSummary = null, previewUrls = null) {
    state.previews = previews || {};
    state.previewUrls = previewUrls || {};
    state.meta = meta || null;
    // ALWAYS prefer full native-resolution HTTP URL for Ghost Underlay (zero 2400px downscaling!)
    const ghostSrc = state.previewUrls.original || gifB64 || state.previews.original || null;
    const ghostFallback = gifB64 || state.previews.original || null;
    if (ghostSrc) {
      editor.setGhostImage(ghostSrc, ghostFallback);
    }
    const hasPreview = Boolean(
      getLayerSrc("original") ||
      getLayerSrc("preprocessed") ||
      getLayerSrc("vectors") ||
      getLayerSrc("wires") ||
      getLayerSrc("detections") ||
      getLayerSrc("layer_background") ||
      getLayerSrc("layer_text") ||
      getLayerSrc("layer_components") ||
      getLayerSrc("layer_lines")
    );
    $("dropzoneEmpty").hidden = hasPreview;
    $("previewWrap").hidden = !hasPreview;
    $("cvMetaStrip").hidden = !hasPreview;
    $("cvZoomBar").hidden = !hasPreview;
    $("gifDropZone").classList.toggle("has-preview", hasPreview);
    if (hasPreview) {
      showCVLayer(state.activeLayer);
      const vs = vectorSummary ?? state.vectorSummary;
      const metaParts = [];
      if (meta) {
        metaParts.push(`${meta.format || "GIF"} ${meta.orig_width}×${meta.orig_height}${meta.cropped ? " (crop)" : ""}`);
        metaParts.push(`${meta.components_detected ?? 0} parts`);
        metaParts.push(`${meta.wire_segments_detected ?? 0} wires`);
        metaParts.push(`${meta.ocr_tokens_detected ?? 0} OCR`);
        const ts = meta.tiling_stats;
        if (ts && typeof ts === "object") {
          const active = ts.active_tiles ?? ts.active_count ?? 0;
          const total = ts.total_tiles ?? (active + (ts.skipped_tiles ?? ts.skipped_count ?? 0));
          metaParts.push(`tiled ${active}/${total}`);
        }
        if (Array.isArray(meta.detected_modules) && meta.detected_modules.length) {
          metaParts.push(`${meta.detected_modules.length} mod`);
        }
      }
      if (vs && typeof vs === "object") {
        const totalSegs = vs.total_segments ?? ((vs.wire_segments || 0) + (vs.symbol_segments || 0));
        if (totalSegs > 0) metaParts.push(`${totalSegs} vec`);
        if ((vs.arcs || 0) > 0) metaParts.push(`${vs.arcs} arcs`);
        const shapes = (vs.circles || 0) + (vs.rects || 0) + (vs.triangles || 0);
        if (shapes > 0) metaParts.push(`${shapes} shapes`);
        if ((vs.junctions || 0) > 0) metaParts.push(`${vs.junctions} junc`);
      }
      if (metaParts.length) {
        $("cvMetaStrip").textContent = metaParts.join(" · ");
        $("cvMetaStrip").title = vs && typeof vs === "object"
          ? `Vectors: ${vs.total_segments ?? 0} segs (${vs.wire_segments ?? 0} wire, ${vs.symbol_segments ?? 0} symbol), ` +
            `${vs.arcs ?? 0} arcs, ${vs.circles ?? 0} circles, ${vs.rects ?? 0} rects, ` +
            `${vs.triangles ?? 0} triangles, ${vs.junctions ?? 0} junctions`
          : "";
        if ($("cvLightboxMeta")) $("cvLightboxMeta").textContent = $("cvMetaStrip").textContent;
      }
      if (meta?.quality_warning) {
        $("cvQualityWarnText").textContent = meta.quality_warning;
        $("cvQualityWarn").hidden = false;
      } else {
        $("cvQualityWarn").hidden = true;
      }
    } else {
      showCVLayer(state.activeLayer);
    }
  }

  function showCVLayer(layer, { syncDock = true } = {}) {
    const lbDlg = $("cvZoomDialog");
    if (layer === "all_layers") {
      state.lightboxGalleryMode = true;
      document.querySelectorAll("#cvLightboxTabs .seg-tab").forEach((b) => {
        b.classList.toggle("active", b.dataset.layer === "all_layers");
      });
      if (lbDlg?.open) {
        $("cvZoomTitle").textContent = "CV Layer Inspector — All Steps";
        $("cvLightboxWrap").hidden = true;
        $("cvLightboxZoomToolbar").hidden = true;
        $("cvLightboxGalleryWrap").hidden = false;
        dockCtrl.renderLightboxAllLayersGrid();
      }
      if (syncDock) {
        state.activeDockLayer = "all_layers";
        state.layerSubFilter = "all";
        dockCtrl.renderWorkbenchLayersPane();
      }
      return;
    }

    state.lightboxGalleryMode = false;
    const validLayers = [
      "original",
      "preprocessed",
      "vectors",
      "wires",
      "detections",
      "layer_background",
      "layer_text",
      "layer_text_removed",
      "layer_components",
      "layer_lines",
    ];
    const fallbackOrder = [
      "detections",
      "layer_components",
      "vectors",
      "wires",
      "layer_lines",
      "layer_text_removed",
      "layer_text",
      "layer_background",
      "preprocessed",
      "original",
    ];
    const hasAny = validLayers.some((k) => Boolean(getLayerSrc(k)));
    let target = validLayers.includes(layer) ? layer : "detections";
    if (hasAny && !getLayerSrc(target)) {
      target = fallbackOrder.find((k) => Boolean(getLayerSrc(k))) || target;
    }
    state.activeLayer = target;
    document.querySelectorAll("#cvLayerTabs .seg-tab, #cvLightboxTabs .seg-tab").forEach((b) => {
      const l = b.dataset.layer;
      b.classList.toggle("active", l === target);
      if (l !== "all_layers") {
        b.disabled = hasAny && !getLayerSrc(l);
      }
    });

    if (syncDock) {
      if (["layer_background", "layer_text", "layer_components", "layer_lines", "detections"].includes(target)) {
        if (state.activeDockLayer !== target) {
          state.activeDockLayer = target;
          state.layerSubFilter = target === "layer_components" ? "components" : "all";
        }
        dockCtrl.renderWorkbenchLayersPane();
      } else if (target === "layer_text_removed") {
        state.activeDockLayer = "layer_text";
        state.layerSubFilter = "all";
        dockCtrl.renderWorkbenchLayersPane();
      } else if (target === "wires") {
        state.activeDockLayer = "layer_lines";
        state.layerSubFilter = "all";
        dockCtrl.renderWorkbenchLayersPane();
      }
    }

    const src = getLayerSrc(target) || getLayerSrc("original");
    const fallbackSrc = state.previews[target] || state.previews.original || "";
    if (src) {
      const img = $("cvPreviewImg");
      const sameSrc = img.getAttribute("src") === src && img.complete && img.naturalWidth > 0;
      if (!sameSrc) {
        if (state.meta?.orig_width && state.meta?.orig_height) {
          const badge = $("cvPreviewResBadge");
          if (badge) {
            badge.textContent = `Loading ${state.meta.orig_width}×${state.meta.orig_height}…`;
            badge.hidden = false;
          }
        }
        img.onerror = fallbackSrc && fallbackSrc !== src
          ? () => {
              img.onerror = null;
              img.src = fallbackSrc;
            }
          : null;
        img.src = src;
      } else {
        const badge = $("cvPreviewResBadge");
        if (badge) {
          badge.textContent = formatResolutionBadge(img.naturalWidth, img.naturalHeight, state.meta);
          badge.hidden = false;
        }
      }
      requestAnimationFrame(() => cvZoomViewer.fit());

      if (lbDlg?.open) {
        $("cvLightboxGalleryWrap").hidden = true;
        $("cvLightboxWrap").hidden = false;
        $("cvLightboxZoomToolbar").hidden = false;
        $("cvZoomTitle").textContent = `CV Layer Inspector — ${CV_LAYER_LABELS[target] || target}`;
        const lbImg = $("cvLightboxImg");
        const sameLb = lbImg.getAttribute("src") === src && lbImg.complete && lbImg.naturalWidth > 0;
        if (!sameLb) {
          if (state.meta?.orig_width && state.meta?.orig_height) {
            const lbBadge = $("cvLightboxResBadge");
            if (lbBadge) {
              lbBadge.textContent = `Loading ${state.meta.orig_width}×${state.meta.orig_height}…`;
              lbBadge.hidden = false;
            }
          }
          lbImg.onerror = fallbackSrc && fallbackSrc !== src
            ? () => {
                lbImg.onerror = null;
                lbImg.src = fallbackSrc;
              }
            : null;
          lbImg.src = src;
        } else {
          const lbBadge = $("cvLightboxResBadge");
          if (lbBadge) {
            lbBadge.textContent = formatResolutionBadge(lbImg.naturalWidth, lbImg.naturalHeight, state.meta);
            lbBadge.hidden = false;
          }
        }
        requestAnimationFrame(() => cvLightboxZoom.fit());
      }
    }
  }

  function openCvLightbox(initialLayer = null) {
    const cvZoomDlg = $("cvZoomDialog");
    $("cvLightboxMeta").textContent = $("cvMetaStrip").textContent || "";
    if (initialLayer === "all_layers") {
      cvZoomDlg.showModal();
      showCVLayer("all_layers");
      return;
    }
    const target = initialLayer || state.activeLayer;
    const src = getLayerSrc(target) || getLayerSrc("original");
    if (!src && !state.layerCatalog.length) return;
    cvZoomDlg.showModal();
    showCVLayer(target);
  }

  function applyLoadedPayload(data, sampleId) {
    state.vectorSvg = data.vector_svg || null;
    state.vectorSummary = data.vector_summary || null;
    const btnSvg = $("btnDownloadVectorSvg");
    if (btnSvg) btnSvg.hidden = !state.vectorSvg;

    editor.setSchematic(data.schematic, { fit: true });
    dockCtrl.renderOcrTokens(data.ocr_tokens || []);
    state.erc = data.erc || null;
    state.layerCatalog = dockCtrl.buildWorkbenchDetectionCatalog(data);
    state.layerSearchQuery = "";
    state.layerSubFilter = "all";
    state.layerShowAllLimit = {};
    if ($("wbLayerSearchInput")) $("wbLayerSearchInput").value = "";

    setCVPreviews(data.previews, data.meta, data.gif_b64, state.vectorSummary, data.preview_urls);
    if (!state.fullImageDataUrl && data.preview_urls?.original) {
      state.fullImageDataUrl = data.preview_urls.original;
    }
    dockCtrl.renderWorkbenchLayersPane();
    state.ascText = data.asc || "";
    state.cirText = data.cir || "";
    simCtrl.resetSim();
    dockCtrl.renderErc(data.erc);
    dockCtrl.renderCodePreview();
    dockCtrl.renderInspector(null);

    // Pick default probes if none set
    simCtrl.applyDefaultProbes(data.erc?.nets, sampleId);
  }

  async function loadSample(sampleId, mode = "cv", autoSim = false) {
    state.currentSampleId = sampleId;
    state.uploadedFile = null;
    if (state._fullImageObjectUrl) {
      URL.revokeObjectURL(state._fullImageObjectUrl);
      state._fullImageObjectUrl = null;
    }
    state.fullImageDataUrl = null;
    state.activeLayer = mode === "reference" ? "original" : "detections";
    const opts = getCVOptions();

    showToast(mode === "cv" ? "Running local OpenCV + RapidOCR on vintage GIF..." : "Loading verified vintage schematic & GIF...");
    let data;
    try {
      data = await api.workbench.loadSample(sampleId, {
        mode,
        threshold_offset: opts.threshold_offset,
        denoise_strength: opts.denoise_strength,
        min_wire_length: opts.min_wire_length,
        gap_bridge: opts.gap_bridge,
        auto_deskew: opts.auto_deskew,
        enable_ocr: opts.enable_ocr,
      });
    } catch {
      showToast("Failed to load sample circuit.");
      return;
    }
    applyLoadedPayload(data, sampleId);
    $("btnReExtract").disabled = false;
    $("btnDownloadSampleGif").hidden = false;
    $("btnDownloadSampleGif").href = api.workbench.sampleGifUrl(sampleId);
    $("btnDownloadSampleGif").download = `${sampleId}.gif`;

    simCtrl.setRecommendedProbes(data.recommended_probes, data.tran_stop_ms);
    if (autoSim) {
      await simCtrl.runSimulation();
    } else {
      simCtrl.renderProbeChips();
      editor.setOverlays({ activeProbes: state.activeProbes, probeColors: state.probeColors });
      showToast(
        mode === "cv"
          ? `Local CV extracted ${data.meta.components_detected} components & ${data.meta.wire_segments_detected} wires from GIF! Use Ghost GIF underlay to fine-tune.`
          : `Loaded ${data.schematic.title}.`
      );
    }
  }

  async function uploadAndExtractFile(file, cropRect = null) {
    state.uploadedFile = file;
    state.currentSampleId = null;
    state.activeCrop = cropRect;
    $("btnDownloadSampleGif").hidden = true;
    $("btnReExtract").disabled = false;
    $("btnCropSubcircuit").disabled = false;
    $("btnClearCrop").hidden = !cropRect;

    if (!cropRect) {
      if (state._fullImageObjectUrl) {
        URL.revokeObjectURL(state._fullImageObjectUrl);
      }
      state._fullImageObjectUrl = URL.createObjectURL(file);
      state.fullImageDataUrl = state._fullImageObjectUrl;
    }

    const opts = getCVOptions();

    showToast(cropRect ? `Extracting cropped subcircuit from ${file.name}...` : `Running local OpenCV + OCR on ${file.name}...`);
    let data;
    try {
      data = await api.workbench.extract(file, { options: opts, crop: cropRect });
    } catch (err) {
      showToast(err?.message || "Extraction failed.");
      return;
    }
    applyLoadedPayload(data, null);
    showToast(
      `Extracted ${data.meta.components_detected} components, ${data.meta.wire_segments_detected} wires (${data.meta.ocr_tokens_detected} OCR tokens).`
    );
  }

  function wireEvents() {
    $("btnLoadSampleCV").addEventListener("click", () => {
      const sid = $("sampleSelect").value;
      if (sid) loadSample(sid, "cv", false);
    });

    $("btnLoadSampleRef").addEventListener("click", () => {
      const sid = $("sampleSelect").value;
      if (sid) loadSample(sid, "reference", true);
    });

    $("gifFileInput").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) uploadAndExtractFile(file);
      e.target.value = "";
    });

    const dropZone = $("gifDropZone");
    dropZone.addEventListener("click", () => {
      if (!$("dropzoneEmpty").hidden) {
        $("gifFileInput").click();
      }
    });
    dropZone.addEventListener("keydown", (e) => {
      if (!$("dropzoneEmpty").hidden && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        $("gifFileInput").click();
      }
    });
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) uploadAndExtractFile(file);
    });

    document.querySelectorAll("#cvLayerTabs .seg-tab, #cvLightboxTabs .seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => showCVLayer(btn.dataset.layer));
    });

    const cvZoomDlg = $("cvZoomDialog");
    $("btnCvAllLayers").addEventListener("click", () => openCvLightbox("all_layers"));
    $("btnOpenAllLayersModal").addEventListener("click", () => openCvLightbox("all_layers"));
    $("btnCvExpand").addEventListener("click", () => openCvLightbox());
    $("btnCloseCvZoom").addEventListener("click", () => cvZoomDlg.close());
    $("btnDoneCvZoom").addEventListener("click", () => cvZoomDlg.close());
    cvZoomDlg.addEventListener("click", (e) => {
      if (e.target === cvZoomDlg) cvZoomDlg.close();
    });

    $("btnDownloadVectorSvg").addEventListener("click", () => {
      if (!state.vectorSvg) return;
      const slug = safeSlug(editor.schematic.title || state.currentSampleId);
      downloadTextFile(`${slug}_vectors.svg`, state.vectorSvg, "image/svg+xml;charset=utf-8");
      showToast(`Saved ${slug}_vectors.svg!`);
    });

    [
      ["optThreshold", "outThreshold"],
      ["optDenoise", "outDenoise"],
      ["optMinWire", "outMinWire"],
      ["optGapBridge", "outGapBridge"],
    ].forEach(([inpId, outId]) => {
      $(inpId).addEventListener("input", (e) => {
        $(outId).textContent = e.target.value;
      });
    });

    $("btnReExtract").addEventListener("click", () => {
      if (state.uploadedFile) {
        uploadAndExtractFile(state.uploadedFile, state.activeCrop);
      } else if (state.currentSampleId) {
        loadSample(state.currentSampleId, "cv", false);
      }
    });

    // Interactive Subcircuit Region Cropper Modal open/close/apply
    const cropDlg = $("cropDialog");
    $("btnCropSubcircuit").addEventListener("click", () => {
      const cropSrc = state.fullImageDataUrl || getLayerSrc("original");
      if (!state.uploadedFile || !cropSrc) return;
      $("btnApplyCrop").disabled = true;
      $("cropDimsLabel").textContent = "Drag on image to select a subcircuit block";
      const img = new Image();
      img.onload = () => {
        $("cropDimsLabel").textContent = `Full sheet: ${img.naturalWidth}×${img.naturalHeight} px · Full Scale — drag to select a subcircuit block`;
        cropDlg.showModal();
        requestAnimationFrame(() => cropZoom.setImage(img));
      };
      img.src = cropSrc;
    });

    $("btnCloseCrop").onclick = () => cropDlg.close();
    $("btnCancelCrop").onclick = () => cropDlg.close();
    cropDlg.addEventListener("click", (e) => {
      if (e.target === cropDlg) cropDlg.close();
    });
    $("btnApplyCrop").onclick = () => {
      const norm = cropZoom.getSelection();
      if (!norm || !state.uploadedFile) return;
      cropDlg.close();
      uploadAndExtractFile(state.uploadedFile, norm);
    };
    $("btnClearCrop").addEventListener("click", () => {
      if (state.uploadedFile) uploadAndExtractFile(state.uploadedFile, null);
    });
  }

  return {
    getCVOptions,
    setCVPreviews,
    showCVLayer,
    openCvLightbox,
    loadSample,
    uploadAndExtractFile,
    applyLoadedPayload,
    wireEvents,
  };
}
