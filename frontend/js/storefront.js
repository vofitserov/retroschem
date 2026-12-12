/**
 * RetroSchem Storefront Controller:
 * Upload schematic image -> Archive for future training -> Render converted schematic
 * interactively -> $1.00 payment checkout -> Server-gated multi-format downloads.
 */

import { SchematicEditor } from "./canvas.js";
import { CropZoomController, ImageZoomViewer } from "./zoom_viewer.js";

const $ = (id) => document.getElementById(id);

const state = {
  symbolLib: {},
  selectedFile: null,
  selectedFileDataUrl: null,
  selectedFileObjectUrl: null,
  activeCrop: null, // { x, y, w, h } normalized
  currentJob: null,
  activeView: "schematic",
  paymentMode: "demo",
  pendingOrderId: null,
  pendingGhostSrc: null,
  pendingGhostFallback: null,
  tokensByJob: loadSavedTokens(),
};

function loadSavedTokens() {
  try {
    return JSON.parse(localStorage.getItem("retroschem_paid_tokens") || "{}");
  } catch {
    return {};
  }
}

function saveToken(jobId, token) {
  if (!jobId || !token) return;
  state.tokensByJob[jobId] = token;
  try {
    localStorage.setItem("retroschem_paid_tokens", JSON.stringify(state.tokensByJob));
  } catch {
    // Ignore storage quota issues
  }
}

let toastTimer = null;
function showToast(msg, ms = 3400) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, ms);
}

function formatResolutionBadge(nw, nh, meta) {
  if (!nw || !nh) return "";
  const ow = meta?.orig_width || 0;
  const oh = meta?.orig_height || 0;
  if (ow > 0 && oh > 0) {
    if (nw >= ow && nh >= oh) {
      if (nw === ow && nh === oh) return `${nw}×${nh} · Full Scale`;
      const ratio = Math.max(nw / ow, nh / oh);
      return ratio >= 1.05 ? `${nw}×${nh} · ${ratio.toFixed(1)}× Scale` : `${nw}×${nh} · Full Scale`;
    }
    const pct = Math.max(1, Math.round((nw / ow) * 100));
    return `${nw}×${nh} · ${pct}%`;
  }
  return `${nw}×${nh} · Full Scale`;
}

function getJobLayerUrl(job, layer) {
  if (!job) return "";
  return job.preview_urls?.[layer] || job.previews?.[layer] || "";
}

function getJobOriginalUrl(job) {
  if (!job) return null;
  return job.preview_urls?.original || job.gif_b64 || job.previews?.original || null;
}

// Interactive Schematic Renderer (read-only pan/zoom inspection using canvas.js)
const renderer = new SchematicEditor($("renderCanvas"), {
  onSelect: (sel) => {
    if (!sel || sel.kind !== "comp" || !state.currentJob?.schematic) return;
    const comp = state.currentJob.schematic.components.find((c) => c.id === sel.id);
    if (comp) {
      const icPins = Array.isArray(comp.annotations?.ic_pins) ? comp.annotations.ic_pins : [];
      const pinStr = icPins.length
        ? ` · Pins (${icPins.length}): ${icPins.map((q) => q.pin + (q.net && q.net !== "NC" ? `→${q.net}` : (q.connected === false ? "(NC)" : ""))).join(", ")}`
        : "";
      $("hudHoverInfo").textContent =
        `Selected: ${comp.refdes} (${comp.type.toUpperCase()}) · Value: ${comp.value}${comp.part_number ? ` · Part: ${comp.part_number}` : ""}${pinStr} · Conf: ${Math.round((comp.confidence || 0) * 100)}%`;
    }
  },
  onHover: (gx, gy, net) => {
    $("hudGridCoords").textContent = net ? `(${gx}, ${gy}) · Net ${net}` : `(${gx}, ${gy})`;
  },
  onZoomChange: (pct) => {
    if (state.activeView === "schematic") {
      $("btnViewerZoomReset").textContent = `${pct}%`;
    }
  },
  onGhostLoad: (nw, nh) => {
    const pill = $("hudGhostRes");
    if (nw > 0 && nh > 0) {
      pill.textContent = `Ghost: ${formatResolutionBadge(nw, nh, state.currentJob?.meta)}`;
      pill.hidden = false;
    } else {
      pill.hidden = true;
    }
  },
});

// GPU-accelerated Pan & Zoom Viewer for Raster CV/Vision Layers (Detections, Wires, Original)
const layerZoomViewer = new ImageZoomViewer($("imageLayerWrap"), $("layerPreviewImg"), {
  onZoomChange: (pct) => {
    if (state.activeView !== "schematic") {
      $("btnViewerZoomReset").textContent = `${pct}%`;
    }
  },
  onImageLoad: (nw, nh) => {
    const badge = $("layerResolutionBadge");
    if (nw > 0 && nh > 0) {
      badge.textContent = formatResolutionBadge(nw, nh, state.currentJob?.meta);
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  },
});

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Request failed (${res.status})`);
  }
  return data;
}

// --- FILE SELECTION ---
function handleSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  state.activeCrop = null;
  $("uploadFileName").textContent = file.name;
  const kb = Math.max(1, Math.round(file.size / 1024));
  $("uploadFileInfo").textContent = `${kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb} KB`} · Ready to convert & store`;
  $("uploadIdle").hidden = true;
  $("uploadSelected").hidden = false;
  $("btnConvertNow").disabled = false;

  if (state.selectedFileObjectUrl) {
    URL.revokeObjectURL(state.selectedFileObjectUrl);
    state.selectedFileObjectUrl = null;
  }
  const objUrl = URL.createObjectURL(file);
  state.selectedFileObjectUrl = objUrl;
  state.selectedFileDataUrl = objUrl;
  $("uploadThumb").src = objUrl;
}

function setConverting(busy, message = "Running YOLOv11n-pose ONNX + deterministic wire tracer…") {
  $("convertProgress").hidden = !busy;
  $("convertProgressText").textContent = message;
  $("btnConvertNow").disabled = busy || !state.selectedFile;
  document.querySelectorAll(".chip-btn[data-demo]").forEach((b) => {
    b.disabled = busy;
  });
}

// --- UPLOAD & CONVERT ---
async function uploadAndConvert(crop = null) {
  if (!state.selectedFile) return;
  setConverting(true, crop ? "Converting cropped subcircuit with YOLOv11n-pose…" : "Uploading, archiving for training, and converting schematic…");
  try {
    const fd = new FormData();
    fd.append("file", state.selectedFile);
    fd.append("store_for_training", $("chkStoreTraining").checked ? "true" : "false");
    if (crop) {
      fd.append("crop_x", String(crop.x));
      fd.append("crop_y", String(crop.y));
      fd.append("crop_w", String(crop.w));
      fd.append("crop_h", String(crop.h));
    }
    const job = await apiJson("/api/jobs/upload", { method: "POST", body: fd });
    renderJob(job);
    await refreshStoreStats();
    showToast(`Converted ${job.schematic?.components?.length ?? 0} components & saved to training archive (#${job.job_id})`);
  } catch (err) {
    showToast(`Conversion error: ${err.message}`, 4500);
  } finally {
    setConverting(false);
  }
}

async function runDemoTile(tileId) {
  const demoMsg = tileId === "full_sx550_hires"
    ? "Running auto-scaled tiled YOLOv11n-pose + boundary-portal wire stitching on full 9527×6806 Pioneer SX-550…"
    : `Running live YOLOv11n-pose + graph tracer on ${tileId}…`;
  setConverting(true, demoMsg);
  try {
    const storeFlag = $("chkStoreTraining").checked ? "true" : "false";
    const job = await apiJson(`/api/jobs/demo/${encodeURIComponent(tileId)}?store_for_training=${storeFlag}`, {
      method: "POST",
    });
    state.selectedFile = null;
    state.selectedFileDataUrl = getJobOriginalUrl(job);
    renderJob(job);
    await refreshStoreStats();
    showToast(`Demo converted (${job.schematic?.components?.length ?? 0} components) & stored for training`);
  } catch (err) {
    showToast(`Demo error: ${err.message}`, 4500);
  } finally {
    setConverting(false);
  }
}

async function loadExistingJob(jobId, sessionId = null) {
  try {
    const params = new URLSearchParams();
    if (sessionId) params.set("session_id", sessionId);
    const savedTok = state.tokensByJob[jobId];
    if (savedTok) params.set("token", savedTok);
    const qs = params.toString() ? `?${params.toString()}` : "";
    const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}${qs}`);
    if (job.paid && job.download_token) {
      saveToken(job.job_id, job.download_token);
    }
    state.selectedFileDataUrl = getJobOriginalUrl(job);
    renderJob(job);
    if (sessionId && job.paid) {
      showToast("Payment verified ($1.00) — all schematic download formats are unlocked!");
      window.history.replaceState({}, "", `/?job_id=${encodeURIComponent(job.job_id)}`);
    }
  } catch (err) {
    showToast(`Could not load job: ${err.message}`, 4000);
  }
}

// --- RENDER CONVERTED SCHEMATIC & PAYWALL STATE ---
function renderJob(job) {
  const isNewJob = state.currentJob?.job_id !== job.job_id;
  state.currentJob = job;
  if (isNewJob) {
    // Always land on the instant vector Schematic Canvas for a newly opened job so
    // heavy full-res raster layers (detections/wires) are only fetched when clicked.
    state.activeView = "schematic";
    const layerImg = $("layerPreviewImg");
    if (layerImg) layerImg.removeAttribute("src");
  }
  state.paymentMode = job.payment_mode || state.paymentMode;
  if (job.paid && job.download_token) {
    saveToken(job.job_id, job.download_token);
  }

  $("resultStage").hidden = false;
  $("resultTitle").textContent = job.title || job.filename;

  const meta = job.meta || {};
  const erc = job.erc || {};
  const comps = job.schematic?.components || [];
  const modelLabel = meta.vision_model_active
    ? `${meta.vision_model_name || "YOLOv11n-pose ONNX"} + Graph Tracer`
    : "Deterministic Vector + Graph Tracer";
  const subParts = [
    job.filename,
    `${meta.orig_width || "?"}×${meta.orig_height || "?"}px`,
    `Engine: ${modelLabel}`,
  ];
  const ts = meta.tiling_stats;
  const modules = Array.isArray(meta.detected_modules) ? meta.detected_modules : [];
  if (ts && typeof ts === "object") {
    const activeTiles = ts.active_tiles ?? ts.active_count ?? 0;
    const skippedTiles = ts.skipped_tiles ?? ts.skipped_count ?? 0;
    const totalTiles = ts.total_tiles ?? (activeTiles + skippedTiles);
    const tileBits = [`Tiled ${activeTiles}/${totalTiles} tiles`];
    if (skippedTiles > 0) tileBits.push(`${skippedTiles} skipped`);
    if (ts.tile_size) tileBits.push(`${ts.tile_size}px window`);
    if (ts.stitched_nets != null) tileBits.push(`${ts.stitched_nets} stitched nets`);
    if (ts.elapsed_ms != null) tileBits.push(`${(ts.elapsed_ms / 1000).toFixed(1)}s`);
    subParts.push(tileBits.join(" · "));

    const badgeBits = [`Full-Sheet Tiled · ${activeTiles}/${totalTiles} active`];
    if (modules.length) badgeBits.push(`${modules.length} modules`);
    $("badgeTilingSummary").textContent = badgeBits.join(" · ");
    $("badgeTilingSummary").hidden = false;
  } else {
    $("badgeTilingSummary").hidden = true;
  }
  $("resultSubline").textContent = subParts.join(" · ");

  // Badges
  const trStored = Boolean(job.training_archive?.stored);
  $("badgeTrainingStored").textContent = trStored
    ? `Stored for Training · #${job.job_id}`
    : `Converted · #${job.job_id}`;
  $("badgeTrainingStored").className = `status-badge ${trStored ? "badge-teal" : "badge-neutral"}`;

  if (job.paid) {
    $("badgePaymentState").textContent = "Paid $1.00 · Downloads Unlocked";
    $("badgePaymentState").className = "status-badge badge-green";
  } else {
    $("badgePaymentState").textContent = `Preview Mode · ${job.price_display || "$1.00"} to Download`;
    $("badgePaymentState").className = "status-badge badge-amber";
  }

  if (erc.error_count > 0) {
    $("badgeErcState").textContent = `ERC: ${erc.error_count} Err / ${erc.warning_count} Warn`;
    $("badgeErcState").className = "status-badge badge-red";
  } else if (erc.warning_count > 0) {
    $("badgeErcState").textContent = `ERC: ${erc.warning_count} Warning(s)`;
    $("badgeErcState").className = "status-badge badge-amber";
  } else {
    $("badgeErcState").textContent = "ERC: PASS";
    $("badgeErcState").className = "status-badge badge-green";
  }

  // Metrics strip
  $("mComps").textContent = String(comps.length);
  $("mNets").textContent = String(erc.node_count ?? 0);
  $("mJunctions").textContent = String(meta.vision_junctions ?? meta.junctions_detected ?? 0);
  $("mCrossings").textContent = String(meta.vision_crossings ?? 0);
  $("mArchiveId").textContent = `#${job.job_id}`;

  // Training confirmation card
  $("trArchiveId").textContent = job.job_id;
  $("trPath").textContent = job.training_archive?.storage_path || `data/training_store/${job.job_id}`;
  $("trLabels").textContent = `${job.training_archive?.yolo_label_count ?? 0} YOLO pose labels`;
  $("trHash").textContent = job.training_archive?.sha256_short || "—";

  // Interactive Schematic Canvas (ALWAYS load maximum-scale native Ghost Underlay when Ghost opacity > 0!)
  if (job.schematic) {
    renderer.setLibrary(state.symbolLib);
    const ghostAlpha = parseInt($("ghostSlider").value, 10) / 100;
    const ghostPrimary = getJobOriginalUrl(job);
    const ghostFallback = job.gif_b64 || job.previews?.original || null;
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
    renderer.setOverlays({ erc });
    renderer.setSchematic(job.schematic, { fit: true });
    requestAnimationFrame(() => {
      renderer.resize();
      renderer.fitToView();
    });
  }

  setViewMode(state.activeView);
  renderPartsTable(comps);
  renderDownloadPanel(job);
  $("btnCropActive").hidden = !state.selectedFile;

  $("resultStage").scrollIntoView({ behavior: "smooth", block: "start" });
}

function setViewMode(mode) {
  state.activeView = mode;
  document.querySelectorAll("#viewModeTabs .seg-tab").forEach((btn) => {
    const active = btn.dataset.view === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  const isCanvas = mode === "schematic";
  $("schematicCanvasWrap").hidden = !isCanvas;
  $("canvasControls").hidden = !isCanvas;
  $("imageLayerWrap").hidden = isCanvas;

  if (isCanvas) {
    $("btnViewerZoomReset").textContent = `${renderer.getZoomPercent()}%`;
    requestAnimationFrame(() => {
      renderer.resize();
      renderer.fitToView();
    });
  } else if (state.currentJob && (state.currentJob.preview_urls || state.currentJob.previews)) {
    const src =
      getJobLayerUrl(state.currentJob, mode) ||
      getJobLayerUrl(state.currentJob, "detections") ||
      getJobLayerUrl(state.currentJob, "original") ||
      "";
    const fallbackSrc =
      state.currentJob.previews?.[mode] ||
      state.currentJob.previews?.detections ||
      state.currentJob.previews?.original ||
      "";
    const img = $("layerPreviewImg");
    const badge = $("layerResolutionBadge");
    const sameSrc = img.getAttribute("src") === src && img.complete && img.naturalWidth > 0;
    $("layerLegend").hidden = mode === "original";
    if (!sameSrc) {
      if (state.currentJob.meta?.orig_width && state.currentJob.meta?.orig_height) {
        badge.textContent = `Loading ${state.currentJob.meta.orig_width}×${state.currentJob.meta.orig_height}…`;
        badge.hidden = false;
      }
      img.onerror = fallbackSrc && fallbackSrc !== src
        ? () => {
            img.onerror = null;
            img.src = fallbackSrc;
          }
        : null;
      img.src = src;
    } else {
      badge.textContent = formatResolutionBadge(img.naturalWidth, img.naturalHeight, state.currentJob.meta);
      badge.hidden = false;
    }
    requestAnimationFrame(() => {
      layerZoomViewer.fit();
      $("btnViewerZoomReset").textContent = `${layerZoomViewer.getZoomPercent()}%`;
    });
  }
}

function renderPartsTable(comps) {
  $("partsCountSpan").textContent = String(comps.length);
  const tbody = $("partsTableBody");
  tbody.innerHTML = "";
  if (!comps.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-cell">No components detected.</td></tr>';
    return;
  }
  for (const c of comps) {
    const tr = document.createElement("tr");
    const valPart = c.part_number && c.part_number !== c.value
      ? `${c.value} (${c.part_number})`
      : (c.part_number || c.value || "—");
    const icPins = Array.isArray(c.annotations?.ic_pins) ? c.annotations.ic_pins : [];
    const pinSummaryHtml = icPins.length
      ? (() => {
          const pinNums = icPins.map((q) => q.pin).join(",");
          const tooltip = icPins
            .map((q) => `Pin ${q.pin} (${q.side}): ${q.net || (q.connected === false ? "NC" : "—")}${q.voltage ? ` [${q.voltage}]` : ""}`)
            .join("\n");
          return `<div class="muted" style="font-size:11px;margin-top:2px" title="${escapeHtml(tooltip)}">Pins (${icPins.length}): ${escapeHtml(pinNums)}</div>`;
        })()
      : "";
    const confPct = `${Math.round((c.confidence ?? 0) * 100)}%`;
    tr.innerHTML = `
      <td class="mono"><strong>${escapeHtml(c.refdes)}</strong></td>
      <td>${escapeHtml(c.type.toUpperCase())}</td>
      <td class="mono">${escapeHtml(valPart)}${pinSummaryHtml}</td>
      <td class="mono">${escapeHtml(c.rotation || "R0")}</td>
      <td>${escapeHtml(confPct)}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderDownloadPanel(job) {
  const paid = Boolean(job.paid && job.download_token);
  $("lockedCtaBlock").hidden = paid;
  $("unlockedBanner").hidden = !paid;

  if (paid) {
    $("unlockedSubtext").textContent =
      `Order verified (${job.payment_provider === "stripe" ? "Stripe" : "Test Checkout"}) · Click any format below to download.`;
  } else {
    $("checkoutModeHint").textContent =
      job.payment_mode === "stripe"
        ? "Powered by Stripe Checkout · $1.00 USD one-time payment"
        : "Test Checkout Mode active locally · Set STRIPE_SECRET_KEY for live Stripe";
  }

  const list = $("downloadFormatList");
  list.innerHTML = "";
  const opts = job.download_options || [];
  for (const opt of opts) {
    const li = document.createElement("li");
    li.className = "format-row";

    const info = document.createElement("div");
    info.className = "format-info";
    info.innerHTML = `<strong>${escapeHtml(opt.label)}</strong><small>${escapeHtml(opt.description)}</small>`;
    li.appendChild(info);

    if (paid && opt.url) {
      const a = document.createElement("a");
      a.className = opt.format === "zip" ? "btn btn-success btn-xs" : "btn btn-secondary btn-xs";
      a.href = opt.url;
      a.download = "";
      a.textContent = opt.format === "zip" ? "Download ZIP" : `Download ${opt.ext}`;
      li.appendChild(a);
    } else {
      const lockBtn = document.createElement("button");
      lockBtn.type = "button";
      lockBtn.className = "lock-pill";
      lockBtn.innerHTML = "&#128274; $1";
      lockBtn.title = "Unlock all schematic download formats for $1.00";
      lockBtn.addEventListener("click", () => startCheckoutFlow());
      li.appendChild(lockBtn);
    }
    list.appendChild(li);
  }
}

// --- $1.00 PAYMENT FLOW ---
async function startCheckoutFlow() {
  const job = state.currentJob;
  if (!job) return;
  $("checkoutError").hidden = true;

  try {
    const session = await apiJson(`/api/jobs/${encodeURIComponent(job.job_id)}/checkout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });

    if (session.already_paid && session.download_token) {
      saveToken(job.job_id, session.download_token);
      await loadExistingJob(job.job_id);
      return;
    }

    if (session.mode === "stripe" && session.checkout_url) {
      // Redirect cleanly to Stripe's hosted $1.00 Checkout page
      window.location.href = session.checkout_url;
      return;
    }

    // Local Test Checkout Modal
    state.pendingOrderId = session.order_id;
    $("chkItemTitle").textContent = `${job.title || job.filename} — All 5 Formats`;
    $("demoModeNotice").hidden = false;
    $("checkoutDialog").showModal();
  } catch (err) {
    showToast(`Checkout error: ${err.message}`, 4500);
  }
}

async function confirmLocalPayment(event) {
  event.preventDefault();
  const job = state.currentJob;
  if (!job) return;

  const email = $("chkEmail").value.trim() || null;
  $("checkoutError").hidden = true;
  $("btnConfirmPay").disabled = true;
  $("btnConfirmPay").textContent = "Processing $1.00…";

  try {
    const updatedJob = await apiJson(`/api/jobs/${encodeURIComponent(job.job_id)}/checkout/confirm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        order_id: state.pendingOrderId,
        buyer_email: email,
      }),
    });
    if (updatedJob.download_token) {
      saveToken(updatedJob.job_id, updatedJob.download_token);
    }
    $("checkoutDialog").close();
    renderJob(updatedJob);
    await refreshStoreStats();
    showToast("Payment complete ($1.00) — all 5 schematic download formats are now unlocked!");
  } catch (err) {
    $("checkoutError").textContent = err.message;
    $("checkoutError").hidden = false;
  } finally {
    $("btnConfirmPay").disabled = false;
    $("btnConfirmPay").textContent = "Pay $1.00 & Unlock Downloads";
  }
}

// --- TRAINING ARCHIVE STATS ---
async function refreshStoreStats() {
  try {
    const stats = await apiJson("/api/store/stats?limit=25");
    state.paymentMode = stats.payment_mode || "demo";
    $("statTrainingCount").textContent = String(stats.training_samples ?? 0);
    $("totUploads").textContent = String(stats.total_uploads ?? 0);
    $("totTraining").textContent = String(stats.training_samples ?? 0);
    $("totSymbols").textContent = String(stats.total_labeled_symbols ?? 0);
    $("totPaid").textContent = String(stats.paid_downloads ?? 0);

    const modePill = $("paymentModePill");
    if (state.paymentMode === "stripe") {
      modePill.textContent = "Stripe Live · $1.00";
      modePill.className = "pill-mode live";
    } else {
      modePill.textContent = "Test Checkout · $1.00";
      modePill.className = "pill-mode demo";
    }

    const tbody = $("archiveTableBody");
    tbody.innerHTML = "";
    const items = stats.items || [];
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No schematics uploaded yet. Drop an image above or try a Pioneer SX-550 demo tile.</td></tr>';
      return;
    }

    for (const item of items) {
      const tr = document.createElement("tr");
      const trBadge = item.stored_for_training
        ? `<span class="status-badge badge-teal">Archived (${item.yolo_label_count} labels)</span>`
        : '<span class="status-badge badge-neutral">Not archived</span>';
      const payBadge = item.paid
        ? '<span class="status-badge badge-green">Paid $1.00</span>'
        : '<span class="status-badge badge-amber">Locked ($1)</span>';

      tr.innerHTML = `
        <td><strong>${escapeHtml(item.title)}</strong><div class="muted" style="font-size:11px">${escapeHtml(item.filename)} · <span class="mono">#${escapeHtml(item.job_id)}</span></div></td>
        <td class="mono">${escapeHtml(item.dimensions)}</td>
        <td>${item.components_count} parts · ${item.nets_count} nets</td>
        <td>${trBadge}</td>
        <td>${payBadge}</td>
        <td><button type="button" class="btn btn-ghost btn-xs" data-open-job="${escapeHtml(item.job_id)}">Open</button></td>
      `;
      tr.querySelector("[data-open-job]").addEventListener("click", () => loadExistingJob(item.job_id));
      tbody.appendChild(tr);
    }
  } catch (err) {
    console.error("Failed loading store stats:", err);
  }
}

// --- CROP DIALOG (ZOOMABLE & PANNABLE) ---
let cropImg = null;
let cropZoom = null;

function openCropModal() {
  const cropSrc = state.selectedFileDataUrl || getJobOriginalUrl(state.currentJob);
  if (!cropSrc) return;
  const img = new Image();
  img.onload = () => {
    cropImg = img;
    $("btnApplyCrop").disabled = true;
    $("cropDimsLabel").textContent = `Full image: ${img.naturalWidth}×${img.naturalHeight}px · Full Scale — drag to crop a stage`;
    $("cropDialog").showModal();
    requestAnimationFrame(() => {
      cropZoom?.setImage(img);
    });
  };
  img.src = cropSrc;
}

function setupCropInteractions() {
  cropZoom = new CropZoomController($("cropCanvas"), {
    strokeColor: "#2dd4bf",
    minPixelSpan: 24,
    onZoomChange: (pct) => {
      $("btnCropZoomReset").textContent = `${pct}%`;
    },
    onModeChange: (isPan) => {
      const btn = $("btnCropPanMode");
      btn.classList.toggle("active", isPan);
      btn.setAttribute("aria-pressed", isPan ? "true" : "false");
    },
    onSelectionChange: (validRect, img, rawRect) => {
      if (rawRect && img) {
        const nw = img.naturalWidth || img.width;
        const nh = img.naturalHeight || img.height;
        const pw = Math.round(rawRect.w * nw);
        const ph = Math.round(rawRect.h * nh);
        $("cropDimsLabel").textContent = `Selected: ${pw}×${ph}px`;
      } else if (img) {
        $("cropDimsLabel").textContent = `Full image: ${img.naturalWidth}×${img.naturalHeight}px — drag to crop a stage`;
      }
      $("btnApplyCrop").disabled = !validRect;
    },
  });

  $("btnCropPanMode").addEventListener("click", () => cropZoom.togglePanMode());
  $("btnCropZoomOut").addEventListener("click", () => cropZoom.zoomOut());
  $("btnCropZoomReset").addEventListener("click", () => cropZoom.reset100());
  $("btnCropZoomIn").addEventListener("click", () => cropZoom.zoomIn());
  $("btnCropZoomFit").addEventListener("click", () => cropZoom.fit());

  $("btnCloseCrop").addEventListener("click", () => $("cropDialog").close());
  $("btnCancelCrop").addEventListener("click", () => $("cropDialog").close());
  $("btnApplyCrop").addEventListener("click", async () => {
    const sel = cropZoom.getSelection();
    if (!sel) return;
    $("cropDialog").close();
    await uploadAndConvert(sel);
  });
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// --- EVENT WIRING & BOOTSTRAP ---
function wireEvents() {
  const drop = $("uploadDropZone");
  const input = $("schematicFileInput");

  drop.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    input.click();
  });
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("dragover");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleSelectedFile(file);
  });

  input.addEventListener("change", () => {
    if (input.files?.[0]) handleSelectedFile(input.files[0]);
  });

  $("btnChangeFile").addEventListener("click", (e) => {
    e.stopPropagation();
    input.value = "";
    input.click();
  });
  $("btnOpenCrop").addEventListener("click", (e) => {
    e.stopPropagation();
    openCropModal();
  });
  $("btnCropActive").addEventListener("click", () => openCropModal());
  $("btnNewUpload").addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    input.value = "";
    input.click();
  });
  $("btnConvertNow").addEventListener("click", () => uploadAndConvert(null));

  document.querySelectorAll(".chip-btn[data-demo]").forEach((btn) => {
    btn.addEventListener("click", () => runDemoTile(btn.dataset.demo));
  });

  document.querySelectorAll("#viewModeTabs .seg-tab").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  $("ghostSlider").addEventListener("input", () => {
    const alpha = parseInt($("ghostSlider").value, 10) / 100;
    renderer.setGhostOpacity(alpha);
    if (alpha > 0 && state.pendingGhostSrc) {
      const src = state.pendingGhostSrc;
      const fb = state.pendingGhostFallback;
      state.pendingGhostSrc = null;
      state.pendingGhostFallback = null;
      renderer.setGhostImage(src, fb);
    }
  });
  $("chkPaperTheme").addEventListener("change", () => {
    renderer.lightMode = $("chkPaperTheme").checked;
    renderer.render();
  });

  // Unified Zoom Toolbar for Rendered Schematic Canvas + Raster Layer Views
  $("btnViewerZoomOut").addEventListener("click", () => {
    if (state.activeView === "schematic") renderer.zoomOut();
    else layerZoomViewer.zoomOut();
  });
  $("btnViewerZoomReset").addEventListener("click", () => {
    if (state.activeView === "schematic") renderer.resetZoom();
    else layerZoomViewer.reset100();
  });
  $("btnViewerZoomIn").addEventListener("click", () => {
    if (state.activeView === "schematic") renderer.zoomIn();
    else layerZoomViewer.zoomIn();
  });
  $("btnFitCanvas").addEventListener("click", () => {
    if (state.activeView === "schematic") renderer.fitToView();
    else layerZoomViewer.fit();
  });

  // Keyboard zoom shortcuts (+ / - / 0) for raster views (canvas.js handles schematic view)
  window.addEventListener("keydown", (e) => {
    if (state.activeView === "schematic" || $("resultStage").hidden) return;
    if (document.querySelector("dialog[open]")) return;
    const tag = (e.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      layerZoomViewer.zoomIn();
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      layerZoomViewer.zoomOut();
    } else if (e.key === "0") {
      e.preventDefault();
      layerZoomViewer.reset100();
    }
  });

  $("btnStartCheckout").addEventListener("click", () => startCheckoutFlow());
  $("checkoutForm").addEventListener("submit", confirmLocalPayment);
  $("btnCloseCheckout").addEventListener("click", () => $("checkoutDialog").close());
  $("btnCancelCheckout").addEventListener("click", () => $("checkoutDialog").close());

  // Light-dismiss backdrop click on native <dialog>
  for (const dlg of [$("checkoutDialog"), $("cropDialog")]) {
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg) dlg.close();
    });
  }

  setupCropInteractions();
  window.addEventListener("resize", () => renderer.resize());
}

async function init() {
  wireEvents();
  try {
    const lib = await apiJson("/api/library");
    state.symbolLib = lib.symbols || {};
    renderer.setLibrary(state.symbolLib);
  } catch (err) {
    console.error("Failed loading symbol library:", err);
  }

  await refreshStoreStats();

  // Check URL query params (returning from Stripe Checkout or deep-linked job_id)
  const params = new URLSearchParams(window.location.search);
  const jobId = params.get("job_id");
  const sessionId = params.get("session_id");
  if (params.get("payment") === "cancelled") {
    showToast("Payment cancelled — schematic preview remains available.", 4000);
  }
  if (jobId) {
    await loadExistingJob(jobId, sessionId);
  }
}

init();
