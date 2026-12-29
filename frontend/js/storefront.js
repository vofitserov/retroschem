/**
 * RetroSchem Public Storefront Controller
 *
 * Single-window flow:
 * Upload or pick an example schematic -> Inspect over original scan ->
 * Make minor edits (components, values, wires, junctions) -> Live ERC &
 * DC/AC/Transient Simulator -> Instant free downloads (regenerated from edits).
 *
 * Payment checkout stays wired and activates automatically if the backend
 * reports RETROSCHEM_BILLING_MODE != "free".
 */

import { api } from "./api.js";
import { SchematicEditor } from "./canvas.js";
import { escapeHtml } from "./layered_catalog.js";
import { showToast } from "./ui_utils.js";
import { createWorkbenchDockController } from "./workbench_dock.js";
import { createWorkbenchSimController } from "./workbench_sim.js";
import { createCropModal } from "./zoom_viewer.js";

const $ = (id) => document.getElementById(id);

const state = {
  symbolLib: {},
  modelsLib: {},
  selectedFile: null,
  selectedFileDataUrl: null,
  selectedFileObjectUrl: null,
  currentJob: null,
  isEdited: false,
  paymentMode: "free",
  pendingOrderId: null,
  tokensByJob: loadSavedTokens(),
  // Shared with workbench_dock & workbench_sim controllers
  meta: null,
  ocrTokens: [],
  erc: null,
  sim: null,
  ascText: "",
  cirText: "",
  activeCodeTab: "asc",
  activeProbes: [],
  probeColors: {},
  validateTimer: null,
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
    // ignore quota issues
  }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadTextFile(filename, text, mimeType = "text/plain;charset=utf-8") {
  downloadBlob(new Blob([text], { type: mimeType }), filename);
}

function safeSlug(title) {
  return (
    (title || "vintage_circuit")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "") || "circuit"
  );
}

function getJobOriginalUrl(job) {
  if (!job) return "";
  return (
    job.preview_urls?.original ||
    (job.job_id ? `/api/jobs/${encodeURIComponent(job.job_id)}/image/original` : "")
  );
}

function switchDockPane(paneId) {
  document.querySelectorAll(".dock-tab").forEach((b) => {
    const active = b.dataset.pane === paneId;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".dock-pane").forEach((p) => {
    p.classList.toggle("active", p.id === paneId);
  });
  if (paneId === "paneSim") {
    requestAnimationFrame(() => simCtrl.refreshSimPlots());
  }
}

function showLandingView() {
  document.body.classList.remove("mode-workspace");
  document.body.classList.add("mode-landing");
  $("landingView").hidden = false;
  $("workspaceView").hidden = true;
  $("wsHeaderMeta").hidden = true;
  $("wsHeaderActions").hidden = true;
  $("btnBackToWorkspace").hidden = !state.currentJob;
}

function showWorkspaceView() {
  document.body.classList.remove("mode-landing");
  document.body.classList.add("mode-workspace");
  $("landingView").hidden = true;
  $("workspaceView").hidden = false;
  $("wsHeaderMeta").hidden = false;
  $("wsHeaderActions").hidden = false;
  $("btnBackToWorkspace").hidden = true;
  requestAnimationFrame(() => {
    editor.resize();
    editor.fitToView();
  });
}

function updateHeaderAndKpis() {
  const sch = editor.schematic || {};
  const comps = sch.components || [];
  const wires = sch.wires || [];
  const nets = state.erc?.nets?.length ?? 0;

  $("wsTitleLabel").textContent = sch.title || state.currentJob?.title || "Converted Schematic";
  const dims =
    state.meta?.orig_width && state.meta?.orig_height
      ? `${state.meta.orig_width}×${state.meta.orig_height}px · `
      : "";
  $("wsMetaPill").textContent = `${dims}${comps.length} parts · ${nets} nets`;
  $("wsEditedBadge").hidden = !state.isEdited;

  $("kpiComps").textContent = String(comps.length);
  $("kpiNets").textContent = String(nets);
  $("kpiWires").textContent = String(wires.length);
}

function markEdited() {
  if (!state.currentJob) return;
  state.isEdited = true;
  $("wsEditedBadge").hidden = false;
}

// --- INTERACTIVE SCHEMATIC EDITOR + DOCK + SIMULATOR ---

const editor = new SchematicEditor($("schematicCanvas"), {
  onChange: () => {
    markEdited();
    updateHeaderAndKpis();
    scheduleValidate();
  },
  onSelect: (sel) => {
    dockCtrl.renderInspector(sel);
    if (sel) {
      // Gently switch to Inspector when user clicks a part while on Download tab
      const activePane = document.querySelector(".dock-pane.active")?.id;
      if (activePane === "paneExport") {
        // Keep Download tab open unless double-clicking, or let user click Inspector freely.
      }
    }
  },
  onToolChange: (tool, placeType) => {
    updateToolButtons(tool, placeType);
  },
  onHover: (gx, gy, net) => {
    $("hudCoords").textContent = `Grid: (${gx}, ${gy})`;
    $("hudNetHover").textContent = net ? `Net: ${net}` : "";
  },
  onToggleProbe: (net) => {
    simCtrl.toggleProbe(net);
  },
  onZoomChange: (pct) => {
    const el = $("btnCanvasZoomReset");
    if (el) el.textContent = `${pct}%`;
  },
  onToast: (msg) => showToast(msg),
});

const dockCtrl = createWorkbenchDockController({
  state,
  editor,
  getLayerSrc: () => "",
  onShowCVLayer: () => {},
  scheduleValidate,
  showToast,
  downloadTextFile,
  safeSlug,
});

const simCtrl = createWorkbenchSimController({
  state,
  editor,
  renderErc: (erc) => {
    dockCtrl.renderErc(erc);
    updateHeaderAndKpis();
  },
  switchDockPane,
  showToast,
});

function updateToolButtons(tool, placeType) {
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tool === tool);
  });
  document.querySelectorAll(".pal-btn").forEach((btn) => {
    btn.classList.toggle("active", tool === "place" && btn.dataset.type === placeType);
  });
  const label =
    tool === "place" && placeType
      ? `Place: ${state.symbolLib[placeType]?.display_name || placeType} (R rotate, Esc cancel)`
      : `Mode: ${tool.toUpperCase()}${tool === "wire" ? " (Space flips bend)" : ""}`;
  $("hudToolStatus").textContent = label;
}

function buildPalette() {
  const container = $("componentPalette");
  container.innerHTML = "";
  const order = [
    "res", "varres", "cap", "polcap", "varcap", "ind", "transformer", "crystal",
    "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg",
    "opamp", "opamp2", "ic", "antenna", "voltage", "current",
  ];
  for (const key of order) {
    const sym = state.symbolLib[key];
    if (!sym) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pal-btn";
    btn.dataset.type = key;
    btn.title = `${sym.display_name} (${sym.ltspice_symbol}) · Default: ${sym.default_value}`;
    btn.innerHTML = `<span class="pal-tag">${escapeHtml(sym.prefix)}</span><span>${escapeHtml(sym.display_name)}</span>`;
    btn.addEventListener("click", () => editor.setTool("place", key));
    container.appendChild(btn);
  }
}

// --- LIVE ERC VALIDATION & AUTO-FIX ---

function scheduleValidate() {
  clearTimeout(state.validateTimer);
  state.validateTimer = setTimeout(() => validateNow(false), 240);
}

async function validateNow(showNotice = false) {
  if (!editor.schematic) return;
  let data;
  try {
    data = await api.workbench.validate(editor.schematic);
  } catch {
    return;
  }
  state.ascText = data.asc || "";
  state.cirText = data.cir || "";
  dockCtrl.renderErc(data.erc);
  dockCtrl.renderCodePreview();
  simCtrl.renderProbeChips();
  updateHeaderAndKpis();
  if (showNotice) {
    showToast(
      data.erc.valid
        ? `ERC passed (${data.erc.warning_count} warnings).`
        : `ERC found ${data.erc.error_count} error(s) and ${data.erc.warning_count} warning(s).`
    );
  }
}

async function runAutoFix() {
  let data;
  try {
    data = await api.workbench.autofix(editor.schematic);
  } catch (err) {
    showToast(`Auto-fix failed: ${err.message}`, 3500);
    return;
  }
  if (data.changes?.length) {
    editor.setSchematic(data.schematic, { pushHistory: true, fit: false });
    markEdited();
    state.ascText = data.asc || "";
    state.cirText = data.cir || "";
    dockCtrl.renderErc(data.erc);
    dockCtrl.renderCodePreview();
    updateHeaderAndKpis();
    showToast(`Auto-fixed: ${data.changes.join("; ")}`);
  } else {
    showToast("No auto-fixable issues found.");
  }
}

// --- FILE SELECTION & CONVERSION ---

function handleSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  $("uploadFileName").textContent = file.name;
  const kb = Math.max(1, Math.round(file.size / 1024));
  $("uploadFileInfo").textContent = `${
    kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb} KB`
  } · Ready to convert`;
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

function setConverting(busy, message = "Converting schematic image…") {
  $("convertProgress").hidden = !busy;
  $("convertProgressText").textContent = message;
  $("btnConvertNow").disabled = busy || !state.selectedFile;
  document.querySelectorAll(".chip-btn[data-demo]").forEach((b) => {
    b.disabled = busy;
  });
}

async function uploadAndConvert(crop = null) {
  if (!state.selectedFile) return;
  setConverting(
    true,
    crop ? "Converting cropped subcircuit…" : "Recognizing components, pins, and wires…"
  );
  try {
    const job = await api.storefront.uploadJob(state.selectedFile, { crop });
    openJobInWorkspace(job);
    showToast(`Converted ${job.schematic?.components?.length ?? 0} components — ready to edit, simulate, or download.`);
  } catch (err) {
    showToast(`Conversion error: ${err.message}`, 4500);
  } finally {
    setConverting(false);
  }
}

async function runDemoTile(tileId) {
  const demoMsg =
    tileId === "full_sx550_hires"
      ? "Converting full Pioneer SX-550 service-manual sheet (this may take a moment)…"
      : "Converting example schematic…";
  setConverting(true, demoMsg);
  try {
    const job = await api.storefront.runDemoTile(tileId);
    state.selectedFile = null;
    state.selectedFileDataUrl = getJobOriginalUrl(job);
    openJobInWorkspace(job);
    showToast(`Loaded ${job.schematic?.components?.length ?? 0} components — ready to edit, simulate, or download.`);
  } catch (err) {
    showToast(`Could not load demo: ${err.message}`, 4500);
  } finally {
    setConverting(false);
  }
}

async function loadExistingJob(jobId, sessionId = null) {
  try {
    const job = await api.storefront.getJob(jobId, {
      sessionId,
      token: state.tokensByJob[jobId] || null,
    });
    if (job.paid && job.download_token) {
      saveToken(job.job_id, job.download_token);
    }
    state.selectedFileDataUrl = getJobOriginalUrl(job);
    openJobInWorkspace(job);
    if (sessionId && job.paid) {
      showToast("Payment verified — all schematic download formats are unlocked!");
      window.history.replaceState({}, "", `/?job_id=${encodeURIComponent(job.job_id)}`);
    }
  } catch (err) {
    showToast(`Could not load schematic: ${err.message}`, 4000);
  }
}

function openJobInWorkspace(job) {
  state.currentJob = job;
  state.isEdited = false;
  state.meta = job.meta || {};
  state.paymentMode = job.payment_mode || state.paymentMode;
  if (job.paid && job.download_token) {
    saveToken(job.job_id, job.download_token);
  }

  // Load schematic into interactive editor + align original scan underlay
  const sch = job.schematic || {
    title: job.title || job.filename || "Converted Schematic",
    sheet_width: 880,
    sheet_height: 680,
    components: [],
    wires: [],
    junctions: [],
    labels: [],
    notes: [],
  };
  editor.setSchematic(sch, { pushHistory: false, fit: false });
  const ghostUrl = getJobOriginalUrl(job);
  editor.setGhostImage(ghostUrl || null, job.underlay_b64 || null);

  simCtrl.resetSim();
  if (job.erc) {
    dockCtrl.renderErc(job.erc);
    simCtrl.applyDefaultProbes(job.erc.nets, null);
  }
  dockCtrl.renderInspector(null);

  $("btnCropActive").hidden = !state.selectedFile;
  renderDownloadPanel(job);
  updateBillingChrome();
  updateHeaderAndKpis();
  switchDockPane("paneExport");
  showWorkspaceView();

  // Populate live .asc / .cir preview via validate endpoint
  validateNow(false);
}

// --- DOWNLOAD & OPTIONAL CHECKOUT ---

function updateBillingChrome() {
  const isFree = state.paymentMode === "free";
  const pill = $("billingPill");
  const heroPill = $("heroPricePill");
  if (isFree) {
    pill.textContent = "Free Export";
    pill.className = "pill-mode free";
    if (heroPill) {
      heroPill.textContent = "Free Download";
      heroPill.classList.add("feat-pill-free");
    }
    $("priceTagBox").className = "price-tag price-tag-free";
    $("priceTagAmt").textContent = "Free";
    $("priceTagMeta").textContent = "instant";
  } else if (state.paymentMode === "stripe") {
    pill.textContent = "$1.00 Export";
    pill.className = "pill-mode live";
    if (heroPill) heroPill.textContent = "$1.00 All Formats";
    $("priceTagBox").className = "price-tag";
    $("priceTagAmt").textContent = "$1";
    $("priceTagMeta").textContent = "one-time";
  } else {
    pill.textContent = "Test Checkout · $1.00";
    pill.className = "pill-mode demo";
    if (heroPill) heroPill.textContent = "$1.00 All Formats";
    $("priceTagBox").className = "price-tag";
    $("priceTagAmt").textContent = "$1";
    $("priceTagMeta").textContent = "one-time";
  }
}

async function handleExportFormat(opt, btnEl) {
  const job = state.currentJob;
  if (!job) return;
  const isFree = state.paymentMode === "free";
  const token = job.download_token || state.tokensByJob[job.job_id] || null;

  if (!isFree && !(job.paid && token)) {
    startCheckoutFlow();
    return;
  }

  const prevText = btnEl.textContent;
  btnEl.disabled = true;
  btnEl.textContent = "Exporting…";
  try {
    const { blob, filename } = await api.storefront.exportEdited(
      job.job_id,
      opt.format,
      editor.schematic,
      { token }
    );
    downloadBlob(blob, filename);
    showToast(`Downloaded ${filename}`);
  } catch (err) {
    if (err.status === 402) {
      startCheckoutFlow();
    } else {
      showToast(`Export error: ${err.message}`, 4000);
    }
  } finally {
    btnEl.disabled = false;
    btnEl.textContent = prevText;
  }
}

function renderDownloadPanel(job) {
  const isFree = state.paymentMode === "free";
  const unlocked = isFree || Boolean(job.paid && job.download_token);

  $("lockedCtaBlock").hidden = unlocked;
  $("unlockedBanner").hidden = !unlocked || isFree;

  if (!unlocked) {
    $("checkoutModeHint").textContent =
      job.payment_mode === "stripe"
        ? "Powered by Stripe Checkout · $1.00 USD one-time payment"
        : "Test Checkout Mode active locally";
  } else if (!isFree) {
    $("unlockedTitle").textContent = "Unlocked — Paid $1.00";
    $("unlockedSubtext").textContent = "Click any format below to export your current schematic.";
  }

  const list = $("downloadFormatList");
  list.innerHTML = "";
  const opts = job.download_options || [];
  for (const opt of opts) {
    const li = document.createElement("li");
    li.className = "format-row";

    const info = document.createElement("div");
    info.className = "format-info";
    info.innerHTML = `<strong>${escapeHtml(opt.label)}</strong><small>${escapeHtml(
      opt.description
    )}</small>`;
    li.appendChild(info);

    if (unlocked) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        opt.format === "zip" ? "btn btn-success btn-xs" : "btn btn-secondary btn-xs";
      btn.textContent = opt.format === "zip" ? "Download ZIP" : `Download ${opt.ext}`;
      btn.addEventListener("click", () => handleExportFormat(opt, btn));
      li.appendChild(btn);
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

async function startCheckoutFlow() {
  const job = state.currentJob;
  if (!job) return;
  $("checkoutError").hidden = true;
  try {
    const session = await api.storefront.createCheckout(job.job_id);
    if (session.already_paid && session.download_token) {
      saveToken(job.job_id, session.download_token);
      await loadExistingJob(job.job_id);
      return;
    }
    if (session.mode === "stripe" && session.checkout_url) {
      window.location.href = session.checkout_url;
      return;
    }
    state.pendingOrderId = session.order_id;
    $("chkItemTitle").textContent = `${editor.schematic?.title || job.filename} — All 5 Formats`;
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
    const updatedJob = await api.storefront.confirmCheckout(job.job_id, {
      orderId: state.pendingOrderId,
      buyerEmail: email,
    });
    if (updatedJob.download_token) {
      saveToken(updatedJob.job_id, updatedJob.download_token);
    }
    state.currentJob = { ...state.currentJob, ...updatedJob };
    $("checkoutDialog").close();
    renderDownloadPanel(state.currentJob);
    showToast("Payment complete ($1.00) — all download formats are now unlocked!");
  } catch (err) {
    $("checkoutError").textContent = err.message;
    $("checkoutError").hidden = false;
  } finally {
    $("btnConfirmPay").disabled = false;
    $("btnConfirmPay").textContent = "Pay $1.00 & Unlock Downloads";
  }
}

// --- CROP MODAL ---

let cropModal = null;

function openCropModal() {
  const cropSrc = state.selectedFileDataUrl || getJobOriginalUrl(state.currentJob);
  cropModal?.open(cropSrc);
}

function setupCropInteractions() {
  cropModal = createCropModal({
    dialogEl: $("cropDialog"),
    canvasEl: $("cropCanvas"),
    dimsLabelEl: $("cropDimsLabel"),
    applyBtnEl: $("btnApplyCrop"),
    closeBtnEl: $("btnCloseCrop"),
    cancelBtnEl: $("btnCancelCrop"),
    panBtnEl: $("btnCropPanMode"),
    zoomOutBtnEl: $("btnCropZoomOut"),
    zoomResetBtnEl: $("btnCropZoomReset"),
    zoomInBtnEl: $("btnCropZoomIn"),
    zoomFitBtnEl: $("btnCropZoomFit"),
    strokeColor: "#2dd4bf",
    minPixelSpan: 24,
    fullLabelPrefix: "Full image",
    selectedLabelPrefix: "Selected",
    idlePrompt: "drag to crop a stage",
    onApply: async (sel) => {
      await uploadAndConvert(sel);
    },
  });
}

// --- EVENT WIRING & BOOTSTRAP ---

function wireEvents() {
  // Dropzone & Upload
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
  $("btnConvertNow").addEventListener("click", () => uploadAndConvert(null));

  document.querySelectorAll(".chip-btn[data-demo]").forEach((btn) => {
    btn.addEventListener("click", () => runDemoTile(btn.dataset.demo));
  });

  // View switching between Landing and Workspace
  $("brandHomeLink").addEventListener("click", (e) => {
    if (!state.currentJob) return;
    e.preventDefault();
    showLandingView();
  });
  $("btnNewSchematic").addEventListener("click", () => showLandingView());
  $("btnBackToWorkspace").addEventListener("click", () => showWorkspaceView());

  // Palette collapse/expand
  $("btnTogglePalette").addEventListener("click", () => {
    $("workspaceView").classList.add("palette-collapsed");
    $("btnExpandPalette").hidden = false;
    requestAnimationFrame(() => editor.resize());
  });
  $("btnExpandPalette").addEventListener("click", () => {
    $("workspaceView").classList.remove("palette-collapsed");
    $("btnExpandPalette").hidden = true;
    requestAnimationFrame(() => editor.resize());
  });

  // Canvas toolbar
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.addEventListener("click", () => editor.setTool(btn.dataset.tool));
  });
  $("btnRotate").addEventListener("click", () => editor.rotateSelected());
  $("btnMirror").addEventListener("click", () => editor.mirrorSelected());
  $("btnDelete").addEventListener("click", () => editor.deleteSelected());
  $("btnUndo").addEventListener("click", () => editor.undo());
  $("btnRedo").addEventListener("click", () => editor.redo());
  $("btnCanvasZoomOut").addEventListener("click", () => editor.zoomOut());
  $("btnCanvasZoomReset").addEventListener("click", () => editor.resetZoom());
  $("btnCanvasZoomIn").addEventListener("click", () => editor.zoomIn());
  $("btnFitView").addEventListener("click", () => editor.fitToView());

  $("ghostOpacity").addEventListener("input", (e) => {
    const v = parseInt(e.target.value, 10);
    $("outGhost").textContent = `${v}%`;
    editor.setGhostOpacity(v / 100);
  });
  $("toggleDcOverlay").addEventListener("change", (e) => {
    editor.showDcOverlay = e.target.checked;
    editor.render();
  });
  $("toggleLightCanvas").addEventListener("change", (e) => {
    editor.lightMode = e.target.checked;
    editor.render();
  });

  // Right dock tabs & Header quick actions
  document.querySelectorAll(".dock-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchDockPane(btn.dataset.pane));
  });
  $("btnHeaderDownload").addEventListener("click", () => switchDockPane("paneExport"));
  $("btnValidate").addEventListener("click", () => {
    switchDockPane("paneErc");
    validateNow(true);
  });
  $("btnRunErcPane").addEventListener("click", () => validateNow(true));
  $("btnAutoFix").addEventListener("click", () => runAutoFix());

  // Checkout modal
  $("btnStartCheckout").addEventListener("click", () => startCheckoutFlow());
  $("checkoutForm").addEventListener("submit", confirmLocalPayment);
  $("btnCloseCheckout").addEventListener("click", () => $("checkoutDialog").close());
  $("btnCancelCheckout").addEventListener("click", () => $("checkoutDialog").close());
  $("checkoutDialog").addEventListener("click", (e) => {
    if (e.target === $("checkoutDialog")) $("checkoutDialog").close();
  });

  // Sync schematic title edits to top bar
  $("schTitleInput")?.addEventListener("input", (e) => {
    const t = e.target.value.trim();
    if (t) $("wsTitleLabel").textContent = t;
    markEdited();
  });

  simCtrl.wireEvents();
  dockCtrl.wireEvents();
  setupCropInteractions();
  window.addEventListener("resize", () => {
    if (!$("workspaceView").hidden) editor.resize();
  });
}

async function init() {
  wireEvents();
  try {
    const [lib, stats] = await Promise.all([api.library(), api.storefront.stats()]);
    state.symbolLib = lib.symbols || {};
    state.modelsLib = lib.models || {};
    state.paymentMode = stats.payment_mode || "free";
    editor.setLibrary(state.symbolLib);
    buildPalette();
    updateBillingChrome();
  } catch (err) {
    console.error("Failed initializing storefront:", err);
  }

  const params = new URLSearchParams(window.location.search);
  const jobId = params.get("job_id");
  const sessionId = params.get("session_id");
  if (params.get("payment") === "cancelled") {
    showToast("Payment cancelled — schematic editor remains open.", 4000);
  }
  if (jobId) {
    await loadExistingJob(jobId, sessionId);
  }
}

init();
