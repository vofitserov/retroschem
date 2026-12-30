/**
 * RetroSchem R&D Studio Workflows Controller
 *
 * Manages the R&D Studio tabs & modals inside `training.html`:
 *   1. Top-level view switching: Catalog | Ingested Sheets | Storefront Uploads | Issues
 *   2. Upload Full Schematic & Auto-Tile modal (`#uploadSheetDialog`)
 *   3. Interactive Sheet Tile Map (`#sheetMapDialog`) with clickable tile overlays
 *   4. Storefront Uploads Inbox (`#studioUploadsSection`) with Inspect & Slice-into-Tiles
 *   5. In-Inspector "Flag Issue" region box-draw dialog (`#flagIssueDialog`)
 *   6. Recognition Issues Queue (`#studioIssuesSection`) with Copy Brief & Re-run/Verify
 */

import { api } from "../api.js";
import { escapeHtml } from "../layered_catalog.js";
import { CropZoomController } from "../zoom_viewer.js";
import { $, showToast, state } from "./state.js";

const ISSUE_CATEGORY_LABELS = {
  symbol: "Symbol",
  pins: "Pins",
  ocr: "OCR / Value",
  wiring: "Wiring",
  gnd: "Ground",
  layout: "Layout",
  other: "Other",
};

const ISSUE_STATUS_LABELS = {
  open: "Open",
  in_progress: "In Progress",
  fixed: "Fixed",
  verified: "Verified",
};

export function createStudioController({
  openTileById,
  openUploadInInspector,
  getCurrentInspectorContext,
  onCatalogUpdated,
}) {
  const studioState = {
    activeSection: "catalog", // catalog | sheets | uploads | issues
    sheets: [],
    uploads: [],
    issuesData: null,
    issueFilterStatus: "all",
    issueFilterCategory: "all",
    activeSheetMap: null,
    selectedSheetFile: null,
    // Flag issue modal drawing state (backed by zoomable/pannable CropZoomController)
    flagCtx: null,
    flagLayerSrc: "",
    flagRawSrc: "",
    flagUseLayerImg: false,
    flagSelection: null, // { x, y, w, h } in natural image px
    flagPendingPrefillBbox: null,
  };
  let flagCropCtrl = null;

  // -------------------------------------------------------------------------
  // Top-Level Studio View Switcher
  // -------------------------------------------------------------------------

  function switchStudioSection(section) {
    studioState.activeSection = section;
    document.querySelectorAll("#studioNavTabs .studio-nav-tab").forEach((btn) => {
      const active = btn.dataset.studioTab === section;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    const showCatalog = section === "catalog";
    $("catalogMainWrap").hidden = !showCatalog;
    $("studioSheetsSection").hidden = section !== "sheets";
    $("studioUploadsSection").hidden = section !== "uploads";
    $("studioIssuesSection").hidden = section !== "issues";

    if (section === "sheets") loadSheets();
    else if (section === "uploads") loadUploads();
    else if (section === "issues") loadIssues();
  }

  // -------------------------------------------------------------------------
  // Badge Counts (loaded lightly on init & after mutations)
  // -------------------------------------------------------------------------

  async function refreshStudioBadges() {
    try {
      const [sheetsRes, uploadsRes, issuesRes] = await Promise.all([
        api.training.listSheets().catch(() => null),
        api.training.listUploads({ limit: 100 }).catch(() => null),
        api.training.listIssues().catch(() => null),
      ]);
      if (sheetsRes) {
        studioState.sheets = sheetsRes.sheets || [];
        $("studioCountSheets").textContent = String(sheetsRes.total ?? studioState.sheets.length);
      }
      if (uploadsRes) {
        studioState.uploads = uploadsRes.items || [];
        $("studioCountUploads").textContent = String(uploadsRes.total_uploads ?? studioState.uploads.length);
      }
      if (issuesRes) {
        studioState.issuesData = issuesRes;
        const openN = issuesRes.open_count ?? 0;
        const badge = $("studioCountIssues");
        badge.textContent = String(openN);
        badge.classList.toggle("has-open", openN > 0);
      }
    } catch {
      // ignore initial badge fetch issues
    }
  }

  // -------------------------------------------------------------------------
  // Upload Full Schematic & Auto-Tile Modal
  // -------------------------------------------------------------------------

  function resetUploadSheetForm() {
    studioState.selectedSheetFile = null;
    $("sheetFileInput").value = "";
    $("sheetBrandInput").value = "";
    $("sheetModelInput").value = "";
    $("sheetNameInput").value = "";
    $("sheetFileChosenLabel").textContent = "Drop a full schematic PNG/JPG/GIF/WebP or click to browse";
    $("btnSubmitUploadSheet").disabled = true;
    $("sheetUploadProgress").hidden = true;
  }

  function handleChosenSheetFile(file) {
    if (!file) return;
    studioState.selectedSheetFile = file;
    const kb = Math.max(1, Math.round(file.size / 1024));
    const sizeTxt = kb >= 1024 ? `${(kb / 1024).toFixed(2)} MB` : `${kb} KB`;
    $("sheetFileChosenLabel").textContent = `${file.name} (${sizeTxt})`;
    if (!$("sheetNameInput").value.trim()) {
      $("sheetNameInput").value = file.name.replace(/\.[^.]+$/, "");
    }
    $("btnSubmitUploadSheet").disabled = false;
  }

  async function submitUploadSheet(e) {
    e.preventDefault();
    if (!studioState.selectedSheetFile) return;
    $("btnSubmitUploadSheet").disabled = true;
    $("sheetUploadProgress").hidden = false;
    try {
      const manifest = await api.training.uploadSheet(studioState.selectedSheetFile, {
        brand: $("sheetBrandInput").value.trim(),
        model: $("sheetModelInput").value.trim(),
        sheetName: $("sheetNameInput").value.trim(),
      });
      $("uploadSheetDialog").close();
      showToast(
        `Sliced "${manifest.sheet_name}" into ${manifest.active_tiles} active training tile(s) (${manifest.skipped_tiles} empty skipped).`,
        3800
      );
      await Promise.all([refreshStudioBadges(), onCatalogUpdated?.()]);
      if (studioState.activeSection === "sheets") {
        renderSheetsGrid();
      }
      openSheetTileMap(manifest);
    } catch (err) {
      showToast(`Upload/tiling failed: ${err.message}`, 4500);
    } finally {
      $("sheetUploadProgress").hidden = true;
      $("btnSubmitUploadSheet").disabled = !studioState.selectedSheetFile;
    }
  }

  // -------------------------------------------------------------------------
  // Ingested Sheets View & Interactive Sheet Tile Map
  // -------------------------------------------------------------------------

  async function loadSheets() {
    $("sheetsStatusText").textContent = "Loading ingested sheets…";
    try {
      const res = await api.training.listSheets();
      studioState.sheets = res.sheets || [];
      $("studioCountSheets").textContent = String(studioState.sheets.length);
      renderSheetsGrid();
    } catch (err) {
      $("sheetsStatusText").textContent = `Error: ${err.message}`;
    }
  }

  function renderSheetsGrid() {
    const grid = $("sheetsGrid");
    grid.innerHTML = "";
    const sheets = studioState.sheets || [];
    $("sheetsStatusText").textContent = sheets.length
      ? `${sheets.length} ingested schematic sheet${sheets.length === 1 ? "" : "s"}`
      : "No full schematics uploaded yet.";
    $("sheetsEmptyState").hidden = sheets.length > 0;

    for (const sh of sheets) {
      const card = document.createElement("article");
      card.className = "studio-card";
      card.innerHTML = `
        <div class="studio-card-thumb">
          <img src="${escapeHtml(sh.preview_url || sh.image_url)}" alt="${escapeHtml(sh.sheet_name || sh.sheet_id)}" loading="lazy" decoding="async" />
          <span class="studio-pill-overlay">${sh.active_tiles} tiles</span>
        </div>
        <div class="studio-card-body">
          <div class="studio-card-title-row">
            <strong>${escapeHtml(sh.sheet_name || sh.model_name || sh.sheet_id)}</strong>
            <span class="badge badge-neutral mono">${sh.width}&times;${sh.height}</span>
          </div>
          <div class="muted small">
            ${escapeHtml(sh.brand_name || "Custom")} &middot; ${escapeHtml(sh.source_filename || "")}
          </div>
          <div class="studio-card-meta mono">
            <span>Grid: ${sh.rows}&times;${sh.cols} (${sh.tile_size}px)</span>
            ${sh.skipped_tiles ? `<span>${sh.skipped_tiles} empty skipped</span>` : ""}
          </div>
          <div class="studio-card-actions">
            <button type="button" class="btn btn-primary-teal btn-xs" data-open-map>Open Tile Map</button>
            ${
              sh.tiles?.[0]
                ? `<button type="button" class="btn btn-secondary btn-xs" data-inspect-first>Inspect First Tile</button>`
                : ""
            }
          </div>
        </div>
      `;
      card.querySelector("[data-open-map]").addEventListener("click", () => openSheetTileMap(sh));
      card.querySelector("[data-inspect-first]")?.addEventListener("click", () => {
        openTileById(sh.tiles[0].item_id, { initialWorkspace: "layers" });
      });
      grid.appendChild(card);
    }
  }

  function openSheetTileMap(manifest) {
    studioState.activeSheetMap = manifest;
    const dlg = $("sheetMapDialog");
    $("sheetMapTitle").textContent = manifest.sheet_name || manifest.sheet_id;
    $("sheetMapSub").textContent = `${manifest.width}×${manifest.height} px · ${manifest.active_tiles} active tiles (${manifest.rows}×${manifest.cols}, window ${manifest.tile_size}px) · Click any tile to inspect recognition layers`;

    const img = $("sheetMapImg");
    const svg = $("sheetMapSvg");
    const w = manifest.width || 1000;
    const h = manifest.height || 800;

    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.innerHTML = "";

    // Build issue counts per item_id for visual badges on the map
    const issuesByItem = new Map();
    for (const iss of studioState.issuesData?.issues || []) {
      if (iss.status === "open" || iss.status === "in_progress") {
        issuesByItem.set(iss.item_id, (issuesByItem.get(iss.item_id) || 0) + 1);
      }
    }

    const strokeW = Math.max(2, Math.round(Math.max(w, h) * 0.0022));
    const fontSize = Math.max(18, Math.round(Math.max(w, h) * 0.015));

    for (const tile of manifest.tiles || []) {
      const [x0, y0, x1, y1] = tile.rect_px || [0, 0, tile.width || w, tile.height || h];
      const tw = Math.max(1, x1 - x0);
      const th = Math.max(1, y1 - y0);
      const openIss = issuesByItem.get(tile.item_id) || 0;

      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", `sheet-map-tile${openIss ? " has-issues" : ""}`);
      g.setAttribute("tabindex", "0");
      g.setAttribute("role", "button");
      g.setAttribute("aria-label", `Inspect tile ${tile.sub_id || tile.tile_id}`);

      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", String(x0));
      rect.setAttribute("y", String(y0));
      rect.setAttribute("width", String(tw));
      rect.setAttribute("height", String(th));
      rect.setAttribute("stroke-width", String(strokeW));
      g.appendChild(rect);

      const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
      label.setAttribute("x", String(x0 + strokeW * 4));
      label.setAttribute("y", String(y0 + fontSize + strokeW * 3));
      label.setAttribute("font-size", String(fontSize));
      label.textContent = `${tile.sub_id || tile.tile_id}${openIss ? ` (${openIss}!)` : ""}`;
      g.appendChild(label);

      const openThisTile = () => {
        dlg.close();
        openTileById(tile.item_id, { initialWorkspace: "layers" });
      };
      g.addEventListener("click", openThisTile);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openThisTile();
        }
      });
      svg.appendChild(g);
    }

    img.src = manifest.preview_url || manifest.image_url;
    if (!dlg.open) dlg.showModal();
  }

  // -------------------------------------------------------------------------
  // Storefront Uploads Inbox
  // -------------------------------------------------------------------------

  async function loadUploads() {
    $("uploadsStatusText").textContent = "Loading Storefront uploads…";
    try {
      const res = await api.training.listUploads({ limit: 100 });
      studioState.uploads = res.items || [];
      $("studioCountUploads").textContent = String(res.total_uploads ?? studioState.uploads.length);
      renderUploadsList();
    } catch (err) {
      $("uploadsStatusText").textContent = `Error: ${err.message}`;
    }
  }

  function renderUploadsList() {
    const grid = $("uploadsGrid");
    grid.innerHTML = "";
    const items = studioState.uploads || [];
    $("uploadsStatusText").textContent = items.length
      ? `${items.length} Storefront upload${items.length === 1 ? "" : "s"} captured automatically`
      : "No Storefront uploads captured yet.";
    $("uploadsEmptyState").hidden = items.length > 0;

    for (const item of items) {
      const card = document.createElement("article");
      card.className = "studio-card";
      card.innerHTML = `
        <div class="studio-card-thumb">
          <img src="${escapeHtml(item.image_url)}" alt="${escapeHtml(item.title || item.filename)}" loading="lazy" decoding="async" />
          <span class="studio-pill-overlay mono">#${escapeHtml(item.job_id)}</span>
          ${item.has_edited_schematic ? '<span class="studio-pill-overlay studio-pill-left">User Edited</span>' : ""}
        </div>
        <div class="studio-card-body">
          <div class="studio-card-title-row">
            <strong>${escapeHtml(item.title || item.filename)}</strong>
            <span class="badge badge-neutral mono">${escapeHtml(item.dimensions || "")}</span>
          </div>
          <div class="muted small">
            ${escapeHtml(item.filename)} &middot; ${escapeHtml((item.created_at || "").replace("T", " ").replace("Z", " UTC"))}
          </div>
          <div class="studio-card-meta mono">
            <span>${item.components_count} parts</span>
            <span>${item.nets_count} nets</span>
            <span>${item.yolo_label_count} YOLO labels</span>
          </div>
          <div class="studio-card-actions">
            <button type="button" class="btn btn-primary-teal btn-xs" data-inspect-upload>Inspect Layers</button>
            <button type="button" class="btn btn-secondary btn-xs" data-slice-upload>
              ${item.sliced_sheet_id ? "Open Sliced Tiles" : "Slice into Tiles"}
            </button>
          </div>
        </div>
      `;
      card.querySelector("[data-inspect-upload]").addEventListener("click", () => {
        openUploadInInspector(item.job_id);
      });
      const sliceBtn = card.querySelector("[data-slice-upload]");
      sliceBtn.addEventListener("click", async () => {
        if (item.sliced_sheet_id) {
          try {
            const sheetsRes = await api.training.listSheets();
            studioState.sheets = sheetsRes.sheets || [];
            const match = studioState.sheets.find((s) => s.sheet_id === item.sliced_sheet_id);
            if (match) {
              openSheetTileMap(match);
              return;
            }
          } catch {
            // fall through to slicing
          }
        }
        sliceBtn.disabled = true;
        sliceBtn.textContent = "Slicing…";
        try {
          const manifest = await api.training.sliceUpload(item.job_id, {
            model: item.title || "",
            sheetName: item.title || item.filename,
          });
          showToast(`Sliced upload #${item.job_id} into ${manifest.active_tiles} tile(s).`, 3500);
          await Promise.all([refreshStudioBadges(), onCatalogUpdated?.()]);
          renderUploadsList();
          openSheetTileMap(manifest);
        } catch (err) {
          showToast(`Slicing failed: ${err.message}`, 4500);
          sliceBtn.disabled = false;
          sliceBtn.textContent = "Slice into Tiles";
        }
      });
      grid.appendChild(card);
    }
  }

  // -------------------------------------------------------------------------
  // Flag Issue Zoomable & Pannable Box-Draw Modal (callable from ANY inspector view!)
  // -------------------------------------------------------------------------

  function syncFlagSaveState() {
    const sel = studioState.flagSelection;
    const hasNote = Boolean($("flagIssueNote")?.value?.trim());
    $("btnSaveFlagIssue").disabled = !(sel && sel.w >= 4 && sel.h >= 4 && hasNote);
  }

  function ensureFlagCropController() {
    if (flagCropCtrl) return flagCropCtrl;
    const canvas = $("flagIssueCanvas");
    if (!canvas) return null;
    flagCropCtrl = new CropZoomController(canvas, {
      strokeColor: "#f87171",
      minPixelSpan: 6,
      onZoomChange: (pct) => {
        if ($("btnFlagZoomReset")) $("btnFlagZoomReset").textContent = `${pct}%`;
      },
      onModeChange: (isPan) => {
        const panBtn = $("btnFlagPanMode");
        if (!panBtn) return;
        panBtn.classList.toggle("active", isPan);
        panBtn.setAttribute("aria-pressed", isPan ? "true" : "false");
        panBtn.textContent = isPan ? "Panning (Click to Box)" : "Pan Mode (Space)";
      },
      onSelectionChange: (normRect, img) => {
        if (normRect && img && img.naturalWidth > 0) {
          const nw = img.naturalWidth;
          const nh = img.naturalHeight;
          const x = Math.round(normRect.x * nw);
          const y = Math.round(normRect.y * nh);
          const w = Math.max(4, Math.round(normRect.w * nw));
          const h = Math.max(4, Math.round(normRect.h * nh));
          studioState.flagSelection = { x, y, w, h };
          $("flagBboxReadout").textContent = `Box: x=${x}, y=${y}, w=${w}, h=${h} px (of ${nw}×${nh} px)`;
        } else {
          studioState.flagSelection = null;
          const dims = img?.naturalWidth ? `${img.naturalWidth}×${img.naturalHeight} px — ` : "";
          $("flagBboxReadout").textContent = `${dims}scroll to zoom in on details, left-drag to box the issue`;
        }
        syncFlagSaveState();
      },
    });
    return flagCropCtrl;
  }

  function loadFlagPreviewImage(src, { preserveView = false } = {}) {
    if (!src) return;
    const ctrl = ensureFlagCropController();
    if (!ctrl) return;
    const img = new Image();
    img.onload = () => {
      if (preserveView) {
        ctrl.swapImagePreservingView(img);
        return;
      }
      ctrl.setImage(img);
      const pre = studioState.flagPendingPrefillBbox;
      studioState.flagPendingPrefillBbox = null;
      if (pre && pre.length === 4) {
        ctrl.setSelectionPx(pre[0], pre[1], pre[2], pre[3], { frame: true });
      }
    };
    img.src = src;
  }

  function openFlagIssueModal(prefill = null) {
    const ctx = getCurrentInspectorContext?.();
    if (!ctx || !ctx.itemId) {
      showToast("Open a tile or upload first before flagging an issue.");
      return;
    }
    studioState.flagCtx = ctx;
    studioState.flagSelection = null;
    studioState.flagPendingPrefillBbox =
      prefill && Array.isArray(prefill.bbox) && prefill.bbox.length === 4
        ? prefill.bbox.map((v) => Math.round(Number(v) || 0))
        : null;
    studioState.flagRawSrc = ctx.rawImageUrl || "";
    studioState.flagLayerSrc = ctx.layerImageUrl || "";
    studioState.flagUseLayerImg = Boolean(ctx.layerImageUrl && ctx.layerImageUrl !== ctx.rawImageUrl);

    $("flagIssueTarget").textContent = `${ctx.itemId} · Layer: ${ctx.activeLayer}`;
    $("flagIssueCategory").value = prefill?.category || "wiring";
    $("flagIssueNote").value = prefill?.note || "";
    $("btnSaveFlagIssue").disabled = true;

    const toggleBtn = $("btnFlagToggleBackdrop");
    toggleBtn.hidden = !studioState.flagLayerSrc || studioState.flagLayerSrc === studioState.flagRawSrc;
    toggleBtn.textContent = studioState.flagUseLayerImg ? "Show Original Scan" : "Show Layer Overlay";

    const dlg = $("flagIssueDialog");
    if (!dlg.open) dlg.showModal();
    loadFlagPreviewImage(studioState.flagUseLayerImg ? studioState.flagLayerSrc : studioState.flagRawSrc);
  }

  async function submitFlagIssue(e) {
    e.preventDefault();
    const ctx = studioState.flagCtx;
    const sel = studioState.flagSelection;
    const note = $("flagIssueNote").value.trim();
    if (!ctx || !sel || !note) return;

    $("btnSaveFlagIssue").disabled = true;
    try {
      const created = await api.training.createIssue({
        item_id: ctx.itemId,
        bbox: [sel.x, sel.y, sel.w, sel.h],
        category: $("flagIssueCategory").value,
        note,
        active_layer: ctx.activeLayer || "schematic",
        tile_id: ctx.tileId || "",
        dataset: ctx.dataset || "",
        sheet_id: ctx.sheetId || null,
        job_id: ctx.jobId || null,
        context: ctx.extraContext || {},
      });
      $("flagIssueDialog").close();
      showToast(`Flagged issue ${created.id} [${created.category}] and saved crop snapshot.`, 3500);
      await refreshStudioBadges();
      updateInspectorIssueCount(ctx.itemId);
      if (studioState.activeSection === "issues") {
        await loadIssues();
      }
    } catch (err) {
      showToast(`Could not save issue: ${err.message}`, 4500);
      $("btnSaveFlagIssue").disabled = false;
    }
  }

  function updateInspectorIssueCount(itemId) {
    const badge = $("btnInspectorIssuesCount");
    if (!badge) return;
    if (!itemId) {
      badge.hidden = true;
      return;
    }
    const count = (studioState.issuesData?.issues || []).filter(
      (i) => i.item_id === itemId && (i.status === "open" || i.status === "in_progress")
    ).length;
    if (count > 0) {
      badge.textContent = `${count} Issue${count === 1 ? "" : "s"}`;
      badge.hidden = false;
    } else {
      badge.hidden = true;
    }
  }

  // -------------------------------------------------------------------------
  // Recognition Issues Queue View
  // -------------------------------------------------------------------------

  async function loadIssues() {
    $("issuesStatusText").textContent = "Loading recognition issues…";
    try {
      const data = await api.training.listIssues({
        status: studioState.issueFilterStatus === "all" ? null : studioState.issueFilterStatus,
        category: studioState.issueFilterCategory === "all" ? null : studioState.issueFilterCategory,
      });
      studioState.issuesData = data;
      const openN = data.open_count ?? 0;
      const badge = $("studioCountIssues");
      badge.textContent = String(openN);
      badge.classList.toggle("has-open", openN > 0);
      renderIssuesList(data);
    } catch (err) {
      $("issuesStatusText").textContent = `Error: ${err.message}`;
    }
  }

  function renderIssuesList(data) {
    const list = $("issuesList");
    list.innerHTML = "";
    const issues = data.issues || [];
    $("issuesStatusText").textContent = `${data.filtered_total ?? issues.length} of ${data.total ?? issues.length} flagged issues (${data.open_count ?? 0} open)`;
    $("issuesEmptyState").hidden = issues.length > 0;

    for (const iss of issues) {
      const card = document.createElement("article");
      card.className = `issue-queue-card status-${iss.status}`;
      const [bx, by, bw, bh] = iss.bbox || [0, 0, 0, 0];
      card.innerHTML = `
        <div class="issue-crop-thumb">
          ${
            iss.crop_url
              ? `<img src="${escapeHtml(iss.crop_url)}" alt="Issue ${escapeHtml(iss.id)} crop" loading="lazy" decoding="async" />`
              : `<div class="muted small">No crop</div>`
          }
        </div>
        <div class="issue-queue-body">
          <div class="issue-queue-head">
            <span class="badge issue-cat-badge cat-${escapeHtml(iss.category)}">${escapeHtml(ISSUE_CATEGORY_LABELS[iss.category] || iss.category)}</span>
            <span class="mono small muted">${escapeHtml(iss.id)}</span>
            <span class="mono small muted">${escapeHtml(iss.item_id)}</span>
            <span class="mono small muted">[${bx}, ${by}, ${bw}&times;${bh}] &middot; ${escapeHtml(iss.active_layer)}</span>
          </div>
          <p class="issue-queue-note">${escapeHtml(iss.note)}</p>
          <div class="issue-queue-actions">
            <select class="issue-status-select" aria-label="Issue status">
              ${Object.entries(ISSUE_STATUS_LABELS)
                .map(
                  ([k, lbl]) =>
                    `<option value="${k}" ${iss.status === k ? "selected" : ""}>${escapeHtml(lbl)}</option>`
                )
                .join("")}
            </select>
            <button type="button" class="btn btn-secondary btn-xs" data-open-tile>Open Tile</button>
            <button type="button" class="btn btn-primary-teal btn-xs" data-rerun-verify>Re-run &amp; Verify</button>
            <button type="button" class="btn btn-ghost btn-xs" data-copy-brief>Copy Brief</button>
            <button type="button" class="btn btn-danger-ghost btn-xs" data-delete-issue>Delete</button>
          </div>
        </div>
      `;

      card.querySelector(".issue-status-select").addEventListener("change", async (e) => {
        try {
          await api.training.updateIssue(iss.id, { status: e.target.value });
          showToast(`Updated ${iss.id} -> ${e.target.value}`);
          await loadIssues();
        } catch (err) {
          showToast(`Update failed: ${err.message}`, 3500);
        }
      });

      card.querySelector("[data-open-tile]").addEventListener("click", () => {
        if (iss.item_id.startsWith("upload:")) {
          openUploadInInspector(iss.job_id || iss.item_id.split(":", 1)[1]);
        } else {
          openTileById(iss.item_id, { initialWorkspace: "layers" });
        }
      });

      card.querySelector("[data-rerun-verify]").addEventListener("click", async () => {
        try {
          await api.training.updateIssue(iss.id, { status: "verified" });
          showToast(`Marked ${iss.id} verified and refreshing detection layers…`);
          await loadIssues();
          if (iss.item_id.startsWith("upload:")) {
            openUploadInInspector(iss.job_id || iss.item_id.split(":", 1)[1]);
          } else {
            openTileById(iss.item_id, { initialWorkspace: "layers", forceRefreshLayers: true });
          }
        } catch (err) {
          showToast(`Verify failed: ${err.message}`, 3500);
        }
      });

      card.querySelector("[data-copy-brief]").addEventListener("click", async () => {
        try {
          const res = await api.training.getIssueBrief(iss.id);
          await navigator.clipboard.writeText(res.markdown);
          showToast(`Copied Markdown issue brief for ${iss.id} to clipboard!`);
        } catch (err) {
          showToast(`Copy brief failed: ${err.message}`, 3500);
        }
      });

      card.querySelector("[data-delete-issue]").addEventListener("click", async () => {
        if (!window.confirm(`Delete issue ${iss.id}?`)) return;
        try {
          await api.training.deleteIssue(iss.id);
          showToast(`Deleted ${iss.id}`);
          await loadIssues();
        } catch (err) {
          showToast(`Delete failed: ${err.message}`, 3500);
        }
      });

      list.appendChild(card);
    }
  }

  // -------------------------------------------------------------------------
  // Event Wiring
  // -------------------------------------------------------------------------

  function wireEvents() {
    // Studio top-level tabs
    document.querySelectorAll("#studioNavTabs .studio-nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchStudioSection(btn.dataset.studioTab));
    });

    // Storefront link points dynamically to same host on port 8000
    const sfLink = $("linkStorefrontApp");
    if (sfLink) {
      const proto = window.location.protocol || "http:";
      const host = window.location.hostname || "localhost";
      sfLink.href = `${proto}//${host}:8000/`;
    }

    // Upload Full Schematic modal
    const openUploadSheet = () => {
      resetUploadSheetForm();
      $("uploadSheetDialog").showModal();
    };
    $("btnOpenUploadSheet")?.addEventListener("click", openUploadSheet);
    $("btnEmptyUploadSheet")?.addEventListener("click", openUploadSheet);
    $("btnCloseUploadSheet")?.addEventListener("click", () => $("uploadSheetDialog").close());
    $("btnCancelUploadSheet")?.addEventListener("click", () => $("uploadSheetDialog").close());
    $("uploadSheetDialog")?.addEventListener("click", (e) => {
      if (e.target === $("uploadSheetDialog")) $("uploadSheetDialog").close();
    });

    const dz = $("sheetDropZone");
    const finp = $("sheetFileInput");
    dz?.addEventListener("click", () => finp.click());
    dz?.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz?.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz?.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleChosenSheetFile(file);
    });
    finp?.addEventListener("change", () => {
      if (finp.files?.[0]) handleChosenSheetFile(finp.files[0]);
    });
    $("uploadSheetForm")?.addEventListener("submit", submitUploadSheet);

    // Sheet Tile Map modal close
    $("btnCloseSheetMap")?.addEventListener("click", () => $("sheetMapDialog").close());
    $("btnDoneSheetMap")?.addEventListener("click", () => $("sheetMapDialog").close());
    $("sheetMapDialog")?.addEventListener("click", (e) => {
      if (e.target === $("sheetMapDialog")) $("sheetMapDialog").close();
    });

    // Uploads refresh button
    $("btnRefreshUploads")?.addEventListener("click", () => loadUploads());
    $("btnRefreshSheets")?.addEventListener("click", () => loadSheets());
    $("btnRefreshIssues")?.addEventListener("click", () => loadIssues());

    // Issues filters
    $("issueFilterStatus")?.addEventListener("change", (e) => {
      studioState.issueFilterStatus = e.target.value;
      loadIssues();
    });
    $("issueFilterCategory")?.addEventListener("change", (e) => {
      studioState.issueFilterCategory = e.target.value;
      loadIssues();
    });

    // In-Inspector Flag Issue trigger + issue count shortcut
    $("btnFlagIssue")?.addEventListener("click", () => openFlagIssueModal());
    $("btnInspectorIssuesCount")?.addEventListener("click", () => {
      $("inspectorDialog").close();
      switchStudioSection("issues");
    });

    // Flag Issue modal controls (zoom/pan handled by CropZoomController)
    $("btnCloseFlagIssue")?.addEventListener("click", () => $("flagIssueDialog").close());
    $("btnCancelFlagIssue")?.addEventListener("click", () => $("flagIssueDialog").close());
    $("flagIssueDialog")?.addEventListener("click", (e) => {
      if (e.target === $("flagIssueDialog")) $("flagIssueDialog").close();
    });
    $("btnFlagToggleBackdrop")?.addEventListener("click", () => {
      studioState.flagUseLayerImg = !studioState.flagUseLayerImg;
      $("btnFlagToggleBackdrop").textContent = studioState.flagUseLayerImg
        ? "Show Original Scan"
        : "Show Layer Overlay";
      loadFlagPreviewImage(
        studioState.flagUseLayerImg ? studioState.flagLayerSrc : studioState.flagRawSrc,
        { preserveView: true }
      );
    });
    $("btnFlagPanMode")?.addEventListener("click", () => ensureFlagCropController()?.togglePanMode());
    $("btnFlagZoomOut")?.addEventListener("click", () => ensureFlagCropController()?.zoomOut());
    $("btnFlagZoomReset")?.addEventListener("click", () => ensureFlagCropController()?.reset100());
    $("btnFlagZoomIn")?.addEventListener("click", () => ensureFlagCropController()?.zoomIn());
    $("btnFlagZoomFit")?.addEventListener("click", () => ensureFlagCropController()?.fit());
    $("flagIssueNote")?.addEventListener("input", () => syncFlagSaveState());
    $("flagIssueForm")?.addEventListener("submit", submitFlagIssue);
  }

  return {
    wireEvents,
    refreshStudioBadges,
    switchStudioSection,
    updateInspectorIssueCount,
    openSheetTileMap,
    openFlagIssueModal,
  };
}
