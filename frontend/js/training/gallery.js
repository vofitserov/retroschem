/**
 * RetroSchem Training Data Explorer — Summary, Brand Explorer, Filters & Gallery
 *
 * Owns summary KPIs, origin scope tabs, brand/model explorer, clickable dataset
 * quick-filter cards, multi-facet filter controls, active filter chips,
 * paginated tile card grid, and gallery event listeners.
 */

import { api } from "../api.js";
import {
  $,
  NUM_FMT,
  TASK_LABELS,
  brandBadgeClass,
  classColor,
  el,
  formatKind,
  formatSplit,
  populateSelect,
  shortModelLabel,
  showToast,
  state,
  syncSchemaFromSummary,
  writeFiltersToUrl,
} from "./state.js";

export function createGalleryController({ onOpenTile }) {
  function populateModelSelectForCurrentBrand() {
    const models = state.summary?.models || [];
    const filteredModels = state.filters.brand
      ? models.filter((m) => m.brand === state.filters.brand)
      : models;
    populateSelect(
      $("filterModel"),
      state.filters.origin === "synthetic" ? "All Subtypes" : "All Models",
      filteredModels.map((m) => ({
        value: m.id,
        label: `${m.name} (${NUM_FMT.format(m.count || 0)})`,
      }))
    );
    if (state.filters.model && !filteredModels.some((m) => m.id === state.filters.model)) {
      state.filters.model = "";
    }
    $("filterModel").value = state.filters.model;
  }

  function renderActiveFilterChips() {
    const wrap = $("activeFilterChips");
    wrap.textContent = "";

    const entries = [];
    if (state.filters.dataset) {
      const ds = state.summary?.datasets?.find((d) => d.id === state.filters.dataset);
      entries.push({ key: "dataset", label: `Dataset: ${ds ? ds.name : state.filters.dataset}` });
    }
    if (state.filters.brand) {
      const br = state.summary?.brands?.find((b) => b.id === state.filters.brand);
      entries.push({ key: "brand", label: `Brand: ${br ? br.name : state.filters.brand}` });
    }
    if (state.filters.model) {
      const md = state.summary?.models?.find((m) => m.id === state.filters.model);
      entries.push({ key: "model", label: `Model: ${md ? md.name : state.filters.model}` });
    }
    if (state.filters.split) {
      entries.push({ key: "split", label: `Split: ${formatSplit(state.filters.split)}` });
    }
    if (state.filters.kind) {
      entries.push({ key: "kind", label: `Kind: ${formatKind(state.filters.kind)}` });
    }
    if (state.filters.cls) {
      entries.push({ key: "cls", label: `Class: ${state.filters.cls}` });
    }
    if (state.filters.q.trim()) {
      entries.push({ key: "q", label: `Search: "${state.filters.q.trim()}"` });
    }

    for (const { key, label } of entries) {
      const chip = el("button", "active-chip", `${label} ×`);
      chip.type = "button";
      chip.title = `Remove ${label} filter`;
      chip.addEventListener("click", () => {
        state.filters[key] = "";
        if (key === "brand") state.filters.model = "";
        state.filters.page = 1;
        syncFilterControls();
        writeFiltersToUrl();
        loadItems();
      });
      wrap.appendChild(chip);
    }
  }

  function syncFilterControls() {
    // Sync Origin scope tabs
    for (const tab of $("originTabs").querySelectorAll(".origin-tab")) {
      const active = tab.dataset.origin === state.filters.origin;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    }

    $("filterSearch").value = state.filters.q;
    $("filterDataset").value = state.filters.dataset;
    $("filterBrand").value = state.filters.brand;
    populateModelSelectForCurrentBrand();
    $("filterSplit").value = state.filters.split;
    $("filterKind").value = state.filters.kind;
    $("filterClass").value = state.filters.cls;
    $("pageSizeSelect").value = String(state.filters.page_size);

    const hasActive = Boolean(
      state.filters.dataset ||
      state.filters.brand ||
      state.filters.model ||
      state.filters.split ||
      state.filters.kind ||
      state.filters.cls ||
      state.filters.q.trim()
    );
    $("btnResetFilters").disabled = !hasActive;

    // Sync Brand Explorer active states
    for (const card of $("brandExplorer").querySelectorAll(".brand-card")) {
      const isBrandActive = card.dataset.brand === state.filters.brand && state.filters.brand !== "";
      card.classList.toggle("is-active", isBrandActive);
      const hdrBtn = card.querySelector(".brand-card-header-btn");
      if (hdrBtn) hdrBtn.setAttribute("aria-pressed", isBrandActive ? "true" : "false");
    }
    for (const chip of $("brandExplorer").querySelectorAll(".model-chip")) {
      const active = chip.dataset.model === state.filters.model && state.filters.model !== "";
      chip.setAttribute("aria-pressed", active ? "true" : "false");
    }

    // Sync dataset quick-filter card active states
    for (const btn of $("datasetCards").querySelectorAll(".dataset-card")) {
      const active = btn.dataset.dataset === state.filters.dataset && state.filters.dataset !== "";
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    renderActiveFilterChips();
  }

  function brandCardAccentClass(brandId, origin) {
    if (origin === "synthetic" || brandId === "gemini_ic" || brandId === "synthetic") return "brand-synth";
    if (brandId === "pioneer") return "brand-pioneer";
    if (brandId === "yamaha") return "brand-yamaha";
    if (brandId === "toshiba") return "brand-toshiba";
    return "";
  }

  function renderBrandExplorer(brands) {
    const wrap = $("brandExplorer");
    wrap.textContent = "";
    if (!brands || !brands.length) {
      wrap.appendChild(el("p", "muted", "No brands in current scope."));
      return;
    }

    for (const br of brands) {
      const card = el("div", `brand-card ${brandCardAccentClass(br.id, br.origin)}`);
      card.dataset.brand = br.id;
      const isBrandActive = state.filters.brand === br.id;
      card.classList.toggle("is-active", isBrandActive);

      const hdrBtn = el("button", "brand-card-header-btn");
      hdrBtn.type = "button";
      hdrBtn.setAttribute("aria-pressed", isBrandActive ? "true" : "false");

      const titleWrap = el("span", "brand-card-title-wrap");
      titleWrap.appendChild(el("span", "brand-card-name", br.name || br.id));
      if (br.origin === "synthetic") {
        titleWrap.appendChild(el("span", "split-mini-pill origin-pill-synth", "Synthetic"));
      } else if (state.filters.origin === "all") {
        titleWrap.appendChild(el("span", "split-mini-pill origin-pill-real", "Real"));
      }
      hdrBtn.appendChild(titleWrap);
      hdrBtn.appendChild(el("span", "brand-card-count tabular-nums", `${NUM_FMT.format(br.count || 0)} tiles`));

      hdrBtn.addEventListener("click", () => {
        if (state.filters.brand === br.id && !state.filters.model) {
          state.filters.brand = "";
        } else {
          state.filters.brand = br.id;
          state.filters.model = "";
        }
        state.filters.page = 1;
        syncFilterControls();
        writeFiltersToUrl();
        loadItems();
      });
      card.appendChild(hdrBtn);

      const models = Array.isArray(br.models) ? br.models : [];
      if (models.length > 0) {
        const chipsRow = el("div", "brand-model-chips");
        for (const m of models) {
          const chip = el("button", "model-chip");
          chip.type = "button";
          chip.dataset.model = m.id;
          chip.setAttribute("aria-pressed", state.filters.model === m.id ? "true" : "false");
          const shortName = shortModelLabel(br.name, m.name) || m.name;
          chip.appendChild(document.createTextNode(shortName));
          chip.appendChild(el("span", "model-chip-cnt tabular-nums", NUM_FMT.format(m.count || 0)));
          chip.title = `Filter by ${m.name} (${m.count} tiles)`;
          chip.addEventListener("click", () => {
            if (state.filters.model === m.id) {
              state.filters.model = "";
            } else {
              state.filters.brand = br.id;
              state.filters.model = m.id;
            }
            state.filters.page = 1;
            syncFilterControls();
            writeFiltersToUrl();
            loadItems();
          });
          chipsRow.appendChild(chip);
        }
        card.appendChild(chipsRow);
      }

      wrap.appendChild(card);
    }
  }

  function renderSummary(data) {
    const origins = data.origins || {};
    $("originCountReal").textContent = NUM_FMT.format(origins.real ?? 0);
    $("originCountSynthetic").textContent = NUM_FMT.format(origins.synthetic ?? 0);
    $("originCountAll").textContent = NUM_FMT.format(origins.all ?? data.total_tiles ?? 0);
    $("navTotalTiles").textContent = NUM_FMT.format(origins.all ?? data.total_tiles ?? 0);

    // Scope-aware headings & KPI copy
    const scope = data.origin || state.filters.origin || "real";
    if (scope === "synthetic") {
      $("heroEyebrow").textContent = "Synthetically Generated Datasets · Separated from Real Vintage Scans";
      $("heroSubtitle").textContent =
        "Inspect programmatically synthesized 26-class schematic scenes, crystal/bridge specialists, 5-class YOLO-Text tiles, and Gemini AI-generated DIP/SIP IC tiles — kept strictly isolated from real schematics.";
      $("kpiTotalLabel").textContent = "Synthetic Tiles";
      $("kpiTotalSub").textContent = "Procedural + Gemini AI generated";
      $("brandExplorerHeading").textContent = "Synthetic Generators & Subtypes";
      $("brandExplorerHint").textContent = "Click a synthetic source or specialist subtype to filter";
      $("datasetCardsHeading").textContent = "Synthetic Datasets";
    } else if (scope === "all") {
      $("heroEyebrow").textContent = "Unified Training Data Catalog · Real Schematics + Synthetic Datasets";
      $("heroSubtitle").textContent =
        "Viewing the combined catalog across all real vintage receiver schematics and synthetically generated datasets. Switch to Real Schematics or Synthetic Datasets above to isolate either source.";
      $("kpiTotalLabel").textContent = "All Catalog Tiles";
      $("kpiTotalSub").textContent = `${NUM_FMT.format(origins.real ?? 0)} real + ${NUM_FMT.format(origins.synthetic ?? 0)} synthetic`;
      $("brandExplorerHeading").textContent = "Brands & Synthetic Sources";
      $("brandExplorerHint").textContent = "Real receiver brands and synthetic generators labeled separately";
      $("datasetCardsHeading").textContent = "All Datasets (Real & Synthetic)";
    } else {
      $("heroEyebrow").textContent = "Real Vintage Service Manuals · 14 Schematics · Pioneer · Yamaha · Toshiba";
      $("heroSubtitle").textContent =
        "Browse every labeled real-schematic training tile across Pioneer, Yamaha, and Toshiba models, with synthetically generated datasets kept cleanly separate. Open any tile to inspect YOLO-Pose keypoints, Gemini audits, OCR text boxes, external ports, or the step-by-step live conversion pipeline.";
      $("kpiTotalLabel").textContent = "Real Schematic Tiles";
      $("kpiTotalSub").textContent = "Train, val & held-out eval";
      $("brandExplorerHeading").textContent = "Explore by Brand & Receiver Model";
      $("brandExplorerHint").textContent = "Click a brand or specific receiver model to filter tiles";
      $("datasetCardsHeading").textContent = "Real-Schematic Datasets";
    }

    $("kpiTotalTiles").textContent = NUM_FMT.format(data.total_tiles || 0);
    $("kpiYoloLabels").textContent = NUM_FMT.format(data.total_yolo_labels || 0);
    $("kpiOcrTexts").textContent = NUM_FMT.format(data.total_ocr_texts || 0);
    $("kpiGeminiObjects").textContent = NUM_FMT.format(data.total_gemini_objects || 0);
    $("kpiExternalPorts").textContent = NUM_FMT.format(data.total_external_ports || 0);

    // Brand & Model Explorer
    renderBrandExplorer(data.brands || []);

    // Dataset quick-filter cards
    const cardsWrap = $("datasetCards");
    cardsWrap.textContent = "";
    for (const ds of data.datasets || []) {
      const btn = el("button", "dataset-card");
      btn.type = "button";
      btn.dataset.dataset = ds.id;
      btn.setAttribute("aria-pressed", state.filters.dataset === ds.id ? "true" : "false");

      const top = el("div", "dataset-card-top");
      top.appendChild(el("span", "dataset-card-name", ds.name || ds.id));
      top.appendChild(el("span", "dataset-card-count tabular-nums", `${NUM_FMT.format(ds.count || 0)} tiles`));
      btn.appendChild(top);

      if (ds.description) {
        btn.appendChild(el("p", "dataset-card-desc", ds.description));
      }

      const splits = el("div", "dataset-card-splits");
      if (ds.origin === "synthetic") {
        splits.appendChild(el("span", "split-mini-pill origin-pill-synth", "Synthetic"));
      } else if (scope === "all") {
        splits.appendChild(el("span", "split-mini-pill origin-pill-real", "Real"));
      }
      if (ds.task && TASK_LABELS[ds.task]) {
        splits.appendChild(el("span", "split-mini-pill", TASK_LABELS[ds.task]));
      }
      if ((ds.train || 0) > 0) {
        splits.appendChild(el("span", "split-mini-pill split-train tabular-nums", `${ds.train} train`));
      }
      if ((ds.val || 0) > 0) {
        splits.appendChild(el("span", "split-mini-pill split-val tabular-nums", `${ds.val} val`));
      }
      if ((ds.eval || 0) > 0) {
        splits.appendChild(el("span", "split-mini-pill split-eval tabular-nums", `${ds.eval} eval`));
      }
      btn.appendChild(splits);

      btn.addEventListener("click", () => {
        state.filters.dataset = state.filters.dataset === ds.id ? "" : ds.id;
        state.filters.page = 1;
        syncFilterControls();
        writeFiltersToUrl();
        loadItems();
      });

      cardsWrap.appendChild(btn);
    }

    // Filter dropdowns
    populateSelect(
      $("filterDataset"),
      "All Datasets",
      (data.datasets || []).map((d) => ({
        value: d.id,
        label: `${d.name || d.id} (${NUM_FMT.format(d.count || 0)})`,
      }))
    );

    populateSelect(
      $("filterBrand"),
      scope === "synthetic" ? "All Generators" : "All Brands",
      (data.brands || []).map((b) => ({
        value: b.id,
        label: `${b.name || b.id} (${NUM_FMT.format(b.count || 0)})`,
      }))
    );

    populateModelSelectForCurrentBrand();

    populateSelect(
      $("filterSplit"),
      "All Splits",
      (data.splits || []).map((s) => ({
        value: s.id,
        label: `${formatSplit(s.id)} (${NUM_FMT.format(s.count || 0)})`,
      }))
    );

    populateSelect(
      $("filterKind"),
      "All Kinds",
      (data.kinds || []).map((k) => ({
        value: k.id,
        label: `${formatKind(k.id)} (${NUM_FMT.format(k.count || 0)})`,
      }))
    );

    populateSelect(
      $("filterClass"),
      "All Classes",
      (data.classes || []).map((c) => ({
        value: c.name,
        label: `${c.name} (${NUM_FMT.format(c.count || 0)})`,
      }))
    );
  }

  async function loadSummary(originOverride = null) {
    const origin = originOverride || state.filters.origin || "real";
    try {
      const data = await api.training.summary({ origin });
      state.summary = data;
      syncSchemaFromSummary(data);
      renderSummary(data);
      syncFilterControls();
    } catch (err) {
      $("datasetCards").textContent = "";
      const msg = el("div", "state-card state-error");
      msg.style.gridColumn = "1 / -1";
      msg.appendChild(el("strong", "", "Could not load training dataset summary"));
      msg.appendChild(el("p", "muted", String(err.message || err)));
      $("datasetCards").appendChild(msg);
    }
  }

  async function switchOrigin(nextOrigin) {
    if (!["real", "synthetic", "all"].includes(nextOrigin) || nextOrigin === state.filters.origin) return;
    state.filters.origin = nextOrigin;
    state.filters.dataset = "";
    state.filters.brand = "";
    state.filters.model = "";
    state.filters.kind = "";
    state.filters.split = "";
    state.filters.page = 1;
    syncFilterControls();
    writeFiltersToUrl();
    await Promise.all([loadSummary(nextOrigin), loadItems()]);
  }

  async function refreshCatalogFromServer() {
    const btn = $("btnRefreshCatalog");
    btn.disabled = true;
    btn.textContent = "Refreshing…";
    try {
      await api.training.refreshCatalog();
      state.detailCache.clear();
      await Promise.all([loadSummary(state.filters.origin), loadItems()]);
      showToast("Training catalog rebuilt from disk", 2600);
    } catch (err) {
      showToast(`Catalog refresh failed: ${err.message || err}`, 3600, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "↻ Refresh Catalog";
    }
  }

  function renderSkeletons(count = 12) {
    const grid = $("tileGrid");
    grid.setAttribute("aria-busy", "true");
    grid.textContent = "";
    const frag = document.createDocumentFragment();
    for (let i = 0; i < count; i++) {
      const card = el("div", "tile-skeleton");
      card.setAttribute("aria-hidden", "true");
      card.appendChild(el("div", "tile-skeleton-thumb"));
      const lines = el("div", "tile-skeleton-lines");
      lines.appendChild(el("div", "skel-line w-75"));
      lines.appendChild(el("div", "skel-line w-50"));
      lines.appendChild(el("div", "skel-line w-90"));
      card.appendChild(lines);
      frag.appendChild(card);
    }
    grid.appendChild(frag);
  }

  function buildTileCard(item, index) {
    const article = el("article", "tile-card");
    const btn = el("button", "tile-card-btn");
    btn.type = "button";
    btn.setAttribute(
      "aria-label",
      `Inspect ${item.tile_id}, ${item.brand_name || item.brand || ""}, ${item.label_count || 0} labels`
    );

    // Thumbnail stage
    const thumbWrap = el("div", "tile-thumb-wrap");
    const img = document.createElement("img");
    img.src = item.thumb_url || item.image_url || "";
    img.alt = `${item.brand_name || "Schematic"} tile ${item.tile_id}`;
    img.loading = "lazy";
    img.decoding = "async";
    img.addEventListener("error", () => {
      if (item.image_url && img.src !== item.image_url && !img.dataset.fallbackTried) {
        img.dataset.fallbackTried = "1";
        img.src = item.image_url;
      }
    });
    thumbWrap.appendChild(img);

    // Top badges overlay
    const topOverlay = el("div", "thumb-overlay-top");
    const leftBadges = el("div", "thumb-badges-left");
    if (item.brand_name || item.brand) {
      leftBadges.appendChild(el("span", `badge ${brandBadgeClass(item.brand)}`, item.brand_name || item.brand));
    }
    const shortModel = shortModelLabel(item.brand_name, item.model_name);
    if (shortModel) {
      leftBadges.appendChild(el("span", "badge badge-model-mini", shortModel));
    }
    topOverlay.appendChild(leftBadges);

    const rightBadges = el("div", "thumb-badges-right");
    if (item.origin === "synthetic" && state.filters.origin === "all") {
      rightBadges.appendChild(el("span", "badge badge-origin-synth", "Synth"));
    }
    if (item.split) {
      const splitCls =
        item.split === "eval"
          ? "badge-split-eval"
          : item.split === "val"
            ? "badge-split-val"
            : "badge-split-train";
      rightBadges.appendChild(el("span", `badge ${splitCls}`, formatSplit(item.split)));
    }
    if (item.kind === "hard_negative") {
      rightBadges.appendChild(el("span", "badge badge-kind-hn", "Hard Neg"));
    } else if (item.kind === "external_ports") {
      rightBadges.appendChild(el("span", "badge badge-kind-ports", "Ext Ports"));
    } else if (item.kind === "ocr_text" || item.kind === "synth_text") {
      rightBadges.appendChild(el("span", "badge badge-kind-ocr", item.kind === "synth_text" ? "5-Cls Text" : "OCR"));
    }
    if (item.has_backup) {
      rightBadges.appendChild(el("span", "badge badge-edited", "Edited"));
    }
    topOverlay.appendChild(rightBadges);
    thumbWrap.appendChild(topOverlay);

    // Bottom badges overlay
    const botOverlay = el("div", "thumb-overlay-bottom");
    let countText = "";
    if (item.kind === "external_ports" || ((item.external_port_count || 0) > 0 && (item.yolo_label_count || 0) === 0)) {
      const pCount = item.external_port_count || item.label_count || 0;
      countText = `${pCount} port${pCount === 1 ? "" : "s"}`;
    } else if (item.kind === "hard_negative" && (item.label_count || 0) === 0) {
      countText = "0 labels (HN)";
    } else if ((item.yolo_label_count || 0) === 0 && (item.ocr_text_count || 0) > 0) {
      const oCount = item.ocr_text_count || 0;
      countText = `${oCount} text box${oCount === 1 ? "" : "es"}`;
    } else {
      const lCount = item.yolo_label_count ?? item.label_count ?? 0;
      countText = `${lCount} label${lCount === 1 ? "" : "s"}`;
    }
    botOverlay.appendChild(el("span", "badge badge-count tabular-nums", countText));

    if (item.width && item.height) {
      botOverlay.appendChild(el("span", "badge badge-res tabular-nums", `${item.width}×${item.height}`));
    }
    thumbWrap.appendChild(botOverlay);
    btn.appendChild(thumbWrap);

    // Card body
    const body = el("div", "tile-body");
    const titleRow = el("div", "tile-title-row");
    const title = el("h3", "tile-title", item.tile_id);
    title.title = item.tile_id;
    titleRow.appendChild(title);
    body.appendChild(titleRow);

    const submeta = el("div", "tile-submeta");
    submeta.appendChild(el("span", "", item.dataset_name || item.dataset || ""));
    if ((item.gemini_object_count || 0) > 0) {
      submeta.appendChild(el("span", "mono", `· ${item.gemini_object_count} audited`));
    }
    if ((item.ocr_text_count || 0) > 0 && (item.yolo_label_count || 0) > 0) {
      submeta.appendChild(el("span", "mono", `· ${item.ocr_text_count} OCR`));
    }
    if (item.has_pass1_overlay || item.has_pass2_overlay) {
      const label =
        item.has_pass1_overlay && item.has_pass2_overlay
          ? "Pass 1/2"
          : item.has_pass2_overlay
            ? "Audit PNG"
            : "Pass 1";
      submeta.appendChild(el("span", "overlay-tag-mini", label));
    }
    body.appendChild(submeta);

    // Top class breakdown pills
    const classEntries = Object.entries(item.class_counts || {})
      .filter(([, cnt]) => cnt > 0)
      .sort((a, b) => b[1] - a[1]);

    if (classEntries.length > 0) {
      const row = el("div", "pill-row");
      const maxShow = 5;
      for (const [cls, cnt] of classEntries.slice(0, maxShow)) {
        const pill = el("span", "cls-pill tabular-nums");
        const dot = el("span", "cls-dot");
        dot.style.background = classColor(cls);
        pill.appendChild(dot);
        pill.appendChild(document.createTextNode(`${cls} ${cnt}`));
        row.appendChild(pill);
      }
      if (classEntries.length > maxShow) {
        row.appendChild(el("span", "cls-pill", `+${classEntries.length - maxShow}`));
      }
      body.appendChild(row);
    }

    // Part numbers
    const parts = Array.isArray(item.part_numbers) ? item.part_numbers.filter(Boolean) : [];
    if (parts.length > 0) {
      const row = el("div", "pill-row");
      const maxParts = 4;
      for (const pn of parts.slice(0, maxParts)) {
        row.appendChild(el("span", "part-pill", pn));
      }
      if (parts.length > maxParts) {
        row.appendChild(el("span", "cls-pill", `+${parts.length - maxParts} parts`));
      }
      body.appendChild(row);
    }

    // Note or audit summary preview
    const excerpt = item.notes || item.audit_summary || "";
    if (excerpt) {
      body.appendChild(el("p", "tile-note", excerpt));
    }

    btn.appendChild(body);
    btn.addEventListener("click", () => {
      state.lastOpenerEl = btn;
      onOpenTile(index, { initialWorkspace: "labels" });
    });

    article.appendChild(btn);

    // Quick-action footer bar with 1-click jump straight into the step-by-step pipeline view
    const footer = el("div", "tile-card-footer");
    footer.appendChild(el("span", "tile-card-footer-hint", "Labels"));
    const layersBtn = el("button", "tile-layers-btn", "Pipeline");
    layersBtn.type = "button";
    layersBtn.title = "Open step-by-step pipeline viewer for this tile";
    layersBtn.setAttribute("aria-label", `Inspect pipeline steps for ${item.tile_id}`);
    layersBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      state.lastOpenerEl = layersBtn;
      onOpenTile(index, { initialWorkspace: "layers" });
    });
    footer.appendChild(layersBtn);
    article.appendChild(footer);

    return article;
  }

  function renderGallery() {
    const grid = $("tileGrid");
    grid.textContent = "";
    grid.setAttribute("aria-busy", "false");

    if (!state.items.length) {
      $("galleryEmpty").hidden = false;
      $("paginationBar").hidden = true;
      $("resultsStatus").textContent = "0 matching tiles";
      return;
    }

    $("galleryEmpty").hidden = true;
    const start = (state.filters.page - 1) * state.filters.page_size + 1;
    const end = Math.min(state.total, start + state.items.length - 1);
    $("resultsStatus").textContent = `Showing ${NUM_FMT.format(start)}–${NUM_FMT.format(end)} of ${NUM_FMT.format(state.total)} tiles`;

    const frag = document.createDocumentFragment();
    state.items.forEach((item, idx) => {
      frag.appendChild(buildTileCard(item, idx));
    });
    grid.appendChild(frag);
  }

  function renderPagination() {
    const bar = $("paginationBar");
    bar.hidden = state.total === 0;

    $("btnPrevPage").disabled = state.filters.page <= 1;
    $("btnNextPage").disabled = state.filters.page >= state.pages;
    $("paginationInfo").textContent = `Page ${state.filters.page} of ${state.pages}`;

    const pagesWrap = $("paginationPages");
    pagesWrap.textContent = "";

    const totalPages = state.pages;
    const curr = state.filters.page;
    const nums = new Set([1, totalPages, curr - 1, curr, curr + 1]);
    const sorted = [...nums].filter((n) => n >= 1 && n <= totalPages).sort((a, b) => a - b);

    let prev = 0;
    for (const n of sorted) {
      if (prev && n - prev > 1) {
        pagesWrap.appendChild(el("span", "page-ellipsis", "…"));
      }
      const b = el("button", `page-num-btn${n === curr ? " active" : ""}`, String(n));
      b.type = "button";
      b.setAttribute("aria-label", `Go to page ${n}`);
      if (n === curr) b.setAttribute("aria-current", "page");
      b.addEventListener("click", () => {
        if (n !== state.filters.page) {
          state.filters.page = n;
          writeFiltersToUrl();
          loadItems();
          window.scrollTo({ top: 0, behavior: "smooth" });
        }
      });
      pagesWrap.appendChild(b);
      prev = n;
    }
  }

  async function loadItems() {
    if (state.itemsAbort) {
      state.itemsAbort.abort();
    }
    const controller = new AbortController();
    state.itemsAbort = controller;

    $("galleryError").hidden = true;
    $("galleryEmpty").hidden = true;
    renderSkeletons(Math.min(12, state.filters.page_size));

    const params = new URLSearchParams();
    if (state.filters.origin) params.set("origin", state.filters.origin);
    if (state.filters.dataset) params.set("dataset", state.filters.dataset);
    if (state.filters.brand) params.set("brand", state.filters.brand);
    if (state.filters.model) params.set("model", state.filters.model);
    if (state.filters.split) params.set("split", state.filters.split);
    if (state.filters.kind) params.set("kind", state.filters.kind);
    if (state.filters.cls) params.set("cls", state.filters.cls);
    if (state.filters.q.trim()) params.set("q", state.filters.q.trim());
    params.set("page", String(state.filters.page));
    params.set("page_size", String(state.filters.page_size));

    try {
      const data = await api.training.listItems(Object.fromEntries(params.entries()), {
        signal: controller.signal,
      });

      state.total = data.total || 0;
      state.pages = Math.max(1, data.pages || 1);
      state.filters.page = data.page || 1;
      state.items = Array.isArray(data.items) ? data.items : [];

      renderGallery();
      renderPagination();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      $("tileGrid").textContent = "";
      $("tileGrid").setAttribute("aria-busy", "false");
      $("paginationBar").hidden = true;
      $("galleryErrorMsg").textContent = `Request failed: ${err.message || err}`;
      $("galleryError").hidden = false;
      $("resultsStatus").textContent = "Failed to load tiles.";
    }
  }

  function resetAllFilters() {
    state.filters.dataset = "";
    state.filters.brand = "";
    state.filters.model = "";
    state.filters.split = "";
    state.filters.kind = "";
    state.filters.cls = "";
    state.filters.q = "";
    state.filters.page = 1;
    syncFilterControls();
    writeFiltersToUrl();
    loadItems();
  }

  function wireGalleryEvents() {
    // Origin Scope Tabs (Real Schematics | Synthetic Datasets | All Data)
    $("originTabs").addEventListener("click", (e) => {
      const tab = e.target.closest(".origin-tab");
      if (!tab || !tab.dataset.origin) return;
      switchOrigin(tab.dataset.origin);
    });
    $("btnRefreshCatalog").addEventListener("click", refreshCatalogFromServer);

    // Prevent form submission reload
    $("filterForm").addEventListener("submit", (e) => {
      e.preventDefault();
    });

    // Debounced live search
    let searchTimer = null;
    $("filterSearch").addEventListener("input", (e) => {
      const val = e.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.filters.q = val;
        state.filters.page = 1;
        syncFilterControls();
        writeFiltersToUrl();
        loadItems();
      }, 220);
    });

    // Select filters
    const selectBindings = [
      ["filterDataset", "dataset"],
      ["filterBrand", "brand"],
      ["filterModel", "model"],
      ["filterSplit", "split"],
      ["filterKind", "kind"],
      ["filterClass", "cls"],
    ];
    for (const [id, key] of selectBindings) {
      $(id).addEventListener("change", (e) => {
        state.filters[key] = e.target.value;
        if (key === "brand") {
          state.filters.model = "";
        } else if (key === "model" && e.target.value) {
          const md = state.summary?.models?.find((m) => m.id === e.target.value);
          if (md && md.brand) state.filters.brand = md.brand;
        }
        state.filters.page = 1;
        syncFilterControls();
        writeFiltersToUrl();
        loadItems();
      });
    }

    $("pageSizeSelect").addEventListener("change", (e) => {
      const val = parseInt(e.target.value, 10);
      state.filters.page_size = val === 48 ? 48 : 24;
      state.filters.page = 1;
      writeFiltersToUrl();
      loadItems();
    });

    $("btnResetFilters").addEventListener("click", resetAllFilters);
    $("btnEmptyReset").addEventListener("click", resetAllFilters);
    $("btnRetryLoad").addEventListener("click", () => {
      if (!state.summary) loadSummary();
      loadItems();
    });

    // Pagination
    $("btnPrevPage").addEventListener("click", () => {
      if (state.filters.page > 1) {
        state.filters.page -= 1;
        writeFiltersToUrl();
        loadItems();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
    $("btnNextPage").addEventListener("click", () => {
      if (state.filters.page < state.pages) {
        state.filters.page += 1;
        writeFiltersToUrl();
        loadItems();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  }

  return {
    populateModelSelectForCurrentBrand,
    syncFilterControls,
    renderActiveFilterChips,
    loadSummary,
    switchOrigin,
    refreshCatalogFromServer,
    renderBrandExplorer,
    renderSummary,
    renderSkeletons,
    loadItems,
    renderGallery,
    renderPagination,
    resetAllFilters,
    wireGalleryEvents,
  };
}
