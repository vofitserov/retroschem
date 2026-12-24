/**
 * RetroSchem Pipeline Step Metadata & Step Contents Explorer Catalog Module
 *
 * Pure metadata, catalog normalization, metric pills, sub-filters, paginated
 * HTML table builders, accordion/single-step explorer renderer, and parts
 * inventory table renderer shared by `layered_viewer.js` and `app.js`.
 */

/**
 * Exact runtime execution order of the RetroSchem pipeline (Steps 1 -> 6).
 * Note: `meta.layers.catalog` preserves legacy `stage` 1..5 IDs for API compatibility;
 * the UI always orders tabs, gallery cards, accordions, and Prev/Next stepping by this array.
 */
export const PIPELINE_STEPS = Object.freeze([
  {
    step: 1,
    viewId: "original",
    catalogId: null,
    short: "Scan",
    title: "Original Scan",
    inputShort: "Uploaded image · no erasure",
    input: "Uploaded image (deskewed / cropped; neither text nor dotted lines are removed)",
    engine: "Preprocess only (outline removal deferred)",
    diagnose: "Check scan contrast, skew, DPI, or clipping before any model runs.",
  },
  {
    step: 2,
    viewId: "layer_text",
    catalogId: "layer_text",
    short: "OCR",
    title: "Text & OCR",
    inputShort: "Original scan · dotted lines intact",
    input: "Original grayscale scan (dotted lines & text intact)",
    engine: "Multi-orientation OCR (H / V) + wire-safe text masker",
    diagnose: "Missing or misread RefDes, values, or vertical labels start here. Magenta marks glyphs masked out for Step 3's YOLO input.",
    auxView: { viewId: "layer_text_removed", label: "Text-masked input" },
  },
  {
    step: 3,
    viewId: "layer_components",
    catalogId: "layer_components",
    short: "Components",
    title: "Components & Topology",
    inputShort: "Text-masked gray · dotted lines intact",
    input: "Text-masked grayscale (dotted lines intact); IC pin digits & external ports read original scan",
    engine: "YOLOv11n-pose + fusion + IC pin reader + external ports",
    diagnose: "Missing symbols, wrong class/rotation, or misplaced pins/junctions start here. Toggle the text-masked input to check if OCR erasure clipped a symbol.",
    auxView: { viewId: "layer_text_removed", label: "Text-masked input" },
  },
  {
    step: 4,
    viewId: "layer_background",
    catalogId: "layer_background",
    short: "Outlines",
    title: "Non-Wire Outlines",
    inputShort: "Original BGR + body masks · soft-blocked",
    input: "Original BGR scan + Step 3 component body masks (cached once for Step 5)",
    engine: "wire_field.onnx (6-ch CNN, ch 5 non_wire_outline)",
    diagnose: "Runs AFTER YOLO — never erased before OCR or YOLO. Check if a real wire was wrongly highlighted orange (false block) or a dashed border / shield box was missed.",
  },
  {
    step: 5,
    viewId: "layer_lines",
    catalogId: "layer_lines",
    short: "Wires",
    title: "Wires & Nets",
    inputShort: "Cached 6-ch wire_field + text-masked binary",
    input: "Cached 6-ch wire_field probabilities (directional outline soft-blocking) + text-masked binary + external ports",
    engine: "Soft-cost 2-layer Dijkstra + Kruskal + Steiner A* router",
    diagnose: "Unwired pins, shorts across dashed dividers/crossings, or wrong net merges start here.",
    auxView: { viewId: "wires", label: "Wire-only overlay" },
  },
  {
    step: 6,
    viewId: "detections",
    catalogId: "detections",
    short: "Values",
    title: "Values & RefDes",
    inputShort: "Components + OCR + routed nets",
    input: "Step 3 components + Step 2 OCR tokens + Step 5 routed nets",
    engine: "Proximity RefDes / value / part-# association (zero auto-numbers)",
    diagnose: "Wrong RefDes or value attached to a component (when Step 2 OCR read it correctly) starts here.",
    auxView: { viewId: "schematic", label: "Open schematic →" },
  },
]);

export const AUX_STEP_VIEWS = Object.freeze({
  layer_text_removed: {
    badge: "STEP 2 → 3 INPUT",
    title: "Text-Masked Grayscale (no_text_gray)",
    defaultParent: "layer_components",
    input: "Original grayscale minus OCR-masked glyphs (wires healed; dotted/dashed lines intact)",
    engine: "Used by YOLOv11n-pose (Step 3) and analytical wire cost field (Step 5) — NOT used by OCR, IC pins, or 6-ch wire_field.onnx",
    diagnose: "Check whether text masking accidentally erased part of a resistor, capacitor, or wire.",
    prevView: { viewId: "layer_text", label: "← Step 2: OCR" },
    nextView: { viewId: "layer_components", label: "Step 3: Components →" },
  },
  wires: {
    badge: "STEP 5 OVERLAY",
    title: "Traced Wire Graph",
    defaultParent: "layer_lines",
    input: "Original scan + Step 5 traced segments, junctions & crossings",
    engine: "Soft-cost 2-layer wire tracer",
    diagnose: "Compare traced wire centerlines directly against the underlying scan ink.",
    prevView: { viewId: "layer_lines", label: "← Step 5: Wires" },
    nextView: { viewId: "detections", label: "Step 6: Values →" },
  },
});

export const EXECUTION_CATALOG_ORDER = Object.freeze([
  "layer_text",
  "layer_components",
  "layer_background",
  "layer_lines",
  "detections",
]);

export function getExecutionStepNum(catalogId) {
  const found = PIPELINE_STEPS.find((s) => s.catalogId === catalogId || s.viewId === catalogId);
  return found ? found.step : 99;
}

export function orderCatalogForExecution(catalog) {
  const list = Array.isArray(catalog) ? [...catalog] : [];
  list.sort((a, b) => {
    const ia = EXECUTION_CATALOG_ORDER.indexOf(a?.id);
    const ib = EXECUTION_CATALOG_ORDER.indexOf(b?.id);
    const ra = ia === -1 ? 99 : ia;
    const rb = ib === -1 ? 99 : ib;
    return ra - rb;
  });
  return list;
}

export function isNeuralOutlinesSummary(summary) {
  if (!summary || typeof summary !== "object") return false;
  if (summary.neural_outlines_used) return true;
  const cbk = summary.counts_by_kind || {};
  return Object.prototype.hasOwnProperty.call(cbk, "neural_outline") && Number(cbk.neural_outline) >= 0;
}

export function getStepDisplay(catalogId, fallbackShort, fallbackTitle) {
  const def = PIPELINE_STEPS.find((s) => s.catalogId === catalogId || s.viewId === catalogId);
  return {
    short: def?.short || fallbackShort || fallbackTitle || catalogId,
    title: def?.title || fallbackTitle || catalogId,
  };
}

export const LAYER_LEGENDS = Object.freeze({
  layer_background: [
    { sw: "sw-orange", label: "Non-Wire Outline (NN soft-blocked)" },
    { sw: "sw-teal", label: "Untouched Circuit Ink" },
    { sw: "sw-purple", label: "Excluded Non-Circuit Block" },
  ],
  layer_text: [
    { sw: "sw-blue", label: "RefDes" },
    { sw: "sw-green", label: "Nominal Value" },
    { sw: "sw-purple", label: "Part # / IC" },
    { sw: "sw-orange", label: "Voltage / Port" },
    { sw: "sw-magenta", label: "Masked for YOLO Input" },
  ],
  layer_text_removed: [
    { sw: "sw-teal", label: "Text-Masked Grayscale (YOLO Input Only)" },
    { sw: "sw-green", label: "Dotted Lines & Wires Intact" },
  ],
  layer_components: [
    { sw: "sw-blue", label: "Component" },
    { sw: "sw-teal", label: "VarRes / VarCap" },
    { sw: "sw-orange", label: "Cap (+) Polarity" },
    { sw: "sw-green", label: "Dot / T Junction" },
    { sw: "sw-red", label: "Crossing" },
    { sw: "sw-cyan", label: "External Port" },
  ],
  layer_lines: [
    { sw: "sw-teal", label: "Connected Net Wire" },
    { sw: "sw-green", label: "Junction Node" },
    { sw: "sw-red", label: "Insulated Crossing" },
    { sw: "sw-purple", label: "External Port" },
    { sw: "sw-orange", label: "Soft-Blocked Outline" },
  ],
  wires: [
    { sw: "sw-teal", label: "Traced Wire Segment" },
    { sw: "sw-green", label: "Junction" },
    { sw: "sw-red", label: "Insulated Crossing" },
  ],
  detections: [
    { sw: "sw-blue", label: "Labeled Component" },
    { sw: "sw-yellow", label: "Pin Keypoint" },
    { sw: "sw-orange", label: "Cap (+) / Variable" },
    { sw: "sw-green", label: "Junction" },
    { sw: "sw-red", label: "Insulated Crossing" },
  ],
});

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function escapeAttr(str) {
  return escapeHtml(str).replaceAll("'", "&#39;");
}

function appendCacheBust(url, cacheBust) {
  if (!url || !cacheBust) return url || "";
  if (url.startsWith("data:") || url.startsWith("blob:")) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}v=${encodeURIComponent(String(cacheBust))}`;
}

export function formatResolutionBadge(nw, nh, meta) {
  if (!nw || !nh) return "";
  const ow = meta?.orig_width || 0;
  const oh = meta?.orig_height || 0;
  if (ow > 0 && oh > 0) {
    if (nw >= ow && nh >= oh) {
      if (nw === ow && nh === oh) return `${nw}×${nh} · Full Scale`;
      const ratio = Math.max(nw / ow, nh / oh);
      return ratio >= 1.05
        ? `${nw}×${nh} · ${ratio.toFixed(1)}× Scale`
        : `${nw}×${nh} · Full Scale`;
    }
    const pct = Math.max(1, Math.round((nw / ow) * 100));
    return `${nw}×${nh} · ${pct}%`;
  }
  return `${nw}×${nh} · Full Scale`;
}

export function getJobLayerUrl(job, layer, cacheBust = null) {
  if (!job) return "";
  const raw = job.preview_urls?.[layer] || job.previews?.[layer] || "";
  return appendCacheBust(raw, cacheBust);
}

export function getJobOriginalUrl(job, cacheBust = null) {
  if (!job) return null;
  const raw =
    job.preview_urls?.original ||
    job.gif_b64 ||
    job.underlay_image ||
    job.previews?.original ||
    null;
  return raw ? appendCacheBust(raw, cacheBust) : null;
}

export function buildDetectionCatalog(job, symbolLib = {}) {
  const rawCatalog = job?.meta?.layers?.catalog;
  if (Array.isArray(rawCatalog) && rawCatalog.length > 0) {
    return rawCatalog;
  }
  // Graceful fallback for older cached jobs without meta.layers.catalog
  const meta = job?.meta || {};
  const layers = meta.layers || {};
  const bg = layers.background || {};
  const tx = layers.text || {};
  const cp = layers.components || {};
  const ln = layers.lines || {};
  const lb = layers.labeling || {};
  const sch = job?.schematic || {};
  const comps = Array.isArray(sch.components) ? sch.components : [];
  const wires = Array.isArray(sch.wires) ? sch.wires : [];
  const juncs = Array.isArray(sch.junctions) ? sch.junctions : [];
  const notes = Array.isArray(sch.notes) ? sch.notes : [];
  const ocrTokens = Array.isArray(job?.ocr_tokens) ? job.ocr_tokens : [];
  const ercNets = Array.isArray(job?.erc?.nets) ? job.erc.nets : [];

  const byType = {};
  let varresCnt = 0;
  let varcapCnt = 0;
  let polcapCnt = 0;
  let labeledCnt = 0;
  let unlabeledCnt = 0;
  let valuesCnt = 0;
  let partNumCnt = 0;
  const plusMarks = [];

  const compItems = comps.map((c) => {
    const t = c.type || "res";
    byType[t] = (byType[t] || 0) + 1;
    if (t === "varres") varresCnt += 1;
    if (t === "varcap") varcapCnt += 1;
    if (t === "polcap") polcapCnt += 1;
    const ref = (c.refdes || "").trim();
    if (ref) labeledCnt += 1;
    else unlabeledCnt += 1;
    if ((c.value || "").trim()) valuesCnt += 1;
    if ((c.part_number || "").trim()) partNumCnt += 1;
    const pm = c.annotations?.plus_mark || null;
    if (pm) {
      plusMarks.push({
        element_id: c.id,
        comp_id: c.id,
        refdes: ref,
        x: pm.x ?? c.x,
        y: pm.y ?? c.y,
        bbox: pm.bbox || null,
        side: pm.side || c.annotations?.positive_terminal_side || "?",
        confidence: pm.confidence ?? c.confidence ?? 0.9,
      });
    }
    return {
      id: c.id,
      element_id: c.id,
      type: t,
      refdes: ref,
      refdes_source: c.annotations?.refdes_source || (ref ? "ocr" : "none"),
      value: c.value || "",
      part_number: c.part_number || null,
      model: c.model || null,
      rotation: c.rotation || "R0",
      confidence: c.confidence ?? 1.0,
      bbox: c.annotations?.pixel_bbox || null,
      port_count: Array.isArray(c.custom_pins)
        ? c.custom_pins.length
        : symbolLib?.[t]?.pins?.length || 2,
      plus_side: pm?.side || c.annotations?.positive_terminal_side || null,
      has_plus_mark: Boolean(pm),
      variable_symbol:
        c.annotations?.variable_symbol || (t === "varres" || t === "varcap" ? t : null),
    };
  });

  const textByCat = { ...(tx.counts_by_category || {}) };
  const textByDir = { ...(tx.counts_by_direction || {}) };
  const textItems = ocrTokens.map((tok) => {
    const dir = tok.direction || "H";
    const cat = tok.category || tok.kind || "note";
    if (!tx.counts_by_category) textByCat[cat] = (textByCat[cat] || 0) + 1;
    if (!tx.counts_by_direction) textByDir[dir] = (textByDir[dir] || 0) + 1;
    return {
      text: tok.text || "",
      raw_text: tok.raw_text || tok.text || "",
      role: tok.kind || tok.role || "text",
      category: cat,
      direction: dir,
      angle_deg: tok.angle_deg ?? (dir === "H" ? 0 : 90),
      score: tok.score ?? 1.0,
      bbox: tok.bbox || null,
      used: Boolean(tok.used),
      assigned_element_id: tok.assigned_element_id || null,
      comp_hint: tok.comp_hint || null,
    };
  });

  const netItems = ercNets.map((n) => ({
    net_name: n.name || "NET",
    is_ground: ["0", "GND", "AGND", "EARTH"].includes(String(n.name || "").toUpperCase()),
    segment_count: n.points?.length || 0,
    connected_pin_count: n.pins?.length || 0,
    connected_pins: (n.pins || []).map((pStr) => {
      const parts = String(pStr).split(".");
      return {
        comp_id: "",
        refdes: parts[0] || "",
        comp_type: "",
        pin: parts.slice(1).join(".") || "",
      };
    }),
  }));

  const juncItems = juncs.map((j) => ({
    x: j.x,
    y: j.y,
    kind: "dot",
    confidence: 1.0,
    source: "schematic",
  }));

  return [
    {
      id: "layer_background",
      stage: 1,
      execution_step: 4,
      title: "Non-Wire Outlines",
      short_label: "Outlines",
      preview_key: "layer_background",
      item_count:
        (bg.dotted_tracks || 0) + (bg.border_segments || 0) + (bg.excluded_blocks || 0),
      summary: {
        dotted_pixels_masked: bg.dotted_pixels_masked ?? 0,
        dotted_tracks: bg.dotted_tracks ?? 0,
        border_segments: bg.border_segments ?? 0,
        excluded_blocks: bg.excluded_blocks ?? 0,
        counts_by_kind: bg.counts_by_kind || {},
        healed_intersections: bg.healed_intersections ?? 0,
        stroke_width: bg.stroke_width ?? 2.0,
        neural_outlines_used: isNeuralOutlinesSummary(bg),
      },
      items: [],
    },
    {
      id: "layer_text",
      stage: 2,
      execution_step: 2,
      title: "Text & OCR",
      short_label: "OCR",
      preview_key: "layer_text",
      item_count: textItems.length || (tx.token_count ?? meta.ocr_tokens_detected ?? 0),
      summary: {
        total: textItems.length || (tx.token_count ?? meta.ocr_tokens_detected ?? 0),
        used: textItems.filter((t) => t.used).length,
        unassigned: textItems.filter((t) => !t.used).length,
        text_pixels_masked: tx.text_pixels_masked ?? 0,
        healed_intersections: tx.healed_intersections ?? 0,
        by_category: textByCat,
        by_direction: textByDir,
      },
      items: textItems,
    },
    {
      id: "layer_components",
      stage: 3,
      title: "Components, Polarity & Topology",
      short_label: "Components",
      preview_key: "layer_components",
      item_count: compItems.length + plusMarks.length + juncItems.length,
      summary: {
        components: cp.component_count ?? compItems.length,
        grounds: cp.ground_count ?? 0,
        by_type: cp.components_by_type || byType,
        varres: varresCnt,
        varcap: varcapCnt,
        polcaps: polcapCnt,
        cap_plus_marks: plusMarks.length,
        plus_junctions_suppressed: cp.plus_junctions_suppressed ?? 0,
        dot_junctions: cp.dot_junctions ?? (meta.vision_junctions ?? juncItems.length),
        t_junctions: cp.t_junctions ?? 0,
        plain_crossings: cp.plain_crossings ?? (meta.vision_crossings ?? 0),
        external_ports: cp.external_ports ?? 0,
      },
      items: {
        components: compItems,
        plus_marks: plusMarks,
        junctions: juncItems,
        crossings: [],
        external_ports: [],
      },
    },
    {
      id: "layer_lines",
      stage: 4,
      title: "Wires & Nets",
      short_label: "Wires",
      preview_key: "layer_lines",
      item_count: netItems.length,
      summary: {
        segments: ln.traced_segments ?? wires.length,
        wires: ln.wire_count ?? wires.length,
        nets: ln.net_count ?? netItems.length,
        junctions: ln.traced_junctions ?? juncs.length,
        crossings: ln.traced_crossings ?? (meta.vision_crossings ?? 0),
        dangling_endpoints: ln.dangling_endpoints ?? 0,
        floating_segments_dropped: ln.floating_segments_dropped ?? 0,
      },
      items: netItems,
    },
    {
      id: "detections",
      stage: 5,
      title: "Values & RefDes",
      short_label: "Values",
      preview_key: "detections",
      item_count: compItems.length + notes.length,
      summary: {
        total_components: compItems.length,
        labeled_refdes: lb.labeled_refdes ?? labeledCnt,
        unlabeled_refdes: lb.unlabeled_refdes ?? unlabeledCnt,
        values_assigned: lb.values_assigned ?? valuesCnt,
        part_numbers_assigned: lb.part_numbers_assigned ?? partNumCnt,
        types_refined: lb.types_refined ?? 0,
        notes_emitted: lb.notes_emitted ?? notes.length,
      },
      items: {
        labeled_components: compItems,
        notes: notes.map((n, i) => ({
          id: n.id || `note_${i}`,
          text: n.text || "",
          x: n.x ?? 0,
          y: n.y ?? 0,
        })),
      },
    },
  ];
}

export function getLayerMetricPills(layer) {
  const s = layer.summary || {};
  if (layer.id === "layer_background") {
    const neural = isNeuralOutlinesSummary(s);
    const pills = [
      { label: "Mode", value: neural ? "6-ch Neural" : "Off / Legacy", tone: neural ? "tone-teal" : "" },
      { label: "Outline Tracks", value: s.dotted_tracks ?? 0, tone: "tone-teal" },
      { label: "Border Segs", value: s.border_segments ?? 0 },
      { label: "Soft-Blocked px", value: (s.dotted_pixels_masked ?? 0).toLocaleString() },
      { label: "Excluded Blocks", value: s.excluded_blocks ?? 0, tone: (s.excluded_blocks ?? 0) > 0 ? "tone-purple" : "" },
      { label: "Stroke", value: `${s.stroke_width ?? 2}px` },
    ];
    if (!neural && (s.healed_intersections ?? 0) > 0) {
      pills.push({ label: "Healed Crossings", value: s.healed_intersections, tone: "tone-green" });
    }
    return pills;
  }
  if (layer.id === "layer_text") {
    const bd = s.by_direction || {};
    const bc = s.by_category || {};
    const vCount = (bd.V || 0) + (bd.V_DOWN || 0);
    const pills = [
      { label: "OCR Tokens", value: s.total ?? 0, tone: "tone-teal" },
      { label: "Horizontal (H)", value: bd.H ?? 0 },
      { label: "Vertical (V)", value: vCount, tone: vCount > 0 ? "tone-purple" : "" },
      { label: "Bound to Parts", value: s.used ?? 0, tone: "tone-green" },
      { label: "Unassigned", value: s.unassigned ?? 0 },
      { label: "Healed Wires", value: s.healed_intersections ?? 0 },
    ];
    for (const [cat, cnt] of Object.entries(bc).sort((a, b) => b[1] - a[1]).slice(0, 4)) {
      pills.push({ label: cat, value: cnt, tone: "tone-amber" });
    }
    return pills;
  }
  if (layer.id === "layer_components") {
    return [
      { label: "Components", value: s.components ?? 0, tone: "tone-teal" },
      { label: "VarRes", value: s.varres ?? 0, tone: (s.varres ?? 0) > 0 ? "tone-teal" : "" },
      { label: "VarCap", value: s.varcap ?? 0, tone: (s.varcap ?? 0) > 0 ? "tone-teal" : "" },
      { label: "PolCaps", value: s.polcaps ?? 0, tone: (s.polcaps ?? 0) > 0 ? "tone-amber" : "" },
      {
        label: "Cap (+) Marks",
        value: s.cap_plus_marks ?? 0,
        tone: (s.cap_plus_marks ?? 0) > 0 ? "tone-amber" : "",
      },
      {
        label: "Suppressed (+)-Junc",
        value: s.plus_junctions_suppressed ?? 0,
        tone: (s.plus_junctions_suppressed ?? 0) > 0 ? "tone-green" : "",
      },
      { label: "Dot Junc", value: s.dot_junctions ?? 0 },
      { label: "T-Junc", value: s.t_junctions ?? 0 },
      { label: "Crossings", value: s.plain_crossings ?? 0 },
      {
        label: "Ext Ports",
        value: s.external_ports ?? 0,
        tone: (s.external_ports ?? 0) > 0 ? "tone-purple" : "",
      },
    ];
  }
  if (layer.id === "layer_lines") {
    return [
      { label: "Traced Nets", value: s.nets ?? 0, tone: "tone-teal" },
      { label: "Wire Segments", value: s.segments ?? 0 },
      { label: "Schematic Wires", value: s.wires ?? 0 },
      { label: "Junctions", value: s.junctions ?? 0 },
      { label: "Crossings", value: s.crossings ?? 0 },
      {
        label: "Dangling Tips",
        value: s.dangling_endpoints ?? 0,
        tone: (s.dangling_endpoints ?? 0) === 0 ? "tone-green" : "tone-amber",
      },
      { label: "Floating Dropped", value: s.floating_segments_dropped ?? 0 },
    ];
  }
  return [
    { label: "Total Parts", value: s.total_components ?? 0, tone: "tone-teal" },
    { label: "Diagram RefDes", value: s.labeled_refdes ?? 0, tone: "tone-green" },
    {
      label: "Unlabeled (No Auto-#)",
      value: s.unlabeled_refdes ?? 0,
      tone: (s.unlabeled_refdes ?? 0) > 0 ? "tone-amber" : "",
    },
    { label: "Values", value: s.values_assigned ?? 0 },
    { label: "Part Numbers", value: s.part_numbers_assigned ?? 0, tone: "tone-purple" },
    { label: "Notes", value: s.notes_emitted ?? 0 },
  ];
}

export function getSubFiltersForLayer(layer) {
  if (!layer) return [];
  if (layer.id === "layer_background") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    return [
      { key: "all", label: "All", count: arr.length },
      {
        key: "dotted_track",
        label: "Outline Tracks",
        count: arr.filter((i) => i.kind === "dotted_track").length,
      },
      {
        key: "border_segment",
        label: "Borders",
        count: arr.filter((i) => i.kind === "border_segment").length,
      },
      {
        key: "excluded_block",
        label: "Excluded Blocks",
        count: arr.filter((i) => i.kind === "excluded_block").length,
      },
    ];
  }
  if (layer.id === "layer_text") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    const filters = [
      { key: "all", label: "All Tokens", count: arr.length },
      {
        key: "dir:H",
        label: "Horizontal (H)",
        count: arr.filter((i) => (i.direction || "H") === "H").length,
      },
      {
        key: "dir:V",
        label: "Vertical (V)",
        count: arr.filter((i) => (i.direction || "H") !== "H").length,
      },
      { key: "used", label: "Bound", count: arr.filter((i) => i.used).length },
      { key: "unused", label: "Unassigned", count: arr.filter((i) => !i.used).length },
    ];
    const cats = new Map();
    for (const t of arr) {
      const c = t.category || "other";
      cats.set(c, (cats.get(c) || 0) + 1);
    }
    for (const [cat, cnt] of [...cats.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5)) {
      filters.push({ key: `cat:${cat}`, label: cat, count: cnt });
    }
    return filters;
  }
  if (layer.id === "layer_components") {
    const obj = layer.items || {};
    return [
      { key: "components", label: "Components", count: (obj.components || []).length },
      { key: "plus_marks", label: "Cap (+) Marks", count: (obj.plus_marks || []).length },
      { key: "junctions", label: "Junctions", count: (obj.junctions || []).length },
      { key: "crossings", label: "Crossings", count: (obj.crossings || []).length },
      {
        key: "external_ports",
        label: "External Ports",
        count: (obj.external_ports || []).length,
      },
    ];
  }
  if (layer.id === "layer_lines") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    return [
      { key: "all", label: "All Nets", count: arr.length },
      { key: "ground", label: "Ground", count: arr.filter((n) => n.is_ground).length },
      { key: "signal", label: "Signal Nets", count: arr.filter((n) => !n.is_ground).length },
    ];
  }
  if (layer.id === "detections") {
    const obj = layer.items || {};
    const comps = obj.labeled_components || [];
    const notes = obj.notes || [];
    return [
      { key: "all", label: "All Parts", count: comps.length },
      {
        key: "labeled",
        label: "Diagram RefDes",
        count: comps.filter((c) => (c.refdes || "").trim()).length,
      },
      {
        key: "unlabeled",
        label: "Unlabeled",
        count: comps.filter((c) => !(c.refdes || "").trim()).length,
      },
      { key: "notes", label: "Notes", count: notes.length },
    ];
  }
  return [];
}

export function formatRefDesHtml(refdes) {
  const clean = (refdes || "").trim();
  if (!clean) {
    return '<span class="badge-unlabeled" title="No RefDes annotated in source diagram">Unlabeled</span>';
  }
  return `<strong>${escapeHtml(clean)}</strong>`;
}

export function formatCompTypeHtml(compType) {
  const t = String(compType || "part").toLowerCase();
  const extra =
    t === "varres" || t === "varcap" ? " tag-var" : t === "polcap" ? " tag-plus" : "";
  return `<span class="tag-pill${extra}">${escapeHtml(t.toUpperCase())}</span>`;
}

export function formatBBoxText(bbox) {
  if (!Array.isArray(bbox) || bbox.length < 4) return "—";
  return `[${bbox
    .slice(0, 4)
    .map((v) => Math.round(Number(v) || 0))
    .join(", ")}]`;
}

export function buildLayerTableHtml(
  layer,
  query,
  subFilter,
  limitKey,
  showAllMap,
  defaultLimit = 120,
  options = {}
) {
  const compact = Boolean(options?.compact);
  const q = (query || "").trim().toLowerCase();
  const showAll = Boolean(showAllMap[limitKey]);
  const matchAny = (fields) =>
    !q || fields.some((f) => String(f ?? "").toLowerCase().includes(q));

  const renderPaginated = (headers, rows, totalFiltered, emptyMsg) => {
    const headerHtml = headers
      .map((h) =>
        typeof h === "string"
          ? `<th>${h}</th>`
          : `<th${h.extra ? ' class="col-extra"' : ""}>${h.label}</th>`
      )
      .join("");
    if (!totalFiltered) {
      return `<div class="layer-table-wrap"><table class="layer-table"><thead><tr>${headerHtml}</tr></thead><tbody><tr><td colspan="${headers.length}" class="empty-cell">${escapeHtml(
        emptyMsg
      )}</td></tr></tbody></table></div>`;
    }
    const visible = showAll ? rows : rows.slice(0, defaultLimit);
    const moreFooter =
      !showAll && rows.length > defaultLimit
        ? `<div class="show-more-bar"><span>${
            compact
              ? `${visible.length} / ${rows.length} items`
              : `Showing ${visible.length} of ${rows.length} matching items`
          }</span><button type="button" class="btn btn-ghost btn-xs" data-show-all="${escapeHtml(
            limitKey
          )}">${compact ? "Show all" : `Show all ${rows.length}`}</button></div>`
        : "";
    return `<div class="layer-table-wrap"><table class="layer-table"><thead><tr>${headerHtml}</tr></thead><tbody>${visible.join("")}</tbody></table>${moreFooter}</div>`;
  };

  if (layer.id === "layer_background") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter && subFilter !== "all") items = items.filter((it) => it.kind === subFilter);
    items = items.filter((it) => matchAny([it.kind, it.subtype, it.orient, it.label]));
    const rows = items.map(
      (it) => `<tr>
        <td><span class="tag-pill">${escapeHtml(it.kind || "outline")}</span></td>
        <td class="mono col-extra">${escapeHtml(it.subtype || "—")}</td>
        <td class="mono">${escapeHtml(it.orient || it.subtype || "—")}</td>
        <td>${escapeHtml(it.label || (it.length != null ? `${Math.round(it.length)}px` : "—"))}</td>
        <td class="mono col-extra">${it.length != null ? `${Math.round(it.length)}px` : "—"}</td>
        <td class="mono muted">${escapeHtml(formatBBoxText(it.bbox))}</td>
      </tr>`
    );
    return renderPaginated(
      [
        "Kind",
        { label: "Subtype", extra: true },
        "Orient",
        "Label",
        { label: "Length", extra: true },
        "BBox",
      ],
      rows,
      items.length,
      q
        ? "No non-wire outlines match your search."
        : "No non-wire outlines or excluded blocks detected."
    );
  }

  if (layer.id === "layer_text") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter === "dir:H") items = items.filter((t) => (t.direction || "H") === "H");
    else if (subFilter === "dir:V") items = items.filter((t) => (t.direction || "H") !== "H");
    else if (subFilter === "used") items = items.filter((t) => t.used);
    else if (subFilter === "unused") items = items.filter((t) => !t.used);
    else if (subFilter && subFilter.startsWith("cat:")) {
      const cat = subFilter.slice(4);
      items = items.filter((t) => (t.category || "other") === cat);
    }
    items = items.filter((t) =>
      matchAny([t.text, t.raw_text, t.role, t.category, t.direction, t.comp_hint])
    );
    const rows = items.map((t) => {
      const dir = t.direction || "H";
      const dirCls = dir === "H" ? "tag-dir-h" : "tag-dir-v";
      const rawHint =
        t.raw_text && t.raw_text !== t.text
          ? ` title="Raw OCR: ${escapeHtml(t.raw_text)}"`
          : "";
      return `<tr>
        <td class="mono"${rawHint}><strong>${escapeHtml(t.text || "")}</strong></td>
        <td class="col-extra">${escapeHtml(t.role || "—")}</td>
        <td><span class="tag-pill">${escapeHtml(t.category || t.role || "text")}</span></td>
        <td><span class="tag-pill ${dirCls}">${escapeHtml(dir)}${compact ? "" : ` ${t.angle_deg ?? 0}&deg;`}</span></td>
        <td class="mono">${Math.round((t.score ?? 0) * 100)}%</td>
        <td class="col-extra">${
          t.used
            ? '<span class="tag-pill tag-gnd">Bound</span>'
            : '<span class="badge-unlabeled">Note</span>'
        }</td>
        <td class="mono muted col-extra">${escapeHtml(formatBBoxText(t.bbox))}</td>
      </tr>`;
    });
    return renderPaginated(
      [
        "Text",
        { label: "Role", extra: true },
        "Category",
        "Dir",
        "Conf",
        { label: "Status", extra: true },
        { label: "BBox", extra: true },
      ],
      rows,
      items.length,
      q ? "No OCR text tokens match your search." : "No OCR text tokens extracted on this sheet."
    );
  }

  if (layer.id === "layer_components") {
    const obj = layer.items || {};
    const activeTab = [
      "components",
      "plus_marks",
      "junctions",
      "crossings",
      "external_ports",
    ].includes(subFilter)
      ? subFilter
      : "components";

    if (activeTab === "plus_marks") {
      const items = (obj.plus_marks || []).filter((pm) =>
        matchAny([pm.refdes, pm.side, pm.comp_id, pm.element_id])
      );
      const rows = items.map(
        (pm) => `<tr${
          pm.comp_id ? ` class="is-clickable" data-focus-comp="${escapeHtml(pm.comp_id)}"` : ""
        }>
          <td class="mono">${formatRefDesHtml(pm.refdes)}</td>
          <td><span class="tag-pill tag-plus">+ ${escapeHtml(pm.side || "?")}</span></td>
          <td class="mono">(${Math.round(pm.x ?? 0)}, ${Math.round(pm.y ?? 0)})</td>
          <td class="mono">${Math.round((pm.confidence ?? 0) * 100)}%</td>
          <td class="mono muted col-extra">${escapeHtml(formatBBoxText(pm.bbox))}</td>
        </tr>`
      );
      return renderPaginated(
        ["Capacitor", "+ Side", "Image Coords", "Conf", { label: "BBox", extra: true }],
        rows,
        items.length,
        "No capacitor (+) polarity marks detected in this diagram."
      );
    }
    if (activeTab === "junctions") {
      const items = (obj.junctions || []).filter((j) =>
        matchAny([j.kind, j.source, j.x, j.y])
      );
      const rows = items.map(
        (j) => `<tr>
          <td><span class="tag-pill tag-gnd">${escapeHtml(
            (j.kind || "dot").toUpperCase()
          )}</span></td>
          <td class="mono">(${Math.round(j.x ?? 0)}, ${Math.round(j.y ?? 0)})</td>
          <td>${escapeHtml(j.source || "fused")}</td>
          <td class="mono">${Math.round((j.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderPaginated(
        ["Kind", "Coordinates", "Source", "Conf"],
        rows,
        items.length,
        "No wire junctions detected."
      );
    }
    if (activeTab === "crossings") {
      const items = (obj.crossings || []).filter((x) =>
        matchAny([x.kind, x.source, x.x, x.y])
      );
      const rows = items.map(
        (x) => `<tr>
          <td><span class="tag-pill tag-amber">CROSSING</span></td>
          <td class="mono">(${Math.round(x.x ?? 0)}, ${Math.round(x.y ?? 0)})</td>
          <td>${escapeHtml(x.source || "fused")}</td>
          <td class="mono">${Math.round((x.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderPaginated(
        ["Kind", "Coordinates", "Source", "Conf"],
        rows,
        items.length,
        "No insulated wire crossings detected."
      );
    }
    if (activeTab === "external_ports") {
      const items = (obj.external_ports || []).filter((ep) =>
        matchAny([ep.name, ep.pin_number, ep.kind, "ext_port"])
      );
      const rows = items.map(
        (ep) => `<tr>
          <td class="mono"><strong>${escapeHtml(ep.name || ep.pin_number || "PORT")}</strong></td>
          <td class="mono col-extra">${escapeHtml(ep.pin_number || "—")}</td>
          <td><span class="tag-pill">ext_port</span></td>
          <td class="mono">pin (${Math.round(ep.x ?? 0)}, ${Math.round(ep.y ?? 0)})</td>
          <td class="mono">${Math.round((ep.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderPaginated(
        ["Port Name", { label: "Pin #", extra: true }, "Type", "Pin Coordinates", "Conf"],
        rows,
        items.length,
        "No external ports detected."
      );
    }

    // Default sub-tab: components
    const items = (obj.components || []).filter((c) =>
      matchAny([
        c.refdes || "unlabeled",
        c.type,
        c.value,
        c.part_number,
        c.plus_side,
        typeof c.variable_symbol === "object"
          ? JSON.stringify(c.variable_symbol)
          : c.variable_symbol,
      ])
    );
    const rows = items.map((c) => {
      const badges = [];
      if (c.plus_side || c.has_plus_mark) {
        badges.push(
          `<span class="tag-pill tag-plus">+ ${escapeHtml(c.plus_side || "pos")}</span>`
        );
      }
      if (c.variable_symbol) {
        badges.push(`<span class="tag-pill tag-var">VAR</span>`);
      }
      const valStr =
        !compact && c.part_number && c.part_number !== c.value
          ? `${c.value || ""} (${c.part_number})`.trim()
          : c.part_number || c.value || "—";
      return `<tr${c.id ? ` class="is-clickable" data-focus-comp="${escapeHtml(c.id)}"` : ""}>
        <td class="mono">${formatRefDesHtml(c.refdes)}</td>
        <td>${formatCompTypeHtml(c.type)}</td>
        <td class="mono">${escapeHtml(valStr)} ${badges.join(" ")}</td>
        <td class="mono col-extra">${c.port_count ?? "—"}</td>
        <td class="mono">${Math.round((c.confidence ?? 0) * 100)}%</td>
        <td class="mono muted col-extra">${escapeHtml(formatBBoxText(c.bbox))}</td>
      </tr>`;
    });
    return renderPaginated(
      [
        "Diagram RefDes",
        "Type",
        "Value / Polarity",
        { label: "Pins", extra: true },
        "Conf",
        { label: "BBox", extra: true },
      ],
      rows,
      items.length,
      q ? "No Step 3 components match your search." : "No components detected in Step 3."
    );
  }

  if (layer.id === "layer_lines") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter === "ground") items = items.filter((n) => n.is_ground);
    else if (subFilter === "signal") items = items.filter((n) => !n.is_ground);
    items = items.filter((n) =>
      matchAny([
        n.net_name,
        ...(n.connected_pins || []).map((p) => `${p.refdes || p.comp_type}.${p.pin}`),
      ])
    );
    const rows = items.map((n) => {
      const pinsHtml = (n.connected_pins || []).length
        ? `<div class="pin-chip-list">${n.connected_pins
            .map((p) => {
              const owner = (p.refdes || "").trim() || (p.comp_type || "PART").toUpperCase();
              const label = p.pin ? `${owner}.${p.pin}` : owner;
              return `<span class="pin-chip">${escapeHtml(label)}</span>`;
            })
            .join("")}</div>`
        : '<span class="muted">—</span>';
      return `<tr>
        <td class="mono">${
          n.is_ground ? '<span class="tag-pill tag-gnd">GND</span> ' : ""
        }<strong>${escapeHtml(n.net_name || "NET")}</strong></td>
        <td class="mono">${n.segment_count ?? 0}</td>
        <td class="mono col-extra">${n.connected_pin_count ?? (n.connected_pins || []).length}</td>
        <td>${pinsHtml}</td>
      </tr>`;
    });
    return renderPaginated(
      ["Net Name", "Segs", { label: "Pins", extra: true }, "Connected Pins"],
      rows,
      items.length,
      q ? "No traced nets match your search." : "No connected electrical nets traced."
    );
  }

  // Stage 5: detections
  const obj = layer.items || {};
  if (subFilter === "notes") {
    const notes = (obj.notes || []).filter((n) => matchAny([n.text, n.x, n.y]));
    const rows = notes.map(
      (n) => `<tr>
        <td class="mono"><strong>${escapeHtml(n.text || "")}</strong></td>
        <td class="mono muted">(${Math.round(n.x ?? 0)}, ${Math.round(n.y ?? 0)})</td>
      </tr>`
    );
    return renderPaginated(
      ["Diagram Note Text", "Position"],
      rows,
      notes.length,
      "No freeform diagram notes emitted."
    );
  }
  let comps = obj.labeled_components || [];
  if (subFilter === "labeled") comps = comps.filter((c) => (c.refdes || "").trim());
  else if (subFilter === "unlabeled") comps = comps.filter((c) => !(c.refdes || "").trim());
  comps = comps.filter((c) =>
    matchAny([c.refdes || "unlabeled", c.type, c.value, c.part_number, c.model, c.plus_side])
  );
  const rows = comps.map((c) => {
    const refClean = (c.refdes || "").trim();
    const srcTag = refClean
      ? `<span class="tag-pill tag-gnd">OCR</span>`
      : `<span class="badge-unlabeled">None</span>`;
    const badges = [];
    if (c.plus_side)
      badges.push(`<span class="tag-pill tag-plus">+ ${escapeHtml(c.plus_side)}</span>`);
    if (c.variable_symbol) badges.push(`<span class="tag-pill tag-var">VAR</span>`);
    const valCol = compact ? (c.part_number || c.value || "—") : (c.value || "—");
    return `<tr${c.id ? ` class="is-clickable" data-focus-comp="${escapeHtml(c.id)}"` : ""}>
      <td class="mono">${formatRefDesHtml(c.refdes)}</td>
      <td class="col-extra">${srcTag}</td>
      <td>${formatCompTypeHtml(c.type)}</td>
      <td class="mono">${escapeHtml(valCol)} ${badges.join(" ")}</td>
      <td class="mono col-extra">${escapeHtml(c.part_number || c.model || "—")}</td>
      <td class="mono">${escapeHtml(c.rotation || "R0")}</td>
      <td class="mono col-extra">${Math.round((c.confidence ?? 0) * 100)}%</td>
    </tr>`;
  });
  return renderPaginated(
    [
      "Diagram RefDes",
      { label: "Source", extra: true },
      "Type",
      "Value / Polarity",
      { label: "Part # / Model", extra: true },
      "Rot",
      { label: "Conf", extra: true },
    ],
    rows,
    comps.length,
    q ? "No annotated components match your search." : "No components found."
  );
}

/**
 * Render the Step Contents Explorer panel (overview pills, Quick-Jump,
 * sub-filters, accordions, or single-step table) and bind row/button handlers.
 */
export function renderLayerContentsExplorer(ctx) {
  const { els, state, onFocusLayer, onFocusComp, options = {} } = ctx;
  const compact = Boolean(options.compact);
  const accordionLimit = options.accordionLimit ?? (compact ? 30 : 40);
  const singleLimit = options.singleLimit ?? (compact ? 80 : 120);
  const accordionActionLabel = options.accordionActionLabel ?? (compact ? "View" : "Inspect Image &rarr;");
  const emptyTitle = options.emptyTitle ?? "Step Contents";
  const emptySubtitle =
    options.emptySubtitle ?? "Run detection to inspect extracted items for each pipeline step.";
  const emptyBodyHtml = options.emptyBodyHtml ?? "";

  const catalog = state.layerCatalog || [];
  const activeKey = state.activeInspectorLayer || "all";
  const isSchematicView = state.activeView === "schematic";
  const isAllMode = activeKey === "all" || activeKey === "all_layers";
  const isSingleStep = Boolean(catalog.length) && !isAllMode && !isSchematicView;

  const wireBody = (container) => {
    container.querySelectorAll("[data-focus-layer]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        onFocusLayer?.(btn.dataset.focusLayer);
      });
    });
    container.querySelectorAll("[data-show-all]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerShowAllLimit[btn.dataset.showAll] = true;
        renderLayerContentsExplorer(ctx);
      });
    });
    container.querySelectorAll("[data-focus-comp]").forEach((tr) => {
      tr.addEventListener("click", () => onFocusComp?.(tr.dataset.focusComp));
    });
  };

  if (els.layerContentsPanel) {
    els.layerContentsPanel.classList.toggle("is-single-step", isSingleStep);
  }

  // Only show quick-jump tabs on the vector Schematic view (where switching the table
  // doesn't leave the schematic); everywhere else the top tab bar already picks the step.
  if (els.layerQuickJump) {
    els.layerQuickJump.hidden = !isSchematicView || !catalog.length;
    els.layerQuickJump.querySelectorAll(".lq-btn").forEach((btn) => {
      const jump = btn.dataset.jump === "all_layers" ? "all" : btn.dataset.jump;
      btn.classList.toggle("active", jump === (isAllMode ? "all" : activeKey));
    });
  }

  const metricsEl = els.layerMetricsStrip;
  const subFiltersEl = els.layerSubFilters;
  const bodyEl = els.layerContentsBody;
  if (!metricsEl || !subFiltersEl || !bodyEl) return;

  if (!catalog.length) {
    if (els.layerContentsStagePill) {
      els.layerContentsStagePill.hidden = true;
    }
    if (els.layerContentsTitle) els.layerContentsTitle.textContent = emptyTitle;
    if (els.layerContentsSubtitle) els.layerContentsSubtitle.textContent = emptySubtitle;
    metricsEl.innerHTML = "";
    subFiltersEl.hidden = true;
    bodyEl.innerHTML = emptyBodyHtml;
    return;
  }

  if (isAllMode) {
    const isScan = state.activeView === "original";
    if (els.layerContentsStagePill) {
      els.layerContentsStagePill.hidden = isScan;
      els.layerContentsStagePill.textContent = "STEPS 2–6";
    }
    if (els.layerContentsTitle) {
      els.layerContentsTitle.textContent = isScan
        ? "Scan & Pipeline Summary"
        : compact
        ? "Pipeline Steps (Execution Order)"
        : "Pipeline Contents";
    }
    if (els.layerContentsSubtitle) {
      const totalItems = catalog.reduce((a, l) => a + (Number(l.item_count) || 0), 0);
      els.layerContentsSubtitle.textContent = isScan
        ? "Original input image (no erasure). Expand any step below to inspect its output."
        : compact
        ? `${totalItems} total items across Steps 2–6 · Expand any step or click View.`
        : "Expand any step to inspect OCR tokens, components, outlines, wires, and values.";
    }

    const l1 = catalog.find((l) => l.id === "layer_background")?.summary || {};
    const l2 = catalog.find((l) => l.id === "layer_text")?.summary || {};
    const l3 = catalog.find((l) => l.id === "layer_components")?.summary || {};
    const l4 = catalog.find((l) => l.id === "layer_lines")?.summary || {};
    const l5 = catalog.find((l) => l.id === "detections")?.summary || {};
    const overviewPills = [];
    if (isScan) {
      const ow = state.currentJob?.meta?.orig_width || 0;
      const oh = state.currentJob?.meta?.orig_height || 0;
      if (ow > 0 && oh > 0) overviewPills.push({ label: "Size", value: `${ow}×${oh}`, tone: "tone-teal" });
      const skew = Number(state.currentJob?.meta?.skew_corrected_deg || 0);
      if (Math.abs(skew) >= 0.05) overviewPills.push({ label: "Deskew", value: `${skew.toFixed(1)}°` });
    }
    overviewPills.push(
      { label: "OCR", value: l2.total ?? 0, tone: "tone-teal" },
      { label: "Components", value: l3.components ?? 0, tone: "tone-teal" },
      {
        label: "Outlines",
        value: l1.dotted_tracks ?? 0,
        tone: (l1.dotted_tracks ?? 0) > 0 ? "tone-amber" : "",
      },
      { label: "Nets", value: l4.nets ?? 0, tone: "tone-purple" },
      {
        label: "Values",
        value: `${l5.values_assigned ?? 0} / ${l5.total_components ?? ((l5.labeled_refdes ?? 0) + (l5.unlabeled_refdes ?? 0))}`,
        tone: "tone-green",
      }
    );
    metricsEl.innerHTML = overviewPills
      .map(
        (p) =>
          `<span class="layer-metric-pill ${p.tone || ""}"><span>${escapeHtml(
            p.label
          )}</span><strong>${escapeHtml(String(p.value))}</strong></span>`
      )
      .join("");
    subFiltersEl.hidden = true;

    const query = state.layerSearchQuery;
    const orderedCatalog = orderCatalogForExecution(catalog);
    const keyPrefix = compact ? "wb_acc_" : "acc_";
    bodyEl.innerHTML = orderedCatalog
      .map((layer) => {
        const stepNum = layer.execution_step || getExecutionStepNum(layer.id);
        const disp = getStepDisplay(layer.id, layer.short_label, layer.title);
        const pills = getLayerMetricPills(layer)
          .slice(0, 8)
          .map(
            (p) =>
              `<span class="layer-metric-pill ${p.tone || ""}"><span>${escapeHtml(
                p.label
              )}</span><strong>${escapeHtml(String(p.value))}</strong></span>`
          )
          .join("");
        const defaultSub = layer.id === "layer_components" ? "components" : "all";
        const tableHtml = buildLayerTableHtml(
          layer,
          query,
          defaultSub,
          `${keyPrefix}${layer.id}`,
          state.layerShowAllLimit,
          accordionLimit,
          { compact }
        );
        const openAttr = layer.id === "layer_components" || Boolean(query.trim()) ? " open" : "";
        return `
          <details class="layer-accordion"${openAttr}>
            <summary>
              <span class="acc-left">
                <span class="acc-stage">${compact ? `STEP ${stepNum}` : `${stepNum}. ${escapeHtml(disp.short)}`}</span>
                <span class="acc-title">${escapeHtml(disp.title)}</span>
              </span>
              <span class="acc-right">
                <span class="tag-pill">${compact ? (layer.item_count ?? 0) : `${layer.item_count ?? 0} items`}</span>
                <button type="button" class="btn btn-ghost btn-xs" data-focus-layer="${escapeHtml(
                  layer.id
                )}">${accordionActionLabel}</button>
              </span>
            </summary>
            <div class="acc-body">
              <div class="layer-metrics-strip">${pills}</div>
              ${tableHtml}
            </div>
          </details>
        `;
      })
      .join("");
    wireBody(bodyEl);
    return;
  }

  const layer = catalog.find((l) => l.id === activeKey) || catalog[0];
  const stepNum = layer.execution_step || getExecutionStepNum(layer.id);
  const disp = getStepDisplay(layer.id, layer.short_label, layer.title);
  const countVal = Number(layer.item_count ?? 0);
  const countText = `${countVal} ${countVal === 1 ? "item" : "items"}`;
  if (isSingleStep) {
    // Avoid duplicating the step badge, title, and description already shown in .lv-step-banner above
    if (els.layerContentsStagePill) els.layerContentsStagePill.hidden = true;
    if (els.layerContentsTitle) els.layerContentsTitle.textContent = "Details";
    if (els.layerContentsSubtitle) els.layerContentsSubtitle.textContent = countText;
  } else {
    if (els.layerContentsStagePill) {
      els.layerContentsStagePill.hidden = false;
      els.layerContentsStagePill.textContent = `STEP ${stepNum}`;
    }
    if (els.layerContentsTitle) {
      els.layerContentsTitle.textContent = compact ? `Step ${stepNum} · ${disp.title}` : disp.title;
    }
    if (els.layerContentsSubtitle) {
      const desc = layer.description || `${countText} captured in this step.`;
      els.layerContentsSubtitle.textContent = compact ? desc : `${countText} · ${desc}`;
    }
  }

  const pills = getLayerMetricPills(layer);
  metricsEl.innerHTML = pills
    .map(
      (p) =>
        `<span class="layer-metric-pill ${p.tone || ""}"><span>${escapeHtml(
          p.label
        )}</span><strong>${escapeHtml(String(p.value))}</strong></span>`
    )
    .join("");

  const subFilters = getSubFiltersForLayer(layer);
  if (subFilters.length > 0) {
    if (!subFilters.some((sf) => sf.key === state.layerSubFilter)) {
      state.layerSubFilter = subFilters[0].key;
    }
    subFiltersEl.hidden = false;
    subFiltersEl.innerHTML = subFilters
      .map(
        (sf) =>
          `<button type="button" class="subfilter-btn${
            sf.key === state.layerSubFilter ? " active" : ""
          }" data-subfilter="${escapeHtml(sf.key)}">${escapeHtml(
            sf.label
          )} <span class="subfilter-count">${sf.count}</span></button>`
      )
      .join("");
    subFiltersEl.querySelectorAll(".subfilter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerSubFilter = btn.dataset.subfilter;
        renderLayerContentsExplorer(ctx);
      });
    });
  } else {
    subFiltersEl.hidden = true;
  }

  const singlePrefix = compact ? "wb_single_" : "single_";
  bodyEl.innerHTML = buildLayerTableHtml(
    layer,
    state.layerSearchQuery,
    state.layerSubFilter,
    `${singlePrefix}${layer.id}_${state.layerSubFilter}`,
    state.layerShowAllLimit,
    singleLimit,
    { compact }
  );
  wireBody(bodyEl);
}

/**
 * Render the Recognized Analog Components collapsible drawer table.
 */
export function renderPartsTable({ els, comps, onFocusComp }) {
  if (!els.partsTableBody) return;
  if (els.partsCountSpan) els.partsCountSpan.textContent = String(comps.length);
  const tbody = els.partsTableBody;
  tbody.innerHTML = "";
  if (!comps.length) {
    tbody.innerHTML =
      '<tr><td colspan="5" class="empty-cell">No components detected.</td></tr>';
    return;
  }
  for (const c of comps) {
    const tr = document.createElement("tr");
    tr.className = "is-clickable";
    const valPart =
      c.part_number && c.part_number !== c.value
        ? `${c.value} (${c.part_number})`
        : c.part_number || c.value || "—";
    const icPins = Array.isArray(c.annotations?.ic_pins) ? c.annotations.ic_pins : [];
    const pinSummaryHtml = icPins.length
      ? (() => {
          const pinNums = icPins.map((pin) => pin.pin).join(",");
          const tooltip = icPins
            .map(
              (pin) =>
                `Pin ${pin.pin} (${pin.side}): ${
                  pin.net || (pin.connected === false ? "NC" : "—")
                }${pin.voltage ? ` [${pin.voltage}]` : ""}`
            )
            .join("\n");
          return `<div class="muted" style="font-size:11px;margin-top:2px" title="${escapeHtml(
            tooltip
          )}">Pins (${icPins.length}): ${escapeHtml(pinNums)}</div>`;
        })()
      : "";
    const extraBadges = [];
    const plusMark = c.annotations?.plus_mark;
    if (c.type === "polcap" && (plusMark || c.annotations?.positive_terminal_side)) {
      const side = plusMark?.side || c.annotations?.positive_terminal_side || "pos";
      const coords =
        plusMark?.x != null && plusMark?.y != null
          ? ` (${Math.round(plusMark.x)},${Math.round(plusMark.y)})`
          : "";
      extraBadges.push(
        `<span class="tag-pill tag-plus" title="Detected capacitor positive terminal">+ ${escapeHtml(
          side
        )}${escapeHtml(coords)}</span>`
      );
    }
    if (c.type === "varres") {
      const wPct = Math.round((c.params?.wiper ?? 0.5) * 100);
      extraBadges.push(`<span class="tag-pill tag-var">Wiper ${wPct}%</span>`);
    } else if (c.type === "varcap") {
      extraBadges.push(`<span class="tag-pill tag-var">Variable</span>`);
    }
    const extraHtml = extraBadges.length ? ` ${extraBadges.join(" ")}` : "";
    const confPct = `${Math.round((c.confidence ?? 0) * 100)}%`;
    tr.innerHTML = `
      <td class="mono">${formatRefDesHtml(c.refdes)}</td>
      <td>${formatCompTypeHtml(c.type)}</td>
      <td class="mono">${escapeHtml(valPart)}${extraHtml}${pinSummaryHtml}</td>
      <td class="mono">${escapeHtml(c.rotation || "R0")}</td>
      <td>${escapeHtml(confPct)}</td>
    `;
    tr.addEventListener("click", () => onFocusComp?.(c.id));
    tbody.appendChild(tr);
  }
}
