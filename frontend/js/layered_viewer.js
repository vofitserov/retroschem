/**
 * RetroSchem Shared Conversion & 5-Stage Layered Viewer Component
 *
 * Reusable controller + markup renderer mounted by BOTH:
 *   1. Storefront Conversion Viewer (`/`, `mode: "bind"`, preserving 100% of legacy DOM IDs)
 *   2. Training Data Explorer (`/training.html`, `mode: "render"`, scoped zero-collision DOM)
 *
 * Features:
 *   - Interactive Schematic Canvas (`SchematicEditor`: Ghost underlay slider, Paper theme, click-to-inspect)
 *   - All Detection Layers overview gallery (Background, Text, Text Removed, Components, Lines, Final)
 *   - Native-resolution GPU pan/zoom raster layer views (`ImageZoomViewer`, dynamic legends, res badges)
 *   - Complete Detection Layers & Contents Explorer (overview pills, Quick-Jump, sub-filters, live search,
 *     Show All pagination, click component row to focus on vector canvas)
 *   - Optional Recognized Analog Components drawer & Training Live-vs-GT summary bar with Re-run button
 */

import { SchematicEditor } from "./canvas.js";
import { ImageZoomViewer } from "./zoom_viewer.js";

let _instanceSeq = 0;

const DEFAULT_HUD_HINT =
  "Scroll to zoom · Drag canvas to pan · Click any component to inspect";

export const LAYER_LEGENDS = Object.freeze({
  layer_background: [
    { sw: "sw-red", label: "Dotted Outline Masked" },
    { sw: "sw-purple", label: "Border / Excluded Block" },
    { sw: "sw-green", label: "Healed Wire Intersection" },
  ],
  layer_text: [
    { sw: "sw-blue", label: "Horizontal OCR (H)" },
    { sw: "sw-purple", label: "Vertical OCR (V)" },
    { sw: "sw-green", label: "Assigned to Part" },
    { sw: "sw-yellow", label: "Note / Unassigned" },
  ],
  layer_text_removed: [
    { sw: "sw-teal", label: "Clean Text-Free Input to Component Recognition" },
    { sw: "sw-green", label: "Wires & Intersections Preserved" },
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
    { sw: "sw-yellow", label: "Pin / Port Terminal" },
  ],
  wires: [
    { sw: "sw-teal", label: "Traced Wire Segment" },
    { sw: "sw-green", label: "Junction" },
    { sw: "sw-red", label: "Insulated Crossing" },
  ],
  detections: [
    { sw: "sw-blue", label: "Component" },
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
      title: "Background & Dotted Outlines",
      short_label: "Background",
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
      },
      items: [],
    },
    {
      id: "layer_text",
      stage: 2,
      title: "Text & OCR Labels",
      short_label: "Text",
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
      title: "Connected Wire Lines & Nets",
      short_label: "Lines",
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
      title: "Final Annotated Schematic",
      short_label: "Final",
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

function getLayerCardMiniChips(layer) {
  const s = layer.summary || {};
  if (layer.id === "layer_background") {
    return [
      { text: `${s.dotted_tracks ?? 0} dotted`, tone: "" },
      { text: `${s.excluded_blocks ?? 0} blocks`, tone: "" },
      { text: `${s.healed_intersections ?? 0} healed`, tone: "hi-green" },
    ];
  }
  if (layer.id === "layer_text") {
    const bd = s.by_direction || {};
    const vCnt = (bd.V || 0) + (bd.V_DOWN || 0);
    return [
      { text: `${s.total ?? 0} OCR`, tone: "hi-teal" },
      { text: `H:${bd.H ?? 0} · V:${vCnt}`, tone: "" },
      { text: `${s.used ?? 0} bound`, tone: "hi-green" },
    ];
  }
  if (layer.id === "layer_components") {
    const chips = [
      { text: `${s.components ?? 0} parts`, tone: "hi-teal" },
      {
        text: `${s.cap_plus_marks ?? 0} (+) marks`,
        tone: (s.cap_plus_marks ?? 0) > 0 ? "hi-amber" : "",
      },
      {
        text: `${(s.dot_junctions ?? 0) + (s.t_junctions ?? 0)} junc · ${s.plain_crossings ?? 0} cross`,
        tone: "",
      },
    ];
    if ((s.varres ?? 0) + (s.varcap ?? 0) > 0) {
      chips.splice(1, 0, {
        text: `${s.varres ?? 0} VR · ${s.varcap ?? 0} VC`,
        tone: "hi-teal",
      });
    }
    return chips;
  }
  if (layer.id === "layer_lines") {
    return [
      { text: `${s.nets ?? 0} nets`, tone: "hi-teal" },
      { text: `${s.segments ?? s.wires ?? 0} segs`, tone: "" },
      {
        text: `${s.dangling_endpoints ?? 0} dangling`,
        tone: (s.dangling_endpoints ?? 0) === 0 ? "hi-green" : "hi-amber",
      },
    ];
  }
  return [
    { text: `${s.labeled_refdes ?? 0} RefDes`, tone: "hi-teal" },
    { text: `${s.unlabeled_refdes ?? 0} unlabeled`, tone: "" },
    { text: `${s.values_assigned ?? 0} values`, tone: "hi-green" },
  ];
}

function getLayerMetricPills(layer) {
  const s = layer.summary || {};
  if (layer.id === "layer_background") {
    return [
      { label: "Dotted Tracks", value: s.dotted_tracks ?? 0, tone: "tone-teal" },
      { label: "Border Segs", value: s.border_segments ?? 0 },
      {
        label: "Excluded Blocks",
        value: s.excluded_blocks ?? 0,
        tone: (s.excluded_blocks ?? 0) > 0 ? "tone-purple" : "",
      },
      { label: "Healed Crossings", value: s.healed_intersections ?? 0, tone: "tone-green" },
      { label: "Pixels Masked", value: (s.dotted_pixels_masked ?? 0).toLocaleString() },
      { label: "Stroke", value: `${s.stroke_width ?? 2}px` },
    ];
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

function getSubFiltersForLayer(layer) {
  if (!layer) return [];
  if (layer.id === "layer_background") {
    const arr = Array.isArray(layer.items) ? layer.items : [];
    return [
      { key: "all", label: "All", count: arr.length },
      {
        key: "dotted_track",
        label: "Dotted Tracks",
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

function formatRefDesHtml(refdes) {
  const clean = (refdes || "").trim();
  if (!clean) {
    return '<span class="badge-unlabeled" title="No RefDes annotated in source diagram">Unlabeled</span>';
  }
  return `<strong>${escapeHtml(clean)}</strong>`;
}

function formatCompTypeHtml(compType) {
  const t = String(compType || "part").toLowerCase();
  const extra =
    t === "varres" || t === "varcap" ? " tag-var" : t === "polcap" ? " tag-plus" : "";
  return `<span class="tag-pill${extra}">${escapeHtml(t.toUpperCase())}</span>`;
}

function formatBBoxText(bbox) {
  if (!Array.isArray(bbox) || bbox.length < 4) return "—";
  return `[${bbox
    .slice(0, 4)
    .map((v) => Math.round(Number(v) || 0))
    .join(", ")}]`;
}

function buildLayerTableHtml(
  layer,
  query,
  subFilter,
  limitKey,
  showAllMap,
  defaultLimit = 120
) {
  const q = (query || "").trim().toLowerCase();
  const showAll = Boolean(showAllMap[limitKey]);
  const matchAny = (fields) =>
    !q || fields.some((f) => String(f ?? "").toLowerCase().includes(q));

  const renderPaginated = (headers, rows, totalFiltered, emptyMsg) => {
    if (!totalFiltered) {
      return `<div class="layer-table-wrap"><table class="layer-table"><thead><tr>${headers
        .map((h) => `<th>${h}</th>`)
        .join("")}</tr></thead><tbody><tr><td colspan="${headers.length}" class="empty-cell">${escapeHtml(
        emptyMsg
      )}</td></tr></tbody></table></div>`;
    }
    const visible = showAll ? rows : rows.slice(0, defaultLimit);
    const moreFooter =
      !showAll && rows.length > defaultLimit
        ? `<div class="show-more-bar"><span>Showing ${visible.length} of ${rows.length} matching items</span><button type="button" class="btn btn-ghost btn-xs" data-show-all="${escapeHtml(
            limitKey
          )}">Show all ${rows.length}</button></div>`
        : "";
    return `<div class="layer-table-wrap"><table class="layer-table"><thead><tr>${headers
      .map((h) => `<th>${h}</th>`)
      .join("")}</tr></thead><tbody>${visible.join("")}</tbody></table>${moreFooter}</div>`;
  };

  if (layer.id === "layer_background") {
    let items = Array.isArray(layer.items) ? layer.items : [];
    if (subFilter && subFilter !== "all") items = items.filter((it) => it.kind === subFilter);
    items = items.filter((it) => matchAny([it.kind, it.subtype, it.orient, it.label]));
    const rows = items.map(
      (it) => `<tr>
        <td><span class="tag-pill">${escapeHtml(it.kind || "outline")}</span></td>
        <td class="mono">${escapeHtml(it.subtype || "—")}</td>
        <td class="mono">${escapeHtml(it.orient || "—")}</td>
        <td>${escapeHtml(it.label || "—")}</td>
        <td class="mono">${it.length != null ? `${Math.round(it.length)}px` : "—"}</td>
        <td class="mono muted">${escapeHtml(formatBBoxText(it.bbox))}</td>
      </tr>`
    );
    return renderPaginated(
      ["Kind", "Subtype", "Orient", "Label", "Length", "BBox"],
      rows,
      items.length,
      q
        ? "No background outlines match your search."
        : "Clean scan — no dotted circuit outlines or excluded blocks detected."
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
        <td>${escapeHtml(t.role || "—")}</td>
        <td><span class="tag-pill">${escapeHtml(t.category || "text")}</span></td>
        <td><span class="tag-pill ${dirCls}">${escapeHtml(dir)} ${t.angle_deg ?? 0}&deg;</span></td>
        <td class="mono">${Math.round((t.score ?? 0) * 100)}%</td>
        <td>${
          t.used
            ? '<span class="tag-pill tag-gnd">Bound</span>'
            : '<span class="badge-unlabeled">Note</span>'
        }</td>
        <td class="mono muted">${escapeHtml(formatBBoxText(t.bbox))}</td>
      </tr>`;
    });
    return renderPaginated(
      ["Text", "Role", "Category", "Dir", "Conf", "Status", "BBox"],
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
          <td class="mono muted">${escapeHtml(formatBBoxText(pm.bbox))}</td>
        </tr>`
      );
      return renderPaginated(
        ["Capacitor", "+ Side", "Image Coords", "Conf", "BBox"],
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
        matchAny([ep.name, ep.pin_number, ep.edge_side, ep.kind])
      );
      const rows = items.map(
        (ep) => `<tr>
          <td class="mono"><strong>${escapeHtml(ep.name || ep.pin_number || "PORT")}</strong></td>
          <td class="mono">${escapeHtml(ep.pin_number || "—")}</td>
          <td><span class="tag-pill">${escapeHtml(ep.edge_side || "?")}</span></td>
          <td>${escapeHtml(ep.kind || "port")}</td>
          <td class="mono">(${Math.round(ep.x ?? 0)}, ${Math.round(ep.y ?? 0)})</td>
          <td class="mono">${Math.round((ep.confidence ?? 0) * 100)}%</td>
        </tr>`
      );
      return renderPaginated(
        ["Port Name", "Pin #", "Edge", "Kind", "Coordinates", "Conf"],
        rows,
        items.length,
        "No external board-edge ports detected."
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
        c.part_number && c.part_number !== c.value
          ? `${c.value || ""} (${c.part_number})`.trim()
          : c.part_number || c.value || "—";
      return `<tr${c.id ? ` class="is-clickable" data-focus-comp="${escapeHtml(c.id)}"` : ""}>
        <td class="mono">${formatRefDesHtml(c.refdes)}</td>
        <td>${formatCompTypeHtml(c.type)}</td>
        <td class="mono">${escapeHtml(valStr)} ${badges.join(" ")}</td>
        <td class="mono">${c.port_count ?? "—"}</td>
        <td class="mono">${Math.round((c.confidence ?? 0) * 100)}%</td>
        <td class="mono muted">${escapeHtml(formatBBoxText(c.bbox))}</td>
      </tr>`;
    });
    return renderPaginated(
      ["Diagram RefDes", "Type", "Value / Polarity", "Pins", "Conf", "BBox"],
      rows,
      items.length,
      q ? "No Layer 3 components match your search." : "No components detected in Layer 3."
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
        <td class="mono">${n.connected_pin_count ?? (n.connected_pins || []).length}</td>
        <td>${pinsHtml}</td>
      </tr>`;
    });
    return renderPaginated(
      ["Net Name", "Segs", "Pins", "Connected Pins"],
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
    return `<tr${c.id ? ` class="is-clickable" data-focus-comp="${escapeHtml(c.id)}"` : ""}>
      <td class="mono">${formatRefDesHtml(c.refdes)}</td>
      <td>${srcTag}</td>
      <td>${formatCompTypeHtml(c.type)}</td>
      <td class="mono">${escapeHtml(c.value || "—")} ${badges.join(" ")}</td>
      <td class="mono">${escapeHtml(c.part_number || c.model || "—")}</td>
      <td class="mono">${escapeHtml(c.rotation || "R0")}</td>
      <td class="mono">${Math.round((c.confidence ?? 0) * 100)}%</td>
    </tr>`;
  });
  return renderPaginated(
    ["Diagram RefDes", "Source", "Type", "Value / Polarity", "Part # / Model", "Rot", "Conf"],
    rows,
    comps.length,
    q ? "No annotated components match your search." : "No components found."
  );
}

/**
 * Render a fresh, self-contained Conversion & 5-Stage Layered Viewer DOM tree into `containerEl`
 * with zero duplicate IDs across multiple instances.
 */
export function renderLayeredViewerMarkup(containerEl, options = {}) {
  const uid = ++_instanceSeq;
  const showSummaryBar = Boolean(options.showSummaryBar);
  const showPartsDrawer = options.showPartsDrawer !== false;
  const searchId = `lvSearchInput_${uid}`;
  const titleId = `lvContentsTitle_${uid}`;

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
          <button type="button" class="btn btn-secondary btn-xs" data-lv="btnRerun" title="Force fresh CV/OCR 5-stage pipeline execution (bypass cache)">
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

  containerEl.innerHTML = `
    <div class="viewer-panel lv-root" data-lv="root">
      ${summaryHtml}
      <div class="viewer-toolbar" data-lv="toolbar">
        <div class="seg-tabs viewer-layer-tabs" data-lv="viewModeTabs" role="tablist" aria-label="Schematic representation and detection layers">
          <button type="button" class="seg-tab active" data-view="schematic" role="tab" aria-selected="true">Rendered Schematic</button>
          <button type="button" class="seg-tab seg-tab-layers" data-view="all_layers" role="tab" aria-selected="false">All Layers</button>
          <button type="button" class="seg-tab" data-view="layer_background" role="tab" aria-selected="false" title="Background &amp; Dotted Outlines">Background</button>
          <button type="button" class="seg-tab" data-view="layer_text" role="tab" aria-selected="false" title="Text &amp; OCR Labels">Text</button>
          <button type="button" class="seg-tab" data-view="layer_text_removed" role="tab" aria-selected="false" title="Text Removed — Clean schematic image fed into component recognition">Text Removed</button>
          <button type="button" class="seg-tab" data-view="layer_components" role="tab" aria-selected="false" title="Components, Polarity &amp; Topology">Components</button>
          <button type="button" class="seg-tab" data-view="layer_lines" role="tab" aria-selected="false" title="Connected Wire Lines &amp; Nets">Lines</button>
          <button type="button" class="seg-tab" data-view="detections" role="tab" aria-selected="false" title="Final Annotated Symbols &amp; Pins">Symbols</button>
          <button type="button" class="seg-tab" data-view="wires" role="tab" aria-selected="false" title="Traced Wire Graph">Wire Graph</button>
          <button type="button" class="seg-tab" data-view="original" role="tab" aria-selected="false" title="Original Scan">Original Scan</button>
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

          <div class="zoom-group" data-lv="zoomToolbar" role="group" aria-label="Schematic zoom controls">
            <button data-lv="btnZoomOut" type="button" class="zoom-btn" title="Zoom Out (-)" aria-label="Zoom out">&minus;</button>
            <button data-lv="btnZoomReset" type="button" class="zoom-readout" title="Reset Zoom to 100% (0)" aria-label="Reset zoom to 100%">100%</button>
            <button data-lv="btnZoomIn" type="button" class="zoom-btn" title="Zoom In (+)" aria-label="Zoom in">+</button>
            <button data-lv="btnZoomFit" type="button" class="zoom-btn zoom-fit" title="Fit to View" aria-label="Fit view">Fit</button>
          </div>
        </div>
      </div>

      <div class="viewer-stage" data-lv="viewerStage">
        <div class="lv-state-overlay" data-lv="loadingOverlay" hidden role="status" aria-live="polite">
          <div class="lv-loading-pill">
            <div class="lv-spinner" aria-hidden="true"></div>
            <span data-lv="loadingMessage">Running 5-stage detection pipeline…</span>
          </div>
        </div>

        <div class="lv-state-overlay is-error" data-lv="errorOverlay" hidden role="alert">
          <div class="lv-error-card">
            <strong>Unable to run 5-stage conversion</strong>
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

        <div class="all-layers-wrap" data-lv="allLayersWrap" hidden>
          <div class="all-layers-head">
            <div>
              <strong>All 5 Detection Layers</strong>
              <span class="muted">Click any layer card to zoom at native resolution and inspect every detected item.</span>
            </div>
            <span data-lv="allLayersSummaryBadge" class="status-badge badge-teal">5 Layers</span>
          </div>
          <div data-lv="allLayersGrid" class="all-layers-grid"></div>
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
      </div>

      <section class="layer-contents-panel" data-lv="layerContentsPanel" aria-labelledby="${titleId}">
        <div class="layer-contents-head">
          <div class="layer-contents-title-row">
            <span data-lv="layerContentsStagePill" class="stage-pill">ALL 5</span>
            <div>
              <h3 id="${titleId}" data-lv="layerContentsTitle">Detection Layers &amp; Contents</h3>
              <p data-lv="layerContentsSubtitle" class="muted">Inspect what each of the 5 vision &amp; topology stages detected.</p>
            </div>
          </div>
          <div class="layer-contents-controls">
            <div data-lv="layerQuickJump" class="layer-quick-jump" role="group" aria-label="Jump to detection layer">
              <button type="button" class="lq-btn active" data-jump="all_layers">All</button>
              <button type="button" class="lq-btn" data-jump="layer_background">Background</button>
              <button type="button" class="lq-btn" data-jump="layer_text">Text</button>
              <button type="button" class="lq-btn" data-jump="layer_components">Components</button>
              <button type="button" class="lq-btn" data-jump="layer_lines">Lines</button>
              <button type="button" class="lq-btn" data-jump="detections">Final</button>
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

      ${partsDrawerHtml}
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
    });
  }

  const q = (name) => rootEl.querySelector(`[data-lv="${name}"]`);

  const els = {
    summaryBar: q("summaryBar"),
    summaryLive: q("summaryLive"),
    summaryGt: q("summaryGt"),
    summaryErc: q("summaryErc"),
    summaryMeta: q("summaryMeta"),
    btnRerun: q("btnRerun"),
    viewModeTabs: q("viewModeTabs"),
    canvasControls: q("canvasControls"),
    ghostSlider: q("ghostSlider"),
    chkPaperTheme: q("chkPaperTheme"),
    zoomToolbar: q("zoomToolbar"),
    btnZoomOut: q("btnZoomOut"),
    btnZoomReset: q("btnZoomReset"),
    btnZoomIn: q("btnZoomIn"),
    btnZoomFit: q("btnZoomFit"),
    viewerStage: q("viewerStage"),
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
    allLayersWrap: q("allLayersWrap"),
    allLayersSummaryBadge: q("allLayersSummaryBadge"),
    allLayersGrid: q("allLayersGrid"),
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
    activeView: options.defaultView || "schematic",
    activeInspectorLayer: "all_layers",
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
        state.activeView !== "all_layers" &&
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
    if (!job) {
      if (els.summaryLive) els.summaryLive.textContent = "Live Pipeline: —";
      if (els.summaryGt) els.summaryGt.hidden = true;
      if (els.summaryErc) els.summaryErc.hidden = true;
      if (els.summaryMeta) els.summaryMeta.hidden = true;
      return;
    }

    const comps = job.schematic?.components || [];
    const erc = job.erc || {};
    const l2 = state.layerCatalog.find((l) => l.id === "layer_text")?.summary || {};
    const l4 = state.layerCatalog.find((l) => l.id === "layer_lines")?.summary || {};
    const netsCount = erc.node_count ?? l4.nets ?? 0;
    const ocrCount = l2.total ?? job.meta?.ocr_tokens_detected ?? 0;

    if (els.summaryLive) {
      els.summaryLive.innerHTML = `Live: <strong>${comps.length}</strong> parts &middot; <strong>${netsCount}</strong> nets &middot; <strong>${ocrCount}</strong> OCR`;
    }

    const gt = state.groundTruthSummary || job.ground_truth_summary || null;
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

  function renderAllLayersGrid(job) {
    const grid = els.allLayersGrid;
    if (!grid) return;
    grid.innerHTML = "";
    const catalog = state.layerCatalog || [];
    const totalItems = catalog.reduce((acc, l) => acc + (Number(l.item_count) || 0), 0);

    // Build visual gallery cards: all catalog layers + dedicated Text Removed input card right after Text
    const cards = [];
    for (const layer of catalog) {
      cards.push({
        viewId: layer.id,
        previewKey: layer.preview_key || layer.id,
        badge: layer.short_label || layer.title,
        countText: `${layer.item_count ?? 0} items`,
        title: layer.title,
        chips: getLayerCardMiniChips(layer),
      });
      if (layer.id === "layer_text") {
        const s = layer.summary || {};
        const trChips = [];
        if ((s.text_pixels_masked ?? 0) > 0) {
          trChips.push({ text: `${s.text_pixels_masked} px masked`, tone: "tone-teal" });
        }
        if ((s.healed_intersections ?? 0) > 0) {
          trChips.push({ text: `${s.healed_intersections} healed`, tone: "tone-green" });
        }
        trChips.push({ text: "Component recognizer input", tone: "" });
        cards.push({
          viewId: "layer_text_removed",
          previewKey: "layer_text_removed",
          badge: "Text Removed",
          countText: "Clean Input",
          title: "Text Removed (Component Input)",
          chips: trChips,
        });
      }
    }

    if (els.allLayersSummaryBadge) {
      els.allLayersSummaryBadge.textContent = `${cards.length} Views · ${totalItems} Items`;
    }

    for (const cItem of cards) {
      const key = cItem.previewKey;
      const primarySrc = getJobLayerUrl(job, key, state.cacheBust);
      const fallbackSrc =
        job?.previews?.[key] || job?.previews?.detections || job?.previews?.original || "";

      const card = document.createElement("button");
      card.type = "button";
      card.className = "layer-card";
      card.dataset.layerId = cItem.viewId;
      card.innerHTML = `
        <div class="layer-card-thumb">
          ${
            primarySrc
              ? `<img alt="${escapeHtml(cItem.title)} preview" loading="lazy" decoding="async" />`
              : `<span class="layer-thumb-fallback">Preview unavailable for this cached job</span>`
          }
          <span class="layer-card-stage">${escapeHtml(cItem.badge)}</span>
          <span class="layer-card-count">${escapeHtml(cItem.countText)}</span>
        </div>
        <div class="layer-card-body">
          <div class="layer-card-title">${escapeHtml(cItem.title)}</div>
          <div class="layer-card-chips">
            ${cItem.chips
              .map((c) => `<span class="layer-mini-chip ${c.tone}">${escapeHtml(c.text)}</span>`)
              .join("")}
          </div>
        </div>
      `;
      const img = card.querySelector("img");
      if (img && primarySrc) {
        if (fallbackSrc && fallbackSrc !== primarySrc) {
          img.onerror = () => {
            img.onerror = null;
            img.src = fallbackSrc;
          };
        }
        img.src = primarySrc;
      }
      card.addEventListener("click", () => {
        setViewMode(cItem.viewId);
      });
      grid.appendChild(card);
    }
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

  function wireLayerBodyInteractions(container) {
    container.querySelectorAll("[data-focus-layer]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        setViewMode(btn.dataset.focusLayer);
        if (options.scrollToStageOnFocus && els.viewerStage) {
          els.viewerStage.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
    });
    container.querySelectorAll("[data-show-all]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.layerShowAllLimit[btn.dataset.showAll] = true;
        renderLayerContentsExplorer();
      });
    });
    container.querySelectorAll("[data-focus-comp]").forEach((tr) => {
      tr.addEventListener("click", () => focusComponentOnCanvas(tr.dataset.focusComp));
    });
  }

  function renderLayerContentsExplorer() {
    const catalog = state.layerCatalog || [];
    const activeKey = state.activeInspectorLayer || "all_layers";

    if (els.layerQuickJump) {
      els.layerQuickJump.querySelectorAll(".lq-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.jump === activeKey);
      });
    }

    const metricsEl = els.layerMetricsStrip;
    const subFiltersEl = els.layerSubFilters;
    const bodyEl = els.layerContentsBody;
    if (!metricsEl || !subFiltersEl || !bodyEl) return;

    if (!catalog.length) {
      if (els.layerContentsStagePill) els.layerContentsStagePill.textContent = "LAYERS";
      if (els.layerContentsTitle)
        els.layerContentsTitle.textContent = "Detection Layers & Contents";
      if (els.layerContentsSubtitle) {
        els.layerContentsSubtitle.textContent =
          "Convert a schematic to inspect all 5 detection layers.";
      }
      metricsEl.innerHTML = "";
      subFiltersEl.hidden = true;
      bodyEl.innerHTML = "";
      return;
    }

    if (activeKey === "all_layers") {
      if (els.layerContentsStagePill) els.layerContentsStagePill.textContent = "ALL 5";
      if (els.layerContentsTitle) {
        els.layerContentsTitle.textContent = "All 5 Detection Layers — Itemized Contents";
      }
      if (els.layerContentsSubtitle) {
        els.layerContentsSubtitle.textContent =
          "Expand any layer below to browse its exact OCR tokens, components, capacitor (+) marks, junctions, crossings, and traced nets.";
      }

      const l1 = catalog.find((l) => l.id === "layer_background")?.summary || {};
      const l2 = catalog.find((l) => l.id === "layer_text")?.summary || {};
      const l3 = catalog.find((l) => l.id === "layer_components")?.summary || {};
      const l4 = catalog.find((l) => l.id === "layer_lines")?.summary || {};
      const l5 = catalog.find((l) => l.id === "detections")?.summary || {};
      const overviewPills = [
        { label: "Healed", value: l1.healed_intersections ?? 0 },
        { label: "OCR Tokens", value: l2.total ?? 0, tone: "tone-teal" },
        { label: "Components", value: l3.components ?? 0, tone: "tone-teal" },
        {
          label: "Cap (+) Marks",
          value: l3.cap_plus_marks ?? 0,
          tone: (l3.cap_plus_marks ?? 0) > 0 ? "tone-amber" : "",
        },
        {
          label: "Suppressed (+)-Junc",
          value: l3.plus_junctions_suppressed ?? 0,
          tone: (l3.plus_junctions_suppressed ?? 0) > 0 ? "tone-green" : "",
        },
        { label: "Traced Nets", value: l4.nets ?? 0, tone: "tone-purple" },
        {
          label: "Diagram RefDes",
          value: `${l5.labeled_refdes ?? 0} / ${
            (l5.labeled_refdes ?? 0) + (l5.unlabeled_refdes ?? 0)
          }`,
          tone: "tone-green",
        },
      ];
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
      bodyEl.innerHTML = catalog
        .map((layer) => {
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
            `acc_${layer.id}`,
            state.layerShowAllLimit,
            40
          );
          const openAttr = layer.id === "layer_components" || Boolean(query.trim()) ? " open" : "";
          return `
            <details class="layer-accordion"${openAttr}>
              <summary>
                <span class="acc-left">
                  <span class="acc-stage">${escapeHtml(layer.short_label || layer.title)}</span>
                  <span class="acc-title">${escapeHtml(layer.title)}</span>
                </span>
                <span class="acc-right">
                  <span class="tag-pill">${layer.item_count ?? 0} items</span>
                  <button type="button" class="btn btn-ghost btn-xs" data-focus-layer="${escapeHtml(
                    layer.id
                  )}">Inspect Image &rarr;</button>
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
      wireLayerBodyInteractions(bodyEl);
      return;
    }

    const layer = catalog.find((l) => l.id === activeKey) || catalog[0];
    if (els.layerContentsStagePill) {
      els.layerContentsStagePill.textContent = layer.short_label || layer.title;
    }
    if (els.layerContentsTitle) {
      els.layerContentsTitle.textContent = layer.title;
    }
    if (els.layerContentsSubtitle) {
      els.layerContentsSubtitle.textContent = `${
        layer.item_count ?? 0
      } items captured in this detection stage.`;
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
          renderLayerContentsExplorer();
        });
      });
    } else {
      subFiltersEl.hidden = true;
    }

    bodyEl.innerHTML = buildLayerTableHtml(
      layer,
      state.layerSearchQuery,
      state.layerSubFilter,
      `single_${layer.id}_${state.layerSubFilter}`,
      state.layerShowAllLimit,
      120
    );
    wireLayerBodyInteractions(bodyEl);
  }

  function renderPartsTable(comps) {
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
      tr.addEventListener("click", () => focusComponentOnCanvas(c.id));
      tbody.appendChild(tr);
    }
  }

  function setViewMode(nextMode, { silent = false } = {}) {
    state.activeView = nextMode;
    if (els.viewModeTabs) {
      els.viewModeTabs.querySelectorAll(".seg-tab").forEach((btn) => {
        const active = btn.dataset.view === nextMode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
    }

    const isCanvas = nextMode === "schematic";
    const isGallery = nextMode === "all_layers";
    const isRaster = !isCanvas && !isGallery;

    if (els.viewerStage) els.viewerStage.classList.toggle("is-gallery", isGallery);
    if (els.schematicCanvasWrap) els.schematicCanvasWrap.hidden = !isCanvas;
    if (els.allLayersWrap) els.allLayersWrap.hidden = !isGallery;
    if (els.imageLayerWrap) els.imageLayerWrap.hidden = !isRaster;
    if (els.canvasControls) els.canvasControls.hidden = !isCanvas;
    if (els.zoomToolbar) els.zoomToolbar.hidden = isGallery;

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
      state.activeInspectorLayer = "layer_text";
      state.layerSubFilter = "all";
    } else if (nextMode === "wires") {
      state.activeInspectorLayer = "layer_lines";
      state.layerSubFilter = "all";
    } else if (
      nextMode === "all_layers" ||
      nextMode === "schematic" ||
      nextMode === "original"
    ) {
      state.activeInspectorLayer = "all_layers";
      state.layerSubFilter = "all";
    }
    renderLayerContentsExplorer();

    if (isCanvas) {
      if (els.btnZoomReset) {
        els.btnZoomReset.textContent = `${renderer.getZoomPercent()}%`;
      }
      requestAnimationFrame(() => {
        renderer.resize();
        renderer.fitToView();
        state.needsCanvasFit = false;
      });
    } else if (isGallery) {
      if (state.currentJob) renderAllLayersGrid(state.currentJob);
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

  function setLoading(isLoading, message = "Running 5-stage detection pipeline…") {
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
      els.btnRerun.textContent = state.loading ? "Running…" : "Re-run Detection";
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
      state.activeInspectorLayer = "all_layers";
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
    renderAllLayersGrid(jobData);
    renderPartsTable(jobData.schematic?.components || []);
  }

  function setLibrary(symbolLib) {
    state.symbolLib = symbolLib || {};
    renderer.setLibrary(state.symbolLib);
  }

  function resize() {
    if (state.activeView === "schematic") {
      renderer.resize();
      if (state.needsCanvasFit && els.renderCanvas?.clientWidth > 0) {
        renderer.fitToView();
        state.needsCanvasFit = false;
      }
    } else if (state.activeView !== "all_layers") {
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
    if (els.allLayersGrid) els.allLayersGrid.innerHTML = "";
    if (els.partsTableBody) els.partsTableBody.innerHTML = "";
    if (els.partsCountSpan) els.partsCountSpan.textContent = "0";
    renderSummaryBar();
    renderLayerContentsExplorer();
  }

  function zoomIn() {
    if (state.activeView === "schematic") renderer.zoomIn();
    else if (state.activeView !== "all_layers") layerZoomViewer.zoomIn();
  }

  function zoomOut() {
    if (state.activeView === "schematic") renderer.zoomOut();
    else if (state.activeView !== "all_layers") layerZoomViewer.zoomOut();
  }

  function resetZoom() {
    if (state.activeView === "schematic") renderer.resetZoom();
    else if (state.activeView !== "all_layers") layerZoomViewer.reset100();
  }

  function fit() {
    if (state.activeView === "schematic") renderer.fitToView();
    else if (state.activeView !== "all_layers") layerZoomViewer.fit();
  }

  // --- INTERNAL EVENT WIRING ---
  if (els.viewModeTabs) {
    els.viewModeTabs.querySelectorAll(".seg-tab").forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.view));
    });
  }

  if (els.layerQuickJump) {
    els.layerQuickJump.querySelectorAll(".lq-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.jump;
        state.activeInspectorLayer = target;
        state.layerSubFilter = target === "layer_components" ? "components" : "all";
        if (state.activeView !== "schematic") {
          setViewMode(target);
        } else {
          renderLayerContentsExplorer();
        }
      });
    });
  }

  if (els.layerSearchInput) {
    els.layerSearchInput.addEventListener("input", (e) => {
      state.layerSearchQuery = e.target.value || "";
      renderLayerContentsExplorer();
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

  return {
    rootEl,
    renderer,
    layerZoomViewer,
    setLibrary,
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
      canvasResizeObserver?.disconnect();
      layerZoomViewer?.destroy?.();
    },
  };
}
