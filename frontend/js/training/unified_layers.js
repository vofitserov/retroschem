/**
 * RetroSchem R&D Studio — Unified Single-Canvas Layer Renderer & GT-vs-Live Diff Engine
 *
 * Powers the simplified single-viewport inspector where Ground Truth labels,
 * Live vector Schematic, Live detections/OCR/outlines/wires, and GT-vs-Live Diff
 * all align pixel-for-pixel in one shared pan/zoom coordinate space `(0..W, 0..H)`.
 */

import {
  drawComponent,
  drawMagneticCores,
  drawNetLabel,
  getWorldPins,
} from "../symbols.js";
import {
  EXT_PORT_COLOR,
  classColor,
  getBBoxPx,
  getGeminiPinsPx,
  getYoloKeypointsPx,
  svgEl,
} from "./state.js";

const AUX_CLASSES = new Set([
  "junction",
  "crossing",
  "cap_plus",
  "ic_pin",
  "switch_pin",
]);

const CLASS_ALIAS = Object.freeze({
  opamp2: "opamp",
  potentiometer: "varres",
  trimmer: "varres",
  ceramic_filter: "crystal",
  filter: "crystal",
});

export const DIFF_COLORS = Object.freeze({
  matched: "#34d399",
  missed: "#f87171",
  mismatched: "#f59e0b",
  extra: "#c084fc",
});

function normCls(cls) {
  const c = String(cls || "unknown").trim().toLowerCase();
  return CLASS_ALIAS[c] || c;
}

export function bboxIoU(a, b) {
  const ax1 = a[0] + a[2];
  const ay1 = a[1] + a[3];
  const bx1 = b[0] + b[2];
  const by1 = b[1] + b[3];
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(ax1, bx1);
  const iy1 = Math.min(ay1, by1);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  const inter = (ix1 - ix0) * (iy1 - iy0);
  const union = Math.max(1, a[2] * a[3] + b[2] * b[3] - inter);
  return inter / union;
}

function centerInside(inner, outer, pad = 6) {
  const cx = inner[0] + inner[2] * 0.5;
  const cy = inner[1] + inner[3] * 0.5;
  return (
    cx >= outer[0] - pad &&
    cx <= outer[0] + outer[2] + pad &&
    cy >= outer[1] - pad &&
    cy <= outer[1] + outer[3] + pad
  );
}

// ---------------------------------------------------------------------------
// 1. Unified Merged Ground-Truth Components (YOLO-Pose + Gemini Audited)
// ---------------------------------------------------------------------------

/**
 * Merge YOLO-Pose boxes/keypoints with Gemini Audited RefDes/Value/Part# metadata
 * into one unified GT component list so users never need to switch between two
 * separate tabs for the same physical components.
 */
export function buildMergedGtComponents(detail, imgW, imgH, { variant = "merged" } = {}) {
  if (!detail) return [];
  const yolo = Array.isArray(detail.yolo_labels) ? detail.yolo_labels : [];
  const gemini = Array.isArray(detail.gemini_objects) ? detail.gemini_objects : [];

  if (variant === "yolo") {
    return yolo.map((it, i) => {
      const idx = it.index ?? i;
      const cls = String(it.cls || "unknown");
      return {
        key: `gt_y_${idx}`,
        source: "yolo",
        yoloIdx: idx,
        geminiIdx: null,
        cls,
        isAux: AUX_CLASSES.has(cls.toLowerCase()),
        bbox: getBBoxPx(it, imgW, imgH),
        keypoints: getYoloKeypointsPx(it, imgW, imgH),
        refdes: "",
        value: "",
        part_number: "",
      };
    });
  }

  if (variant === "gemini") {
    return gemini.map((it, i) => {
      const idx = it.index ?? i;
      const cls = String(it.cls || "unknown");
      return {
        key: `gt_g_${idx}`,
        source: "gemini",
        yoloIdx: null,
        geminiIdx: idx,
        cls,
        isAux: AUX_CLASSES.has(cls.toLowerCase()),
        bbox: getBBoxPx(it, imgW, imgH),
        keypoints: getGeminiPinsPx(it, imgW, imgH),
        refdes: it.refdes || "",
        value: it.value || "",
        part_number: it.part_number || "",
      };
    });
  }

  // Merged mode: start from YOLO-Pose (authoritative boxes + pin keypoints) and enrich
  // from Gemini Audited metadata by best IoU match, then include unmatched Gemini items.
  const gemEntries = gemini.map((g, i) => ({
    idx: g.index ?? i,
    raw: g,
    cls: String(g.cls || "unknown"),
    bbox: getBBoxPx(g, imgW, imgH),
    matched: false,
  }));

  const merged = [];
  for (let i = 0; i < yolo.length; i++) {
    const y = yolo[i];
    const yIdx = y.index ?? i;
    const cls = String(y.cls || "unknown");
    const yBox = getBBoxPx(y, imgW, imgH);
    const yNorm = normCls(cls);

    let bestGem = null;
    let bestScore = 0;
    for (const g of gemEntries) {
      if (g.matched) continue;
      const iou = bboxIoU(yBox, g.bbox);
      if (iou < 0.25) continue;
      const sameClsBonus = normCls(g.cls) === yNorm ? 0.2 : 0;
      const score = iou + sameClsBonus;
      if (score > bestScore) {
        bestScore = score;
        bestGem = g;
      }
    }

    let refdes = "";
    let value = "";
    let partNumber = "";
    let geminiIdx = null;
    if (bestGem) {
      bestGem.matched = true;
      geminiIdx = bestGem.idx;
      refdes = bestGem.raw.refdes || "";
      value = bestGem.raw.value || "";
      partNumber = bestGem.raw.part_number || "";
    }

    merged.push({
      key: `gt_y_${yIdx}`,
      source: bestGem ? "merged" : "yolo",
      yoloIdx: yIdx,
      geminiIdx,
      cls,
      isAux: AUX_CLASSES.has(cls.toLowerCase()),
      bbox: yBox,
      keypoints: getYoloKeypointsPx(y, imgW, imgH),
      refdes,
      value,
      part_number: partNumber,
    });
  }

  for (const g of gemEntries) {
    if (g.matched) continue;
    merged.push({
      key: `gt_g_${g.idx}`,
      source: "gemini",
      yoloIdx: null,
      geminiIdx: g.idx,
      cls: g.cls,
      isAux: AUX_CLASSES.has(g.cls.toLowerCase()),
      bbox: g.bbox,
      keypoints: getGeminiPinsPx(g.raw, imgW, imgH),
      refdes: g.raw.refdes || "",
      value: g.raw.value || "",
      part_number: g.raw.part_number || "",
    });
  }

  return merged;
}

// ---------------------------------------------------------------------------
// 2. Live Algorithm Extraction (Components, Topology & OCR in Native Tile px)
// ---------------------------------------------------------------------------

function extractCatalogSection(layersData, id) {
  const cat = layersData?.meta?.layers?.catalog;
  if (!Array.isArray(cat)) return null;
  return cat.find((s) => s && s.id === id) || null;
}

export function extractLiveComponents(layersData, imgW, imgH) {
  const out = {
    components: [],
    junctions: [],
    crossings: [],
    externalPorts: [],
  };
  if (!layersData) return out;

  const sch = layersData.schematic || {};
  const tf = sch.image_transform || { scale: 1, offset_x: 0, offset_y: 0 };
  const tfScale = Number(tf.scale) || 1;
  const tfOffX = Number(tf.offset_x) || 0;
  const tfOffY = Number(tf.offset_y) || 0;

  const comps = Array.isArray(sch.components) ? sch.components : [];
  for (let i = 0; i < comps.length; i++) {
    const c = comps[i];
    let bbox = null;
    if (Array.isArray(c.source_bbox) && c.source_bbox.length === 4) {
      bbox = c.source_bbox.map(Number);
    } else if (c.x != null && c.y != null) {
      const px = (Number(c.x) - tfOffX) / tfScale;
      const py = (Number(c.y) - tfOffY) / tfScale;
      const sz = Math.max(24, Math.round(48 / tfScale));
      bbox = [px - sz / 2, py - sz / 2, sz, sz];
    }
    if (!bbox) continue;

    const ann = c.annotations || {};
    const pins = [];
    if (Array.isArray(ann.ports)) {
      for (let p = 0; p < ann.ports.length; p++) {
        const pt = ann.ports[p];
        if (pt && pt.x != null && pt.y != null) {
          pins.push({ x: Number(pt.x), y: Number(pt.y), name: pt.name || `p${p}` });
        }
      }
    }

    const cls = String(c.type || "unknown");
    out.components.push({
      key: `live_c_${c.id || i}`,
      id: c.id || `c_${i}`,
      cls,
      isAux: AUX_CLASSES.has(cls.toLowerCase()),
      bbox: [
        Math.max(0, Math.min(imgW - 2, bbox[0])),
        Math.max(0, Math.min(imgH - 2, bbox[1])),
        Math.max(4, bbox[2]),
        Math.max(4, bbox[3]),
      ],
      pins,
      refdes: c.refdes || "",
      value: c.value || "",
      part_number: c.part_number || c.model || "",
      confidence: c.confidence ?? 1.0,
      worldX: c.x,
      worldY: c.y,
    });
  }

  const compLayer = extractCatalogSection(layersData, "layer_components");
  const compItems = compLayer?.items;
  if (compItems && typeof compItems === "object" && !Array.isArray(compItems)) {
    if (Array.isArray(compItems.junctions)) out.junctions = compItems.junctions;
    if (Array.isArray(compItems.crossings)) out.crossings = compItems.crossings;
    if (Array.isArray(compItems.external_ports)) out.externalPorts = compItems.external_ports;
  }

  return out;
}

export function extractLiveOcrTokens(layersData, imgW, imgH) {
  if (!layersData) return [];
  const raw = Array.isArray(layersData.ocr_tokens) ? layersData.ocr_tokens : [];
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const t = raw[i];
    if (!t) continue;
    let bbox = null;
    if (Array.isArray(t.bbox) && t.bbox.length === 4) {
      bbox = t.bbox.map(Number);
    } else if (t.x != null && t.y != null && t.w != null && t.h != null) {
      bbox = [Number(t.x), Number(t.y), Number(t.w), Number(t.h)];
    }
    if (!bbox) continue;
    out.push({
      key: `live_ocr_${i}`,
      idx: i,
      text: String(t.text || ""),
      category: String(t.kind || t.category || "other").toLowerCase(),
      orientation: t.orientation || "H",
      score: Number(t.score ?? 1),
      used: Boolean(t.used),
      bbox: [
        Math.max(0, Math.min(imgW - 2, bbox[0])),
        Math.max(0, Math.min(imgH - 2, bbox[1])),
        Math.max(4, bbox[2]),
        Math.max(4, bbox[3]),
      ],
    });
  }
  return out;
}

// ---------------------------------------------------------------------------
// 3. Automatic GT vs. Live Component Diff Engine
// ---------------------------------------------------------------------------

export function computeGtLiveDiff(gtParts, liveParts) {
  const gtCore = (gtParts || []).filter((g) => !g.isAux);
  const liveCore = (liveParts || []).filter((l) => !l.isAux);

  const pairs = [];
  for (let gi = 0; gi < gtCore.length; gi++) {
    const g = gtCore[gi];
    for (let li = 0; li < liveCore.length; li++) {
      const l = liveCore[li];
      const iou = bboxIoU(g.bbox, l.bbox);
      const centerHit = iou >= 0.12 && (centerInside(g.bbox, l.bbox, 10) || centerInside(l.bbox, g.bbox, 10));
      if (iou < 0.22 && !centerHit) continue;
      const sameCls = normCls(g.cls) === normCls(l.cls);
      pairs.push({
        gi,
        li,
        iou,
        sameCls,
        score: iou + (sameCls ? 1.0 : 0.0),
      });
    }
  }

  pairs.sort((a, b) => b.score - a.score);

  const matchedGt = new Set();
  const matchedLive = new Set();
  const items = [];
  const gtStatusMap = new Map();
  const liveStatusMap = new Map();

  for (const p of pairs) {
    if (matchedGt.has(p.gi) || matchedLive.has(p.li)) continue;
    matchedGt.add(p.gi);
    matchedLive.add(p.li);
    const g = gtCore[p.gi];
    const l = liveCore[p.li];
    const status = p.sameCls ? "matched" : "mismatched";
    gtStatusMap.set(g.key, { status, iou: p.iou, partner: l });
    liveStatusMap.set(l.key, { status, iou: p.iou, partner: g });
    items.push({
      key: `diff_${status}_${g.key}_${l.key}`,
      status,
      iou: p.iou,
      gt: g,
      live: l,
      cls: g.cls,
      liveCls: l.cls,
      bbox: g.bbox,
      liveBbox: l.bbox,
      label: g.refdes || l.refdes || g.cls.toUpperCase(),
    });
  }

  for (let gi = 0; gi < gtCore.length; gi++) {
    if (matchedGt.has(gi)) continue;
    const g = gtCore[gi];
    gtStatusMap.set(g.key, { status: "missed", iou: 0, partner: null });
    items.push({
      key: `diff_missed_${g.key}`,
      status: "missed",
      iou: 0,
      gt: g,
      live: null,
      cls: g.cls,
      liveCls: "",
      bbox: g.bbox,
      liveBbox: null,
      label: g.refdes || g.cls.toUpperCase(),
    });
  }

  for (let li = 0; li < liveCore.length; li++) {
    if (matchedLive.has(li)) continue;
    const l = liveCore[li];
    liveStatusMap.set(l.key, { status: "extra", iou: 0, partner: null });
    items.push({
      key: `diff_extra_${l.key}`,
      status: "extra",
      iou: 0,
      gt: null,
      live: l,
      cls: l.cls,
      liveCls: l.cls,
      bbox: l.bbox,
      liveBbox: l.bbox,
      label: l.refdes || l.cls.toUpperCase(),
    });
  }

  const order = { missed: 0, mismatched: 1, extra: 2, matched: 3 };
  items.sort((a, b) => (order[a.status] - order[b.status]) || (a.bbox[1] - b.bbox[1]));

  const counts = {
    all: items.length,
    missed: items.filter((x) => x.status === "missed").length,
    mismatched: items.filter((x) => x.status === "mismatched").length,
    extra: items.filter((x) => x.status === "extra").length,
    matched: items.filter((x) => x.status === "matched").length,
  };

  return { counts, items, gtStatusMap, liveStatusMap };
}

// ---------------------------------------------------------------------------
// 4. Pixel-Aligned Vector Live Schematic Canvas Overlay (`symbols.js`)
// ---------------------------------------------------------------------------

export function renderSchematicToCanvas(
  canvas,
  layersData,
  symbolLib,
  imgW,
  imgH,
  { lightMode = false, selectedId = null, hoveredId = null } = {}
) {
  if (!canvas || !layersData?.schematic || !imgW || !imgH) return;
  const sch = layersData.schematic;
  const tf = sch.image_transform || { scale: 1.0, offset_x: 0, offset_y: 0 };
  const tfScale = Number(tf.scale) || 1.0;
  const tfOffX = Number(tf.offset_x) || 0;
  const tfOffY = Number(tf.offset_y) || 0;

  // Render at crisp HiDPI (capped so multi-megapixel sheets stay fast & light in GPU memory)
  const renderScale = Math.min(2.0, Math.max(1.0, 2200 / Math.max(imgW, imgH)));
  const cw = Math.max(1, Math.round(imgW * renderScale));
  const ch = Math.max(1, Math.round(imgH * renderScale));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  ctx.save();
  // Map schematic world coordinates (wx, wy) -> tile image pixels -> canvas pixels
  ctx.scale(renderScale / tfScale, renderScale / tfScale);
  ctx.translate(-tfOffX, -tfOffY);

  // 0. Authentic subtle LTspice 16-unit dot grid (matches canvas.js schematic view)
  const worldX0 = tfOffX;
  const worldY0 = tfOffY;
  const worldX1 = tfOffX + imgW * tfScale;
  const worldY1 = tfOffY + imgH * tfScale;
  const gridStep = 16;
  const gxStart = Math.floor(worldX0 / gridStep) * gridStep;
  const gyStart = Math.floor(worldY0 / gridStep) * gridStep;
  ctx.fillStyle = lightMode ? "rgba(30, 41, 59, 0.16)" : "rgba(148, 163, 184, 0.16)";
  for (let gx = gxStart; gx <= worldX1; gx += gridStep) {
    for (let gy = gyStart; gy <= worldY1; gy += gridStep) {
      ctx.fillRect(gx - 0.8, gy - 0.8, 1.6, 1.6);
    }
  }

  // 1. Wires
  const wireBaseColor = lightMode ? "#0b6b45" : "#2dd4bf";
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = wireBaseColor;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (const w of sch.wires || []) {
    ctx.moveTo(w.x1, w.y1);
    ctx.lineTo(w.x2, w.y2);
  }
  ctx.stroke();
  ctx.restore();

  // 2. Junction dots
  ctx.save();
  ctx.fillStyle = wireBaseColor;
  const drawnJ = new Set();
  for (const j of sch.junctions || []) {
    const jk = `${j.x},${j.y}`;
    if (drawnJ.has(jk)) continue;
    drawnJ.add(jk);
    ctx.beginPath();
    ctx.arc(j.x, j.y, 4.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // 3. Connected pins set for crisp symbol drawing
  const connectedPins = new Set();
  for (const w of sch.wires || []) {
    connectedPins.add(`${Math.round(w.x1)},${Math.round(w.y1)}`);
    connectedPins.add(`${Math.round(w.x2)},${Math.round(w.y2)}`);
  }
  const netLabelPinSet = new Set(
    (sch.labels || []).map((l) => `${Math.round(l.x)},${Math.round(l.y)}`)
  );

  // 4. Components
  const lib = symbolLib || {};
  for (const comp of sch.components || []) {
    drawComponent(ctx, comp, lib, {
      selected: selectedId !== null && comp.id === selectedId,
      hovered: hoveredId !== null && comp.id === hoveredId,
      lightMode,
      lowConf: (comp.confidence ?? 1.0) < 0.72,
      connectedPinSet: connectedPins,
      netLabelPinSet,
      imageTransform: sch.image_transform,
    });
  }

  // 5. Coupled magnetic cores
  drawMagneticCores(ctx, sch, { lightMode });

  // 6. Net & Ground Labels
  for (const lbl of sch.labels || []) {
    drawNetLabel(ctx, lbl, { selected: false, lightMode });
  }

  // 7. ERC Issue Badges
  for (const iss of layersData.erc?.issues || []) {
    if (iss.x == null || iss.y == null || iss.severity === "info") continue;
    ctx.save();
    ctx.strokeStyle = iss.severity === "error" ? "#f87171" : "#f5a623";
    ctx.fillStyle =
      iss.severity === "error" ? "rgba(248,113,113,0.18)" : "rgba(245,166,35,0.18)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(iss.x, iss.y, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  ctx.restore();
}

// ---------------------------------------------------------------------------
// 5. SVG Overlay Primitives for Live Detections & GT-vs-Live Diff Mode
// ---------------------------------------------------------------------------

function makeTag(x, y, text, color, placeBelow = false) {
  const anchor = svgEl("g", { transform: `translate(${x.toFixed(1)}, ${y.toFixed(1)})` });
  const scaled = svgEl("g", { class: "ov-scale" });
  const padX = 5;
  const h = 17;
  const w = Math.max(30, text.length * 6.3 + padX * 2);
  const ty = placeBelow ? 3 : -(h + 3);
  scaled.appendChild(
    svgEl("rect", {
      class: "ov-tag-bg",
      x: 0,
      y: ty,
      width: w.toFixed(1),
      height: h,
      stroke: color,
    })
  );
  const t = svgEl("text", { class: "ov-tag-text", x: padX, y: ty + h / 2 });
  t.textContent = text;
  scaled.appendChild(t);
  anchor.appendChild(scaled);
  return anchor;
}

export function appendLivePartsSvg(svg, liveInfo, { overlays, hiddenClasses, onHover, onClick }) {
  if (!liveInfo) return;
  const frag = document.createDocumentFragment();

  if (overlays.junctions) {
    for (const j of liveInfo.junctions || []) {
      const cx = Number(j.x ?? j[0] ?? 0);
      const cy = Number(j.y ?? j[1] ?? 0);
      const g = svgEl("g", { class: "ov-live-topo" });
      g.appendChild(
        svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: 5,
          fill: "#22c55e",
          "fill-opacity": "0.85",
          stroke: "#071018",
          "stroke-width": 1.2,
        })
      );
      frag.appendChild(g);
    }
    for (const cr of liveInfo.crossings || []) {
      const cx = Number(cr.x ?? cr[0] ?? 0);
      const cy = Number(cr.y ?? cr[1] ?? 0);
      const g = svgEl("g", { class: "ov-live-topo" });
      g.appendChild(
        svgEl("path", {
          d: `M ${(cx - 5).toFixed(1)} ${(cy - 5).toFixed(1)} L ${(cx + 5).toFixed(1)} ${(cy + 5).toFixed(1)} M ${(cx + 5).toFixed(1)} ${(cy - 5).toFixed(1)} L ${(cx - 5).toFixed(1)} ${(cy + 5).toFixed(1)}`,
          stroke: "#f87171",
          "stroke-width": 2,
          "stroke-linecap": "round",
        })
      );
      frag.appendChild(g);
    }
    for (const ep of liveInfo.externalPorts || []) {
      const px = Number(ep.x ?? ep.px ?? 0);
      const py = Number(ep.y ?? ep.py ?? 0);
      const g = svgEl("g", { class: "ov-live-topo" });
      g.appendChild(
        svgEl("circle", {
          cx: px.toFixed(1),
          cy: py.toFixed(1),
          r: 8,
          fill: "none",
          stroke: EXT_PORT_COLOR,
          "stroke-width": 2,
          "stroke-dasharray": "4 2",
        })
      );
      frag.appendChild(g);
    }
  }

  for (const c of liveInfo.components || []) {
    if (hiddenClasses?.has(c.cls)) continue;
    const [x0, y0, bw, bh] = c.bbox;
    const color = classColor(c.cls);
    const g = svgEl("g", { class: "ov-item ov-live-item", "data-ukey": c.key });

    if (overlays.boxes) {
      g.appendChild(
        svgEl("rect", {
          class: "ov-box-halo",
          x: x0,
          y: y0,
          width: bw,
          height: bh,
          rx: 3,
        })
      );
      g.appendChild(
        svgEl("rect", {
          class: "ov-box ov-box-live",
          x: x0,
          y: y0,
          width: bw,
          height: bh,
          fill: color,
          "fill-opacity": "0.08",
          stroke: color,
          "stroke-dasharray": "6 3",
          rx: 3,
        })
      );
    }

    if (overlays.keypoints && c.pins.length) {
      for (const p of c.pins) {
        g.appendChild(
          svgEl("circle", {
            cx: p.x.toFixed(1),
            cy: p.y.toFixed(1),
            r: 3.5,
            fill: "#0a0e14",
            stroke: "#2dd4bf",
            "stroke-width": 1.8,
          })
        );
      }
    }

    if (overlays.tags) {
      const bits = [c.refdes, c.value || c.part_number].filter(Boolean);
      const tag = bits.length ? `ID:${bits.join(" ")} (${c.cls})` : `ID:${c.cls}`;
      g.appendChild(makeTag(x0, y0 + bh, tag, color, true));
    }

    g.addEventListener("mouseenter", () => onHover?.(c.key, c));
    g.addEventListener("mouseleave", () => onHover?.(null, null));
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick?.(c.key, c);
    });
    frag.appendChild(g);
  }

  svg.appendChild(frag);
}

export function appendLiveOcrSvg(svg, tokens, { overlays, onHover, onClick }) {
  if (!tokens?.length) return;
  const frag = document.createDocumentFragment();
  for (const t of tokens) {
    const [x0, y0, bw, bh] = t.bbox;
    const color = classColor(t.category);
    const g = svgEl("g", { class: "ov-item ov-live-item", "data-ukey": t.key });
    if (overlays.boxes) {
      g.appendChild(
        svgEl("rect", {
          class: "ov-box ov-box-live",
          x: x0,
          y: y0,
          width: bw,
          height: bh,
          fill: color,
          "fill-opacity": "0.10",
          stroke: color,
          "stroke-dasharray": "4 2",
          rx: 2,
        })
      );
    }
    if (overlays.tags) {
      g.appendChild(makeTag(x0, y0 + bh, t.text || t.category, color, true));
    }
    g.addEventListener("mouseenter", () => onHover?.(t.key, t));
    g.addEventListener("mouseleave", () => onHover?.(null, null));
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick?.(t.key, t);
    });
    frag.appendChild(g);
  }
  svg.appendChild(frag);
}

export function appendDiffSvg(svg, diff, { filter = "all", overlays, onHover, onClick }) {
  if (!diff?.items?.length) return;
  const frag = document.createDocumentFragment();
  for (const item of diff.items) {
    if (filter !== "all" && item.status !== filter) continue;
    const col = DIFF_COLORS[item.status] || "#94a3b8";
    const [x0, y0, bw, bh] = item.bbox;
    const g = svgEl("g", {
      class: `ov-item ov-diff-item ov-diff-${item.status}`,
      "data-ukey": item.key,
    });

    const isMatched = item.status === "matched";
    const dash = item.status === "extra" ? "6 3" : null;

    g.appendChild(
      svgEl("rect", {
        class: "ov-box-halo",
        x: x0,
        y: y0,
        width: bw,
        height: bh,
        rx: 3,
      })
    );
    const boxAttrs = {
      class: "ov-box",
      x: x0,
      y: y0,
      width: bw,
      height: bh,
      fill: col,
      "fill-opacity": isMatched ? "0.08" : "0.18",
      stroke: col,
      rx: 3,
    };
    if (dash) boxAttrs["stroke-dasharray"] = dash;
    g.appendChild(svgEl("rect", boxAttrs));

    // For class mismatch, also outline the Live bbox dashed so offset is visible
    if (item.status === "mismatched" && item.liveBbox) {
      const [lx, ly, lw, lh] = item.liveBbox;
      g.appendChild(
        svgEl("rect", {
          x: lx,
          y: ly,
          width: lw,
          height: lh,
          fill: "none",
          stroke: "#fde047",
          "stroke-width": 1.6,
          "stroke-dasharray": "4 3",
          rx: 2,
        })
      );
    }

    if (overlays.tags && (!isMatched || filter === "matched")) {
      const txt =
        item.status === "missed"
          ? `MISSED ${item.label}`
          : item.status === "mismatched"
            ? `${item.cls} → ${item.liveCls}`
            : item.status === "extra"
              ? `EXTRA ${item.label}`
              : `✓ ${item.label}`;
      g.appendChild(makeTag(x0, y0, txt, col, y0 < 24));
    }

    g.addEventListener("mouseenter", () => onHover?.(item.key, item));
    g.addEventListener("mouseleave", () => onHover?.(null, null));
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick?.(item.key, item);
    });
    frag.appendChild(g);
  }
  svg.appendChild(frag);
}
