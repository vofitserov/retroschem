/**
 * Authentic LTspice R0..M270 coordinate transforms and crisp vector renderers
 * for vintage discrete solid-state electronic symbols.
 *
 * Multi-pin IC & op-amp custom-pin renderers live in `./symbols_ic.js`.
 */

import {
  drawCompactDipIc,
  drawCustomRectIc,
  drawCustomTriangleOpamp,
  drawDynamicDipIc,
  drawStandardOpamp,
} from "./symbols_ic.js";

export const GRID_SIZE = 16;

export const ROTATION_RING = ["R0", "R90", "R180", "R270"];
export const MIRROR_MAP = {
  R0: "M0",
  R90: "M90",
  R180: "M180",
  R270: "M270",
  M0: "R0",
  M90: "R90",
  M180: "R180",
  M270: "R270",
};

export function snap(val, grid = GRID_SIZE) {
  return Math.round(val / grid) * grid;
}

export function transformPoint(dx, dy, rotation = "R0") {
  const r = (rotation || "R0").toUpperCase();
  switch (r) {
    case "R0": return [dx, dy];
    case "R90": return [-dy, dx];
    case "R180": return [-dx, -dy];
    case "R270": return [dy, -dx];
    case "M0": return [-dx, dy];
    case "M90": return [-dy, -dx];
    case "M180": return [dx, -dy];
    case "M270": return [dy, dx];
    default: return [dx, dy];
  }
}

function inverseTransformPoint(dx, dy, rotation = "R0") {
  const r = (rotation || "R0").toUpperCase();
  if (r === "R90") return [dy, -dx];
  if (r === "R270") return [-dy, dx];
  return transformPoint(dx, dy, r);
}

const TRANSISTOR_CIRCLE_DEFAULTS = {
  npn:  { cx: 48, cy: 48, r: 28, maxR: 54 },
  pnp:  { cx: 48, cy: 48, r: 28, maxR: 54 },
  njf:  { cx: 38, cy: 48, r: 26, maxR: 48 },
  pjf:  { cx: 38, cy: 48, r: 26, maxR: 48 },
  nmos: { cx: 38, cy: 48, r: 26, maxR: 48 },
  pmos: { cx: 38, cy: 48, r: 26, maxR: 48 },
  nmos_dg: { cx: 48, cy: 48, r: 32, maxR: 56 },
};

function getTransistorCircle(comp, imageTransform) {
  const def = TRANSISTOR_CIRCLE_DEFAULTS[comp?.type];
  if (!def) return null;
  const sb = comp?.source_bbox;
  const sc = imageTransform?.scale;
  if (!Array.isArray(sb) || sb.length !== 4 || !(sc > 0)) {
    return { cx: def.cx, cy: def.cy, r: def.r };
  }
  const [bx, by, bw, bh] = sb;
  if (!(bw > 0 && bh > 0) || Math.max(bw, bh) / Math.min(bw, bh) > 1.6) {
    return { cx: def.cx, cy: def.cy, r: def.r };
  }
  const r = Math.max(def.r, Math.min(def.maxR, 0.46 * Math.min(bw, bh) * sc));
  const ox = imageTransform.offset_x || 0;
  const oy = imageTransform.offset_y || 0;
  const [lcx, lcy] = inverseTransformPoint(
    (bx + 0.5 * bw) * sc + ox - comp.x,
    (by + 0.5 * bh) * sc + oy - comp.y,
    comp.rotation
  );
  if (Math.hypot(lcx - def.cx, lcy - def.cy) > 36) {
    return { cx: def.cx, cy: def.cy, r };
  }
  return {
    cx: Math.max(def.cx - 16, Math.min(def.cx + 8, lcx)),
    cy: Math.max(def.cy - 8, Math.min(def.cy + 8, lcy)),
    r,
  };
}

export function rotateNext(rot = "R0") {
  const r = (rot || "R0").toUpperCase();
  const isMir = r.startsWith("M");
  const deg = parseInt(r.slice(1), 10) || 0;
  const nextDeg = (deg + 90) % 360;
  return `${isMir ? "M" : "R"}${nextDeg}`;
}

export function mirrorToggle(rot = "R0") {
  return MIRROR_MAP[(rot || "R0").toUpperCase()] || "M0";
}

export const FALLBACK_SYMBOLS = {
  nmos_dg: {
    comp_type: "nmos_dg",
    ltspice_symbol: "nmos_dg",
    display_name: "Dual-Gate N-MOSFET",
    prefix: "Q",
    category: "Transistor",
    default_value: "3SK40",
    pins: [
      { name: "D", dx: 96, dy: 32, order: 1 },
      { name: "G2", dx: 0, dy: 32, order: 2 },
      { name: "G1", dx: 0, dy: 64, order: 3 },
      { name: "S", dx: 96, dy: 64, order: 4 },
    ],
    bbox: [0, 16, 96, 80],
  },
  varres: {
    comp_type: "varres",
    ltspice_symbol: "res",
    display_name: "Variable Resistor",
    prefix: "VR",
    category: "Passive",
    default_value: "10k",
    pins: [
      { name: "1", dx: 16, dy: 16, order: 1 },
      { name: "2", dx: 16, dy: 96, order: 2 },
      { name: "W", dx: 48, dy: 48, order: 3 },
    ],
    bbox: [0, 16, 48, 96],
  },
  varcap: {
    comp_type: "varcap",
    ltspice_symbol: "cap",
    display_name: "Variable Capacitor",
    prefix: "VC",
    category: "Passive",
    default_value: "50p",
    pins: [
      { name: "1", dx: 16, dy: 0, order: 1 },
      { name: "2", dx: 16, dy: 64, order: 2 },
    ],
    bbox: [0, 0, 32, 64],
  },
  ind_tapped: {
    comp_type: "ind_tapped",
    ltspice_symbol: "ind",
    display_name: "Tapped Inductor",
    prefix: "L",
    category: "Passive",
    default_value: "10m",
    pins: [
      { name: "1", dx: 16, dy: 16, order: 1 },
      { name: "2", dx: 16, dy: 96, order: 2 },
      { name: "TAP", dx: 48, dy: 48, order: 3 },
    ],
    bbox: [0, 16, 48, 96],
  },
  ext_port: {
    comp_type: "ext_port",
    ltspice_symbol: "FLAG",
    display_name: "External Port",
    prefix: "P",
    category: "Terminal",
    default_value: "",
    pins: [
      { name: "1", dx: 0, dy: 0, order: 1 },
    ],
    bbox: [-8, -8, 8, 8],
  },
  crystal: {
    comp_type: "crystal",
    ltspice_symbol: "xtal",
    display_name: "Crystal / Ceramic Filter",
    prefix: "X",
    category: "RF",
    default_value: "10.7MHz",
    pins: [
      { name: "1", dx: 16, dy: 0, order: 1 },
      { name: "2", dx: 16, dy: 64, order: 2 },
    ],
    bbox: [0, 0, 32, 64],
  },
};

function isThreePinCrystal(comp) {
  const ct = comp?.type;
  if (!(ct === "crystal")) return false;
  if (Number(comp?.params?.terminals) === 3) return true;
  if (Array.isArray(comp?.custom_pins) && comp.custom_pins.length === 3) return true;
  if (Number(comp?.annotations?.crystal_terminals) === 3) return true;
  return false;
}

const CRYSTAL_3PIN_DEFS = [
  { name: "1", dx: 16, dy: 0, order: 1, side: "T", connected: true },
  { name: "2", dx: 48, dy: 0, order: 2, side: "T", connected: true },
  { name: "GND", dx: 32, dy: 64, order: 3, side: "B", connected: true },
];

export function getWorldPins(comp, symbolLib) {
  if (Array.isArray(comp?.custom_pins) && comp.custom_pins.length > 0) {
    return comp.custom_pins.map((p, idx) => {
      const [tx, ty] = transformPoint(Number(p.dx) || 0, Number(p.dy) || 0, comp.rotation);
      return {
        name: String(p.name ?? idx + 1),
        order: Number(p.order ?? idx + 1),
        side: p.side || null,
        connected: p.connected !== false,
        x: comp.x + tx,
        y: comp.y + ty,
      };
    });
  }
  if (isThreePinCrystal(comp)) {
    return CRYSTAL_3PIN_DEFS.map((p) => {
      const [tx, ty] = transformPoint(p.dx, p.dy, comp.rotation);
      return {
        name: p.name,
        order: p.order,
        side: p.side,
        connected: true,
        x: comp.x + tx,
        y: comp.y + ty,
      };
    });
  }
  const sym = symbolLib?.[comp.type] || FALLBACK_SYMBOLS[comp.type];
  if (!sym) return [];
  return sym.pins.map((p) => {
    const [tx, ty] = transformPoint(p.dx, p.dy, comp.rotation);
    return { name: p.name, order: p.order, x: comp.x + tx, y: comp.y + ty };
  });
}

function getCustomBBoxLocal(comp) {
  const isInd = comp?.type === "ind" || comp?.type === "ind_tapped";
  let box = null;
  if (Array.isArray(comp?.custom_bbox) && comp.custom_bbox.length === 4) {
    box = [
      Number(comp.custom_bbox[0]),
      Number(comp.custom_bbox[1]),
      Number(comp.custom_bbox[2]),
      Number(comp.custom_bbox[3]),
    ];
    if (!isInd) return box;
  }
  if (Array.isArray(comp?.custom_pins) && comp.custom_pins.length > 0) {
    const dxs = comp.custom_pins.map((p) =>
      p?.dx != null && Number.isFinite(Number(p.dx)) ? Number(p.dx) : 0
    );
    const dys = comp.custom_pins.map((p) =>
      p?.dy != null && Number.isFinite(Number(p.dy)) ? Number(p.dy) : 0
    );
    let x0 = Math.min(...dxs);
    let x1 = Math.max(...dxs);
    let y0 = Math.min(...dys);
    let y1 = Math.max(...dys);
    if (isInd) {
      // Encompass canonical R0 winding body [0, 16, 32, 96] plus taps on either side (dx < 0 or dx > 32)
      x0 = Math.min(0, x0);
      x1 = Math.max(32, x1);
      y0 = Math.min(16, y0);
      y1 = Math.max(96, y1);
    } else {
      if (x1 - x0 < 32) { x0 -= 16; x1 += 16; }
      if (y1 - y0 < 32) { y0 -= 16; y1 += 16; }
    }
    if (box) {
      return [
        Math.min(box[0], x0),
        Math.min(box[1], y0),
        Math.max(box[2], x1),
        Math.max(box[3], y1),
      ];
    }
    return [x0, y0, x1, y1];
  }
  if (box) return box;
  if (isThreePinCrystal(comp)) {
    return [0, 0, 64, 64];
  }
  return null;
}

function getDynamicIcDims(comp) {
  const icPins = comp?.annotations?.ic_pins;
  if (comp?.type !== "ic" || !Array.isArray(icPins) || icPins.length <= 4) {
    return null;
  }
  const topPins = icPins.filter((q) => q.side === "T");
  const botPins = icPins.filter((q) => q.side === "B");
  const leftPins = icPins.filter((q) => q.side === "L");
  const rightPins = icPins.filter((q) => q.side === "R");
  const isHoriz = (topPins.length + botPins.length) >= (leftPins.length + rightPins.length);
  const maxPerSide = isHoriz
    ? Math.max(topPins.length, botPins.length, 4)
    : Math.max(leftPins.length, rightPins.length, 4);
  if (isHoriz) {
    const bodyW = Math.max(96, Math.min(260, maxPerSide * 26 + 18));
    const bodyH = 62;
    const cx = 8, cy = 48;
    return {
      isHoriz: true,
      x0: cx - bodyW / 2,
      y0: cy - bodyH / 2,
      x1: cx + bodyW / 2,
      y1: cy + bodyH / 2,
      topPins,
      botPins,
      leftPins,
      rightPins,
    };
  }
  const bodyW = 68;
  const bodyH = Math.max(92, Math.min(240, maxPerSide * 22 + 18));
  const cx = 8, cy = 48;
  return {
    isHoriz: false,
    x0: cx - bodyW / 2,
    y0: cy - bodyH / 2,
    x1: cx + bodyW / 2,
    y1: cy + bodyH / 2,
    topPins,
    botPins,
    leftPins,
    rightPins,
  };
}

export function getWorldBBox(comp, symbolLib, imageTransform = null) {
  const trCircle = imageTransform ? getTransistorCircle(comp, imageTransform) : null;
  const expandForTr = (box) =>
    trCircle
      ? [
          Math.min(box[0], trCircle.cx - trCircle.r),
          Math.min(box[1], trCircle.cy - trCircle.r),
          Math.max(box[2], trCircle.cx + trCircle.r),
          Math.max(box[3], trCircle.cy + trCircle.r),
        ]
      : box;
  const customBox = getCustomBBoxLocal(comp);
  if (customBox) {
    const [bx0, by0, bx1, by1] = expandForTr(customBox);
    const corners = [
      transformPoint(bx0, by0, comp.rotation),
      transformPoint(bx1, by0, comp.rotation),
      transformPoint(bx0, by1, comp.rotation),
      transformPoint(bx1, by1, comp.rotation),
    ];
    const xs = corners.map((c) => comp.x + c[0]);
    const ys = corners.map((c) => comp.y + c[1]);
    return {
      x0: Math.min(...xs),
      y0: Math.min(...ys),
      x1: Math.max(...xs),
      y1: Math.max(...ys),
    };
  }
  const sym = symbolLib?.[comp.type] || FALLBACK_SYMBOLS[comp.type];
  if (!sym) return { x0: comp.x - 16, y0: comp.y - 16, x1: comp.x + 16, y1: comp.y + 16 };
  const dynIc = getDynamicIcDims(comp);
  const [bx0, by0, bx1, by1] = expandForTr(
    dynIc ? [dynIc.x0 - 10, dynIc.y0 - 10, dynIc.x1 + 10, dynIc.y1 + 10] : sym.bbox
  );
  const corners = [
    transformPoint(bx0, by0, comp.rotation),
    transformPoint(bx1, by0, comp.rotation),
    transformPoint(bx0, by1, comp.rotation),
    transformPoint(bx1, by1, comp.rotation),
  ];
  const xs = corners.map((c) => comp.x + c[0]);
  const ys = corners.map((c) => comp.y + c[1]);
  return {
    x0: Math.min(...xs),
    y0: Math.min(...ys),
    x1: Math.max(...xs),
    y1: Math.max(...ys),
  };
}

// ---------------------------------------------------------------------------
// Per-Type Symbol Renderers
// ---------------------------------------------------------------------------

function buildCustomPinMap(comp) {
  return new Map(
    (Array.isArray(comp.custom_pins) ? comp.custom_pins : []).map((cp) => [
      String(cp.name || ""),
      [Number(cp.dx) || 0, Number(cp.dy) || 0],
    ])
  );
}

function drawResistor({ ctx, comp, line, poly, strokeColor }) {
  poly([
    [16, 16], [16, 28],
    [25, 33], [7, 41], [25, 49], [7, 57], [25, 65], [7, 73], [25, 81],
    [16, 85], [16, 96],
  ]);
  if (comp.type === "varres") {
    line(48, 48, 26, 48);
    ctx.fillStyle = strokeColor;
    poly([[24, 48], [33, 43], [33, 53]], true, true);
    ctx.save();
    ctx.lineWidth = 1.6;
    line(4, 75, 28, 35);
    ctx.fillStyle = strokeColor;
    poly([[29, 34], [22, 38], [27, 42]], true, true);
    ctx.restore();
  }
}

function drawCapacitor({ ctx, comp, p, line, poly, strokeColor, selected, lightMode }) {
  line(16, 0, 16, 27);
  line(16, 37, 16, 64);
  line(2, 27, 30, 27);
  if (comp.type === "polcap") {
    const pts = [];
    for (let k = 0; k <= 8; k++) {
      pts.push([2 + (28 * k) / 8, 41 - 4.5 * Math.sin((Math.PI * k) / 8)]);
    }
    poly(pts);
    const [px, py] = p(26, 15);
    ctx.save();
    ctx.strokeStyle = selected
      ? "#fde047"
      : lightMode
      ? "#c2410c"
      : "#fb923c";
    ctx.lineWidth = 2.0;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(px - 4.5, py);
    ctx.lineTo(px + 4.5, py);
    ctx.moveTo(px, py - 4.5);
    ctx.lineTo(px, py + 4.5);
    ctx.stroke();
    ctx.restore();
  } else {
    line(2, 37, 30, 37);
    if (comp.type === "varcap") {
      ctx.save();
      ctx.lineWidth = 1.7;
      line(3, 52, 29, 12);
      ctx.fillStyle = strokeColor;
      poly([[29, 12], [27.5, 20.5], [21.5, 16.5]], true, true);
      ctx.restore();
    }
  }
}

function drawCrystal({ comp, line, poly }) {
  if (isThreePinCrystal(comp)) {
    line(16, 0, 16, 18);
    line(4, 18, 26, 18);
    line(48, 0, 48, 18);
    line(38, 18, 60, 18);
    poly([[6, 24], [58, 24], [58, 40], [6, 40]], true, false);
    line(18, 46, 46, 46);
    line(32, 46, 32, 64);
  } else {
    line(16, 0, 16, 18);
    line(2, 18, 30, 18);
    poly([[6, 24], [26, 24], [26, 40], [6, 40]], true, false);
    line(2, 46, 30, 46);
    line(16, 46, 16, 64);
  }
}

function drawInductor({ ctx, comp, p, line, poly, strokeColor }) {
  line(16, 16, 16, 24);
  for (let k = 0; k < 4; k++) {
    const y0 = 24 + k * 16;
    const pts = [];
    for (let t = 0; t <= 8; t++) {
      pts.push([16 + 10 * Math.sin((Math.PI * t) / 8), y0 + (16 * t) / 8]);
    }
    poly(pts);
  }
  line(16, 88, 16, 96);

  const customTapPins = Array.isArray(comp.custom_pins)
    ? comp.custom_pins.filter((cp) => {
        const nm = String(cp?.name || "").toUpperCase();
        return nm.startsWith("TAP") || nm === "CT";
      })
    : [];
  const tapCoords = customTapPins.length > 0
    ? customTapPins.map((cp) => [
        cp?.dx != null && Number.isFinite(Number(cp.dx)) ? Number(cp.dx) : 48,
        cp?.dy != null && Number.isFinite(Number(cp.dy)) ? Number(cp.dy) : 48,
      ])
    : (comp.type === "ind_tapped" || comp.annotations?.is_tapped_coil ? [[48, 48]] : []);

  ctx.fillStyle = strokeColor;
  for (const [tdx, tdy] of tapCoords) {
    let bodyX = 16;
    if (tdx >= 16) {
      if (tdy >= 24 && tdy <= 88) {
        const phase = (((tdy - 24) % 16) + 16) % 16;
        bodyX = 16 + 10 * Math.sin((Math.PI * phase) / 16);
      } else {
        bodyX = 26;
      }
    }
    line(bodyX, tdy, tdx, tdy);
    const [dxDot, dyDot] = p(bodyX, tdy);
    ctx.beginPath();
    ctx.arc(dxDot, dyDot, 2.3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawTransformer({ ctx, p, line, poly }) {
  line(0, 16, 14, 16);
  line(0, 96, 14, 96);
  for (let k = 0; k < 4; k++) {
    const y0 = 16 + k * 20;
    const pts = [];
    for (let t = 0; t <= 8; t++) {
      pts.push([14 + 9 * Math.sin((Math.PI * t) / 8), y0 + (20 * t) / 8]);
    }
    poly(pts);
  }
  line(29, 20, 29, 92);
  line(35, 20, 35, 92);
  line(50, 16, 64, 16);
  line(50, 96, 64, 96);
  for (let k = 0; k < 4; k++) {
    const y0 = 16 + k * 20;
    const pts = [];
    for (let t = 0; t <= 8; t++) {
      pts.push([50 - 9 * Math.sin((Math.PI * t) / 8), y0 + (20 * t) / 8]);
    }
    poly(pts);
  }
  const [d1x, d1y] = p(8, 26);
  const [d2x, d2y] = p(56, 26);
  ctx.beginPath(); ctx.arc(d1x, d1y, 2.5, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(d2x, d2y, 2.5, 0, Math.PI * 2); ctx.fill();
}

function drawDiode({ ctx, comp, line, poly, bodyFill }) {
  line(16, 0, 16, 20);
  line(16, 44, 16, 64);
  ctx.fillStyle = bodyFill;
  if (comp.type === "diode") {
    poly([[5, 20], [27, 20], [16, 44]], true, true);
    line(5, 44, 27, 44);
  } else {
    poly([[5, 44], [27, 44], [16, 20]], true, true);
    line(5, 20, 27, 20);
    line(5, 20, 1, 14);
    line(27, 20, 31, 26);
  }
}

function drawArrowHead(poly, x0, y0, x1, y1, tipT, len, halfW) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  const tx = x0 + dx * tipT;
  const ty = y0 + dy * tipT;
  const bx = tx - ux * len;
  const by = ty - uy * len;
  poly(
    [
      [tx, ty],
      [bx - uy * halfW, by + ux * halfW],
      [bx + uy * halfW, by - ux * halfW],
    ],
    true,
    true
  );
}

function drawBjt({ ctx, comp, line, poly, circle, strokeColor, imageTransform }) {
  const ct = comp.type;
  const { cx, cy, r } = getTransistorCircle(comp, imageTransform);
  circle(cx, cy, r);
  const barX = Math.max(10, cx - 0.43 * r);
  const barHalf = 0.71 * r;
  line(0, 48, barX, 48);
  ctx.save();
  ctx.lineWidth = Math.max(3.2, Math.min(4.6, r * 0.11));
  line(barX, cy - barHalf, barX, cy + barHalf);
  ctx.restore();
  const cpMap = buildCustomPinMap(comp);
  const topPt = cpMap.get(ct === "npn" ? "C" : "E") || [64, 0];
  const botPt = cpMap.get(ct === "npn" ? "E" : "C") || [64, 96];
  const legOff = 0.36 * r;
  const dxCe = Math.abs(64 - cx);
  const dyRim = Math.sqrt(Math.max(0, r * r - dxCe * dxCe));
  const kneeOff = Math.min(44, Math.max(30, 0.88 * dyRim));
  const topKneeY = Math.max(4, cy - kneeOff);
  const botKneeY = Math.min(92, cy + kneeOff);
  const topLegY0 = cy - legOff;
  const botLegY0 = cy + legOff;
  line(barX, topLegY0, 64, topKneeY);
  if (topPt[0] > 64) {
    line(64, topKneeY, 64, topPt[1]);
    line(64, topPt[1], topPt[0], topPt[1]);
  } else {
    line(64, topKneeY, 64, 0);
  }
  line(barX, botLegY0, 64, botKneeY);
  if (botPt[0] > 64) {
    line(64, botKneeY, 64, botPt[1]);
    line(64, botPt[1], botPt[0], botPt[1]);
  } else {
    line(64, botKneeY, 64, 96);
  }
  ctx.fillStyle = strokeColor;
  const aLen = Math.max(9.5, Math.min(15, 0.34 * r));
  const aHalf = Math.max(4.5, Math.min(7.2, 0.16 * r));
  if (ct === "npn") {
    drawArrowHead(poly, barX, botLegY0, 64, botKneeY, 0.80, aLen, aHalf);
  } else {
    drawArrowHead(poly, 64, topKneeY, barX, topLegY0, 0.78, aLen, aHalf);
  }
}

function drawJfet({ ctx, comp, line, poly, circle, strokeColor, imageTransform }) {
  const ct = comp.type;
  const { cx, cy, r } = getTransistorCircle(comp, imageTransform);
  circle(cx, cy, r);
  const barX = Math.max(10, cx - 0.31 * r);
  const barHalf = Math.min(40, Math.max(24, 0.88 * r));
  const topY = Math.max(8, Math.min(32, cy - 0.62 * r));
  const botY = Math.min(88, Math.max(64, cy + 0.62 * r));
  ctx.save();
  ctx.lineWidth = Math.max(3.0, Math.min(4.4, r * 0.11));
  line(barX, cy - barHalf, barX, cy + barHalf);
  ctx.restore();
  const cpMap = buildCustomPinMap(comp);
  const topPt = cpMap.get(ct === "njf" ? "D" : "S") || [48, 0];
  const botPt = cpMap.get(ct === "njf" ? "S" : "D") || [48, 96];
  line(barX, topY, 48, topY);
  if (topPt[0] > 48) {
    line(48, topY, 48, topPt[1]);
    line(48, topPt[1], topPt[0], topPt[1]);
  } else {
    line(48, topY, 48, 0);
  }
  line(barX, botY, 48, botY);
  if (botPt[0] > 48) {
    line(48, botY, 48, botPt[1]);
    line(48, botPt[1], botPt[0], botPt[1]);
  } else {
    line(48, botY, 48, 96);
  }
  line(0, 64, barX, 64);
  ctx.fillStyle = strokeColor;
  const aLen = Math.max(9, Math.min(13, 0.34 * r));
  const aHalf = Math.max(5, Math.min(7, 0.19 * r));
  if (ct === "njf") {
    drawArrowHead(poly, barX - aLen - 1, 64, barX - 1, 64, 1.0, aLen, aHalf);
  } else {
    drawArrowHead(poly, barX - 1, 64, Math.max(2, barX - aLen - 1), 64, 1.0, aLen, aHalf);
  }
}

function drawMosfet({ comp, line, circle, imageTransform }) {
  const { cx, cy, r } = getTransistorCircle(comp, imageTransform);
  circle(cx, cy, r);
  const gateX = Math.max(10, cx - 0.54 * r);
  const chX = Math.min(40, gateX + Math.max(7, Math.round(0.24 * r)));
  const topY = Math.max(12, Math.min(24, cy - 0.72 * r));
  const botY = 80;
  const span = botY - topY;
  const seg = span * 0.28;
  const midY = (topY + botY) / 2;
  line(0, 80, gateX, 80);
  line(gateX, topY + 4, gateX, 80);
  line(chX, topY, chX, topY + seg);
  line(chX, midY - seg * 0.5, chX, midY + seg * 0.5);
  line(chX, botY - seg, chX, botY);
  const dY = topY + seg * 0.5;
  const sY = botY - seg * 0.5;
  line(chX, dY, 48, dY);
  line(48, dY, 48, 0);
  line(chX, sY, 48, sY);
  line(48, sY, 48, 96);
  line(chX, midY, 48, midY);
  line(48, midY, 48, sY);
}

function drawDualGateMosfet({ ctx, comp, p, line, poly, circle, strokeColor, imageTransform }) {
  const { cx, cy, r } = getTransistorCircle(comp, imageTransform);
  circle(cx, cy, r);
  const gateX = Math.max(12, cx - 0.30 * r);
  const chX = Math.min(82, gateX + Math.max(8, Math.round(0.26 * r)));
  const barHalf = Math.min(40, Math.max(20, 0.72 * r));
  const gGap = Math.max(4, Math.round(0.14 * r));
  const g2Y = 32;
  const g1Y = 64;
  const dY = 32;
  const sY = 64;

  // Two insulated gate leads and separated vertical gate bars (G2 upper, G1 lower)
  line(0, g2Y, gateX, g2Y);
  line(gateX, Math.min(g2Y - 6, cy - barHalf), gateX, Math.max(g2Y + 3, cy - gGap));
  line(0, g1Y, gateX, g1Y);
  line(gateX, Math.min(g1Y - 3, cy + gGap), gateX, Math.max(g1Y + 6, cy + barHalf));

  // Continuous depletion-mode vertical channel bar
  ctx.save();
  ctx.lineWidth = Math.max(2.6, Math.min(4.0, r * 0.10));
  line(chX, Math.min(dY - 6, cy - barHalf), chX, Math.max(sY + 6, cy + barHalf));
  ctx.restore();

  // Drain (top-right) and Source (bottom-right) leads
  line(chX, dY, 96, dY);
  line(chX, sY, 96, sY);

  // Inward-pointing N-channel substrate arrow tied to Source
  const subX = Math.min(88, chX + Math.max(14, Math.round(0.46 * r)));
  line(chX, cy, subX, cy);
  line(subX, cy, subX, sY);
  ctx.fillStyle = strokeColor;
  const aLen = Math.max(8, Math.min(12, 0.30 * r));
  const aHalf = Math.max(4, Math.min(6, 0.16 * r));
  drawArrowHead(poly, subX, cy, chX + 1, cy, 1.0, aLen, aHalf);
  const [jx, jy] = p(subX, sY);
  ctx.beginPath();
  ctx.arc(jx, jy, 2.4, 0, Math.PI * 2);
  ctx.fill();
}

function drawOpamp(g) {
  if (g.hasCustomPins) return drawCustomTriangleOpamp(g);
  drawStandardOpamp(g);
  return false;
}

function drawIc(g) {
  if (g.hasCustomPins) return drawCustomRectIc(g);
  if (g.dynIc) {
    drawDynamicDipIc(g);
    return false;
  }
  drawCompactDipIc(g);
  return false;
}

function drawAntenna({ ctx, line, poly, bodyFill }) {
  ctx.fillStyle = bodyFill;
  poly([[-18, 6], [18, 6], [0, 30]], true, true);
  line(0, 64, 0, 6);
}

function drawExtPort({ ctx, p, selected, lightMode }) {
  const [wx, wy] = p(0, 0);
  ctx.fillStyle = lightMode ? "#ffffff" : "#0b1118";
  ctx.strokeStyle = selected ? "#f59e0b" : (lightMode ? "#b45309" : "#f5a623");
  ctx.lineWidth = selected ? 2.4 : 2.0;
  ctx.beginPath();
  ctx.arc(wx, wy, 6.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawSource({ ctx, comp, p, line, poly, bodyFill }) {
  const isVolt = comp.type === "voltage";
  const cy = isVolt ? 56 : 40;
  const pTop = isVolt ? 16 : 0;
  const pBot = isVolt ? 96 : 80;
  ctx.fillStyle = bodyFill;
  const [wx, wy] = p(0, cy);
  ctx.beginPath();
  ctx.arc(wx, wy, 23, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  line(0, pTop, 0, cy - 23);
  line(0, cy + 23, 0, pBot);
  if (isVolt) {
    ctx.lineWidth = 1.6;
    line(-5, cy - 11, 5, cy - 11);
    line(0, cy - 16, 0, cy - 6);
    line(-5, cy + 11, 5, cy + 11);
  } else {
    line(0, cy - 13, 0, cy + 13);
    poly([[0, cy + 14], [-5, cy + 5], [5, cy + 5]], true, true);
  }
}

export const SYMBOL_RENDERERS = Object.freeze({
  res: drawResistor,
  varres: drawResistor,
  cap: drawCapacitor,
  polcap: drawCapacitor,
  varcap: drawCapacitor,
  crystal: drawCrystal,
  ind: drawInductor,
  ind_tapped: drawInductor,
  transformer: drawTransformer,
  diode: drawDiode,
  zener: drawDiode,
  npn: drawBjt,
  pnp: drawBjt,
  njf: drawJfet,
  pjf: drawJfet,
  nmos: drawMosfet,
  pmos: drawMosfet,
  nmos_dg: drawDualGateMosfet,
  opamp: drawOpamp,
  opamp2: drawOpamp,
  ic: drawIc,
  antenna: drawAntenna,
  ext_port: drawExtPort,
  voltage: drawSource,
  current: drawSource,
});

// ---------------------------------------------------------------------------
// Component Halo, Pin Dots & Label Helpers
// ---------------------------------------------------------------------------

function drawSelectionHalo(ctx, bb, { selected, hovered, lowConf }) {
  if (selected || hovered) {
    ctx.save();
    ctx.fillStyle = selected ? "rgba(245, 166, 35, 0.14)" : "rgba(45, 212, 191, 0.08)";
    ctx.strokeStyle = selected ? "#f5a623" : "rgba(45, 212, 191, 0.65)";
    ctx.lineWidth = selected ? 1.5 : 1;
    ctx.setLineDash(selected ? [] : [4, 3]);
    ctx.beginPath();
    ctx.roundRect(bb.x0 - 8, bb.y0 - 8, bb.x1 - bb.x0 + 16, bb.y1 - bb.y0 + 16, 6);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  } else if (lowConf) {
    ctx.save();
    ctx.strokeStyle = "rgba(245, 166, 35, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(bb.x0 - 6, bb.y0 - 6, bb.x1 - bb.x0 + 12, bb.y1 - bb.y0 + 12);
    ctx.restore();
  }
}

function drawComponentPins(ctx, comp, symbolLib, { lightMode, connectedPinSet, hasDynIc }) {
  const wpins = hasDynIc ? [] : getWorldPins(comp, symbolLib);
  for (const pin of wpins) {
    const key = `${pin.x},${pin.y}`;
    const isConn = connectedPinSet ? connectedPinSet.has(key) : true;
    // Intentional NC pin (`connected === false` in custom_pins) already renders a subtle dim '×'
    if (pin.connected === false && !isConn) continue;
    ctx.save();
    if (!isConn) {
      ctx.strokeStyle = "#f87171";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(pin.x - 3.5, pin.y - 3.5, 7, 7);
    } else {
      ctx.fillStyle = lightMode ? "#0f766e" : "#2dd4bf";
      ctx.beginPath();
      ctx.arc(pin.x, pin.y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }
}

function drawComponentLabels(ctx, comp, bb, lightMode) {
  ctx.save();
  const refColor = lightMode ? "#111827" : "#eef4fb";
  const partColor = lightMode ? "#0f766e" : "#5eead4";
  const valColor = lightMode ? "#4b5563" : "#8da4be";
  const tagColor = lightMode ? "#b45309" : "#f5a623";

  const ct = comp.type;
  const isHoriz = comp.rotation === "R90" || comp.rotation === "R270" || comp.rotation === "M90" || comp.rotation === "M270";
  const cx = (bb.x0 + bb.x1) / 2;
  const cy = (bb.y0 + bb.y1) / 2;

  const trunc = (s, max = 22) => (s.length > max ? s.slice(0, max - 2) + "…" : s);
  const partNum = (comp.part_number || "").trim();
  const rawVal = (comp.value || "").trim();
  const modelStr = (comp.model || "").trim();
  const semiTypes = ["ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "diode", "zener"];

  const labelLines = [];
  const refClean = (comp.refdes || "").trim();
  if (refClean && refClean !== "?") {
    labelLines.push({
      text: refClean,
      color: refColor,
      font: '700 16px "SFMono-Regular", Menlo, Consolas, monospace',
    });
  }

  if (partNum) {
    labelLines.push({
      text: trunc(partNum),
      color: partColor,
      font: '700 15px "SFMono-Regular", Menlo, Consolas, monospace',
    });
    if (rawVal && rawVal.toLowerCase() !== partNum.toLowerCase()) {
      labelLines.push({
        text: trunc(rawVal),
        color: valColor,
        font: '600 14.5px "SFMono-Regular", Menlo, Consolas, monospace',
      });
    }
  } else {
    const valStr = modelStr && semiTypes.includes(ct) ? modelStr : rawVal;
    if (valStr) {
      labelLines.push({
        text: trunc(valStr),
        color: valColor,
        font: '600 15.5px "SFMono-Regular", Menlo, Consolas, monospace',
      });
    }
  }

  if (ct === "transformer" && comp.annotations && Number(comp.annotations.winding_count) > 2) {
    labelLines.push({
      text: `${comp.annotations.winding_count}-coil`,
      color: tagColor,
      font: '600 13px "SFMono-Regular", Menlo, Consolas, monospace',
    });
  }

  const lineStep = 18;
  const labelSide = String(comp.annotations?.label_side || "").toLowerCase();
  if (isHoriz) {
    ctx.textAlign = "center";
    const n = labelLines.length;
    if (labelSide === "bottom") {
      labelLines.forEach((ln, idx) => {
        ctx.font = ln.font;
        ctx.fillStyle = ln.color;
        ctx.fillText(ln.text, cx, bb.y1 + 12 + idx * lineStep);
      });
    } else {
      labelLines.forEach((ln, idx) => {
        ctx.font = ln.font;
        ctx.fillStyle = ln.color;
        ctx.fillText(ln.text, cx, bb.y0 - 5 - (n - 1 - idx) * lineStep);
      });
    }
  } else {
    const n = labelLines.length;
    const startY = cy - ((n - 1) * lineStep) / 2 + 5;
    if (labelSide === "left") {
      ctx.textAlign = "right";
      labelLines.forEach((ln, idx) => {
        ctx.font = ln.font;
        ctx.fillStyle = ln.color;
        ctx.fillText(ln.text, bb.x0 - 9, startY + idx * lineStep);
      });
    } else {
      ctx.textAlign = "left";
      labelLines.forEach((ln, idx) => {
        ctx.font = ln.font;
        ctx.fillStyle = ln.color;
        ctx.fillText(ln.text, bb.x1 + 9, startY + idx * lineStep);
      });
    }
  }
  ctx.restore();
}

/**
 * Draw a component using exact local LTspice R0 geometry mapped through transformPoint
 * so rotated/mirrored symbols stay razor-sharp and never distort text.
 */
export function drawComponent(ctx, comp, symbolLib, opts = {}) {
  const {
    selected = false,
    hovered = false,
    lightMode = false,
    lowConf = false,
    connectedPinSet = null,
    netLabelPinSet = null,
    imageTransform = null,
  } = opts;

  const p = (dx, dy) => {
    const [tx, ty] = transformPoint(dx, dy, comp.rotation);
    return [comp.x + tx, comp.y + ty];
  };

  const line = (x1, y1, x2, y2) => {
    const [ax, ay] = p(x1, y1);
    const [bx, by] = p(x2, y2);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  };

  const poly = (pts, close = false, fill = false) => {
    if (!pts.length) return;
    ctx.beginPath();
    const [sx, sy] = p(pts[0][0], pts[0][1]);
    ctx.moveTo(sx, sy);
    for (let i = 1; i < pts.length; i++) {
      const [px, py] = p(pts[i][0], pts[i][1]);
      ctx.lineTo(px, py);
    }
    if (close) ctx.closePath();
    if (fill) ctx.fill();
    ctx.stroke();
  };

  const circle = (cx, cy, r) => {
    const [wx, wy] = p(cx, cy);
    ctx.beginPath();
    ctx.arc(wx, wy, r, 0, Math.PI * 2);
    ctx.stroke();
  };

  const bb = getWorldBBox(comp, symbolLib, imageTransform);
  drawSelectionHalo(ctx, bb, { selected, hovered, lowConf });

  const strokeColor = selected
    ? "#fbbf24"
    : lightMode
    ? "#143d73"
    : "#f2c166";
  const bodyFill = lightMode ? "rgba(20, 61, 115, 0.06)" : "rgba(242, 193, 102, 0.06)";

  ctx.save();
  ctx.strokeStyle = strokeColor;
  ctx.fillStyle = strokeColor;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const hasCustomPins = Array.isArray(comp.custom_pins) && comp.custom_pins.length > 0;
  const hasCustomOpAmp = (comp.type === "opamp" || comp.type === "opamp2") && hasCustomPins;
  const hasCustomIc = comp.type === "ic" && hasCustomPins;
  const dynIc = !hasCustomIc && !hasCustomOpAmp ? getDynamicIcDims(comp) : null;
  const customBBox = hasCustomOpAmp || hasCustomIc ? getCustomBBoxLocal(comp) : null;

  const renderer = SYMBOL_RENDERERS[comp.type];
  const renderedCenteredIcLabel = renderer
    ? Boolean(
        renderer({
          ctx,
          comp,
          p,
          line,
          poly,
          circle,
          strokeColor,
          bodyFill,
          lightMode,
          selected,
          hasCustomPins,
          customBBox,
          dynIc,
          imageTransform,
        })
      )
    : false;
  ctx.restore();

  drawComponentPins(ctx, comp, symbolLib, {
    lightMode,
    connectedPinSet,
    hasDynIc: Boolean(dynIc),
  });

  const hasCoincidentNetLabel =
    comp.type === "ext_port" &&
    Boolean(netLabelPinSet && netLabelPinSet.has(`${Math.round(comp.x)},${Math.round(comp.y)}`));
  if (!renderedCenteredIcLabel && !hasCoincidentNetLabel) {
    drawComponentLabels(ctx, comp, bb, lightMode);
  }
}

export function drawNetLabel(ctx, lbl, { selected = false, lightMode = false } = {}) {
  const isGnd = ["0", "GND", "AGND", "EARTH"].includes((lbl.name || "").trim().toUpperCase());
  ctx.save();
  const color = selected ? "#fbbf24" : isGnd ? (lightMode ? "#047857" : "#34d399") : (lightMode ? "#1d4ed8" : "#60a5fa");
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";

  if (isGnd) {
    const { x, y } = lbl;
    ctx.beginPath();
    ctx.moveTo(x, y); ctx.lineTo(x, y + 12);
    ctx.moveTo(x - 12, y + 12); ctx.lineTo(x + 12, y + 12);
    ctx.moveTo(x - 8, y + 17); ctx.lineTo(x + 8, y + 17);
    ctx.moveTo(x - 4, y + 22); ctx.lineTo(x + 4, y + 22);
    ctx.stroke();
  } else {
    ctx.font = '700 14px "SFMono-Regular", Menlo, Consolas, monospace';
    const tw = ctx.measureText(lbl.name).width;
    ctx.beginPath();
    ctx.arc(lbl.x, lbl.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = lightMode ? "rgba(255,255,255,0.9)" : "rgba(15, 23, 35, 0.9)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(lbl.x - tw / 2 - 7, lbl.y - 26, tw + 14, 20, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.fillText(lbl.name, lbl.x, lbl.y - 11);
  }
  ctx.restore();
}

function getInductorWindingBodyWorld(comp) {
  // Canonical R0 coil body (excluding end lead stubs & taps): spine x=16, bulge x=26, y=24..88
  const corners = [
    transformPoint(16, 24, comp.rotation),
    transformPoint(26, 24, comp.rotation),
    transformPoint(16, 88, comp.rotation),
    transformPoint(26, 88, comp.rotation),
  ];
  const xs = corners.map((c) => comp.x + c[0]);
  const ys = corners.map((c) => comp.y + c[1]);
  return {
    x0: Math.min(...xs),
    y0: Math.min(...ys),
    x1: Math.max(...xs),
    y1: Math.max(...ys),
  };
}

/**
 * Draw magnetic core bars between coupled `ind` / `ind_tapped` windings that share
 * `comp.annotations.magnetic_group_id`:
 *   - "iron" (default): twin parallel solid lines (gap ~6 units)
 *   - "ferrite": dashed parallel line(s)
 *   - "tuning_slug": dashed core bar + classic vintage diagonal tuning arrow across core
 *   - "air": no bar drawn
 */
export function drawMagneticCores(ctx, schematic, opts = {}) {
  const comps = schematic?.components;
  if (!Array.isArray(comps) || comps.length < 2) return;

  const { lightMode = false } = opts;
  const groups = new Map();
  for (const comp of comps) {
    if (comp?.type !== "ind" && comp?.type !== "ind_tapped") continue;
    const rawGid = comp?.annotations?.magnetic_group_id;
    const gid = rawGid != null ? String(rawGid).trim() : "";
    if (!gid) continue;
    if (!groups.has(gid)) groups.set(gid, []);
    groups.get(gid).push(comp);
  }
  if (groups.size === 0) return;

  const strokeColor = lightMode ? "#143d73" : "#f2c166";
  const validCoreTypes = new Set(["iron", "ferrite", "tuning_slug", "air"]);

  ctx.save();
  ctx.strokeStyle = strokeColor;
  ctx.fillStyle = strokeColor;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const members of groups.values()) {
    if (members.length < 2) continue;

    let coreType = "iron";
    for (const c of members) {
      const ct = String(c?.annotations?.core_type || "").trim().toLowerCase();
      if (validCoreTypes.has(ct)) {
        coreType = ct;
        break;
      }
    }
    if (coreType === "air") continue;

    let axis = "";
    for (const c of members) {
      const ax = String(c?.annotations?.magnetic_axis || "").trim().toUpperCase();
      if (ax === "V" || ax === "H") {
        axis = ax;
        break;
      }
    }
    if (!axis) {
      let horizCount = 0;
      for (const c of members) {
        const rot = String(c?.rotation || "R0").toUpperCase();
        if (rot === "R90" || rot === "R270" || rot === "M90" || rot === "M270") {
          horizCount += 1;
        }
      }
      axis = horizCount * 2 > members.length ? "H" : "V";
    }

    const items = members.map((comp) => {
      const b = getInductorWindingBodyWorld(comp);
      if (axis === "V") {
        return {
          perp0: b.x0,
          perp1: b.x1,
          perpMid: (b.x0 + b.x1) / 2,
          ax0: b.y0,
          ax1: b.y1,
        };
      }
      return {
        perp0: b.y0,
        perp1: b.y1,
        perpMid: (b.y0 + b.y1) / 2,
        ax0: b.x0,
        ax1: b.x1,
      };
    });
    items.sort((a, b) => a.perpMid - b.perpMid);

    // Group coaxial stacked windings (within 12 units along perpendicular axis) into columns
    const columns = [];
    for (const it of items) {
      const last = columns[columns.length - 1];
      if (last && Math.abs(it.perpMid - last.perpMid) <= 12) {
        last.perp0 = Math.min(last.perp0, it.perp0);
        last.perp1 = Math.max(last.perp1, it.perp1);
        last.perpMid = (last.perp0 + last.perp1) / 2;
        last.ax0 = Math.min(last.ax0, it.ax0);
        last.ax1 = Math.max(last.ax1, it.ax1);
      } else {
        columns.push({ ...it });
      }
    }

    const strokeAxialLine = (perpPos, a0, a1) => {
      ctx.beginPath();
      if (axis === "V") {
        ctx.moveTo(perpPos, a0);
        ctx.lineTo(perpPos, a1);
      } else {
        ctx.moveTo(a0, perpPos);
        ctx.lineTo(a1, perpPos);
      }
      ctx.stroke();
    };

    for (let i = 0; i < columns.length - 1; i++) {
      const colA = columns[i];
      const colB = columns[i + 1];
      const ov0 = Math.max(colA.ax0, colB.ax0);
      const ov1 = Math.min(colA.ax1, colB.ax1);
      if (ov1 - ov0 < 8) continue;

      const gapWidth = colB.perp0 - colA.perp1;
      const midPerp = (colA.perp1 + colB.perp0) / 2;
      const sep = Math.min(6, Math.max(3, Math.abs(gapWidth) * 0.35));

      if (coreType === "iron") {
        ctx.setLineDash([]);
        ctx.lineWidth = 2.0;
        strokeAxialLine(midPerp - sep / 2, ov0, ov1);
        strokeAxialLine(midPerp + sep / 2, ov0, ov1);
      } else if (coreType === "ferrite") {
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 2.0;
        if (Math.abs(gapWidth) >= 12) {
          strokeAxialLine(midPerp - sep / 2, ov0, ov1);
          strokeAxialLine(midPerp + sep / 2, ov0, ov1);
        } else {
          strokeAxialLine(midPerp, ov0, ov1);
        }
      } else if (coreType === "tuning_slug") {
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 2.0;
        if (Math.abs(gapWidth) >= 12) {
          strokeAxialLine(midPerp - sep / 2, ov0, ov1);
          strokeAxialLine(midPerp + sep / 2, ov0, ov1);
        } else {
          strokeAxialLine(midPerp, ov0, ov1);
        }

        // Classic vintage solid diagonal tuning arrow crossing through the core center
        const mx = axis === "V" ? midPerp : (ov0 + ov1) / 2;
        const my = axis === "V" ? (ov0 + ov1) / 2 : midPerp;
        const ar = Math.min(18, Math.max(10, (ov1 - ov0) * 0.28));
        const xStart = mx - ar;
        const yStart = my + ar;
        const xTip = mx + ar;
        const yTip = my - ar;

        ctx.setLineDash([]);
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        ctx.moveTo(xStart, yStart);
        ctx.lineTo(xTip, yTip);
        ctx.stroke();

        const invSqrt2 = Math.SQRT1_2;
        const headLen = 7.5;
        const headHalfW = 3.8;
        const bx = xTip - headLen * invSqrt2;
        const by = yTip + headLen * invSqrt2;
        ctx.beginPath();
        ctx.moveTo(xTip, yTip);
        ctx.lineTo(bx + headHalfW * invSqrt2, by + headHalfW * invSqrt2);
        ctx.lineTo(bx - headHalfW * invSqrt2, by - headHalfW * invSqrt2);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  ctx.restore();
}
