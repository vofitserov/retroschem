/**
 * Authentic LTspice R0..M270 coordinate transforms and crisp vector renderers
 * for vintage discrete solid-state electronic symbols.
 */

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
  if (comp?.type !== "crystal") return false;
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

export function getWorldBBox(comp, symbolLib) {
  const customBox = getCustomBBoxLocal(comp);
  if (customBox) {
    const [bx0, by0, bx1, by1] = customBox;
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
  const [bx0, by0, bx1, by1] = dynIc
    ? [dynIc.x0 - 10, dynIc.y0 - 10, dynIc.x1 + 10, dynIc.y1 + 10]
    : sym.bbox;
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

  // Selection / confidence halo
  const bb = getWorldBBox(comp, symbolLib);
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

  const ct = comp.type;
  const hasCustomPins =
    Array.isArray(comp.custom_pins) && comp.custom_pins.length > 0;
  const hasCustomOpAmp =
    (ct === "opamp" || ct === "opamp2") && hasCustomPins;
  const hasCustomIc =
    ct === "ic" && hasCustomPins;
  let renderedCenteredIcLabel = false;

  if (hasCustomOpAmp) {
    // First-class grid-aligned multi-pin TRIANGULAR op-amp / hybrid amp IC (e.g. 7-pin TA7136P,
    // 8-pin RC4558P-L, 9/15-pin Yamaha IG02980/IG02950, Toshiba STK-463) using exact `custom_bbox` & `custom_pins`!
    const [x0, y0, x1, y1] = getCustomBBoxLocal(comp);
    const bodyW = Math.max(48, x1 - x0);
    const bodyH = Math.max(48, y1 - y0);

    // Resolve triangle apex direction ('R', 'L', 'U', 'D') from annotations or pin layout
    const sideCounts = { T: 0, B: 0, L: 0, R: 0 };
    const pinsBySide = { T: [], B: [], L: [], R: [] };
    for (const cp of comp.custom_pins) {
      const dx = Number(cp.dx) || 0;
      const dy = Number(cp.dy) || 0;
      let side = (cp.side || "").toUpperCase();
      if (!["T", "B", "L", "R"].includes(side)) {
        const dT = Math.abs(dy - y0);
        const dB = Math.abs(dy - y1);
        const dL = Math.abs(dx - x0);
        const dR = Math.abs(dx - x1);
        const m = Math.min(dT, dB, dL, dR);
        side = m === dT ? "T" : m === dB ? "B" : m === dL ? "L" : "R";
      }
      sideCounts[side] += 1;
      pinsBySide[side].push({ cp, dx, dy, side });
    }

    let apexDir = String(comp.annotations?.apex_dir || "").toUpperCase();
    if (!["R", "L", "U", "D"].includes(apexDir)) {
      if (sideCounts.R === 1 && sideCounts.L >= 1) apexDir = "R";
      else if (sideCounts.L === 1 && sideCounts.R >= 1) apexDir = "L";
      else if (sideCounts.B === 1 && sideCounts.T >= 1) apexDir = "D";
      else if (sideCounts.T === 1 && sideCounts.B >= 1) apexDir = "U";
      else apexDir = "R";
    }

    // Build exact triangle vertices so the output apex lands right on the apex pin!
    let vBaseA, vBaseB, vApex, baseSide, apexSide;
    if (apexDir === "R") {
      baseSide = "L"; apexSide = "R";
      const apexY = pinsBySide.R.length === 1 ? pinsBySide.R[0].dy : (y0 + y1) / 2;
      vBaseA = [x0, y0]; vBaseB = [x0, y1]; vApex = [x1, apexY];
    } else if (apexDir === "L") {
      baseSide = "R"; apexSide = "L";
      const apexY = pinsBySide.L.length === 1 ? pinsBySide.L[0].dy : (y0 + y1) / 2;
      vBaseA = [x1, y0]; vBaseB = [x1, y1]; vApex = [x0, apexY];
    } else if (apexDir === "D") {
      baseSide = "T"; apexSide = "B";
      const apexX = pinsBySide.B.length === 1 ? pinsBySide.B[0].dx : (x0 + x1) / 2;
      vBaseA = [x0, y0]; vBaseB = [x1, y0]; vApex = [apexX, y1];
    } else {
      baseSide = "B"; apexSide = "T";
      const apexX = pinsBySide.T.length === 1 ? pinsBySide.T[0].dx : (x0 + x1) / 2;
      vBaseA = [x0, y1]; vBaseB = [x1, y1]; vApex = [apexX, y0];
    }

    ctx.fillStyle = bodyFill;
    poly([vBaseA, vBaseB, vApex], true, true);

    // Draw crisp '-' and '+' input polarity glyphs inside the flat base near input pins
    const basePins = [...pinsBySide[baseSide]].sort((a, b) =>
      apexDir === "R" || apexDir === "L" ? a.dy - b.dy : a.dx - b.dx
    );
    const flippedPol = Boolean(comp.annotations?.invert_polarity_flipped);
    if (basePins.length >= 2) {
      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.6;
      const inSign = apexDir === "R" ? 1 : apexDir === "L" ? -1 : 0;
      const inSignY = apexDir === "D" ? 1 : apexDir === "U" ? -1 : 0;
      const drawPolarity = (gx, gy, isPlus) => {
        line(gx - 4, gy, gx + 4, gy);
        if (isPlus) line(gx, gy - 4, gx, gy + 4);
      };
      const p0 = basePins[0];
      const p1 = basePins[basePins.length - 1];
      drawPolarity(p0.dx + inSign * 11, p0.dy + inSignY * 11, flippedPol);
      drawPolarity(p1.dx + inSign * 11, p1.dy + inSignY * 11, !flippedPol);
      ctx.restore();
    }

    // Draw lead stubs from sloped walls to exact grid-aligned pin coords + crisp pin numbers
    ctx.save();
    ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const side of ["T", "B", "L", "R"]) {
      for (const item of pinsBySide[side]) {
        const { cp, dx, dy } = item;
        const isConnPin = cp.connected !== false;

        // Compute exact sloped-wall attachment point for non-base, non-apex pins
        let wxWall = dx;
        let wyWall = dy;
        let lblX = dx;
        let lblY = dy;
        if (side === baseSide) {
          const outX = side === "L" ? -1 : side === "R" ? 1 : 0;
          const outY = side === "T" ? -1 : side === "B" ? 1 : 0;
          lblX = dx + outX * 10 + (outY !== 0 ? -9 : 0);
          lblY = dy + outY * 10 + (outX !== 0 ? -9 : 0);
        } else if (side === apexSide) {
          const outX = side === "L" ? -1 : side === "R" ? 1 : 0;
          const outY = side === "T" ? -1 : side === "B" ? 1 : 0;
          lblX = dx + outX * 10 + (outY !== 0 ? 10 : 0);
          lblY = dy + outY * 10 + (outX !== 0 ? -10 : 0);
        } else if (apexDir === "R" || apexDir === "L") {
          const baseX = vBaseA[0];
          const denom = vApex[0] - baseX;
          const t = Math.max(0.02, Math.min(0.98, denom !== 0 ? (dx - baseX) / denom : 0.5));
          const vStart = side === "T" ? vBaseA : vBaseB;
          wyWall = vStart[1] + t * (vApex[1] - vStart[1]);
          // Place pin number cleanly just inside the sloped triangle edge so it never overlaps external wires
          lblX = dx + (apexDir === "R" ? -2 : 2);
          lblY = wyWall + (side === "T" ? 11 : -11);
        } else {
          const baseY = vBaseA[1];
          const denom = vApex[1] - baseY;
          const t = Math.max(0.02, Math.min(0.98, denom !== 0 ? (dy - baseY) / denom : 0.5));
          const vStart = side === "L" ? vBaseA : vBaseB;
          wxWall = vStart[0] + t * (vApex[0] - vStart[0]);
          lblX = wxWall + (side === "L" ? 11 : -11);
          lblY = dy + (apexDir === "D" ? -2 : 2);
        }

        if (isConnPin) {
          if (Math.hypot(dx - wxWall, dy - wyWall) >= 1.5) {
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 1.9;
            line(dx, dy, wxWall, wyWall);
          }
        } else {
          const [wx, wy] = p(dx, dy);
          ctx.strokeStyle = lightMode ? "rgba(100, 116, 139, 0.72)" : "rgba(148, 163, 184, 0.65)";
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(wx - 3.5, wy - 3.5);
          ctx.lineTo(wx + 3.5, wy + 3.5);
          ctx.moveTo(wx + 3.5, wy - 3.5);
          ctx.lineTo(wx - 3.5, wy + 3.5);
          ctx.stroke();
        }

        const [wtx, wty] = p(lblX, lblY);
        ctx.fillStyle = isConnPin
          ? (lightMode ? "#9a3412" : "#fde68a")
          : (lightMode ? "#64748b" : "#94a3b8");
        ctx.fillText(String(cp.name ?? ""), wtx, wty);
      }
    }
    ctx.restore();

    // Centered RefDes & Part Number inside the wider centroid area of the triangle
    const refStr = (comp.refdes || "").trim();
    const pnStr = (comp.part_number || comp.model || comp.value || "").trim();
    const tcx = (vBaseA[0] + vBaseB[0] + vApex[0]) / 3;
    const tcy = (vBaseA[1] + vBaseB[1] + vApex[1]) / 3;
    const [icx, icy] = p(tcx, tcy);
    if (bodyW >= 80 && bodyH >= 64) {
      renderedCenteredIcLabel = true;
      if (refStr || pnStr) {
        ctx.save();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const maxLabelW = Math.max(42, Math.min(bodyW, bodyH) * 0.75);
        const fitTriText = (txt, fontPx) => {
          ctx.font = `700 ${fontPx}px "SFMono-Regular", Menlo, Consolas, monospace`;
          let s = txt;
          if (ctx.measureText(s).width > maxLabelW && fontPx > 11.5) {
            ctx.font = '700 11.5px "SFMono-Regular", Menlo, Consolas, monospace';
          }
          if (ctx.measureText(s).width > maxLabelW) {
            while (s.length > 3 && ctx.measureText(s + "…").width > maxLabelW) {
              s = s.slice(0, -1);
            }
            s += "…";
          }
          return s;
        };
        if (refStr && pnStr && refStr.toLowerCase() !== pnStr.toLowerCase()) {
          ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
          ctx.fillText(fitTriText(refStr, 16), icx, icy - 10);
          ctx.fillStyle = lightMode ? "#0f766e" : "#5eead4";
          ctx.fillText(fitTriText(pnStr, 14.5), icx, icy + 10);
        } else {
          ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
          ctx.fillText(fitTriText(refStr || pnStr, 16), icx, icy);
        }
        ctx.restore();
      }
    }
  } else if (hasCustomIc) {
    // First-class grid-aligned multi-pin IC / hybrid op-amp package using exact `custom_bbox` & `custom_pins`!
    const [x0, y0, x1, y1] = getCustomBBoxLocal(comp);
    const bodyW = Math.max(32, x1 - x0);
    const bodyH = Math.max(32, y1 - y0);
    const isHorizBody = bodyW >= bodyH;

    ctx.fillStyle = bodyFill;
    poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], true, true);

    // Pin-1 semicircle notch mapped through local transformPoint so R90/R180/M0 rotate cleanly
    const notchR = Math.max(4, Math.min(7, Math.min(bodyW, bodyH) * 0.12));
    const notchPts = [];
    if (isHorizBody) {
      const cyN = (y0 + y1) / 2;
      for (let k = 0; k <= 8; k++) {
        const theta = -Math.PI / 2 + (Math.PI * k) / 8;
        notchPts.push([x0 + notchR * Math.cos(theta), cyN + notchR * Math.sin(theta)]);
      }
    } else {
      const cxN = (x0 + x1) / 2;
      for (let k = 0; k <= 8; k++) {
        const theta = (Math.PI * k) / 8;
        notchPts.push([cxN - notchR * Math.cos(theta), y0 + notchR * Math.sin(theta)]);
      }
    }
    poly(notchPts, false, false);

    // Draw every numbered pin directly at its exact grid-aligned `(dx, dy)` edge coordinate
    ctx.save();
    ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const cp of comp.custom_pins) {
      const dx = Number(cp.dx) || 0;
      const dy = Number(cp.dy) || 0;
      let side = (cp.side || "").toUpperCase();
      if (!["T", "B", "L", "R"].includes(side)) {
        const dT = Math.abs(dy - y0);
        const dB = Math.abs(dy - y1);
        const dL = Math.abs(dx - x0);
        const dR = Math.abs(dx - x1);
        const m = Math.min(dT, dB, dL, dR);
        side = m === dT ? "T" : m === dB ? "B" : m === dL ? "L" : "R";
      }
      const inx = side === "L" ? 1 : side === "R" ? -1 : 0;
      const iny = side === "T" ? 1 : side === "B" ? -1 : 0;
      const isConnPin = cp.connected !== false;

      if (isConnPin) {
        // Subtle crisp inward lead tick on the package border
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1.6;
        line(dx, dy, dx + inx * 3, dy + iny * 3);
      } else {
        // Subtle dim '×' right on intentional NC pin coordinate
        const [wx, wy] = p(dx, dy);
        ctx.strokeStyle = lightMode ? "rgba(100, 116, 139, 0.72)" : "rgba(148, 163, 184, 0.65)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(wx - 3.5, wy - 3.5);
        ctx.lineTo(wx + 3.5, wy + 3.5);
        ctx.moveTo(wx + 3.5, wy - 3.5);
        ctx.lineTo(wx - 3.5, wy + 3.5);
        ctx.stroke();
      }

      // Pin number right inside the package edge
      const [wtx, wty] = p(dx + inx * 12.5, dy + iny * 12.5);
      ctx.fillStyle = isConnPin
        ? (lightMode ? "#9a3412" : "#fde68a")
        : (lightMode ? "#64748b" : "#94a3b8");
      ctx.fillText(String(cp.name ?? ""), wtx, wty);
    }
    ctx.restore();

    // Centered RefDes & Part Number inside the IC package body
    const refStr = (comp.refdes || "").trim();
    const pnStr = (comp.part_number || comp.model || comp.value || "").trim();
    const [icx, icy] = p((x0 + x1) / 2, (y0 + y1) / 2);
    if (bodyW >= 60 && bodyH >= 48) {
      renderedCenteredIcLabel = true;
      if (refStr || pnStr) {
        ctx.save();
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        const maxLabelW = Math.max(36, (isHorizBody ? bodyW : bodyH) - 28);
        const fitText = (txt, fontPx) => {
          ctx.font = `700 ${fontPx}px "SFMono-Regular", Menlo, Consolas, monospace`;
          let s = txt;
          if (ctx.measureText(s).width > maxLabelW && fontPx > 11.5) {
            ctx.font = '700 11.5px "SFMono-Regular", Menlo, Consolas, monospace';
          }
          if (ctx.measureText(s).width > maxLabelW) {
            while (s.length > 3 && ctx.measureText(s + "…").width > maxLabelW) {
              s = s.slice(0, -1);
            }
            s += "…";
          }
          return s;
        };
        if (refStr && pnStr && refStr.toLowerCase() !== pnStr.toLowerCase()) {
          ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
          ctx.fillText(fitText(refStr, 16), icx, icy - 10.5);
          ctx.fillStyle = lightMode ? "#0f766e" : "#5eead4";
          ctx.fillText(fitText(pnStr, 15), icx, icy + 10.5);
        } else {
          ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
          ctx.fillText(fitText(refStr || pnStr, 16), icx, icy);
        }
        ctx.restore();
      }
    }
  } else if (ct === "res" || ct === "varres") {
    poly([
      [16, 16], [16, 28],
      [25, 33], [7, 41], [25, 49], [7, 57], [25, 65], [7, 73], [25, 81],
      [16, 85], [16, 96],
    ]);
    if (ct === "varres") {
      // Crisp wiper lead from 16-grid terminal (48, 48) pointing directly into zigzag peak [25, 49]
      line(48, 48, 26, 48);
      ctx.fillStyle = strokeColor;
      poly([[24, 48], [33, 43], [33, 53]], true, true);
      // Subtle diagonal variable-trimmer arrow across body so varres is unmistakable at any zoom
      ctx.save();
      ctx.lineWidth = 1.6;
      line(4, 75, 28, 35);
      ctx.fillStyle = strokeColor;
      poly([[29, 34], [22, 38], [27, 42]], true, true);
      ctx.restore();
    }
  } else if (ct === "cap" || ct === "polcap" || ct === "varcap") {
    line(16, 0, 16, 27);
    line(16, 37, 16, 64);
    line(2, 27, 30, 27);
    if (ct === "polcap") {
      // Classic curved negative plate + unmistakable upright '+' polarity glyph beside positive plate (16, 0)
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
      if (ct === "varcap") {
        // Crisp diagonal tuning arrow crossing through the parallel plates from bottom-left to top-right
        ctx.save();
        ctx.lineWidth = 1.7;
        line(3, 52, 29, 12);
        ctx.fillStyle = strokeColor;
        poly([[29, 12], [27.5, 20.5], [21.5, 16.5]], true, true);
        ctx.restore();
      }
    }
  } else if (ct === "crystal") {
    if (isThreePinCrystal(comp)) {
      // 3-pin ceramic crystal filter / resonator (`Z101 10.7MM` style):
      // Split top electrode bars (pins 1 & 2) + hollow piezo slab + bottom center T electrode (GND)
      line(16, 0, 16, 18);
      line(4, 18, 26, 18);
      line(48, 0, 48, 18);
      line(38, 18, 60, 18);
      poly([[6, 24], [58, 24], [58, 40], [6, 40]], true, false);
      line(18, 46, 46, 46);
      line(32, 46, 32, 64);
    } else {
      // 2-pin quartz crystal oscillator (`T103` style):
      // Two parallel electrode bars flanking a hollow piezo slab + 2 axial leads
      line(16, 0, 16, 18);
      line(2, 18, 30, 18);
      poly([[6, 24], [26, 24], [26, 40], [6, 40]], true, false);
      line(2, 46, 30, 46);
      line(16, 46, 16, 64);
    }
  } else if (ct === "ind" || ct === "ind_tapped") {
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
    // Draw perpendicular center-tap / multi-tap lead(s) on EITHER side + crisp contact dot(s)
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
      : (ct === "ind_tapped" || comp.annotations?.is_tapped_coil ? [[48, 48]] : []);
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
  } else if (ct === "transformer") {
    // Primary coil on x=0..16, core lines at x=28,36, secondary coil on x=48..64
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
    // Phase dots
    const [d1x, d1y] = p(8, 26);
    const [d2x, d2y] = p(56, 26);
    ctx.beginPath(); ctx.arc(d1x, d1y, 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(d2x, d2y, 2.5, 0, Math.PI * 2); ctx.fill();
  } else if (ct === "diode" || ct === "zener") {
    line(16, 0, 16, 20);
    line(16, 44, 16, 64);
    ctx.fillStyle = bodyFill;
    if (ct === "diode") {
      poly([[5, 20], [27, 20], [16, 44]], true, true);
      line(5, 44, 27, 44);
    } else {
      poly([[5, 44], [27, 44], [16, 20]], true, true);
      line(5, 20, 27, 20);
      line(5, 20, 1, 14);
      line(27, 20, 31, 26);
    }
  } else if (ct === "npn" || ct === "pnp") {
    // Classic vintage circled BJT (supports inline-collector / inline-emitter custom_pins)
    circle(48, 48, 28);
    line(0, 48, 36, 48);
    ctx.save();
    ctx.lineWidth = 3.2;
    line(36, 28, 36, 68);
    ctx.restore();
    const cpMap = new Map(
      (Array.isArray(comp.custom_pins) ? comp.custom_pins : []).map((cp) => [
        String(cp.name || ""),
        [Number(cp.dx) || 0, Number(cp.dy) || 0],
      ])
    );
    const topPt = cpMap.get(ct === "npn" ? "C" : "E") || [64, 0];
    const botPt = cpMap.get(ct === "npn" ? "E" : "C") || [64, 96];
    line(36, 38, 64, 18);
    if (topPt[0] > 64) {
      line(64, 18, 64, topPt[1]);
      line(64, topPt[1], topPt[0], topPt[1]);
    } else {
      line(64, 18, 64, 0);
    }
    line(36, 58, 64, 78);
    if (botPt[0] > 64) {
      line(64, 78, 64, botPt[1]);
      line(64, botPt[1], botPt[0], botPt[1]);
    } else {
      line(64, 78, 64, 96);
    }
    // Emitter arrow
    ctx.fillStyle = strokeColor;
    if (ct === "npn") {
      poly([[58, 74], [48, 72], [53, 65]], true, true);
    } else {
      poly([[42, 34], [52, 31], [47, 24]], true, true);
    }
  } else if (ct === "njf" || ct === "pjf") {
    circle(38, 48, 26);
    ctx.save();
    ctx.lineWidth = 3;
    line(30, 24, 30, 72);
    ctx.restore();
    const cpMap = new Map(
      (Array.isArray(comp.custom_pins) ? comp.custom_pins : []).map((cp) => [
        String(cp.name || ""),
        [Number(cp.dx) || 0, Number(cp.dy) || 0],
      ])
    );
    const topPt = cpMap.get(ct === "njf" ? "D" : "S") || [48, 0];
    const botPt = cpMap.get(ct === "njf" ? "S" : "D") || [48, 96];
    line(30, 32, 48, 32);
    if (topPt[0] > 48) {
      line(48, 32, 48, topPt[1]);
      line(48, topPt[1], topPt[0], topPt[1]);
    } else {
      line(48, 32, 48, 0);
    }
    line(30, 64, 48, 64);
    if (botPt[0] > 48) {
      line(48, 64, 48, botPt[1]);
      line(48, botPt[1], botPt[0], botPt[1]);
    } else {
      line(48, 64, 48, 96);
    }
    line(0, 64, 30, 64);
    ctx.fillStyle = strokeColor;
    if (ct === "njf") {
      poly([[29, 64], [20, 59], [20, 69]], true, true);
    } else {
      poly([[15, 64], [24, 59], [24, 69]], true, true);
    }
  } else if (ct === "nmos" || ct === "pmos") {
    circle(38, 48, 26);
    line(0, 80, 24, 80);
    line(24, 28, 24, 80);
    line(31, 24, 31, 40);
    line(31, 44, 31, 60);
    line(31, 64, 31, 80);
    line(31, 32, 48, 32);
    line(48, 32, 48, 0);
    line(31, 72, 48, 72);
    line(48, 72, 48, 96);
    line(31, 52, 48, 52);
    line(48, 52, 48, 72);
  } else if (ct === "opamp" || ct === "opamp2") {
    ctx.fillStyle = bodyFill;
    poly([[-32, 30], [-32, 98], [32, 64]], true, true);
    if (ct === "opamp2") {
      line(0, 32, 0, 47);
      line(0, 81, 0, 96);
    }
    // '-' and '+' input glyphs
    ctx.lineWidth = 1.6;
    line(-26, 48, -18, 48);
    line(-26, 80, -18, 80);
    line(-22, 76, -22, 84);
    // Render extracted multi-pin op-amp IC pin numbers (e.g. 7-pin TA7136P: 1,2,3,4,5,6,7)
    const opPins = Array.isArray(comp.annotations?.ic_pins) ? comp.annotations.ic_pins : [];
    if (opPins.length >= 3) {
      ctx.save();
      ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
      ctx.fillStyle = lightMode ? "#9a3412" : "#fde68a";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const bySide = { L: [], R: [], T: [], B: [] };
      for (const ip of opPins) {
        if (bySide[ip.side]) bySide[ip.side].push(ip);
      }
      for (const s of ["L", "R", "T", "B"]) {
        bySide[s].sort((a, b) => (a.rel_pos ?? 0) - (b.rel_pos ?? 0));
      }
      bySide.L.forEach((ip, idx) => {
        const yOff = bySide.L.length === 1 ? 64 : (idx === 0 ? 44 : 84);
        const [tx, ty] = p(-38, yOff);
        ctx.fillText(String(ip.pin), tx, ty);
      });
      bySide.R.forEach((ip) => {
        const [tx, ty] = p(39, 58);
        ctx.fillText(String(ip.pin), tx, ty);
      });
      bySide.T.forEach((ip, idx) => {
        const t = bySide.T.length === 1 ? 0.45 : (0.28 + 0.36 * (idx / Math.max(1, bySide.T.length - 1)));
        const lx = -32 + t * 64;
        const ly = 30 + t * 34;
        line(lx, ly, lx, ly - 9);
        const [tx, ty] = p(lx, ly - 15);
        ctx.fillText(String(ip.pin), tx, ty);
      });
      bySide.B.forEach((ip, idx) => {
        const t = bySide.B.length === 1 ? 0.45 : (0.28 + 0.36 * (idx / Math.max(1, bySide.B.length - 1)));
        const lx = -32 + t * 64;
        const ly = 98 - t * 34;
        line(lx, ly, lx, ly + 9);
        const [tx, ty] = p(lx, ly + 15);
        ctx.fillText(String(ip.pin), tx, ty);
      });
      ctx.restore();
    }
  } else if (ct === "ic") {
    const dynIc = getDynamicIcDims(comp);
    if (dynIc) {
      // Dynamic multi-pin DIP/SIP IC package displaying EVERY extracted pin number along its actual side!
      const { x0, y0, x1, y1, topPins, botPins, leftPins, rightPins, isHoriz } = dynIc;
      const bodyW = x1 - x0;
      const bodyH = y1 - y0;
      ctx.fillStyle = bodyFill;
      poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], true, true);

      // Pin-1 semicircle notch on left edge (horizontal DIP) or top edge (vertical DIP)
      const [nx, ny] = isHoriz ? p(x0, (y0 + y1) / 2) : p((x0 + x1) / 2, y0);
      ctx.beginPath();
      if (isHoriz) {
        ctx.arc(nx, ny, 5, -Math.PI / 2, Math.PI / 2);
      } else {
        ctx.arc(nx, ny, 5, 0, Math.PI);
      }
      ctx.stroke();

      // Draw every extracted pin stub + crisp upright pin number inside the package border
      const drawSidePins = (pinsArr, side) => {
        if (!pinsArr.length) return;
        const sorted = [...pinsArr].sort((a, b) => (a.rel_pos ?? 0) - (b.rel_pos ?? 0));
        const n = sorted.length;
        ctx.save();
        ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        sorted.forEach((ip, idx) => {
          const frac = n === 1 ? 0.5 : (idx + 0.5) / n;
          const isConn = ip.connected !== false;
          let bx, by, sx, sy, tx, ty;
          if (side === "T") {
            bx = x0 + 8 + frac * (bodyW - 16);
            by = y0;
            sx = bx; sy = y0 - 9;
            tx = bx; ty = y0 + 10;
          } else if (side === "B") {
            bx = x0 + 8 + frac * (bodyW - 16);
            by = y1;
            sx = bx; sy = y1 + 9;
            tx = bx; ty = y1 - 10;
          } else if (side === "L") {
            bx = x0;
            by = y0 + 8 + frac * (bodyH - 16);
            sx = x0 - 9; sy = by;
            tx = x0 + 11; ty = by;
          } else {
            bx = x1;
            by = y0 + 8 + frac * (bodyH - 16);
            sx = x1 + 9; sy = by;
            tx = x1 - 11; ty = by;
          }
          ctx.strokeStyle = isConn ? strokeColor : "rgba(148, 163, 184, 0.5)";
          ctx.lineWidth = isConn ? 1.8 : 1.1;
          if (isConn) {
            line(bx, by, sx, sy);
            const [psx, psy] = p(sx, sy);
            ctx.fillStyle = lightMode ? "#0f766e" : "#2dd4bf";
            ctx.beginPath();
            ctx.arc(psx, psy, 2.0, 0, Math.PI * 2);
            ctx.fill();
          }
          const [wtx, wty] = p(tx, ty);
          ctx.fillStyle = isConn
            ? (lightMode ? "#9a3412" : "#fde68a")
            : (lightMode ? "#64748b" : "#94a3b8");
          ctx.fillText(String(ip.pin), wtx, wty);
        });
        ctx.restore();
      };

      drawSidePins(topPins, "T");
      drawSidePins(botPins, "B");
      drawSidePins(leftPins, "L");
      drawSidePins(rightPins, "R");

      // Center RefDes + Part Number inside the DIP package
      const icText = (comp.part_number || comp.value || comp.model || "IC").trim();
      const [icx, icy] = p((x0 + x1) / 2, (y0 + y1) / 2);
      ctx.save();
      ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.font = '700 15px "SFMono-Regular", Menlo, Consolas, monospace';
      ctx.fillText(icText, icx, icy);
      ctx.restore();
    } else {
      // Classic compact DIP IC package inside bbox [-32, 16, 48, 80] with top Pin-1 semicircle notch
      const dipPts = [[-22, 18], [2, 18]];
      for (let k = 1; k < 10; k++) {
        const theta = (Math.PI * k) / 10;
        dipPts.push([8 - 6 * Math.cos(theta), 18 + 6 * Math.sin(theta)]);
      }
      dipPts.push([14, 18], [38, 18], [38, 78], [-22, 78]);
      ctx.fillStyle = bodyFill;
      poly(dipPts, true, true);
      // Pin-1 dot marker
      const [p1x, p1y] = p(-14, 26);
      ctx.fillStyle = strokeColor;
      ctx.beginPath();
      ctx.arc(p1x, p1y, 2, 0, Math.PI * 2);
      ctx.fill();
      // 4 lead stubs to pins IN1(-32,32), IN2(-32,64), OUT1(48,32), OUT2(48,64)
      line(-32, 32, -22, 32);
      line(-32, 64, -22, 64);
      line(38, 32, 48, 32);
      line(38, 64, 48, 64);
      // Part number / value centered upright inside the DIP package
      const icText = (comp.part_number || comp.value || comp.model || "IC").trim();
      if (icText) {
        const [icx, icy] = p(8, 48);
        ctx.save();
        ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = '700 12.5px "SFMono-Regular", Menlo, Consolas, monospace';
        let label = icText;
        if (ctx.measureText(label).width > 54) {
          ctx.font = '700 10.5px "SFMono-Regular", Menlo, Consolas, monospace';
          if (ctx.measureText(label).width > 54) {
            while (label.length > 3 && ctx.measureText(label + "…").width > 54) {
              label = label.slice(0, -1);
            }
            label += "…";
          }
        }
        ctx.fillText(label, icx, icy + 2);
        ctx.restore();
      }
    }
  } else if (ct === "antenna") {
    // Classic vintage Y-fork / inverted-triangle whip antenna from mast pin (0, 64)
    // up to top crossbar at y=6 with symmetric diagonal fork arms (-18, 6) & (18, 6)
    ctx.fillStyle = bodyFill;
    poly([[-18, 6], [18, 6], [0, 30]], true, true);
    line(0, 64, 0, 6);
  } else if (ct === "ext_port") {
    // Unified 1-pin vintage external terminal post (hollow circle centered on pin 1 at (0, 0))
    const [wx, wy] = p(0, 0);
    ctx.fillStyle = lightMode ? "#ffffff" : "#0b1118";
    ctx.strokeStyle = selected ? "#f59e0b" : (lightMode ? "#b45309" : "#f5a623");
    ctx.lineWidth = selected ? 2.4 : 2.0;
    ctx.beginPath();
    ctx.arc(wx, wy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (ct === "voltage" || ct === "current") {
    const cy = ct === "voltage" ? 56 : 40;
    const pTop = ct === "voltage" ? 16 : 0;
    const pBot = ct === "voltage" ? 96 : 80;
    ctx.fillStyle = bodyFill;
    const [wx, wy] = p(0, cy);
    ctx.beginPath();
    ctx.arc(wx, wy, 23, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    line(0, pTop, 0, cy - 23);
    line(0, cy + 23, 0, pBot);
    if (ct === "voltage") {
      ctx.lineWidth = 1.6;
      line(-5, cy - 11, 5, cy - 11);
      line(0, cy - 16, 0, cy - 6);
      line(-5, cy + 11, 5, cy + 11);
    } else {
      line(0, cy - 13, 0, cy + 13);
      poly([[0, cy + 14], [-5, cy + 5], [5, cy + 5]], true, true);
    }
  }
  ctx.restore();

  // Draw pins (unconnected pins show small amber/red square markers to help visual fixing!)
  const hasDynIc = !hasCustomIc && !hasCustomOpAmp && Boolean(getDynamicIcDims(comp));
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

  // Skip external side text if already cleanly rendered centered inside a custom IC body
  if (renderedCenteredIcLabel) {
    return;
  }

  // Draw readable upright RefDes, Part Number, Value & Annotation tags
  ctx.save();
  const refColor = lightMode ? "#111827" : "#eef4fb";
  const partColor = lightMode ? "#0f766e" : "#5eead4";
  const valColor = lightMode ? "#4b5563" : "#8da4be";
  const tagColor = lightMode ? "#b45309" : "#f5a623";

  const isHoriz = comp.rotation === "R90" || comp.rotation === "R270" || comp.rotation === "M90" || comp.rotation === "M270";
  const cx = (bb.x0 + bb.x1) / 2;
  const cy = (bb.y0 + bb.y1) / 2;

  const trunc = (s, max = 22) => (s.length > max ? s.slice(0, max - 2) + "…" : s);
  const partNum = (comp.part_number || "").trim();
  const rawVal = (comp.value || "").trim();
  const modelStr = (comp.model || "").trim();
  const semiTypes = ["ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener"];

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
  if (isHoriz) {
    ctx.textAlign = "center";
    const n = labelLines.length;
    labelLines.forEach((ln, idx) => {
      ctx.font = ln.font;
      ctx.fillStyle = ln.color;
      ctx.fillText(ln.text, cx, bb.y0 - 5 - (n - 1 - idx) * lineStep);
    });
  } else {
    ctx.textAlign = "left";
    const n = labelLines.length;
    const startY = cy - ((n - 1) * lineStep) / 2 + 5;
    labelLines.forEach((ln, idx) => {
      ctx.font = ln.font;
      ctx.fillStyle = ln.color;
      ctx.fillText(ln.text, bb.x1 + 9, startY + idx * lineStep);
    });
  }
  ctx.restore();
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
