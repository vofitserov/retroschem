/**
 * Multi-Pin IC & Op-Amp Canvas Vector Renderers
 *
 * Leaf module (zero imports from `symbols.js`) providing crisp LTspice-aligned
 * rendering for custom-pin triangular op-amps, custom-pin rectangular ICs,
 * dynamic DIP/SIP packages, compact 4-pin DIPs, and standard 3/5-pin op-amps.
 */

function inferPinSide(dx, dy, rawSide, x0, y0, x1, y1) {
  let side = (rawSide || "").toUpperCase();
  if (!["T", "B", "L", "R"].includes(side)) {
    const dT = Math.abs(dy - y0);
    const dB = Math.abs(dy - y1);
    const dL = Math.abs(dx - x0);
    const dR = Math.abs(dx - x1);
    const m = Math.min(dT, dB, dL, dR);
    side = m === dT ? "T" : m === dB ? "B" : m === dL ? "L" : "R";
  }
  return side;
}

function drawNcCross(ctx, wx, wy, lightMode) {
  ctx.strokeStyle = lightMode ? "rgba(100, 116, 139, 0.72)" : "rgba(148, 163, 184, 0.65)";
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(wx - 3.5, wy - 3.5);
  ctx.lineTo(wx + 3.5, wy + 3.5);
  ctx.moveTo(wx + 3.5, wy - 3.5);
  ctx.lineTo(wx - 3.5, wy + 3.5);
  ctx.stroke();
}

function fitCenteredText(ctx, txt, fontPx, maxLabelW) {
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
}

function drawCenteredIcLabel(
  ctx,
  refStr,
  pnStr,
  icx,
  icy,
  maxLabelW,
  lightMode,
  { refOffset, pnFontPx, pnOffset }
) {
  if (!refStr && !pnStr) return;
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  if (refStr && pnStr && refStr.toLowerCase() !== pnStr.toLowerCase()) {
    ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
    ctx.fillText(fitCenteredText(ctx, refStr, 16, maxLabelW), icx, icy + refOffset);
    ctx.fillStyle = lightMode ? "#0f766e" : "#5eead4";
    ctx.fillText(fitCenteredText(ctx, pnStr, pnFontPx, maxLabelW), icx, icy + pnOffset);
  } else {
    ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
    ctx.fillText(fitCenteredText(ctx, refStr || pnStr, 16, maxLabelW), icx, icy);
  }
  ctx.restore();
}

/**
 * First-class grid-aligned multi-pin TRIANGULAR op-amp / hybrid amp IC
 * (e.g. 7-pin TA7136P, 8-pin RC4558P-L, 9/15-pin Yamaha IG02980/IG02950, Toshiba STK-463)
 * using exact `custom_bbox` & `custom_pins`.
 *
 * @returns {boolean} true if RefDes/Part# was rendered centered inside the triangle body.
 */
export function drawCustomTriangleOpamp({
  ctx,
  comp,
  p,
  line,
  poly,
  strokeColor,
  bodyFill,
  lightMode,
  customBBox,
}) {
  const [x0, y0, x1, y1] = customBBox;
  const bodyW = Math.max(48, x1 - x0);
  const bodyH = Math.max(48, y1 - y0);

  const sideCounts = { T: 0, B: 0, L: 0, R: 0 };
  const pinsBySide = { T: [], B: [], L: [], R: [] };
  for (const cp of comp.custom_pins) {
    const dx = Number(cp.dx) || 0;
    const dy = Number(cp.dy) || 0;
    const side = inferPinSide(dx, dy, cp.side, x0, y0, x1, y1);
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

  // Crisp '-' and '+' input polarity glyphs inside the flat base near input pins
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

  // Lead stubs from sloped walls to exact grid-aligned pin coords + crisp pin numbers
  ctx.save();
  ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const side of ["T", "B", "L", "R"]) {
    for (const item of pinsBySide[side]) {
      const { cp, dx, dy } = item;
      const isConnPin = cp.connected !== false;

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
        drawNcCross(ctx, wx, wy, lightMode);
      }

      const [wtx, wty] = p(lblX, lblY);
      ctx.fillStyle = isConnPin
        ? (lightMode ? "#9a3412" : "#fde68a")
        : (lightMode ? "#64748b" : "#94a3b8");
      ctx.fillText(String(cp.name ?? ""), wtx, wty);
    }
  }
  ctx.restore();

  const refStr = (comp.refdes || "").trim();
  const pnStr = (comp.part_number || comp.model || comp.value || "").trim();
  const tcx = (vBaseA[0] + vBaseB[0] + vApex[0]) / 3;
  const tcy = (vBaseA[1] + vBaseB[1] + vApex[1]) / 3;
  const [icx, icy] = p(tcx, tcy);
  if (bodyW >= 80 && bodyH >= 64) {
    const maxLabelW = Math.max(42, Math.min(bodyW, bodyH) * 0.75);
    drawCenteredIcLabel(ctx, refStr, pnStr, icx, icy, maxLabelW, lightMode, {
      refOffset: -10,
      pnFontPx: 14.5,
      pnOffset: 10,
    });
    return true;
  }
  return false;
}

/**
 * First-class grid-aligned multi-pin rectangular IC / hybrid package using
 * exact `custom_bbox` & `custom_pins`.
 *
 * @returns {boolean} true if RefDes/Part# was rendered centered inside the IC body.
 */
export function drawCustomRectIc({
  ctx,
  comp,
  p,
  line,
  poly,
  strokeColor,
  bodyFill,
  lightMode,
  customBBox,
}) {
  const [x0, y0, x1, y1] = customBBox;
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

  // Numbered pins at exact grid-aligned `(dx, dy)` edge coordinates
  ctx.save();
  ctx.font = '700 11px "SFMono-Regular", Menlo, Consolas, monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const cp of comp.custom_pins) {
    const dx = Number(cp.dx) || 0;
    const dy = Number(cp.dy) || 0;
    const side = inferPinSide(dx, dy, cp.side, x0, y0, x1, y1);
    const inx = side === "L" ? 1 : side === "R" ? -1 : 0;
    const iny = side === "T" ? 1 : side === "B" ? -1 : 0;
    const isConnPin = cp.connected !== false;

    if (isConnPin) {
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.6;
      line(dx, dy, dx + inx * 3, dy + iny * 3);
    } else {
      const [wx, wy] = p(dx, dy);
      drawNcCross(ctx, wx, wy, lightMode);
    }

    const [wtx, wty] = p(dx + inx * 12.5, dy + iny * 12.5);
    ctx.fillStyle = isConnPin
      ? (lightMode ? "#9a3412" : "#fde68a")
      : (lightMode ? "#64748b" : "#94a3b8");
    ctx.fillText(String(cp.name ?? ""), wtx, wty);
  }
  ctx.restore();

  const refStr = (comp.refdes || "").trim();
  const pnStr = (comp.part_number || comp.model || comp.value || "").trim();
  const [icx, icy] = p((x0 + x1) / 2, (y0 + y1) / 2);
  if (bodyW >= 60 && bodyH >= 48) {
    const maxLabelW = Math.max(36, (isHorizBody ? bodyW : bodyH) - 28);
    drawCenteredIcLabel(ctx, refStr, pnStr, icx, icy, maxLabelW, lightMode, {
      refOffset: -10.5,
      pnFontPx: 15,
      pnOffset: 10.5,
    });
    return true;
  }
  return false;
}

/**
 * Standard 3-pin (`opamp`) or 5-pin (`opamp2`) op-amp triangle with optional
 * extracted `annotations.ic_pins` pin numbers.
 */
export function drawStandardOpamp({ ctx, comp, p, line, poly, bodyFill, lightMode }) {
  ctx.fillStyle = bodyFill;
  poly([[-32, 30], [-32, 98], [32, 64]], true, true);
  if (comp.type === "opamp2") {
    line(0, 32, 0, 47);
    line(0, 81, 0, 96);
  }
  ctx.lineWidth = 1.6;
  line(-26, 48, -18, 48);
  line(-26, 80, -18, 80);
  line(-22, 76, -22, 84);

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
}

/**
 * Dynamic multi-pin DIP/SIP IC package driven by `annotations.ic_pins`
 * (legacy non-custom_pins path).
 */
export function drawDynamicDipIc({ ctx, comp, p, line, poly, strokeColor, bodyFill, lightMode, dynIc }) {
  const { x0, y0, x1, y1, topPins, botPins, leftPins, rightPins, isHoriz } = dynIc;
  const bodyW = x1 - x0;
  const bodyH = y1 - y0;
  ctx.fillStyle = bodyFill;
  poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], true, true);

  const [nx, ny] = isHoriz ? p(x0, (y0 + y1) / 2) : p((x0 + x1) / 2, y0);
  ctx.beginPath();
  if (isHoriz) {
    ctx.arc(nx, ny, 5, -Math.PI / 2, Math.PI / 2);
  } else {
    ctx.arc(nx, ny, 5, 0, Math.PI);
  }
  ctx.stroke();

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

  const icText = (comp.part_number || comp.value || comp.model || "IC").trim();
  const [icx, icy] = p((x0 + x1) / 2, (y0 + y1) / 2);
  ctx.save();
  ctx.fillStyle = lightMode ? "#111827" : "#eef4fb";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = '700 15px "SFMono-Regular", Menlo, Consolas, monospace';
  ctx.fillText(icText, icx, icy);
  ctx.restore();
}

/**
 * Classic compact 4-pin DIP IC package inside bbox [-32, 16, 48, 80]
 * with top Pin-1 semicircle notch and centered part label.
 */
export function drawCompactDipIc({ ctx, comp, p, line, poly, strokeColor, bodyFill, lightMode }) {
  const dipPts = [[-22, 18], [2, 18]];
  for (let k = 1; k < 10; k++) {
    const theta = (Math.PI * k) / 10;
    dipPts.push([8 - 6 * Math.cos(theta), 18 + 6 * Math.sin(theta)]);
  }
  dipPts.push([14, 18], [38, 18], [38, 78], [-22, 78]);
  ctx.fillStyle = bodyFill;
  poly(dipPts, true, true);

  const [p1x, p1y] = p(-14, 26);
  ctx.fillStyle = strokeColor;
  ctx.beginPath();
  ctx.arc(p1x, p1y, 2, 0, Math.PI * 2);
  ctx.fill();

  line(-32, 32, -22, 32);
  line(-32, 64, -22, 64);
  line(38, 32, 48, 32);
  line(38, 64, 48, 64);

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
