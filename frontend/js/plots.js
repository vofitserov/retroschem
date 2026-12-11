/**
 * Interactive HiDPI Canvas Oscilloscope (Transient) & Dual-Axis Logarithmic
 * AC Bode Plotter (Magnitude dB + Phase deg) with live hover crosshairs.
 */

export const PROBE_PALETTE = [
  "#f5a623", // Phosphor Amber
  "#2dd4bf", // Scope Teal
  "#a78bfa", // Violet
  "#f472b6", // Magenta
  "#34d399", // CRT Emerald
  "#60a5fa", // Cyan-Blue
];

function setupHiDPI(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(260, Math.floor(rect.width));
  const h = Math.max(180, Math.floor(rect.height));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function formatFreq(hz) {
  if (hz >= 1e6) return `${(hz / 1e6).toFixed(hz % 1e6 === 0 ? 0 : 1)}M`;
  if (hz >= 1e3) return `${(hz / 1e3).toFixed(hz % 1e3 === 0 ? 0 : 1)}k`;
  return `${Math.round(hz)}`;
}

export class TransientScope {
  constructor(canvas, readoutEl) {
    this.canvas = canvas;
    this.readoutEl = readoutEl;
    this.data = null;
    this.probes = [];
    this.probeColors = {};
    this.hoverX = null;

    canvas.addEventListener("mousemove", (e) => {
      const r = canvas.getBoundingClientRect();
      this.hoverX = e.clientX - r.left;
      this.render();
    });
    canvas.addEventListener("mouseleave", () => {
      this.hoverX = null;
      this.render();
    });
  }

  setData(tranData, probes, probeColors) {
    this.data = tranData;
    this.probes = probes;
    this.probeColors = probeColors;
    this.render();
  }

  render() {
    const { ctx, w, h } = setupHiDPI(this.canvas);
    ctx.fillStyle = "#070b10";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 46, r: 14, t: 14, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    if (!this.data || !this.data.times_ms || !this.probes.length) {
      ctx.fillStyle = "#68798e";
      ctx.font = '12px -apple-system, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Run Simulate or select probe nets to view waveforms", w / 2, h / 2);
      return;
    }

    const times = this.data.times_ms;
    const tMin = times[0];
    const tMax = times[times.length - 1] || 1;

    // Auto-scale Y across active probes
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const net of this.probes) {
      const ys = this.data.waveforms?.[net];
      if (!ys) continue;
      for (const v of ys) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (!isFinite(yMin) || !isFinite(yMax)) {
      yMin = -1; yMax = 1;
    }
    if (Math.abs(yMax - yMin) < 1e-4) {
      yMin -= 1; yMax += 1;
    } else {
      const span = yMax - yMin;
      yMin -= span * 0.1;
      yMax += span * 0.1;
    }

    const toX = (t) => pad.l + ((t - tMin) / (tMax - tMin || 1)) * pw;
    const toY = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

    // Graticule grid
    ctx.strokeStyle = "rgba(45, 212, 191, 0.10)";
    ctx.lineWidth = 1;
    ctx.font = '10px "SFMono-Regular", Menlo, monospace';
    ctx.fillStyle = "#7b8fa6";

    for (let i = 0; i <= 5; i++) {
      const y = pad.t + (ph * i) / 5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      const val = yMax - ((yMax - yMin) * i) / 5;
      ctx.textAlign = "right";
      ctx.fillText(`${val.toFixed(2)}V`, pad.l - 5, y + 3);
    }
    for (let i = 0; i <= 6; i++) {
      const x = pad.l + (pw * i) / 6;
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
      const tv = tMin + ((tMax - tMin) * i) / 6;
      ctx.textAlign = "center";
      ctx.fillText(`${tv.toFixed(1)}ms`, x, h - 8);
    }

    // Zero-volt reference line
    if (yMin < 0 && yMax > 0) {
      const zy = toY(0);
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(pad.l, zy); ctx.lineTo(pad.l + pw, zy); ctx.stroke();
      ctx.setLineDash([]);
    }

    // Plot waveforms with subtle phosphor glow
    for (const net of this.probes) {
      const ys = this.data.waveforms?.[net];
      if (!ys) continue;
      const col = this.probeColors[net] || "#f5a623";
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.shadowColor = col;
      ctx.shadowBlur = 4;
      ctx.beginPath();
      for (let i = 0; i < times.length; i++) {
        const px = toX(times[i]);
        const py = toY(ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Hover crosshair & readout
    if (this.hoverX !== null && this.hoverX >= pad.l && this.hoverX <= pad.l + pw) {
      const frac = (this.hoverX - pad.l) / pw;
      const idx = Math.max(0, Math.min(times.length - 1, Math.round(frac * (times.length - 1))));
      const cx = toX(times[idx]);
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
      ctx.setLineDash([]);

      const parts = [`t=${times[idx].toFixed(3)}ms`];
      for (const net of this.probes) {
        const ys = this.data.waveforms?.[net];
        if (!ys) continue;
        const v = ys[idx];
        const col = this.probeColors[net] || "#f5a623";
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(cx, toY(v), 3.5, 0, Math.PI * 2); ctx.fill();
        parts.push(`V(${net})=${v.toFixed(3)}V`);
      }
      if (this.readoutEl) this.readoutEl.textContent = parts.join("  |  ");
    } else if (this.readoutEl) {
      this.readoutEl.textContent = `Transient 0–${tMax.toFixed(2)} ms · Hover trace for cursor readout`;
    }
  }
}

export class BodePlotter {
  constructor(canvas, readoutEl) {
    this.canvas = canvas;
    this.readoutEl = readoutEl;
    this.data = null;
    this.probes = [];
    this.probeColors = {};
    this.hoverX = null;

    canvas.addEventListener("mousemove", (e) => {
      const r = canvas.getBoundingClientRect();
      this.hoverX = e.clientX - r.left;
      this.render();
    });
    canvas.addEventListener("mouseleave", () => {
      this.hoverX = null;
      this.render();
    });
  }

  setData(acData, probes, probeColors) {
    this.data = acData;
    this.probes = probes;
    this.probeColors = probeColors;
    this.render();
  }

  render() {
    const { ctx, w, h } = setupHiDPI(this.canvas);
    ctx.fillStyle = "#070b10";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 46, r: 14, t: 14, b: 24, gap: 16 };
    const pw = w - pad.l - pad.r;
    const totalH = h - pad.t - pad.b - pad.gap;
    const magH = Math.floor(totalH * 0.62);
    const phH = totalH - magH;
    const magTop = pad.t;
    const phTop = pad.t + magH + pad.gap;

    if (!this.data || !this.data.frequencies_hz?.length || !this.probes.length) {
      ctx.fillStyle = "#68798e";
      ctx.font = '12px -apple-system, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Run AC Sweep to plot Bode Magnitude (dB) & Phase (°)", w / 2, h / 2);
      return;
    }

    const freqs = this.data.frequencies_hz;
    const logMin = Math.log10(freqs[0]);
    const logMax = Math.log10(freqs[freqs.length - 1]);
    const toX = (f) => pad.l + ((Math.log10(f) - logMin) / (logMax - logMin || 1)) * pw;

    // Auto-scale dB magnitude
    let dbMin = Infinity;
    let dbMax = -Infinity;
    for (const net of this.probes) {
      const arr = this.data.magnitude_db?.[net];
      if (!arr) continue;
      for (const v of arr) {
        if (v < dbMin) dbMin = v;
        if (v > dbMax) dbMax = v;
      }
    }
    if (!isFinite(dbMin)) { dbMin = -60; dbMax = 20; }
    dbMin = Math.max(dbMax - 80, Math.floor((dbMin - 5) / 10) * 10);
    dbMax = Math.ceil((dbMax + 5) / 10) * 10;
    if (dbMax - dbMin < 20) { dbMin -= 10; dbMax += 10; }

    const toMagY = (db) => magTop + (1 - (db - dbMin) / (dbMax - dbMin)) * magH;
    const toPhY = (deg) => phTop + (1 - (deg - -180) / 360) * phH;

    // Decade gridlines
    ctx.strokeStyle = "rgba(45, 212, 191, 0.11)";
    ctx.lineWidth = 1;
    ctx.font = '10px "SFMono-Regular", Menlo, monospace';
    ctx.fillStyle = "#7b8fa6";

    const decStart = Math.floor(logMin);
    const decEnd = Math.ceil(logMax);
    for (let d = decStart; d <= decEnd; d++) {
      const f = Math.pow(10, d);
      if (f >= freqs[0] * 0.99 && f <= freqs[freqs.length - 1] * 1.01) {
        const x = toX(f);
        ctx.beginPath();
        ctx.moveTo(x, magTop); ctx.lineTo(x, magTop + magH);
        ctx.moveTo(x, phTop); ctx.lineTo(x, phTop + phH);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(formatFreq(f) + "Hz", x, h - 7);
      }
    }

    // Horizontal Magnitude grid
    for (let i = 0; i <= 4; i++) {
      const y = magTop + (magH * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      const dbv = dbMax - ((dbMax - dbMin) * i) / 4;
      ctx.textAlign = "right";
      ctx.fillText(`${Math.round(dbv)}dB`, pad.l - 5, y + 3);
    }

    // Horizontal Phase grid (-180, 0, +180)
    for (const deg of [180, 0, -180]) {
      const y = toPhY(deg);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${deg}°`, pad.l - 5, y + 3);
    }

    // Panel labels
    ctx.fillStyle = "#93a4b8";
    ctx.textAlign = "left";
    ctx.fillText("MAG (dB)", pad.l + 4, magTop + 11);
    ctx.fillText("PHASE (°)", pad.l + 4, phTop + 11);

    // Draw Magnitude & Phase traces
    for (const net of this.probes) {
      const mags = this.data.magnitude_db?.[net];
      const phs = this.data.phase_deg?.[net];
      if (!mags || !phs) continue;
      const col = this.probeColors[net] || "#2dd4bf";

      // Magnitude solid
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < freqs.length; i++) {
        const px = toX(freqs[i]);
        const py = Math.max(magTop, Math.min(magTop + magH, toMagY(mags[i])));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Phase dashed
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      for (let i = 0; i < freqs.length; i++) {
        const px = toX(freqs[i]);
        const py = toPhY(phs[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Hover crosshair
    if (this.hoverX !== null && this.hoverX >= pad.l && this.hoverX <= pad.l + pw) {
      const frac = (this.hoverX - pad.l) / pw;
      const targetLog = logMin + frac * (logMax - logMin);
      let bestIdx = 0;
      let bestErr = Infinity;
      for (let i = 0; i < freqs.length; i++) {
        const err = Math.abs(Math.log10(freqs[i]) - targetLog);
        if (err < bestErr) { bestErr = err; bestIdx = i; }
      }
      const cx = toX(freqs[bestIdx]);
      ctx.strokeStyle = "rgba(255,255,255,0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, magTop); ctx.lineTo(cx, phTop + phH);
      ctx.stroke();
      ctx.setLineDash([]);

      const parts = [`f=${formatFreq(freqs[bestIdx])}Hz`];
      for (const net of this.probes) {
        const m = this.data.magnitude_db?.[net]?.[bestIdx];
        const p = this.data.phase_deg?.[net]?.[bestIdx];
        if (m === undefined) continue;
        parts.push(`${net}: ${m.toFixed(1)}dB (${p.toFixed(0)}°)`);
      }
      if (this.readoutEl) this.readoutEl.textContent = parts.join("  |  ");
    } else if (this.readoutEl) {
      this.readoutEl.textContent = `AC Source: ${this.data.source || "Auto"} · Hover curve for gain/phase cursor`;
    }
  }
}
