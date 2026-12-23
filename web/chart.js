/* Minimal canvas line chart -- no external libraries, so the app works offline. */

const CHART_COLORS = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181'];

function niceStep(range, targetTicks) {
  const raw = range / Math.max(targetTicks, 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw || 1)));
  const norm = raw / mag;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return step * mag;
}

/* Look up a numeric key in an object whose keys came from JSON, where 4.0
   serialises as "4.0" but JS property access would look for "4". */
function byNumericKey(obj, value) {
  if (!obj) return undefined;
  if (obj[value] !== undefined) return obj[value];
  const hit = Object.keys(obj).find(k => Math.abs(parseFloat(k) - value) < 1e-9);
  return hit === undefined ? undefined : obj[hit];
}

function fmtNum(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000) return v.toFixed(0);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(a < 3 ? 2 : 1);
  // Two decimals when that is exact (0.50), three only when needed (0.025):
  // a five-character label runs into the axis title.
  if (a >= 0.01) return Math.abs(v * 100 - Math.round(v * 100)) < 1e-6 ? v.toFixed(2) : v.toFixed(3);
  return v.toExponential(1);
}

/**
 * drawChart(canvas, {
 *   series: [{ label, points: [[x,y],...], color?, dashed?, markers?, barWidth?,
 *              legend?, legendColor? }],
 *   xLabel, yLabel, yZero (bool), bands: [{from,to,label}]
 * })
 * dashed is true or a dash pattern ([2, 3] is dotted). legend: false keeps a
 * series out of the legend, so several curves can share one entry, which then
 * takes its colour from legendColor.
 */
const dashOf = s => s.dashed ? (Array.isArray(s.dashed) ? s.dashed : [5, 4]) : [];

function drawChart(canvas, opts) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 400;
  // Remember the intended CSS height: setting canvas.height writes the
  // attribute, so reading it back after a draw returns the device-pixel value
  // and the canvas would double in size on every redraw.
  if (!canvas.dataset.cssHeight) {
    canvas.dataset.cssHeight = canvas.getAttribute('height') || '220';
  }
  const cssH = parseInt(canvas.dataset.cssHeight, 10);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = cssH + 'px';
  canvas.style.width = '100%';

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const series = (opts.series || []).filter(s => s.points && s.points.length);
  const inLegend = series.filter(s => s.legend !== false);
  const legend = inLegend.length > 1;
  const padL = 58, padR = 12, padT = opts.title ? 24 : 12;

  // Legend entries go on as many lines as the width needs: one long line
  // would run off the right edge of a narrow chart.
  const LEGEND_LINE = 16;
  const place = [];               // [x, line] per series in the legend
  let lines = 0;
  if (legend) {
    ctx.font = '11px "Avenir Next", system-ui, sans-serif';
    let lx = padL;
    lines = 1;
    series.forEach((s, i) => {
      if (s.legend === false) return;
      const w = 18 + ctx.measureText(s.label || `serie ${i + 1}`).width;
      if (lx > padL && lx + w > cssW - padR) { lx = padL; lines += 1; }
      place[i] = [lx, lines - 1];
      lx += w + 16;
    });
  }
  const padB = 42 + lines * LEGEND_LINE;
  const W = cssW - padL - padR;
  const H = cssH - padT - padB;

  canvas.chart = null;            // what the pointer reads, set once the chart is drawn
  if (!series.length || W <= 0 || H <= 0) {
    ctx.fillStyle = '#9db1bf';
    ctx.font = '13px "Avenir Next", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(opts.empty || 'Ingen data', cssW / 2, cssH / 2);
    return;
  }

  let xs = [], ys = [];
  series.forEach(s => s.points.forEach(p => {
    if (Number.isFinite(p[0]) && Number.isFinite(p[1])) {
      // a bar reaches half its width either side of its x
      const h = (s.barWidth || 0) / 2;
      xs.push(p[0] - h, p[0] + h); ys.push(p[1]);
    }
  }));
  if (!xs.length) return;

  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  if (opts.yZero) yMin = Math.min(0, yMin);
  if (xMax === xMin) { xMax = xMin + 1; }
  if (yMax === yMin) { yMax = yMin + (Math.abs(yMin) || 1) * 0.1; }
  const yPad = (yMax - yMin) * 0.08;
  yMin -= yPad; yMax += yPad;
  if (opts.yZero && yMin > 0) yMin = 0;

  const X = v => padL + (v - xMin) / (xMax - xMin) * W;
  const Y = v => padT + H - (v - yMin) / (yMax - yMin) * H;

  // shaded bands (e.g. the generator's efficiency sweet spot)
  (opts.bands || []).forEach(b => {
    ctx.fillStyle = b.color || 'rgba(116,191,232,0.10)';
    const x0 = X(Math.max(b.from, xMin)), x1 = X(Math.min(b.to, xMax));
    ctx.fillRect(x0, padT, Math.max(x1 - x0, 0), H);
  });

  // grid + ticks
  ctx.font = '11px "Avenir Next", system-ui, sans-serif';
  ctx.strokeStyle = '#1f3443';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#9db1bf';

  const yStep = niceStep(yMax - yMin, 5);
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = Math.ceil(yMin / yStep) * yStep; v <= yMax; v += yStep) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + W, y); ctx.stroke();
    ctx.fillText(fmtNum(v), padL - 8, y);
  }

  const xStep = niceStep(xMax - xMin, 6);
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let v = Math.ceil(xMin / xStep) * xStep; v <= xMax; v += xStep) {
    const x = Math.round(X(v)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + H); ctx.stroke();
    ctx.fillText(fmtNum(v), x, padT + H + 6);
  }

  // axes
  ctx.strokeStyle = '#3a5568';
  ctx.beginPath();
  ctx.moveTo(padL + 0.5, padT); ctx.lineTo(padL + 0.5, padT + H + 0.5);
  ctx.lineTo(padL + W, padT + H + 0.5); ctx.stroke();

  // series
  series.forEach((s, i) => {
    const color = s.color || CHART_COLORS[i % CHART_COLORS.length];
    const pts = s.points.filter(p => Number.isFinite(p[0]) && Number.isFinite(p[1]));
    // barWidth: one bar per point, in x units (e.g. energy per 1 m/s of wind)
    if (s.barWidth) {
      ctx.fillStyle = color;
      const y0 = Y(Math.max(yMin, 0));
      pts.forEach(p => {
        const x0 = X(p[0] - s.barWidth / 2), x1 = X(p[0] + s.barWidth / 2);
        ctx.fillRect(x0 + 1, Math.min(Y(p[1]), y0), Math.max(x1 - x0 - 2, 1), Math.abs(y0 - Y(p[1])));
      });
      return;
    }
    // pointsOnly: loose points that do not form a curve (e.g. the operating
    // points), so connecting them would invent a relationship that is not there.
    if (!s.pointsOnly) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(dashOf(s));
      ctx.beginPath();
      pts.forEach((p, j) => j ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (s.markers !== false) {
      const r = s.markerRadius || 2.5;
      ctx.fillStyle = color;
      ctx.strokeStyle = '#0b1721';
      ctx.lineWidth = 1.5;
      pts.forEach(p => {
        ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), r, 0, Math.PI * 2); ctx.fill();
        if (s.pointsOnly) ctx.stroke();
      });
    }
  });

  canvas.chart = { series, X, Y, padL, padT, W, H, xLabel: opts.xLabel || '',
                   picture: null };
  listenToPointer(canvas);

  // labels
  ctx.fillStyle = '#b4c5d0';
  ctx.font = '12px "Avenir Next", system-ui, sans-serif';
  if (opts.xLabel) {
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(opts.xLabel, padL + W / 2, cssH - 4 - lines * LEGEND_LINE);
  }
  if (opts.yLabel) {
    ctx.save();
    ctx.translate(8, padT + H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(opts.yLabel, 0, 0);
    ctx.restore();
  }
  if (opts.title) {
    ctx.fillStyle = '#e9f1f5';
    ctx.font = '600 13px "Avenir Next", system-ui, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(opts.title, padL, 2);
  }

  // legend
  if (legend) {
    ctx.font = '11px "Avenir Next", system-ui, sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    series.forEach((s, i) => {
      if (s.legend === false) return;
      let [lx, line] = place[i];
      const ly = cssH - 12 - (lines - 1 - line) * LEGEND_LINE;
      const color = s.legendColor || s.color || CHART_COLORS[i % CHART_COLORS.length];
      ctx.fillStyle = color;
      if (s.pointsOnly) {
        ctx.beginPath();
        ctx.arc(lx + 7, ly - 3, s.markerRadius || 2.5, 0, Math.PI * 2);
        ctx.fill();
      } else if (s.dashed) {
        // a dashed curve gets a dashed sample, or it looks like a solid one
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash(Array.isArray(s.dashed) ? s.dashed : [4, 2]);
        ctx.beginPath(); ctx.moveTo(lx, ly - 2.5); ctx.lineTo(lx + 14, ly - 2.5); ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.fillRect(lx, ly - 4, 14, 3);
      }
      lx += 18;
      ctx.fillStyle = '#b4c5d0';
      const label = s.label || `serie ${i + 1}`;
      ctx.fillText(label, lx, ly - 2);
    });
  }
}

/* ------------------------------------------------------- reading off values */

let chartTip = null;

function hideTip(canvas) {
  if (chartTip) chartTip.hidden = true;
  const c = canvas.chart;
  if (c && c.picture) {
    const ctx = canvas.getContext('2d');
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.putImageData(c.picture, 0, 0); ctx.restore();
    c.picture = null;
  }
}

/* A line at the nearest x with every named series' value there. The numbers
   are also in the tables under the charts. */
function listenToPointer(canvas) {
  if (canvas.dataset.listens) return;
  canvas.dataset.listens = '1';
  canvas.addEventListener('pointerleave', () => hideTip(canvas));
  canvas.addEventListener('pointermove', e => {
    hideTip(canvas);
    const c = canvas.chart;
    if (!c) return;
    const box = canvas.getBoundingClientRect(), px = e.clientX - box.left;
    if (px < c.padL - 6 || px > c.padL + c.W + 6) return;
    const named = c.series.filter(s => s.legend !== false);
    const near = s => s.points.reduce((a, b) => Math.abs(c.X(b[0]) - px) < Math.abs(c.X(a[0]) - px) ? b : a);
    const all = named.map(s => ({ s, p: near(s) }));
    const x = all.reduce((a, b) => Math.abs(c.X(b.p[0]) - px) < Math.abs(c.X(a.p[0]) - px) ? b : a).p[0];
    // a series is listed where it has a point close to the line
    const rows = all.map(r => ({ s: r.s, p: r.s.points.reduce((a, b) => Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a) }))
      .filter(r => Math.abs(c.X(r.p[0]) - c.X(x)) < 12);
    const ctx = canvas.getContext('2d');
    c.picture = ctx.getImageData(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#9db1bf'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(c.X(x), c.padT); ctx.lineTo(c.X(x), c.padT + c.H); ctx.stroke();
    if (!chartTip) {
      chartTip = document.createElement('div');
      chartTip.className = 'tooltip';
      document.body.append(chartTip);
    }
    chartTip.replaceChildren();
    const line = (value, label, color) => {
      const d = document.createElement('div');
      if (color) { const k = document.createElement('i'); k.style.background = color; d.append(k); }
      const b = document.createElement('b'); b.textContent = value;
      d.append(b, label); chartTip.append(d);
    };
    line(fmtNum(x), c.xLabel);
    rows.forEach(r => {
      const color = r.s.color || CHART_COLORS[c.series.indexOf(r.s) % CHART_COLORS.length];
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(c.X(r.p[0]), c.Y(r.p[1]), 4, 0, Math.PI * 2); ctx.fill();
      line(fmtNum(r.p[1]), r.s.label || '', color);
    });
    chartTip.hidden = false;
    const w = chartTip.offsetWidth, flip = e.clientX + w + 24 > innerWidth;
    chartTip.style.left = (flip ? e.clientX - w - 14 : e.clientX + 14) + 'px';
    chartTip.style.top = Math.max(8, Math.min(e.clientY + 14, innerHeight - chartTip.offsetHeight - 8)) + 'px';
  });
}
