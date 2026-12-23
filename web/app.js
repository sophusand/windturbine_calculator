/* Wind Turbine Designer -- UI logic */

/* scale: what the slider value is multiplied by for display (m -> mm, ratio -> %). */
const SLIDERS = {
  blade_length: { dec: 2 }, hub_radius: { dec: 3 }, blades: { dec: 0 },
  design_tsr: { dec: 1 },
  shape_root: { dec: 1, scale: 100 }, shape_tip: { dec: 1, scale: 100 },
  design_alpha: { dec: 1 }, chord_max: { dec: 0, scale: 1000 },
  gear_ratio: { dec: 2, group: 'drivetrain' }, load_ohm: { dec: 1, group: 'drivetrain' },
  sections: { dec: 0 },
  tip_length: { dec: 0, scale: 1000 }, tip_sweep: { dec: 0, scale: 1000 },
};
const GEN_FIELDS = ['ke', 'v_drop', 'r0', 'r1', 'friction0', 'friction1', 'max_current', 'tested_rpm'];
// what the form shows of the design and the drivetrain; the rest lives in `extra`
const FORM_DESIGN = Object.keys(SLIDERS).filter(k => !SLIDERS[k].group).concat(['family', 'flow', 'tip_shape']);
const FORM_DRIVE = ['gear_ratio', 'load_ohm', 'gear_efficiency'];

let options = null;
let defaults = null;
let lastAnalysis = null;
let lastGeometry = null;
let bladeView = null;
let build = null;         // what Fusion shall make (core/parts.py), lengths in m
let lastParts = null;     // what the server says about it
let lastEnergy = null;
let lastTuning = null;
let lastBody = null;      // what the shown analysis was computed with
let lastExport = '';      // the design in the newest export, as JSON
let busy = false;
let geomTimer = null;
let geometrySeq = 0;
let energyTimer = null;
let energySeq = 0;
// Values from an opened design that have no slider (trailing edge, air density,
// bearing friction). Kept so the analysis uses them and saving keeps them.
let extra = { design: {}, drivetrain: {} };
// measured on the real turbine: complete rows only, as {wind, power, current?}
let measurements = [];
let defaultSource = '';
let localTimer = null;

const $ = id => document.getElementById(id);
const api = async (path, body) => {
  const res = await fetch(path, body
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
    : {});
  return res.json();
};
const fix = (v, d) => (v === null || v === undefined || !Number.isFinite(v)) ? '—' : v.toFixed(d);
const esc = s => String(s).replace(/[&<>"']/g, c =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

/* ------------------------------------------------------------ state <-> form */

function designFromForm() {
  return Object.assign({}, extra.design, {
    blade_length: +$('blade_length').value,
    hub_radius: +$('hub_radius').value,
    blades: +$('blades').value,
    design_tsr: +$('design_tsr').value,
    family: $('family').value,
    shape_root: +$('shape_root').value,
    shape_tip: +$('shape_tip').value,
    design_alpha: +$('design_alpha').value,
    chord_max: +$('chord_max').value,
    sections: +$('sections').value,
    flow: $('flow').value,
    tip_shape: $('tip_shape').value,
    tip_length: +$('tip_length').value,
    tip_sweep: +$('tip_sweep').value,
  });
}

function generatorFromForm() {
  const g = Object.assign({}, defaults.generator);
  GEN_FIELDS.forEach(f => { g[f] = +$(f).value; });
  return g;
}

function drivetrainFromForm() {
  return Object.assign({}, defaults.drivetrain, extra.drivetrain, {
    gear_ratio: +$('gear_ratio').value,
    load_ohm: +$('load_ohm').value,
    gear_efficiency: +$('gear_efficiency').value,
  });
}

function payload() {
  return { design: designFromForm(), generator: generatorFromForm(), drivetrain: drivetrainFromForm() };
}

const usesClubHub = d => Math.abs(d.hub_radius - options.hub.root / 1000) < 5e-4;

/* The choices for Fusion on the form, from `build`. */
function showBuild() {
  const mm = v => +(v * 1000).toFixed(2);
  $('b_split').checked = build.split;
  $('b_rotor').checked = build.rotor;
  $('b_cut').value = build.cut_at ? mm(build.cut_at) : '';
  $('b_pin').value = mm(build.pin);
  $('b_depth').value = mm(build.pin_depth);
  $('b_shaft').value = mm(build.shaft);
}

function readBuild() {
  // an empty field is 0: the middle for the cut, and refused by the server for the rest
  const m = id => (parseFloat($(id).value) || 0) / 1000;
  build = { hub: build.hub, split: $('b_split').checked, rotor: $('b_rotor').checked,
            cut_at: m('b_cut'), pin: m('b_pin'), pin_depth: m('b_depth'), shaft: m('b_shaft') };
}

function renderParts() {
  const out = $('build-out'), p = lastParts;
  $('split-controls').hidden = !build.split;
  $('shaft-row').hidden = !build.hub;
  $('build-measures').hidden = !build.split && !build.hub;
  if (p && p.problem) $('build-measures').open = true;       // the measure to change is in there
  out.className = p && !p.problem ? 'derived' : 'warn';
  out.innerHTML = !p ? 'The app must be restarted: close the terminal window, double-click start.command, and reload this page.'
    : p.problem ? esc(p.problem)
    : `<b>YBlade makes:</b><ul>${p.lines.map(l => `<li>${esc(l)}</li>`).join('')}</ul>`;
  $('btn-export').disabled = !p || !!p.problem;
}

/* Every blade is made for the club's hub ("Wing Grabber"), so the radius is fixed.
   Returns whether the design had another one. */
function useClubHub() {
  const other = !usesClubHub(designFromForm());
  $('hub_radius').value = options.hub.root / 1000;
  showSlider('hub_radius');
  build.hub = true;
  return other;
}

function familyInfo() {
  return options.families.find(f => f.key === $('family').value);
}

function showSlider(id) {
  const cfg = SLIDERS[id];
  $(id + '_v').textContent = (+$(id).value * (cfg.scale || 1)).toFixed(cfg.dec);
}

function setFamilyLimits() {
  const f = familyInfo();
  if (f.shape_is_thickness) {
    $('shape_root').max = f.shape_max;
    $('shape_tip').min = f.shape_min;
  }
}

/* A new family starts from its own thicknesses: SG6043 and E387 are thinner
   sections than NACA 44xx, and their sliders reach down to 8 %. */
function applyFamily() {
  const f = familyInfo();
  setFamilyLimits();
  if (f.shape_is_thickness) {
    ['shape_root', 'shape_tip'].forEach(id => {
      $(id).value = f[id];
      $(id + '_v').textContent = (+$(id).value * 100).toFixed(SLIDERS[id].dec);
    });
  }
  refreshGeometry();
}

/* ----------------------------------------------------------------- job polling */

function showProgress(on, text) {
  $('progress-bar').hidden = !on;
  if (text) $('progress-text').textContent = text;
  if (!on) $('progress-fill').style.width = '0%';
}

async function runJob(path, body, onProgress) {
  const start = await api(path, body);
  if (start.error) throw new Error(start.error);
  const jid = start.job;
  for (;;) {
    await new Promise(r => setTimeout(r, 300));
    const job = await api('/api/job/' + jid);
    if (job.error && !job.state) throw new Error(job.error);
    if (onProgress) onProgress(job.progress || 0, job.message || '');
    if (job.state === 'done') return job.result;
    if (job.state === 'error') throw new Error(job.error);
  }
}

/* ------------------------------------------------------------ the five steps */

/* Whether the results on screen belong to what the sliders say now. */
const analysisIsCurrent = () => !!lastBody && JSON.stringify(lastBody) === JSON.stringify(payload());

function updateSteps() {
  const d = designFromForm();
  const set = (step, text, state) => {
    const b = document.querySelector(`#steps [data-step=${step}]`);
    b.querySelector('small').textContent = text;
    b.className = state || '';
  };
  set('rotor', `${(d.blade_length * 100).toFixed(0)} cm · ${d.blades} blades · TSR ${d.design_tsr.toFixed(1)}`);
  set('blade', `${familyInfo().label.replace(/\s*\(.*\)\s*$/, '')} · ${d.design_alpha.toFixed(1)}°`);
  set('tip', options.tips[d.tip_shape].short);
  const current = analysisIsCurrent();
  if (!lastAnalysis || !current) set('check', 'calculating...');
  else {
    const open = lastAnalysis.checks.filter(c => c.state !== 'ok').length;
    set('check', open ? `${open} thing${open === 1 ? '' : 's'} to look at` : 'everything is fine', open ? 'stale' : 'done');
  }
  const exported = lastExport === JSON.stringify([d, build]);
  set('export', exported ? 'saved in exports/' : lastExport ? 'changed since the export' : 'to Fusion 360',
      exported ? 'done' : lastExport ? 'stale' : '');
  updateStrip();
  renderReady(current);
  if (lastAnalysis) {
    $('checks-note').innerHTML = current ? 'Go through the list before you export and print.'
      : '<b>You have changed something.</b> The list is updated in a moment.';
  }
}

/* The same list in short, next to the export button. */
function renderReady(current) {
  const open = current ? lastAnalysis.checks.filter(c => c.state !== 'ok') : [];
  $('export-ready').innerHTML = !current ? '<p class="derived">Calculating the blade...</p>'
    : !open.length ? '<p class="derived">Everything on the list is fine.</p>'
    : `<p class="warn">Look at this before you print: ${open.map(c => esc(c.title.toLowerCase())).join(', ')}. ` +
      `The list is in step 4.</p>`;
}

function renderChecks(result) {
  const word = { ok: 'OK', warn: 'Look', bad: 'Fix' };
  $('checks-out').innerHTML = result.checks.map(c =>
    `<li><span class="badge ${c.state}">${word[c.state]}</span><b>${esc(c.title)}</b>` +
    `<span>${esc(c.text)}</span></li>`).join('');
}

/* --------------------------------------------------------------- blade shape */

async function refreshGeometry() {
  const d = designFromForm();
  updateSteps();
  document.querySelectorAll('#tip-cards button').forEach(b =>
    b.setAttribute('aria-pressed', b.dataset.tip === d.tip_shape));
  scheduleCompute();
  $('tip-controls').hidden = d.tip_shape === 'straight';
  $('tip-sweep-row').hidden = d.tip_shape !== 'swept';
  $('club-hub-note').textContent = `The Wing Grabber hub for ${d.blades} blades fits every blade length. ` +
    'Step 4 shows whether the foot can hold.';
  const R = d.hub_radius + d.blade_length;
  $('rotor-derived').innerHTML =
    `Rotor radius <b>${R.toFixed(2)} m</b> &middot; ` +
    `diameter <b>${(2 * R).toFixed(2)} m</b> &middot; ` +
    `swept area <b>${(Math.PI * R * R).toFixed(2)} m²</b>`;
  $('thickness-controls').hidden = !familyInfo().shape_is_thickness;

  const asked = ++geometrySeq;
  const g = await api('/api/geometry', { design: d, build });
  if (g.error || asked !== geometrySeq) return;      // a newer question is on its way
  lastGeometry = g;
  lastParts = g.parts || null;
  renderParts();
  bladeView.setSurface(g.surface, g.hub_radius, g.blades, build.shaft * 1000);
  bladeView.setCut(lastParts && lastParts.cut);
  drawGeometry(g);

  const t = g.tip, mm = v => (v * 1000).toFixed(0);
  $('tip-derived').innerHTML = t.shape === 'straight'
    ? 'The blade ends in a straight cut. Choose another shape to round it off.'
    : `The outer <b>${mm(t.length)} mm</b> are shaped` +
      (t.shape === 'swept' ? `, and the tip points <b>${mm(t.sweep)} mm</b> back` : '') +
      `. It ends <b>${mm(t.end_chord)} mm</b> wide and ${(t.end_thickness * 1000).toFixed(1)} mm thick.` +
      (t.length < d.tip_length - 1e-9 ? ' The length can be at most a quarter of the blade.' : '') +
      (t.shape === 'swept' && t.sweep < d.tip_sweep - 1e-9
        ? ' The sweep can be at most half the length, otherwise the print overhangs too much.' : '');

  const s = g.section;
  const margin = s.alpha_stall - d.design_alpha;
  $('section-derived').innerHTML =
    `At 75 % radius in ${g.design_wind.toFixed(0)} m/s (Re ${(s.reynolds / 1000).toFixed(0)},000): ` +
    `lift <b>${s.cl.toFixed(2)}</b>, glide ratio <b>${s.glide.toFixed(0)}</b>. ` +
    `The best possible is ${s.glide_best.toFixed(0)} at ${s.alpha_best.toFixed(1)}°. ` +
    `<b>${margin.toFixed(1)}°</b> to stall.`;
  // the slider moves in half degrees; the button is pointless once it is there
  $('btn-alpha-best').disabled = Math.abs(Math.round(s.alpha_best * 2) / 2 - d.design_alpha) < 1e-9;

  const step = Math.max(1, Math.round((g.radius.length - 1) / 8));
  let rows = '';
  for (let i = 0; i < g.radius.length; i += step) {
    rows += `<tr><td>${(g.radius[i] * 1000).toFixed(0)}</td>` +
            `<td>${(g.chord[i] * 1000).toFixed(1)}</td>` +
            `<td>${g.twist[i].toFixed(1)}</td>` +
            `<td>${(g.thickness[i] * 100).toFixed(1)}</td>` +
            `<td>${(g.thickness[i] * g.chord[i] * 1000).toFixed(1)}</td></tr>`;
  }
  $('blade-table-wrap').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>Radius <span class="u">(mm)</span></th>` +
    `<th>Chord <span class="u">(mm)</span></th><th>Twist <span class="u">(°)</span></th><th>Thickness <span class="u">(%)</span></th><th>Thickness <span class="u">(mm)</span></th>` +
    `</tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* Every chart again, at the width it has now: a canvas in a hidden step or tab
   has none, so this runs whenever one comes into view. */
function redrawAll() {
  if (lastGeometry) drawGeometry(lastGeometry);
  if (!lastAnalysis) return drawEmptyCharts();
  renderRotor(lastAnalysis);      // also the power chart
  renderTorque(lastAnalysis);
  drawMeasureChart(lastAnalysis);
  if (lastEnergy) renderEnergy(lastEnergy, lastAnalysis);
}

function drawGeometry(g) {
  drawChart($('chart-chord'), {
    title: 'Chord', series: [{ points: g.radius.map((r, i) => [r * 1000, g.chord[i] * 1000]) }],
    xLabel: 'radius (mm)', yLabel: 'chord (mm)', yZero: true,
  });
  drawChart($('chart-twist'), {
    title: 'Twist',
    series: [{ points: g.radius.map((r, i) => [r * 1000, g.twist[i]]), color: CHART_COLORS[1] }],
    xLabel: 'radius (mm)', yLabel: 'twist (°)',
  });
}

/* ------------------------------------------------------------------- results */

/* One colour per wind speed, so the reference's dashed curve for a wind has
   the same colour as the solid one. */
function windColors(...charts) {
  const winds = [...new Set(charts.flatMap(c => Object.keys(c || {})))].sort((a, b) => +a - +b);
  return Object.fromEntries(winds.map((v, i) => [v, CHART_COLORS[i % CHART_COLORS.length]]));
}

/* The reference's curves: dashed, without markers, and one legend entry for all of them. */
function refSeries(list) {
  return list.filter(s => s.points.length).map((s, i) => Object.assign(
    { dashed: true, markers: false },
    i ? { legend: false } : { label: 'reference (dashed)', legendColor: REF_INK }, s));
}

function renderRotor(result) {
  const cp = result.chart.cp;
  const refCp = reference ? reference.result.chart.cp : null;
  const color = windColors(cp, refCp);
  const byWind = c => Object.keys(c).sort((a, b) => +a - +b);
  drawChart($('chart-cp'), {
    title: 'Efficiency against tip speed ratio',
    series: byWind(cp).map(v => ({ label: `${v} m/s`, points: cp[v], markers: false, color: color[v] }))
      .concat(refCp ? refSeries(byWind(refCp).map(v => ({ points: refCp[v], color: color[v] }))) : []),
    xLabel: 'TSR', yLabel: 'Cp', yZero: true,
  });

  drawPowerChart(result);

  const body = result.rotor.map(r =>
    `<tr><td>${r.wind.toFixed(1)}</td><td>${r.tsr_best.toFixed(1)}</td>` +
    `<td>${r.rpm_best.toFixed(0)}</td><td>${r.cp_max.toFixed(3)}</td>` +
    `<td>${r.power_max.toFixed(1)}</td><td>${(r.static_torque * 1000).toFixed(0)}</td></tr>`).join('');
  $('perf-table').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>Wind <span class="u">(m/s)</span></th><th>Best TSR</th>` +
    `<th>Rotor <span class="u">(rpm)</span></th><th>Cp</th><th>Power <span class="u">(W)</span></th><th>Starting torque <span class="u">(mNm)</span></th>` +
    `</tr></thead><tbody>${body}</tbody></table></div>`;
}

/* Also redrawn when the measurements change, which needs no new analysis. */
function drawPowerChart(result) {
  const rotorPts = r => r.rotor.filter(o => o.wind <= 8).map(o => [o.wind, o.power_max]);
  // what the turbine delivers from rest, as the energy box counts it
  const elecPts = r => r.operating.filter(o => o.ok && o.wind <= 8)
    .map(o => [o.wind, o.delivered_power !== undefined ? o.delivered_power : o.power]);
  const ref = reference ? reference.result : null;
  drawChart($('chart-power'), {
    title: 'Power',
    series: [
      { label: 'the rotor can give', points: rotorPts(result), color: CHART_COLORS[0] },
      { label: 'electrical output', points: elecPts(result), color: CHART_COLORS[1] },
      { label: 'measured', points: measurements.map(m => [m.wind, m.power]), color: MEASURED_COLOR,
        pointsOnly: true, markerRadius: 4.5 },
    ].concat(ref ? refSeries([{ points: rotorPts(ref), color: CHART_COLORS[0] },
                              { points: elecPts(ref), color: CHART_COLORS[1] }]) : []),
    xLabel: 'wind speed (m/s)', yLabel: 'power (W)', yZero: true,
  });
}

function interpAt(curve, x) {
  for (let i = 1; i < curve.length; i++) {
    if (x <= curve[i][0]) {
      const f = (x - curve[i - 1][0]) / (curve[i][0] - curve[i - 1][0]);
      return curve[i - 1][1] + f * (curve[i][1] - curve[i - 1][1]);
    }
  }
  return null;
}

function renderTorque(result) {
  const curves = result.chart.torque;
  const ref = reference ? reference.result.chart : null;
  const color = windColors(curves, ref && ref.torque);
  const speeds = Object.keys(curves).sort((a, b) => +a - +b);
  // out to where the faster of the two runs free, so neither is cut short
  const xMax = Math.max(...result.chart.load_line.map(p => p[0]),
                        ...(ref ? ref.load_line.map(p => p[0]) : []));
  const series = speeds.map(v => ({
    label: `${v} m/s`, points: curves[v].filter(p => p[0] <= xMax), markers: false, color: color[v],
  }));
  series.push({ label: 'gear + generator + load', points: result.chart.load_line,
                color: '#9db1bf', dashed: true, markers: false });
  if (ref) {
    const refSpeeds = Object.keys(ref.torque).sort((a, b) => +a - +b);
    series.push(...refSeries(refSpeeds.map(v => (
      { points: ref.torque[v].filter(p => p[0] <= xMax), color: color[v] }))));
    // the reference's own gear and load, dotted, so it is not taken for this one's
    if (!sameCurve(ref.load_line, result.chart.load_line)) {
      series.push({ points: ref.load_line, color: '#6f8797', dashed: [2, 3], markers: false,
                    legend: false });
    }
  }
  // mark where each wind speed settles
  const pts = result.operating
    .filter(o => o.ok && byNumericKey(curves, o.wind))
    .map(o => [o.rotor_rpm, interpAt(byNumericKey(curves, o.wind), o.rotor_rpm)])
    .filter(p => p[1] !== null);
  if (pts.length) series.push({ label: 'operating point', points: pts, color: '#f3f6f7',
                                pointsOnly: true, markerRadius: 5 });
  drawChart($('chart-torque'), {
    title: 'Rotor torque against speed',
    series, xLabel: 'rotor (rpm)', yLabel: 'torque (Nm)', yZero: true,
  });
}

function renderGenerator(result, gen) {
  const ops = result.operating;
  const limit = result.limits.tip_speed;
  const pick = ops.find(o => o.ok && o.wind === 6) || ops.find(o => o.ok);
  const start = result.start;

  let stats = '';
  if (pick) {
    stats += `<div class="stat"><div class="k">At ${pick.wind.toFixed(0)} m/s</div>` +
             `<div class="v">${pick.power.toFixed(1)} W</div>` +
             `<div class="x">${pick.current.toFixed(2)} A &middot; ${pick.voltage.toFixed(1)} V</div></div>`;
    stats += `<div class="stat"><div class="k">Generator</div>` +
             `<div class="v">${pick.gen_rpm.toFixed(0)}</div>` +
             `<div class="x">rpm &middot; rotor ${pick.rotor_rpm.toFixed(0)}</div></div>`;
  }
  stats += `<div class="stat"><div class="k">Starts by itself from</div><div class="v">` +
           (start.wind ? start.wind.toFixed(1) + ' m/s' : '—') + `</div>` +
           `<div class="x">needs ${(start.torque_needed * 1000).toFixed(0)} mNm at the rotor</div></div>`;
  const bl = result.best_load.find(b => b.wind === 6) || result.best_load[0];
  if (bl) {
    stats += `<div class="stat"><div class="k">Best resistance at ${bl.wind.toFixed(0)} m/s</div>` +
             `<div class="v">${bl.load_ohm.toFixed(0)} Ω</div>` +
             `<div class="x">${bl.power.toFixed(1)} W at ${bl.current.toFixed(2)} A</div></div>`;
  }
  // filled in by renderEnergy, which also runs on its own when the mean wind moves
  stats += `<div class="stat" id="stat-energy"><div class="k">Energy per year</div><div class="v">—</div></div>`;
  $('gen-summary').innerHTML = `<div class="summary-grid">${stats}</div>`;

  const body = ops.map(o => {
    if (!o.ok) {
      return `<tr><td>${o.wind.toFixed(1)}</td><td colspan="7" class="placeholder">` +
             `no steady running: the wind is too light for this load</td></tr>`;
    }
    const state = !o.starts ? ' <span class="badge warn">push</span>'
      : o.trapped ? ' <span class="badge warn">stuck</span>' : '';
    return `<tr><td>${o.wind.toFixed(1)}${state}</td>` +
           `<td>${o.rotor_rpm.toFixed(0)}</td><td>${o.tsr.toFixed(1)}</td>` +
           `<td class="${o.beyond_tested ? 'bad' : ''}">${o.gen_rpm.toFixed(0)}</td>` +
           `<td class="${o.over_current ? 'bad' : ''}">${o.current.toFixed(2)}</td>` +
           `<td>${o.voltage.toFixed(1)}</td><td>${o.power.toFixed(1)}</td>` +
           `<td class="${o.tip_speed > limit ? 'bad' : ''}">${o.tip_speed.toFixed(0)}</td></tr>`;
  }).join('');

  let notes = '';
  if (ops.some(o => o.ok && !o.starts)) {
    notes += `<p class="warn"><b>Push:</b> in that wind the rotor cannot overcome the friction ` +
             `in the gear and generator from standstill by itself, but it keeps running ` +
             `once a gust or a push has started it.</p>`;
  }
  if (ops.some(o => o.ok && o.trapped)) {
    notes += `<p class="warn"><b>Stuck:</b> with the load connected the rotor is held ` +
             `at a low speed where the blades are stalled. Connect the load once ` +
             `it is up to speed, or use a higher resistance.</p>`;
  }
  if (ops.some(o => o.ok && o.over_current)) {
    notes += `<p class="warn">A red current is above ${gen.max_current.toFixed(1)} A, more than ` +
             `the generator has been tested with. Use a higher resistance in that wind.</p>`;
  }
  if (ops.some(o => o.ok && o.beyond_tested)) {
    notes += `<p class="warn">Red generator speeds are above the ` +
             `${gen.tested_rpm.toFixed(0)} rpm it was measured at. The numbers there are extrapolated ` +
             `from the measurements, not measured.</p>`;
  }
  $('gen-table').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>Wind <span class="u">(m/s)</span></th><th>Rotor <span class="u">(rpm)</span></th>` +
    `<th>TSR</th><th>Generator <span class="u">(rpm)</span></th><th>Current <span class="u">(A)</span></th><th>Voltage <span class="u">(V)</span></th>` +
    `<th>Power <span class="u">(W)</span></th><th>Tip <span class="u">(m/s)</span></th></tr></thead><tbody>${body}</tbody></table></div>` +
    notes;
}

/* ------------------------------------------------------------ energy per year */

/* The BEM is done once per analysis; the year's energy only needs the power
   curve and the mean wind, so the slider asks the server for just that. */
async function updateEnergy() {
  if (!lastAnalysis) return;
  const seq = ++energySeq;
  const e = await api('/api/energy', { power_curve: lastAnalysis.power_curve,
                                       mean_wind: +$('mean_wind').value,
                                       stop_wind: lastAnalysis.cutout.wind });
  if (seq !== energySeq) return;  // the slider has moved on since
  if (e.error) {
    $('energy-out').hidden = false;
    $('energy-warn').innerHTML = `<p class="warn">${esc(e.error)}</p>`;
    return;
  }
  lastEnergy = e;
  updateStrip();
  renderEnergy(e, lastAnalysis);
  if (reference) renderReference();
}

function renderEnergy(e, result) {
  const kwh = e.kwh_year;
  const hours = n => Math.round(n).toLocaleString('en-GB');
  $('stat-energy').innerHTML =
    `<div class="k">Energy per year at ${e.mean_wind.toFixed(1)} m/s</div>` +
    `<div class="v">${fix(kwh, kwh < 10 ? 1 : 0)} kWh</div>` +
    `<div class="x">average power ${fix(e.mean_power, 1)} W</div>`;

  $('energy-out').hidden = false;
  const byCurrent = result.cutout.reason === 'current';
  $('energy-note').innerHTML =
    `The wind follows a Rayleigh distribution with an average of ${e.mean_wind.toFixed(1)} m/s. ` +
    `Between the wind speeds in the table the power is read off a straight line. Only the power ` +
    `the turbine reaches by itself from standstill counts: in wind where it does not start by itself it gives ` +
    `0. The turbine then produces for about ${hours(e.hours_producing)} hours a year. ` +
    (byCurrent
      ? `<b>From ${e.stop_wind.toFixed(1)} m/s the turbine counts as stopped</b>, because the current there ` +
        `reaches ${(+$('max_current').value).toFixed(1)} A, more than the generator has been tested with. `
      : `<b>Above ${e.stop_wind.toFixed(0)} m/s the turbine counts as stopped</b>: stop it in strong wind. `) +
    `That wind gives no energy (about ${hours(e.hours_stopped)} hours a year). ` +
    `The real turbine probably gives 10–25 % less.`;
  drawChart($('chart-energy'), {
    title: 'Energy per year by wind speed',
    series: [{ label: 'kWh/year', points: e.bins.map(b => [b.wind, b.kwh]), barWidth: 1 }],
    xLabel: 'wind speed (m/s)', yLabel: 'energy (kWh/year)', yZero: true,
  });
  $('energy-warn').innerHTML = byCurrent
    ? `<p class="warn">The current limit costs energy: a higher resistance or a lower gear keeps ` +
      `the current down, so the turbine can run in stronger wind. "Find the best gear and resistance" tries it.</p>`
    : '';
}

function renderStructure(result) {
  const cases = result.structure || [];
  if (!cases.length) { $('structure-out').innerHTML = '<p class="placeholder">No data.</p>'; return; }
  const limit = result.limits.tip_speed;
  let html = '';
  cases.forEach(s => {
    const sf = s.safety_factor;
    const badge = sf === null ? '' : sf >= 4 ? '<span class="badge ok">good margin</span>'
      : sf >= 2 ? '<span class="badge warn">acceptable</span>'
      : '<span class="badge bad">too low</span>';
    const fast = s.tip_speed > limit;
    html +=
      `<p class="note" style="margin-top:10px"><strong>${s.case === 'loaded' ? 'With the load' : 'Without the load (runaway)'}` +
      ` at ${s.wind.toFixed(0)} m/s</strong> &middot; ${s.rpm.toFixed(0)} rpm ${badge}</p>` +
      `<div class="summary-grid">` +
      `<div class="stat"><div class="k">Tip speed</div>` +
      `<div class="v" style="${fast ? 'color:var(--bad)' : ''}">${s.tip_speed.toFixed(0)} m/s</div>` +
      `<div class="x">${(s.tip_speed * 3.6).toFixed(0)} km/h</div></div>` +
      `<div class="stat"><div class="k">Largest stress</div><div class="v">${s.max_stress.toFixed(1)} MPa</div>` +
      `<div class="x">safety factor ${fix(sf, 1)}</div></div>` +
      `<div class="stat"><div class="k">Pull at the blade root</div><div class="v">${s.root_pull.toFixed(0)} N</div>` +
      `<div class="x">blade of ${(s.blade_mass * 1000).toFixed(0)} g</div></div>` +
      `<div class="stat"><div class="k">The tip bends at most</div><div class="v">${(s.tip_deflection * 1000).toFixed(0)} mm</div>` +
      `<div class="x">towards the tower</div></div>` +
      `</div>`;
  });
  html += `<p class="note" style="margin-top:12px">Calculated for PETG printed standing up ` +
          `(the layers across the blade), 4 walls and about 25 % infill. The pull at the blade root is ` +
          `what the hub's fastening must be able to hold.</p>`;
  if (cases.some(s => s.tip_speed > limit)) {
    html += `<p class="warn">Always keep the load connected, and stop the turbine in strong wind. ` +
            `Without the load only the friction brakes the rotor, and the tips ` +
            `reach dangerous speeds.</p>`;
  }
  $('structure-out').innerHTML = html;
}

/* ------------------------------------------- measured on the real turbine */

const MEASURED_COLOR = '#f3f6f7';
const MEASURE_KEYS = ['wind', 'power', 'current'];
let measureRows = [];      // the table as typed, so a half-written row stays put
let lastMeasured = null;
let measureTimer = null;
let measureSeq = 0;

/* A Danish keyboard gives "6,5": both that and "6.5" are read. Empty is null,
   anything else that is not a number is NaN. */
function parseNum(text) {
  const t = String(text === undefined || text === null ? '' : text).trim().replace(',', '.');
  if (t === '') return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : NaN;
}

/* Which fields of a row are wrong, and the measurement it gives when it is complete. */
function readRow(r) {
  const wind = parseNum(r.wind), power = parseNum(r.power), current = parseNum(r.current);
  const bad = { wind: wind !== null && !(wind > 0), power: power !== null && !(power >= 0),
                current: current !== null && !(current >= 0) };
  if (wind === null || power === null || bad.wind || bad.power || bad.current) return { bad, m: null };
  return { bad, m: current === null ? { wind, power } : { wind, power, current } };
}

const blankRow = () => ({ wind: '', power: '', current: '' });

/* From an opened design or this browser's storage: anything that is not a
   complete measurement is dropped, the same as the server does when saving. */
function setMeasurements(list) {
  measureRows = (Array.isArray(list) ? list : [])
    .filter(m => m && typeof m === 'object')
    .map(m => ({ wind: m.wind ?? '', power: m.power ?? '', current: m.current ?? '' }))
    .map(r => { MEASURE_KEYS.forEach(k => { r[k] = String(r[k]); }); return r; })
    .filter(r => readRow(r).m);
  if (!measureRows.length) measureRows.push(blankRow());
  measurements = measureRows.map(r => readRow(r).m).filter(Boolean);
  lastMeasured = null;
  renderMeasureRows();
  updateMeasured();
}

function renderMeasureRows() {
  const cell = (r, i, k, ph) => {
    const bad = readRow(r).bad[k];
    return `<td><input type="text" inputmode="decimal" autocomplete="off" data-i="${i}" data-k="${k}"` +
           ` value="${esc(r[k])}" placeholder="${ph}"${bad ? ' class="bad"' : ''}></td>`;
  };
  $('measure-rows').innerHTML = measureRows.map((r, i) =>
    `<tr>${cell(r, i, 'wind', 'e.g. 5')}${cell(r, i, 'power', 'e.g. 7.5')}${cell(r, i, 'current', '')}` +
    `<td class="calc"></td><td class="calc"></td><td class="calc"></td>` +
    `<td><button class="remove" data-i="${i}" title="Remove the measurement">×</button></td></tr>`).join('');
  fillMeasured();
}

/* Something in the table changed: keep it, and compare again shortly. Bumping
   the counter here drops any answer that is already on its way for the old rows. */
function measurementsChanged() {
  measurements = measureRows.map(r => readRow(r).m).filter(Boolean);
  measureSeq++;
  clearTimeout(measureTimer);
  measureTimer = setTimeout(() => { saveLocal(); updateMeasured(); }, 150);
}

async function updateMeasured() {
  const seq = ++measureSeq;
  let res = null;
  if (lastAnalysis && measurements.length) {
    try {
      res = await api('/api/measured', { measurements, operating: lastAnalysis.operating });
    } catch (e) {
      res = { error: e.message };
    }
    if (seq !== measureSeq) return;   // the table has changed since
  }
  lastMeasured = res;
  fillMeasured();
  if (lastAnalysis) drawPowerChart(lastAnalysis);
}

const REASONS = {
  below: 'below the lightest wind it runs in',
  zero: 'calculated 0 W',
  none: 'not running in the calculation',
};

/* The computed columns, the summary and the chart. The inputs are left alone,
   so typing is never interrupted. */
function fillMeasured() {
  const res = lastMeasured && !lastMeasured.error ? lastMeasured : null;
  const pct = r => `${(r * 100).toFixed(0)} %`;
  let j = 0;
  $('measure-rows').querySelectorAll('tr').forEach((tr, i) => {
    const calc = tr.querySelectorAll('td.calc');
    const p = readRow(measureRows[i]).m && res ? res.points[j++] : null;
    if (!p) { calc.forEach(td => { td.innerHTML = ''; }); return; }
    calc[0].textContent = fix(p.computed_power, 1);
    calc[1].innerHTML = p.ratio !== null ? pct(p.ratio)
      : `<span class="reason">${p.reason === 'above' ? `above ${res.winds[1]} m/s, not calculated`
                                                     : REASONS[p.reason]}</span>`;
    calc[2].textContent = fix(p.computed_current, 2);
  });

  const out = $('measure-summary');
  const chart = $('chart-measure');
  chart.hidden = !(lastAnalysis && measurements.length);
  if (!measurements.length) {
    out.innerHTML = `<p class="note">Enter wind and power for each measurement; the current can ` +
                    `be left out. The measurements are saved with the design.</p>`;
    return;
  }
  if (!lastAnalysis) {
    out.innerHTML = `<p class="placeholder">Press <strong>Calculate performance</strong> to ` +
                    `compare with the calculation.</p>`;
    return;
  }
  if (lastMeasured && lastMeasured.error) {
    out.innerHTML = `<p class="warn">${esc(lastMeasured.error)}</p>`;
  } else if (res) {
    let stats = `<div class="stat"><div class="k">Measured / calculated</div>` +
                `<div class="v">${res.mean_ratio === null ? '—' : pct(res.mean_ratio)}</div>` +
                `<div class="x">average of ${res.used} ${res.used === 1 ? 'measurement' : 'measurements'}</div></div>`;
    if (res.mean_current_ratio !== null) {
      stats += `<div class="stat"><div class="k">Current, measured / calculated</div>` +
               `<div class="v">${pct(res.mean_current_ratio)}</div>` +
               `<div class="x">average of ${res.current_used} ${res.current_used === 1 ? 'measurement' : 'measurements'}</div></div>`;
    }
    const left = res.points.length - res.used;
    out.innerHTML = `<div class="summary-grid">${stats}</div>` +
      `<p class="note">The calculated power is read off a straight line between the wind speeds ` +
      `in the table above` + (lastBody ? `, with gear ${lastBody.drivetrain.gear_ratio.toFixed(2)} and ` +
      `${lastBody.drivetrain.load_ohm.toFixed(1)} Ω. If the measurements were made with something else, ` +
      `the comparison does not hold` : '') + `. The app expects the real turbine to give 10–25 % ` +
      `less than calculated, that is 75–90 %.` +
      (left ? ` ${left} ${left === 1 ? 'measurement is' : 'measurements are'} not in the average, ` +
              `because the calculation has nothing to compare with at that wind.` : '') + `</p>`;
  }
  drawMeasureChart(lastAnalysis);
}

function drawMeasureChart(result) {
  const chart = $('chart-measure');
  if (chart.hidden) return;
  const top = Math.max(8, ...measurements.map(m => Math.ceil(m.wind)));
  const ops = result.operating.filter(o => o.ok && o.wind <= top);
  drawChart(chart, {
    title: 'Electrical power: calculated and measured',
    series: [
      { label: 'calculated', points: ops.map(o => [o.wind, o.power]), color: CHART_COLORS[1] },
      { label: '75 % of calculated', points: ops.map(o => [o.wind, 0.75 * o.power]),
        color: '#9db1bf', dashed: true, markers: false },
      { label: 'measured', points: measurements.map(m => [m.wind, m.power]), color: MEASURED_COLOR,
        pointsOnly: true, markerRadius: 5 },
    ],
    xLabel: 'wind speed (m/s)', yLabel: 'power (W)', yZero: true,
  });
}

/* ------------------------------------------------------ best gear and load */

const sameSetting = c =>
  Math.abs(c.gear_ratio - +$('gear_ratio').value) < 1e-6 &&
  Math.abs(c.load_ohm - +$('load_ohm').value) < 1e-6;

function renderTuning(res) {
  const lim = res.limits;
  const range = a => `${Math.min(...a)}–${Math.max(...a)}`;
  let note =
    `${res.tried} combinations of gear ${range(res.gears)} and resistance ${range(res.loads)} Ω ` +
    `were tried on the blade as it was when you pressed, and sorted by energy per year at ` +
    `${res.mean_wind.toFixed(1)} m/s average wind, counted as in the box "Energy per year": only ` +
    `what the turbine reaches by itself, and stopped when the current passes ${lim.max_current.toFixed(1)} A.` +
    (res.within_tested ? ` ${res.too_fast} combinations were left out because the generator would ` +
                         `run above ${lim.tested_rpm.toFixed(0)} rpm at 8 m/s.` : '');
  $('tuning-note').textContent = note;

  const kwh = v => fix(v, v < 10 ? 1 : 0);
  const row = (c, label) => {
    const inUse = sameSetting(c);
    const action = inUse ? '<span class="badge ok">in use</span>'
      : `<button data-gear="${c.gear_ratio}" data-load="${c.load_ohm}">Use</button>`;
    const stop = c.stop_reason === 'current' ? fix(c.stop_wind, 1) : '—';
    return `<tr><td>${label}</td><td>${c.gear_ratio.toFixed(2)}</td><td>${c.load_ohm.toFixed(1)}</td>` +
           `<td>${kwh(c.kwh_year)}</td>` +
           ['4', '6', '8'].map(v => `<td>${fix(c.power[v], 1)}</td>`).join('') +
           `<td>${fix(c.start_wind, 1)}</td><td>${stop}</td>` +
           `<td>${c.max_current.toFixed(2)}</td>` +
           `<td class="${c.beyond_tested ? 'bad' : ''}">${fix(c.gen_rpm_8, 0)}</td>` +
           `<td class="${c.fast_tip ? 'bad' : ''}">${c.tip_speed.toFixed(0)}</td>` +
           `<td>${action}</td></tr>`;
  };
  const body = res.best.map((c, i) => row(c, `${i + 1}`)).join('');
  const cur = res.current;
  // the setting on the sliders is marked "i brug" in place when it is among the best
  const curRow = res.current_in_best ? '' : row(cur, sameSetting(cur) ? 'now' : 'before');

  let html = res.best.length ? '' :
    `<p class="warn">No combination stays below the measured speeds for this blade. ` +
    `Untick "Only within the measured speeds" to see them all.</p>`;
  html +=
    `<div class="table-scroll"><table><thead><tr><th>#</th><th>Gear</th><th>Resistance <span class="u">(Ω)</span></th>` +
    `<th>Energy <span class="u">(kWh/year)</span></th><th>4 m/s <span class="u">(W)</span></th>` +
    `<th>6 m/s <span class="u">(W)</span></th><th>8 m/s <span class="u">(W)</span></th>` +
    `<th>Starts <span class="u">(m/s)</span></th><th>Stops <span class="u">(m/s)</span></th>` +
    `<th>Largest current <span class="u">(A)</span></th>` +
    `<th>Generator at 8 m/s <span class="u">(rpm)</span></th><th>Tip <span class="u">(m/s)</span></th><th></th>` +
    `</tr></thead><tbody>${body}${curRow}</tbody></table></div>`;

  html += `<p class="note" style="margin-top:12px">"Starts" is the lightest wind the turbine ` +
          `starts in by itself; in lighter wind it gives 0 W. "Stops" is the wind where the current reaches ` +
          `${lim.max_current.toFixed(1)} A (— means not until ${lim.stop_wind.toFixed(0)} m/s). ` +
          `"Largest current" and "Tip" are the highest with the load, before the turbine stops.` +
          (curRow ? ' The last row is what the sliders were set to when you searched.' : '') + `</p>`;
  const shown = res.best.concat([cur]);
  if (shown.some(c => c.beyond_tested)) {
    html += `<p class="warn">Red generator speeds are above the ${lim.tested_rpm.toFixed(0)} rpm ` +
            `the generator was measured at. The numbers there are extrapolated from the measurements` +
            (res.within_tested ? '.' : `; tick "Only within the measured speeds" ` +
             `to see only combinations that stay below.`) + `</p>`;
  }
  if (shown.some(c => c.fast_tip)) {
    html += `<p class="warn">Red tip speeds are above ${lim.tip_speed.toFixed(0)} m/s. ` +
            `Stop the turbine in strong wind.</p>`;
  }
  $('tuning-out').innerHTML = html;
  $('tuning-out').querySelectorAll('button[data-gear]').forEach(b => {
    b.disabled = busy;
    b.addEventListener('click', () => useSetting(+b.dataset.gear, +b.dataset.load));
  });
}

/* ------------------------------------------------------- the best blade */

let lastAuto = null;

function renderAuto(res) {
  const f = res.fixed, fam = options.families.find(x => x.key === f.family);
  const thick = fam && fam.shape_is_thickness;
  $('auto-note').innerHTML =
    `${res.tried} blades were tried with TSR ${f.design_tsr.toFixed(1)}, ${f.blades} blades of ` +
    `${(f.blade_length * 100).toFixed(0)} cm and ${esc(fam ? fam.label : f.family)}, each with the gear and ` +
    `the resistance that suit it best` + (res.within_tested ? ' within the measured speeds' : '') +
    `, and sorted by energy per year at ${res.mean_wind.toFixed(1)} m/s. ` +
    `<b>Recommended</b> is the lightest blade that gives at least ${((1 - res.near) * 100).toFixed(0)} % of ` +
    `the best energy: the differences are far smaller than the calculation's own uncertainty, and a lighter ` +
    `blade costs less plastic. All were recalculated at full resolution and checked for strength ` +
    `(safety factor at least ${res.limits.min_safety}) and a tip of at least ${res.limits.min_tip_mm} mm.`;
  const kwh = v => fix(v, v < 10 ? 1 : 0);
  const rows = res.best.map((c, i) => {
    const d = c.design;
    const tag = i === 0 && c.near_best ? '<span class="badge rec">recommended</span>'
      : c.most_energy ? '<span class="badge ok">most energy</span>' : '';
    const sf = Math.min(...[c.safety_loaded, c.safety_free].filter(v => v !== null));
    return `<tr><td>${tag}</td><td>${d.design_alpha.toFixed(1)}</td>` +
      (thick ? `<td>${(d.shape_root * 100).toFixed(0)} / ${(d.shape_tip * 100).toFixed(0)}</td>` : '') +
      `<td>${(d.chord_max * 1000).toFixed(0)}</td>` +
      `<td>${c.gear_ratio.toFixed(2)}</td><td>${c.load_ohm.toFixed(1)}</td><td>${kwh(c.kwh_year)}</td>` +
      `<td>${fix(c.start_wind, 1)}</td><td>${fix(c.power['6'], 1)}</td>` +
      `<td class="${c.beyond_tested ? 'bad' : ''}">${fix(c.gen_rpm_8, 0)}</td>` +
      `<td>${fix(c.blade_mass_g, 0)}</td><td>${fix(sf, 1)}</td>` +
      `<td><button data-i="${i}">Use</button></td></tr>`;
  }).join('');
  let html = res.best.length ? '' :
    `<p class="warn">None of the blades were strong enough. Try a shorter blade or another airfoil.</p>`;
  html += `<div class="table-scroll"><table><thead><tr><th></th><th>Angle <span class="u">(°)</span></th>` +
    (thick ? `<th>Thickness root/tip <span class="u">(%)</span></th>` : '') +
    `<th>Largest chord <span class="u">(mm)</span></th><th>Gear</th><th>Resistance <span class="u">(Ω)</span></th>` +
    `<th>Energy <span class="u">(kWh/year)</span></th><th>Starts <span class="u">(m/s)</span></th>` +
    `<th>6 m/s <span class="u">(W)</span></th><th>Generator at 8 m/s <span class="u">(rpm)</span></th>` +
    `<th>Weight <span class="u">(g)</span></th><th>Safety</th><th></th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>`;
  html += `<p class="note" style="margin-top:12px">"Use" puts the blade, gear and resistance on ` +
          `the sliders and recalculates, so save the current design or set it as the reference first. ` +
          `The weight is for one blade printed with 4 walls and about 25 % infill.</p>`;
  if (res.best.some(c => c.beyond_tested)) {
    html += `<p class="warn">Red generator speeds are above the ${res.limits.tested_rpm.toFixed(0)} rpm ` +
            `the generator was measured at. Tick "Only within the measured speeds" on the left ` +
            `and search again to see only blades that stay below.</p>`;
  }
  $('auto-out').innerHTML = html;
  $('auto-out').querySelectorAll('button[data-i]').forEach(b => {
    b.disabled = busy;
    b.addEventListener('click', () => useAuto(res, res.best[+b.dataset.i]));
  });
}

/* Put a found blade, with what it was found for, on the sliders and recompute. */
function useAuto(res, c) {
  if (busy) return;
  const set = (id, v) => {
    const el = $(id);
    el.value = v;
    const out = $(id + '_v');
    if (out && SLIDERS[id]) out.textContent = (+el.value * (SLIDERS[id].scale || 1)).toFixed(SLIDERS[id].dec);
  };
  if ($('family').value !== res.fixed.family) {
    $('family').value = res.fixed.family;
    applyFamily();
  }
  ['design_tsr', 'blade_length', 'hub_radius', 'blades'].forEach(k => set(k, res.fixed[k]));
  Object.entries(c.design).forEach(([k, v]) => set(k, v));
  set('gear_ratio', c.gear_ratio);
  set('load_ohm', c.load_ohm);
  refreshGeometry();
  saveLocal();
  compute(true);
}

async function findAuto() {
  if (busy) return;
  setBusy(true);
  $('card-auto').hidden = false;
  $('auto-note').textContent = '';
  $('auto-out').innerHTML = '<p class="placeholder">Trying blades. It takes about a minute...</p>';
  revealCard('card-auto');
  showProgress(true, 'Finding the best blade...');
  try {
    const body = Object.assign(payload(), { mean_wind: +$('mean_wind').value,
                                            within_tested: $('within_tested').checked });
    lastAuto = await runJob('/api/autodesign', body, onProgress);
    renderAuto(lastAuto);
  } catch (e) {
    lastAuto = null;
    $('auto-out').innerHTML = `<p class="warn">${esc(e.message)}</p>`;
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

/* Put a row's gear and load on the sliders and recompute with them. */
function useSetting(gear, load) {
  [['gear_ratio', gear], ['load_ohm', load]].forEach(([id, v]) => {
    $(id).value = v;
    $(id + '_v').textContent = (+$(id).value).toFixed(SLIDERS[id].dec);
  });
  if (lastTuning) renderTuning(lastTuning);
  saveLocal();
  compute(true);
}

async function findTuning() {
  setBusy(true);
  $('card-tuning').hidden = false;
  $('tuning-note').textContent = '';
  $('tuning-out').innerHTML = '<p class="placeholder">Trying combinations...</p>';
  revealCard('card-tuning');
  showProgress(true, 'Finding the best gear and resistance...');
  try {
    const body = Object.assign(payload(), { mean_wind: +$('mean_wind').value,
                                            within_tested: $('within_tested').checked });
    lastTuning = await runJob('/api/tuning', body, onProgress);
    renderTuning(lastTuning);
  } catch (e) {
    lastTuning = null;   // a slider move must not bring back the table from before
    $('tuning-out').innerHTML = `<p class="warn">${esc(e.message)}</p>`;
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

/* ------------------------------------------------- constants from the dyno */

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
// decimals the number inputs get, so "Use these" does not fill them with noise
const FIT_DEC = { ke: 3, v_drop: 3, r0: 3, r1: 3, max_current: 2, tested_rpm: 0,
                  friction0: 4, friction1: 4 };

let dynoRuns = null;
let dynoFit = null;

function runDate(iso) {
  const m = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d)/.exec(iso || '');
  return m ? `${+m[3]} ${MONTHS[+m[2] - 1]} ${m[1]} at ${m[4]}:${m[5]}` : '';
}

async function loadDynoRuns() {
  const box = $('dyno-runs');
  box.innerHTML = '<p class="placeholder">Reading the folder...</p>';
  $('dyno-out').innerHTML = '';
  dynoFit = null;
  try {
    const res = await api('/api/dyno/runs', { folder: $('dyno-folder').value });
    if (res.error) throw new Error(res.error);
    $('dyno-folder').value = res.folder;
    dynoRuns = res.runs;
  } catch (e) {
    dynoRuns = [];
    box.innerHTML = `<p class="placeholder">Could not read the runs: ${esc(e.message)}</p>`;
    updateDynoButton();
    return;
  }
  if (!dynoRuns.length) {
    box.innerHTML = '<p class="placeholder">No runs with a steps.csv in the folder.</p>';
    updateDynoButton();
    return;
  }
  box.innerHTML = dynoRuns.map((r, i) => {
    const amps = r.levels.map(a => +a.toFixed(2)).join(' / ');
    const tags = (r.simulated ? ' <span class="badge warn">simulated</span>' : '') +
                 (r.status && r.status !== 'completed' ? ' <span class="badge muted">stopped early</span>' : '');
    return `<label class="check"><input type="checkbox" data-i="${i}">` +
           `<span><span class="name">${esc(r.name)}</span>${tags}<br>` +
           `<span class="hint">${runDate(r.started)} &middot; ${r.points} measurements at ${amps} A</span></span></label>`;
  }).join('');
  box.querySelectorAll('input').forEach(c => c.addEventListener('change', () => {
    // a fit shown for another choice of runs would be misleading
    $('dyno-out').innerHTML = '';
    dynoFit = null;
    updateDynoButton();
  }));
  updateDynoButton();
}

function chosenRuns() {
  return [...$('dyno-runs').querySelectorAll('input:checked')].map(c => dynoRuns[+c.dataset.i].name);
}

function updateDynoButton() {
  $('btn-dyno-fit').disabled = !chosenRuns().length;
}

async function fitDyno() {
  const out = $('dyno-out');
  out.innerHTML = '<p class="placeholder">Fitting...</p>';
  try {
    const res = await api('/api/dyno/fit', { folder: $('dyno-folder').value, runs: chosenRuns() });
    if (res.error) throw new Error(res.error);
    dynoFit = res;
    renderDynoFit();
  } catch (e) {
    dynoFit = null;
    out.innerHTML = `<p class="warn">Could not fit: ${esc(e.message)}</p>`;
  }
}

function renderDynoFit() {
  const f = dynoFit, g = f.generator, fr = f.friction;
  const amps = f.levels.filter(a => a > 0).map(a => +a.toFixed(1)).join(' and ');
  const row = (label, key, value, extra) =>
    `<tr><td>${label}</td><td>${fix(+$(key).value, FIT_DEC[key])}</td>` +
    `<td>${fix(value, FIT_DEC[key])}${extra || ''}</td></tr>`;
  const frRows = fr
    ? row('Friction at start', 'friction0', fr.friction0, ` <span class="hint">±${fr.scatter.toFixed(3)}</span>`) +
      row('Friction per 1000', 'friction1', fr.friction1)
    : '';
  let html =
    `<p class="fit-note"><b>${f.points}</b> measurements from ${f.runs.length} ` +
    `${f.runs.length === 1 ? 'run' : 'runs'}, ${f.loaded_points} of them at ${amps} A, ` +
    `${f.rpm_range[0].toFixed(0)}–${f.rpm_range[1].toFixed(0)} rpm. The model matches the measured ` +
    `voltages to <b>${f.rms_error.toFixed(2)} V</b> on average (rms), at most ` +
    `${f.max_error.toFixed(2)} V. Without a load the voltage is ${f.open_circuit_drop.toFixed(2)} V ` +
    `below the open-circuit voltage times the speed.</p>` +
    `<table><thead><tr><th>Constant</th><th>Now</th><th>Measured</th></tr></thead><tbody>` +
    row('Open-circuit voltage', 'ke', g.ke) + row('Voltage drop', 'v_drop', g.v_drop) +
    row('Internal resistance', 'r0', g.r0) + row('Resistance per 1000', 'r1', g.r1) +
    row('Largest current', 'max_current', g.max_current) + row('Measured up to', 'tested_rpm', g.tested_rpm) +
    frRows + `</tbody></table>`;
  if (+$('max_current').value > g.max_current + 1e-9) {
    html += `<p class="warn">The largest current becomes ${g.max_current.toFixed(2)} A, the highest current in ` +
            `the measurements. Above it the app shows the current in red, and the search for a gear and ` +
            `resistance rejects more combinations.</p>`;
  }
  if (fr) {
    html += `<p class="warn">The friction scatters ±${fr.scatter.toFixed(3)} Nm around the fitted ` +
            `line (measured from ${fr.min.toFixed(3)} to ${fr.max.toFixed(3)} Nm), because the load cell's ` +
            `zero moved between the levels. That is as much as the friction itself, ` +
            `so it is only used if you tick the box.</p>` +
            `<label class="check"><input type="checkbox" id="dyno-use-friction"> Use the friction too</label>`;
  } else {
    html += `<p class="warn">There are too few measurements without a load to fit the friction. ` +
            `It stays as it is.</p>`;
  }
  html += `<button id="btn-dyno-use" class="ghost">Use these</button>`;
  $('dyno-out').innerHTML = html;
  $('btn-dyno-use').addEventListener('click', useDynoFit);
  // ticking the friction after "Use these" is a new choice to apply
  if (fr) $('dyno-use-friction').addEventListener('change', () => {
    $('btn-dyno-use').textContent = 'Use these';
    $('btn-dyno-use').disabled = false;
  });
}

/* Put the fitted constants in the number inputs, which is where the analysis
   and the search read the generator from, and recompute with them. */
function useDynoFit() {
  if (busy) return;   // the analysis it starts would be refused, and the fields would lie
  const f = dynoFit;
  const values = Object.assign({}, f.generator);
  const withFriction = !!(f.friction && $('dyno-use-friction').checked);
  if (withFriction) {
    values.friction0 = f.friction.friction0;
    values.friction1 = f.friction.friction1;
  }
  Object.keys(values).forEach(k => { $(k).value = +values[k].toFixed(FIT_DEC[k]); });
  $('gen-source').textContent =
    `Fitted to ${f.runs.join(', ')} (0–${f.generator.max_current.toFixed(1)} A, up to ` +
    `${f.generator.tested_rpm.toFixed(0)} rpm). ` +
    (withFriction ? 'The friction is also from the measurements, but uncertain: ' +
                    `±${f.friction.scatter.toFixed(3)} Nm.`
                  : 'The friction is not changed; it decides how light a wind the turbine can start in.');
  renderDynoFit();
  const btn = $('btn-dyno-use');
  btn.textContent = 'In use';
  btn.disabled = true;
  if (withFriction) $('dyno-use-friction').checked = true;
  saveLocal();
  compute(true);
}

/* ------------------------------------------------- saved and opened designs */

const STORE_KEY = 'vindmoelle-designer.state';
const DERIVED = ['tip_radius', 'swept_area'];   // follow from the rest, never set

/* Everything a design file holds. It is also what this browser keeps between visits. */
function currentState() {
  return Object.assign(payload(), {
    build,
    name: $('design-name').value.trim(),
    mean_wind: +$('mean_wind').value,
    measurements,
    generator_source: $('gen-source').textContent.replace(/\s+/g, ' ').trim(),
  });
}

/* localStorage can be missing or refuse (private window, storage turned off):
   then the page simply starts from the defaults each time. */
function saveLocal() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(currentState())); } catch (e) { /* see above */ }
}

function loadLocal() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE_KEY));
    return s && typeof s === 'object' ? s : null;
  } catch (e) {
    return null;
  }
}

const labelOf = id => $(id).closest('label').firstChild.textContent.trim();

/* Put a state on the form. With designOnly (an exported blade) the generator,
   gear, load and mean wind stay as they are. Returns the labels of the sliders
   that could not show the stored value exactly (outside their range or
   between their steps) and were moved to the nearest one. */
function applyState(s, designOnly) {
  const moved = [];
  const num = v => typeof v === 'number' && Number.isFinite(v);
  const setSlider = (id, v) => {
    if (!num(v)) return;
    $(id).value = v;
    if (Math.abs(+$(id).value - v) > 1e-6) moved.push(labelOf(id));
    if (SLIDERS[id]) showSlider(id);
  };

  const d = s.design || {};
  if (options.families.some(f => f.key === d.family)) $('family').value = d.family;
  if (d.flow in options.flows) $('flow').value = d.flow;
  setFamilyLimits();
  const thick = familyInfo().shape_is_thickness;
  Object.keys(SLIDERS).filter(id => !SLIDERS[id].group).forEach(id => {
    // S823 -> S822 has no thickness sliders: its "shape" is the blend, always 0 -> 1
    if (thick || (id !== 'shape_root' && id !== 'shape_tip')) setSlider(id, d[id]);
  });
  extra.design = {};
  Object.keys(d).filter(k => !FORM_DESIGN.includes(k) && !DERIVED.includes(k))
    .forEach(k => { extra.design[k] = d[k]; });

  build = Object.assign({}, defaults.build, s.build);
  if (useClubHub()) moved.push(`hub radius (now ${options.hub.root} mm)`);
  showBuild();

  if (!designOnly) {
    const dt = s.drivetrain || {};
    ['gear_ratio', 'load_ohm'].forEach(id => setSlider(id, dt[id]));
    if (num(dt.gear_efficiency)) $('gear_efficiency').value = dt.gear_efficiency;
    extra.drivetrain = {};
    Object.keys(dt).filter(k => !FORM_DRIVE.includes(k)).forEach(k => { extra.drivetrain[k] = dt[k]; });
    const g = s.generator || {};
    GEN_FIELDS.forEach(f => { if (num(g[f])) $(f).value = g[f]; });
    // designs from before the page was in English hold the default text in Danish
    const src = s.generator_source;
    $('gen-source').textContent = typeof src === 'string' && src && !src.startsWith('Målt på dynamometeret')
      ? src : defaultSource;
    setSlider('mean_wind', s.mean_wind);
    $('mean_wind_v').textContent = (+$('mean_wind').value).toFixed(1);
    if (reference) updateRefEnergy();
    // measurements belong to the turbine they were made on; an exported blade
    // brings none, so then the current ones stay
    setMeasurements(s.measurements);
    $('design-name').value = typeof s.name === 'string' ? s.name : '';
    // a fit compared with the old constants would be misleading
    $('dyno-out').innerHTML = '';
    dynoFit = null;
  }

  if (d.tip_shape in options.tips) $('tip_shape').value = d.tip_shape;

  // results for another design would be misleading too
  lastTuning = null;
  $('card-tuning').hidden = true;
  lastAuto = null;
  $('card-auto').hidden = true;
  $('card-convergence').hidden = true;
  saveLocal();
  return moved;
}

function updateOpenButton() {
  $('btn-design-open').disabled = busy || !$('design-list').value;
}

async function loadDesignList(select) {
  const list = $('design-list');
  let res;
  try {
    res = await api('/api/designs');
    if (res.error) throw new Error(res.error);
  } catch (e) {
    list.innerHTML = '<option value="">Could not read designs/</option>';
    $('ref-list').innerHTML = list.innerHTML;
    updateOpenButton();
    updateRefControls();
    return;
  }
  const opt = (source, d) =>
    `<option value="${esc(source + '/' + d.name)}" data-source="${source}" data-name="${esc(d.name)}"` +
    ` title="${esc(runDate(d.saved))}">${esc(d.name)}</option>`;
  let html = `<option value="">${res.designs.length || res.exports.length
    ? 'Choose a design...' : 'No saved designs yet'}</option>`;
  if (res.designs.length) {
    html += `<optgroup label="Saved designs">${res.designs.map(d => opt('design', d)).join('')}</optgroup>`;
  }
  if (res.exports.length) {
    html += `<optgroup label="Exported blades (the blade only)">` +
            `${res.exports.map(d => opt('export', d)).join('')}</optgroup>`;
  }
  list.innerHTML = html;
  if (select && [...list.options].some(o => o.value === select)) list.value = select;
  updateOpenButton();

  // a reference needs generator and load, so exported blades are not offered
  const refList = $('ref-list'), keep = refList.value;
  refList.innerHTML = `<option value="">${res.designs.length ? 'Choose a saved design...'
                                                              : 'No saved designs yet'}</option>` +
    res.designs.map(d => `<option value="${esc(d.name)}" title="${esc(runDate(d.saved))}">${esc(d.name)}</option>`).join('');
  if ([...refList.options].some(o => o.value === keep)) refList.value = keep;
  updateRefControls();
}

async function saveDesign() {
  const name = $('design-name').value.trim();
  if (!name) {
    alert('Enter a name for the design first.');
    $('design-name').focus();
    return;
  }
  try {
    const state = currentState();
    let res = await api('/api/designs/save', state);
    if (res.exists) {
      if (!confirm(`There is already a design called "${res.name}". Do you want to replace it?`)) return;
      res = await api('/api/designs/save', Object.assign(state, { overwrite: true }));
    }
    if (res.error) throw new Error(res.error);
    $('design-name').value = res.name;
    $('design-status').textContent = `Saved as "${res.name}" on ${runDate(res.saved)} in the folder designs/.`;
    saveLocal();
    await loadDesignList('design/' + res.name);
  } catch (e) {
    alert('Could not save the design:\n\n' + e.message);
  }
}

async function openDesign() {
  const opt = $('design-list').selectedOptions[0];
  if (!opt || !opt.value || busy) return;
  const source = opt.dataset.source, name = opt.dataset.name;
  let s;
  try {
    s = await api('/api/designs/open', { name, source });
    if (s.error) throw new Error(s.error);
  } catch (e) {
    alert('Could not open the design:\n\n' + e.message);
    return;
  }
  const moved = applyState(s, source === 'export');
  if (source === 'export') {
    $('design-name').value = s.name;
    saveLocal();
  }
  $('design-status').textContent = (source === 'export'
    ? `The blade from the export "${s.name}" is open. Generator, gear, load and ` +
      `average wind are not changed; they are not part of an export.`
    : `Opened "${s.name}"` + (s.saved ? `, saved ${runDate(s.saved)}.` : '.')) +
    (moved.length ? `The sliders could not show the saved value exactly and are set to ` +
                    `the nearest: ${moved.join(', ')}.` : '');
  await refreshGeometry();
  compute(true);
}

function resetToDefaults() {
  if (!confirm('Set all sliders and fields back to the app\'s defaults? ' +
               (measurements.length ? 'The measured points are removed too. ' : '') +
               'Your saved designs are not changed.')) return;
  applyState(Object.assign({}, defaults, { name: '', measurements: [],
    mean_wind: options.energy.mean_wind, generator_source: defaultSource }));
  $('design-list').value = '';
  updateOpenButton();
  $('design-status').textContent = 'Everything is back to the defaults.';
  refreshGeometry();
  // results on screen would belong to the old settings
  if (lastAnalysis) compute(true);
}

/* ------------------------------------------------ compare with a reference */

const REF_KEY = 'vindmoelle-designer.reference';
const REF_VERSION = 2;          // 2: results carry what the turbine delivers and its stop wind
const REF_INK = '#e9f1f5';     // legend sample for the dashed reference curves
let reference = null;          // {v, name, set, from, state, result}
let refEnergy = null;
let refEnergySeq = 0;

const sameCurve = (a, b) => a.length === b.length &&
  a.every((p, i) => Math.abs(p[0] - b[i][0]) < 1e-9 && Math.abs(p[1] - b[i][1]) < 1e-9);

/* A time stamp in local time, in the form runDate() reads (the server writes
   the saved designs' the same way). */
function localStamp() {
  const d = new Date();
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
}

/* Only what the charts and the comparison need, so it fits easily in localStorage. */
function slimResult(r) {
  return {
    rotor: r.rotor.map(o => ({ wind: o.wind, power_max: o.power_max })),
    operating: r.operating.map(o => o.ok
      ? { wind: o.wind, ok: true, power: o.power, current: o.current, tip_speed: o.tip_speed,
          delivered_power: o.delivered_power, delivered_current: o.delivered_current, trapped: o.trapped }
      : { wind: o.wind, ok: false }),
    start: r.start, power_curve: r.power_curve, cutout: r.cutout, limits: r.limits,
    chart: { cp: r.chart.cp, torque: r.chart.torque, load_line: r.chart.load_line },
  };
}

/* A stored reference from an older or broken save is ignored, not half used. */
function validReference(x) {
  const r = x && x.result;
  return !!(x && x.v === REF_VERSION && typeof x.name === 'string' && x.state && r &&
            Array.isArray(r.rotor) && Array.isArray(r.operating) && Array.isArray(r.power_curve) && r.cutout &&
            r.start && r.limits && r.chart && r.chart.cp && r.chart.torque && Array.isArray(r.chart.load_line));
}

function saveReference() {
  try {
    if (reference) localStorage.setItem(REF_KEY, JSON.stringify(reference));
    else localStorage.removeItem(REF_KEY);
  } catch (e) { /* storage blocked: the reference lasts until the page closes */ }
}

function loadReference() {
  try {
    const x = JSON.parse(localStorage.getItem(REF_KEY));
    return validReference(x) ? x : null;
  } catch (e) {
    return null;
  }
}

/* The numbers in the comparison table, counted as in the energy box and the
   search: what the turbine reaches from rest, and nothing once it has stopped. */
function keyNumbers(result) {
  const stop = result.cutout.wind;
  const at = v => result.operating.find(o => o.wind === v && o.ok);
  const running = result.operating.filter(o => o.ok && o.wind <= stop + 1e-9 && o.delivered_power > 0);
  return {
    power: Object.fromEntries([4, 6, 8].map(v => [v, at(v) && v <= stop ? at(v).delivered_power : 0])),
    start: result.start.wind,
    stop: result.cutout.reason === 'current' ? stop : null,
    max_current: running.length ? Math.max(...running.map(o => o.delivered_current)) : null,
    tip8: at(8) && 8 <= stop && !at(8).trapped ? at(8).tip_speed : null,   // — once it has stopped
  };
}

function describeState(st) {
  const d = st.design, dt = st.drivetrain;
  const fam = options.families.find(f => f.key === d.family);
  // "NACA 44xx (recommended for small blades)": the advice would be a bracket inside a bracket
  const family = fam ? fam.label.replace(/\s*\(.*\)\s*$/, '') : d.family;
  return `blade ${(d.blade_length * 100).toFixed(0)} cm, TSR ${d.design_tsr.toFixed(1)}, ` +
         `${family}, gear ${dt.gear_ratio.toFixed(2)}, ${dt.load_ohm.toFixed(1)} Ω`;
}

function setReference(name, body, result, from) {
  reference = { v: REF_VERSION, name, set: localStamp(), from,
                state: { design: body.design, generator: body.generator, drivetrain: body.drivetrain },
                result: slimResult(result) };
  refEnergy = null;
  saveReference();
  redrawWithReference();
  updateRefEnergy();
}

/* "Set as reference": the design as it was analysed, not as the sliders may
   have been moved since. */
function pinCurrent() {
  if (!lastAnalysis || !lastBody || busy) return;
  // the card describes the blade and gear anyway, so no made-up name is needed
  setReference($('design-name').value.trim() || 'no name', lastBody, lastAnalysis, 'shown');
}

/* A saved design has no results in its file, so it is analysed first. */
async function pinSaved() {
  const name = $('ref-list').value;
  if (!name || busy) return;
  setBusy(true);
  showProgress(true, `Calculating the reference "${name}"...`);
  try {
    const s = await api('/api/designs/open', { name, source: 'design' });
    if (s.error) throw new Error(s.error);
    const body = { design: s.design, generator: s.generator, drivetrain: s.drivetrain };
    const result = await runJob('/api/analyse', body, onProgress);
    setReference(s.name, body, result, 'saved');
    $('ref-list').value = '';
  } catch (e) {
    alert('Could not use the design as the reference:\n\n' + e.message);
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

function clearReference() {
  reference = null;
  refEnergy = null;
  saveReference();
  redrawWithReference();
}

function redrawWithReference() {
  if (lastAnalysis) {
    renderRotor(lastAnalysis);
    renderTorque(lastAnalysis);
  }
  renderReference();
}

/* The reference's year at the mean wind on the slider now, so both columns
   are for the same site. */
async function updateRefEnergy() {
  const seq = ++refEnergySeq;
  if (!reference) return;
  let e;
  try {
    e = await api('/api/energy', { power_curve: reference.result.power_curve,
                                   mean_wind: +$('mean_wind').value,
                                   stop_wind: reference.result.cutout.wind });
  } catch (err) {
    e = { error: err.message };
  }
  if (seq !== refEnergySeq || !reference) return;
  refEnergy = e.error ? null : e;
  renderReference();
}

function updateRefControls() {
  $('btn-ref-set').disabled = busy || !lastAnalysis;
  $('btn-ref-open').disabled = busy || !$('ref-list').value;
  $('btn-ref-clear').hidden = !reference;
  $('btn-ref-clear').disabled = busy;
  $('ref-status').innerHTML = reference
    ? `Reference: <b>${esc(reference.name)}</b>, set ${runDate(reference.set)}.`
    : lastAnalysis ? '' : 'Press <strong>Calculate performance</strong> first.';
}

function renderReference() {
  updateRefControls();
  const card = $('card-reference');
  card.hidden = !reference;
  if (!reference) return;

  const ref = keyNumbers(reference.result);
  const now = lastAnalysis ? keyNumbers(lastAnalysis) : null;
  const mw = +$('mean_wind').value;
  // only an energy result for the wind on the slider; a stale one shows as —
  const kwhAt = e => e && Math.abs(e.mean_wind - mw) < 1e-9 ? e.kwh_year : null;
  ref.kwh = kwhAt(refEnergy);
  if (now) now.kwh = kwhAt(lastEnergy);
  const tipLimit = reference.result.limits.tip_speed;
  const refGen = reference.state.generator;
  const nowGen = lastBody ? lastBody.generator : null;

  // better: +1 when more is better, -1 when less is; 0 leaves the difference uncoloured
  const rows = [
    ...[4, 6, 8].map(v => ({ label: `Power at ${v} m/s`, unit: 'W', get: n => n.power[v], dec: 1, better: 1 })),
    { label: 'Starts by itself from', unit: 'm/s', get: n => n.start, dec: 1, better: -1 },
    { label: `Energy per year at ${mw.toFixed(1)} m/s`, unit: 'kWh', get: n => n.kwh,
      dec: Math.min(ref.kwh ?? 99, now && now.kwh !== null ? now.kwh : 99) < 10 ? 1 : 0, better: 1 },
    { label: 'Stops at the current limit', unit: 'm/s', get: n => n.stop, dec: 1, better: 1 },
    { label: 'Largest current before it stops', unit: 'A', get: n => n.max_current, dec: 2, better: 0 },
    { label: 'Tip speed at 8 m/s', unit: 'm/s', get: n => n.tip8, dec: 0,
      better: 0, over: v => v > tipLimit },
  ];
  const cell = (row, n, gen) => {
    const v = n ? row.get(n) : null;
    const bad = v !== null && v !== undefined && row.over && row.over(v, gen);
    return `<td class="${bad ? 'bad' : ''}">${fix(v, row.dec)}</td>`;
  };
  const diff = row => {
    const a = now ? row.get(now) : null, b = row.get(ref);
    if (a === null || a === undefined || b === null || b === undefined || !(Math.abs(b) > 1e-9)) {
      return '<td class="diff">—</td>';
    }
    const d = (a - b) / Math.abs(b) * 100;
    const shown = Math.abs(d) < 10 ? d.toFixed(1) : d.toFixed(0);
    const cls = Math.abs(d) < 0.5 || !row.better ? '' : row.better * d > 0 ? 'good' : 'bad';
    return `<td class="diff ${cls}">${+shown > 0 ? '+' : ''}${shown === '-0.0' ? '0.0' : shown} %</td>`;
  };
  const body = rows.map(row =>
    `<tr><td>${row.label} <span class="hint">(${row.unit})</span></td>` +
    `${cell(row, now, nowGen)}${cell(row, ref, refGen)}${diff(row)}</tr>`).join('');

  $('ref-note').innerHTML =
    `The reference is <b>${esc(reference.name)}</b> (${esc(describeState(reference.state))}), ` +
    `${reference.from === 'saved' ? 'calculated from the saved design on' : 'set on'} ${runDate(reference.set)}. ` +
    `Its curves are dashed in the charts for efficiency, power and torque` +
    (lastAnalysis && !sameCurve(reference.result.chart.load_line, lastAnalysis.chart.load_line)
      ? `; in the torque chart its gear and load are the dotted grey line.` : '.');

  let html = now ? '' : `<p class="placeholder">Press <strong>Calculate performance</strong> to ` +
                        `compare the current design with the reference.</p>`;
  html +=
    `<div class="table-scroll"><table class="ref-table"><thead><tr><th></th><th>Now</th>` +
    `<th>Reference</th><th>Forskel</th></tr></thead><tbody>${body}</tbody></table></div>`;
  html += `<p class="note" style="margin-top:12px">The difference is "now" relative to the reference. ` +
          `Power and energy are electrical, each with its own gear and load, and counted as in ` +
          `"Energy per year": what the turbine reaches by itself, and stopped at the current limit. Current and ` +
          `tip speed are with the load connected; red is above ${tipLimit.toFixed(0)} m/s ` +
          `at the tip. Energy per year is counted for both at the average wind on the slider.</p>`;
  if (nowGen && GEN_FIELDS.some(f => Math.abs((+nowGen[f]) - (+refGen[f])) > 1e-9)) {
    html += `<p class="warn">The reference was calculated with other generator constants than the result ` +
            `shown. Part of the difference comes from that, not from the blade or the gear.</p>`;
  }
  $('ref-out').innerHTML = html;
}

/* -------------------------------------------------------------------- actions */

/* The analysis and the search share the progress bar, and "Brug" starts an
   analysis, so only one of them runs at a time. */
function setBusy(on) {
  busy = on;
  $('btn-compute').disabled = on;
  $('btn-tuning').disabled = on;
  $('btn-design-reset').disabled = on;
  $('btn-convergence').disabled = on;
  $('btn-auto').disabled = on;
  document.querySelectorAll('#auto-out button').forEach(b => { b.disabled = on; });
  $('btn-dyno-fit').disabled = on || !chosenRuns().length;
  if ($('btn-dyno-use') && !(dynoFit && $('btn-dyno-use').textContent === 'In use')) {
    $('btn-dyno-use').disabled = on;
  }
  updateOpenButton();
  updateRefControls();
  document.querySelectorAll('#tuning-out button').forEach(b => { b.disabled = on; });
  if (!on) scheduleCompute();     // something may have changed while it ran
}

function onProgress(f, m) {
  $('progress-fill').style.width = (f * 100).toFixed(0) + '%';
  if (m) $('progress-text').textContent = m;
}

let computeSeq = 0;

/* quiet: started by a change rather than a button. It leaves the buttons alone
   and gives way to anything newer. */
async function compute(quiet) {
  if (busy) return;
  quiet = quiet === true;          // a click passes its event
  const seq = ++computeSeq;
  if (!quiet) { setBusy(true); showProgress(true, 'Calculating...'); }
  try {
    const body = payload();
    const result = await runJob('/api/analyse', body, quiet ? null : onProgress);
    if (seq !== computeSeq) return;
    lastAnalysis = result;
    lastBody = body;
    renderRotor(result);
    renderTorque(result);
    renderGenerator(result, body.generator);
    renderStructure(result);
    renderChecks(result);
    updateSteps();
    await updateEnergy();
    await updateMeasured();
    renderReference();
  } catch (e) {
    if (!quiet) alert('The calculation failed:\n\n' + e.message);
    else {
      console.error(e);
      $('n-note').textContent = 'the calculation failed';
    }
  } finally {
    if (!quiet) { setBusy(false); showProgress(false); }
  }
}

async function checkConvergence() {
  if (busy) return;
  setBusy(true);
  $('card-convergence').hidden = false;
  revealCard('card-convergence');
  $('convergence-out').innerHTML = '<p class="placeholder">Calculating...</p>';
  showProgress(true, 'Checking convergence...');
  try {
    const res = await runJob('/api/convergence',
      { design: designFromForm(), wind_speed: 6.0, sections: [8, 12, 16, 24, 32, 48] }, onProgress);
    const rows = res.rows;
    let body = '', prev = null;
    rows.forEach(r => {
      const d = prev === null ? '—' : ((r.cp - prev) / prev * 100).toFixed(2) + '%';
      body += `<tr><td>${r.sections}</td><td>${r.cp.toFixed(4)}</td>` +
              `<td>${r.power.toFixed(2)}</td><td>${d}</td></tr>`;
      prev = r.cp;
    });
    const n = rows.length;
    const last = n > 1 ? Math.abs((rows[n - 1].cp - rows[n - 2].cp) / rows[n - 2].cp) * 100 : 99;
    const verdict = last < 1
      ? '<span class="badge ok">converged</span> The result changes by less than 1 % with more sections.'
      : '<span class="badge warn">not converged</span> Raise the number of sections.';
    $('convergence-out').innerHTML =
      `<div class="table-scroll"><table><thead><tr><th>Sections</th><th>Cp</th>` +
      `<th>Power <span class="u">(W)</span></th><th>Change</th></tr></thead><tbody>${body}</tbody></table></div>` +
      `<p class="note" style="margin-top:12px">${verdict}</p>`;
  } catch (e) {
    $('convergence-out').innerHTML = `<p class="warn">${esc(e.message)}</p>`;
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

async function doExport() {
  const btn = $('btn-export');
  btn.disabled = true;
  try {
    const d = designFromForm();
    const name = `blade_${(d.blade_length * 100).toFixed(0)}cm_${d.blades}blade_tsr${d.design_tsr}_${d.family}` +
      (d.tip_shape === 'straight' ? '' : `_${options.tips[d.tip_shape].short}`);
    const res = await api('/api/export', { design: d, name, stations: 25, build });
    if (res.error) throw new Error(res.error);
    if (!res.build) throw new Error('The app must be restarted: close the terminal window, double-click start.command, and reload this page.');
    lastExport = JSON.stringify([d, build]);
    updateSteps();
    loadDesignList($('design-list').value);
    $('export-out').innerHTML = `<b>Saved.</b> ${res.sections} stations in ${esc(res.path.split('/').slice(-2).join('/'))}`;
  } catch (e) {
    alert('The export failed:\n\n' + e.message);
  } finally {
    renderParts();
  }
}

async function askAI(question) {
  $('ai-answer').textContent = 'Claude is thinking... (it can take up to a minute)';
  $('btn-ai-send').disabled = true;
  try {
    const context = Object.assign(payload(), {
      measurements,
      results: lastAnalysis ? {
        rotor: lastAnalysis.rotor,
        operating: lastAnalysis.operating,
        start: lastAnalysis.start,
        best_load: lastAnalysis.best_load,
        structure: lastAnalysis.structure,
        checks: lastAnalysis.checks,
        energy: lastEnergy && {
          mean_wind: lastEnergy.mean_wind, kwh_year: lastEnergy.kwh_year,
          mean_power: lastEnergy.mean_power, hours_producing: lastEnergy.hours_producing,
          stopped_above_wind: lastEnergy.stop_wind,
        },
        measured_vs_computed: lastMeasured && !lastMeasured.error ? {
          mean_ratio: lastMeasured.mean_ratio, mean_current_ratio: lastMeasured.mean_current_ratio,
          points: lastMeasured.points,
        } : null,
      } : 'not calculated yet',
    });
    const res = await runJob('/api/ai', { question, context });
    $('ai-answer').textContent = res.answer || '(empty answer)';
  } catch (e) {
    $('ai-answer').textContent = 'Could not ask Claude:\n\n' + e.message;
  } finally {
    $('btn-ai-send').disabled = false;
  }
}

/* ----------------------------------------------------------------------- init */

function later(fn, ms) {
  clearTimeout(geomTimer);
  geomTimer = setTimeout(fn, ms);
}

async function init() {
  options = await api('/api/options');
  defaults = options.defaults;
  if (!options.hub) {
    document.body.textContent = 'The app must be restarted: close the terminal window, double-click start.command, and reload this page.';
    return;
  }
  build = Object.assign({}, defaults.build);

  bladeView = new Stage3D($('blade3d'));
  if (!bladeView.gl) {
    $('slowmo').textContent = 'The 3D view needs WebGL 2, which is turned off in this browser.';
  }
  // the bodies Fusion built, so the hub looks as it does there
  fetch('hub.json').then(r => r.json()).then(h => {
    bladeView.hubData = h;
    if (lastGeometry) refreshGeometry();
  }).catch(e => console.warn('the hub could not be loaded', e));
  initShell();
  showBuild();

  $('family').innerHTML = options.families
    .map(f => `<option value="${f.key}">${f.label}</option>`).join('');
  $('family').value = defaults.design.family;
  $('shape_tip').min = familyInfo().shape_min;
  $('flow').innerHTML = Object.keys(options.flows)
    .map(k => `<option value="${k}">${options.flows[k]}</option>`).join('');
  $('flow').value = defaults.design.flow;
  $('tip_shape').innerHTML = Object.keys(options.tips)
    .map(k => `<option value="${k}">${options.tips[k].label}</option>`).join('');
  $('tip_shape').value = defaults.design.tip_shape;

  Object.keys(SLIDERS).forEach(id => {
    const el = $(id), cfg = SLIDERS[id];
    el.value = (cfg.group ? defaults[cfg.group] : defaults.design)[id];
    showSlider(id);
    el.addEventListener('input', () => {
      showSlider(id);
      later(refreshGeometry, 150);
      // keeps the "i brug" mark in the search table on the right row
      if (cfg.group === 'drivetrain' && lastTuning) renderTuning(lastTuning);
    });
  });

  // not in SLIDERS: it changes the energy, not the blade
  const mw = $('mean_wind');
  mw.value = options.energy.mean_wind;
  const syncWind = () => { $('mean_wind_v').textContent = (+mw.value).toFixed(1); };
  syncWind();
  mw.addEventListener('input', () => {
    syncWind();
    clearTimeout(energyTimer);
    energyTimer = setTimeout(() => { updateEnergy(); updateRefEnergy(); }, 80);
  });

  GEN_FIELDS.forEach(f => { $(f).value = defaults.generator[f]; });
  $('gear_efficiency').value = defaults.drivetrain.gear_efficiency;
  defaultSource = $('gen-source').textContent.replace(/\s+/g, ' ').trim();

  setMeasurements([]);
  // carry on where the page was left
  const stored = loadLocal();
  if (stored) {
    try {
      applyState(stored);
      $('design-status').textContent = 'The settings from last time are back. ' +
                                       '"Reset" gives the app\'s defaults.';
    } catch (e) {
      console.warn('could not use the saved settings', e);
    }
  }

  $('family').addEventListener('change', applyFamily);
  $('flow').addEventListener('change', refreshGeometry);
  $('tip_shape').addEventListener('change', () => { setView('tip'); refreshGeometry(); });
  $('params').addEventListener('input', updateSteps);
  $('btn-compute').addEventListener('click', compute);
  $('btn-export').addEventListener('click', doExport);
  $('btn-convergence').addEventListener('click', checkConvergence);
  $('btn-tuning').addEventListener('click', findTuning);
  // the run list is read the first time the constants are opened
  $('dyno-folder').closest('details').addEventListener('toggle', e => {
    if (e.target.open && dynoRuns === null) loadDynoRuns();
  });
  $('btn-dyno-list').addEventListener('click', e => { e.preventDefault(); loadDynoRuns(); });
  $('btn-dyno-fit').addEventListener('click', fitDyno);
  $('btn-design-save').addEventListener('click', e => { e.preventDefault(); saveDesign(); });
  $('design-name').addEventListener('keydown', e => { if (e.key === 'Enter') saveDesign(); });
  $('btn-design-open').addEventListener('click', e => { e.preventDefault(); openDesign(); });
  $('design-list').addEventListener('change', updateOpenButton);
  $('btn-design-reset').addEventListener('click', resetToDefaults);
  $('btn-ref-set').addEventListener('click', e => { e.preventDefault(); pinCurrent(); });
  $('btn-ref-open').addEventListener('click', e => { e.preventDefault(); pinSaved(); });
  $('ref-list').addEventListener('change', updateRefControls);
  $('btn-ref-clear').addEventListener('click', e => { e.preventDefault(); clearReference(); });
  // every change to the panel is kept in this browser, and calculated again
  ['input', 'change'].forEach(ev => $('params').addEventListener(ev, () => scheduleCompute()));
  $('design-name').addEventListener('input', () => {
    clearTimeout(localTimer);
    localTimer = setTimeout(saveLocal, 200);
  });
  ['input', 'change'].forEach(ev => $('params').addEventListener(ev, () => {
    clearTimeout(localTimer);
    localTimer = setTimeout(saveLocal, 200);
  }));
  window.addEventListener('pagehide', saveLocal);
  $('btn-ai-send').addEventListener('click', () => askAI($('ai-question').value));
  $('ai-question').addEventListener('keydown', e => {
    if (e.key === 'Enter') askAI($('ai-question').value);
  });
  window.addEventListener('resize', () => later(redrawAll, 150));

  // the measurement table: typing, removing a row, adding one
  $('measure-rows').addEventListener('input', e => {
    const el = e.target;
    if (!el.dataset.k) return;
    measureRows[+el.dataset.i][el.dataset.k] = el.value;
    el.classList.toggle('bad', readRow(measureRows[+el.dataset.i]).bad[el.dataset.k]);
    measurementsChanged();
  });
  $('measure-rows').addEventListener('click', e => {
    const btn = e.target.closest('button.remove');
    if (!btn) return;
    measureRows.splice(+btn.dataset.i, 1);
    if (!measureRows.length) measureRows.push(blankRow());
    renderMeasureRows();
    measurementsChanged();
  });
  $('btn-measure-add').addEventListener('click', () => {
    measureRows.push(blankRow());
    renderMeasureRows();
    $('measure-rows').querySelector('tr:last-child input').focus();
  });

  // the reference from last time, shown again with the next analysis
  reference = loadReference();
  renderReference();
  if (reference) updateRefEnergy();

  $('btn-auto').addEventListener('click', findAuto);
  // QBlade's Schmitz optimisation sets each section to its best glide angle;
  // here one angle is used for the whole blade, so take the one at 75 % radius
  $('build').addEventListener('input', () => { readBuild(); renderParts(); later(refreshGeometry, 150); });
  $('btn-alpha-best').addEventListener('click', () => {
    if (!lastGeometry) return;
    const el = $('design_alpha');
    el.value = Math.round(lastGeometry.section.alpha_best * 2) / 2;
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
  drawEmptyCharts();
  await refreshGeometry();
  tab = 'checks';
  setTab(tab);
  goToStep('rotor');
  scheduleCompute(0);
  await loadDesignList();
}

function drawEmptyCharts() {
  ['chart-cp', 'chart-power', 'chart-torque'].forEach(id =>
    drawChart($(id), { empty: 'Press "Calculate performance"' }));
}

init();
