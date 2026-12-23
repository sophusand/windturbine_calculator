/* Vindmølle Designer -- UI logic */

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
  out.innerHTML = !p ? 'Appen skal genstartes: luk terminalvinduet, dobbeltklik på start.command, og genindlæs siden.'
    : p.problem ? esc(p.problem)
    : `<b>YBlade laver:</b><ul>${p.lines.map(l => `<li>${esc(l)}</li>`).join('')}</ul>`;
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
  set('rotor', `${(d.blade_length * 100).toFixed(0)} cm · ${d.blades} blade · TSR ${d.design_tsr.toFixed(1)}`);
  set('blade', `${familyInfo().label.replace(/\s*\(.*\)\s*$/, '')} · ${d.design_alpha.toFixed(1)}°`);
  set('tip', options.tips[d.tip_shape].short);
  const current = analysisIsCurrent();
  if (!lastAnalysis || !current) set('check', 'regner...');
  else {
    const open = lastAnalysis.checks.filter(c => c.state !== 'ok').length;
    set('check', open ? `${open} ting at se på` : 'alt er i orden', open ? 'stale' : 'done');
  }
  const exported = lastExport === JSON.stringify([d, build]);
  set('export', exported ? 'gemt i exports/' : lastExport ? 'ændret siden eksport' : 'til Fusion 360',
      exported ? 'done' : lastExport ? 'stale' : '');
  updateStrip();
  renderReady(current);
  if (lastAnalysis) {
    $('checks-note').innerHTML = current ? 'Gennemgå listen, før du eksporterer og printer.'
      : '<b>Du har ændret noget.</b> Listen bliver opdateret om et øjeblik.';
  }
}

/* The same list in short, next to the export button. */
function renderReady(current) {
  const open = current ? lastAnalysis.checks.filter(c => c.state !== 'ok') : [];
  $('export-ready').innerHTML = !current ? '<p class="derived">Regner på bladet...</p>'
    : !open.length ? '<p class="derived">Alle punkter på listen er i orden.</p>'
    : `<p class="warn">Se på det her, før du printer: ${open.map(c => esc(c.title.toLowerCase())).join(', ')}. ` +
      `Listen står under trin 4.</p>`;
}

function renderChecks(result) {
  const word = { ok: 'OK', warn: 'Se på', bad: 'Ret' };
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
  $('club-hub-note').textContent = `Wing Grabber-navet til ${d.blades} blade passer til alle bladlængder. ` +
    'Trin 4 viser, om foden kan holde.';
  const R = d.hub_radius + d.blade_length;
  $('rotor-derived').innerHTML =
    `Rotor-radius <b>${R.toFixed(2)} m</b> &middot; ` +
    `diameter <b>${(2 * R).toFixed(2)} m</b> &middot; ` +
    `fejet areal <b>${(Math.PI * R * R).toFixed(2)} m²</b>`;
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
    ? 'Vingen ender i et lige snit. Vælg en anden form for at runde den af.'
    : `De yderste <b>${mm(t.length)} mm</b> formes` +
      (t.shape === 'swept' ? `, og spidsen peger <b>${mm(t.sweep)} mm</b> bagud` : '') +
      `. Den ender <b>${mm(t.end_chord)} mm</b> bred og ${(t.end_thickness * 1000).toFixed(1)} mm tyk.` +
      (t.length < d.tip_length - 1e-9 ? ' Længden kan højst være en fjerdedel af bladet.' : '') +
      (t.shape === 'swept' && t.sweep < d.tip_sweep - 1e-9
        ? ' Fejningen kan højst være halvdelen af længden, ellers hænger printet for meget.' : '');

  const s = g.section;
  const margin = s.alpha_stall - d.design_alpha;
  $('section-derived').innerHTML =
    `Ved 75 % radius i ${g.design_wind.toFixed(0)} m/s (Re ${(s.reynolds / 1000).toFixed(0)}.000): ` +
    `løft <b>${s.cl.toFixed(2)}</b>, glidetal <b>${s.glide.toFixed(0)}</b>. ` +
    `Bedst muligt er ${s.glide_best.toFixed(0)} ved ${s.alpha_best.toFixed(1)}°. ` +
    `<b>${margin.toFixed(1)}°</b> til stall.`;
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
    `<th>Korde <span class="u">(mm)</span></th><th>Vridning <span class="u">(°)</span></th><th>Tykkelse <span class="u">(%)</span></th><th>Tykkelse <span class="u">(mm)</span></th>` +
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
    title: 'Korde', series: [{ points: g.radius.map((r, i) => [r * 1000, g.chord[i] * 1000]) }],
    xLabel: 'radius (mm)', yLabel: 'korde (mm)', yZero: true,
  });
  drawChart($('chart-twist'), {
    title: 'Vridning',
    series: [{ points: g.radius.map((r, i) => [r * 1000, g.twist[i]]), color: CHART_COLORS[1] }],
    xLabel: 'radius (mm)', yLabel: 'vridning (°)',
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
    i ? { legend: false } : { label: 'reference (stiplet)', legendColor: REF_INK }, s));
}

function renderRotor(result) {
  const cp = result.chart.cp;
  const refCp = reference ? reference.result.chart.cp : null;
  const color = windColors(cp, refCp);
  const byWind = c => Object.keys(c).sort((a, b) => +a - +b);
  drawChart($('chart-cp'), {
    title: 'Virkningsgrad mod spidshastighedsforhold',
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
    `<div class="table-scroll"><table><thead><tr><th>Vind <span class="u">(m/s)</span></th><th>Bedste TSR</th>` +
    `<th>Rotor <span class="u">(o/min)</span></th><th>Cp</th><th>Effekt <span class="u">(W)</span></th><th>Startmoment <span class="u">(mNm)</span></th>` +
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
    title: 'Effekt',
    series: [
      { label: 'rotoren kan give', points: rotorPts(result), color: CHART_COLORS[0] },
      { label: 'elektrisk ud', points: elecPts(result), color: CHART_COLORS[1] },
      { label: 'målt', points: measurements.map(m => [m.wind, m.power]), color: MEASURED_COLOR,
        pointsOnly: true, markerRadius: 4.5 },
    ].concat(ref ? refSeries([{ points: rotorPts(ref), color: CHART_COLORS[0] },
                              { points: elecPts(ref), color: CHART_COLORS[1] }]) : []),
    xLabel: 'vindhastighed (m/s)', yLabel: 'effekt (W)', yZero: true,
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
  series.push({ label: 'gear + generator + belastning', points: result.chart.load_line,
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
  if (pts.length) series.push({ label: 'arbejdspunkt', points: pts, color: '#f3f6f7',
                                pointsOnly: true, markerRadius: 5 });
  drawChart($('chart-torque'), {
    title: 'Rotorens moment mod omdrejninger',
    series, xLabel: 'rotor (o/min)', yLabel: 'moment (Nm)', yZero: true,
  });
}

function renderGenerator(result, gen) {
  const ops = result.operating;
  const limit = result.limits.tip_speed;
  const pick = ops.find(o => o.ok && o.wind === 6) || ops.find(o => o.ok);
  const start = result.start;

  let stats = '';
  if (pick) {
    stats += `<div class="stat"><div class="k">Ved ${pick.wind.toFixed(0)} m/s</div>` +
             `<div class="v">${pick.power.toFixed(1)} W</div>` +
             `<div class="x">${pick.current.toFixed(2)} A &middot; ${pick.voltage.toFixed(1)} V</div></div>`;
    stats += `<div class="stat"><div class="k">Generator</div>` +
             `<div class="v">${pick.gen_rpm.toFixed(0)}</div>` +
             `<div class="x">o/min &middot; rotor ${pick.rotor_rpm.toFixed(0)}</div></div>`;
  }
  stats += `<div class="stat"><div class="k">Starter selv fra</div><div class="v">` +
           (start.wind ? start.wind.toFixed(1) + ' m/s' : '—') + `</div>` +
           `<div class="x">kræver ${(start.torque_needed * 1000).toFixed(0)} mNm på rotoren</div></div>`;
  const bl = result.best_load.find(b => b.wind === 6) || result.best_load[0];
  if (bl) {
    stats += `<div class="stat"><div class="k">Bedste modstand ved ${bl.wind.toFixed(0)} m/s</div>` +
             `<div class="v">${bl.load_ohm.toFixed(0)} Ω</div>` +
             `<div class="x">${bl.power.toFixed(1)} W ved ${bl.current.toFixed(2)} A</div></div>`;
  }
  // filled in by renderEnergy, which also runs on its own when the mean wind moves
  stats += `<div class="stat" id="stat-energy"><div class="k">Energi pr. år</div><div class="v">—</div></div>`;
  $('gen-summary').innerHTML = `<div class="summary-grid">${stats}</div>`;

  const body = ops.map(o => {
    if (!o.ok) {
      return `<tr><td>${o.wind.toFixed(1)}</td><td colspan="7" class="placeholder">` +
             `ingen stabil drift — vinden er for svag til denne belastning</td></tr>`;
    }
    const state = !o.starts ? ' <span class="badge warn">skub</span>'
      : o.trapped ? ' <span class="badge warn">hænger</span>' : '';
    return `<tr><td>${o.wind.toFixed(1)}${state}</td>` +
           `<td>${o.rotor_rpm.toFixed(0)}</td><td>${o.tsr.toFixed(1)}</td>` +
           `<td class="${o.beyond_tested ? 'bad' : ''}">${o.gen_rpm.toFixed(0)}</td>` +
           `<td class="${o.over_current ? 'bad' : ''}">${o.current.toFixed(2)}</td>` +
           `<td>${o.voltage.toFixed(1)}</td><td>${o.power.toFixed(1)}</td>` +
           `<td class="${o.tip_speed > limit ? 'bad' : ''}">${o.tip_speed.toFixed(0)}</td></tr>`;
  }).join('');

  let notes = '';
  if (ops.some(o => o.ok && !o.starts)) {
    notes += `<p class="warn"><b>Skub:</b> i den vind kan rotoren ikke selv overvinde ` +
             `friktionen i gear og generator fra stilstand, men den bliver ved med at køre, ` +
             `hvis et vindstød eller et skub får den i gang.</p>`;
  }
  if (ops.some(o => o.ok && o.trapped)) {
    notes += `<p class="warn"><b>Hænger:</b> med belastningen tilsluttet bliver rotoren holdt ` +
             `fast ved lav hastighed, hvor bladene er i stall. Tilslut belastningen, når ` +
             `den er oppe i fart — eller brug en højere modstand.</p>`;
  }
  if (ops.some(o => o.ok && o.over_current)) {
    notes += `<p class="warn">Rød strøm er over ${gen.max_current.toFixed(1)} A — mere end ` +
             `generatoren er afprøvet med. Brug en højere modstand i den vind.</p>`;
  }
  if (ops.some(o => o.ok && o.beyond_tested)) {
    notes += `<p class="warn">Røde generator-omdrejninger ligger over de ` +
             `${gen.tested_rpm.toFixed(0)} o/min, den er målt ved. Tallene dér er regnet ` +
             `videre fra målingerne, ikke målt.</p>`;
  }
  $('gen-table').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>Vind <span class="u">(m/s)</span></th><th>Rotor <span class="u">(o/min)</span></th>` +
    `<th>TSR</th><th>Generator <span class="u">(o/min)</span></th><th>Strøm <span class="u">(A)</span></th><th>Spænding <span class="u">(V)</span></th>` +
    `<th>Effekt <span class="u">(W)</span></th><th>Spids <span class="u">(m/s)</span></th></tr></thead><tbody>${body}</tbody></table></div>` +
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
  const hours = n => Math.round(n).toLocaleString('da-DK');
  $('stat-energy').innerHTML =
    `<div class="k">Energi pr. år ved ${e.mean_wind.toFixed(1)} m/s</div>` +
    `<div class="v">${fix(kwh, kwh < 10 ? 1 : 0)} kWh</div>` +
    `<div class="x">middeleffekt ${fix(e.mean_power, 1)} W</div>`;

  $('energy-out').hidden = false;
  const byCurrent = result.cutout.reason === 'current';
  $('energy-note').innerHTML =
    `Vinden er fordelt efter en Rayleigh-fordeling med gennemsnit ${e.mean_wind.toFixed(1)} m/s. ` +
    `Mellem vindhastighederne i tabellen er effekten læst af på en ret linje. Kun den effekt, ` +
    `møllen selv når op på fra stilstand, tæller med: i vind, hvor den ikke selv starter, giver ` +
    `den 0. Så producerer møllen i ca. ${hours(e.hours_producing)} timer om året. ` +
    (byCurrent
      ? `<b>Fra ${e.stop_wind.toFixed(1)} m/s regnes møllen som stoppet</b>, fordi strømmen der ` +
        `når ${(+$('max_current').value).toFixed(1)} A — mere end generatoren er afprøvet med. `
      : `<b>Over ${e.stop_wind.toFixed(0)} m/s regnes møllen som stoppet</b> — stop den i hård vind. `) +
    `Den vind giver ingen energi (ca. ${hours(e.hours_stopped)} timer om året). ` +
    `Den virkelige mølle giver nok 10–25 % mindre.`;
  drawChart($('chart-energy'), {
    title: 'Energi pr. år fordelt på vindhastighed',
    series: [{ label: 'kWh/år', points: e.bins.map(b => [b.wind, b.kwh]), barWidth: 1 }],
    xLabel: 'vindhastighed (m/s)', yLabel: 'energi (kWh/år)', yZero: true,
  });
  $('energy-warn').innerHTML = byCurrent
    ? `<p class="warn">Strømgrænsen koster energi: en højere modstand eller et lavere gear holder ` +
      `strømmen nede, så møllen kan køre i stærkere vind. "Find bedste gear og modstand" afprøver det.</p>`
    : '';
}

function renderStructure(result) {
  const cases = result.structure || [];
  if (!cases.length) { $('structure-out').innerHTML = '<p class="placeholder">Ingen data.</p>'; return; }
  const limit = result.limits.tip_speed;
  let html = '';
  cases.forEach(s => {
    const sf = s.safety_factor;
    const badge = sf === null ? '' : sf >= 4 ? '<span class="badge ok">god margin</span>'
      : sf >= 2 ? '<span class="badge warn">acceptabel</span>'
      : '<span class="badge bad">for lav</span>';
    const fast = s.tip_speed > limit;
    html +=
      `<p class="note" style="margin-top:10px"><strong>${s.case === 'med last' ? 'Med belastning' : 'Uden belastning (løbsk)'}` +
      ` ved ${s.wind.toFixed(0)} m/s</strong> &middot; ${s.rpm.toFixed(0)} o/min ${badge}</p>` +
      `<div class="summary-grid">` +
      `<div class="stat"><div class="k">Spidshastighed</div>` +
      `<div class="v" style="${fast ? 'color:var(--bad)' : ''}">${s.tip_speed.toFixed(0)} m/s</div>` +
      `<div class="x">${(s.tip_speed * 3.6).toFixed(0)} km/t</div></div>` +
      `<div class="stat"><div class="k">Største spænding</div><div class="v">${s.max_stress.toFixed(1)} MPa</div>` +
      `<div class="x">sikkerhedsfaktor ${fix(sf, 1)}</div></div>` +
      `<div class="stat"><div class="k">Træk i bladroden</div><div class="v">${s.root_pull.toFixed(0)} N</div>` +
      `<div class="x">blad på ${(s.blade_mass * 1000).toFixed(0)} g</div></div>` +
      `<div class="stat"><div class="k">Spidsen bøjer højst</div><div class="v">${(s.tip_deflection * 1000).toFixed(0)} mm</div>` +
      `<div class="x">mod tårnet</div></div>` +
      `</div>`;
  });
  html += `<p class="note" style="margin-top:12px">Regnet for PETG printet stående ` +
          `(lagene på tværs af bladet), 4 vægge og ca. 25 % fyld. Trækket i bladroden er ` +
          `det, navets fastgørelse skal kunne holde.</p>`;
  if (cases.some(s => s.tip_speed > limit)) {
    html += `<p class="warn">Hold altid belastningen tilsluttet, og stop møllen i hård vind. ` +
            `Uden belastning er det kun friktionen, der bremser rotoren, og spidserne ` +
            `når farlige hastigheder.</p>`;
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
    `<tr>${cell(r, i, 'wind', 'fx 5')}${cell(r, i, 'power', 'fx 7,5')}${cell(r, i, 'current', '')}` +
    `<td class="calc"></td><td class="calc"></td><td class="calc"></td>` +
    `<td><button class="remove" data-i="${i}" title="Fjern målingen">×</button></td></tr>`).join('');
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
  below: 'under den svageste vind med drift',
  zero: 'beregnet 0 W',
  none: 'ingen drift i beregningen',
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
      : `<span class="reason">${p.reason === 'above' ? `over ${res.winds[1]} m/s, ikke beregnet`
                                                     : REASONS[p.reason]}</span>`;
    calc[2].textContent = fix(p.computed_current, 2);
  });

  const out = $('measure-summary');
  const chart = $('chart-measure');
  chart.hidden = !(lastAnalysis && measurements.length);
  if (!measurements.length) {
    out.innerHTML = `<p class="note">Skriv vind og effekt for hver måling; strømmen kan ` +
                    `udelades. Målingerne gemmes sammen med designet.</p>`;
    return;
  }
  if (!lastAnalysis) {
    out.innerHTML = `<p class="placeholder">Tryk <strong>Beregn ydelse</strong> for at ` +
                    `sammenligne med beregningen.</p>`;
    return;
  }
  if (lastMeasured && lastMeasured.error) {
    out.innerHTML = `<p class="warn">${esc(lastMeasured.error)}</p>`;
  } else if (res) {
    let stats = `<div class="stat"><div class="k">Målt / beregnet</div>` +
                `<div class="v">${res.mean_ratio === null ? '—' : pct(res.mean_ratio)}</div>` +
                `<div class="x">gennemsnit af ${res.used} ${res.used === 1 ? 'måling' : 'målinger'}</div></div>`;
    if (res.mean_current_ratio !== null) {
      stats += `<div class="stat"><div class="k">Strøm, målt / beregnet</div>` +
               `<div class="v">${pct(res.mean_current_ratio)}</div>` +
               `<div class="x">gennemsnit af ${res.current_used} ${res.current_used === 1 ? 'måling' : 'målinger'}</div></div>`;
    }
    const left = res.points.length - res.used;
    out.innerHTML = `<div class="summary-grid">${stats}</div>` +
      `<p class="note">Den beregnede effekt er læst af på en ret linje mellem vindhastighederne ` +
      `i tabellen ovenfor` + (lastBody ? `, med gear ${lastBody.drivetrain.gear_ratio.toFixed(2)} og ` +
      `${lastBody.drivetrain.load_ohm.toFixed(1)} Ω — er målingerne lavet med noget andet, passer ` +
      `sammenligningen ikke` : '') + `. Appen regner med, at den rigtige mølle giver 10–25 % ` +
      `mindre end beregnet, altså 75–90 %.` +
      (left ? ` ${left} ${left === 1 ? 'måling er' : 'målinger er'} ikke med i gennemsnittet, ` +
              `fordi beregningen ikke har noget at sammenligne med ved den vind.` : '') + `</p>`;
  }
  drawMeasureChart(lastAnalysis);
}

function drawMeasureChart(result) {
  const chart = $('chart-measure');
  if (chart.hidden) return;
  const top = Math.max(8, ...measurements.map(m => Math.ceil(m.wind)));
  const ops = result.operating.filter(o => o.ok && o.wind <= top);
  drawChart(chart, {
    title: 'Elektrisk effekt: beregnet og målt',
    series: [
      { label: 'beregnet', points: ops.map(o => [o.wind, o.power]), color: CHART_COLORS[1] },
      { label: '75 % af beregnet', points: ops.map(o => [o.wind, 0.75 * o.power]),
        color: '#9db1bf', dashed: true, markers: false },
      { label: 'målt', points: measurements.map(m => [m.wind, m.power]), color: MEASURED_COLOR,
        pointsOnly: true, markerRadius: 5 },
    ],
    xLabel: 'vindhastighed (m/s)', yLabel: 'effekt (W)', yZero: true,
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
    `${res.tried} kombinationer af gear ${range(res.gears)} og modstand ${range(res.loads)} Ω ` +
    `er afprøvet på bladet, som det så ud, da du trykkede, og sorteret efter energi pr. år ved ` +
    `${res.mean_wind.toFixed(1)} m/s gennemsnitsvind — regnet som i boksen "Energi pr. år": kun ` +
    `det, møllen selv når op på, og stoppet når strømmen passerer ${lim.max_current.toFixed(1)} A.` +
    (res.within_tested ? ` ${res.too_fast} kombinationer er sorteret fra, fordi generatoren ville ` +
                         `køre over ${lim.tested_rpm.toFixed(0)} o/min ved 8 m/s.` : '');
  $('tuning-note').textContent = note;

  const kwh = v => fix(v, v < 10 ? 1 : 0);
  const row = (c, label) => {
    const inUse = sameSetting(c);
    const action = inUse ? '<span class="badge ok">i brug</span>'
      : `<button data-gear="${c.gear_ratio}" data-load="${c.load_ohm}">Brug</button>`;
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
  const curRow = res.current_in_best ? '' : row(cur, sameSetting(cur) ? 'nu' : 'før');

  let html = res.best.length ? '' :
    `<p class="warn">Ingen kombination holder sig under de målte omdrejninger for dette blad. ` +
    `Fjern fluebenet ved "Kun inden for de målte omdrejninger" for at se dem alle.</p>`;
  html +=
    `<div class="table-scroll"><table><thead><tr><th>#</th><th>Gear</th><th>Modstand <span class="u">(Ω)</span></th>` +
    `<th>Energi <span class="u">(kWh/år)</span></th><th>4 m/s <span class="u">(W)</span></th>` +
    `<th>6 m/s <span class="u">(W)</span></th><th>8 m/s <span class="u">(W)</span></th>` +
    `<th>Starter <span class="u">(m/s)</span></th><th>Stopper <span class="u">(m/s)</span></th>` +
    `<th>Største strøm <span class="u">(A)</span></th>` +
    `<th>Generator ved 8 m/s <span class="u">(o/min)</span></th><th>Spids <span class="u">(m/s)</span></th><th></th>` +
    `</tr></thead><tbody>${body}${curRow}</tbody></table></div>`;

  html += `<p class="note" style="margin-top:12px">"Starter" er den svageste vind, møllen selv ` +
          `går i gang i; i svagere vind giver den 0 W. "Stopper" er vinden, hvor strømmen når ` +
          `${lim.max_current.toFixed(1)} A (— betyder først ved ${lim.stop_wind.toFixed(0)} m/s). ` +
          `"Største strøm" og "Spids" er de højeste med belastning, før møllen stopper.` +
          (curRow ? ' Den sidste række er det, skyderne stod på, da du søgte.' : '') + `</p>`;
  const shown = res.best.concat([cur]);
  if (shown.some(c => c.beyond_tested)) {
    html += `<p class="warn">Røde generator-omdrejninger ligger over de ${lim.tested_rpm.toFixed(0)} o/min, ` +
            `generatoren er målt ved. Tallene dér er regnet videre fra målingerne` +
            (res.within_tested ? '.' : ` — sæt flueben ved "Kun inden for de målte omdrejninger" ` +
             `for kun at se kombinationer, der holder sig under.`) + `</p>`;
  }
  if (shown.some(c => c.fast_tip)) {
    html += `<p class="warn">Røde spidshastigheder er over ${lim.tip_speed.toFixed(0)} m/s. ` +
            `Stop møllen i hård vind.</p>`;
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
    `${res.tried} blade er afprøvet med TSR ${f.design_tsr.toFixed(1)}, ${f.blades} blade på ` +
    `${(f.blade_length * 100).toFixed(0)} cm og ${esc(fam ? fam.label : f.family)}, hvert med det gear og ` +
    `den modstand, der passer det bedst` + (res.within_tested ? ' inden for de målte omdrejninger' : '') +
    `, og sorteret efter energi pr. år ved ${res.mean_wind.toFixed(1)} m/s. ` +
    `<b>Anbefalet</b> er det letteste blad, der giver mindst ${((1 - res.near) * 100).toFixed(0)} % af ` +
    `den bedste energi: forskellene er langt mindre end beregningens egen usikkerhed, og et lettere ` +
    `blad koster mindre plastik. Alle er regnet igen i fuld opløsning og tjekket for styrke ` +
    `(sikkerhedsfaktor mindst ${res.limits.min_safety}) og en spids på mindst ${res.limits.min_tip_mm} mm.`;
  const kwh = v => fix(v, v < 10 ? 1 : 0);
  const rows = res.best.map((c, i) => {
    const d = c.design;
    const tag = i === 0 && c.near_best ? '<span class="badge rec">anbefalet</span>'
      : c.most_energy ? '<span class="badge ok">mest energi</span>' : '';
    const sf = Math.min(...[c.safety_loaded, c.safety_free].filter(v => v !== null));
    return `<tr><td>${tag}</td><td>${d.design_alpha.toFixed(1)}</td>` +
      (thick ? `<td>${(d.shape_root * 100).toFixed(0)} / ${(d.shape_tip * 100).toFixed(0)}</td>` : '') +
      `<td>${(d.chord_max * 1000).toFixed(0)}</td>` +
      `<td>${c.gear_ratio.toFixed(2)}</td><td>${c.load_ohm.toFixed(1)}</td><td>${kwh(c.kwh_year)}</td>` +
      `<td>${fix(c.start_wind, 1)}</td><td>${fix(c.power['6'], 1)}</td>` +
      `<td class="${c.beyond_tested ? 'bad' : ''}">${fix(c.gen_rpm_8, 0)}</td>` +
      `<td>${fix(c.blade_mass_g, 0)}</td><td>${fix(sf, 1)}</td>` +
      `<td><button data-i="${i}">Brug</button></td></tr>`;
  }).join('');
  let html = res.best.length ? '' :
    `<p class="warn">Ingen af bladene var stærke nok. Prøv en kortere vinge eller en anden profil.</p>`;
  html += `<div class="table-scroll"><table><thead><tr><th></th><th>Vinkel <span class="u">(°)</span></th>` +
    (thick ? `<th>Tykkelse rod/spids <span class="u">(%)</span></th>` : '') +
    `<th>Største korde <span class="u">(mm)</span></th><th>Gear</th><th>Modstand <span class="u">(Ω)</span></th>` +
    `<th>Energi <span class="u">(kWh/år)</span></th><th>Starter <span class="u">(m/s)</span></th>` +
    `<th>6 m/s <span class="u">(W)</span></th><th>Generator ved 8 m/s <span class="u">(o/min)</span></th>` +
    `<th>Vægt <span class="u">(g)</span></th><th>Sikkerhed</th><th></th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>`;
  html += `<p class="note" style="margin-top:12px">"Brug" sætter bladet, gearet og modstanden på ` +
          `skyderne og regner igen — gem gerne det nuværende design eller sæt det som reference først. ` +
          `Vægten er for ét blad printet med 4 vægge og ca. 25 % fyld.</p>`;
  if (res.best.some(c => c.beyond_tested)) {
    html += `<p class="warn">Røde generator-omdrejninger er over de ${res.limits.tested_rpm.toFixed(0)} o/min, ` +
            `generatoren er målt ved. Sæt flueben ved "Kun inden for de målte omdrejninger" til venstre, ` +
            `og søg igen for kun at se blade, der holder sig under.</p>`;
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
  $('auto-out').innerHTML = '<p class="placeholder">Afprøver blade — det tager omkring et minut...</p>';
  revealCard('card-auto');
  showProgress(true, 'Finder det bedste blad...');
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
  $('tuning-out').innerHTML = '<p class="placeholder">Afprøver kombinationer...</p>';
  revealCard('card-tuning');
  showProgress(true, 'Finder bedste gear og modstand...');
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

const MONTHS = ['jan.', 'feb.', 'mar.', 'apr.', 'maj', 'jun.', 'jul.', 'aug.', 'sep.', 'okt.', 'nov.', 'dec.'];
// decimals the number inputs get, so "Brug disse" does not fill them with noise
const FIT_DEC = { ke: 3, v_drop: 3, r0: 3, r1: 3, max_current: 2, tested_rpm: 0,
                  friction0: 4, friction1: 4 };

let dynoRuns = null;
let dynoFit = null;

function runDate(iso) {
  const m = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d)/.exec(iso || '');
  return m ? `${+m[3]}. ${MONTHS[+m[2] - 1]} ${m[1]} kl. ${m[4]}:${m[5]}` : '';
}

async function loadDynoRuns() {
  const box = $('dyno-runs');
  box.innerHTML = '<p class="placeholder">Læser mappen...</p>';
  $('dyno-out').innerHTML = '';
  dynoFit = null;
  try {
    const res = await api('/api/dyno/runs', { folder: $('dyno-folder').value });
    if (res.error) throw new Error(res.error);
    $('dyno-folder').value = res.folder;
    dynoRuns = res.runs;
  } catch (e) {
    dynoRuns = [];
    box.innerHTML = `<p class="placeholder">Kunne ikke læse kørslerne: ${esc(e.message)}</p>`;
    updateDynoButton();
    return;
  }
  if (!dynoRuns.length) {
    box.innerHTML = '<p class="placeholder">Ingen kørsler med en steps.csv i mappen.</p>';
    updateDynoButton();
    return;
  }
  box.innerHTML = dynoRuns.map((r, i) => {
    const amps = r.levels.map(a => +a.toFixed(2)).join(' / ');
    const tags = (r.simulated ? ' <span class="badge warn">simuleret</span>' : '') +
                 (r.status && r.status !== 'completed' ? ' <span class="badge muted">stoppet før tid</span>' : '');
    return `<label class="check"><input type="checkbox" data-i="${i}">` +
           `<span><span class="name">${esc(r.name)}</span>${tags}<br>` +
           `<span class="hint">${runDate(r.started)} &middot; ${r.points} målinger ved ${amps} A</span></span></label>`;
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
  out.innerHTML = '<p class="placeholder">Tilpasser...</p>';
  try {
    const res = await api('/api/dyno/fit', { folder: $('dyno-folder').value, runs: chosenRuns() });
    if (res.error) throw new Error(res.error);
    dynoFit = res;
    renderDynoFit();
  } catch (e) {
    dynoFit = null;
    out.innerHTML = `<p class="warn">Kunne ikke tilpasse: ${esc(e.message)}</p>`;
  }
}

function renderDynoFit() {
  const f = dynoFit, g = f.generator, fr = f.friction;
  const amps = f.levels.filter(a => a > 0).map(a => +a.toFixed(1)).join(' og ');
  const row = (label, key, value, extra) =>
    `<tr><td>${label}</td><td>${fix(+$(key).value, FIT_DEC[key])}</td>` +
    `<td>${fix(value, FIT_DEC[key])}${extra || ''}</td></tr>`;
  const frRows = fr
    ? row('Friktion ved start', 'friction0', fr.friction0, ` <span class="hint">±${fr.scatter.toFixed(3)}</span>`) +
      row('Friktion pr. 1000', 'friction1', fr.friction1)
    : '';
  let html =
    `<p class="fit-note"><b>${f.points}</b> målinger fra ${f.runs.length} ` +
    `${f.runs.length === 1 ? 'kørsel' : 'kørsler'}, heraf ${f.loaded_points} ved ${amps} A, ` +
    `${f.rpm_range[0].toFixed(0)}–${f.rpm_range[1].toFixed(0)} o/min. Modellen rammer de målte ` +
    `spændinger med <b>${f.rms_error.toFixed(2)} V</b> i gennemsnit (rms), højst ` +
    `${f.max_error.toFixed(2)} V. Uden belastning er spændingen ${f.open_circuit_drop.toFixed(2)} V ` +
    `under tomgangsspændingen gange omdrejningerne.</p>` +
    `<table><thead><tr><th>Konstant</th><th>Nu</th><th>Målt</th></tr></thead><tbody>` +
    row('Tomgangsspænding', 'ke', g.ke) + row('Spændingsfald', 'v_drop', g.v_drop) +
    row('Indre modstand', 'r0', g.r0) + row('Modstand pr. 1000', 'r1', g.r1) +
    row('Største strøm', 'max_current', g.max_current) + row('Målt op til', 'tested_rpm', g.tested_rpm) +
    frRows + `</tbody></table>`;
  if (+$('max_current').value > g.max_current + 1e-9) {
    html += `<p class="warn">Største strøm bliver ${g.max_current.toFixed(2)} A — den højeste strøm i ` +
            `målingerne. Over den viser appen strømmen med rødt, og søgningen efter gear og ` +
            `modstand forkaster flere kombinationer.</p>`;
  }
  if (fr) {
    html += `<p class="warn">Friktionen spreder ±${fr.scatter.toFixed(3)} Nm omkring den tilpassede ` +
            `linje (målt fra ${fr.min.toFixed(3)} til ${fr.max.toFixed(3)} Nm), fordi vejecellens ` +
            `nulpunkt flyttede sig mellem niveauerne. Det er lige så meget som selve friktionen, ` +
            `så den bruges kun, hvis du sætter flueben.</p>` +
            `<label class="check"><input type="checkbox" id="dyno-use-friction"> Brug også friktionen</label>`;
  } else {
    html += `<p class="warn">Der er for få målinger uden belastning til at tilpasse friktionen. ` +
            `Den bliver, som den er.</p>`;
  }
  html += `<button id="btn-dyno-use" class="ghost">Brug disse</button>`;
  $('dyno-out').innerHTML = html;
  $('btn-dyno-use').addEventListener('click', useDynoFit);
  // ticking the friction after "Brug disse" is a new choice to apply
  if (fr) $('dyno-use-friction').addEventListener('change', () => {
    $('btn-dyno-use').textContent = 'Brug disse';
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
    `Tilpasset til ${f.runs.join(', ')} (0–${f.generator.max_current.toFixed(1)} A, op til ` +
    `${f.generator.tested_rpm.toFixed(0)} o/min). ` +
    (withFriction ? 'Friktionen er også fra målingerne, men usikker: ' +
                    `±${f.friction.scatter.toFixed(3)} Nm.`
                  : 'Friktionen er ikke ændret — den afgør, hvor svag vind møllen kan starte i.');
  renderDynoFit();
  const btn = $('btn-dyno-use');
  btn.textContent = 'I brug';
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
  if (useClubHub()) moved.push(`nav-radius (nu ${options.hub.root} mm)`);
  showBuild();

  if (!designOnly) {
    const dt = s.drivetrain || {};
    ['gear_ratio', 'load_ohm'].forEach(id => setSlider(id, dt[id]));
    if (num(dt.gear_efficiency)) $('gear_efficiency').value = dt.gear_efficiency;
    extra.drivetrain = {};
    Object.keys(dt).filter(k => !FORM_DRIVE.includes(k)).forEach(k => { extra.drivetrain[k] = dt[k]; });
    const g = s.generator || {};
    GEN_FIELDS.forEach(f => { if (num(g[f])) $(f).value = g[f]; });
    $('gen-source').textContent = typeof s.generator_source === 'string' && s.generator_source
      ? s.generator_source : defaultSource;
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
    list.innerHTML = '<option value="">Kunne ikke læse designs/</option>';
    $('ref-list').innerHTML = list.innerHTML;
    updateOpenButton();
    updateRefControls();
    return;
  }
  const opt = (source, d) =>
    `<option value="${esc(source + '/' + d.name)}" data-source="${source}" data-name="${esc(d.name)}"` +
    ` title="${esc(runDate(d.saved))}">${esc(d.name)}</option>`;
  let html = `<option value="">${res.designs.length || res.exports.length
    ? 'Vælg et design...' : 'Ingen gemte designs endnu'}</option>`;
  if (res.designs.length) {
    html += `<optgroup label="Gemte designs">${res.designs.map(d => opt('design', d)).join('')}</optgroup>`;
  }
  if (res.exports.length) {
    html += `<optgroup label="Eksporterede vinger (kun bladet)">` +
            `${res.exports.map(d => opt('export', d)).join('')}</optgroup>`;
  }
  list.innerHTML = html;
  if (select && [...list.options].some(o => o.value === select)) list.value = select;
  updateOpenButton();

  // a reference needs generator and load, so exported blades are not offered
  const refList = $('ref-list'), keep = refList.value;
  refList.innerHTML = `<option value="">${res.designs.length ? 'Vælg et gemt design...'
                                                              : 'Ingen gemte designs endnu'}</option>` +
    res.designs.map(d => `<option value="${esc(d.name)}" title="${esc(runDate(d.saved))}">${esc(d.name)}</option>`).join('');
  if ([...refList.options].some(o => o.value === keep)) refList.value = keep;
  updateRefControls();
}

async function saveDesign() {
  const name = $('design-name').value.trim();
  if (!name) {
    alert('Skriv et navn til designet først.');
    $('design-name').focus();
    return;
  }
  try {
    const state = currentState();
    let res = await api('/api/designs/save', state);
    if (res.exists) {
      if (!confirm(`Der findes allerede et design, der hedder "${res.name}". Vil du erstatte det?`)) return;
      res = await api('/api/designs/save', Object.assign(state, { overwrite: true }));
    }
    if (res.error) throw new Error(res.error);
    $('design-name').value = res.name;
    $('design-status').textContent = `Gemt som "${res.name}" ${runDate(res.saved)} i mappen designs/.`;
    saveLocal();
    await loadDesignList('design/' + res.name);
  } catch (e) {
    alert('Kunne ikke gemme designet:\n\n' + e.message);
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
    alert('Kunne ikke åbne designet:\n\n' + e.message);
    return;
  }
  const moved = applyState(s, source === 'export');
  if (source === 'export') {
    $('design-name').value = s.name;
    saveLocal();
  }
  $('design-status').textContent = (source === 'export'
    ? `Bladet fra eksporten "${s.name}" er åbnet. Generator, gear, belastning og ` +
      `gennemsnitsvind er ikke ændret — de er ikke med i en eksport.`
    : `Åbnet "${s.name}"` + (s.saved ? `, gemt ${runDate(s.saved)}.` : '.')) +
    (moved.length ? ` Skyderne kunne ikke vise den gemte værdi præcist og er sat til ` +
                    `den nærmeste: ${moved.join(', ')}.` : '');
  await refreshGeometry();
  compute(true);
}

function resetToDefaults() {
  if (!confirm('Sæt alle skydere og felter tilbage til appens standard? ' +
               (measurements.length ? 'De målte punkter bliver også fjernet. ' : '') +
               'Dine gemte designs bliver ikke ændret.')) return;
  applyState(Object.assign({}, defaults, { name: '', measurements: [],
    mean_wind: options.energy.mean_wind, generator_source: defaultSource }));
  $('design-list').value = '';
  updateOpenButton();
  $('design-status').textContent = 'Alt er sat tilbage til standard.';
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
  // "NACA 44xx (anbefalet til små blade)": the advice would be a bracket inside a bracket
  const family = fam ? fam.label.replace(/\s*\(.*\)\s*$/, '') : d.family;
  return `blad ${(d.blade_length * 100).toFixed(0)} cm, TSR ${d.design_tsr.toFixed(1)}, ` +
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

/* "Sæt som reference": the design as it was analysed, not as the sliders may
   have been moved since. */
function pinCurrent() {
  if (!lastAnalysis || !lastBody || busy) return;
  // the card describes the blade and gear anyway, so no made-up name is needed
  setReference($('design-name').value.trim() || 'uden navn', lastBody, lastAnalysis, 'shown');
}

/* A saved design has no results in its file, so it is analysed first. */
async function pinSaved() {
  const name = $('ref-list').value;
  if (!name || busy) return;
  setBusy(true);
  showProgress(true, `Beregner referencen "${name}"...`);
  try {
    const s = await api('/api/designs/open', { name, source: 'design' });
    if (s.error) throw new Error(s.error);
    const body = { design: s.design, generator: s.generator, drivetrain: s.drivetrain };
    const result = await runJob('/api/analyse', body, onProgress);
    setReference(s.name, body, result, 'saved');
    $('ref-list').value = '';
  } catch (e) {
    alert('Kunne ikke bruge designet som reference:\n\n' + e.message);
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
    ? `Reference: <b>${esc(reference.name)}</b>, sat ${runDate(reference.set)}.`
    : lastAnalysis ? '' : 'Tryk <strong>Beregn ydelse</strong> først.';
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
    ...[4, 6, 8].map(v => ({ label: `Effekt ved ${v} m/s`, unit: 'W', get: n => n.power[v], dec: 1, better: 1 })),
    { label: 'Starter selv fra', unit: 'm/s', get: n => n.start, dec: 1, better: -1 },
    { label: `Energi pr. år ved ${mw.toFixed(1)} m/s`, unit: 'kWh', get: n => n.kwh,
      dec: Math.min(ref.kwh ?? 99, now && now.kwh !== null ? now.kwh : 99) < 10 ? 1 : 0, better: 1 },
    { label: 'Stopper ved strømgrænsen', unit: 'm/s', get: n => n.stop, dec: 1, better: 1 },
    { label: 'Største strøm før stop', unit: 'A', get: n => n.max_current, dec: 2, better: 0 },
    { label: 'Spidshastighed ved 8 m/s', unit: 'm/s', get: n => n.tip8, dec: 0,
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
    `Referencen er <b>${esc(reference.name)}</b> (${esc(describeState(reference.state))}), ` +
    `${reference.from === 'saved' ? 'regnet ud fra det gemte design' : 'sat'} ${runDate(reference.set)}. ` +
    `Dens kurver er stiplede i graferne for virkningsgrad, effekt og moment` +
    (lastAnalysis && !sameCurve(reference.result.chart.load_line, lastAnalysis.chart.load_line)
      ? `; i momentgrafen er dens gear og belastning den prikkede grå linje.` : '.');

  let html = now ? '' : `<p class="placeholder">Tryk <strong>Beregn ydelse</strong> for at ` +
                        `sammenligne det nuværende design med referencen.</p>`;
  html +=
    `<div class="table-scroll"><table class="ref-table"><thead><tr><th></th><th>Nu</th>` +
    `<th>Reference</th><th>Forskel</th></tr></thead><tbody>${body}</tbody></table></div>`;
  html += `<p class="note" style="margin-top:12px">Forskellen er "nu" i forhold til referencen. ` +
          `Effekt og energi er elektrisk, med hver sit gear og belastning, og regnet som i ` +
          `"Energi pr. år": det, møllen selv når op på, og stoppet ved strømgrænsen. Strøm og ` +
          `spidshastighed er med belastningen tilsluttet; rødt er over ${tipLimit.toFixed(0)} m/s ` +
          `i spidsen. Energi pr. år er for begge regnet ved gennemsnitsvinden på skyderen.</p>`;
  if (nowGen && GEN_FIELDS.some(f => Math.abs((+nowGen[f]) - (+refGen[f])) > 1e-9)) {
    html += `<p class="warn">Referencen er regnet med andre generatorkonstanter end det viste ` +
            `resultat. En del af forskellen kommer derfra, ikke fra bladet eller gearet.</p>`;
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
  if ($('btn-dyno-use') && !(dynoFit && $('btn-dyno-use').textContent === 'I brug')) {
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
  if (!quiet) { setBusy(true); showProgress(true, 'Beregner...'); }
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
    if (!quiet) alert('Beregningen fejlede:\n\n' + e.message);
    else {
      console.error(e);
      $('n-note').textContent = 'beregningen fejlede';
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
  $('convergence-out').innerHTML = '<p class="placeholder">Beregner...</p>';
  showProgress(true, 'Tjekker konvergens...');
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
      ? '<span class="badge ok">konvergeret</span> Resultatet ændrer sig under 1 % ved flere sektioner.'
      : '<span class="badge warn">ikke konvergeret</span> Hæv antallet af sektioner.';
    $('convergence-out').innerHTML =
      `<div class="table-scroll"><table><thead><tr><th>Sektioner</th><th>Cp</th>` +
      `<th>Effekt <span class="u">(W)</span></th><th>Ændring</th></tr></thead><tbody>${body}</tbody></table></div>` +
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
    const name = `vinge_${(d.blade_length * 100).toFixed(0)}cm_${d.blades}blade_tsr${d.design_tsr}_${d.family}` +
      (d.tip_shape === 'straight' ? '' : `_${options.tips[d.tip_shape].short}`);
    const res = await api('/api/export', { design: d, name, stations: 25, build });
    if (res.error) throw new Error(res.error);
    if (!res.build) throw new Error('Appen skal genstartes: luk terminalvinduet, dobbeltklik på start.command, og genindlæs siden.');
    lastExport = JSON.stringify([d, build]);
    updateSteps();
    loadDesignList($('design-list').value);
    $('export-out').innerHTML = `<b>Gemt.</b> ${res.sections} stationer i ${esc(res.path.split('/').slice(-2).join('/'))}`;
  } catch (e) {
    alert('Eksport fejlede:\n\n' + e.message);
  } finally {
    renderParts();
  }
}

async function askAI(question) {
  $('ai-answer').textContent = 'Claude tænker... (det kan tage op til et minut)';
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
      } : 'ikke beregnet endnu',
    });
    const res = await runJob('/api/ai', { question, context });
    $('ai-answer').textContent = res.answer || '(tomt svar)';
  } catch (e) {
    $('ai-answer').textContent = 'Kunne ikke spørge Claude:\n\n' + e.message;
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
    document.body.textContent = 'Appen skal genstartes: luk terminalvinduet, dobbeltklik på start.command, og genindlæs siden.';
    return;
  }
  build = Object.assign({}, defaults.build);

  bladeView = new Stage3D($('blade3d'));
  if (!bladeView.gl) {
    $('slowmo').textContent = '3D-visningen kræver WebGL 2, som er slået fra i denne browser.';
  }
  // the bodies Fusion built, so the hub looks as it does there
  fetch('hub.json').then(r => r.json()).then(h => {
    bladeView.hubData = h;
    if (lastGeometry) refreshGeometry();
  }).catch(e => console.warn('navet kunne ikke hentes', e));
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
      $('design-status').textContent = 'Indstillingerne fra sidste gang er hentet igen. ' +
                                       '"Nulstil" giver appens standard.';
    } catch (e) {
      console.warn('kunne ikke bruge de gemte indstillinger', e);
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
    drawChart($(id), { empty: 'Tryk "Beregn ydelse"' }));
}

init();
