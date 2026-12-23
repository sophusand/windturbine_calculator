/* The frame around the calculations: one step at a time, the tabs with results,
   the instrument strip under the 3D stage, and keeping the results up to date.
   Loaded before app.js, which owns the state and everything that is drawn. */

const STEPS = ['rotor', 'blade', 'tip', 'check', 'export'];
const STEP_VIEW = { rotor: 'rotor', blade: 'blade', tip: 'tip', check: 'rotor', export: 'rotor' };
const TAB_OF_CARD = { 'card-tuning': 'generator', 'card-convergence': 'rotor' };
let step = 'rotor';
let tab = 'checks';

function setView(mode) {
  bladeView.setMode(mode);
  ['rotor', 'blade', 'tip', 'hub'].forEach(m => {
    $('v3d-' + m).classList.toggle('on', m === mode);
    $('v3d-' + m).setAttribute('aria-pressed', m === mode);
  });
  $('btn-play').hidden = mode !== 'rotor';
  $('slowmo').hidden = mode !== 'rotor';
  $('btn-wake').hidden = mode !== 'rotor';
  showLegend();
}

function setTab(name) {
  tab = name;
  document.querySelectorAll('#tabs button').forEach(b => {
    b.classList.toggle('on', b.dataset.tab === name);
    b.setAttribute('aria-selected', b.dataset.tab === name);
  });
  showParts();
}

/* Everything marked with data-for belongs to one step; in "Check" the results
   are also split over tabs. The cards' own hidden attribute is app.js' business
   (a search that has not been run), so this uses a class. */
function showParts() {
  document.body.dataset.step = step;
  document.querySelectorAll('[data-for]').forEach(el => {
    const on = el.dataset.for === step && (!el.dataset.tab || el.closest('#tabs') || el.dataset.tab === tab);
    el.classList.toggle('off', !on);
  });
  $('results').scrollTop = 0;
  redrawAll();       // a canvas has no width while it is hidden
}

function goToStep(name) {
  step = name;
  document.querySelectorAll('#steps button').forEach(b =>
    b.dataset.step === name ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'));
  const i = STEPS.indexOf(name);
  $('btn-back').disabled = i === 0;
  $('btn-next').hidden = i === STEPS.length - 1;
  $('params').scrollTop = 0;
  setView(STEP_VIEW[name]);
  showParts();
}

/* A search shows its card: bring its step and tab forward. */
function revealCard(id) {
  if (TAB_OF_CARD[id]) setTab(TAB_OF_CARD[id]);
  requestAnimationFrame(() => $(id).scrollIntoView({ behavior: 'smooth', block: 'nearest' }));
}

/* ------------------------------------------------------ the instrument strip */

/* What the turbine does at one wind speed, from rest: straight lines between
   the analysed winds, as the energy over a year counts it. */
function stateAt(result, v) {
  const start = result.start.wind, cut = result.cutout;
  if (start === null || v < start - 1e-9) return { power: 0, rpm: 0, note: 'too little wind to start' };
  if (v > cut.wind + 1e-9) {
    return { power: 0, rpm: 0, note: cut.reason === 'current' ? 'stopped: too much current' : 'stopped: too much wind' };
  }
  const row = o => ({ v: o.wind, power: o.delivered_power,
    rpm: !o.ok || !o.starts ? 0 : o.trapped ? o.reached_rpm : o.rotor_rpm, trapped: o.trapped });
  const rows = result.operating.map(row);
  let i = rows.findIndex(r => r.v >= v - 1e-9);
  if (i < 0) i = rows.length - 1;
  const b = rows[i], a = rows[Math.max(i - 1, 0)], f = b.v > a.v ? (v - a.v) / (b.v - a.v) : 1;
  return { power: a.power + f * (b.power - a.power), rpm: a.rpm + f * (b.rpm - a.rpm),
           note: (f > 0.5 ? b : a).trapped ? 'held down by the load' : '' };
}

/* The forces and the vortices in the 3D view, at the wind and speed shown now. */
let loads = null, loadsKey = '', loadsTimer = null, loadsError = '';

function updateLoads(v, rpm) {
  if (!bladeView.gl || !(bladeView.showLoads || bladeView.showWake) || !analysisIsCurrent()) return;
  const ask = { design: designFromForm(), wind: v, rpm }, key = JSON.stringify(ask);
  if (key === loadsKey) return;
  loadsKey = key;
  clearTimeout(loadsTimer);
  loadsTimer = setTimeout(async () => {
    let out;
    try { out = await api('/api/loads', ask); } catch (e) { out = { error: 'no connection to the app' }; }
    if (key !== loadsKey) return;                  // the slider has moved on
    loadsError = !out.error ? ''
      : /unknown endpoint|ukendt endpoint|no connection/.test(out.error)
        ? 'The app must be restarted: close the terminal window, double-click start.command, and reload this page.'
        : `The forces could not be calculated: ${out.error}`;
    if (out.error) { out = null; loadsKey = ''; }
    loads = out;
    bladeView.setLoads(out);
    showLegend();
  }, 60);
}

function showLegend() {
  const force = bladeView.showLoads && !!loads, wake = bladeView.showWake && !!loads && bladeView.mode === 'rotor';
  const failed = !!loadsError && (bladeView.showLoads || (bladeView.showWake && bladeView.mode === 'rotor'));
  $('legend').hidden = !force && !wake && !failed;
  $('legend-error').hidden = !failed;
  $('legend-error').textContent = loadsError;
  $('legend-loads').hidden = !force;
  $('legend-wake').hidden = !wake;
  if (force) {
    $('load-max').textContent = `${Math.max(...loads.r.map((_, i) => Math.hypot(loads.fn[i], loads.ft[i]))).toFixed(1)} N/m`;
    $('load-thrust').textContent = `${loads.thrust.toFixed(1)} N`;
    $('load-torque').textContent = `${loads.torque.toFixed(2)} Nm`;
  }
  if (wake) {
    $('legend-wake').textContent = loads.rpm > 0
      ? 'The vortices from the blade tips are carried back with the wind. The faster the rotor turns, the closer together they are.'
      : 'No tip vortices: the rotor stands still in this wind.';
  }
}

function updateStrip() {
  const v = +$('wind').value, r = lastAnalysis;
  $('wind_v').textContent = v.toFixed(1);
  $('strip').classList.toggle('stale', !!r && !analysisIsCurrent());
  if (!r) { bladeView.setWind(v, 0); return; }
  const s = stateAt(r, v);
  $('n-power').textContent = s.power.toFixed(1);
  $('n-rpm').textContent = s.rpm.toFixed(0);
  $('n-note').textContent = s.note || 'electrical power';
  $('n-note').classList.toggle('alert', !!s.note);
  $('n-start').textContent = fix(r.start.wind, 1);
  const e = lastEnergy;
  $('n-kwh').textContent = e ? fix(e.kwh_year, e.kwh_year < 10 ? 1 : 0) : '—';
  $('n-mean').textContent = `at ${(+$('mean_wind').value).toFixed(1)} m/s on average`;
  bladeView.setWind(v, s.rpm);
  updateLoads(v, s.rpm);
}

/* ------------------------------------------------- results that follow along */

let quietTimer = null, quietRunning = false, quietTried = '';

/* Recalculate a moment after the last change. Never twice for the same input,
   so a design the solver refuses is not tried over and over. */
function scheduleCompute(ms = 600) {
  clearTimeout(quietTimer);
  quietTimer = setTimeout(async () => {
    const want = JSON.stringify(payload());
    if (busy || quietRunning || analysisIsCurrent() || want === quietTried) return;
    quietTried = want;
    quietRunning = true;
    try { await compute(true); } finally { quietRunning = false; }
    scheduleCompute(50);
  }, ms);
}

/* ----------------------------------------------------------------------- setup */

function initShell() {
  document.querySelectorAll('#steps button').forEach(b => b.addEventListener('click', () => goToStep(b.dataset.step)));
  document.querySelectorAll('#tabs button').forEach(b => b.addEventListener('click', () => setTab(b.dataset.tab)));
  $('btn-next').addEventListener('click', () => goToStep(STEPS[STEPS.indexOf(step) + 1]));
  $('btn-back').addEventListener('click', () => goToStep(STEPS[STEPS.indexOf(step) - 1]));
  ['rotor', 'blade', 'tip', 'hub'].forEach(m => $('v3d-' + m).addEventListener('click', () => setView(m)));
  $('btn-lines').addEventListener('click', () => {
    bladeView.setLines(!bladeView.lines);
    $('btn-lines').classList.toggle('on', bladeView.lines);
    $('btn-lines').setAttribute('aria-pressed', bladeView.lines);
  });
  [['btn-loads', 'showLoads'], ['btn-wake', 'showWake']].forEach(([id, what]) => $(id).addEventListener('click', () => {
    bladeView.setEffect(what, !bladeView[what]);
    $(id).classList.toggle('on', bladeView[what]);
    $(id).setAttribute('aria-pressed', bladeView[what]);
    showLegend();
    updateStrip();
  }));
  const play = () => { $('btn-play').textContent = bladeView.playing ? 'Stop the rotor' : 'Turn the rotor'; };
  $('btn-play').addEventListener('click', () => { bladeView.setPlaying(!bladeView.playing); play(); });
  play();
  $('wind').addEventListener('input', updateStrip);

  document.querySelectorAll('#tip-cards button').forEach(b => b.addEventListener('click', () => {
    $('tip_shape').value = b.dataset.tip;
    $('tip_shape').dispatchEvent(new Event('change', { bubbles: true }));
  }));
  // the search for a blade and the search for a gear share this choice
  $('within_tested2').addEventListener('change', () => { $('within_tested').checked = $('within_tested2').checked; });
  $('within_tested').addEventListener('change', () => { $('within_tested2').checked = $('within_tested').checked; });

  // the two drawers over the page
  const drawers = { 'btn-designs': 'design-file', 'btn-ai': 'card-ai' };
  const close = () => Object.entries(drawers).forEach(([b, d]) => {
    $(d).hidden = true;
    $(b).setAttribute('aria-expanded', 'false');
  });
  Object.entries(drawers).forEach(([b, d]) => $(b).addEventListener('click', () => {
    const open = $(d).hidden;
    close();
    $(d).hidden = !open;
    $(b).setAttribute('aria-expanded', open);
    if (open) $(d).querySelector('input').focus();
  }));
  document.querySelectorAll('.close').forEach(b => b.addEventListener('click', close));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  $('results').addEventListener('pointerdown', close);
  $('blade3d').addEventListener('pointerdown', close);
}
