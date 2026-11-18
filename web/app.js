/* Vindmølle Designer -- UI logic */

/* scale: what the slider value is multiplied by for display (m -> mm, ratio -> %). */
const SLIDERS = {
  blade_length: { dec: 2 }, hub_radius: { dec: 3 }, blades: { dec: 0 },
  design_tsr: { dec: 1 },
  shape_root: { dec: 1, scale: 100 }, shape_tip: { dec: 1, scale: 100 },
  design_alpha: { dec: 1 }, chord_max: { dec: 0, scale: 1000 },
  gear_ratio: { dec: 2, group: 'drivetrain' }, load_ohm: { dec: 1, group: 'drivetrain' },
  sections: { dec: 0 },
};
const GEN_FIELDS = ['ke', 'v_drop', 'r0', 'r1', 'friction0', 'friction1', 'max_current'];

let options = null;
let defaults = null;
let lastAnalysis = null;
let lastEnergy = null;
let lastTuning = null;
let busy = false;
let geomTimer = null;
let energyTimer = null;
let energySeq = 0;

const $ = id => document.getElementById(id);
const api = async (path, body) => {
  const res = await fetch(path, body
    ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
    : {});
  return res.json();
};
const fix = (v, d) => (v === null || v === undefined || !Number.isFinite(v)) ? '—' : v.toFixed(d);

/* ------------------------------------------------------------ state <-> form */

function designFromForm() {
  return {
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
  };
}

function generatorFromForm() {
  const g = Object.assign({}, defaults.generator);
  GEN_FIELDS.forEach(f => { g[f] = +$(f).value; });
  return g;
}

function drivetrainFromForm() {
  return Object.assign({}, defaults.drivetrain, {
    gear_ratio: +$('gear_ratio').value,
    load_ohm: +$('load_ohm').value,
    gear_efficiency: +$('gear_efficiency').value,
  });
}

function payload() {
  return { design: designFromForm(), generator: generatorFromForm(), drivetrain: drivetrainFromForm() };
}

function familyInfo() {
  return options.families.find(f => f.key === $('family').value);
}

/* A new family starts from its own thicknesses: SG6043 and E387 are thinner
   sections than NACA 44xx, and their sliders reach down to 8 %. */
function applyFamily() {
  const f = familyInfo();
  if (f.shape_is_thickness) {
    $('shape_root').max = f.shape_max;
    $('shape_tip').min = f.shape_min;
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

/* --------------------------------------------------------------- blade shape */

async function refreshGeometry() {
  const d = designFromForm();
  const R = d.hub_radius + d.blade_length;
  $('rotor-derived').innerHTML =
    `Rotor-radius <b>${R.toFixed(2)} m</b> &middot; ` +
    `diameter <b>${(2 * R).toFixed(2)} m</b> &middot; ` +
    `fejet areal <b>${(Math.PI * R * R).toFixed(2)} m²</b>`;
  $('thickness-controls').hidden = !familyInfo().shape_is_thickness;

  const g = await api('/api/geometry', { design: d });
  if (g.error) return;

  const s = g.section;
  const margin = s.alpha_stall - d.design_alpha;
  $('section-derived').innerHTML =
    `Ved 75 % radius i ${g.design_wind.toFixed(0)} m/s (Re ${(s.reynolds / 1000).toFixed(0)}.000): ` +
    `løft <b>${s.cl.toFixed(2)}</b>, glidetal <b>${s.glide.toFixed(0)}</b>. ` +
    `Bedst muligt er ${s.glide_best.toFixed(0)} ved ${s.alpha_best.toFixed(1)}°. ` +
    `<b>${margin.toFixed(1)}°</b> til stall.`;

  drawChart($('chart-chord'), {
    title: 'Korde', series: [{ points: g.radius.map((r, i) => [r * 1000, g.chord[i] * 1000]) }],
    xLabel: 'radius (mm)', yLabel: 'korde (mm)', yZero: true,
  });
  drawChart($('chart-twist'), {
    title: 'Vridning',
    series: [{ points: g.radius.map((r, i) => [r * 1000, g.twist[i]]), color: '#c2612f' }],
    xLabel: 'radius (mm)', yLabel: 'vridning (°)',
  });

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

/* ------------------------------------------------------------------- results */

function renderRotor(result) {
  const cp = result.chart.cp;
  drawChart($('chart-cp'), {
    title: 'Virkningsgrad mod spidshastighedsforhold',
    series: Object.keys(cp).sort((a, b) => +a - +b)
      .map(v => ({ label: `${v} m/s`, points: cp[v], markers: false })),
    xLabel: 'TSR', yLabel: 'Cp', yZero: true,
  });

  const shown = result.rotor.filter(r => r.wind <= 8);
  const out = result.operating.filter(o => o.ok && o.wind <= 8);
  drawChart($('chart-power'), {
    title: 'Effekt',
    series: [
      { label: 'rotoren kan give', points: shown.map(r => [r.wind, r.power_max]) },
      { label: 'elektrisk ud', points: out.map(o => [o.wind, o.power]), color: '#c2612f' },
    ],
    xLabel: 'vindhastighed (m/s)', yLabel: 'effekt (W)', yZero: true,
  });

  const body = result.rotor.map(r =>
    `<tr><td>${r.wind.toFixed(1)}</td><td>${r.tsr_best.toFixed(1)}</td>` +
    `<td>${r.rpm_best.toFixed(0)}</td><td>${r.cp_max.toFixed(3)}</td>` +
    `<td>${r.power_max.toFixed(1)}</td><td>${(r.static_torque * 1000).toFixed(0)}</td></tr>`).join('');
  $('perf-table').innerHTML =
    `<div class="table-scroll"><table><thead><tr><th>Vind <span class="u">(m/s)</span></th><th>Bedste TSR</th>` +
    `<th>Rotor <span class="u">(o/min)</span></th><th>Cp</th><th>Effekt <span class="u">(W)</span></th><th>Startmoment <span class="u">(mNm)</span></th>` +
    `</tr></thead><tbody>${body}</tbody></table></div>`;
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
  const speeds = Object.keys(curves).sort((a, b) => +a - +b);
  const xMax = Math.max(...result.chart.load_line.map(p => p[0]));
  const series = speeds.map(v => ({
    label: `${v} m/s`, points: curves[v].filter(p => p[0] <= xMax), markers: false,
  }));
  series.push({ label: 'gear + generator + belastning', points: result.chart.load_line,
                color: '#7a828c', dashed: true, markers: false });
  // mark where each wind speed settles
  const pts = result.operating
    .filter(o => o.ok && byNumericKey(curves, o.wind))
    .map(o => [o.rotor_rpm, interpAt(byNumericKey(curves, o.wind), o.rotor_rpm)])
    .filter(p => p[1] !== null);
  if (pts.length) series.push({ label: 'arbejdspunkt', points: pts, color: '#a52a2a',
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
                                       mean_wind: +$('mean_wind').value });
  if (seq !== energySeq) return;  // the slider has moved on since
  if (e.error) {
    $('energy-out').hidden = false;
    $('energy-warn').innerHTML = `<p class="warn">${e.error}</p>`;
    return;
  }
  lastEnergy = e;
  renderEnergy(e, lastAnalysis);
}

function renderEnergy(e, result) {
  const kwh = e.kwh_year;
  const hours = n => Math.round(n).toLocaleString('da-DK');
  $('stat-energy').innerHTML =
    `<div class="k">Energi pr. år ved ${e.mean_wind.toFixed(1)} m/s</div>` +
    `<div class="v">${fix(kwh, kwh < 10 ? 1 : 0)} kWh</div>` +
    `<div class="x">middeleffekt ${fix(e.mean_power, 1)} W</div>`;

  $('energy-out').hidden = false;
  $('energy-note').innerHTML =
    `Vinden er fordelt efter en Rayleigh-fordeling med gennemsnit ${e.mean_wind.toFixed(1)} m/s. ` +
    `Mellem vindhastighederne i tabellen er effekten læst af på en ret linje, og under den ` +
    `laveste vind, møllen kører i, er den sat til 0. Så producerer møllen i ca. ` +
    `${hours(e.hours_producing)} timer om året. <b>Over ${e.stop_wind.toFixed(0)} m/s regnes møllen som ` +
    `stoppet</b> — stop den i hård vind — så den vind giver ingen energi ` +
    `(ca. ${hours(e.hours_stopped)} timer om året). Den virkelige mølle giver nok 10–25 % mindre.`;
  drawChart($('chart-energy'), {
    title: 'Energi pr. år fordelt på vindhastighed',
    series: [{ label: 'kWh/år', points: e.bins.map(b => [b.wind, b.kwh]), barWidth: 1 }],
    xLabel: 'vindhastighed (m/s)', yLabel: 'energi (kWh/år)', yZero: true,
  });

  // energy from wind where the generator runs above its tested current
  let warn = '';
  const over = result.operating.find(o => o.ok && o.over_current && o.wind <= e.stop_wind);
  if (over) {
    const from = Math.floor(over.wind);
    const part = e.bins.filter(b => b.from >= from).reduce((a, b) => a + b.kwh, 0);
    if (part > 0) {
      warn = `<p class="warn">Fra ca. ${from} m/s er strømmen højere, end generatoren er ` +
             `afprøvet med (rød i tabellen). ${fix(part, part < 10 ? 1 : 0)} kWh af årets energi ` +
             `(${fix(kwh > 0 ? part / kwh * 100 : 0, 0)} %) kommer fra den vind og er derfor usikker.</p>`;
    }
  }
  $('energy-warn').innerHTML = warn;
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

/* ------------------------------------------------------ best gear and load */

const sameSetting = c =>
  Math.abs(c.gear_ratio - +$('gear_ratio').value) < 1e-6 &&
  Math.abs(c.load_ohm - +$('load_ohm').value) < 1e-6;

function renderTuning(res) {
  const lim = res.limits;
  const rej = res.rejected;
  const range = a => `${Math.min(...a)}–${Math.max(...a)}`;
  let note =
    `${res.tried} kombinationer af gear ${range(res.gears)} og modstand ${range(res.loads)} Ω ` +
    `er afprøvet på bladet, som det så ud, da du trykkede. Kravene: strømmen er højst ` +
    `${lim.max_current.toFixed(1)} A i al vind op til ${lim.current_wind.toFixed(0)} m/s, og ` +
    `rotoren kommer selv fra stilstand op på sit arbejdspunkt ved ${lim.start_wind.toFixed(0)} m/s` +
    (res.within_tested ? `, og generatoren kører højst ${lim.tested_rpm.toFixed(0)} o/min ved 8 m/s` : '') +
    `. ${res.passed} kombinationer holder (${rej.current} gav for meget strøm, ` +
    `${rej.start} kom ikke selv i gang` + (res.within_tested ? `, ${rej.rpm} kørte for hurtigt` : '') +
    `). Sorteret efter energi pr. år ved ${res.mean_wind.toFixed(1)} m/s gennemsnitsvind.`;
  $('tuning-note').textContent = note;

  const kwh = v => fix(v, v < 10 ? 1 : 0);
  const row = (c, label) => {
    const inUse = sameSetting(c);
    const action = inUse ? '<span class="badge ok">i brug</span>'
      : `<button data-gear="${c.gear_ratio}" data-load="${c.load_ohm}">Brug</button>`;
    return `<tr><td>${label}</td><td>${c.gear_ratio.toFixed(2)}</td><td>${c.load_ohm.toFixed(1)}</td>` +
           `<td>${kwh(c.kwh_year)}</td>` +
           ['4', '6', '8'].map(v => `<td>${fix(c.power[v], 1)}</td>`).join('') +
           `<td>${fix(c.start_wind, 1)}</td>` +
           `<td class="${c.max_current > lim.max_current ? 'bad' : ''}">${c.max_current.toFixed(2)}</td>` +
           `<td class="${c.beyond_tested ? 'bad' : ''}">${fix(c.gen_rpm_8, 0)}</td>` +
           `<td class="${c.fast_tip ? 'bad' : ''}">${c.tip_speed.toFixed(0)}</td>` +
           `<td>${action}</td></tr>`;
  };
  const body = res.best.map((c, i) => row(c, `${i + 1}`)).join('');
  const cur = res.current;
  const why = { current: 'for meget strøm', start: `starter ikke selv ved ${lim.start_wind.toFixed(0)} m/s`,
                rpm: 'generatoren kører for hurtigt' };
  const curLabel = sameSetting(cur) ? 'nu' : 'før';

  let html = res.best.length ? '' :
    `<p class="warn">Ingen kombination holder kravene for dette blad. Prøv et andet blad, ` +
    `eller fjern fluebenet ved "Kun inden for de målte omdrejninger".</p>`;
  html +=
    `<div class="table-scroll"><table><thead><tr><th>#</th><th>Gear</th><th>Modstand <span class="u">(Ω)</span></th>` +
    `<th>Energi <span class="u">(kWh/år)</span></th><th>4 m/s <span class="u">(W)</span></th>` +
    `<th>6 m/s <span class="u">(W)</span></th><th>8 m/s <span class="u">(W)</span></th>` +
    `<th>Starter <span class="u">(m/s)</span></th><th>Største strøm <span class="u">(A)</span></th>` +
    `<th>Generator ved 8 m/s <span class="u">(o/min)</span></th><th>Spids <span class="u">(m/s)</span></th><th></th>` +
    `</tr></thead><tbody>${body}${row(cur, curLabel)}</tbody></table></div>`;

  html += `<p class="note" style="margin-top:12px">"Starter" er den svageste vind, møllen selv ` +
          `går i gang i. "Største strøm" og "Spids" er de højeste med belastning i vind op til ` +
          `${lim.current_wind.toFixed(0)} m/s. Den sidste række er det, skyderne stod på, da du søgte` +
          (cur.ok ? '.' : ` — den holder ikke kravene: ${cur.rejected.map(r => why[r]).join(' og ')}.`) + `</p>`;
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

/* Put a row's gear and load on the sliders and recompute with them. */
function useSetting(gear, load) {
  [['gear_ratio', gear], ['load_ohm', load]].forEach(([id, v]) => {
    $(id).value = v;
    $(id + '_v').textContent = (+$(id).value).toFixed(SLIDERS[id].dec);
  });
  if (lastTuning) renderTuning(lastTuning);
  compute();
}

async function findTuning() {
  setBusy(true);
  $('card-tuning').hidden = false;
  $('tuning-note').textContent = '';
  $('tuning-out').innerHTML = '<p class="placeholder">Afprøver kombinationer...</p>';
  $('card-tuning').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  showProgress(true, 'Finder bedste gear og modstand...');
  try {
    const body = Object.assign(payload(), { mean_wind: +$('mean_wind').value,
                                            within_tested: $('within_tested').checked });
    lastTuning = await runJob('/api/tuning', body, onProgress);
    renderTuning(lastTuning);
  } catch (e) {
    $('tuning-out').innerHTML = `<p class="warn">${e.message}</p>`;
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

/* -------------------------------------------------------------------- actions */

/* The analysis and the search share the progress bar, and "Brug" starts an
   analysis, so only one of them runs at a time. */
function setBusy(on) {
  busy = on;
  $('btn-compute').disabled = on;
  $('btn-tuning').disabled = on;
  document.querySelectorAll('#tuning-out button').forEach(b => { b.disabled = on; });
}

function onProgress(f, m) {
  $('progress-fill').style.width = (f * 100).toFixed(0) + '%';
  if (m) $('progress-text').textContent = m;
}

async function compute() {
  if (busy) return;
  setBusy(true);
  showProgress(true, 'Beregner...');
  try {
    const body = payload();
    const result = await runJob('/api/analyse', body, onProgress);
    lastAnalysis = result;
    renderRotor(result);
    renderTorque(result);
    renderGenerator(result, body.generator);
    renderStructure(result);
    await updateEnergy();
  } catch (e) {
    alert('Beregningen fejlede:\n\n' + e.message);
  } finally {
    setBusy(false);
    showProgress(false);
  }
}

async function checkConvergence() {
  const btn = $('btn-convergence');
  btn.disabled = true;
  $('card-convergence').hidden = false;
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
    $('convergence-out').innerHTML = `<p class="warn">${e.message}</p>`;
  } finally {
    btn.disabled = false;
    showProgress(false);
  }
}

async function doExport() {
  const btn = $('btn-export');
  btn.disabled = true;
  try {
    const d = designFromForm();
    const name = `vinge_${(d.blade_length * 100).toFixed(0)}cm_tsr${d.design_tsr}_${d.family}`;
    const res = await api('/api/export', { design: d, name, stations: 25 });
    if (res.error) throw new Error(res.error);
    alert(`Eksporteret til:\n\n${res.path}\n\n` +
          `${res.sections} stationer med ${res.points} profilpunkter i hver.\n\n` +
          `Importér filen i Fusion 360 med YBlade v3: Utilities -> Add-Ins -> ` +
          `Scripts and Add-Ins -> YBlade_v3 -> Run -> Choose blade file.`);
  } catch (e) {
    alert('Eksport fejlede:\n\n' + e.message);
  } finally {
    btn.disabled = false;
  }
}

async function askAI(question) {
  $('card-ai').hidden = false;
  $('card-ai').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  $('ai-answer').textContent = 'Claude tænker... (det kan tage op til et minut)';
  $('btn-ai-send').disabled = true;
  try {
    const context = Object.assign(payload(), {
      results: lastAnalysis ? {
        rotor: lastAnalysis.rotor,
        operating: lastAnalysis.operating,
        start: lastAnalysis.start,
        best_load: lastAnalysis.best_load,
        structure: lastAnalysis.structure,
        energy: lastEnergy && {
          mean_wind: lastEnergy.mean_wind, kwh_year: lastEnergy.kwh_year,
          mean_power: lastEnergy.mean_power, hours_producing: lastEnergy.hours_producing,
          stopped_above_wind: lastEnergy.stop_wind,
        },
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

  $('family').innerHTML = options.families
    .map(f => `<option value="${f.key}">${f.label}</option>`).join('');
  $('family').value = defaults.design.family;
  $('shape_tip').min = familyInfo().shape_min;
  $('flow').innerHTML = Object.keys(options.flows)
    .map(k => `<option value="${k}">${options.flows[k]}</option>`).join('');
  $('flow').value = defaults.design.flow;

  Object.keys(SLIDERS).forEach(id => {
    const el = $(id), cfg = SLIDERS[id];
    el.value = (cfg.group ? defaults[cfg.group] : defaults.design)[id];
    const out = $(id + '_v');
    const sync = () => { out.textContent = (+el.value * (cfg.scale || 1)).toFixed(cfg.dec); };
    sync();
    el.addEventListener('input', () => {
      sync();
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
    energyTimer = setTimeout(updateEnergy, 80);
  });

  GEN_FIELDS.forEach(f => { $(f).value = defaults.generator[f]; });
  $('gear_efficiency').value = defaults.drivetrain.gear_efficiency;

  $('family').addEventListener('change', applyFamily);
  $('flow').addEventListener('change', refreshGeometry);
  $('btn-compute').addEventListener('click', compute);
  $('btn-export').addEventListener('click', doExport);
  $('btn-convergence').addEventListener('click', checkConvergence);
  $('btn-tuning').addEventListener('click', findTuning);
  $('btn-ai').addEventListener('click', () => askAI(''));
  $('btn-ai-send').addEventListener('click', () => askAI($('ai-question').value));
  $('ai-question').addEventListener('keydown', e => {
    if (e.key === 'Enter') askAI($('ai-question').value);
  });
  window.addEventListener('resize', () => later(refreshGeometry, 200));
  window.addEventListener('resize', () => {
    if (lastEnergy && lastAnalysis) renderEnergy(lastEnergy, lastAnalysis);
  });

  await refreshGeometry();
}

init();
