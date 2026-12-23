/* The 3D stage: the turbine under an evening sky, drawn with plain WebGL2 and
   no libraries, so the app still works offline.

   The outlines come from /api/geometry in the frame YBlade v3 uses in Fusion
   (blade along z, rotor axis y, wind towards +y). Here the world is x right,
   y up and z towards the viewer, who stands on the windward side; lengths are
   divided by the rotor radius. The leading edge points left on an upright
   blade, so the rotor turns anticlockwise seen from the wind.

   Rotor speed and wind are both shown SLOWMO times slower than calculated: at
   400 rpm a real rotor would only flicker on a 60 Hz screen. */

const SLOWMO = 10;
const FOV = 28 * Math.PI / 180;
const VIEWS = {
  rotor: { yaw: 0.35, pitch: 0.07 },
  blade: { yaw: 0.16, pitch: 0.27 },
  tip: { yaw: 0.34, pitch: 0.24 },
  hub: { yaw: 0.85, pitch: 0.30 },
};
const SPAN_STEPS = 4;             // mesh rows between two stations
const STREAKS = 150;
const LOADS = 32;                 // points along the blade where the shader knows the force
const WAKE = 3.4;                 // how far behind the rotor the tip vortices are drawn, radii
const GROUND = -2.3;              // sea level, rotor radii below the hub

const MESH_VS = `#version 300 es
in vec3 pos; in vec3 nor; in vec2 span;
uniform mat4 vp; uniform vec2 turn; uniform float shift;
out vec3 n; out vec3 w; out vec2 s;
void main() {
  vec3 p = pos;
  vec3 q = vec3(p.x*turn.x - p.y*turn.y, p.x*turn.y + p.y*turn.x, p.z + shift);
  n = vec3(nor.x*turn.x - nor.y*turn.y, nor.x*turn.y + nor.y*turn.x, nor.z);
  w = q; s = span; gl_Position = vp * vec4(q, 1.0);
}`;
const MESH_FS = `#version 300 es
precision highp float;
in vec3 n; in vec3 w; in vec2 s;
uniform vec3 eye; uniform float alpha; uniform float lines; uniform float kind; uniform float heat;
uniform float load[32]; uniform float cut;
out vec4 o;
// kind: 0 nacelle and tower, 1 blade, 2 force arrows, 3 tip vortices
vec3 ramp(float t) {
  vec3 a = vec3(0.05, 0.25, 0.60), b = vec3(0.10, 0.65, 0.60), c = vec3(0.95, 0.75, 0.15), d = vec3(0.85, 0.10, 0.04);
  t = clamp(t, 0.0, 1.0) * 3.0;
  return t < 1.0 ? mix(a, b, t) : t < 2.0 ? mix(b, c, t - 1.0) : mix(c, d, t - 2.0);
}
void main() {
  vec3 N = normalize(n), V = normalize(eye - w);
  if (dot(N, V) < 0.0) N = -N;
  if (kind > 2.5) {
    float soft = pow(max(dot(N, V), 0.0), 1.5) * pow(1.0 - s.x, 1.3) * alpha * 0.85;
    o = vec4(mix(vec3(0.72, 0.95, 1.0), vec3(1.0, 0.80, 0.66), s.x), 1.0) * soft;
    return;
  }
  bool blade = kind > 0.5 && kind < 1.5;
  vec3 base = vec3(0.80, 0.84, 0.87);
  if (kind > 1.5) base = mix(vec3(0.88, 0.93, 0.96), vec3(1.0, 0.52, 0.03), s.x);
  if (blade) {
    base = vec3(0.90, 0.92, 0.93);
    float aa = fwidth(s.x) + 1e-5;
    float band = smoothstep(0.66-aa, 0.66+aa, s.x) - smoothstep(0.76-aa, 0.76+aa, s.x)
               + smoothstep(0.86-aa, 0.86+aa, s.x);
    base = mix(base, vec3(0.74, 0.045, 0.03), band);
    float at = clamp(s.x, 0.0, 1.0) * 31.0; int k = min(int(at), 30);
    base = mix(base, ramp(mix(load[k], load[k + 1], at - float(k))), heat);
    if (cut > 0.0) base *= 1.0 - 0.85 * (1.0 - smoothstep(1.0, 2.0, abs(s.x - cut) / aa));
  }
  vec3 key = normalize(vec3(-0.55, 0.75, 0.62));
  vec3 sun = normalize(vec3(0.42, 0.18, -0.80));
  vec3 sky = mix(vec3(0.07, 0.10, 0.12), vec3(0.24, 0.34, 0.46), N.y * 0.5 + 0.5);
  float d = max(dot(N, key), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 c = base * (sky + d * vec3(0.82, 0.86, 0.90) + max(dot(N, sun), 0.0) * vec3(1.0, 0.52, 0.28));
  c += pow(max(dot(N, normalize(key + V)), 0.0), 46.0) * 0.40;
  c += rim * (0.10 + 0.55 * max(dot(-V, sun) * 0.5 + 0.5, 0.0)) * vec3(1.0, 0.62, 0.40) * 0.5;
  if (lines > 0.0 && blade) {
    float f = abs(fract(s.y / 3.0 + 0.5) - 0.5) * 3.0 / max(fwidth(s.y), 1e-5);
    c = mix(c, c * 0.45, (1.0 - smoothstep(0.5, 1.4, f)) * lines);
  }
  o = vec4(pow(c / (1.0 + 0.18 * c), vec3(1.0 / 2.2)), 1.0) * alpha;
}`;
const SKY_VS = `#version 300 es
const vec2 P[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
out vec2 uv; void main() { uv = P[gl_VertexID]; gl_Position = vec4(uv, 0.9999, 1.0); }`;
const SKY_FS = `#version 300 es
precision highp float;
in vec2 uv; uniform vec3 right, up, fwd, eye; uniform vec2 lens; uniform float ground, time;
out vec4 o;
const vec3 SUN = vec3(-0.0998, 0.0748, -0.9922);
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1,0)), f.x), mix(hash(i + vec2(0,1)), hash(i + vec2(1,1)), f.x), f.y);
}
float cloud(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int k = 0; k < 5; k++) { v += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return v;
}
vec3 sky(vec3 d) {
  float h = max(d.y, 0.0), s = max(dot(d, SUN), 0.0);
  float side = pow(max(dot(normalize(vec3(d.x, 0.0, d.z) + 1e-5), normalize(vec3(SUN.x, 0.0, SUN.z))), 0.0), 3.0);
  vec3 low = mix(vec3(0.34, 0.45, 0.55), vec3(0.98, 0.58, 0.36), side * 0.85);
  vec3 mid = mix(vec3(0.15, 0.30, 0.43), vec3(0.42, 0.42, 0.52), side * 0.6);
  vec3 c = mix(low, mid, smoothstep(0.0, 0.20, h));
  c = mix(c, vec3(0.035, 0.115, 0.215), smoothstep(0.12, 0.62, h));
  c += vec3(1.0, 0.62, 0.34) * (0.30 * pow(s, 24.0) + 0.45 * pow(s, 260.0));
  c = mix(c, vec3(1.0, 0.93, 0.78), smoothstep(0.99925, 0.99955, s));
  return c;
}
void main() {
  vec3 d = normalize(fwd + right * uv.x * lens.x + up * uv.y * lens.y);
  vec3 c = sky(d);
  if (d.y > 0.0) {
    vec2 q = d.xz / (d.y + 0.12);
    float v = smoothstep(0.50, 0.82, cloud(vec2(q.x * 0.9, q.y * 2.4) + vec2(time * 0.006, 3.0)));
    float s = max(dot(d, SUN), 0.0);
    vec3 lit = mix(vec3(0.42, 0.50, 0.58), vec3(1.0, 0.66, 0.48), pow(s, 5.0));
    c = mix(c, lit, v * 0.55 * smoothstep(0.02, 0.16, d.y));
  } else {
    float t = (ground - eye.y) / min(d.y, -1e-4);
    vec2 g = (eye + d * t).xz;
    float calm = 1.0 / (1.0 + t * 0.055);
    vec2 w = vec2(0.0);
    vec2 dir = vec2(0.31, 0.95); float f = 1.7, a = 0.075;
    for (int k = 0; k < 6; k++) {
      w += dir * cos(dot(g, dir) * f + time * (0.5 + 0.35 * float(k)) + 2.0 * noise(g * 0.35 + float(k))) * a;
      dir = vec2(dir.x * 0.54 - dir.y * 0.84, dir.x * 0.84 + dir.y * 0.54); f *= 1.75; a *= 0.80;
    }
    vec3 n = normalize(vec3(w.x * calm, 1.0, w.y * calm));
    vec3 r = reflect(d, n); r.y = abs(r.y);
    float fres = 0.03 + 0.97 * pow(1.0 - max(dot(-d, n), 0.0), 5.0);
    vec3 sea = mix(vec3(0.015, 0.065, 0.095), vec3(0.03, 0.12, 0.155), 0.5 + 2.0 * w.y);
    c = mix(sea, sky(r), clamp(fres, 0.0, 0.92));
    c += vec3(1.0, 0.66, 0.40) * pow(max(dot(r, SUN), 0.0), 220.0) * 1.1;
    c = mix(c, sky(vec3(d.x, 0.0, d.z)), 1.0 - exp(-t * t * 0.00022));
  }
  c += (hash(gl_FragCoord.xy * 0.017) - 0.5) / 150.0;
  o = vec4(c, 1.0);
}`;
const AIR_VS = `#version 300 es
in vec4 p; uniform mat4 vp; out float a; void main() { a = p.w; gl_Position = vp * vec4(p.xyz, 1.0); }`;
const AIR_FS = `#version 300 es
precision mediump float; in float a; out vec4 o; void main() { o = vec4(0.80, 0.92, 1.0, 1.0) * a; }`;

const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit3 = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); };

/* Collects triangles; every vertex is position, normal and (span, station). */
class Mesh {
  constructor() { this.v = []; this.i = []; }
  add(p, n, s = 0, st = 0) { this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], s, st); return this.v.length / 8 - 1; }
  tri(a, b, c) { this.i.push(a, b, c); }
  /* A surface of revolution about an axis; profile is [[along, radius], ...]. */
  lathe(profile, place, n = 40) {
    const rows = profile.map(([a, r], k) => {
      const p = profile[Math.max(k - 1, 0)], q = profile[Math.min(k + 1, profile.length - 1)];
      const slope = unit3([q[1] - p[1], q[0] - p[0], 0]);      // [-dr, da] gives the normal
      return Array.from({ length: n + 1 }, (_, j) => {
        const t = 2 * Math.PI * j / n, c = Math.cos(t), s = Math.sin(t);
        const at = place(a, r * c, r * s), o = place(0, 0, 0);
        return this.add(at, unit3(sub3(place(-slope[0], slope[1] * c, slope[1] * s), o)));
      });
    });
    for (let k = 0; k + 1 < rows.length; k++) for (let j = 0; j < n; j++) {
      this.tri(rows[k][j], rows[k + 1][j], rows[k + 1][j + 1]);
      this.tri(rows[k][j], rows[k + 1][j + 1], rows[k][j + 1]);
    }
  }
}

/* The stations' outlines with smooth rows in between: a cubic through the
   stations, whose slope at each is taken from its two neighbours. */
function refine(rings) {
  const n = rings.length, z = rings.map(r => r[0][2]), out = [];
  const slope = (i, j, c) => {
    const a = Math.max(i - 1, 0), b = Math.min(i + 1, n - 1);
    const d = (p, q) => (rings[q][j][c] - rings[p][j][c]) / (z[q] - z[p]);
    if (a === i) return d(i, b);
    if (b === i) return d(a, i);
    const h0 = z[i] - z[a], h1 = z[b] - z[i];
    return (d(a, i) * h1 + d(i, b) * h0) / (h0 + h1);
  };
  for (let i = 0; i + 1 < n; i++) for (let k = 0; k < SPAN_STEPS; k++) {
    const t = k / SPAN_STEPS, h = z[i + 1] - z[i], t2 = t * t, t3 = t2 * t;
    out.push({ st: i + t, ring: rings[i].map((p, j) => [0, 1].map(c =>
      (2 * t3 - 3 * t2 + 1) * p[c] + (t3 - 2 * t2 + t) * h * slope(i, j, c) +
      (3 * t2 - 2 * t3) * rings[i + 1][j][c] + (t3 - t2) * h * slope(i + 1, j, c)).concat(z[i] + t * h)) });
  }
  out.push({ st: n - 1, ring: rings[n - 1] });
  return out;
}

function bladeMesh(rings, R) {
  const mesh = new Mesh(), rows = refine(rings);
  const P = rows.map(r => r.ring.map(([x, y, z]) => [x / R, z / R, -y / R]));
  const m = P[0].length, last = P.length - 1;
  const y0 = P[0][0][1], len = P[last][0][1] - y0;
  const normal = (i, j) => unit3(cross3(sub3(P[i][Math.min(j + 1, m - 1)], P[i][Math.max(j - 1, 0)]),
                                        sub3(P[Math.min(i + 1, last)][j], P[Math.max(i - 1, 0)][j])));
  // outwards: away from the middle of the section
  const mid = Math.floor(last / 2), q = Math.floor(m / 4);
  const centre = [0, 1, 2].map(c => P[mid].reduce((t, p) => t + p[c], 0) / m);
  const sign = dot3(normal(mid, q), sub3(P[mid][q], centre)) < 0 ? -1 : 1;
  const span = i => (P[i][0][1] - y0) / len;
  const ids = P.map((ring, i) => ring.map((p, j) =>
    mesh.add(p, normal(i, j).map(v => v * sign), span(i), rows[i].st)));
  for (let i = 0; i < last; i++) for (let j = 0; j + 1 < m; j++) {
    mesh.tri(ids[i][j], ids[i + 1][j], ids[i + 1][j + 1]);
    mesh.tri(ids[i][j], ids[i + 1][j + 1], ids[i][j + 1]);
  }
  // the flat trailing edge has its own normals, so its corners stay sharp
  const te = P.map((ring, i) => {
    const a = ring[0], b = ring[m - 1], up = sub3(P[Math.min(i + 1, last)][0], P[Math.max(i - 1, 0)][0]);
    const nn = unit3(cross3(sub3(a, b), up));
    return [a, b].map(p => mesh.add(p, nn, span(i), rows[i].st));
  });
  for (let i = 0; i < last; i++) {
    mesh.tri(te[i][0], te[i + 1][0], te[i + 1][1]);
    mesh.tri(te[i][0], te[i + 1][1], te[i][1]);
  }
  // root and tip: opposite points of the two sides joined, which fills a section exactly
  for (const [i, ny] of [[0, -1], [last, 1]]) {
    const c = P[i].map(p => mesh.add(p, [0, ny, 0], span(i), 1.5));
    for (let a = 0, b = m - 1; a < b; a++, b--) {
      mesh.tri(c[a], c[a + 1], c[b]);
      if (a + 1 < b - 1) mesh.tri(c[a + 1], c[b - 1], c[b]);
    }
  }
  return { mesh, length: len };
}

/* A part of the hub from web/hub.json, which holds the bodies Fusion built.
   Corners sharper than 35 degrees stay sharp. The shaft hole is drawn at the
   diameter chosen in the app. Lengths in mm become rotor radii. */
function hubPart(data, name, R, shaft) {
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
  const at = new Int16Array(bytes(data.parts[name].v)), tri = new Uint16Array(bytes(data.parts[name].i));
  const points = [], mesh = new Mesh(), touching = [];
  for (let k = 0; k < at.length; k += 3) {
    let [x, y, z] = [at[k] / data.steps, at[k + 1] / data.steps, at[k + 2] / data.steps];
    const r = Math.hypot(x, z);
    if (name.startsWith('back') && Math.abs(r - data.shaft / 2) < 0.02) { x *= shaft / 2 / r; z *= shaft / 2 / r; }
    points.push([x / R, z / R, -y / R]);
    touching.push([]);
  }
  const normals = [];
  for (let k = 0; k < tri.length; k += 3) {
    const [a, b, c] = [points[tri[k]], points[tri[k + 1]], points[tri[k + 2]]];
    const n = cross3(sub3(b, a), sub3(c, a));       // its length weighs large triangles more
    normals.push(n);
    for (let j = 0; j < 3; j++) touching[tri[k + j]].push(normals.length - 1);
  }
  const units = normals.map(unit3), seen = new Map();
  for (let k = 0; k < tri.length; k++) {
    const f = Math.floor(k / 3), v = tri[k], sum = [0, 0, 0];
    for (const g of touching[v]) if (dot3(units[f], units[g]) > 0.82) normals[g].forEach((q, c) => { sum[c] += q; });
    const n = unit3(sum), key = v + ':' + n.map(q => Math.round(q * 200)).join();
    if (!seen.has(key)) seen.set(key, mesh.add(points[v], n));
    mesh.i.push(seen.get(key));
  }
  return mesh;
}

/* From the round neck of the foot to the blade's first section: the loft YBlade
   makes, a circle with one point for each point of the outline. */
function shoulderMesh(mesh, ring, hub, R) {
  const m = ring.length, step = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), radius = hub.plate_depth / 2 - 0.1;
  const te = [(ring[0][0] + ring[m - 1][0]) / 2, (ring[0][1] + ring[m - 1][1]) / 2];
  const gap = step(ring[0], ring[m - 1]);
  let run = gap / 2, whole = gap;
  for (let j = 1; j < m; j++) whole += step(ring[j - 1], ring[j]);
  const low = ring.map((p, j) => {
    if (j) run += step(ring[j - 1], p);
    const a = Math.atan2(te[1], te[0]) + 2 * Math.PI * run / whole;
    return [radius * Math.cos(a), radius * Math.sin(a), hub.neck_top];
  });
  const place = p => [p[0] / R, p[2] / R, -p[1] / R], ids = [];
  for (let j = 0; j <= m; j++) {
    const a = low[j % m], b = ring[j % m], prev = low[(j + m - 1) % m], next = low[(j + 1) % m];
    const n = unit3(cross3(sub3(place(next), place(prev)), sub3(place(b), place(a))));
    const out = dot3(n, sub3(place(a), [0, place(a)[1], 0])) < 0 ? -1 : 1;
    ids.push([a, b].map(p => mesh.add(place(p), n.map(v => v * out), -1, 1.5)));
  }
  for (let j = 0; j < m; j++) {
    mesh.tri(ids[j][0], ids[j][1], ids[j + 1][1]);
    mesh.tri(ids[j][0], ids[j + 1][1], ids[j + 1][0]);
  }
}

/* Value at x of the points (xs, ys): straight lines, flat outside the ends. */
function between(xs, ys, x) {
  let i = xs.findIndex(v => v >= x);
  if (i === 0) return ys[0];
  if (i < 0) return ys[ys.length - 1];
  return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
}

/* Arrows along a blade that points up. White: the push downwind, from the
   middle of the blade. Yellow: the pull that turns the rotor, from the leading
   edge. Both on the same scale. edge is [height, leading edge, middle] per station. */
function arrowMesh(loads, R, edge, scale) {
  const mesh = new Mesh(), heights = edge.map(e => e[0]);
  const point = (which, y) => [0, 1, 2].map(c => between(heights, edge.map(e => e[which][c]), y));
  const arrow = (force, yellow, from, along) => {
    const L = Math.abs(force) * scale, way = Math.sign(force);
    if (L < 0.004) return;
    const head = Math.min(0.035, 0.6 * L), r = Math.min(0.0045, 0.2 * L), first = mesh.v.length;
    mesh.lathe([[0, r], [L - head, r], [L - head + 1e-5, 2.7 * r], [L, 1e-4]],
               (a, x, y) => along(from, a * way, x, y), 10);
    for (let k = first; k < mesh.v.length; k += 8) mesh.v[k + 6] = yellow;
  };
  const y0 = heights[0], y1 = heights[heights.length - 1], count = 11, rs = loads.r.map(r => r / R);
  for (let k = 0; k < count; k++) {
    const y = y0 + (y1 - y0) * (k + 0.5) / count;
    arrow(between(rs, loads.fn, y), 0, point(2, y), (p, a, u, v) => [p[0] + u, p[1] + v, p[2] - a]);
    arrow(between(rs, loads.ft, y), 1, point(1, y), (p, a, u, v) => [p[0] - a, p[1] + u, p[2] + v]);
  }
  return mesh;
}

/* The vortex one blade tip leaves behind. Seen from the turning rotor it stands
   still, so the mesh is only rebuilt when wind or speed change. The air is slowed
   from 1-a at the rotor towards 1-2a far behind, so the wake widens, and the
   vortices move at the mean of the speeds inside and outside it. */
function wakeMesh(tsr, a, tip) {
  const mesh = new Mesh(), step = 2 * Math.PI / 48, sides = 6, path = [];
  const start = Math.atan2(tip[0], tip[1]), reach = Math.hypot(tip[0], tip[1]);
  for (let z = 0, k = 0; z < WAKE && k < 48 * 12; k++) {
    const u = 1 - a * (1 + z / Math.hypot(1, z)), r = reach * Math.sqrt((1 - a) / u), t = start + k * step;
    path.push([r * Math.sin(t), r * Math.cos(t), tip[2] - z]);
    z += (1 + u) / 2 / tsr * step;
  }
  const last = path.length - 1, rows = path.map((p, k) => {
    const along = unit3(sub3(path[Math.min(k + 1, last)], path[Math.max(k - 1, 0)]));
    const e1 = unit3(cross3(along, [0, 0, 1])), e2 = cross3(along, e1), f = k / last, r = 0.007 + 0.016 * f;
    return Array.from({ length: sides + 1 }, (_, j) => {
      const c = Math.cos(2 * Math.PI * j / sides), s = Math.sin(2 * Math.PI * j / sides);
      const n = e1.map((v, i) => v * c + e2[i] * s);
      return mesh.add(p.map((v, i) => v + r * n[i]), n, f);
    });
  });
  for (let k = 0; k < last; k++) for (let j = 0; j < sides; j++) {
    mesh.tri(rows[k][j], rows[k + 1][j], rows[k + 1][j + 1]);
    mesh.tri(rows[k][j], rows[k + 1][j + 1], rows[k][j + 1]);
  }
  return mesh;
}

function multiply(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  }
  return o;
}

class Stage3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.mode = 'rotor';
    this.rpm = 0; this.wind = 6; this.shownRpm = 0;
    this.playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.lines = true;
    this.showLoads = false; this.showWake = false;
    this.loads = null; this.heat = 0; this.wake = 0;      // heat, wake: 0..1, eased
    this.loadLevels = new Float32Array(LOADS);
    this.angle = 0.35; this.solo = 0;        // solo: 1 when only one blade is shown
    this.apart = 0; this.cut = 0;            // apart: 1 when the hub is taken apart; cut: 0..1 along the blade
    this.hubData = null; this.clubHub = null;
    this.zoom = 1;
    this.cam = null;
    Object.assign(this, VIEWS.rotor);
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) return;
    const program = (vs, fs) => {
      const p = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      const u = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
        const name = gl.getActiveUniform(p, i).name;
        u[name] = gl.getUniformLocation(p, name);
      }
      return { p, u };
    };
    this.meshProg = program(MESH_VS, MESH_FS);
    this.skyProg = program(SKY_VS, SKY_FS);
    this.airProg = program(AIR_VS, AIR_FS);
    this.empty = gl.createVertexArray();
    this.air = { vao: gl.createVertexArray(), buf: gl.createBuffer(), data: new Float32Array(STREAKS * 8) };
    gl.bindVertexArray(this.air.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.air.buf);
    gl.bufferData(gl.ARRAY_BUFFER, this.air.data, gl.DYNAMIC_DRAW);
    const loc = gl.getAttribLocation(this.airProg.p, 'p');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, 0, 0);
    this.streaks = Array.from({ length: STREAKS }, () => {
      const r = 1.7 * Math.sqrt(Math.random()), a = Math.random() * 2 * Math.PI;
      return [r * Math.cos(a), Math.max(r * Math.sin(a), GROUND + 0.1), Math.random()];
    });
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.listen();
    new ResizeObserver(() => this.redraw()).observe(canvas);
  }

  listen() {
    const canvas = this.canvas, points = new Map();
    let pinch = 0;
    canvas.addEventListener('pointerdown', e => {
      points.set(e.pointerId, [e.clientX, e.clientY]);
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add('dragging');
      pinch = 0;
    });
    canvas.addEventListener('pointermove', e => {
      const old = points.get(e.pointerId);
      if (!old) return;
      points.set(e.pointerId, [e.clientX, e.clientY]);
      if (points.size === 2) {
        const [a, b] = [...points.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) this.zoomBy(d / pinch);
        pinch = d;
        return;
      }
      this.look((e.clientX - old[0]) * 0.008, (e.clientY - old[1]) * 0.008);
    });
    const stop = e => { points.delete(e.pointerId); pinch = 0; if (!points.size) canvas.classList.remove('dragging'); };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoomBy(Math.exp(-e.deltaY * 0.0015)); },
                            { passive: false });
    canvas.addEventListener('dblclick', () => this.reset());
    canvas.addEventListener('keydown', e => {
      const k = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.12], ArrowDown: [0, 0.12] }[e.key];
      if (k) this.look(...k);
      else if (e.key === '+') this.zoomBy(1.15);
      else if (e.key === '-') this.zoomBy(1 / 1.15);
      else return;
      e.preventDefault();
    });
  }

  look(dx, dy) {
    this.yaw -= dx;
    this.pitch = Math.max(-0.35, Math.min(1.5, this.pitch + dy));
    this.redraw();
  }
  zoomBy(f) { this.zoom = Math.max(0.5, Math.min(6, this.zoom * f)); this.redraw(); }
  /* Forces and wake both lie behind the rotor: see them from the side, or a
     single blade from above. */
  home() {
    if (this.mode === 'hub') return VIEWS.hub;
    if (this.mode === 'rotor') return this.showLoads || this.showWake ? { yaw: 0.95, pitch: 0.07 } : VIEWS.rotor;
    return this.showLoads ? { yaw: 0.16, pitch: 0.95 } : VIEWS[this.mode];
  }
  reset() { this.zoom = 1; Object.assign(this, this.home()); this.redraw(); }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    this.reset();
  }
  setWind(wind, rpm) { this.wind = wind; this.rpm = rpm; this.redraw(); }
  setPlaying(on) { this.playing = on; this.redraw(); }
  setCut(at) { this.cut = at || 0; this.redraw(); }

  setLines(on) { this.lines = on; this.redraw(); }

  setEffect(what, on) {
    const before = this.home();
    this[what] = on;
    const after = this.home();
    if (before.yaw !== after.yaw || before.pitch !== after.pitch) Object.assign(this, after);
    this.redraw();
  }

  setLoads(loads) { this.loads = loads; this.buildEffects(); this.redraw(); }

  buildEffects() {
    const l = this.loads;
    if (!this.gl || !this.edge || !l || !l.r.length) { this.hasArrows = this.hasWake = false; return; }
    const size = l.r.map((_, i) => Math.hypot(l.fn[i], l.ft[i])), top = Math.max(...size, 1e-9);
    const rs = l.r.map(r => r / this.radius);
    for (let k = 0; k < LOADS; k++) {
      this.loadLevels[k] = between(rs, size, this.hub + this.span * k / (LOADS - 1)) / top;
    }
    // same scale at every wind: 0.32 radii is what an ideal rotor's tip feels at 6 m/s
    const ideal = 8 / 9 * 0.5 * 1.225 * 36 * 2 * Math.PI * this.radius / this.blades;
    const arrows = arrowMesh(l, this.radius, this.edge, 0.32 / ideal);
    this.hasArrows = arrows.i.length > 0;
    if (this.hasArrows) this.arrowVao = this.upload(arrows, this.arrowVao);
    this.hasWake = l.tsr > 0.3;
    if (this.hasWake) this.wakeVao = this.upload(wakeMesh(l.tsr, l.induction, this.tipPoint), this.wakeVao);
  }

  /* `shaft` in mm draws the club's hub; without it the rotor gets a plain nose. */
  setSurface(rings, hubRadius, blades, shaft) {
    if (!this.gl) return;
    const R = rings[rings.length - 1][0][2], hub = hubRadius * 1000 / R;
    this.radius = R / 1000;
    const { mesh, length } = bladeMesh(rings, R);
    const club = !!shaft && !!this.hubData && !!this.hubData.parts['back' + blades];
    if (club) {
      const foot = hubPart(this.hubData, 'foot', R), first = mesh.v.length / 8;
      for (let k = 6; k < foot.v.length; k += 8) { foot.v[k] = -1; foot.v[k + 1] = 1.5; }
      mesh.v = mesh.v.concat(foot.v);
      foot.i.forEach(i => mesh.i.push(first + i));
      shoulderMesh(mesh, rings[0], this.hubData.hub, R);
    }
    this.blades = blades; this.hub = hub; this.span = length;
    this.bladeVao = this.upload(mesh, this.bladeVao);
    const place = p => [p[0] / R, p[2] / R, -p[1] / R];
    this.edge = rings.map(ring => {
      const lead = place(ring.reduce((a, p) => p[0] < a[0] ? p : a)), trail = place(ring[0]);
      return [lead[1], lead, lead.map((v, c) => v + 0.3 * (trail[c] - v))];
    });
    this.tipPoint = place(rings[rings.length - 1][0]);
    this.buildEffects();
    // spinner in front (towards the wind), nacelle and tower behind the rotor
    const nose = new Mesh(), house = new Mesh(), depth = club ? this.hubData.hub.half_thickness / R : Math.max(0.75 * hub, 0.07);
    const along = (a, x, y) => [x, y, a];
    const dome = [];
    for (let k = 0; k <= 14; k++) {
      const t = Math.PI / 2 * k / 14;
      dome.push([depth + 1.15 * hub * Math.cos(t), Math.max(hub * Math.sin(t), 1e-4)]);
    }
    nose.lathe([...dome, [-depth, hub], [-depth - 1e-4, 1e-4]].reverse(), along);
    const w = club ? 0.94 * this.hubData.hub.radius / R : 0.92 * hub, back = -depth - (club ? 0.006 : 0.02), end = back - 4.2 * hub;
    house.lathe([[end, 1e-4], [end, 0.5 * w], [end + 0.35 * hub, 0.8 * w], [end + 1.2 * hub, w], [back, w], [back, 1e-4]], along);
    const tz = back - 1.7 * hub;
    house.lathe([[GROUND, 0.105], [GROUND * 0.5, 0.082], [-0.5 * w, 0.06]], (a, x, y) => [x, a, tz - y]);
    this.noseVao = this.upload(nose, this.noseVao);
    if (club) {
      // the hub's parts are only made again when they look different
      const key = [R, blades, shaft].join();
      if (!this.clubHub || this.clubHub.key !== key) {
        const old = this.clubHub || {}, part = (name, vao) => this.upload(hubPart(this.hubData, name, R, shaft), vao);
        this.clubHub = { key, back: part('back' + blades, old.back), front: part('front' + blades, old.front),
                         dome: part('dome', old.dome) };
      }
    }
    this.club = club;
    this.houseVao = this.upload(house, this.houseVao);
    this.redraw();
  }

  upload(mesh, old) {
    const gl = this.gl;
    const o = old || { vao: gl.createVertexArray(), v: gl.createBuffer(), i: gl.createBuffer() };
    gl.bindVertexArray(o.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, o.v);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.v), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, o.i);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(mesh.i), gl.STATIC_DRAW);
    [['pos', 3, 0], ['nor', 3, 12], ['span', 2, 24]].forEach(([name, size, at]) => {
      const loc = gl.getAttribLocation(this.meshProg.p, name);
      if (loc < 0) return;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 32, at);
    });
    o.count = mesh.i.length;
    return o;
  }

  redraw() {
    if (this.frame || !this.gl) return;
    this.frame = requestAnimationFrame(t => { this.frame = 0; this.step(t); });
  }

  /* One frame: ease everything towards where it should be, draw, and go on only
     while something moves. */
  step(now) {
    if (!this.bladeVao) return;
    const dt = Math.min((now - (this.last || now)) / 1000, 0.05) || 1 / 60;
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const ease = rate => calm ? 1 : 1 - Math.exp(-dt * rate);
    let moving = false;
    const near = (a, b, k, eps = 1e-3) => {
      if (Math.abs(b - a) < eps) return b;
      moving = true;
      return a + (b - a) * k;
    };
    const one = this.mode === 'blade' || this.mode === 'tip', open = this.mode === 'hub';
    this.solo = near(this.solo, one ? 1 : 0, ease(6));
    this.apart = near(this.apart, open ? 1 : 0, ease(4));
    this.heat = near(this.heat, this.showLoads && this.loads ? 1 : 0, ease(6));
    this.wake = near(this.wake, this.showWake && this.hasWake ? 1 : 0, ease(3));
    if (open) {
      const third = 2 * Math.PI / this.blades;          // stop with a blade straight up
      this.angle = near(this.angle, third * Math.round(this.angle / third), ease(5));
      this.shownRpm = 0;
      if (this.playing) moving = true;
    } else if (one) {
      // turn blade 0 the short way round until it lies to the right
      const turn = 2 * Math.PI, goal = -Math.PI / 2 + turn * Math.round((this.angle + Math.PI / 2) / turn);
      this.angle = near(this.angle, goal, ease(7));
      this.shownRpm = 0;
      if (this.playing) moving = true;       // the sea
    } else {
      this.shownRpm = near(this.shownRpm, this.playing ? this.rpm : 0, ease(1.6), 0.5);
      this.angle += this.shownRpm / 60 * 2 * Math.PI / SLOWMO * dt;
      if (this.playing || this.shownRpm > 0) moving = true;
    }

    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) { this.last = 0; return; }
    const aspect = w / h, tan = Math.tan(FOV / 2);
    const fit = (halfW, halfH) => Math.max(halfW / (tan * aspect), halfH / tan);
    const goal = {
      rotor: { x: 0, y: -0.16, z: this.showWake ? -0.75 : 0, d: fit(1.15, 1.24) * (this.showWake ? 1.3 : 1) },
      blade: { x: this.hub + this.span / 2, y: 0, z: 0, d: fit(this.span * 0.60, 0.21) },
      tip: { x: this.hub + this.span * 0.885, y: 0, z: 0, d: fit(this.span * 0.24, 0.13) },
      hub: { x: 0, y: 0, z: 0.055 / this.radius, d: fit(0.10 / this.radius, 0.075 / this.radius) },
    }[this.mode];
    Object.assign(goal, { yaw: this.yaw, pitch: this.pitch, d: goal.d / this.zoom });
    if (!this.cam) this.cam = goal;
    else Object.keys(goal).forEach(k => { this.cam[k] = near(this.cam[k], goal[k], ease(8), 5e-4); });
    this.draw(w, h, aspect, tan, dt);
    this.last = moving ? now : 0;
    if (moving) this.redraw();
  }

  draw(w, h, aspect, tan, dt) {
    const gl = this.gl, c = this.cam, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.clear(gl.DEPTH_BUFFER_BIT);

    const back = [Math.sin(c.yaw) * Math.cos(c.pitch), Math.sin(c.pitch), Math.cos(c.yaw) * Math.cos(c.pitch)];
    const eye = [c.x + back[0] * c.d, Math.max(c.y + back[1] * c.d, GROUND + 0.15), c.z + back[2] * c.d];
    const z = unit3(sub3(eye, [c.x, c.y, c.z])), x = unit3(cross3([0, 1, 0], z)), y = cross3(z, x);
    const n = 0.05, f = 60;
    const proj = [1 / (tan * aspect), 0, 0, 0, 0, 1 / tan, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0];
    const view = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
                  -dot3(x, eye), -dot3(y, eye), -dot3(z, eye), 1];
    const vp = multiply(proj, view);

    gl.depthMask(false);
    gl.useProgram(this.skyProg.p);
    let u = this.skyProg.u;
    gl.uniform3fv(u.right, x); gl.uniform3fv(u.up, y); gl.uniform3fv(u.fwd, z.map(v => -v));
    gl.uniform3fv(u.eye, eye); gl.uniform2f(u.lens, tan * aspect, tan); gl.uniform1f(u.ground, GROUND);
    if (this.playing) this.time = (this.time || 0) + dt;
    gl.uniform1f(u.time, this.time || 0);
    gl.bindVertexArray(this.empty);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.depthMask(true);

    gl.useProgram(this.meshProg.p);
    u = this.meshProg.u;
    gl.uniformMatrix4fv(u.vp, false, vp); gl.uniform3fv(u.eye, eye);
    const part = (o, angle, alpha, blade, shift = 0) => {
      if (alpha < 0.01) return;
      gl.uniform2f(u.turn, Math.cos(angle), Math.sin(angle));
      gl.uniform1f(u.alpha, alpha); gl.uniform1f(u.kind, +blade); gl.uniform1f(u.shift, shift);
      gl.uniform1f(u.lines, this.lines ? 0.35 + 0.35 * this.solo : 0);
      gl.bindVertexArray(o.vao);
      gl.drawElements(gl.TRIANGLES, o.count, gl.UNSIGNED_INT, 0);
    };
    const rest = 1 - this.solo;
    gl.uniform1f(u.heat, this.heat); gl.uniform1fv(u['load[0]'], this.loadLevels);
    gl.uniform1f(u.cut, this.cut);
    part(this.bladeVao, this.angle, 1, true);
    if (this.apart < 0.5) part(this.houseVao, 0, rest * (1 - 2 * this.apart), false);
    if (this.club) {
      const mm = this.apart * 0.001 / this.radius;       // front half 42 mm forward, dome 88 mm
      part(this.clubHub.back, this.angle, rest, false);
      part(this.clubHub.front, this.angle, rest, false, 42 * mm);
      part(this.clubHub.dome, this.angle, rest, false, 88 * mm);
    } else part(this.noseVao, this.angle, rest, false);
    for (let k = 1; k < this.blades; k++) part(this.bladeVao, this.angle + 2 * Math.PI * k / this.blades, rest, true);

    const each = (o, alpha, kind) => {
      for (let k = 0; k < this.blades; k++) part(o, this.angle + 2 * Math.PI * k / this.blades, k ? alpha * rest : alpha, kind);
    };
    if (this.hasArrows) each(this.arrowVao, this.heat, 2);
    if (this.hasWake) {
      gl.depthMask(false);
      each(this.wakeVao, this.wake * rest, 3);
      gl.depthMask(true);
    }

    if (rest > 0.01 && this.playing) this.drawAir(vp, dt, rest);
  }

  /* Streaks blowing past, at the chosen wind and as much slowed down as the rotor. */
  drawAir(vp, dt, rest) {
    const gl = this.gl, near = 2.6, far = -3.2, len = near - far, data = this.air.data;
    const speed = this.wind / (this.radius || 0.45) / SLOWMO, tail = 0.05 * speed + 0.05;
    this.streaks.forEach((s, i) => {
      s[2] = (s[2] + speed * dt / len) % 1;
      const z = near - s[2] * len, a = 0.42 * rest * Math.sin(Math.PI * s[2]);
      data.set([s[0], s[1], z, a, s[0], s[1], z + tail, 0], i * 8);
    });
    gl.useProgram(this.airProg.p);
    gl.uniformMatrix4fv(this.airProg.u.vp, false, vp);
    gl.bindVertexArray(this.air.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.air.buf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    gl.depthMask(false);
    gl.drawArrays(gl.LINES, 0, STREAKS * 2);
    gl.depthMask(true);
  }
}
