/* A small 3D view of the blade, drawn on a 2D canvas with no libraries, so the
   app still works offline. Triangles are sorted back to front and shaded by
   how squarely they face the light (the painter's algorithm) - plenty for the
   few thousand triangles of a blade or a rotor.

   The model comes from /api/geometry in the frame YBlade v3 uses in Fusion:
   the blade runs along z from the rotor centre and the rotor axis is y.
   "One blade" lies along the screen with the leading edge up, so it fills the
   wide view and the twist shows; "Whole rotor" has z up and the rotor axis
   into the screen, so it starts out seen the way the wind sees it. */

const BLADE_RGB = [58, 136, 96];
const HUB_RGB = [150, 156, 164];
const LIGHT = (() => {             // from the upper left, towards the viewer
  const v = [-0.7, 0.5, -0.5];
  const n = Math.hypot(...v);
  return v.map(c => c / n);
})();
const SECTION_EVERY = 3;          // a section line on every third station shows the twist
const TIP_PART = 0.3;             // "Spidsen" fills the view with this much of the blade
const START = { blade: { yaw: 0.3, pitch: 0.55 }, tip: { yaw: 0.2, pitch: 0.35 }, rotor: { yaw: 0.0, pitch: 0.0 } };

class BladeView {
  constructor(canvas) {
    this.canvas = canvas;
    this.mode = 'blade';
    this.rings = null;
    this.zoom = 1;
    Object.assign(this, START.blade);
    this.frame = 0;

    let drag = null;
    canvas.addEventListener('pointerdown', e => {
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
      canvas.setPointerCapture(e.pointerId);
      canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointermove', e => {
      if (!drag) return;
      this.yaw = drag.yaw + (e.clientX - drag.x) * 0.01;
      this.pitch = Math.max(-1.5, Math.min(1.5, drag.pitch + (e.clientY - drag.y) * 0.01));
      this.redraw();
    });
    const stop = () => { drag = null; canvas.classList.remove('dragging'); };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      this.zoom = Math.max(0.5, Math.min(6, this.zoom * Math.exp(-e.deltaY * 0.0015)));
      this.redraw();
    }, { passive: false });
    canvas.addEventListener('dblclick', () => this.reset());
  }

  reset() {
    this.zoom = 1;
    Object.assign(this, START[this.mode]);
    this.redraw();
  }

  setSurface(rings, hubRadius, blades) {
    this.rings = rings;
    this.hubR = hubRadius * 1000;
    this.blades = blades;
    this.build();
    this.draw();
  }

  setMode(mode) {
    if (mode === this.mode) return;
    this.mode = mode;
    this.zoom = 1;
    Object.assign(this, START[mode]);
    this.build();
    this.draw();
  }

  /* Vertices in view axes (x right, y up, z into the screen) and triangles as
     index triples, each with its colour. */
  build() {
    const verts = [], tris = [];
    const add = (x, y, z) => verts.push([x, y, z]) - 1;
    const copies = this.mode === 'rotor' ? this.blades : 1;
    for (let k = 0; k < copies; k++) {
      // each blade turned about the rotor axis (model y)
      const a = 2 * Math.PI * k / copies, c = Math.cos(a), s = Math.sin(a);
      const ids = this.rings.map(ring => ring.map(([x, y, z]) => {
        if (this.mode !== 'rotor') return add(z, -x, y);   // span right, leading edge up
        return add(x * c + z * s, -x * s + z * c, y);
      }));
      for (let i = 0; i + 1 < ids.length; i++) {
        const A = ids[i], B = ids[i + 1], m = A.length;
        // the line along station i is drawn with the triangle it belongs to, so
        // the painter's algorithm hides it where the blade is in front of it
        const line = i % SECTION_EVERY === 0;
        for (let j = 0; j < m; j++) {
          const jn = (j + 1) % m;          // the last quad closes the trailing edge
          tris.push([A[j], B[j], B[jn], BLADE_RGB], [A[j], B[jn], A[jn], BLADE_RGB, line ? [A[j], A[jn]] : null]);
        }
      }
      for (const ring of [ids[0], ids[ids.length - 1]]) {   // root and tip faces
        const cx = ring.reduce((t, i) => t + verts[i][0], 0) / ring.length;
        const cy = ring.reduce((t, i) => t + verts[i][1], 0) / ring.length;
        const cz = ring.reduce((t, i) => t + verts[i][2], 0) / ring.length;
        const mid = add(cx, cy, cz);
        ring.forEach((v, j) => tris.push([mid, v, ring[(j + 1) % ring.length], BLADE_RGB]));
      }
    }
    if (this.mode === 'rotor') {
      // the hub: a short cylinder on the rotor axis, as deep as the root is wide
      const r = this.hubR, half = Math.max(0.35 * r, 10), n = 36;
      const front = [], back = [];
      for (let i = 0; i < n; i++) {
        const a = 2 * Math.PI * i / n;
        front.push(add(r * Math.cos(a), r * Math.sin(a), -half));
        back.push(add(r * Math.cos(a), r * Math.sin(a), half));
      }
      const cf = add(0, 0, -half), cb = add(0, 0, half);
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        tris.push([front[i], back[i], back[j], HUB_RGB], [front[i], back[j], front[j], HUB_RGB],
                  [cf, front[i], front[j], HUB_RGB], [cb, back[j], back[i], HUB_RGB]);
      }
    }
    this.verts = verts;
    this.tris = tris;
    // fit: the middle of the model at the centre, its farthest point inside the view
    let seen = verts;
    if (this.mode === 'tip') {        // x is the span here
      const root = this.rings[0][0][2], end = this.rings[this.rings.length - 1][0][2];
      seen = verts.filter(v => v[0] >= end - TIP_PART * (end - root));
    }
    const lo = [0, 1, 2].map(i => Math.min(...seen.map(v => v[i])));
    const hi = [0, 1, 2].map(i => Math.max(...seen.map(v => v[i])));
    this.centre = lo.map((l, i) => (l + hi[i]) / 2);
    this.radius = Math.max(...verts.map(v => Math.hypot(v[0] - this.centre[0], v[1] - this.centre[1],
                                                        v[2] - this.centre[2])));
    this.extent = hi.map((h, i) => h - lo[i]);
  }

  redraw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.draw(); });
  }

  draw() {
    const canvas = this.canvas, dpr = window.devicePixelRatio || 1;
    if (!canvas.dataset.cssHeight) canvas.dataset.cssHeight = canvas.getAttribute('height') || '360';
    const w = canvas.clientWidth || 600, h = parseInt(canvas.dataset.cssHeight, 10);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!this.rings) return;

    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    // one blade: as large as its length and chord allow in the wide view;
    // the rotor: round, so its farthest point decides. Fixed while turning.
    const fit = this.mode !== 'rotor'
      ? Math.min(0.88 * w / this.extent[0], 0.6 * h / Math.max(this.extent[1], this.extent[2]))
      : 0.46 * Math.min(w, h) / this.radius;
    const scale = fit * this.zoom;
    const [ox, oy, oz] = this.centre;
    const p = this.verts.map(([x, y, z]) => {
      x -= ox; y -= oy; z -= oz;
      const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;     // yaw about the vertical
      const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;    // pitch about the horizontal
      return [x1, y2, z2];
    });

    const shown = this.tris.map(t => {
      const a = p[t[0]], b = p[t[1]], c = p[t[2]];
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1;
      // both sides lit alike: the triangles need no consistent winding
      const light = Math.abs(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / len;
      return { a, b, c, depth: a[2] + b[2] + c[2], shade: 0.5 + 0.62 * light, rgb: t[3],
               edge: t[4] ? [p[t[4][0]], p[t[4][1]]] : null };
    });
    shown.sort((s, t) => t.depth - s.depth);    // farthest first

    const X = v => w / 2 + v[0] * scale, Y = v => h / 2 - v[1] * scale;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 0.7;                         // closes the hairline gaps between triangles
    for (const s of shown) {
      const col = `rgb(${s.rgb.map(c => Math.min(255, Math.round(c * s.shade))).join(',')})`;
      ctx.fillStyle = ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(X(s.a), Y(s.a)); ctx.lineTo(X(s.b), Y(s.b)); ctx.lineTo(X(s.c), Y(s.c));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      if (s.edge) {
        ctx.strokeStyle = 'rgba(20, 52, 36, 0.55)';
        ctx.beginPath();
        ctx.moveTo(X(s.edge[0]), Y(s.edge[0])); ctx.lineTo(X(s.edge[1]), Y(s.edge[1]));
        ctx.stroke();
      }
    }
  }
}
