#!/usr/bin/env python3
"""
Build the polar tables in data/ (polars_<family>.npz).

Not needed to run the app -- the tables are already there. Run it again only
if you add an aerofoil family or change the section shapes in core/airfoil.py.

Needs NeuralFoil, which the app itself does not:

    python3 -m venv /tmp/polar-env
    /tmp/polar-env/bin/pip install neuralfoil
    /tmp/polar-env/bin/python tools/build_polars.py            # every family
    /tmp/polar-env/bin/python tools/build_polars.py sg6043     # just one

How the numbers are made
------------------------
* Inside the attached-flow range (-16 to +24 degrees) lift and drag come from
  NeuralFoil, a neural network trained on XFOIL results. It was chosen over
  running XFOIL directly because XFOIL does not converge reliably for thick
  sections at Reynolds numbers below ~100,000 -- and the first version of this
  project silently filled those gaps with a straight, stall-free lift line,
  which made the blade look far better than it is.
* Beyond stall the Viterna-Corrigan flat-plate model takes over, matched to the
  NeuralFoil curve two degrees past maximum lift. The maximum drag coefficient
  is 1.3 (a flat plate of the blade's aspect ratio, broadside to the flow).
* Two transition settings are stored: Ncrit = 9 (smooth surface, calm air) and
  Ncrit = 5 (rough surface or turbulent air).

XFOIL-class methods are known to be optimistic at Reynolds numbers below
about 100,000. Treat the absolute level of the results as an upper bound.
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from core import airfoil  # noqa: E402

try:
    import neuralfoil as nf
except ImportError:
    sys.exit("NeuralFoil is missing -- see the top of this file.")

SHAPES = {
    "naca44": [0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.20],
    "s82x": [0.0, 0.25, 0.5, 0.75, 1.0],
    "sg6043": [0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20],
    "e387": [0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20],
}
RE = [20e3, 30e3, 40e3, 50e3, 60e3, 80e3, 100e3, 130e3, 160e3, 200e3, 300e3, 500e3]
ALPHA_NF = np.arange(-16.0, 24.01, 0.5)
ALPHA = np.arange(-180.0, 180.01, 1.0)
CD_MAX = 1.3
TE = 0.015        # trailing-edge thickness the polars are computed for (fraction of chord)


def viterna(alpha_deg, a_s, cl_s, cd_s):
    a, s = np.radians(alpha_deg), np.radians(a_s)
    b2 = (cd_s - CD_MAX * np.sin(s) ** 2) / np.cos(s)
    a2 = (cl_s - CD_MAX * np.sin(s) * np.cos(s)) * np.sin(s) / np.cos(s) ** 2
    return (CD_MAX / 2.0 * np.sin(2 * a) + a2 * np.cos(a) ** 2 / np.sin(a),
            CD_MAX * np.sin(a) ** 2 + b2 * np.cos(a))


def full_polar(coords, re, ncrit):
    r = nf.get_aero_from_coordinates(coords, alpha=ALPHA_NF, Re=re, n_crit=ncrit, model_size="xxxlarge")
    cl = np.array(r["CL"], float)
    cd = np.maximum(np.array(r["CD"], float), 0.004)
    pos = np.where(ALPHA_NF >= 4.0)[0]
    i_s = min(pos[0] + int(np.argmax(cl[pos])) + 4, len(ALPHA_NF) - 1)     # 2 deg past cl_max
    i_ns = max(int(np.argmin(cl[ALPHA_NF <= -2.0])) - 4, 0)
    a_s, a_ns = ALPHA_NF[i_s], ALPHA_NF[i_ns]
    cl_o, cd_o = np.zeros_like(ALPHA), np.zeros_like(ALPHA)
    for k, a in enumerate(ALPHA):
        if a_ns <= a <= a_s:
            cl_o[k], cd_o[k] = np.interp(a, ALPHA_NF, cl), np.interp(a, ALPHA_NF, cd)
        elif a > a_s:
            if a <= 90:
                cl_o[k], cd_o[k] = viterna(a, a_s, cl[i_s], cd[i_s])
            else:                              # flow from behind: mirrored, with less lift
                c1, d1 = viterna(180.0 - a, a_s, cl[i_s], cd[i_s])
                cl_o[k], cd_o[k] = -0.7 * c1, d1
        else:
            if a >= -90:
                c1, d1 = viterna(-a, -a_ns, -cl[i_ns], cd[i_ns])
                cl_o[k], cd_o[k] = -c1, d1
            else:
                c1, d1 = viterna(180.0 + a, -a_ns, -cl[i_ns], cd[i_ns])
                cl_o[k], cd_o[k] = 0.7 * c1, d1
    cl_o[np.abs(np.abs(ALPHA) - 180.0) < 1e-9] = 0.0
    return cl_o, np.maximum(cd_o, 0.004)


def build(family):
    shapes = SHAPES[family]
    out = {"shape": np.array(shapes), "re": np.array(RE), "alpha": ALPHA, "te": TE}
    for flow, ncrit in (("n9", 9.0), ("n5", 5.0)):
        cl = np.zeros((len(shapes), len(RE), len(ALPHA)))
        cd = np.zeros_like(cl)
        for i, s in enumerate(shapes):
            coords = airfoil.coordinates(family, s, te=TE, n=60)
            for j, re in enumerate(RE):
                cl[i, j], cd[i, j] = full_polar(coords, re, ncrit)
            print(f"  {family} {flow} shape={s:g}", flush=True)
        out[f"cl_{flow}"], out[f"cd_{flow}"] = cl, cd
    path = os.path.join(airfoil.DATA_DIR, f"polars_{family}.npz")
    np.savez_compressed(path, **out)
    print("skrev", path)


if __name__ == "__main__":
    for fam in (sys.argv[1:] or list(SHAPES)):
        build(fam)
