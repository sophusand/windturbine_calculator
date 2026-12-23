#!/usr/bin/env python3
"""
Compare the app's BEM solver with the Python-BEM solver on the current default
design, using the same blade and the same polars in both.

    python3 tools/crosscheck.py            (takes a couple of minutes)

What to expect
--------------
The two agree to three decimals on every section whose axial induction is below
about 0.45, at every tip speed ratio. They differ on the outermost one or two
sections once those are heavily loaded -- at the tip already at the design tip
speed ratio, further inboard above it. There Python-BEM settles on an axial
induction above 0.5: the falling branch of the momentum parabola 4Fa(1-a),
which momentum theory does not allow, with the tangential induction pinned at
its bound of zero. Its switch to the empirical high-induction curve tests the
thrust coefficient, and on that branch the thrust coefficient is low, so the
switch never fires. The app's solver tests the loading itself and brackets the
single root, so it cannot end up there.

The effect on the whole rotor is a few percent at the design point and grows
quickly above it. That region matters for this turbine: the generator is a
light load, so above about 5 m/s the rotor runs at a tip speed ratio of 6-8.
"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from core import bem, polars  # noqa: E402
from core.design import Design, blade_geometry, section_coordinates  # noqa: E402
import reference_solver  # noqa: E402


def as_python_bem_foils(design, geom, pol):
    """One aerofoil entry per section, in the dict layout Python-BEM reads, so
    that each section gets exactly the polar the app's solver uses for it."""
    foils, names = {}, []
    attached = (pol.alpha >= -12) & (pol.alpha <= 20)
    for i, (shape, chord) in enumerate(zip(geom["shape"], geom["chord"])):
        cl, cd = pol.section(shape)
        rows = [[float(re), 9.0, float(a), float(cl[j, k]), float(cd[j, k])]
                for j, re in enumerate(pol.re) for k, a in enumerate(pol.alpha)]
        xy = section_coordinates(design, shape, chord)
        name = f"sektion{i:02d}"
        foils[name] = {
            "x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(), "ncrit_selected": [9.0],
            "gathered_curves": rows,
            "stall_angles": [pol.re.tolist(),
                             [float(pol.alpha[attached][np.argmin(cl[j][attached])]) for j in range(len(pol.re))],
                             [float(pol.alpha[attached][np.argmax(cl[j][attached])]) for j in range(len(pol.re))]],
            "max_thickness": float(xy[:, 1].max() - xy[:, 1].min()),
            "centroid_x": 0.42, "centroid_y": 0.03, "curves": [], "link": "crosscheck"}
        names.append(name)
    return foils, names


def main():
    design = Design(sections=16)
    pol = polars.load(design.family, design.flow)
    geom = blade_geometry(design)
    foils, names = as_python_bem_foils(design, geom, pol)
    wind = 6.0
    print(f"{design.blades} blades, radius {design.tip_radius:.2f} m, design TSR {design.design_tsr:g}, "
          f"{wind:g} m/s, {design.sections} sektioner\n")
    print("  TSR    rpm |  Cp app   Cp Python-BEM   difference | sections where the two disagree on a (> 0.03)")
    for tsr in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
        rpm = tsr * wind / design.tip_radius * 60.0 / (2.0 * np.pi)
        mine = bem.solve_rotor(pol, geom, wind, rpm, design.rho, detail=True)
        ref = reference_solver.run_point(design, geom["r"], geom["chord"], geom["twist"], names,
                                         geom["dr"], foils, wind, rpm)
        if ref is None:
            print(f"  {tsr:3.1f} {rpm:6.0f} | {mine['cp']:7.4f}   (no solution)")
            continue
        a_app = np.array([sec["a"] for sec in mine["sections"]])
        apart = int(np.sum(np.abs(np.asarray(ref["a"], float) - a_app) > 0.03))
        diff = (float(ref["cp"]) - mine["cp"]) / mine["cp"] * 100.0
        print(f"  {tsr:3.1f} {rpm:6.0f} | {mine['cp']:7.4f}   {float(ref['cp']):7.4f}        {diff:+6.1f} % | {apart} of {design.sections}")


if __name__ == "__main__":
    main()
