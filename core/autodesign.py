"""
The blade for a chosen tip speed ratio and length, found instead of guessed.

The Schmitz equations already give chord and twist from the tip speed ratio
-- that is all QBlade's Schmitz/Betz optimisation does. What they leave open,
QBlade leaves to you as well: the angle of attack the sections work at, how
thick they are, and how wide the root may get. Here those four are searched.
Every combination in a grid is analysed with the gear and load that suit it
best (core/tuning) and ranked by energy per year at the mean wind, counted as
everywhere else (core/energy). The best few are worked out again at full
resolution, and kept only if they are strong enough and thick enough to print.

The energy barely changes over a wide range of these choices (the best few
are within a percent or two, far less than the model's own uncertainty), so
the one recommended is the lightest blade within NEAR of the most energy:
less plastic for the same result, and no chasing the edge of the grid. The
blade with the most energy is shown next to it.

The grid runs on a coarser mesh (12 sections, half-step tip speed ratios),
which changes the energy by under 1 %; the processes share the work.
"""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np

from . import airfoil, energy, tuning
from .analysis import analyse, rotor_curves, static_torque, TSR_GRID
from .design import Design, blade_geometry, stations, thickness_ratio
from .generator import Generator, Drivetrain

# the whole range of the sliders, so the answer is not cut off at the edge of the grid
ALPHAS = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
CHORDS = [0.06, 0.08, 0.10, 0.12, 0.15]          # m, largest root chord
ROOTS = [0.14, 0.18]                              # thickness ratio at the root
TIPS = [0.09, 0.10, 0.12]                         # ... and at the tip, where the family allows
SEARCH_SECTIONS = 12
SEARCH_TSR = np.concatenate([np.arange(0.0, 2.0, 0.25), np.arange(2.0, 14.01, 0.5)])
CHECK = 6                                         # candidates checked at full resolution
NEAR = 0.02                                       # "as good as the best": within 2 % of its energy
TOP = 5
MIN_SAFETY = 2.0                                  # printed PETG, with the load and running free
MIN_TIP_MM = 3.0                                  # thinnest tip section worth printing
WORKERS = max(1, min(7, (os.cpu_count() or 2) - 1))


def candidates(design: Design):
    """The grid for this design's section family, without blades whose tip is
    too thin to print."""
    fam = airfoil.FAMILIES[design.family]
    if fam["shape_is_thickness"]:
        roots = [t for t in ROOTS if fam["shape_min"] <= t <= fam["shape_max"]]
        tips = [t for t in TIPS if fam["shape_min"] <= t <= fam["shape_max"]]
    else:
        roots, tips = [fam["shape_root"]], [fam["shape_tip"]]   # a fixed blend, nothing to choose
    out, too_thin = [], 0
    for a in ALPHAS:
        for c in CHORDS:
            for tr in roots:
                for tt in tips:
                    if fam["shape_is_thickness"] and tt > tr:
                        continue        # a tip thicker than the root is never wanted
                    d = replace(design, design_alpha=a, chord_max=c, shape_root=tr, shape_tip=tt)
                    # a shaped tip is meant to end thin; what counts is the blade before it
                    plain = replace(d, tip_shape="straight")
                    st = stations(plain, 25)
                    if thickness_ratio(d, st["shape"][-1], st["chord"][-1]) * st["chord"][-1] * 1000 < MIN_TIP_MM:
                        too_thin += 1
                        continue
                    out.append(d)
    return out, too_thin


def material(design: Design):
    """How much plastic the blade takes, relative: thickness ratio x chord^2
    summed along the span. Only used to order blades from light to heavy."""
    st = stations(design, 25)
    t = np.array([thickness_ratio(design, s, c) for s, c in zip(st["shape"], st["chord"])])
    return float(np.sum(t * st["chord"] ** 2 * st["dr"]))


def _score(args):
    """One blade on the coarse mesh with its best gear and load. Runs in a
    worker process, so everything comes in and goes out as plain dicts."""
    design, gen, drive, mean_wind, within_tested = args
    d = Design.from_dict(dict(design, sections=SEARCH_SECTIONS))
    g, dr = Generator.from_dict(gen), Drivetrain.from_dict(drive)
    geom = blade_geometry(d)
    curves = rotor_curves(d, tsr_grid=SEARCH_TSR, geom=geom)
    passed, _ = tuning.rank(d, g, dr, curves, static_torque(d, geom), mean_wind, within_tested)
    return {"design": design, "best": passed[0] if passed else None}


def _check(args):
    """A finalist at full resolution: its best gear and load again, then the
    full analysis with them for strength and the numbers the page shows."""
    design, gen, drive, mean_wind, within_tested = args
    d, g, dr = Design.from_dict(design), Generator.from_dict(gen), Drivetrain.from_dict(drive)
    geom = blade_geometry(d)
    curves = rotor_curves(d, tsr_grid=TSR_GRID, geom=geom)
    passed, _ = tuning.rank(d, g, dr, curves, static_torque(d, geom), mean_wind, within_tested)
    if not passed:
        return None
    best = passed[0]
    chosen = replace(dr, gear_ratio=best["gear_ratio"], load_ohm=best["load_ohm"])
    res = analyse(d, g, chosen)
    plain = replace(d, tip_shape="straight")
    safety = {s["case"]: s["safety_factor"] for s in res["structure"]}
    mass = next((s["blade_mass"] for s in res["structure"]), None)
    st = stations(plain, 25)       # tip numbers before the tip is shaped, as in candidates()
    return {
        "design": {k: design[k] for k in ("design_alpha", "chord_max", "shape_root", "shape_tip")},
        "gear_ratio": best["gear_ratio"], "load_ohm": best["load_ohm"],
        "kwh_year": best["kwh_year"], "power": best["power"],
        "start_wind": best["start_wind"], "stop_wind": best["stop_wind"], "stop_reason": best["stop_reason"],
        "max_current": best["max_current"], "gen_rpm_8": best["gen_rpm_8"],
        "beyond_tested": best["beyond_tested"], "tip_speed": best["tip_speed"],
        "safety_loaded": safety.get("med last"), "safety_free": safety.get("uden last"),
        "strong": all(v is None or v >= MIN_SAFETY for v in safety.values()),
        "blade_mass_g": None if mass is None else float(mass * 1000),
        "root_chord_mm": float(st["chord"][0] * 1000), "tip_chord_mm": float(st["chord"][-1] * 1000),
        "tip_mm": float(thickness_ratio(d, st["shape"][-1], st["chord"][-1]) * st["chord"][-1] * 1000),
    }


def _pool(fn, jobs, progress, lo, hi, label):
    out = [None] * len(jobs)
    if WORKERS == 1 or len(jobs) == 1:
        for i, j in enumerate(jobs):
            out[i] = fn(j)
            progress(lo + (hi - lo) * (i + 1) / len(jobs), label)
        return out
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fn, j): i for i, j in enumerate(jobs)}
        for n, f in enumerate(as_completed(futures), 1):
            out[futures[f]] = f.result()
            progress(lo + (hi - lo) * n / len(jobs), label)
    return out


def search(design: Design, gen: Generator, drive: Drivetrain,
           mean_wind=energy.DEFAULT_MEAN_WIND, within_tested=False, progress=None):
    """Search design angle, root and tip thickness and largest root chord for
    the design's tip speed ratio, length, hub and family. Gear efficiency and
    bearing friction come from `drive`; gear and load are chosen per blade."""
    progress = progress or (lambda f, m="": None)
    grid, too_thin = candidates(design)
    if not grid:
        raise ValueError("ingen af kombinationerne giver en spids, der er tyk nok til at printe")
    args = lambda d: (d.to_dict(), gen.to_dict(), drive.to_dict(), float(mean_wind), bool(within_tested))
    progress(0.01, f"afprøver {len(grid)} blade...")
    scored = _pool(_score, [args(d) for d in grid], progress, 0.02, 0.7, "afprøver blade")
    scored = sorted((s for s in scored if s["best"]), key=lambda s: -s["best"]["kwh_year"])
    if not scored:
        raise ValueError("ingen af bladene gav strøm med nogen kombination af gear og modstand")

    # finalists: the one with the most energy, and the lightest of those nearly as good
    top_kwh = scored[0]["best"]["kwh_year"]
    near = [s for s in scored if s["best"]["kwh_year"] >= (1.0 - NEAR) * top_kwh]
    near.sort(key=lambda s: material(Design.from_dict(s["design"])))
    finalists = [scored[0]] + [s for s in near if s is not scored[0]][:CHECK - 1]
    checked = _pool(_check, [args(Design.from_dict(s["design"])) for s in finalists],
                    progress, 0.7, 1.0, "regner de bedste igen")
    checked = [c for c in checked if c]
    weak = [c for c in checked if not c["strong"]]
    strong = [c for c in checked if c["strong"]]
    most = max((c["kwh_year"] for c in strong), default=0.0)
    for c in strong:
        c["most_energy"] = c["kwh_year"] == most
        c["near_best"] = c["kwh_year"] >= (1.0 - NEAR) * most
    # recommended first: the lightest of those nearly as good as the best
    good = sorted(strong, key=lambda c: (not c["near_best"], c["blade_mass_g"] or 0.0, -c["kwh_year"]))
    shown = good[:TOP]
    if strong and not any(c["most_energy"] for c in shown):
        shown = shown[:TOP - 1] + [next(c for c in strong if c["most_energy"])]
    return {
        "best": shown, "tried": len(grid), "too_thin": too_thin,
        "weak": len(weak), "checked": len(checked),
        "mean_wind": float(mean_wind), "within_tested": bool(within_tested),
        "fixed": {"design_tsr": design.design_tsr, "blade_length": design.blade_length,
                  "hub_radius": design.hub_radius, "blades": design.blades, "family": design.family},
        "near": NEAR,
        "limits": {"min_safety": MIN_SAFETY, "min_tip_mm": MIN_TIP_MM,
                   "tested_rpm": gen.tested_rpm, "max_current": gen.max_current},
        "grid": {"design_alpha": ALPHAS, "chord_max": CHORDS, "shape_root": ROOTS, "shape_tip": TIPS},
    }
