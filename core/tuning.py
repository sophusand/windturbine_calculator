"""
The gear ratio and load resistor that give the most energy over a year.

The rotor's torque curves do not depend on the drivetrain, so they are worked
out once; every combination after that is only a few operating-point lookups,
and the whole grid takes well under a second on top of the rotor calculation.

A combination is thrown out if it breaks either of these:
  - the current goes above the generator's tested maximum in any wind up to
    9 m/s
  - the rotor cannot get from rest onto its working point by itself at 6 m/s
    (it does not start, or the load holds it at low speed in stall)
and, if asked for, a third:
  - the generator runs faster at 8 m/s than it has been tested at. Without it
    the best combinations for the default blade all run it far above that.
"""
import numpy as np

from . import energy
from .analysis import WINDS, rotor_curves, static_torque, start_wind, SAFE_TIP_SPEED
from .design import Design, blade_geometry
from .generator import Generator, Drivetrain, operating_point, breakaway_torque

GEARS = [float(g) for g in np.arange(1.5, 6.0 + 1e-9, 0.25)]
# E12 values, so every answer is a resistor you can buy
LOADS = [2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2, 10.0, 12.0, 15.0, 18.0,
         22.0, 27.0, 33.0, 39.0, 47.0, 56.0, 68.0]
CURRENT_WIND = 9.0      # current limit checked in every wind up to this
START_CHECK_WIND = 6.0  # must reach its working point from rest here
REPORT_WINDS = (4.0, 6.0, 8.0)
TOP = 5


def evaluate(design: Design, gen: Generator, drive: Drivetrain, curves, static,
             mean_wind=energy.DEFAULT_MEAN_WIND, within_tested=False):
    """One gear and load (those in `drive`) on rotor curves already worked
    out. Returns what the table shows, plus why it was rejected, if it was."""
    R = design.tip_radius
    ops = {v: operating_point(curves[v]["rpm"], curves[v]["torque"], gen, drive) for v in WINDS}
    work = {v: op["working"] for v, op in ops.items()}

    # the same power curve analyse() hands to the energy code
    curve = [[v, work[v]["power"] if work[v] else 0.0] for v in WINDS]
    loaded = [w for v, w in work.items() if w and v <= CURRENT_WIND]
    max_current = max((w["current"] for w in loaded), default=0.0)
    tip_speed = max((w["rotor_rpm"] * 2 * np.pi / 60 * R for w in loaded), default=0.0)

    six = ops[START_CHECK_WIND]
    reasons = []
    if max_current > gen.max_current:
        reasons.append("current")
    if not (six["working"] and six["starts"] and not six["trapped"]):
        reasons.append("start")
    eight = work.get(8.0)
    gen_rpm8 = eight["gen_rpm"] if eight else None
    if within_tested and gen_rpm8 is not None and gen_rpm8 > gen.tested_rpm:
        reasons.append("rpm")

    return {
        "gear_ratio": float(drive.gear_ratio), "load_ohm": float(drive.load_ohm),
        "ok": not reasons, "rejected": reasons,
        "kwh_year": energy.annual_energy(curve, mean_wind)["kwh_year"],
        "power": {f"{v:g}": (work[v]["power"] if work[v] else 0.0) for v in REPORT_WINDS},
        "start_wind": start_wind(static, breakaway_torque(gen, drive)),
        "max_current": float(max_current),
        "gen_rpm_8": gen_rpm8,
        "beyond_tested": bool(gen_rpm8 is not None and gen_rpm8 > gen.tested_rpm),
        "tip_speed": float(tip_speed),
        "fast_tip": bool(tip_speed > SAFE_TIP_SPEED),
    }


def search(design: Design, gen: Generator, drive: Drivetrain,
           mean_wind=energy.DEFAULT_MEAN_WIND, within_tested=False,
           gears=None, loads=None, top=TOP, progress=None):
    """Try every gear x load and return the best `top` that pass, most
    energy first. Gear efficiency and bearing friction stay as in `drive`."""
    progress = progress or (lambda f, m="": None)
    gears = GEARS if gears is None else gears
    loads = LOADS if loads is None else loads
    geom = blade_geometry(design)
    curves = rotor_curves(design, progress=lambda f, m: progress(0.85 * f, f"rotor: {m}"), geom=geom)
    progress(0.86, "starter...")
    static = static_torque(design, geom)

    passed, rejected = [], {"current": 0, "start": 0, "rpm": 0}
    for i, g in enumerate(gears):
        for ohm in loads:
            d = Drivetrain(float(g), drive.gear_efficiency, drive.bearing_friction, float(ohm))
            c = evaluate(design, gen, d, curves, static, mean_wind, within_tested)
            if c["ok"]:
                passed.append(c)
            for r in c["rejected"]:
                rejected[r] += 1
        progress(0.86 + 0.14 * (i + 1) / len(gears), f"gear {g:g}")

    # what the sliders are set to now, to compare against
    current = evaluate(design, gen, drive, curves, static, mean_wind, within_tested)

    # equal energy: the one that works the generator less hard
    passed.sort(key=lambda c: (-c["kwh_year"], c["max_current"]))
    return {"best": passed[:top], "current": current, "mean_wind": float(mean_wind), "within_tested": bool(within_tested),
            "tried": len(gears) * len(loads), "passed": len(passed), "rejected": rejected,
            "limits": {"max_current": gen.max_current, "current_wind": CURRENT_WIND,
                       "start_wind": START_CHECK_WIND, "tested_rpm": gen.tested_rpm,
                       "tip_speed": SAFE_TIP_SPEED},
            "gears": [float(g) for g in gears], "loads": [float(o) for o in loads]}
