"""
The gear ratio and load resistor that give the most energy over a year.

The rotor's torque curves do not depend on the drivetrain, so they are worked
out once; every combination after that is only a few operating-point lookups,
and the whole grid takes well under a second on top of the rotor calculation.

Combinations are ranked by the same energy figure the page shows (core/energy):
only power the turbine reaches from rest counts, and it counts as stopped from
the wind where the current passes the generator's limit. A gear that is too
high to start, or a load that draws too much current, therefore simply scores
low - there is no separate rule for it. The one rule that can throw a
combination out is optional: the generator must not run faster at 8 m/s than
it has been tested at. Without it the best combinations for the default blade
all run it far above that.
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
REPORT_WINDS = (4.0, 6.0, 8.0)
TOP = 5


def _rows(curves, gen, drive):
    """Operating points with the keys core/energy reads, as analyse() makes them."""
    rows = []
    for v in WINDS:
        op = operating_point(curves[v]["rpm"], curves[v]["torque"], gen, drive)
        row = {"wind": v, "starts": op["starts"], "trapped": op["trapped"], "ok": op["working"] is not None}
        if op["working"]:
            row.update(op["working"])
        if op["reached"]:
            row.update({"reached_power": op["reached"]["power"], "reached_current": op["reached"]["current"]})
        rows.append(row)
    return rows


def evaluate(design: Design, gen: Generator, drive: Drivetrain, curves, static,
             mean_wind=energy.DEFAULT_MEAN_WIND, within_tested=False):
    """One gear and load (those in `drive`) on rotor curves already worked
    out. Returns what the table shows, and whether the optional rpm rule
    threw it out."""
    R = design.tip_radius
    rows = _rows(curves, gen, drive)
    stop, stop_reason = energy.cutout_wind(rows, gen.max_current)
    running = [r for r in rows if r["wind"] <= stop + 1e-9 and energy.delivered_power(r) > 0.0]
    max_current = max((energy.delivered_current(r) for r in running), default=0.0)
    tip_speed = max((r["rotor_rpm"] * 2 * np.pi / 60 * R for r in running
                     if r.get("rotor_rpm") and not r.get("trapped")), default=0.0)

    eight = next(r for r in rows if r["wind"] == 8.0)
    gen_rpm8 = eight["gen_rpm"] if eight.get("ok") else None
    too_fast = bool(within_tested and gen_rpm8 is not None and gen_rpm8 > gen.tested_rpm)
    delivered = {r["wind"]: energy.delivered_power(r) for r in rows}

    return {
        "gear_ratio": float(drive.gear_ratio), "load_ohm": float(drive.load_ohm),
        "ok": not too_fast, "rejected": ["rpm"] if too_fast else [],
        "kwh_year": energy.annual_energy(energy.power_curve(rows), mean_wind, stop)["kwh_year"],
        "power": {f"{v:g}": (delivered[v] if v <= stop else 0.0) for v in REPORT_WINDS},
        "start_wind": start_wind(static, breakaway_torque(gen, drive)),
        "stop_wind": float(stop), "stop_reason": stop_reason,
        "max_current": float(max_current),
        "gen_rpm_8": gen_rpm8,
        "beyond_tested": bool(gen_rpm8 is not None and gen_rpm8 > gen.tested_rpm),
        "tip_speed": float(tip_speed),
        "fast_tip": bool(tip_speed > SAFE_TIP_SPEED),
    }


def rank(design: Design, gen: Generator, drive: Drivetrain, curves, static,
         mean_wind=energy.DEFAULT_MEAN_WIND, within_tested=False, gears=None, loads=None,
         progress=None):
    """Every gear x load on rotor curves already worked out: those that pass,
    most energy first, and how many the rpm rule threw out. Gear efficiency
    and bearing friction stay as in `drive`."""
    gears = GEARS if gears is None else gears
    loads = LOADS if loads is None else loads
    passed, too_fast = [], 0
    for i, g in enumerate(gears):
        for ohm in loads:
            d = Drivetrain(float(g), drive.gear_efficiency, drive.bearing_friction, float(ohm))
            c = evaluate(design, gen, d, curves, static, mean_wind, within_tested)
            if c["ok"]:
                passed.append(c)
            else:
                too_fast += 1
        if progress:
            progress((i + 1) / len(gears), g)
    # equal energy: the one that works the generator less hard
    passed.sort(key=lambda c: (-c["kwh_year"], c["max_current"]))
    return passed, too_fast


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

    passed, too_fast = rank(design, gen, drive, curves, static, mean_wind, within_tested, gears, loads,
                            lambda f, g: progress(0.86 + 0.14 * f, f"gear {g:g}"))

    # what the sliders are set to now, to compare against
    current = evaluate(design, gen, drive, curves, static, mean_wind, within_tested)

    best = passed[:top]
    same = lambda a, b: abs(a["gear_ratio"] - b["gear_ratio"]) < 1e-9 and abs(a["load_ohm"] - b["load_ohm"]) < 1e-9
    return {"best": best, "current": current,
            # the table marks the current setting in place instead of repeating it
            "current_in_best": any(same(c, current) for c in best),
            "mean_wind": float(mean_wind), "within_tested": bool(within_tested),
            "tried": len(gears) * len(loads), "passed": len(passed), "too_fast": too_fast,
            "limits": {"max_current": gen.max_current, "stop_wind": energy.STOP_WIND,
                       "tested_rpm": gen.tested_rpm, "tip_speed": SAFE_TIP_SPEED},
            "gears": [float(g) for g in gears], "loads": [float(o) for o in loads]}
