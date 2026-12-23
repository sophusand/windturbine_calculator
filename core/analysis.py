"""
Performance of the rotor, of the rotor coupled to the generator, and blade
strength.
"""
import numpy as np

from . import airfoil, bem, checks, energy, polars
from .design import Design, blade_geometry, section_coordinates
from .generator import (Generator, Drivetrain, operating_point, load_torque,
                        breakaway_torque, best_load)

WINDS = [3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0]
CHART_WINDS = [4.0, 6.0, 8.0]
START_WINDS = np.arange(2.0, 9.01, 0.25)   # where to look for the start wind
# Fine at low tip speed ratio, where the torque curve dips and decides whether
# the rotor gets going, coarser across the working range and out to runaway.
TSR_GRID = np.concatenate([np.arange(0.0, 2.0, 0.25), np.arange(2.0, 14.01, 0.25)])

# Printed PETG. Printed upright, the layers lie across the span, so it is the
# bond between layers -- roughly half the strength of the plastic itself --
# that carries the bending and the centrifugal pull.
PETG_DENSITY = 1270.0          # kg/m3
PETG_MODULUS = 2.0e9           # Pa
PETG_LAYER_STRENGTH = 25.0     # MPa, across layers
FILL = 0.55                    # printed mass / solid mass (4 walls + ~25 % infill)
STIFFNESS = 0.6                # bending stiffness of that print / solid section

SAFE_TIP_SPEED = 60.0          # m/s, limit used for the warnings


def _polars(design: Design):
    return polars.load(design.family, design.flow)


def rotor_curves(design: Design, winds=WINDS, tsr_grid=TSR_GRID, progress=None, geom=None):
    """Torque, power coefficient and thrust against rotor speed, per wind speed."""
    pol = _polars(design)
    geom = geom or blade_geometry(design)
    out = {}
    for i, v in enumerate(winds):
        rpm = tsr_grid * v / design.tip_radius * 60.0 / (2.0 * np.pi)
        rows = [bem.solve_rotor(pol, geom, v, n, design.rho) for n in rpm]
        out[v] = {"rpm": rpm, "tsr": tsr_grid.copy(),
                  "torque": np.array([r["torque"] for r in rows]),
                  "cp": np.array([r["cp"] for r in rows]),
                  "thrust": np.array([r["thrust"] for r in rows])}
        if progress:
            progress((i + 1) / len(winds), f"{v:g} m/s")
    return out


def structure(design: Design, geom, wind, rpm, fill=FILL):
    """Centrifugal pull and flapwise bending along the blade at one condition.

    The tip deflection ignores the stiffening from rotation, so it is an upper
    bound.
    """
    pol = _polars(design)
    res = bem.solve_rotor(pol, geom, wind, rpm, design.rho, detail=True)
    r, chord, dr = geom["r"], geom["chord"], geom["dr"]
    props = [airfoil.section_properties(section_coordinates(design, s, c))
             for s, c in zip(geom["shape"], chord)]
    area = np.array([p["area"] for p in props]) * chord ** 2
    inertia = np.array([p["ixx"] for p in props]) * chord ** 4 * (STIFFNESS if fill < 1 else 1.0)
    y_max = np.array([p["y_max"] for p in props]) * chord
    mass_per_m = PETG_DENSITY * area * fill
    fn = np.array([s["fn"] if s else 0.0 for s in res["sections"]])
    ft = np.array([s["ft"] if s else 0.0 for s in res["sections"]])
    omega = rpm * 2.0 * np.pi / 60.0
    twist = np.radians(geom["twist"])

    pull = np.array([(mass_per_m[i:] * omega ** 2 * r[i:] * dr[i:]).sum() for i in range(len(r))])
    m_flap = np.array([(fn[i:] * (r[i:] - r[i]) * dr[i:]).sum() for i in range(len(r))])
    m_edge = np.array([(ft[i:] * (r[i:] - r[i]) * dr[i:]).sum() for i in range(len(r))])
    # bending about each section's own weak axis, which is turned by the twist
    m_weak = m_flap * np.cos(twist) + m_edge * np.sin(twist)
    stress = (m_weak * y_max / inertia + pull / (area * fill)) / 1e6
    curvature = m_flap / (PETG_MODULUS * inertia)
    deflection = float(np.sum(np.cumsum(curvature * dr) * dr))
    i = int(np.argmax(stress))
    return {
        "wind": float(wind), "rpm": float(rpm),
        "tip_speed": float(omega * design.tip_radius),
        "thrust": float(res["thrust"]),
        "blade_mass": float((mass_per_m * dr).sum()),
        "root_pull": float(pull[0]),
        "root_moment": float(m_flap[0]),
        "max_stress": float(stress[i]),
        "max_stress_radius": float(r[i]),
        "safety_factor": float(PETG_LAYER_STRENGTH / stress[i]) if stress[i] > 0 else None,
        "tip_deflection": deflection,
    }


def blade_loads(design: Design, wind, rpm):
    """Force along one blade [N/m] at one condition, for the 3D view.

    `induction` is the axial induction of the whole rotor, from its thrust by
    momentum theory. It is capped where that theory stops holding, and only
    shapes the drawn wake.
    """
    res = bem.solve_rotor(_polars(design), blade_geometry(design), wind, rpm, design.rho, detail=True)
    rows = [s for s in res["sections"] if s]
    ct = res["thrust"] / (0.5 * design.rho * np.pi * design.tip_radius ** 2 * wind ** 2)
    return {"wind": float(wind), "rpm": float(rpm),
            "r": [s["r"] for s in rows],
            "fn": [s["fn"] for s in rows],         # downwind
            "ft": [s["ft"] for s in rows],         # the way the rotor turns
            "thrust": res["thrust"], "torque": res["torque"], "tsr": res["tsr"],
            "induction": float(0.5 * (1.0 - np.sqrt(1.0 - np.clip(ct, 0.0, 0.91))))}


def _interp_crossing(xs, ys, level):
    """Smallest x at which ys rises through level (linear between points)."""
    for i in range(1, len(xs)):
        if ys[i - 1] < level <= ys[i]:
            f = (level - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(xs[i - 1] + f * (xs[i] - xs[i - 1]))
    return float(xs[0]) if ys[0] >= level else None


def static_torque(design: Design, geom=None, winds=START_WINDS):
    """Rotor torque at standstill against wind speed. Where it rises past the
    drivetrain's breakaway torque is the wind the turbine starts in."""
    pol = _polars(design)
    geom = geom or blade_geometry(design)
    return winds, np.array([bem.solve_rotor(pol, geom, v, 0.0, design.rho)["torque"] for v in winds])


def start_wind(static, need):
    """Weakest wind [m/s] whose standstill torque overcomes `need` [Nm], or
    None if even the strongest wind in `static` does not."""
    return _interp_crossing(*static, need)


def analyse(design: Design, gen: Generator, drive: Drivetrain, progress=None):
    """Everything the UI shows after 'Beregn ydelse'."""
    progress = progress or (lambda f, m="": None)
    geom = blade_geometry(design)
    R = design.tip_radius
    curves = rotor_curves(design, progress=lambda f, m: progress(0.85 * f, f"rotor: {m}"), geom=geom)

    # --- the rotor on its own: best it can do at each wind speed
    rotor = []
    for v in WINDS:
        c = curves[v]
        i = int(np.argmax(c["cp"]))
        rotor.append({"wind": v, "cp_max": float(c["cp"][i]), "tsr_best": float(c["tsr"][i]),
                      "rpm_best": float(c["rpm"][i]),
                      "power_max": float(c["cp"][i] * 0.5 * design.rho * design.swept_area * v ** 3),
                      "static_torque": float(c["torque"][0])})

    # --- coupled to the generator
    progress(0.88, "coupling the generator...")
    operating = []
    for v in WINDS:
        c = curves[v]
        op = operating_point(c["rpm"], c["torque"], gen, drive)
        free = operating_point(c["rpm"], c["torque"], gen, drive, open_circuit=True)["working"]
        w = op["working"]
        row = {"wind": v, "starts": op["starts"], "trapped": op["trapped"], "ok": w is not None}
        if op["reached"]:
            row.update({"reached_power": op["reached"]["power"],
                        "reached_rpm": op["reached"]["rotor_rpm"],
                        "reached_current": op["reached"]["current"]})
        if w:
            wind_power = 0.5 * design.rho * design.swept_area * v ** 3
            row.update(w)
            row.update({
                "tsr": w["rotor_rpm"] * 2 * np.pi / 60 * R / v,
                "tip_speed": w["rotor_rpm"] * 2 * np.pi / 60 * R,
                "cp": w["rotor_power"] / wind_power,
                "efficiency": w["power"] / wind_power,
                "over_current": bool(w["current"] > gen.max_current),
                "beyond_tested": bool(w["gen_rpm"] > gen.tested_rpm),
            })
        # what it settles at from rest, which is what the energy over a year counts
        row["delivered_power"] = energy.delivered_power(row)
        row["delivered_current"] = energy.delivered_current(row)
        if free:
            row.update({"free_rpm": free["rotor_rpm"],
                        "free_tip_speed": free["rotor_rpm"] * 2 * np.pi / 60 * R,
                        "free_gen_rpm": free["gen_rpm"]})
        operating.append(row)

    # --- starting
    need = breakaway_torque(gen, drive)
    start = start_wind(static_torque(design, geom), need)
    reach = next((o["wind"] for o in operating if o["ok"] and o["starts"] and not o["trapped"]), None)

    # --- the resistor that would be best at each wind speed
    loads = []
    for v in (4.0, 5.0, 6.0, 7.0, 8.0):
        b = best_load(curves[v]["rpm"], curves[v]["torque"], gen, drive)
        if b:
            loads.append({"wind": v, "load_ohm": b["load_ohm"], "power": b["power"],
                          "current": b["current"]})

    # --- strength: the fastest it runs with the load on, and running free
    progress(0.94, "styrke...")
    loaded = [o for o in operating if o["ok"] and o["wind"] <= 8.0]
    strength = []
    if loaded:
        o = loaded[-1]
        strength.append(dict(structure(design, geom, o["wind"], o["rotor_rpm"]), case="loaded"))
    free10 = next((o for o in operating if o["wind"] == 10.0 and "free_rpm" in o), None)
    if free10:
        strength.append(dict(structure(design, geom, 10.0, free10["free_rpm"]), case="unloaded"))

    # --- chart data
    top = max((o["free_rpm"] for o in operating if o["wind"] <= 8.0 and "free_rpm" in o), default=1500.0)
    line_rpm = np.linspace(0.0, top, 60)
    chart = {
        "cp": {f"{v:g}": [[float(t), float(c)] for t, c in zip(curves[v]["tsr"], curves[v]["cp"])
                          if c > -0.05 and t >= 0.5] for v in CHART_WINDS},
        "torque": {f"{v:g}": [[float(n), float(q)] for n, q in zip(curves[v]["rpm"], curves[v]["torque"])
                              if q > -0.02] for v in CHART_WINDS},
        "load_line": [[float(n), float(q)] for n, q in zip(line_rpm, load_torque(gen, drive, line_rpm))],
        "friction_line": [[float(n), float(q)] for n, q in
                          zip(line_rpm, load_torque(gen, drive, line_rpm, open_circuit=True))],
    }

    progress(1.0, "done")
    out = {"rotor": rotor, "operating": operating,
            "start": {"torque_needed": float(need), "wind": start, "wind_with_load": reach},
            "best_load": loads, "structure": strength, "chart": chart,
            # for the energy over a year, which the page works out separately
            # (/api/energy) so the mean wind can change without a new analysis
            "power_curve": energy.power_curve(operating),
            "cutout": dict(zip(("wind", "reason"), energy.cutout_wind(operating, gen.max_current))),
            "cl_ref": geom["cl_ref"], "limits": {"tip_speed": SAFE_TIP_SPEED, "layer_strength": PETG_LAYER_STRENGTH}}
    out["checks"] = checks.ready_to_print(design, gen, out)
    return out


def mesh_convergence(design: Design, wind, section_counts, progress=None):
    """The same operating point with more and more blade sections. A result is
    only worth trusting once it stops moving."""
    pol = _polars(design)
    rpm = design.design_tsr * wind / design.tip_radius * 60.0 / (2.0 * np.pi)
    rows = []
    for i, n in enumerate(section_counts):
        res = bem.solve_rotor(pol, blade_geometry(design, n), wind, rpm, design.rho)
        rows.append({"sections": int(n), "cp": res["cp"], "power": res["power"],
                     "converged": res["converged"]})
        if progress:
            progress((i + 1) / len(section_counts), f"{n} sektioner")
    return rows
