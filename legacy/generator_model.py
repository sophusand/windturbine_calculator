"""
Task 2: aero-electric coupling.

Takes a rotor torque-vs-rpm curve (at a fixed wind speed, from Task 1's BEM sweep)
and a gear ratio, couples it to the measured generator model (Ke, R_internal,
friction-vs-rpm curve), and solves for the equilibrium generator rpm at a given
electrical load current -- then sweeps load current and gear ratio to find where
the 6-8 m/s wind range lands inside the generator's 1700-2200 rpm / 60-70%-efficiency
sweet spot.

Generator model (from the dynamometer characterization report):
    Ke = 0.0425 V/(rad/s)   (loaded-fit value)
    R_internal = 0.262 Ohm
    Kt = 0.0219 Nm/A        (flagged uncertain -- sanity check only)
    friction+windage torque vs rpm, no electrical load (measured)
    target sweet spot: 1700-2200 rpm @ ~2 A, best measured point 1973 rpm/2.0A/70.1%
    generator can't usefully deliver more than ~5A (voltage collapses)

Equilibrium condition, at a given rotor rpm (post-gearbox, i.e. generator rpm):
    Q_rotor(rotor_rpm) / gear_ratio == Q_friction(gen_rpm) + Q_electromagnetic(I)
    where gen_rpm = rotor_rpm * gear_ratio, and for a permanently-excited DC-type
    generator, back-EMF V = Ke * omega_gen, terminal voltage under load
    V_terminal = V - I * R_internal, electrical power = V_terminal * I,
    and (assuming Kt ~ Ke, standard for this machine type) electromagnetic torque
    Q_em = Ke * I.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from design import common  # noqa: E402

# --- Generator model (measured) -----------------------------------------
KE = 0.0425          # V per rad/s
R_INTERNAL = 0.262    # Ohm
KT = 0.0219           # Nm/A -- uncertain, sanity-check only (see module docstring)

FRICTION_RPM = np.array([150, 430, 630, 800, 1000, 1280, 1520, 1750, 1980, 2200, 2300], dtype=float)
FRICTION_NM = np.array([0.068, 0.110, 0.126, 0.131, 0.131, 0.124, 0.119, 0.115, 0.111, 0.102, 0.096])
_friction_interp = interp1d(FRICTION_RPM, FRICTION_NM, kind="linear",
                             bounds_error=False, fill_value=(FRICTION_NM[0], FRICTION_NM[-1]))


def friction_torque(gen_rpm):
    return float(_friction_interp(gen_rpm))


def electromagnetic_torque(current):
    return KE * current  # Nm; assumes Kt ~ Ke for this machine (Kt measurement flagged uncertain)


def generator_equilibrium(rotor_torque_fn, gear_ratio, current, rpm_bracket=(50, 2600)):
    """
    Solve for the generator rpm where rotor torque (reflected through the gearbox)
    equals friction + electromagnetic load torque, at a fixed electrical current.

    rotor_torque_fn(rotor_rpm) -> Nm, must be defined/interpolable over the rotor's
    own rpm range; rotor_rpm = gen_rpm / gear_ratio.
    """
    def residual(gen_rpm):
        rotor_rpm = gen_rpm / gear_ratio
        try:
            q_rotor = rotor_torque_fn(rotor_rpm)
        except ValueError:
            return 1e6  # out of range -> push solver away
        q_reflected = q_rotor / gear_ratio
        q_load = friction_torque(gen_rpm) + electromagnetic_torque(current)
        return q_reflected - q_load

    lo, hi = rpm_bracket
    r_lo, r_hi = residual(lo), residual(hi)
    if r_lo * r_hi > 0:
        return None  # no equilibrium in bracket (rotor can't drive this load at all, or runs away)
    gen_rpm = brentq(residual, lo, hi, xtol=1.0)
    return gen_rpm


def evaluate_operating_point(rotor_torque_fn, gear_ratio, current):
    gen_rpm = generator_equilibrium(rotor_torque_fn, gear_ratio, current)
    if gen_rpm is None:
        return None
    omega_gen = gen_rpm * 2 * np.pi / 60.0
    v_back_emf = KE * omega_gen
    v_terminal = v_back_emf - current * R_INTERNAL
    if v_terminal <= 0:
        return None
    elec_power = v_terminal * current
    q_em = electromagnetic_torque(current)
    mech_power_in = q_em * omega_gen + friction_torque(gen_rpm) * omega_gen
    efficiency = elec_power / mech_power_in if mech_power_in > 0 else 0.0
    rotor_rpm = gen_rpm / gear_ratio
    rotor_torque = rotor_torque_fn(rotor_rpm)
    rotor_power = rotor_torque * rotor_rpm * 2 * np.pi / 60.0
    return {
        "gen_rpm": gen_rpm,
        "rotor_rpm": rotor_rpm,
        "current": current,
        "v_terminal": v_terminal,
        "elec_power": elec_power,
        "efficiency": efficiency,
        "rotor_power": rotor_power,
        "system_efficiency": elec_power / rotor_power if rotor_power > 0 else 0.0,
    }


def make_torque_fn_at_wind_speed(v, sweep_json_path=None):
    """
    Build an off-design rotor_torque_fn(rotor_rpm) AT A FIXED WIND SPEED, reusing
    Task 1's sweep data rather than running new (expensive) BEM cases: Task 1 already
    computed (rpm, Q) at v for every candidate TSR in {2.5, 3.0, 3.5, 4.0} -- reading
    across TSRs at fixed v is exactly the rotor's off-design torque-vs-rpm behavior at
    that wind speed (varying rpm away from the "on-design" point moves local TSR away
    from whichever candidate was simulated). Only 4 points, so this is a coarse
    (piecewise-linear) approximation of the true curve, not a fresh BEM rpm sweep --
    flagged as a simplification: a real rpm sweep at fixed v would resolve the curve's
    actual shape between these points, and is worth doing once the design is close to
    final and it's clear which precision matters.
    """
    if sweep_json_path is None:
        sweep_json_path = os.path.join(common.DESIGN_DIR, "tsr_sweep_results.json")
    with open(sweep_json_path) as f:
        data = json.load(f)
    rpms, qs = [], []
    for tsr_key, tsr_data in data.items():
        for row in tsr_data["rows"]:
            if row["converged"] and abs(row["v"] - v) < 1e-6:
                rpms.append(row["rpm"])
                qs.append(row["Q"])
    if len(rpms) < 2:
        raise ValueError(f"Not enough converged TSR points at v={v} to build a torque curve")
    order = np.argsort(rpms)
    rpms = np.array(rpms)[order]
    qs = np.array(qs)[order]
    f = interp1d(rpms, qs, kind="linear", bounds_error=True)
    return f, float(rpms.min()), float(rpms.max())


def sweep_gear_ratios_and_current(wind_speeds=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
                                   gear_ratios=None, currents=None):
    """
    For each wind speed, build its own off-design torque-vs-rpm curve (see
    make_torque_fn_at_wind_speed), then for every (gear_ratio, current) pair solve
    the mechanical/electrical equilibrium and report generator rpm/power/efficiency.
    Reports which gear ratio best centers the 6-8 m/s wind range inside the
    1700-2200 rpm sweet spot.
    """
    if gear_ratios is None:
        gear_ratios = np.arange(2.0, 12.01, 0.5)
    if currents is None:
        currents = np.arange(0.5, 5.01, 0.5)

    torque_data = {}
    for v in wind_speeds:
        try:
            torque_data[v] = make_torque_fn_at_wind_speed(v)
        except ValueError:
            torque_data[v] = None

    results = []
    sweet_spot_targets = [v for v in wind_speeds if 6 <= v <= 8]
    for gr in gear_ratios:
        for I in currents:
            row = {"gear_ratio": float(gr), "current": float(I), "points": []}
            in_sweet_spot_count = 0
            for v in wind_speeds:
                point = {"v": v}
                entry = torque_data.get(v)
                if entry is not None:
                    torque_fn, rpm_min, rpm_max = entry

                    def rotor_torque_bounded(rotor_rpm, _fn=torque_fn, _lo=rpm_min, _hi=rpm_max):
                        if rotor_rpm < _lo or rotor_rpm > _hi:
                            raise ValueError("out of range")
                        return float(_fn(rotor_rpm))

                    try:
                        op = evaluate_operating_point(rotor_torque_bounded, gr, I)
                    except ValueError:
                        op = None
                    if op is not None:
                        point.update(op)
                        if v in sweet_spot_targets and 1700 <= op["gen_rpm"] <= 2200:
                            in_sweet_spot_count += 1
                row["points"].append(point)
            row["sweet_spot_hits"] = in_sweet_spot_count
            row["sweet_spot_total"] = len(sweet_spot_targets)
            results.append(row)

    results.sort(key=lambda r: -r["sweet_spot_hits"])
    return results


def main():
    print("Generator model self-check at a few (rpm, current) points:")
    for gen_rpm in [1700, 1973, 2200]:
        for current in [1.0, 2.0, 3.0]:
            omega = gen_rpm * 2 * np.pi / 60.0
            v_back = KE * omega
            v_term = v_back - current * R_INTERNAL
            p_elec = v_term * current if v_term > 0 else float("nan")
            q_load = friction_torque(gen_rpm) + electromagnetic_torque(current)
            p_mech = q_load * omega
            eff = p_elec / p_mech if p_mech > 0 else float("nan")
            print(f"  rpm={gen_rpm:5d}  I={current:.1f}A  V_term={v_term:5.2f}V  "
                  f"P_elec={p_elec:6.2f}W  eff={eff*100:5.1f}%")


if __name__ == "__main__":
    main()
