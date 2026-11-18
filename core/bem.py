"""
Blade element momentum solver.

For every blade section it finds the inflow angle at which the force on the
blade element equals the momentum the air loses passing through that ring of the
rotor. The angle is found by bracketing a single residual (Ning, "A simple
solution method for the blade element momentum equations with guaranteed
convergence", Wind Energy 2014), which always converges -- including at the
heavily twisted root and in the high-induction state at high tip speed ratio,
where iterating on the induction factors does not.

Included: Prandtl tip and hub loss, Buhl's empirical correction for heavily
loaded sections (axial induction above 0.4), drag in the induction, and a
Reynolds number that is solved together with the flow at each section.
Not included: stall delay from blade rotation, yaw, tower shadow.

The original project wrapped the Python-BEM solver instead. That solver is kept
in tools/ for cross-checking: the two agree to three decimals on every section
that is not heavily loaded, and tools/crosscheck.py shows where and why the old
one goes wrong on those that are.
"""
import numpy as np
from scipy.optimize import brentq

NU = 1.46e-5      # kinematic viscosity of air at 15 C, m2/s


def _induction(phi, sigma, cn, ct, loss):
    s, c = np.sin(phi), np.cos(phi)
    k = sigma * cn / (4.0 * loss * s * s)
    kp = sigma * ct / (4.0 * loss * s * c)
    if phi > 0:
        if k <= 2.0 / 3.0:                      # ordinary momentum theory
            a = k / (1.0 + k) if abs(1.0 + k) > 1e-9 else 0.0
        else:                                   # heavily loaded: Buhl's curve
            g1 = 2.0 * loss * k - (10.0 / 9.0 - loss)
            g2 = max(2.0 * loss * k - loss * (4.0 / 3.0 - loss), 0.0)
            g3 = 2.0 * loss * k - (25.0 / 9.0 - 2.0 * loss)
            a = 1.0 - 1.0 / (2.0 * np.sqrt(g2)) if abs(g3) < 1e-6 else (g1 - np.sqrt(g2)) / g3
    else:                                       # propeller-brake state
        a = k / (k - 1.0) if k > 1.0 else 0.0
    ap = kp / (1.0 - kp) if abs(1.0 - kp) > 1e-9 else 0.0
    return a, ap, k, kp


def solve_section(polars, section, r, chord, twist_deg, blades, tip_radius, hub_radius,
                  wind, omega, rho):
    """One blade element. Returns None only if no physical solution exists."""
    lam_r = omega * r / wind
    sigma = blades * chord / (2.0 * np.pi * r)
    theta = np.radians(twist_deg)
    re = np.hypot(wind, omega * r) * chord / NU
    out = None
    for _ in range(3):                          # the Reynolds number depends on the answer

        def parts(phi):
            alpha = np.degrees(phi - theta)
            cl, cd = polars.lookup(section, alpha, re)
            s, co = np.sin(phi), np.cos(phi)
            cn = cl * co + cd * s
            ct = cl * s - cd * co
            sa = max(abs(s), 1e-6)
            tip = np.exp(-blades / 2.0 * (tip_radius - r) / (r * sa))
            hub = np.exp(-blades / 2.0 * (r - hub_radius) / (hub_radius * sa))
            loss = (2.0 / np.pi) ** 2 * np.arccos(min(tip, 1.0)) * np.arccos(min(hub, 1.0))
            loss = max(loss, 1e-4)
            return (alpha, cl, cd, cn, ct, loss) + _induction(phi, sigma, cn, ct, loss)

        def residual(phi):
            _, _, _, _, _, _, a, ap, k, kp = parts(phi)
            s, co = np.sin(phi), np.cos(phi)
            if phi > 0:
                # In the momentum region 1/(1-a) equals 1+k exactly. Writing it
                # that way avoids dividing by ~0 at tiny phi, where k -> -inf
                # and a rounded 1-a would flip the sign of the residual.
                first = s * (1.0 + k) if k <= 2.0 / 3.0 else s / (1.0 - a)
                return first - co / lam_r * (1.0 - kp)
            return s * (1.0 - k) - co / lam_r * (1.0 - kp)

        eps = 1e-6
        phi = None
        for lo, hi in ((eps, np.pi / 2), (-np.pi / 4, -eps), (np.pi / 2, np.pi - eps)):
            try:
                f_lo, f_hi = residual(lo), residual(hi)
                if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi < 0:
                    phi = brentq(residual, lo, hi, xtol=1e-7, maxiter=200)
                    break
            except (ValueError, ZeroDivisionError, FloatingPointError):
                continue
        if phi is None:
            return None
        alpha, cl, cd, cn, ct, loss, a, ap, _, _ = parts(phi)
        w = np.hypot(wind * (1.0 - a), omega * r * (1.0 + ap))
        re_new = w * chord / NU
        q = 0.5 * rho * w * w * chord
        out = {"r": float(r), "phi": float(np.degrees(phi)), "alpha": float(alpha),
               "cl": float(cl), "cd": float(cd), "a": float(a), "ap": float(ap),
               "loss": float(loss), "re": float(re_new),
               "fn": float(q * cn), "ft": float(q * ct)}       # N per metre of one blade
        if abs(re_new - re) / re < 0.02:
            break
        re = re_new
    return out


def solve_rotor(polars, geom, wind, rpm, rho=1.225, detail=False):
    """Torque, thrust and power of the whole rotor at one wind speed and rotor
    speed. `geom` is the dict from design.blade_geometry()."""
    omega = rpm * 2.0 * np.pi / 60.0
    blades, tip_radius, hub_radius = geom["blades"], geom["tip_radius"], geom["hub_radius"]
    torque = thrust = 0.0
    rows = []

    if omega < 1e-6:
        # Standstill: the wind meets each section at 90 degrees minus its twist.
        for r, c, tw, shape, dr in zip(geom["r"], geom["chord"], geom["twist"], geom["shape"], geom["dr"]):
            cl, cd = polars.lookup(polars.section(shape), 90.0 - tw, wind * c / NU)
            q = 0.5 * rho * wind * wind * c
            torque += blades * q * cl * r * dr
            thrust += blades * q * cd * dr
            rows.append({"r": float(r), "alpha": float(90.0 - tw), "cl": cl, "cd": cd,
                         "re": float(wind * c / NU), "a": 0.0, "ap": 0.0, "phi": 90.0,
                         "fn": float(q * cd), "ft": float(q * cl), "loss": 1.0})
        out = {"wind": float(wind), "rpm": 0.0, "tsr": 0.0, "torque": float(torque),
               "thrust": float(thrust), "power": 0.0, "cp": 0.0, "converged": True}
        if detail:
            out["sections"] = rows
        return out

    converged = True
    for r, c, tw, shape, dr in zip(geom["r"], geom["chord"], geom["twist"], geom["shape"], geom["dr"]):
        s = solve_section(polars, polars.section(shape), r, c, tw, blades, tip_radius,
                          hub_radius, wind, omega, rho)
        rows.append(s)
        if s is None:
            converged = False
            continue
        torque += blades * s["ft"] * r * dr
        thrust += blades * s["fn"] * dr
    power = torque * omega
    out = {"wind": float(wind), "rpm": float(rpm), "tsr": float(omega * tip_radius / wind),
           "torque": float(torque), "thrust": float(thrust), "power": float(power),
           "cp": float(power / (0.5 * rho * np.pi * tip_radius ** 2 * wind ** 3)),
           "converged": converged}
    if detail:
        out["sections"] = rows
    return out
