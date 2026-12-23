"""
The Python-BEM solver (calculation.py in ../Python-BEM), callable without
its Qt GUI. The app used this until November 2026; it is kept so the app's own
solver (core/bem.py) can be checked against an independent implementation --
see crosscheck.py.

Three workarounds live here, all needed to run the upstream solver headlessly --
see the comments on each.
"""
import math
import os
import sys
import types

import numpy as np

# github.com/mihasm/Python-BEM, downloaded next to this project's folder
REPO_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Python-BEM")

# 1. bem.py imports PyQt5 and the whole UI package, and xfoil.py imports
#    `data_path` from it. That circular import only resolves when bem.py runs as
#    __main__. Register a stub so the solver's import chain never pulls in Qt.
if "bem" not in sys.modules:
    _stub = types.ModuleType("bem")
    _stub.data_path = REPO_ROOT
    _stub.ICON_PATH = os.path.join(REPO_ROOT, "icon_bem.ico")
    sys.modules["bem"] = _stub

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from calculation import Calculator  # noqa: E402

# 2. calculation.py sets numpy.seterr(all="raise") at import, which turns a
#    transient divide-by-zero inside the tip-loss correction (phi == 0 during
#    the solver's own trial steps) into a hard crash. It accounted for ~80% of
#    failed operating points with no physical cause. Restore numpy's default.
np.seterr(all="warn")


def _base_args(design, airfoils, r, chord, twist, foils, dr):
    return {
        "return_print": [], "return_results": [],
        "EOF": types.SimpleNamespace(value=False),
        "airfoils": airfoils,
        "foils": foils, "foils_in": foils,
        "r": r, "c": chord, "theta": twist, "dr": dr,
        "B": design.blades,
        "R": design.tip_radius,
        "Rhub": design.hub_radius,
        "rho": design.rho,
        "kin_viscosity": 1.46e-5,
        "pitch": 0.0,
        "method": 2,                 # Buhl / AeroDyn induction model
        "turbine_type": 0,           # wind turbine (not propeller)
        "print_out": False, "print_all": False, "print_progress": False,
        "mach_number_correction": False,
        "tip_loss_mode": 1, "hub_loss_mode": 1,
        "cascade_correction": False,
        "max_iterations": 100, "convergence_limit": 1e-6,
        "relaxation_factor": 0.3,
        "rotational_augmentation_correction": False,
        "rotational_augmentation_correction_method": 1,
        "fix_reynolds": False, "reynolds": 0,
        "yaw_angle": 0, "skewed_wake_correction": False,
        "blade_design": 0,           # solid section; structural.py switches to hollow
        "blade_thickness": 0.002,
        "mass_density": 1270.0,      # PETG
        # 3. The plain fixed-point iteration diverges at the heavily twisted root
        #    sections (returns alpha of 50-90 deg while the rest looks fine). The
        #    scipy-minimisation mode handles them correctly.
        "use_minimization_solver": True,
        "invert_alpha": False,
        "a_initial": 0.3, "aprime_initial": 0.01,
    }


def run_point(design, r, chord, twist, foils, dr, airfoils, wind_speed, rpm,
              hollow_shell=False, shell_thickness=0.002):
    """One BEM operating point. Returns the solver's result dict, or None if it
    did not converge."""
    args = _base_args(design, airfoils, r, chord, twist, foils, dr)
    args["v"] = float(wind_speed)
    args["rpm"] = float(rpm)
    if hollow_shell:
        args["blade_design"] = 1
        args["blade_thickness"] = shell_thickness
    try:
        return Calculator(args).run_array(**args)
    except Exception:
        return None


def rpm_for(design, wind_speed, tsr):
    """Rotor rpm that puts the blade at a given tip speed ratio."""
    omega = tsr * wind_speed / design.tip_radius
    return omega * 60.0 / (2 * math.pi)


def tsr_for(design, wind_speed, rpm):
    omega = rpm * 2 * math.pi / 60.0
    return omega * design.tip_radius / wind_speed


def summarise(result, wind_speed, rpm, design):
    """Pull the handful of numbers the UI actually shows out of the solver's
    (very large) result dict."""
    if result is None:
        return {"wind_speed": wind_speed, "rpm": rpm, "converged": False}
    return {
        "wind_speed": float(wind_speed),
        "rpm": float(rpm),
        "converged": True,
        "tsr": tsr_for(design, wind_speed, rpm),
        "cp": float(result["cp"]),
        "ct": float(result["ct"]),
        "power": float(result["power"]),
        "torque": float(result["Q"]),
        "thrust": float(result["thrust"]),
        "stall_pct": float(result["blade_stall_percentage"]) * 100.0,
    }
