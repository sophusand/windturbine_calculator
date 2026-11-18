"""Shared blade/rotor setup used across the design/ scripts (Tasks 1-5)."""
import json
import os

import numpy as np

from design.headless_bem import (
    generate_chord_lengths_schmitz,
    generate_twists_schmitz,
    make_eof_stub,
)

DESIGN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DESIGN_DIR)

# ---- Fixed decisions from the brief -----------------------------------
B = 3                     # number of blades
R = 0.45                  # tip radius [m] = Rhub (0.05) + blade length (0.40) -- the
                          # user wants the actual BLADE (hub-to-tip) to be 40cm long,
                          # not the total radius
RHUB = 0.05               # hub radius [m] -- confirmed by user: 5 cm (100 mm diameter motor mount).
NUM_SECTIONS = 20

# Root/tip airfoil split along span (fraction of R). S823 (thick, ~22% t/c) at the
# root for structural depth, S822 (thin, ~16% t/c) at the tip for low drag -- this is
# the OPPOSITE pairing from the brief's parenthetical hint ("S822 root/mid, S823 tip"),
# reversed here on purpose: see flagged assumptions in the final summary.
ROOT_FOIL = "s823"
TIP_FOIL = "s822"
ROOT_FRAC = 0.35     # r/R below this -> pure root foil
TIP_FRAC = 0.55      # r/R above this -> pure tip foil
                     # in between -> "transition" (auto-blended by utils.get_transition_foils)

RHO = 1.225           # air density [kg/m^3], ISA sea level
KIN_VISCOSITY = 1.46e-5  # air kinematic viscosity [m^2/s] at ~15 C

AIRFOIL_DATA_PATH = os.path.join(DESIGN_DIR, "airfoil_data.json")


def radii(n_sections=NUM_SECTIONS):
    """Ring midpoints, not edges: placing a section exactly at Rhub or R makes the
    tip/hub Prandtl loss factor degenerate (F -> 0, since it depends on (R-r) or
    (r-Rhub) directly) and produces garbage angles of attack at the endpoints."""
    edges = np.linspace(RHUB, R, n_sections + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def dr_array(n_sections=NUM_SECTIONS):
    edges = np.linspace(RHUB, R, n_sections + 1)
    return np.diff(edges)


def foils_list(r=None):
    if r is None:
        r = radii()
    foils = []
    for ri in r:
        frac = ri / R
        if frac < ROOT_FRAC:
            foils.append(ROOT_FOIL)
        elif frac > TIP_FRAC:
            foils.append(TIP_FOIL)
        else:
            foils.append("transition")
    return foils


def load_airfoils():
    """Load airfoil_data.json and convert list fields back to numpy arrays
    where Calculator/utils expect arrays (gathered_curves)."""
    with open(AIRFOIL_DATA_PATH) as f:
        raw = json.load(f)
    airfoils = {}
    for name, a in raw.items():
        airfoils[name] = {
            "x": a["x"],
            "y": a["y"],
            "ncrit_selected": a["ncrit_selected"],
            "gathered_curves": np.array(a["gathered_curves"], dtype=float),
            "stall_angles": a["stall_angles"],
            "max_thickness": a["max_thickness"],
            "centroid_x": a["centroid_x"],
            "centroid_y": a["centroid_y"],
            "curves": a["curves"],
            "link": a.get("link", ""),
        }
    return airfoils


def cl_max_at(airfoils, foil_name, target_re):
    """Cl_max within the attached-flow envelope, at the Re slice closest to target_re."""
    curves = airfoils[foil_name]["curves"]
    re_list = [c["Re"] for c in curves]
    idx = min(range(len(re_list)), key=lambda i: abs(re_list[i] - target_re))
    curve = curves[idx]
    re_arr, amin_arr, amax_arr = airfoils[foil_name]["stall_angles"]
    aoa_min = amin_arr[idx]
    aoa_max = amax_arr[idx]
    alpha = np.array(curve["alpha"])
    cl = np.array(curve["cl"])
    mask = (alpha >= aoa_min) & (alpha <= aoa_max)
    return float(cl[mask].max()), re_list[idx]


def design_aoa_at(airfoils, foil_name, target_re):
    """Angle of attack at best Cl/Cd (glide ratio) within the attached-flow envelope."""
    curves = airfoils[foil_name]["curves"]
    re_list = [c["Re"] for c in curves]
    idx = min(range(len(re_list)), key=lambda i: abs(re_list[i] - target_re))
    curve = curves[idx]
    re_arr, amin_arr, amax_arr = airfoils[foil_name]["stall_angles"]
    aoa_min = amin_arr[idx]
    aoa_max = amax_arr[idx]
    alpha = np.array(curve["alpha"])
    cl = np.array(curve["cl"])
    cd = np.array(curve["cd"])
    mask = (alpha >= aoa_min) & (alpha <= aoa_max) & (cd > 1e-6)
    glide = cl[mask] / cd[mask]
    a_sub = alpha[mask]
    return float(a_sub[np.argmax(glide)])


def base_inp_args(airfoils, method=2):
    """Common Calculator/run_array kwargs shared by every task's runs."""
    foils = foils_list()
    return {
        "return_print": [],
        "return_results": [],
        "EOF": make_eof_stub(),
        "airfoils": airfoils,
        "foils": foils,
        "foils_in": foils,
        "r": radii(),
        "dr": dr_array(),
        "B": B,
        "R": R,
        "Rhub": RHUB,
        "rho": RHO,
        "kin_viscosity": KIN_VISCOSITY,
        "pitch": 0.0,
        "method": method,
        "turbine_type": 0,           # wind turbine
        "print_out": False,
        "print_all": False,
        "print_progress": False,
        "mach_number_correction": False,
        "tip_loss_mode": 1,
        "hub_loss_mode": 1,
        "cascade_correction": False,
        "max_iterations": 100,
        "convergence_limit": 1e-6,
        "relaxation_factor": 0.3,
        "rotational_augmentation_correction": False,
        "rotational_augmentation_correction_method": 1,
        "fix_reynolds": False,
        "reynolds": 0,
        "yaw_angle": 0,
        "skewed_wake_correction": False,
        "blade_design": 0,           # solid section; Task 5 switches to 1 (hollow) for the structural check
        "blade_thickness": 0.002,    # wall thickness [m] when blade_design == 1
        "mass_density": 1270.0,      # PETG density [kg/m^3]
        # The plain fixed-point BEM iteration diverges badly at the innermost,
        # highly-twisted root sections (verified: it silently returns alpha~50-90 deg
        # there while everywhere else looks fine). The scipy-minimization solver mode
        # handles those sections correctly; use it everywhere for robustness.
        "use_minimization_solver": True,
        "invert_alpha": False,
        "a_initial": 0.3,
        "aprime_initial": 0.01,
    }
