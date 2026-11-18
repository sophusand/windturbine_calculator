"""
Task 5: structural sanity check. Runs the BEM solver in hollow-shell mode
(blade_design=1) at the maximum expected operating rpm, pulls the built-in
statical_analysis output (Ms_n/Ms_t bending moments, stress_von_mises), and
does a rough go/no-go against PETG's mechanical properties.

This is a rough screen, not a full FEA: root-chord bending only, no fatigue,
no layer-adhesion (print orientation) weakness, no dynamic/gust loading.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from design.headless_bem import Calculator  # noqa: E402
from design import common  # noqa: E402

# PETG mechanical properties (typical FDM-printed values -- print orientation and
# layer adhesion make real strength anisotropic and often 30-50% below datasheet
# values measured on injection-molded coupons; flagged as an assumption to validate).
PETG_YIELD_MPA = 50.0          # conservative FDM-printed ultimate/yield estimate
PETG_SAFETY_FACTOR_TARGET = 2.0  # for a spinning part in front of students

SHELL_THICKNESS_M = 0.002  # 2 mm wall, typical 3-4 perimeter FDM shell


def run_structural(r, chords, thetas, foils, v, rpm, airfoils):
    inp = common.base_inp_args(airfoils)
    inp["r"] = r
    inp["c"] = chords
    inp["theta"] = thetas
    inp["foils"] = foils
    inp["foils_in"] = foils
    inp["v"] = v
    inp["rpm"] = rpm
    inp["blade_design"] = 1  # hollow shell
    inp["blade_thickness"] = SHELL_THICKNESS_M
    C = Calculator(inp)
    return C.run_array(**inp)


def evaluate(res):
    if res is None:
        return {"ok": False, "reason": "BEM did not converge at this operating point"}
    von_mises = np.asarray(res["stress_von_mises"], dtype=float)  # already MPa per README
    root_stress = float(von_mises[0])
    max_stress = float(np.nanmax(von_mises))
    max_idx = int(np.nanargmax(von_mises))
    safety_factor = PETG_YIELD_MPA / max_stress if max_stress > 0 else float("inf")
    return {
        "ok": safety_factor >= PETG_SAFETY_FACTOR_TARGET,
        "root_stress_mpa": root_stress,
        "max_stress_mpa": max_stress,
        "max_stress_section_index": max_idx,
        "max_stress_radius_m": float(np.asarray(res["r"])[max_idx]),
        "safety_factor": safety_factor,
        "Ms_n_root_Nm": float(np.asarray(res["Ms_n"])[0]),
        "Ms_t_root_Nm": float(np.asarray(res["Ms_t"])[0]),
    }


def main():
    import json
    airfoils = common.load_airfoils()
    sweep_path = os.path.join(common.DESIGN_DIR, "tsr_sweep_results.json")
    with open(sweep_path) as f:
        sweep = json.load(f)

    # Chosen design TSR=3.5: best Cp/stall trade-off within the brief's
    # "small, simple, safe over max Cp" priority (see deliverable summary).
    best_tsr = "3.5"
    geom = sweep[best_tsr]
    r = np.array(geom["r"])
    chords = np.array(geom["chords"])
    thetas = np.array(geom["thetas"])
    foils = geom["foils"]

    # worst case: highest converged rpm across the whole sweep (max expected rpm)
    max_rpm_row = max((row for row in geom["rows"] if row["converged"]), key=lambda r_: r_["rpm"])
    v, rpm = max_rpm_row["v"], max_rpm_row["rpm"]
    print(f"Structural check at v={v} m/s, rpm={rpm:.0f} (max converged operating point "
          f"for TSR={best_tsr})")

    res = run_structural(r, chords, thetas, foils, v, rpm, airfoils)
    out = evaluate(res)
    print(out)


if __name__ == "__main__":
    main()
