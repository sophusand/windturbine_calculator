"""
Task 3: whole-blade optimization. Takes the best TSR's Schmitz geometry as a
starting point and refines chord/twist control points to maximize Cp, subject to:
  - stall percentage < 15% at the design wind speed
  - monotonic chord after the max-chord point (manufacturability)
  - root chord transitions smoothly into a cylindrical hub mount over the inner
    15-20% of span (handled by locking root control points + a smooth start, since
    the actual hub adapter itself is a non-aerodynamic CAD feature added in Task 4)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from design.headless_bem import optimization, make_eof_stub  # noqa: E402
from design import common  # noqa: E402


def _coarse_geometry(tsr, cl_max_root, cl_max_tip, alpha_d_root, alpha_d_tip, n_coarse):
    """SLSQP needs O(free_vars) fobj evaluations per gradient step, and each fobj
    call runs a full per-section Powell solve -- at the full 20-section mesh this
    made even a 5-iteration smoke test take 8+ minutes. Optimize on a coarser mesh
    (still capturing the root/transition/tip structure, regenerated from the same
    Schmitz formulas rather than sub-sampled) and re-verify the final result at
    full resolution afterwards."""
    from design.tsr_sweep import geometry_for_tsr
    r = common.radii(n_coarse)
    r, chords, thetas, foils = geometry_for_tsr(
        tsr, cl_max_root, cl_max_tip, alpha_d_root, alpha_d_tip, r=r)
    return r, chords, thetas, foils


def optimize_for_tsr(tsr, design_v, design_rpm, airfoils, max_stall_pct=15.0, num_iter=40,
                      n_coarse=10):
    cl_max_root, _ = common.cl_max_at(airfoils, common.ROOT_FOIL, 120000)
    cl_max_tip, _ = common.cl_max_at(airfoils, common.TIP_FOIL, 120000)
    alpha_d_root = common.design_aoa_at(airfoils, common.ROOT_FOIL, 120000)
    alpha_d_tip = common.design_aoa_at(airfoils, common.TIP_FOIL, 120000)
    r, chords0, thetas0, foils = _coarse_geometry(
        tsr, cl_max_root, cl_max_tip, alpha_d_root, alpha_d_tip, n_coarse)

    inp = common.base_inp_args(airfoils)
    inp["r"] = r
    inp["dr"] = common.dr_array(n_coarse)
    inp["c"] = chords0
    inp["theta"] = thetas0
    inp["foils"] = foils
    inp["foils_in"] = foils
    inp["v"] = design_v
    inp["rpm"] = design_rpm
    inp["target_speed"] = design_v
    inp["target_rpm"] = design_rpm
    inp["turbine_type"] = 0
    inp["EOF"] = make_eof_stub()

    inp["optimization_mode"] = 1  # whole-blade
    inp["whole_blade_objective"] = 2  # maximize Cp
    inp["whole_blade_solver"] = 0  # SLSQP
    inp["whole_blade_twist_cp"] = 5
    inp["whole_blade_chord_cp"] = 4
    inp["whole_blade_root_cp_lock"] = 1
    inp["whole_blade_tip_cp_lock"] = 1
    inp["whole_blade_target_thrust"] = 0.0
    inp["whole_blade_max_power"] = 0.0
    inp["whole_blade_max_stall_percentage"] = max_stall_pct
    inp["whole_blade_monotonic_chord"] = True
    inp["num_iter"] = num_iter
    inp["population"] = 10
    inp["mut_coeff"] = 0.8
    # NOTE: these bounds are ABSOLUTE values (degrees / meters), not offsets or
    # multipliers on the baseline profile -- add_profile_design_variables() clips
    # the baseline value straight into [lower, upper] for the initial guess and
    # bounds scipy's search the same way. (0.5, 1.5) here would mean "0.5 to 1.5
    # *meters* of chord" on a 0.4 m-radius blade -- verified this exact mistake
    # produces a physically absurd ballooned-chord result with Cp collapsing to
    # ~0.07, and burns huge compute time because the solver struggles to converge
    # BEM at those non-physical geometries.
    theta_min, theta_max = float(np.min(thetas0)) - 10.0, float(np.max(thetas0)) + 10.0
    c_min, c_max = max(1e-3, float(np.min(chords0)) * 0.4), float(np.max(chords0)) * 1.6
    inp["optimization_inputs"] = [("_theta", theta_min, theta_max), ("_c", c_min, c_max)]
    inp["optimization_outputs"] = []
    inp["optimization_targets"] = []
    inp["queue_pyqtgraph"] = [None]
    inp["return_results"] = []
    inp["return_print"] = []

    optimization.optimize(inp, inp["queue_pyqtgraph"])

    if not inp["return_results"]:
        return None
    best = inp["return_results"][-1]
    return best


def main():
    airfoils = common.load_airfoils()
    # placeholder design point -- build_report.py fills in the real best-TSR choice
    best_tsr, design_v, design_rpm = 3.5, 7.0, 585.0
    result = optimize_for_tsr(best_tsr, design_v, design_rpm, airfoils)
    if result is None:
        print("Optimization produced no result")
        return
    print("cp:", result["cp"], "stall%:", result["blade_stall_percentage"] * 100)
    print("optimized_geometry:", result.get("optimized_geometry"))


if __name__ == "__main__":
    main()
