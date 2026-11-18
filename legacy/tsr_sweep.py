"""
Task 1: TSR sweep. For each candidate design TSR, generate a Schmitz chord/twist
distribution using the airfoil's actual Cl_max (not an assumed 1.0), run it through
the BEM solver across v = 3-12 m/s, and report Cp(TSR), stall %, and the torque-rpm
curve, to pick the best design TSR.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from design.headless_bem import (  # noqa: E402
    Calculator, generate_chord_lengths_schmitz, generate_twists_schmitz, get_transition_foils,
)
from design import common  # noqa: E402

CANDIDATE_TSRS = [2.5, 3.0, 3.5, 4.0]
WIND_SPEEDS = np.arange(3.0, 12.1, 1.0)
REPRESENTATIVE_RE = 120000.0  # for picking Cl_max / design AoA (mid-sweep Re)


def geometry_for_tsr(tsr, cl_max_root, cl_max_tip, alpha_d_root, alpha_d_tip, r=None):
    if r is None:
        r = common.radii()
    foils = common.foils_list(r)
    # NOTE: utils.get_transition_foils()'s coefficient is applied backwards from what
    # you'd expect (weight on the *root*-side foil actually grows as you approach the
    # tip-side boundary of the transition band, and vice versa -- verified by hand;
    # this looks like a genuine quirk in the upstream Python-BEM transition-blend
    # convention, not something specific to this script). That quirk still governs how
    # the solver blends the Cl/Cd *polars* of the 4 "transition"-labeled sections
    # internally (out of scope to patch a third-party module for this project) but we
    # don't inherit it here: chord/twist geometry uses a plain monotonic span-fraction
    # blend instead, so the generated blade shape itself stays smooth.
    cl_max_map = {common.ROOT_FOIL: cl_max_root, common.TIP_FOIL: cl_max_tip}
    alpha_d_map = {common.ROOT_FOIL: alpha_d_root, common.TIP_FOIL: alpha_d_tip}

    frac = np.clip((r / common.R - common.ROOT_FRAC) / (common.TIP_FRAC - common.ROOT_FRAC), 0.0, 1.0)
    cl_max_arr = cl_max_map[common.ROOT_FOIL] * (1 - frac) + cl_max_map[common.TIP_FOIL] * frac
    alpha_d_arr = alpha_d_map[common.ROOT_FOIL] * (1 - frac) + alpha_d_map[common.TIP_FOIL] * frac
    # utils' generator functions take a single scalar Cl_max/alpha_d; call per-section
    # by exploiting that they're just closed-form formulas evaluated elementwise.
    chords = np.array([
        generate_chord_lengths_schmitz(np.array([r[i]]), common.R, cl_max_arr[i], common.B, tsr)[0]
        for i in range(len(r))
    ])
    thetas = np.array([
        generate_twists_schmitz(np.array([r[i]]), common.R, tsr, alpha_d_arr[i])[0]
        for i in range(len(r))
    ])
    return r, chords, thetas, foils


def run_one(airfoils, tsr, r, chords, thetas, foils, v):
    omega = tsr * v / common.R
    rpm = omega * 60.0 / (2 * np.pi)
    inp = common.base_inp_args(airfoils)
    inp["c"] = chords
    inp["theta"] = thetas
    inp["r"] = r
    inp["foils"] = foils
    inp["foils_in"] = foils
    inp["v"] = v
    inp["rpm"] = rpm
    C = Calculator(inp)
    res = C.run_array(**inp)
    return res, rpm


def main():
    airfoils = common.load_airfoils()
    cl_max_root, re_root = common.cl_max_at(airfoils, common.ROOT_FOIL, REPRESENTATIVE_RE)
    cl_max_tip, re_tip = common.cl_max_at(airfoils, common.TIP_FOIL, REPRESENTATIVE_RE)
    alpha_d_root = common.design_aoa_at(airfoils, common.ROOT_FOIL, REPRESENTATIVE_RE)
    alpha_d_tip = common.design_aoa_at(airfoils, common.TIP_FOIL, REPRESENTATIVE_RE)
    print(f"Root foil {common.ROOT_FOIL}: Cl_max={cl_max_root:.3f} @ Re~{re_root:.0f}, "
          f"design AoA={alpha_d_root:.1f} deg")
    print(f"Tip  foil {common.TIP_FOIL}: Cl_max={cl_max_tip:.3f} @ Re~{re_tip:.0f}, "
          f"design AoA={alpha_d_tip:.1f} deg")

    summary = {}
    for tsr in CANDIDATE_TSRS:
        r, chords, thetas, foils = geometry_for_tsr(
            tsr, cl_max_root, cl_max_tip, alpha_d_root, alpha_d_tip)
        rows = []
        for v in WIND_SPEEDS:
            try:
                res, rpm = run_one(airfoils, tsr, r, chords, thetas, foils, v)
            except Exception as e:
                omega = tsr * v / common.R
                rpm = omega * 60.0 / (2 * np.pi)
                rows.append({"v": float(v), "rpm": float(rpm), "converged": False, "error": str(e)})
                continue
            if res is None:
                rows.append({"v": float(v), "rpm": float(rpm), "converged": False})
                continue
            rows.append({
                "v": float(v),
                "rpm": float(rpm),
                "converged": True,
                "cp": float(res["cp"]),
                "ct": float(res["ct"]),
                "power": float(res["power"]),
                "Q": float(res["Q"]),
                "thrust": float(res["thrust"]),
                "stall_pct": float(res["blade_stall_percentage"]) * 100.0,
            })
        summary[tsr] = {
            "chords": chords.tolist(),
            "thetas": thetas.tolist(),
            "r": r.tolist(),
            "foils": foils,
            "rows": rows,
        }
        converged_rows = [row for row in rows if row["converged"]]
        if converged_rows:
            best_cp_row = max(converged_rows, key=lambda row: row["cp"])
            max_stall = max(row["stall_pct"] for row in converged_rows)
            print(f"\nTSR={tsr}: best Cp={best_cp_row['cp']:.3f} at v={best_cp_row['v']:.0f} m/s "
                  f"(rpm={best_cp_row['rpm']:.0f}), max stall% over sweep={max_stall:.1f}%")
            for row in converged_rows:
                print(f"  v={row['v']:4.1f} m/s  rpm={row['rpm']:6.1f}  Cp={row['cp']:.3f}  "
                      f"Ct={row['ct']:.3f}  P={row['power']:6.2f} W  Q={row['Q']:.4f} Nm  "
                      f"stall={row['stall_pct']:5.1f}%")
        else:
            print(f"\nTSR={tsr}: NO CONVERGED POINTS")

    out_path = os.path.join(common.DESIGN_DIR, "tsr_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f)
    print(f"\nSaved full sweep results to {out_path}")


if __name__ == "__main__":
    main()
