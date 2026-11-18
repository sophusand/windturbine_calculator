"""
Task 1 prerequisite: generate 360-degree airfoil polar data for S822 and S823
using the bundled XFOIL binary + Montgomerie extrapolation, headlessly.

Re = 40,000 to 220,000 in 20,000 steps (10 slices)
alpha = -10 to +20 deg in 1 deg steps (31 points)
ncrit = 9.0 (typical free-transition default; not specified by the user -> flagged assumption)

Stall bounds per Re slice are auto-detected as the alpha of Cl_max (upper) and
Cl_min (lower) within the raw XFOIL sweep -- a practical proxy for the
attached-flow envelope (the GUI normally lets a human pick these visually).

Output: design/airfoil_data.json, keyed by airfoil name, in the same dict-of-dicts
schema Calculator expects (mirrors karlsen.bem's "airfoils" structure).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design.headless_bem import xfoil, Montgomerie, get_centroid_coordinates  # noqa: E402
import numpy as np  # noqa: E402


def load_coordinates(dat_path):
    """Selig-format .dat loader that tolerates the leading airfoil-name line
    (utils.import_dat chokes on it since 'NREL S822' also splits into 2 tokens)."""
    x, y = [], []
    with open(dat_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                x.append(float(parts[0]))
                y.append(float(parts[1]))
            except ValueError:
                continue
    return x, y

DESIGN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DESIGN_DIR)
FOILS_DIR = os.path.join(REPO_ROOT, "foils")

ALPHA_FROM, ALPHA_TO, ALPHA_NUM = -10.0, 20.0, 31
RE_FROM, RE_TO, RE_NUM = 40000.0, 220000.0, 10
NCRIT = 9.0

# Montgomerie default extrapolation shape parameters (same defaults as the class itself)
MONT_DEFAULTS = dict(A=-5, Am=8, B=5, Bm=5, m_CD90=2.0, slope=0.106)

AIRFOILS = {
    "s822": os.path.join(FOILS_DIR, "s822.dat"),
    "s823": os.path.join(FOILS_DIR, "s823.dat"),
}


def max_thickness_of(y):
    y = np.asarray(y, dtype=float)
    return float(abs(y.max()) + abs(y.min()))


def build_one(name, dat_path):
    t0 = time.time()
    print(f"=== {name}: reading coordinates from {dat_path} ===", flush=True)
    x, y = load_coordinates(dat_path)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    max_thickness = max_thickness_of(y)
    cx, cy = get_centroid_coordinates(x, y)

    print(f"=== {name}: running XFOIL sweep ({RE_NUM} Re x {ALPHA_NUM} alpha = "
          f"{int(RE_NUM * ALPHA_NUM)} calls) ===", flush=True)
    raw = xfoil.generate_polars_data(
        os.path.basename(dat_path), ALPHA_FROM, ALPHA_TO, ALPHA_NUM,
        RE_FROM, RE_TO, RE_NUM, NCRIT,
    )
    print(f"=== {name}: XFOIL sweep done in {time.time()-t0:.0f}s, "
          f"{raw.shape[0]} converged points (of {int(RE_NUM*ALPHA_NUM)} attempted) ===", flush=True)

    re_values = sorted(set(raw[:, 0].tolist()))
    curves = []
    gathered_rows = []
    stall_re, stall_min, stall_max = [], [], []

    for re in re_values:
        mask = raw[:, 0] == re
        sub = raw[mask]
        order = np.argsort(sub[:, 2])
        sub = sub[order]
        alpha_raw = sub[:, 2]
        cl_raw = sub[:, 3]
        cd_raw = sub[:, 4]

        if len(alpha_raw) < 4:
            print(f"  ! Re={re:.0f}: only {len(alpha_raw)} converged points, skipping slice")
            continue

        i_max = int(np.argmax(cl_raw))
        i_min = int(np.argmin(cl_raw))
        aoa_max_stall = float(alpha_raw[i_max])
        aoa_min_stall = float(alpha_raw[i_min])
        stall_re.append(float(re))
        stall_min.append(aoa_min_stall)
        stall_max.append(aoa_max_stall)

        M = Montgomerie(x=x, y=y, alpha=alpha_raw, Cl=cl_raw, Cd=cd_raw, Re=re, **MONT_DEFAULTS)
        m_alpha, m_cl, m_cd = M.calculate_extrapolation()

        curves.append({
            "Re": float(re),
            "ncrit": NCRIT,
            "alpha": np.asarray(m_alpha, dtype=float).tolist(),
            "cl": np.asarray(m_cl, dtype=float).tolist(),
            "cd": np.asarray(m_cd, dtype=float).tolist(),
            **MONT_DEFAULTS,
        })

        for a, cl, cd in zip(m_alpha, m_cl, m_cd):
            gathered_rows.append([float(re), NCRIT, float(a), float(cl), float(cd)])

    gathered_curves = np.array(gathered_rows, dtype=float)

    airfoil_dict = {
        "x": x.tolist(),
        "y": y.tolist(),
        "ncrit_selected": [NCRIT],
        "gathered_curves": gathered_curves.tolist(),
        "stall_angles": [stall_re, stall_min, stall_max],
        "max_thickness": max_thickness,
        "centroid_x": float(cx),
        "centroid_y": float(cy),
        "curves": curves,
        "link": f"bigfoil.com (NREL {name.upper()}, Selig-format coordinates)",
    }
    print(f"=== {name}: done in {time.time()-t0:.0f}s total, "
          f"max_thickness={max_thickness:.3f}, {len(re_values)} Re slices ===", flush=True)
    return airfoil_dict


def main():
    os.makedirs(FOILS_DIR, exist_ok=True)
    out = {}
    for name, path in AIRFOILS.items():
        out[name] = build_one(name, path)

    out_path = os.path.join(DESIGN_DIR, "airfoil_data.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"\nSaved airfoil data for {list(out.keys())} to {out_path}")


if __name__ == "__main__":
    main()
