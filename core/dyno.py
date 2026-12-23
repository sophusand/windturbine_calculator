"""
Generator constants fitted to the dynamometer runs.

Each run is a folder with a steps.csv: one row per steady speed at a set load
current, written by the dyno program in "Fysik Klubben/dyno motor tester".
Only rows the program marked valid are used. The folder is only ever read.

The voltage model is the one in core/generator.py, with the rectifier drop
split in two:

    V = ke*n - vd0 - vd1*[I > 0] - (r0 + r1*n)*I        n in thousands of rpm

vd0 is what the open-circuit voltage is short of ke*n, and vd1 is the extra
drop once current flows. The app only runs the generator into a load, so its
Generator gets v_drop = vd0 + vd1. Fitting one drop to both kinds of rows
would pull v_drop towards the open-circuit offset and make r0 take up the
difference.

Friction is fitted too, but not used unless asked for: the load cell's zero
moved by tens of mNm between levels (and once in the middle of one), which is
as big as the friction itself.
"""
import csv
import json
import os

import numpy as np
from scipy.optimize import nnls

DEFAULT_RUNS_DIR = os.path.expanduser("~/Desktop/Fysik Klubben/dyno motor tester/runs")
LOADED = 0.01       # A; below this the electronic load counts as off


def _float(row, key):
    try:
        return float(row.get(key) or "nan")
    except ValueError:
        return float("nan")


def read_run(folder, name):
    """Valid rows of one run as arrays: rpm, torque [Nm], voltage [V],
    current [A], target current [A]."""
    if not name or os.path.basename(name) != name or name in (".", ".."):
        raise ValueError(f"invalid name of a run: {name!r}")
    path = os.path.join(folder, name, "steps.csv")
    if not os.path.isfile(path):
        raise ValueError(f"{name} has no steps.csv")
    keys = ("rpm", "torque_Nm", "dl24_voltage_V", "dl24_current_A", "target_A")
    cols = {k: [] for k in keys}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("valid") or "").strip() != "True":
                continue
            vals = {k: _float(row, k) for k in keys}
            # a row without speed, voltage or current is no use to the fit
            if not all(np.isfinite(vals[k]) for k in ("rpm", "dl24_voltage_V", "dl24_current_A")):
                continue
            for k in keys:
                cols[k].append(vals[k])
    return {"rpm": np.array(cols["rpm"]), "torque": np.array(cols["torque_Nm"]),
            "voltage": np.array(cols["dl24_voltage_V"]), "current": np.array(cols["dl24_current_A"]),
            "target": np.array(cols["target_A"])}


def list_runs(folder=DEFAULT_RUNS_DIR):
    """Every run folder with a steps.csv, newest first, with enough about each
    to choose between them."""
    if not os.path.isdir(folder):
        raise ValueError(f"the folder does not exist: {folder}")
    runs = []
    for name in sorted(os.listdir(folder), reverse=True):
        if not os.path.isfile(os.path.join(folder, name, "steps.csv")):
            continue
        info = {}
        try:
            with open(os.path.join(folder, name, "run_info.json"), encoding="utf-8") as f:
                info = json.load(f)
        except (OSError, ValueError):
            pass
        if not isinstance(info, dict):
            info = {}       # valid JSON, but not what the dyno program writes
        try:
            d = read_run(folder, name)
        except (OSError, ValueError, csv.Error):
            continue
        loaded = d["current"] > LOADED
        runs.append({
            "name": name,
            "started": info.get("started"),
            "status": info.get("status"),
            # older runs from the dyno program's test mode say so in the name only
            "simulated": bool(info.get("simulated", "SIMULATED" in name)),
            "points": int(len(d["rpm"])),
            "loaded_points": int(loaded.sum()),
            "levels": sorted({round(float(t), 2) for t in d["target"] if np.isfinite(t)}),
            "max_current": float(d["current"].max()) if len(d["rpm"]) else 0.0,
            "max_rpm": float(d["rpm"].max()) if len(d["rpm"]) else 0.0,
        })
    return runs


LEVEL_GAP = 0.05   # A: currents closer than this belong to the same load level


def current_levels(amps, target):
    """The distinct load levels among loaded rows. The level the dyno was set
    to (target_A) where the run has it; otherwise the measured currents grouped
    with a tolerance, since the DL24P reading wanders by a few mA and rounding
    would split a level that sits on a rounding boundary (0.25 A) in two."""
    target = np.asarray(target, float)
    amps = np.asarray(amps, float)
    use = np.where(np.isfinite(target) & (target > LOADED), target, amps)
    levels = []
    for a in np.sort(use):
        if not levels or a - levels[-1][-1] > LEVEL_GAP:
            levels.append([a])
        else:
            levels[-1].append(a)
    return [round(float(np.mean(g)), 2) for g in levels]


def fit(names, folder=DEFAULT_RUNS_DIR):
    """Least-squares fit of the generator to the valid rows of the runs named.

    Returns the constants for Generator (with the friction kept apart, since
    it is not reliable enough to use by default) and how well they fit."""
    if isinstance(names, str):
        names = [names]
    names = list(dict.fromkeys(names or []))
    if not names:
        raise ValueError("choose at least one run")
    runs = [read_run(folder, n) for n in names]
    rpm, torque, volts, amps, target = (np.concatenate([r[k] for r in runs])
                                        for k in ("rpm", "torque", "voltage", "current", "target"))
    if not len(rpm):
        raise ValueError("the chosen runs have no valid measurements")
    n = rpm / 1000.0
    on = amps > LOADED
    levels = current_levels(amps[on], target[on])
    if not (~on).any():
        raise ValueError("measurements without a load (0 A) are needed to find the open-circuit voltage")
    if len(levels) < 2:
        raise ValueError("measurements at two or more different currents above 0 A are needed "
                         "(e.g. 0.5 and 1 A) to tell the internal resistance from the voltage drop")

    A = np.column_stack([n, -np.ones_like(n), -on.astype(float), -amps, -n * amps])
    # scaled columns, so the rank test does not depend on units
    if np.linalg.matrix_rank(A / np.abs(A).max(axis=0)) < A.shape[1]:
        raise ValueError("the measurements are too alike to determine all five constants")
    (ke, vd0, vd1, r0, r1), *_ = np.linalg.lstsq(A, volts, rcond=None)
    err = A @ np.array([ke, vd0, vd1, r0, r1]) - volts
    # A fit can match the points and still be no generator: with too little
    # spread in the currents, the resistance and the voltage drop trade off.
    n_top = float(n.max())
    if ke <= 0 or r0 < 0 or r0 + r1 * n_top < 0 or vd0 + vd1 < 0:
        raise ValueError(
            f"the fit gives a generator that cannot exist (ke {ke:.2f} V per 1000 rpm, "
            f"internal resistance {r0:.2f} Ω + {r1:.2f} Ω per 1000 rpm, voltage drop {vd0 + vd1:.2f} V). "
            f"Measure at more different currents, e.g. 0.5, 1, 1.5 and 2 A")

    # Friction from the no-load rows, kept from going negative: the zero
    # drift easily makes a plain fit slope downwards, which no bearing does.
    free = ~on & np.isfinite(torque)
    friction = None
    if free.sum() >= 2:
        nf, qf = n[free], torque[free]
        (f0, f1), _ = nnls(np.column_stack([np.ones_like(nf), nf]), qf)
        friction = {"friction0": float(f0), "friction1": float(f1),
                    "scatter": float(np.std(qf - (f0 + f1 * nf))),
                    "points": int(free.sum()),
                    "min": float(qf.min()), "max": float(qf.max())}

    return {
        "generator": {"ke": float(ke), "v_drop": float(vd0 + vd1), "r0": float(r0), "r1": float(r1),
                      "max_current": float(amps.max()), "tested_rpm": float(rpm.max())},
        "open_circuit_drop": float(vd0),
        "friction": friction,
        "runs": names,
        "points": int(len(rpm)),
        "loaded_points": int(on.sum()),
        "levels": [0.0] + levels,
        "rpm_range": [float(rpm.min()), float(rpm.max())],
        "rms_error": float(np.sqrt(np.mean(err ** 2))),
        "max_error": float(np.abs(err).max()),
    }
