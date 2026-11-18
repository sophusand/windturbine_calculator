"""
Task 4 (export step): write the optimized chord/twist/foil table out as a QBlade
.bld file + .afl airfoil coordinate file, in the exact format your YBlade_v2
Fusion 360 script (github.com/sophusand/YBlade_v2) parses -- so the existing,
already-working importer builds the solid loft instead of a new script from scratch.

IMPORTANT geometry approximation: YBlade only ever lofts using ONE airfoil shape
(scaled by chord/twist per station) -- it does not morph between two different
airfoil profiles along the span. Since our design blends S823 (root) into S822
(tip), we export every section's POLAR_FILE field as the same string so YBlade's
"most common profile" auto-detection is moot, and you should explicitly select
s823.afl (the thicker, structurally conservative shape) in the import dialog's
airfoil-file prompt -- the tip will then print slightly thicker than its real S822
shape, which is a safe direction to be wrong in (extra material, not less).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design import common  # noqa: E402

BLD_TEMPLATE_HEADER = """----------------------------------------QBlade Blade Definition File------------------------------------------------
Generated with : Python-BEM headless design pipeline
Archive Format: 310039

----------------------------------------Object Name-----------------------------------------------------------------
{name:<52}OBJECTNAME         - the name of the blade object

----------------------------------------Parameters------------------------------------------------------------------
HAWT                                               ROTORTYPE          - the rotor type
false                                              INVERTEDFOILS      - invert the airfoils? (only VAWT) [bool]
{B}                                                   NUMBLADES          - number of blades

----------------------------------------Blade Data------------------------------------------------------------------
POS_[m]             CHORD_[m]           TWIST_[deg]         OFFSET_X_[m]        OFFSET_Y_[m]        P_AXIS [-]          POLAR_FILE
"""

POLAR_NAME = "Polars/NREL_S823.plr"  # same for every section -- see module docstring


def write_bld(path, r, chords, thetas, B=common.B, name="optimized_blade"):
    lines = [BLD_TEMPLATE_HEADER.format(name=name, B=B)]
    for pos, chord, twist in zip(r, chords, thetas):
        # P_AXIS 0.25 = quarter-chord pitch axis (standard aero reference; the actual
        # motor-mount axis location is a mechanical decision made in Task 4's Fusion
        # step, not an aerodynamic one)
        lines.append(
            f"{pos:<20.5f}{chord:<20.5f}{twist:<20.2f}{0.0:<20.5f}{0.0:<20.5f}{0.25:<20.5f}{POLAR_NAME}\n"
        )
    lines.append("\n")
    with open(path, "w") as f:
        f.writelines(lines)


def copy_afl(src_dat_path, dst_afl_path, display_name):
    with open(src_dat_path) as f:
        lines = f.readlines()
    lines[0] = display_name + "\n"
    with open(dst_afl_path, "w") as f:
        f.writelines(lines)


def export(r, chords, thetas, out_dir, name="optimized_blade"):
    os.makedirs(out_dir, exist_ok=True)
    bld_path = os.path.join(out_dir, f"{name}.bld")
    write_bld(bld_path, r, chords, thetas, name=name)

    foils_dir = os.path.join(common.REPO_ROOT, "foils")
    copy_afl(os.path.join(foils_dir, "s823.dat"), os.path.join(out_dir, "s823.afl"), "NREL S823")
    copy_afl(os.path.join(foils_dir, "s822.dat"), os.path.join(out_dir, "s822.afl"), "NREL S822")

    print(f"Wrote {bld_path}")
    print(f"Wrote {os.path.join(out_dir, 's823.afl')} and s822.afl")
    print("In the YBlade Fusion 360 dialog: select this .bld file, then select s823.afl "
          "as the airfoil profile (see module docstring for why).")


if __name__ == "__main__":
    import json
    import numpy as np

    sweep_path = os.path.join(common.DESIGN_DIR, "tsr_sweep_results.json")
    with open(sweep_path) as f:
        sweep = json.load(f)
    best_tsr = sorted(sweep.keys(), key=lambda k: float(k))[0]
    geom = sweep[best_tsr]
    export(np.array(geom["r"]), np.array(geom["chords"]), np.array(geom["thetas"]),
           os.path.join(common.DESIGN_DIR, "qblade_export"))
