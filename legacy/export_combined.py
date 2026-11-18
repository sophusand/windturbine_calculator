"""
Task 4 (export step, combined-file variant): write the optimized chord/twist/foil
table AND the airfoil coordinates into ONE JSON file, instead of QBlade's separate
.bld + .afl pair -- so the Fusion 360 importer only needs a single file selection.

Paired with a small patch to YBlade.py (see design/yblade_combined_patch_notes.md)
that recognizes a .json blade-file selection and reads airfoil + blade + metadata
from it directly, instead of requiring a second "Airfoil file" browse.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from design import common  # noqa: E402


def read_afl_coordinates(dat_path):
    coords = []
    with open(dat_path) as f:
        for line in f.readlines()[1:]:
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except ValueError:
                continue
    return coords


def export(r, chords, thetas, out_path, name="optimized_blade", airfoil_name="s823",
           airfoil_display_name="NREL S823", B=common.B, hub_cylinder=None):
    """
    hub_cylinder: optional dict {"diameter": m, "length": m, "start_pos": m} --
    a plain round mounting stub, built as a SEPARATE solid (simple extruded
    circle) and unioned onto the aerodynamic loft rather than blended into the
    same loft chain. Mixing a circle profile into a loft with twisted airfoil
    profiles is exactly the kind of thing that caused repeated Fusion kernel
    failures earlier -- two simple, independently-proven operations fused
    together is far more robust than one complex blended one.
    """
    foils_dir = os.path.join(common.REPO_ROOT, "foils")
    coords = read_afl_coordinates(os.path.join(foils_dir, f"{airfoil_name}.dat"))

    data = {
        "meta": {
            "name": name,
            "rotor_type": "HAWT",
            "num_blades": B,
            "units": "Meter",
            "generated_by": "Python-BEM headless design pipeline",
            "note": ("Single airfoil shape used for the whole loft (see design "
                     "notes) -- the real design blends S823 root into S822 tip; "
                     "this combined file always carries the thicker S823 shape, "
                     "same conservative choice as the two-file .bld/.afl export."),
        },
        "airfoil": {
            "name": airfoil_display_name,
            "coordinates": coords,
        },
        "blade": [
            {
                "pos": float(pos),
                "chord": float(chord),
                "twist": float(twist),
                "offset_x": 0.0,
                "offset_y": 0.0,
                "p_axis": 0.25,
            }
            for pos, chord, twist in zip(r, chords, thetas)
        ],
    }
    if hub_cylinder is not None:
        data["hub_cylinder"] = {
            "diameter": float(hub_cylinder["diameter"]),
            "length": float(hub_cylinder["length"]),
            "start_pos": float(hub_cylinder["start_pos"]),
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Wrote combined blade+airfoil file: {out_path}")
    print(f"  {len(data['blade'])} blade sections, {len(coords)} airfoil coordinate points")


if __name__ == "__main__":
    import numpy as np

    with open(os.path.join(common.DESIGN_DIR, "final_design.json")) as f:
        fd = json.load(f)
    export(
        np.array(fd["r"]), np.array(fd["chords"]), np.array(fd["thetas"]),
        os.path.join(common.DESIGN_DIR, "qblade_export", "final_design_combined.json"),
        name="final_design_combined",
    )
