"""
Export the blade for Fusion 360.

Writes the combined .json format that YBlade imports: the stations
(radius, chord, twist) and the outline of the section at each of them. The
section changes along the blade -- thick at the root, thin at the tip -- so
every station carries its own outline, all with the same number of points in
the same order. With the choices from the app ("build", see parts.py) YBlade v5
also makes the hub, splits the blade and puts the rotor together. That is the only export: everything else (STL, drawings) is
made from the solid in Fusion.
"""
import json
import os

from . import airfoil, parts
from .design import Design, stations, section_coordinates, thickness_ratio

EXPORT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")



def _safe(name):
    return (name or "vinge").replace("/", "_").replace("\\", "_")


def export_blade(design: Design, filename=None, n_stations=25, build=None):
    """`build` None writes the blade alone, as the classic page does."""
    extra = parts.for_file(design, build) if build is not None else {}
    st = stations(design, n_stations)
    rows, first = [], None
    for r, chord, twist, shape, p_axis in zip(st["r"], st["chord"], st["twist"], st["shape"], st["p_axis"]):
        pts = section_coordinates(design, shape, chord)
        if first is None:
            first = pts
        rows.append({
            "pos": float(r), "chord": float(chord), "twist": float(twist),
            "thickness": float(airfoil.thickness_ratio(pts)),
            "offset_x": 0.0, "offset_y": 0.0, "p_axis": float(p_axis),
            "points": [[round(float(x), 6), round(float(y), 6)] for x, y in pts],
        })

    name = _safe(filename)
    data = {
        "meta": {
            "name": name,
            "rotor_type": "HAWT",
            "num_blades": design.blades,
            "units": "Meter",
            "generated_by": "Wind Turbine Designer",
            "design": design.to_dict(),
            "note": ("Every station has its own section outline in 'points' "
                     "(trailing edge -> upper side -> nose -> lower side). "
                     f"Trailing edge thickness {design.te_thickness * 1000:.1f} mm."),
        },
        # YBlade v3 reads the outline of every station from "points"; older
        # importers need one shared outline, so the root section goes here too.
        "airfoil": {"name": f"{design.family} (rod)",
                    "coordinates": [[round(float(x), 6), round(float(y), 6)] for x, y in first]},
        "blade": rows,
        **extra,
    }

    os.makedirs(EXPORT_DIR, exist_ok=True)
    path = os.path.join(EXPORT_DIR, name if name.endswith(".json") else name + ".json")
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return path, len(rows), len(first)
