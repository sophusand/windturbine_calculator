#!/usr/bin/env python3
"""
Pack the hub, as Fusion 360 built it, for the 3D view:

    ../venv/bin/python3 tools/hub_mesh.py <folder with .stl files>

Only needed when the hub itself is changed. The folder holds back2..back5,
front2..front5, dome and foot: the bodies YBlade v5 makes with an 8.4 mm shaft
hole, saved from Fusion as binary STL in mm (Hub(...) and build_foot in YBlade.py).
Writes web/hub.json: every part as a vertex list (steps of 1/500 mm, int16) and
triangles (uint16), base64, in YBlade's frame.
"""
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.parts import HUB  # noqa: E402

NAMES = [f"{half}{n}" for n in (2, 3, 4, 5) for half in ("back", "front")] + ["dome", "foot"]
STEPS = 500
SHAFT = 8.4


def read_stl(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * n:
        raise ValueError(f"{path} is not a binary STL file")
    row = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(raw[84:], row)["v"].astype(float)


def pack(triangles):
    grid = np.round(triangles.reshape(-1, 3) * STEPS).astype(int)
    v, index = np.unique(grid, axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    a, b, c = index.T
    index = index[(a != b) & (b != c) & (a != c)]
    assert np.abs(v).max() < 2 ** 15 and len(v) < 2 ** 16
    code = lambda x, kind: base64.b64encode(x.astype(kind).tobytes()).decode("ascii")
    return {"v": code(v, "<i2"), "i": code(index, "<u2")}


def main(folder):
    out = {"steps": STEPS, "shaft": SHAFT, "hub": HUB,
           "parts": {n: pack(read_stl(os.path.join(folder, n + ".stl"))) for n in NAMES}}
    path = os.path.join(ROOT, "web", "hub.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"{path}: {os.path.getsize(path) / 1000:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
