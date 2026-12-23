"""
Aerofoil section shapes.

A blade uses one *family* of sections, and a single number -- the shape
parameter -- says which member of the family sits at a given radius:

  naca44   NACA 44xx. The shape parameter is the thickness ratio (0.10 = 4410).
  s82x     NREL S823 at the root blended into S822 at the tip. The shape
           parameter is the blend (0 = S823, 1 = S822).
  sg6043   Selig-Giguere SG6043, made for small wind turbines (10 % thick,
           5.5 % camber). The shape parameter is the thickness ratio.
  e387     Eppler E387, the most measured low-Reynolds section (9 % thick,
           3.8 % camber). The shape parameter is the thickness ratio.

For sg6043 and e387 only the thickness distribution is scaled; the camber
line stays that of the original section, which is what sets its lift.

Every section comes back with the same number of points in the same order
(trailing edge, over the top to the leading edge, back along the bottom), which
is what the Fusion 360 loft needs to connect one station to the next.
"""
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

FAMILIES = {
    "naca44": {
        "label": "NACA 44xx (recommended for small blades)",
        "shape_is_thickness": True,
        "shape_root": 0.18, "shape_tip": 0.10,
        "shape_min": 0.09, "shape_max": 0.20,
    },
    "s82x": {
        "label": "NREL S823 → S822",
        "shape_is_thickness": False,
        "shape_root": 0.0, "shape_tip": 1.0,
        "shape_min": 0.0, "shape_max": 1.0,
    },
    "sg6043": {
        "label": "SG6043 (for small wind turbines, strongly cambered)",
        "shape_is_thickness": True,
        "shape_root": 0.16, "shape_tip": 0.10,
        "shape_min": 0.08, "shape_max": 0.20,
    },
    "e387": {
        "label": "Eppler E387 (low Reynolds number)",
        "shape_is_thickness": True,
        "shape_root": 0.16, "shape_tip": 0.09,
        "shape_min": 0.08, "shape_max": 0.20,
    },
}

POINTS_PER_SURFACE = 40


def _cosine(n):
    """Chordwise stations from leading to trailing edge, bunched at both ends
    where the surface curves most."""
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))


def _thicken_trailing_edge(x, half_thickness, te):
    """A printed trailing edge needs real thickness. Add it to the aft part of
    the section only (x**3), so the nose and the maximum thickness stay put."""
    at_te = half_thickness[-1]
    if te and te / 2.0 > at_te:
        return half_thickness + (te / 2.0 - at_te) * x ** 3
    return half_thickness


def naca44(thickness, te=0.0, n=POINTS_PER_SURFACE, camber=0.04, camber_pos=0.4):
    x = _cosine(n)
    yt = 5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                            + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    yt = _thicken_trailing_edge(x, yt, te)
    m, p = camber, camber_pos
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2),
                  m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
    slope = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(slope)
    upper = np.column_stack([x - yt * np.sin(th), yc + yt * np.cos(th)])
    lower = np.column_stack([x + yt * np.sin(th), yc - yt * np.cos(th)])
    return np.vstack([upper[::-1], lower[1:]])


_s82x_cache = {}


def _s82x_surfaces(name, n):
    """One of the two measured NREL sections, resampled onto the shared
    chordwise stations as (upper y, lower y)."""
    key = (name, n)
    if key not in _s82x_cache:
        with open(os.path.join(DATA_DIR, "sections_s82x.json")) as f:
            pts = np.array(json.load(f)["airfoils"][name], dtype=float)
        i_le = int(np.argmin(pts[:, 0]))
        upper = pts[:i_le + 1][::-1]            # leading edge -> trailing edge
        lower = pts[i_le:]
        x = _cosine(n)
        # Interpolate against sqrt(x): near the nose y grows like sqrt(x), so
        # the curve is close to straight in that variable and the nose radius
        # survives the resampling.
        yu = PchipInterpolator(np.sqrt(upper[:, 0]), upper[:, 1])(np.sqrt(x))
        yl = PchipInterpolator(np.sqrt(lower[:, 0]), lower[:, 1])(np.sqrt(x))
        _s82x_cache[key] = (x, yu, yl)
    return _s82x_cache[key]


def s82x(mix, te=0.0, n=POINTS_PER_SURFACE):
    x, yu0, yl0 = _s82x_surfaces("s823", n)
    _, yu1, yl1 = _s82x_surfaces("s822", n)
    mix = float(np.clip(mix, 0.0, 1.0))
    yu = (1 - mix) * yu0 + mix * yu1
    yl = (1 - mix) * yl0 + mix * yl1
    mid = 0.5 * (yu + yl)
    half = _thicken_trailing_edge(x, 0.5 * (yu - yl), te)
    upper = np.column_stack([x, mid + half])
    lower = np.column_stack([x, mid - half])
    return np.vstack([upper[::-1], lower[1:]])


_lowre_cache = {}


def _camber_thickness(name, n):
    """Split one of the measured sections in sections_lowre.json into camber
    line and half thickness on the shared chordwise stations, plus its own
    thickness ratio.

    The published points do not always include the nose itself (E387 has none
    within 0.4 mm of it on a 1 m chord), so the outline is splined by arc length
    and the nose is taken as the point farthest from the trailing edge, as
    XFOIL does. The section is then moved and turned so the nose is at (0, 0)
    and the trailing edge at (1, 0).
    """
    key = (name, n)
    if key not in _lowre_cache:
        with open(os.path.join(DATA_DIR, "sections_lowre.json")) as f:
            pts = np.array(json.load(f)["airfoils"][name], dtype=float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        sx, sy = CubicSpline(s, pts[:, 0]), CubicSpline(s, pts[:, 1])
        te = 0.5 * (pts[0] + pts[-1])
        i = int(np.argmin(pts[:, 0]))
        near = np.linspace(s[max(i - 2, 0)], s[min(i + 2, len(s) - 1)], 4001)
        s_le = near[int(np.argmax((sx(near) - te[0]) ** 2 + (sy(near) - te[1]) ** 2))]
        le = np.array([sx(s_le), sy(s_le)])
        d = te - le
        rot = np.array([[d[0], d[1]], [-d[1], d[0]]]) / np.dot(d, d)  # turn and scale to unit chord

        def surface(s0, s1):
            # dense near the nose, where y changes fastest with x
            ss = s0 + (s1 - s0) * (1.0 - np.cos(np.linspace(0.0, np.pi / 2, 3000)))
            xy = (np.column_stack([sx(ss), sy(ss)]) - le) @ rot.T
            return np.maximum.accumulate(xy[:, 0]), xy[:, 1]

        x = _cosine(n)
        yu = np.interp(x, *surface(s_le, s[0]))
        yl = np.interp(x, *surface(s_le, s[-1]))
        # the outline runs a hair (~1e-6) ahead of x = 0 next to the nose, so
        # pin the nose itself
        yu[0] = yl[0] = 0.0
        half = 0.5 * (yu - yl)
        _lowre_cache[key] = (x, 0.5 * (yu + yl), half, 2.0 * float(half.max()))
    return _lowre_cache[key]


def lowre(name, thickness, te=0.0, n=POINTS_PER_SURFACE):
    """sg6043 or e387 at the given thickness ratio, same camber line."""
    x, camber, half, native = _camber_thickness(name, n)
    half = _thicken_trailing_edge(x, half * float(thickness) / native, te)
    upper = np.column_stack([x, camber + half])
    lower = np.column_stack([x, camber - half])
    return np.vstack([upper[::-1], lower[1:]])


def native_thickness(name):
    """Thickness ratio of the published section."""
    return _camber_thickness(name, POINTS_PER_SURFACE)[3]


def coordinates(family, shape, te=0.0, n=POINTS_PER_SURFACE):
    """Unit-chord section, (2n-1) points: trailing edge -> top -> nose -> bottom."""
    if family == "naca44":
        return naca44(shape, te, n)
    if family == "s82x":
        return s82x(shape, te, n)
    if family in ("sg6043", "e387"):
        return lowre(family, shape, te, n)
    raise ValueError(f"unknown airfoil family: {family}")


def thickness_ratio(coords):
    """Maximum thickness over chord."""
    n = (len(coords) + 1) // 2
    upper = coords[:n][::-1]
    lower = coords[n - 1:]
    x = np.linspace(0.02, 0.98, 97)
    return float(np.max(np.interp(x, upper[:, 0], upper[:, 1]) - np.interp(x, lower[:, 0], lower[:, 1])))


def section_properties(coords):
    """Area, flapwise second moment of area about the centroid, and the largest
    distance from the centroid to the surface -- all for a chord of 1.
    Scale by chord**2, chord**4 and chord respectively."""
    x, y = coords[:, 0], coords[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = 0.5 * cross.sum()
    cy = ((y + y2) * cross).sum() / (6.0 * area)
    cx = ((x + x2) * cross).sum() / (6.0 * area)
    ixx = ((y * y + y * y2 + y2 * y2) * cross).sum() / 12.0 - area * cy * cy
    return {"area": abs(float(area)), "ixx": abs(float(ixx)),
            "y_max": float(max(y.max() - cy, cy - y.min())), "cx": float(cx), "cy": float(cy)}
