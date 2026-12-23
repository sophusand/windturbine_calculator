"""
Design parameters and blade geometry.

Everything the user can change lives in one Design object. The blade shape
follows from it in closed form (no BEM), so the UI can redraw it live.
"""
from dataclasses import dataclass, asdict

import numpy as np
from scipy.interpolate import PchipInterpolator

from . import airfoil, polars
from .bem import NU

# Wind speed at which the design Reynolds number is evaluated. Lift at a given
# angle of attack depends on Reynolds number, so the chord has to be sized for
# some wind speed; 5 m/s sits in the middle of the range the turbine is for.
DESIGN_WIND = 5.0

PITCH_AXIS = 0.25      # sections are stacked on their quarter-chord points

# How the blade ends. "hold" is the point on the chord that stays in line while
# the chord shrinks: 0.5 rounds both edges alike, 0.8 lets the leading edge do
# most of the curving, so the tip points backwards.
TIPS = {
    "straight": {"label": "Lige (skåret af)", "short": "lige"},
    "rounded": {"label": "Afrundet", "short": "afrundet", "hold": 0.5},
    "swept": {"label": "Bagudfejet", "short": "bagudfejet", "hold": 0.8},
}
TIP_END = 0.30              # chord at the very end / chord without a shaped tip
TIP_END_THICKNESS = 0.0012  # m, but never thinner than this: three 0.4 mm lines
TIP_STATIONS = 9            # stations in the shaped part, closest together at the end


@dataclass
class Design:
    # --- rotor ---
    blade_length: float = 0.40    # m, hub surface to tip (the part you print)
    hub_radius: float = 0.05      # m
    blades: int = 3
    design_tsr: float = 4.0       # tip speed ratio the blade is shaped for

    # --- section ---
    family: str = "naca44"        # see airfoil.FAMILIES
    shape_root: float = 0.18      # naca44: thickness ratio at the root
    shape_tip: float = 0.10       # naca44: thickness ratio from ~70 % span outwards
    design_alpha: float = 6.0     # deg, angle of attack at the design point
    chord_max: float = 0.090      # m, cap on the root chord
    te_thickness: float = 0.0008  # m, trailing edge as printed

    # --- tip ---
    tip_shape: str = "straight"   # see TIPS
    tip_length: float = 0.040     # m, how much of the outer blade is shaped
    tip_sweep: float = 0.015      # m, how far back the end sits (swept only)

    # --- environment / solver ---
    rho: float = 1.225            # kg/m3
    sections: int = 24            # BEM spanwise sections
    flow: str = "n9"              # see polars.FLOWS

    def __post_init__(self):
        fam = airfoil.FAMILIES.get(self.family)
        if fam is None:
            self.family, fam = "naca44", airfoil.FAMILIES["naca44"]
        if not fam["shape_is_thickness"]:
            # the blend always runs from the root section to the tip section
            self.shape_root, self.shape_tip = fam["shape_root"], fam["shape_tip"]
        else:
            self.shape_root = float(np.clip(self.shape_root, fam["shape_min"], fam["shape_max"]))
            self.shape_tip = float(np.clip(self.shape_tip, fam["shape_min"], fam["shape_max"]))
        if self.flow not in polars.FLOWS:
            self.flow = "n9"
        if self.tip_shape not in TIPS:
            self.tip_shape = "straight"
        # inside the outer quarter the tip leaves the 75 % radius, where the
        # chord is sized, alone; a sweep of half the length leans 45 degrees at
        # the end, about what prints without support
        self.tip_length = float(np.clip(self.tip_length, 0.01, max(0.01, 0.25 * self.blade_length)))
        self.tip_sweep = float(np.clip(self.tip_sweep, 0.0, 0.5 * self.tip_length))
        self.blades = int(round(self.blades))
        self.sections = int(round(self.sections))

    @property
    def tip_radius(self) -> float:
        return self.hub_radius + self.blade_length

    @property
    def swept_area(self) -> float:
        return float(np.pi * self.tip_radius ** 2)

    def to_dict(self):
        d = asdict(self)
        d["tip_radius"] = self.tip_radius
        d["swept_area"] = self.swept_area
        return d

    @classmethod
    def from_dict(cls, d):
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (d or {}).items() if k in fields})


# How the section changes along the blade, as a fraction of the way from the
# root value (1) to the tip value (0) against span position. Thick where the
# bending moment is, thin where the air does the work: 3/4 of the change happens
# in the inner third, and the outer ~30 % of the span is pure tip section.
_FADE = PchipInterpolator([0.0, 0.325, 0.72, 1.0], [1.0, 0.25, 0.0, 0.0])


def shape_at(design: Design, r):
    span = np.clip((np.asarray(r, float) - design.hub_radius) / design.blade_length, 0.0, 1.0)
    return design.shape_tip + (design.shape_root - design.shape_tip) * _FADE(span)


def _schmitz_chord(design: Design, r, cl):
    R, tsr, B = design.tip_radius, design.design_tsr, design.blades
    return 16.0 * np.pi * r / (B * cl) * np.sin(np.arctan(R / (tsr * r)) / 3.0) ** 2


def reference_lift(design: Design):
    """Lift coefficient the chord is sized for: the section at 75 % radius, at
    the design angle of attack and at its own Reynolds number in DESIGN_WIND.

    Chord and Reynolds number depend on each other, so the pair is relaxed
    towards a fixed point. One value is used for the whole blade -- sizing
    every station on its own lift coefficient makes the chord jump wherever a
    thick, slow inboard section drops below its critical Reynolds number.
    """
    pol = polars.load(design.family, design.flow)
    r = 0.75 * design.tip_radius
    sec = pol.section(float(shape_at(design, r)))
    omega = design.design_tsr * DESIGN_WIND / design.tip_radius
    w = np.hypot(DESIGN_WIND * 2.0 / 3.0, omega * r)          # axial induction 1/3
    cl = 1.0
    for _ in range(40):
        chord = _schmitz_chord(design, r, cl)
        target = max(pol.lookup(sec, design.design_alpha, w * chord / NU)[0], 0.4)
        if abs(target - cl) < 1e-5:
            cl = target
            break
        cl = 0.6 * cl + 0.4 * target
    return float(cl)


def _full_chord(design: Design, r, cl_ref):
    """Schmitz chord, with the root held to chord_max through a smooth minimum
    so the planform has no kink for the loft to trip over."""
    c = _schmitz_chord(design, np.asarray(r, float), cl_ref)
    p = 8.0
    return (design.chord_max ** -p + c ** -p) ** (-1.0 / p)


def planform(design: Design, r, cl_ref=None):
    """Chord and pitch axis at r, with the shaped tip.

    The chord follows an ellipse from the full chord where the tip starts to a
    small flat end. Sections are moved along their chord by moving the pitch
    axis (a fraction of the chord, so it may lie outside 0..1). YBlade v3 stacks
    sections on p_axis but ignores offset_x/offset_y, so this is the way that
    reaches Fusion.
    """
    cl_ref = cl_ref or reference_lift(design)
    r = np.asarray(r, float)
    full = _full_chord(design, r, cl_ref)
    if design.tip_shape == "straight":
        return full, np.full_like(full, PITCH_AXIS)
    u = np.clip((r - (design.tip_radius - design.tip_length)) / design.tip_length, 0.0, 1.0)
    at_tip = float(_full_chord(design, design.tip_radius, cl_ref))
    thick = thickness_ratio(design, design.shape_tip, at_tip) * at_tip
    end = float(np.clip(TIP_END_THICKNESS / thick, TIP_END, 1.0))
    f = np.sqrt(1.0 - (1.0 - end ** 2) * u ** 2)
    hold = TIPS[design.tip_shape]["hold"]
    axis = hold - (hold - PITCH_AXIS) / f
    if design.tip_shape == "swept":
        axis = axis - design.tip_sweep * u ** 2 / (full * f)
    return full * f, axis


def chord_at(design: Design, r, cl_ref=None):
    return planform(design, r, cl_ref)[0]


def twist_at(design: Design, r):
    """Schmitz inflow angle minus the design angle of attack."""
    R, tsr = design.tip_radius, design.design_tsr
    return np.degrees(2.0 / 3.0 * np.arctan(R / (tsr * np.asarray(r, float)))) - design.design_alpha


def _pack(design, r, dr, cl_ref):
    chord, p_axis = planform(design, r, cl_ref)
    omega = design.design_tsr * DESIGN_WIND / design.tip_radius
    return {
        "r": r, "dr": dr,
        "chord": chord,
        "p_axis": p_axis,
        "twist": twist_at(design, r),
        "shape": shape_at(design, r),
        "reynolds": np.hypot(DESIGN_WIND * 2.0 / 3.0, omega * r) * chord / NU,
        "blades": design.blades,
        "tip_radius": design.tip_radius,
        "hub_radius": design.hub_radius,
        "cl_ref": cl_ref,
    }


def blade_geometry(design: Design, n=None):
    """Sections for the BEM solver: ring midpoints. They must not sit exactly
    on the hub or tip radius, where the loss factors go to zero."""
    n = n or design.sections
    edges = np.linspace(design.hub_radius, design.tip_radius, n + 1)
    return _pack(design, 0.5 * (edges[:-1] + edges[1:]), np.diff(edges), reference_lift(design))


def stations(design: Design, n=25):
    """Sections for CAD: evenly spaced and including the root and the tip, so
    the lofted blade is exactly blade_length long. A shaped tip gets its own
    stations on top, close together at the end where the outline turns fastest."""
    if design.tip_shape == "straight":
        r = np.linspace(design.hub_radius, design.tip_radius, n)
    else:
        start = design.tip_radius - design.tip_length
        inner = max(3, int(round(n * (1.0 - design.tip_length / design.blade_length))))
        u = np.sin(np.linspace(0.0, np.pi / 2.0, TIP_STATIONS + 1))[1:]
        r = np.concatenate([np.linspace(design.hub_radius, start, inner), start + u * design.tip_length])
    return _pack(design, r, np.gradient(r), reference_lift(design))


def section_coordinates(design: Design, shape, chord, n=airfoil.POINTS_PER_SURFACE):
    """Unit-chord outline of one station, with the printable trailing edge."""
    te = min(design.te_thickness / max(float(chord), 1e-6), 0.03)
    return airfoil.coordinates(design.family, float(shape), te, n)


def thickness_ratio(design: Design, shape, chord):
    return airfoil.thickness_ratio(section_coordinates(design, shape, chord))


def blade_surface(design: Design, n_stations=25, n=20):
    """The outline of every station in 3D, in mm, for the live 3D view.

    The same frame YBlade v3 builds the blade in, in Fusion 360: the blade runs
    along z from the rotor centre, each section lies in an xy plane with its
    pitch axis on the z axis, turned by its twist about z, and the rotor axis
    is y. Each section is centred on its own thickness at the pitch axis, as YBlade
    does it. Fewer points per surface than the export: it only has to look right.
    """
    st = stations(design, n_stations)
    rings = []
    for r, c, tw, s, p in zip(st["r"], st["chord"], st["twist"], st["shape"], st["p_axis"]):
        pts = section_coordinates(design, s, c, n)
        x = (pts[:, 0] - p) * c
        nose = int(np.argmin(pts[:, 0]))
        top = np.interp(p, pts[nose::-1, 0], pts[nose::-1, 1])
        bottom = np.interp(p, pts[nose:, 0], pts[nose:, 1])
        y = (pts[:, 1] - 0.5 * (top + bottom)) * c
        a = np.radians(tw)
        ring = np.column_stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a),
                                np.full(len(x), r)]) * 1000.0
        rings.append(np.round(ring, 2).tolist())
    return rings
