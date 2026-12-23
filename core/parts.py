"""
What YBlade makes of the blade in Fusion 360: the club's hub, the split and the
whole rotor.

The choices are made in the app and travel in the exported file ("build"), next
to the hub's measures ("hub"), so YBlade v5 only has to build. YBlade refuses a
file whose hub is not its own; tests/test_parts.py checks that the two agree.
"""
import math

from .design import Design, blade_surface
from .numbers import finite

VERSION = 1

# The hub, mm. The same for every blade; must match the constants in YBlade v5.
HUB = {
    "root": 60.0, "radius": 50.0, "half_thickness": 19.05, "gap": 1.5,
    "plate_width": 40.2, "plate_depth": 30.28, "plate_top": 38.97, "plate_bottom": 34.37,
    "neck_radius": 15.2, "neck_top": 50.87,
    "pocket_width": 40.8, "pocket_depth": 30.89, "bore_radius": 15.5,
    "thread": "M40x3", "dome_height": 25.0,
}
CLUB_HUB = HUB["root"] / 1000.0     # m from the rotor centre to the blade root
HUB_BLADES = (2, 5)

DEFAULTS = {"hub": True, "split": True, "rotor": True,
            "cut_at": 0.0, "pin": 0.003, "pin_depth": 0.015, "shaft": 0.0084}      # m; cut_at 0: the middle
PIN_PLAY, PIN_WALL = 0.2, 1.0       # mm, as in YBlade
MARGIN = 0.1                        # mm: YBlade leaves out stations, which moves the surface up to 0.05 mm


def has_club_hub(design: Design):
    return abs(design.hub_radius - CLUB_HUB) < 5e-4


def clean(build, design: Design):
    """A complete set of choices. Designs saved before there were any get the
    hub if they were made for it."""
    build = {} if build is None else build
    if not isinstance(build, dict):
        raise ValueError("'build' must be an object")
    out = dict(DEFAULTS, hub=has_club_hub(design))
    for key, default in DEFAULTS.items():
        if key not in build:
            continue
        if isinstance(default, bool):
            if not isinstance(build[key], bool):
                raise ValueError(f"build.{key} must be true or false")
            out[key] = build[key]
        else:
            out[key] = finite(build[key], f"build.{key}")
            if out[key] < 0:
                raise ValueError(f"build.{key} must not be negative")
    return out


def _clearance(outline, x, y):
    """Distance from a point to the outline; negative outside."""
    best, inside = math.inf, False
    for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
        dx, dy = x1 - x0, y1 - y0
        n = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / n)) if n else 0.0
        best = min(best, math.hypot(x0 + t * dx - x, y0 + t * dy - y))
    return best if inside else -best


def _outline_at(rings, z):
    for a, b in zip(rings, rings[1:]):
        if a[0][2] <= z <= b[0][2]:
            t = (z - a[0][2]) / (b[0][2] - a[0][2])
            return [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for p, q in zip(a, b)]
    raise ValueError("The cut is outside the blade.")


def pins(rings, z, diameter, depth):
    """How many pins (1 or 2) fit across the cut, found as YBlade finds them."""
    sections = [_outline_at(rings, z + d) for d in (0.0, -depth, depth)]
    here = sections[0]
    te = ((here[0][0] + here[-1][0]) / 2.0, (here[0][1] + here[-1][1]) / 2.0)
    le = max(here, key=lambda p: math.dist(p, te))
    ux, uy = te[0] - le[0], te[1] - le[1]
    good, best = [], 0.0
    for k in range(2, 99):
        px, py = le[0] + ux * k / 100.0, le[1] + uy * k / 100.0
        cuts = []
        for (x0, y0), (x1, y1) in zip(here, here[1:] + here[:1]):
            a, b = (x0 - px) * ux + (y0 - py) * uy, (x1 - px) * ux + (y1 - py) * uy
            if (a > 0) != (b > 0):
                t = a / (a - b)
                cuts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
        if len(cuts) != 2:
            continue
        c = ((cuts[0][0] + cuts[1][0]) / 2.0, (cuts[0][1] + cuts[1][1]) / 2.0)
        room = min(_clearance(o, *c) for o in sections) - MARGIN
        best = max(best, room)
        if room >= (diameter + PIN_PLAY) / 2.0 + PIN_WALL:
            good.append(c)
    if not good:
        fits = math.floor(10.0 * max(0.0, 2.0 * (best - PIN_WALL) - PIN_PLAY)) / 10.0
        raise ValueError(f"The pins are too thick for the blade at the cut: there is room for at most "
                         f"{fits:.1f} mm. Choose thinner pins, or cut the blade "
                         "closer to the root.")
    return 2 if math.dist(good[0], good[-1]) >= 2.0 * (diameter + PIN_PLAY) else 1


def plan(design: Design, build):
    """What Fusion will build, in words, and what is wrong with the choices if
    they cannot be built: {build, cut (0..1 along the blade, or None), lines, problem}."""
    b = clean(build, design)
    length, lines, cut, problem = design.blade_length * 1000.0, [], None, None
    copies = design.blades if b["rotor"] else 1
    below = HUB["root"] - HUB["plate_bottom"] if b["hub"] else 0.0     # the foot, under the blade
    try:
        if b["hub"]:
            if not has_club_hub(design):
                raise ValueError("The club hub needs 60 mm from the centre to the blade root.")
            if not HUB_BLADES[0] <= design.blades <= HUB_BLADES[1]:
                raise ValueError("The club hub can have 2 to 5 blades.")
            if not 0.002 <= b["shaft"] <= 0.015:
                raise ValueError("The shaft hole must be between 2 and 15 mm.")
            lines.append(f"Hub for {design.blades} blades in three parts: back, front and a dome with a thread.")
        longest = length + below
        if b["split"]:
            at = b["cut_at"] * 1000.0 or length / 2.0
            depth, pin = b["pin_depth"] * 1000.0, b["pin"] * 1000.0
            if pin < 1.0 or depth < 2.0:
                raise ValueError("The pins must be at least 1 mm thick and go at least 2 mm into each part.")
            if not depth + 2.0 < at < length - depth - 2.0:
                raise ValueError(f"The cut is too close to the end of the blade: the pins go {depth:.0f} mm into each part.")
            n = pins(blade_surface(design, n=40), design.hub_radius * 1000.0 + at, pin, depth)
            cut = at / length
            longest = max(at + below, length - at)
            lines.append(f"{'Each blade' if copies > 1 else 'The blade'} in two parts, cut {at:.0f} mm from the root, "
                         f"with {n} {'holes for pins' if n > 1 else 'hole for a pin'}.")
            if n == 1:
                lines.append("There is only room for one pin, so the outer part can turn while you glue it. "
                             "Thinner pins make room for two.")
        else:
            lines.append(f"{'Each blade' if copies > 1 else 'The blade'} in one piece.")
        if copies > 1:
            lines.append(f"All {copies} blades assembled into a whole rotor.")
        lines.append(f"The longest part is {longest:.0f} mm.")
    except ValueError as e:
        problem = str(e)
    return {"build": b, "cut": cut, "lines": [] if problem else lines, "problem": problem,
            "longest": None if problem else longest}


def for_file(design: Design, build):
    """The parts of the exported file that tell YBlade what to do."""
    p = plan(design, build)
    if p["problem"]:
        raise ValueError(p["problem"])
    out = {"build": dict(p["build"], version=VERSION)}
    if p["build"]["hub"]:
        out["hub"] = dict(HUB, name="Fysik Klubben's hub", units="Millimeter", blades=design.blades)
    return out
