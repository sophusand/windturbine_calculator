"""
Generator, gear and electrical load.

The default constants are fitted to the Fysikklubben dynamometer runs of
7 October 2026 (first_real, full_1 and full_2: 87 valid points at 0, 0.5 and
1.0 A, 140-3200 rpm; full_1 has no-load points only), measured on the DC side
of the three-phase rectifier:

    V = ke*n - v_drop - (r0 + r1*n) * I        n in thousands of rpm

It reproduces the measured voltages to within 0.1 V. core/dyno.py does the
fit, and the page can redo it from newer runs ("Load from a dyno test"). Above 1 A it is an
extrapolation; the one older sweep at 2 A suggests the real voltage is a little
higher than the model says.

These replace the constants from the September report (Ke 0.0425 V/(rad/s),
0.26 ohm, friction 0.10-0.13 Nm). Every run since 23 September shows a higher
voltage, a ten times higher resistance and far less drag, and the report's own
numbers contradict each other (its short-circuit current fits the new constants,
not its own). The drag curve it measured -- rising to a peak near 900 rpm and
falling again -- is what a partly shorted winding or rectifier looks like.
"""
from dataclasses import dataclass, asdict

import numpy as np

KRPM = 1000.0 * 2.0 * np.pi / 60.0      # rad/s per 1000 rpm


@dataclass
class Generator:
    ke: float = 7.71            # V per 1000 rpm, no load
    v_drop: float = 1.37        # V lost in the rectifier once current flows
    r0: float = 1.39            # ohm
    r1: float = 0.55            # ohm per 1000 rpm (commutation overlap)
    # No-load drag. The load cell's zero wandered by tens of mNm during the
    # runs, so this is only known to lie somewhere between about 0 and 0.04 Nm.
    # It decides the wind speed the turbine starts in -- worth measuring.
    friction0: float = 0.008    # Nm at standstill
    friction1: float = 0.003    # Nm per 1000 rpm
    max_current: float = 2.0    # A, highest current the generator has been run at
    tested_rpm: float = 3200.0  # highest speed on the dynamometer

    def current(self, n, load_ohm):
        """DC current [A] into a resistor at n thousand rpm."""
        return np.maximum(0.0, (self.ke * n - self.v_drop) / (load_ohm + self.r0 + self.r1 * n))

    def torque(self, n, current):
        """Shaft torque [Nm]. The r1 term is commutation overlap in the
        rectifier: it lowers the voltage without making heat, so it comes off
        the torque per amp rather than being a loss."""
        return (self.friction0 + self.friction1 * n
                + (self.ke - self.r1 * current) * current / KRPM)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in fields})


@dataclass
class Drivetrain:
    gear_ratio: float = 3.0         # generator turns per rotor turn
    gear_efficiency: float = 0.95   # toothed belt ~0.95-0.98, printed gears ~0.90
    bearing_friction: float = 0.005 # Nm at the rotor shaft
    load_ohm: float = 12.0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in fields})


def load_torque(gen: Generator, drive: Drivetrain, rotor_rpm, open_circuit=False):
    """Torque the rotor has to supply to turn the gear and generator [Nm]."""
    n = np.asarray(rotor_rpm, float) * drive.gear_ratio / 1000.0
    current = np.zeros_like(n) if open_circuit else gen.current(n, drive.load_ohm)
    return drive.gear_ratio * gen.torque(n, current) / drive.gear_efficiency + drive.bearing_friction


def breakaway_torque(gen: Generator, drive: Drivetrain):
    """Rotor torque needed to get the drivetrain moving from rest."""
    return drive.gear_ratio * gen.friction0 / drive.gear_efficiency + drive.bearing_friction


def _point(gen, drive, rotor_rpm, rotor_torque, open_circuit):
    n = rotor_rpm * drive.gear_ratio / 1000.0
    current = 0.0 if open_circuit else float(gen.current(n, drive.load_ohm))
    voltage = current * drive.load_ohm
    return {"rotor_rpm": float(rotor_rpm), "gen_rpm": float(n * 1000.0),
            "current": current, "voltage": float(voltage), "power": float(voltage * current),
            "rotor_torque": float(rotor_torque),
            "rotor_power": float(rotor_torque * rotor_rpm * 2.0 * np.pi / 60.0)}


def operating_point(rpm, torque, gen: Generator, drive: Drivetrain, open_circuit=False):
    """Where the rotor settles at one wind speed.

    rpm, torque: the rotor's torque curve at that wind speed.

    The rotor speeds up while it makes more torque than the drivetrain takes.
    Two answers come back: `reached` is where it ends up starting from rest,
    `working` is the highest stable speed. They differ when the load holds the
    rotor at low speed, where the blades are stalled and make little torque --
    it then needs a gust or a push to get onto the working point.
    """
    rpm, torque = np.asarray(rpm, float), np.asarray(torque, float)
    grid = np.linspace(0.0, rpm[-1], 1500)
    q_rotor = np.interp(grid, rpm, torque)
    net = q_rotor - load_torque(gen, drive, grid, open_circuit)
    starts = bool(net[0] > 0.0)
    down = np.where((net[:-1] > 0) & (net[1:] <= 0))[0]

    def at(k):
        f = net[k] / (net[k] - net[k + 1])
        rr = grid[k] + f * (grid[k + 1] - grid[k])
        return _point(gen, drive, rr, float(np.interp(rr, rpm, torque)), open_circuit)

    working = at(down[-1]) if len(down) else None
    reached = at(down[0]) if (len(down) and starts) else None
    return {"starts": starts, "working": working, "reached": reached,
            "trapped": bool(working and reached and working["rotor_rpm"] - reached["rotor_rpm"] > 1.0),
            "beyond_range": bool(not len(down) and net[-1] > 0)}


def best_load(rpm, torque, gen: Generator, drive: Drivetrain, candidates=None):
    """The resistor that gives the most power at this wind speed without
    exceeding the generator's current limit."""
    candidates = candidates or [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 22, 27, 33, 40, 50, 70]
    best = None
    for ohm in candidates:
        d = Drivetrain(drive.gear_ratio, drive.gear_efficiency, drive.bearing_friction, float(ohm))
        w = operating_point(rpm, torque, gen, d)["working"]
        if w and w["current"] <= gen.max_current and (best is None or w["power"] > best["power"]):
            best = dict(w, load_ohm=float(ohm))
    return best
