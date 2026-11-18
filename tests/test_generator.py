"""
Generator model against the dynamometer runs of 7 October 2026, and the
operating point where rotor and load torque meet.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import analysis  # noqa: E402
from core.design import Design  # noqa: E402
from core.generator import (Generator, Drivetrain, operating_point, load_torque,  # noqa: E402
                            breakaway_torque, best_load)

# (generator rpm, DC current A) -> DC voltage V, from first_real and full_2
DYNO = [((3127, 0.499), 21.27), ((1444, 0.4997), 8.70),
        ((3093, 0.9997), 19.30), ((1624, 0.9997), 8.90)]


def model_voltage(gen, rpm, current):
    n = rpm / 1000.0
    return gen.ke * n - gen.v_drop - (gen.r0 + gen.r1 * n) * current


class Model(unittest.TestCase):
    def test_reproduces_dyno(self):
        gen = Generator()
        for (rpm, amps), volts in DYNO:
            with self.subTest(rpm=rpm, amps=amps):
                self.assertAlmostEqual(model_voltage(gen, rpm, amps), volts, delta=0.15)

    def test_current_into_resistor_is_consistent(self):
        gen = Generator()
        for n in (1.0, 2.0, 3.0):
            i = float(gen.current(n, 12.0))
            self.assertAlmostEqual(model_voltage(gen, n * 1000, i), i * 12.0, places=9)
        self.assertEqual(float(gen.current(0.1, 12.0)), 0.0)   # below the rectifier drop

    def test_dict_round_trip(self):
        gen = Generator(ke=8.0, friction0=0.02)
        self.assertEqual(Generator.from_dict(gen.to_dict()), gen)
        self.assertEqual(Generator.from_dict({"ke": "8", "nonsense": 1}).ke, 8.0)
        drive = Drivetrain(gear_ratio=4.0, load_ohm=8.0)
        self.assertEqual(Drivetrain.from_dict(drive.to_dict()), drive)

    def test_breakaway(self):
        gen, drive = Generator(), Drivetrain()
        self.assertAlmostEqual(breakaway_torque(gen, drive),
                               float(load_torque(gen, drive, 0.0, open_circuit=True)), places=12)


class OperatingPoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design()
        c = analysis.rotor_curves(cls.design, winds=[6.0])[6.0]
        cls.rpm, cls.torque = c["rpm"], c["torque"]

    def test_working_point_balances_torque(self):
        gen, drive = Generator(), Drivetrain()
        op = operating_point(self.rpm, self.torque, gen, drive)
        w = op["working"]
        self.assertTrue(op["starts"])
        self.assertIsNotNone(w)
        q_rotor = float(np.interp(w["rotor_rpm"], self.rpm, self.torque))
        q_load = float(load_torque(gen, drive, w["rotor_rpm"]))
        self.assertAlmostEqual(q_rotor, q_load, delta=0.002 * q_load)
        self.assertAlmostEqual(w["rotor_torque"], q_rotor, places=9)
        # electrical side agrees with itself and with the gear
        self.assertAlmostEqual(w["gen_rpm"], w["rotor_rpm"] * drive.gear_ratio, places=6)
        self.assertAlmostEqual(w["voltage"], w["current"] * drive.load_ohm, places=9)
        self.assertLess(w["power"], w["rotor_power"])

    def test_open_circuit_runs_faster(self):
        gen, drive = Generator(), Drivetrain()
        loaded = operating_point(self.rpm, self.torque, gen, drive)["working"]
        free = operating_point(self.rpm, self.torque, gen, drive, open_circuit=True)["working"]
        self.assertGreater(free["rotor_rpm"], loaded["rotor_rpm"])
        self.assertEqual(free["current"], 0.0)

    def test_best_load_respects_current_limit(self):
        gen, drive = Generator(), Drivetrain()
        b = best_load(self.rpm, self.torque, gen, drive)
        self.assertIsNotNone(b)
        self.assertLessEqual(b["current"], gen.max_current)
        here = operating_point(self.rpm, self.torque, gen, drive)["working"]
        self.assertGreaterEqual(b["power"], here["power"] - 1e-9)


if __name__ == "__main__":
    unittest.main()
