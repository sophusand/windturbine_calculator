"""
BEM solver on the default blade: converged in the number of sections, a
starting torque at standstill, and no more power than physics allows.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import bem, polars  # noqa: E402
from core.design import Design, blade_geometry  # noqa: E402

BETZ = 16.0 / 27.0


def rpm_at(design, tsr, wind):
    return tsr * wind / design.tip_radius * 60.0 / (2.0 * np.pi)


class Solver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design()
        cls.pol = polars.load(cls.design.family, cls.design.flow)

    def test_mesh_convergence(self):
        d = self.design
        for wind in (4.0, 6.0):
            with self.subTest(wind=wind):
                cp = [bem.solve_rotor(self.pol, blade_geometry(d, n), wind,
                                      rpm_at(d, d.design_tsr, wind), d.rho)["cp"] for n in (24, 48)]
                self.assertGreater(cp[1], 0.2)
                self.assertLess(abs(cp[0] - cp[1]) / cp[1], 0.01, cp)

    def test_standstill_torque(self):
        res = bem.solve_rotor(self.pol, blade_geometry(self.design), 4.0, 0.0, self.design.rho)
        self.assertGreater(res["torque"], 0.0)
        self.assertEqual(res["power"], 0.0)

    def test_below_betz(self):
        d, geom = self.design, blade_geometry(self.design)
        for wind in (4.0, 8.0):
            for tsr in np.arange(1.0, 12.01, 1.0):
                res = bem.solve_rotor(self.pol, geom, wind, rpm_at(d, tsr, wind), d.rho)
                with self.subTest(wind=wind, tsr=tsr):
                    self.assertTrue(res["converged"])
                    self.assertLess(res["cp"], BETZ)

    def test_sections_detail(self):
        d = self.design
        res = bem.solve_rotor(self.pol, blade_geometry(d), 6.0, rpm_at(d, d.design_tsr, 6.0),
                              d.rho, detail=True)
        self.assertEqual(len(res["sections"]), d.sections)
        for s in res["sections"]:
            # induction stays in the physical range near the design point
            self.assertTrue(0.0 <= s["a"] < 0.6, s)
            self.assertTrue(0.0 < s["loss"] <= 1.0, s)


if __name__ == "__main__":
    unittest.main()
