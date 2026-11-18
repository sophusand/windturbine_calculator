"""
Polar tables: every lookup the solver can make returns a number, and the
numbers are in the range a small blade's sections should have.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import airfoil, polars  # noqa: E402


class Lookup(unittest.TestCase):
    def test_finite_everywhere(self):
        for family in airfoil.FAMILIES:
            f = airfoil.FAMILIES[family]
            for flow in polars.FLOWS:
                pol = polars.load(family, flow)
                for shape in np.linspace(f["shape_min"], f["shape_max"], 4):
                    sec = pol.section(shape)
                    # beyond both ends of the Reynolds table as well
                    for re in (5e3, 3e4, 6e4, 2e5, 1e6):
                        for a in np.arange(-180.0, 180.01, 2.5):
                            cl, cd = pol.lookup(sec, a, re)
                            if not (np.isfinite(cl) and np.isfinite(cd) and cd > 0):
                                self.fail(f"{family}/{flow} shape {shape:.3f} Re {re:g} "
                                          f"alpha {a:g}: cl {cl}, cd {cd}")

    def test_angle_wraps(self):
        pol = polars.load("naca44")
        sec = pol.section(0.12)
        for a in (-170.0, 10.0, 95.0):
            np.testing.assert_allclose(pol.lookup(sec, a, 6e4), pol.lookup(sec, a + 360.0, 6e4))

    def test_flow_and_drag_factor(self):
        smooth = polars.load("naca44", "n9").best_glide(0.12, 6e4)["glide"]
        rough = polars.load("naca44", "n5").best_glide(0.12, 6e4)["glide"]
        extra_drag = polars.load("naca44", "n9", cd_factor=1.3).best_glide(0.12, 6e4)["glide"]
        # n5 is not simply worse: at this Reynolds number the earlier
        # transition shrinks the laminar bubble, so only check it differs
        self.assertNotAlmostEqual(rough, smooth, delta=0.5)
        self.assertLess(extra_drag, smooth)
        # the drag factor leaves deep stall alone
        sec = polars.load("naca44").section(0.12)
        sec_x = polars.load("naca44", cd_factor=1.3).section(0.12)
        self.assertAlmostEqual(polars.load("naca44").lookup(sec, 90.0, 6e4)[1],
                               polars.load("naca44", cd_factor=1.3).lookup(sec_x, 90.0, 6e4)[1])


class BestGlide(unittest.TestCase):
    def test_naca4412_at_re_60k(self):
        g = polars.load("naca44").best_glide(0.12, 6e4)
        # NeuralFoil gives about 40 at 9 deg; measured low-Re data for 44xx
        # sections sits around 25-45
        self.assertTrue(25.0 < g["glide"] < 60.0, g)
        self.assertTrue(4.0 <= g["alpha"] <= 11.0, g)
        self.assertTrue(1.1 < g["cl_max"] < 1.8, g)
        self.assertGreaterEqual(g["alpha_stall"], g["alpha"])

    def test_lowre_sections_at_re_100k(self):
        # Wind-tunnel data (Selig et al., UIUC) puts both around L/D 50-70 at
        # Re 100,000 with maximum lift 1.2-1.6
        for family, t in (("sg6043", 0.10), ("e387", 0.0907)):
            with self.subTest(family=family):
                g = polars.load(family).best_glide(t, 1e5)
                self.assertTrue(45.0 < g["glide"] < 85.0, g)
                self.assertTrue(1.1 < g["cl_max"] < 1.9, g)

    def test_glide_drops_with_reynolds(self):
        pol = polars.load("naca44")
        self.assertLess(pol.best_glide(0.12, 3e4)["glide"], pol.best_glide(0.12, 1.5e5)["glide"])


if __name__ == "__main__":
    unittest.main()
