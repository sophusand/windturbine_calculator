"""
The full analysis of the default design, pinned to the numbers the app shows
today. A change to the solver, the polars or the generator that moves these
should be deliberate.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import analysis, energy  # noqa: E402
from core.design import Design  # noqa: E402
from core.generator import Generator, Drivetrain  # noqa: E402


class DefaultDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = analysis.analyse(Design(), Generator(), Drivetrain())
        cls.op = {o["wind"]: o for o in cls.res["operating"]}

    def test_power_at_6_ms(self):
        o = self.op[6.0]
        self.assertTrue(o["ok"])
        self.assertAlmostEqual(o["power"], 19.3, delta=0.05 * 19.3)
        self.assertFalse(o["over_current"])

    def test_start_wind(self):
        self.assertAlmostEqual(self.res["start"]["wind"], 3.25, delta=0.05)
        self.assertGreater(self.res["start"]["torque_needed"], 0.0)

    def test_power_rises_with_wind(self):
        p = [self.op[v]["power"] for v in analysis.WINDS if self.op[v]["ok"]]
        self.assertEqual(p, sorted(p))

    def test_rotor_below_betz(self):
        for r in self.res["rotor"]:
            self.assertTrue(0.0 < r["cp_max"] < 16.0 / 27.0, r)

    def test_structure_cases(self):
        cases = {s["case"]: s for s in self.res["structure"]}
        self.assertEqual(set(cases), {"med last", "uden last"})
        for s in cases.values():
            self.assertGreater(s["max_stress"], 0.0)
            self.assertGreater(s["blade_mass"], 0.0)
        # running free in 10 m/s is the harder case
        self.assertGreater(cases["uden last"]["tip_speed"], cases["med last"]["tip_speed"])

    def test_energy_per_year(self):
        curve = self.res["power_curve"]
        self.assertEqual([w for w, _ in curve], analysis.WINDS)
        for w, p in curve:
            self.assertEqual(p, energy.delivered_power(self.op[w]))
            self.assertEqual(p, self.op[w]["delivered_power"])
        # 3 m/s has a working point but does not start from rest: it counts as 0
        self.assertTrue(self.op[3.0]["ok"])
        self.assertFalse(self.op[3.0]["starts"])
        self.assertEqual(dict(curve)[3.0], 0.0)
        # the current passes the 2 A limit between 8 and 9 m/s
        cut = self.res["cutout"]
        self.assertEqual(cut["reason"], "current")
        self.assertAlmostEqual(cut["wind"], 8.36, delta=0.05)
        e = energy.annual_energy(curve, 4.5, cut["wind"])
        self.assertAlmostEqual(e["kwh_year"], 79.5, delta=0.05 * 79.5)

    def test_chart_data(self):
        chart = self.res["chart"]
        for key in ("cp", "torque"):
            self.assertEqual(set(chart[key]), {f"{v:g}" for v in analysis.CHART_WINDS})
        self.assertEqual(len(chart["load_line"]), 60)


if __name__ == "__main__":
    unittest.main()
