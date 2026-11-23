"""
The search for the best gear and load on the default design: that it ranks
the whole grid by the same energy the page shows, that winds the rotor cannot
reach from rest are not credited, and that its numbers are the ones the full
analysis gives for the same setting.
"""
import json
import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import analysis, energy, tuning  # noqa: E402
from core.design import Design, blade_geometry  # noqa: E402
from core.generator import Generator, Drivetrain, operating_point  # noqa: E402


class DefaultDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design, cls.gen, cls.drive = Design(), Generator(), Drivetrain()
        geom = blade_geometry(cls.design)
        cls.curves = analysis.rotor_curves(cls.design, geom=geom)
        cls.static = analysis.static_torque(cls.design, geom)
        cls.res = cls.search()

    @classmethod
    def search(cls, **kw):
        # the rotor curves are the slow part and the same every time; the API
        # test below runs the search without this shortcut
        with mock.patch.object(tuning, "rotor_curves", return_value=cls.curves):
            return tuning.search(cls.design, cls.gen, cls.drive, 4.5, **kw)

    def ops(self, gear, ohm):
        d = Drivetrain(gear, self.drive.gear_efficiency, self.drive.bearing_friction, ohm)
        return {v: operating_point(self.curves[v]["rpm"], self.curves[v]["torque"], self.gen, d)
                for v in analysis.WINDS}

    def test_whole_grid_tried(self):
        self.assertEqual(self.res["tried"], len(tuning.GEARS) * len(tuning.LOADS))
        self.assertEqual(tuning.GEARS[0], 1.5)
        self.assertEqual(tuning.GEARS[-1], 6.0)
        self.assertEqual(len(self.res["best"]), 5)

    def test_best_first(self):
        kwh = [c["kwh_year"] for c in self.res["best"]]
        self.assertEqual(kwh, sorted(kwh, reverse=True))

    def test_best_combination(self):
        # pinned like test_analysis: a change here should be deliberate
        best = self.res["best"][0]
        self.assertEqual((best["gear_ratio"], best["load_ohm"]), (5.25, 33.0))
        self.assertAlmostEqual(best["kwh_year"], 122.4, delta=0.05 * 122.4)
        # the generator runs well above what it was tested at
        self.assertTrue(best["beyond_tested"])

    def test_grid_maximum(self):
        # every combination is ranked, none thrown out: the top is the grid's maximum
        top = max(tuning.evaluate(self.design, self.gen,
                                  Drivetrain(g, self.drive.gear_efficiency, self.drive.bearing_friction, o),
                                  self.curves, self.static, 4.5)["kwh_year"]
                  for g in tuning.GEARS for o in tuning.LOADS)
        self.assertAlmostEqual(self.res["best"][0]["kwh_year"], top, places=9)
        self.assertEqual(self.res["passed"], self.res["tried"])

    def test_trapped_winds_are_not_credited(self):
        # the old winner, gear 5 and 22 ohm, is held in stall from rest at 4.5 m/s
        ops = self.ops(5.0, 22.0)
        self.assertTrue(ops[4.5]["trapped"])
        c = tuning.evaluate(self.design, self.gen, Drivetrain(5.0, self.drive.gear_efficiency,
                            self.drive.bearing_friction, 22.0), self.curves, self.static, 4.5)
        self.assertLess(c["kwh_year"], 125.0)       # 143 when the trapped winds counted
        self.assertEqual(c["power"]["4"], 0.0)      # does not start at 4 m/s

    def test_matches_full_analysis(self):
        # the default setting, 3:1 and 12 ohm, is in the grid
        cur = self.res["current"]
        res = analysis.analyse(self.design, self.gen, self.drive)
        op = {o["wind"]: o for o in res["operating"]}
        self.assertAlmostEqual(cur["kwh_year"], energy.annual_energy(
            res["power_curve"], 4.5, res["cutout"]["wind"])["kwh_year"], places=9)
        self.assertAlmostEqual(cur["stop_wind"], res["cutout"]["wind"], places=9)
        for v in tuning.REPORT_WINDS:
            self.assertAlmostEqual(cur["power"][f"{v:g}"], op[v]["delivered_power"], places=9)
        self.assertAlmostEqual(cur["start_wind"], res["start"]["wind"], places=9)
        self.assertAlmostEqual(cur["gen_rpm_8"], op[8.0]["gen_rpm"], places=9)

    def test_default_setting_stops_at_the_current_limit(self):
        # with 12 ohm the current reaches 2 A between 8 and 9 m/s
        cur = self.res["current"]
        self.assertEqual(cur["stop_reason"], "current")
        self.assertAlmostEqual(cur["stop_wind"], 8.36, delta=0.05)
        self.assertLessEqual(cur["max_current"], self.gen.max_current)
        self.assertFalse(self.res["current_in_best"])

    def test_within_tested_rpm(self):
        res = self.search(within_tested=True)
        self.assertGreater(res["too_fast"], 0)
        self.assertEqual(res["passed"] + res["too_fast"], res["tried"])
        for c in res["best"]:
            self.assertLessEqual(c["gen_rpm_8"], self.gen.tested_rpm)
            self.assertFalse(c["beyond_tested"])
        self.assertLess(res["best"][0]["kwh_year"], self.res["best"][0]["kwh_year"])


class Api(unittest.TestCase):
    def api(self, path, payload=None):
        out = server.handle_api(path, payload or {})
        return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain, allow_nan=False))

    def test_tuning_job(self):
        jid = self.api("/api/tuning", {"mean_wind": 5.0})["job"]
        deadline = time.time() + 60.0
        while True:
            job = self.api(f"/api/job/{jid}")
            if job["state"] != "running" or time.time() > deadline:
                break
            time.sleep(0.1)
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["result"]["mean_wind"], 5.0)
        self.assertEqual(len(job["result"]["best"]), 5)

    def test_bad_mean_wind(self):
        self.assertIn("error", self.api("/api/tuning", {"mean_wind": 0}))
        self.assertIn("error", self.api("/api/tuning", {"mean_wind": "blæsende"}))


if __name__ == "__main__":
    unittest.main()
