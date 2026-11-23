"""
The search for the best blade on a small grid, so it runs in seconds: that it
recommends the lightest blade nearly as good as the best, that what it shows
is strong enough and printable, and that its numbers are the ones the gear
and load search gives for the same blade at full resolution.
"""
import json
import os
import sys
import time
import unittest
from dataclasses import replace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import autodesign, tuning  # noqa: E402
from core.design import Design  # noqa: E402
from core.generator import Generator, Drivetrain  # noqa: E402

SMALL = dict(ALPHAS=[4.0, 6.0], CHORDS=[0.08, 0.12], ROOTS=[0.18], TIPS=[0.10], CHECK=3)


def small(**extra):
    patches = [mock.patch.object(autodesign, k, v) for k, v in dict(SMALL, **extra).items()]
    for p in patches:
        p.start()
    return patches


class SmallGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patches = small(WORKERS=1)
        cls.res = autodesign.search(Design(), Generator(), Drivetrain(), 4.5)

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()

    def test_grid(self):
        self.assertEqual(self.res["tried"], 4)
        self.assertEqual(self.res["fixed"]["design_tsr"], Design().design_tsr)
        self.assertGreaterEqual(len(self.res["best"]), 1)

    def test_recommended_is_lightest_of_the_nearly_best(self):
        best = self.res["best"]
        most = max(c["kwh_year"] for c in best)
        near = [c for c in best if c["kwh_year"] >= (1 - autodesign.NEAR) * most]
        self.assertTrue(best[0]["near_best"])
        self.assertEqual(best[0]["blade_mass_g"], min(c["blade_mass_g"] for c in near))
        self.assertEqual(sum(c["most_energy"] for c in best), 1)

    def test_strong_and_printable(self):
        for c in self.res["best"]:
            self.assertTrue(c["strong"])
            for sf in (c["safety_loaded"], c["safety_free"]):
                self.assertGreaterEqual(sf, autodesign.MIN_SAFETY)
            self.assertGreaterEqual(c["tip_mm"], autodesign.MIN_TIP_MM)

    def test_matches_the_gear_and_load_search(self):
        # the recommended blade, searched for gear and load on its own at full resolution
        c = self.res["best"][0]
        d = replace(Design(), **c["design"])
        top = tuning.search(d, Generator(), Drivetrain(), 4.5)["best"][0]
        self.assertEqual((top["gear_ratio"], top["load_ohm"]), (c["gear_ratio"], c["load_ohm"]))
        self.assertAlmostEqual(top["kwh_year"], c["kwh_year"], places=9)


class Grid(unittest.TestCase):
    def test_too_thin_tips_are_left_out(self):
        # a short, fast blade has a narrow tip; at 9 % it is under 3 mm thick
        d = Design(blade_length=0.2, design_tsr=8.0)
        grid, too_thin = autodesign.candidates(d)
        self.assertGreater(too_thin, 0)
        for g in grid:
            self.assertGreaterEqual(autodesign.material(g), 0.0)

    def test_fixed_blend_family(self):
        grid, _ = autodesign.candidates(Design(family="s82x"))
        self.assertEqual(len(grid), len(autodesign.ALPHAS) * len(autodesign.CHORDS))

    def test_parallel_gives_the_same(self):
        patches = small(ALPHAS=[6.0], CHORDS=[0.08, 0.12], WORKERS=2, CHECK=2)
        try:
            par = autodesign.search(Design(), Generator(), Drivetrain(), 4.5)
        finally:
            for p in patches:
                p.stop()
        patches = small(ALPHAS=[6.0], CHORDS=[0.08, 0.12], WORKERS=1, CHECK=2)
        try:
            seq = autodesign.search(Design(), Generator(), Drivetrain(), 4.5)
        finally:
            for p in patches:
                p.stop()
        self.assertEqual([c["kwh_year"] for c in par["best"]], [c["kwh_year"] for c in seq["best"]])


class Api(unittest.TestCase):
    def api(self, path, payload=None):
        out = server.handle_api(path, payload or {})
        return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain, allow_nan=False))

    def test_job(self):
        patches = small(ALPHAS=[6.0], CHORDS=[0.09], WORKERS=1, CHECK=1)
        try:
            jid = self.api("/api/autodesign", {"mean_wind": 5.0})["job"]
            deadline = time.time() + 120.0
            while True:
                job = self.api(f"/api/job/{jid}")
                if job["state"] != "running" or time.time() > deadline:
                    break
                time.sleep(0.2)
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(job["state"], "done", job.get("error"))
        self.assertEqual(job["result"]["mean_wind"], 5.0)
        self.assertEqual(len(job["result"]["best"]), 1)

    def test_bad_mean_wind(self):
        self.assertIn("error", self.api("/api/autodesign", {"mean_wind": -1}))


if __name__ == "__main__":
    unittest.main()
