"""
Energy over a year: the Rayleigh integration against closed forms and
scipy's quad, the rules for where the power curve counts, and the API.
"""
import json
import os
import sys
import unittest

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import energy  # noqa: E402


def cdf(v, vm):
    """Rayleigh: fraction of the time the wind is below v."""
    return 1.0 - np.exp(-np.pi / 4.0 * (v / vm) ** 2)


class Rayleigh(unittest.TestCase):
    def test_density_integrates_to_one(self):
        total, _ = quad(energy.rayleigh, 0.0, np.inf, args=(4.5,))
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_mean_is_mean_wind(self):
        mean, _ = quad(lambda v: v * energy.rayleigh(v, 4.5), 0.0, np.inf)
        self.assertAlmostEqual(mean, 4.5, places=6)


class AnnualEnergy(unittest.TestCase):
    def test_constant_power(self):
        e = energy.annual_energy([[0.0, 10.0], [12.0, 10.0]], 4.5)
        share = cdf(12.0, 4.5)
        self.assertAlmostEqual(e["mean_power"], 10.0 * share, delta=1e-3)
        self.assertAlmostEqual(e["kwh_year"], 10.0 * share * 8.76, delta=1e-2)
        self.assertAlmostEqual(e["hours_producing"], 8760.0 * share, delta=0.5)
        self.assertAlmostEqual(e["hours_stopped"], 8760.0 * (1.0 - share), delta=1e-6)

    def test_nothing_below_lowest_working_wind(self):
        # no ramp from 0 at 3.5 m/s up to 10 W at 4 m/s: it may not turn there
        curve = [[3.0, 0.0], [3.5, 0.0], [4.0, 10.0], [12.0, 10.0]]
        e = energy.annual_energy(curve, 4.5)
        share = cdf(12.0, 4.5) - cdf(4.0, 4.5)
        self.assertAlmostEqual(e["mean_power"], 10.0 * share, delta=2e-3)
        self.assertAlmostEqual(e["hours_producing"], 8760.0 * share, delta=1.0)

    def test_linear_between_winds(self):
        curve = [[4.0, 4.0], [8.0, 8.0]]   # P = v from 4 to 8 m/s, nothing beyond
        exact, _ = quad(lambda v: v * energy.rayleigh(v, 5.0), 4.0, 8.0)
        e = energy.annual_energy(curve, 5.0)
        self.assertAlmostEqual(e["mean_power"], exact, delta=1e-3 * exact)

    def test_stopped_above_12(self):
        flat = energy.annual_energy([[3.0, 10.0], [12.0, 10.0]], 6.0)
        more = energy.annual_energy([[3.0, 10.0], [12.0, 10.0], [20.0, 500.0]], 6.0)
        self.assertAlmostEqual(more["kwh_year"], flat["kwh_year"], delta=1e-6)
        self.assertEqual(flat["bins"][-1]["to"], energy.STOP_WIND)

    def test_bins_add_up(self):
        e = energy.annual_energy([[3.0, 1.0], [6.0, 20.0], [12.0, 110.0]], 4.5)
        self.assertEqual(len(e["bins"]), 12)
        self.assertAlmostEqual(sum(b["kwh"] for b in e["bins"]), e["kwh_year"], places=9)
        self.assertEqual([b["kwh"] for b in e["bins"][:3]], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(b["hours"] for b in e["bins"]) + e["hours_stopped"],
                               8760.0, delta=0.5)

    def test_more_wind_more_energy(self):
        curve = [[3.0, 1.0], [6.0, 20.0], [12.0, 110.0]]
        kwh = [energy.annual_energy(curve, vm)["kwh_year"] for vm in (2.0, 3.0, 4.5, 6.0, 8.0)]
        self.assertEqual(kwh, sorted(kwh))

    def test_no_working_point(self):
        e = energy.annual_energy([[3.0, 0.0], [12.0, 0.0]], 4.5)
        self.assertEqual((e["kwh_year"], e["mean_power"], e["hours_producing"]), (0.0, 0.0, 0.0))

    def test_bad_mean_wind(self):
        for vm in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                energy.annual_energy([[3.0, 1.0]], vm)

    def test_power_curve_from_operating(self):
        ops = [{"wind": 3.0, "ok": False},
               {"wind": 3.5, "ok": True, "starts": False, "trapped": False, "power": 2.0, "current": 0.3},
               {"wind": 4.0, "ok": True, "starts": True, "trapped": True, "power": 5.0, "current": 0.6,
                "reached_power": 0.5, "reached_current": 0.1},
               {"wind": 5.0, "ok": True, "starts": True, "trapped": False, "power": 9.0, "current": 0.9}]
        # no working point, does not start, trapped at its low point, working point
        self.assertEqual(energy.power_curve(ops), [[3.0, 0.0], [3.5, 0.0], [4.0, 0.5], [5.0, 9.0]])

    def test_cutout_at_the_current_limit(self):
        ops = [{"wind": w, "ok": True, "starts": True, "trapped": False, "power": 1.0, "current": i}
               for w, i in ((6.0, 1.0), (8.0, 1.9), (9.0, 2.2), (12.0, 3.0))]
        wind, why = energy.cutout_wind(ops, 2.0)
        self.assertEqual(why, "current")
        self.assertAlmostEqual(wind, 8.0 + 0.1 / 0.3)
        self.assertEqual(energy.cutout_wind(ops, 5.0), (energy.STOP_WIND, "wind"))
        self.assertEqual(energy.cutout_wind(ops, 0.5), (6.0, "current"))

    def test_nothing_after_the_stop(self):
        curve = [[3.0, 1.0], [12.0, 100.0]]
        full = energy.annual_energy(curve, 6.0)
        cut = energy.annual_energy(curve, 6.0, 8.0)
        self.assertLess(cut["kwh_year"], full["kwh_year"])
        self.assertEqual(sum(b["kwh"] for b in cut["bins"] if b["from"] >= 8.0), 0.0)


class Api(unittest.TestCase):
    def api(self, payload):
        out = server.handle_api("/api/energy", payload)
        return json.loads(json.dumps(out, default=server._plain, allow_nan=False))

    def test_out_of_range_is_an_error_not_infinity(self):
        self.assertIn("error", self.api({"power_curve": [[3, 1e308], [12, 1e308]], "mean_wind": 5}))
        self.assertIn("error", self.api({"power_curve": [[3, 1.0], [12, 9.0]], "mean_wind": 1e-200}))
        self.assertIn("error", self.api({"power_curve": [[3, 1.0], [12, 9.0]], "mean_wind": 5,
                                         "stop_wind": 30}))

    def test_energy(self):
        out = self.api({"power_curve": [[3.0, 1.0], [12.0, 100.0]], "mean_wind": 5})
        self.assertGreater(out["kwh_year"], 0.0)
        self.assertEqual(out["mean_wind"], 5.0)

    def test_default_mean_wind(self):
        out = self.api({"power_curve": [[3.0, 1.0], [12.0, 100.0]]})
        self.assertEqual(out["mean_wind"], energy.DEFAULT_MEAN_WIND)

    def test_bad_input(self):
        self.assertIn("error", self.api({"power_curve": [[3.0, 1.0]], "mean_wind": 0}))
        self.assertIn("error", self.api({"power_curve": [[3.0, 1.0]], "mean_wind": "blæsende"}))
        self.assertIn("error", self.api({"power_curve": [3.0], "mean_wind": 4.5}))

    def test_options_carry_default(self):
        out = server.handle_api("/api/options", {})
        self.assertEqual(out["energy"]["mean_wind"], energy.DEFAULT_MEAN_WIND)


if __name__ == "__main__":
    unittest.main()
