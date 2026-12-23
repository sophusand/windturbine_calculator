"""
Measurements on the real turbine: the checks on what is typed in, the
measured / computed ratio against hand-worked numbers, and the API with a
real analysis, the way the page calls it.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import analysis, measured  # noqa: E402
from core.design import Design  # noqa: E402
from core.generator import Generator, Drivetrain  # noqa: E402


def api(path, payload=None):
    out = server.handle_api(path, payload or {})
    return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain, allow_nan=False))


# a made-up power curve: no working point at 3 m/s, then 1, 2, 10 and 20 W
OPERATING = [
    {"wind": 3.0, "ok": False},
    {"wind": 3.5, "ok": True, "power": 1.0, "current": 0.2},
    {"wind": 4.0, "ok": True, "power": 2.0, "current": 0.3},
    {"wind": 6.0, "ok": True, "power": 10.0, "current": 0.7},
    {"wind": 8.0, "ok": True, "power": 20.0, "current": 1.1},
]


class Clean(unittest.TestCase):
    def test_keeps_wind_power_and_current(self):
        rows = [{"wind": 6, "power": "8.5", "current": 0.6}, {"wind": 4.0, "power": 0}]
        self.assertEqual(measured.clean(rows),
                         [{"wind": 6.0, "power": 8.5, "current": 0.6}, {"wind": 4.0, "power": 0.0}])

    def test_empty_current_and_extra_keys_are_dropped(self):
        rows = [{"wind": 5.0, "power": 4.0, "current": "", "note": "bil"},
                {"wind": 5.0, "power": 4.0, "current": None}]
        self.assertEqual(measured.clean(rows), [{"wind": 5.0, "power": 4.0}] * 2)

    def test_nothing(self):
        self.assertEqual(measured.clean(None), [])
        self.assertEqual(measured.clean([]), [])

    def test_refuses_bad_rows(self):
        for bad in ({"wind": 5}, {"power": 3}, {"wind": 0, "power": 3}, {"wind": -2, "power": 3},
                    {"wind": 5, "power": -1}, {"wind": 5, "power": 3, "current": -0.1},
                    {"wind": "fem", "power": 3}, {"wind": float("nan"), "power": 3},
                    {"wind": 5, "power": float("inf")}, {"wind": True, "power": 3},
                    {"wind": 5, "power": 3, "current": "x"}):
            with self.assertRaises(ValueError, msg=bad):
                measured.clean([{"wind": 6, "power": 9}, bad])
        for bad in ({"wind": 6, "power": 9}, "6;9", [[6, 9]], [6, 9]):
            with self.assertRaises(ValueError, msg=bad):
                measured.clean(bad)

    def test_message_names_the_row(self):
        with self.assertRaisesRegex(ValueError, "Measurement 2"):
            measured.clean([{"wind": 6, "power": 9}, {"wind": 6, "power": -9}])


class Compare(unittest.TestCase):
    def test_ratio_between_analysed_winds(self):
        # 5 m/s is halfway between 4 (2 W) and 6 (10 W): 6 W computed, 0.5 A
        out = measured.compare([{"wind": 5.0, "power": 4.5, "current": 0.45}], OPERATING)
        p = out["points"][0]
        self.assertAlmostEqual(p["computed_power"], 6.0)
        self.assertAlmostEqual(p["computed_current"], 0.5)
        self.assertAlmostEqual(p["ratio"], 0.75)
        self.assertAlmostEqual(p["current_ratio"], 0.9)
        self.assertAlmostEqual(out["mean_ratio"], 0.75)
        self.assertEqual(out["winds"], [3.5, 8.0])

    def test_mean_is_the_mean_of_the_ratios(self):
        rows = [{"wind": 4.0, "power": 1.6},     # 80 %
                {"wind": 6.0, "power": 9.0},     # 90 %
                {"wind": 7.0, "power": 16.5}]    # 15 W computed: 110 %
        out = measured.compare(rows, OPERATING)
        self.assertEqual(out["used"], 3)
        self.assertAlmostEqual(out["mean_ratio"], (0.8 + 0.9 + 1.1) / 3)
        # no currents typed in: nothing to compare them with
        self.assertEqual(out["current_used"], 0)
        self.assertIsNone(out["mean_current_ratio"])

    def test_points_outside_the_calculation_are_left_out(self):
        rows = [{"wind": 3.2, "power": 0.3},    # below the lowest working point
                {"wind": 9.0, "power": 25.0},   # above the last analysed wind
                {"wind": 6.0, "power": 8.0}]
        out = measured.compare(rows, OPERATING)
        self.assertEqual([p["reason"] for p in out["points"]], ["below", "above", None])
        self.assertIsNone(out["points"][0]["computed_power"])
        self.assertIsNone(out["points"][0]["ratio"])
        self.assertEqual(out["used"], 1)
        self.assertAlmostEqual(out["mean_ratio"], 0.8)

    def test_the_exact_analysed_winds_and_order(self):
        rows = [{"wind": 8.0, "power": 20.0}, {"wind": 3.5, "power": 1.0}]
        out = measured.compare(rows, list(reversed(OPERATING)))
        self.assertEqual([p["computed_power"] for p in out["points"]], [20.0, 1.0])
        self.assertAlmostEqual(out["mean_ratio"], 1.0)

    def test_no_working_point_at_all(self):
        out = measured.compare([{"wind": 6.0, "power": 3.0}], [{"wind": 6.0, "ok": False}])
        self.assertEqual(out["points"][0]["reason"], "none")
        self.assertIsNone(out["mean_ratio"])
        self.assertEqual(out["used"], 0)
        self.assertIsNone(out["winds"])

    def test_zero_computed_power(self):
        ops = [{"wind": 4.0, "ok": True, "power": 0.0, "current": 0.0},
               {"wind": 6.0, "ok": True, "power": 4.0, "current": 0.4}]
        out = measured.compare([{"wind": 4.0, "power": 0.5, "current": 0.1}], ops)
        self.assertEqual(out["points"][0]["reason"], "zero")
        self.assertIsNone(out["mean_ratio"])

    def test_no_measurements(self):
        out = measured.compare([], OPERATING)
        self.assertEqual((out["points"], out["used"], out["mean_ratio"]), ([], 0, None))


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        res = analysis.analyse(Design(), Generator(), Drivetrain())
        # what the page holds: the analysis after the server's JSON encoding
        cls.operating = json.loads(json.dumps(res["operating"], default=server._plain, allow_nan=False))

    def test_against_a_real_analysis(self):
        at = {o["wind"]: o for o in self.operating if o["ok"]}
        rows = [{"wind": 6.0, "power": 0.8 * at[6.0]["power"], "current": at[6.0]["current"]},
                {"wind": 4.0, "power": 0.7 * at[4.0]["power"]}]
        out = api("/api/measured", {"measurements": rows, "operating": self.operating})
        self.assertNotIn("error", out)
        self.assertAlmostEqual(out["mean_ratio"], 0.75)
        self.assertAlmostEqual(out["mean_current_ratio"], 1.0)
        self.assertEqual(out["used"], 2)

    def test_bad_input_is_an_error_message(self):
        for payload in ({"measurements": [{"wind": -1, "power": 2}], "operating": self.operating},
                        {"measurements": "6 m/s", "operating": self.operating},
                        {"measurements": [{"wind": 6, "power": 2}], "operating": "ingen"}):
            out = api("/api/measured", payload)
            self.assertIn("error", out, payload)

    def test_nothing_measured_yet(self):
        out = api("/api/measured", {"operating": self.operating})
        self.assertEqual((out["points"], out["mean_ratio"]), ([], None))


if __name__ == "__main__":
    unittest.main()
