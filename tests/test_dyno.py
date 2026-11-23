"""
Fitting the generator to dynamometer runs: on made-up runs with known
constants, and on the club's real runs when the dyno folder is on this machine.
"""
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import dyno  # noqa: E402
from core.generator import Generator, KRPM  # noqa: E402

REAL = ["20261007_171059_first_real", "20261007_174609_full_2"]
HAVE_DYNO = all(os.path.isfile(os.path.join(dyno.DEFAULT_RUNS_DIR, r, "steps.csv")) for r in REAL)

# what the made-up runs are built from
KE, VD0, VD1, R0, R1 = 7.5, 0.7, 0.6, 1.4, 0.5
F0, F1 = 0.01, 0.004


def write_run(folder, name, levels, simulated=False, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, name))
    with open(os.path.join(folder, name, "steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "target_A", "valid", "rpm", "torque_Nm",
                    "dl24_voltage_V", "dl24_current_A"])
        for lv, amps in enumerate(levels, 1):
            for rpm in np.linspace(600, 3000, 9):
                n = rpm / 1000.0
                v = KE * n - VD0 - (VD1 if amps > 0 else 0.0) - (R0 + R1 * n) * amps
                q = F0 + F1 * n + KE * amps / KRPM
                w.writerow([lv, amps, "True", rpm, q, v + noise * rng.standard_normal(), amps])
            # the dyno program marks these invalid; they must not count
            w.writerow([lv, amps, "False", 200.0, 0.0, 99.0, amps])
    with open(os.path.join(folder, name, "run_info.json"), "w") as f:
        json.dump({"started": "2026-11-01T10:00:00", "status": "completed",
                   "simulated": simulated}, f)


class MadeUp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        write_run(self.dir, "a_noload", [0.0])
        write_run(self.dir, "b_loaded", [0.0, 0.5, 1.0])
        write_run(self.dir, "c_2A", [0.0, 2.0], simulated=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_recovers_constants(self):
        out = dyno.fit(["b_loaded"], self.dir)
        g = out["generator"]
        for key, want in (("ke", KE), ("v_drop", VD0 + VD1), ("r0", R0), ("r1", R1)):
            self.assertAlmostEqual(g[key], want, places=6, msg=key)
        self.assertAlmostEqual(out["open_circuit_drop"], VD0, places=6)
        self.assertLess(out["rms_error"], 1e-9)
        self.assertEqual(out["points"], 27)          # the invalid rows are left out
        self.assertEqual(out["levels"], [0.0, 0.5, 1.0])
        self.assertEqual(g["max_current"], 1.0)
        self.assertEqual(g["tested_rpm"], 3000.0)
        self.assertAlmostEqual(out["friction"]["friction0"], F0, places=6)
        self.assertAlmostEqual(out["friction"]["friction1"], F1, places=6)

    def test_fitted_generator_matches_its_own_current(self):
        # the app's Generator must give back the voltage the fit describes
        gen = Generator.from_dict(dyno.fit(["b_loaded"], self.dir)["generator"])
        for n in (1.0, 2.0, 3.0):
            i = float(gen.current(n, 10.0))
            v = KE * n - VD0 - VD1 - (R0 + R1 * n) * i
            self.assertAlmostEqual(i * 10.0, v, places=6)

    def test_combines_runs(self):
        out = dyno.fit(["a_noload", "b_loaded", "c_2A"], self.dir)
        self.assertEqual(out["points"], 9 + 27 + 18)
        self.assertEqual(out["levels"], [0.0, 0.5, 1.0, 2.0])
        self.assertEqual(out["generator"]["max_current"], 2.0)
        self.assertAlmostEqual(out["generator"]["r0"], R0, places=6)
        # a run chosen twice counts once
        out = dyno.fit(["b_loaded", "c_2A", "b_loaded"], self.dir)
        self.assertEqual(out["runs"], ["b_loaded", "c_2A"])
        self.assertEqual(out["points"], 27 + 18)

    def test_friction_never_negative(self):
        d = os.path.join(self.dir, "a_noload", "steps.csv")
        with open(d, newline='') as f:
            rows = list(csv.reader(f))
        for r in rows[1:]:
            r[4] = str(0.05 - 0.01 * float(r[3]) / 1000.0)   # drag falling with speed
        with open(d, "w", newline="") as f:
            csv.writer(f).writerows(rows)
        fr = dyno.fit(["a_noload", "b_loaded"], self.dir)["friction"]
        self.assertGreaterEqual(fr["friction1"], 0.0)
        self.assertGreater(fr["scatter"], 0.0)

    def test_refuses_what_cannot_be_fitted(self):
        for names in ([], ["a_noload"], ["c_2A"], ["../a_noload"], ["findes_ikke"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                dyno.fit(names, self.dir)

    def test_one_level_on_a_rounding_boundary_is_one_level(self):
        # 0.25 A read as 0.249..0.251 must not pass as two levels (0.2 and 0.3)
        d = os.path.join(self.dir, "d_quarter")
        write_run(self.dir, "d_quarter", [0.0, 0.25])
        with open(os.path.join(d, "steps.csv"), newline="") as f:
            rows = list(csv.reader(f))
        for k, r in enumerate(rows[1:]):
            if float(r[1]) > 0:
                r[6] = str(0.249 + 0.002 * (k % 2))
                r[1] = ""              # an older run without target_A: measured currents only
        with open(os.path.join(d, "steps.csv"), "w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaises(ValueError):
            dyno.fit(["d_quarter"], self.dir)
        self.assertEqual(dyno.current_levels([0.249, 0.251, 0.2502, 0.999], [np.nan] * 4), [0.25, 1.0])

    def test_refuses_a_generator_that_cannot_exist(self):
        # voltages that rise with the current give a negative resistance
        d = os.path.join(self.dir, "e_odd")
        write_run(self.dir, "e_odd", [0.0, 0.5, 1.0])
        with open(os.path.join(d, "steps.csv"), newline="") as f:
            rows = list(csv.reader(f))
        for r in rows[1:]:
            r[5] = str(float(r[5]) + 3.0 * float(r[6]) * (1.0 + float(r[3]) / 1000.0))
        with open(os.path.join(d, "steps.csv"), "w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError, "ikke kan findes"):
            dyno.fit(["e_odd"], self.dir)

    def test_run_info_that_is_not_an_object(self):
        with open(os.path.join(self.dir, "a_noload", "run_info.json"), "w") as f:
            f.write("[1, 2, 3]")
        names = [r["name"] for r in dyno.list_runs(self.dir)]
        self.assertIn("a_noload", names)
        self.assertEqual(len(names), 3)

    def test_list(self):
        runs = dyno.list_runs(self.dir)
        self.assertEqual([r["name"] for r in runs], ["c_2A", "b_loaded", "a_noload"])
        b = runs[1]
        self.assertEqual((b["points"], b["loaded_points"]), (27, 18))
        self.assertEqual(b["levels"], [0.0, 0.5, 1.0])
        self.assertTrue(runs[0]["simulated"])
        self.assertFalse(b["simulated"])
        with self.assertRaises(ValueError):
            dyno.list_runs(os.path.join(self.dir, "ingen"))

    def test_api(self):
        def api(path, payload):
            out = server.handle_api(path, payload)
            return json.loads(json.dumps(out, default=server._plain, allow_nan=False))
        runs = api("/api/dyno/runs", {"folder": self.dir})
        self.assertEqual(runs["folder"], self.dir)
        self.assertEqual(len(runs["runs"]), 3)
        out = api("/api/dyno/fit", {"folder": self.dir, "runs": ["b_loaded"]})
        self.assertAlmostEqual(out["generator"]["ke"], KE, places=6)
        self.assertIn("error", api("/api/dyno/fit", {"folder": self.dir, "runs": ["a_noload"]}))
        self.assertIn("error", api("/api/dyno/runs", {"folder": os.path.join(self.dir, "ingen")}))


@unittest.skipUnless(HAVE_DYNO, "dyno-mappen findes ikke på denne maskine")
class RealRuns(unittest.TestCase):
    def test_reproduces_defaults(self):
        out = dyno.fit(REAL)
        g, d = out["generator"], Generator()
        for key in ("ke", "v_drop", "r0", "r1"):
            with self.subTest(key=key):
                self.assertAlmostEqual(g[key], getattr(d, key), delta=0.02 * getattr(d, key))
        self.assertLess(out["rms_error"], 0.1)
        self.assertEqual(out["points"], 68)
        self.assertAlmostEqual(g["max_current"], 1.0, places=3)
        self.assertGreater(g["tested_rpm"], 3100.0)
        self.assertEqual(out["levels"], [0.0, 0.5, 1.0])

    def test_friction_is_reported_with_its_scatter(self):
        fr = dyno.fit(REAL)["friction"]
        self.assertGreater(fr["points"], 20)
        # the zero drift is tens of mNm, as big as the friction itself
        self.assertGreater(fr["scatter"], 0.01)
        self.assertLess(fr["friction0"], 0.1)

    def test_listing(self):
        runs = {r["name"]: r for r in dyno.list_runs()}
        for name in REAL:
            self.assertIn(name, runs)
            self.assertFalse(runs[name]["simulated"])
        self.assertEqual(runs[REAL[1]]["levels"], [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
