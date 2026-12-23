"""
The exported .json, read back the way Fusion 360 will read it: through
YBlade v5's own loader and planner, with its fake Fusion API. Skipped when
YBlade v5 is not on this machine (set YBLADE_DIR to point somewhere else).
"""
import importlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import export  # noqa: E402
from core.design import Design  # noqa: E402

YBLADE_DIR = os.environ.get("YBLADE_DIR",
                            os.path.expanduser("~/Desktop/Fysik Klubben/YBlade_v5"))
HAVE_YBLADE = os.path.isfile(os.path.join(YBLADE_DIR, "YBlade.py"))

STATIONS = 25
POINTS = 79


def import_yblade():
    """YBlade imports adsk at the top, so its fake Fusion API has to come
    first. No .pyc files: that folder is another project."""
    for p in (YBLADE_DIR, os.path.join(YBLADE_DIR, "tests", "fake_adsk")):
        if p not in sys.path:
            sys.path.insert(0, p)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        return importlib.import_module("YBlade")
    finally:
        sys.dont_write_bytecode = old


class Export(unittest.TestCase):
    design = Design()

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with mock.patch.object(export, "EXPORT_DIR", cls.tmp.name):
            cls.path, cls.n_sections, cls.n_points = export.export_blade(cls.design, "test_vinge")
        with open(cls.path) as f:
            cls.data = json.load(f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_written_to_export_dir(self):
        self.assertEqual(self.path, os.path.join(self.tmp.name, "test_vinge.json"))
        self.assertEqual((self.n_sections, self.n_points), (STATIONS, POINTS))

    def test_stations(self):
        d, rows = self.design, self.data["blade"]
        self.assertEqual(self.data["meta"]["units"], "Meter")
        self.assertEqual(self.data["meta"]["num_blades"], d.blades)
        self.assertEqual(len(rows), STATIONS)
        # root on the hub surface, tip at the tip radius: the printed part is
        # exactly blade_length long
        self.assertAlmostEqual(rows[0]["pos"], d.hub_radius, places=9)
        self.assertAlmostEqual(rows[-1]["pos"], d.tip_radius, places=9)
        for a, b in zip(rows, rows[1:]):
            self.assertGreater(b["pos"], a["pos"])
            self.assertLessEqual(b["twist"], a["twist"])
        for row in rows:
            self.assertEqual(len(row["points"]), POINTS)
            self.assertLessEqual(row["chord"], d.chord_max + 1e-9)
        self.assertAlmostEqual(rows[0]["thickness"], d.shape_root, delta=0.003)
        self.assertAlmostEqual(rows[-1]["thickness"], d.shape_tip, delta=0.003)
        self.assertEqual(self.data["airfoil"]["coordinates"], rows[0]["points"])

    @unittest.skipUnless(HAVE_YBLADE, f"YBlade v5 not found in {YBLADE_DIR}")
    def test_yblade_reads_it(self):
        yb = import_yblade()
        blade = yb.load_blade(self.path)
        self.assertEqual(len(blade.stations), STATIONS)
        self.assertTrue(all(len(s.points) == POINTS for s in blade.stations))
        # metres in the file, cm in YBlade
        self.assertAlmostEqual(blade.stations[-1].pos, self.design.tip_radius * 100, places=6)
        self.assertEqual(blade.name, "test_vinge")

        # tolerance 0 keeps every station; 0.05 cm is YBlade's default gap
        plan = yb.plan_blade(blade, 0.05, 0.0, False)
        self.assertEqual((plan.used, plan.total), (STATIONS, STATIONS))
        self.assertTrue(all(len(o) == POINTS for o in plan.outlines))
        # the printed trailing edge is already thicker than YBlade's minimum
        self.assertEqual(plan.opened, 0)
        self.assertAlmostEqual(plan.zs[0], self.design.hub_radius * 100, places=6)


class ExportE387(Export):
    """A family built from published coordinates goes through the same way."""
    design = Design(family="e387", shape_root=0.16, shape_tip=0.09)


if __name__ == "__main__":
    unittest.main()
