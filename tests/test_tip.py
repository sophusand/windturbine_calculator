"""
The shaped blade tip: its geometry, that it reaches Fusion through YBlade v3
unchanged, and that the solver and the print check take it into account.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import autodesign, checks, export  # noqa: E402
from core.design import Design, blade_surface, chord_at, stations  # noqa: E402
from tests.test_export import HAVE_YBLADE, import_yblade  # noqa: E402

SHAPES = ("rounded", "swept")


def edges(d):
    """Leading and trailing edge along the chord, from the station table."""
    st = stations(d)
    return st["r"], -st["p_axis"] * st["chord"], (1.0 - st["p_axis"]) * st["chord"]


class Geometry(unittest.TestCase):
    def test_only_the_tip_changes(self):
        plain = Design()
        for shape in SHAPES:
            d = Design(tip_shape=shape)
            inner = np.linspace(d.hub_radius, d.tip_radius - d.tip_length, 30)
            np.testing.assert_allclose(chord_at(d, inner), chord_at(plain, inner), rtol=1e-12)
            self.assertLess(chord_at(d, d.tip_radius), 0.4 * chord_at(plain, d.tip_radius))

    def test_blade_keeps_its_length(self):
        for shape in SHAPES:
            r = stations(Design(tip_shape=shape))["r"]
            self.assertAlmostEqual(r[0], 0.05)
            self.assertAlmostEqual(r[-1], 0.45)
            self.assertTrue(np.all(np.diff(r) > 1e-4))

    def test_rounded_curves_both_edges_in(self):
        _, le, te = edges(Design(tip_shape="rounded"))
        self.assertGreater(le[-1], le[-10])
        self.assertLess(te[-1], te[-10])

    def test_swept_points_backwards(self):
        d = Design(tip_shape="swept", tip_sweep=0.0)
        s = Design(tip_shape="swept", tip_sweep=0.02)
        self.assertAlmostEqual(edges(s)[1][-1] - edges(d)[1][-1], 0.02, places=9)

    def test_limits(self):
        d = Design(blade_length=0.2, tip_shape="swept", tip_length=0.1, tip_sweep=0.1)
        self.assertAlmostEqual(d.tip_length, 0.05)
        self.assertAlmostEqual(d.tip_sweep, 0.025)
        self.assertEqual(Design(tip_shape="findes ikke").tip_shape, "straight")

    def test_a_small_blade_ends_no_thinner_than_can_be_printed(self):
        d = Design(blade_length=0.15, design_tsr=8.0, tip_shape="rounded")
        st = stations(d)
        # this blade is thinner than TIP_END_THICKNESS already, so its chord is left alone
        self.assertAlmostEqual(st["chord"][-1], chord_at(Design(blade_length=0.15, design_tsr=8.0), d.tip_radius))
        d = Design(blade_length=0.25, tip_shape="rounded")
        st = stations(d)
        t = checks.thickness_ratio(d, st["shape"][-1], st["chord"][-1]) * st["chord"][-1]
        self.assertGreater(t, 0.0011)


class ToFusion(unittest.TestCase):
    @unittest.skipUnless(HAVE_YBLADE, "YBlade v5 not found")
    def test_yblade_builds_the_same_tip(self):
        yb = import_yblade()
        for shape in SHAPES:
            d = Design(tip_shape=shape, tip_length=0.06, tip_sweep=0.03)
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(export, "EXPORT_DIR", tmp):
                path, n, _ = export.export_blade(d, "spids")
                with open(path) as f:
                    self.assertEqual(json.load(f)["meta"]["design"]["tip_shape"], shape)
                plan = yb.plan_blade(yb.load_blade(path), 0.05, 0.0, False)
            self.assertEqual(plan.used, n)
            self.assertFalse(any("offset" in note for note in plan.notes))
            # nose and trailing edge land where the 3D view shows them
            for z, outline, ring in zip(plan.zs, plan.outlines, blade_surface(d)):
                self.assertAlmostEqual(z * 10, ring[0][2], delta=0.01)
                (lx, ly), _ = yb.edge_points(outline)
                nose = ring[len(ring) // 2]
                chord = np.hypot(ring[0][0] - nose[0], ring[0][1] - nose[1])
                self.assertLess(np.hypot(lx * 10 - nose[0], ly * 10 - nose[1]), 0.01 * chord + 0.1)


class SearchAndChecks(unittest.TestCase):
    def test_the_search_does_not_reject_a_shaped_tip(self):
        self.assertEqual(autodesign.candidates(Design())[1],
                         autodesign.candidates(Design(tip_shape="rounded"))[1])

    def test_printer(self):
        for length, text in ((0.30, "ét stykke"), (0.40, "2 stykker"), (0.80, "3 stykker")):
            state, shown = checks._printer(Design(blade_length=length))
            self.assertEqual(state, "ok")
            self.assertIn(text, shown)


if __name__ == "__main__":
    unittest.main()
