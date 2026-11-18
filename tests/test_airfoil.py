"""
Section outlines: the point order and count the Fusion loft relies on, the
trailing edge the printer gets, and the thickness the polars were made for.

    ../venv/bin/python -m unittest discover -s tests
"""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import airfoil  # noqa: E402

N = airfoil.POINTS_PER_SURFACE


def shapes(family):
    f = airfoil.FAMILIES[family]
    return np.linspace(f["shape_min"], f["shape_max"], 5)


class Order(unittest.TestCase):
    def test_every_family_te_top_nose_bottom(self):
        for family in airfoil.FAMILIES:
            for shape in shapes(family):
                for te in (0.0, 0.01):
                    with self.subTest(family=family, shape=shape, te=te):
                        c = airfoil.coordinates(family, shape, te)
                        self.assertEqual(c.shape, (2 * N - 1, 2))
                        self.assertTrue(np.all(np.isfinite(c)))
                        # trailing edge at both ends, nose in the middle
                        self.assertAlmostEqual(c[0, 0], 1.0, delta=0.002)
                        self.assertAlmostEqual(c[-1, 0], 1.0, delta=0.002)
                        # the middle point is the nose of the camber line; on a
                        # thick cambered section the top surface bulges a
                        # fraction of a millimetre ahead of it, which is right
                        np.testing.assert_allclose(c[N - 1], [0.0, 0.0], atol=1e-9)
                        self.assertGreater(c[:, 0].min(), -0.005)
                        # point k on the top pairs with point k from the end
                        # on the bottom, at about the same x (the trailing edge
                        # itself is one point when there is no gap)
                        top, bottom = c[1:N - 1], c[-2:N - 1:-1]
                        self.assertTrue(np.all(top[:, 1] > bottom[:, 1]))
                        self.assertGreaterEqual(c[0, 1], c[-1, 1])
                        # top first: the loop runs anticlockwise (YBlade flips
                        # a clockwise one, which would be a silent change)
                        x, y = c[:, 0], c[:, 1]
                        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
                        self.assertGreater(area, 0.0)
                        self.assertGreater(c[1, 1], c[-2, 1])

    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            airfoil.coordinates("naca00", 0.12)


class TrailingEdge(unittest.TestCase):
    def test_requested_gap(self):
        for family in airfoil.FAMILIES:
            for te in (0.005, 0.01, 0.02):
                with self.subTest(family=family, te=te):
                    c = airfoil.coordinates(family, airfoil.FAMILIES[family]["shape_tip"], te)
                    # naca44 thickens normal to the camber line, so measure the
                    # distance between the two end points, not just the y gap
                    self.assertAlmostEqual(float(np.hypot(*(c[0] - c[-1]))), te, delta=1e-6)

    def test_no_gap_closes(self):
        c = airfoil.naca44(0.12, te=0.0)
        self.assertLess(float(np.hypot(*(c[0] - c[-1]))), 0.003)

    def test_gap_leaves_the_nose_alone(self):
        a, b = airfoil.naca44(0.12, 0.0), airfoil.naca44(0.12, 0.02)
        np.testing.assert_allclose(a[N - 10:N + 9], b[N - 10:N + 9], atol=2e-4)


class Thickness(unittest.TestCase):
    def test_naca44_thickness_is_the_shape_parameter(self):
        for t in np.arange(0.10, 0.1801, 0.01):
            with self.subTest(t=t):
                self.assertAlmostEqual(airfoil.thickness_ratio(airfoil.naca44(t)), t, delta=0.002)

    def test_s82x_ends(self):
        # S823 is a 21 % section, S822 a 16 % one
        self.assertAlmostEqual(airfoil.thickness_ratio(airfoil.s82x(0.0)), 0.21, delta=0.01)
        self.assertAlmostEqual(airfoil.thickness_ratio(airfoil.s82x(1.0)), 0.16, delta=0.005)

    def test_lowre_thickness_is_the_shape_parameter(self):
        for family in ("sg6043", "e387"):
            for t in (0.08, 0.12, 0.16, 0.20):
                with self.subTest(family=family, t=t):
                    c = airfoil.coordinates(family, t)
                    self.assertAlmostEqual(airfoil.thickness_ratio(c), t, delta=0.002)

    def test_lowre_native_sections(self):
        # published thickness / camber: SG6043 10.0 % / 5.5 %, E387 9.07 % / 3.8 %
        for family, t, camber in (("sg6043", 0.100, 0.055), ("e387", 0.0907, 0.038)):
            with self.subTest(family=family):
                self.assertAlmostEqual(airfoil.native_thickness(family), t, delta=0.001)
                c = airfoil.coordinates(family, 0.14)
                mid = 0.5 * (c[:N][::-1, 1] + c[N - 1:, 1])
                self.assertAlmostEqual(float(mid.max()), camber, delta=0.001)

    def test_lowre_keeps_the_published_outline(self):
        # at its own thickness the section lies on the published points (the
        # small offset is the chord line drawn through the true nose)
        with open(os.path.join(airfoil.DATA_DIR, "sections_lowre.json")) as f:
            published = json.load(f)["airfoils"]
        for family in ("sg6043", "e387"):
            with self.subTest(family=family):
                c = airfoil.coordinates(family, airfoil.native_thickness(family), n=200)
                t = np.linspace(0.0, 1.0, 20)[:, None, None]
                line = (c[:-1][None] * (1 - t) + c[1:][None] * t).reshape(-1, 2)
                pts = np.array(published[family])
                dist = np.hypot(*(pts[:, None, :] - line[None]).transpose(2, 0, 1)).min(axis=1)
                self.assertLess(float(dist.max()), 0.0015)

    def test_lowre_thickness_leaves_the_camber(self):
        for family in ("sg6043", "e387"):
            with self.subTest(family=family):
                thin, thick = airfoil.coordinates(family, 0.08), airfoil.coordinates(family, 0.20)
                mean = [0.5 * (c[:N][::-1, 1] + c[N - 1:, 1]) for c in (thin, thick)]
                np.testing.assert_allclose(mean[0], mean[1], atol=1e-12)

    def test_section_properties_scale(self):
        p = airfoil.section_properties(airfoil.naca44(0.12))
        # a 12 % NACA section has about 0.68 * t of the chord square as area
        self.assertAlmostEqual(p["area"], 0.685 * 0.12, delta=0.005)
        self.assertGreater(p["ixx"], 0.0)


if __name__ == "__main__":
    unittest.main()
