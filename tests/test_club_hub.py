"""
The club's standard blade foot: the strength check in the app.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core import checks  # noqa: E402


class ClubHub(unittest.TestCase):
    def test_foot_strength_by_hand(self):
        # 800 N: 400 N on each edge, 2.5 mm out, on 106.9 mm3
        factor, pull = checks.club_foot([{"root_pull": 800.0, "root_moment": 0.0}], 25.0)
        self.assertAlmostEqual(factor, 40.0 / (400.0 * 2.5 / 106.86), places=2)
        self.assertEqual(pull, 800.0)

    def test_the_worst_case_counts(self):
        mild, hard = {"root_pull": 100.0, "root_moment": 1.0}, {"root_pull": 900.0, "root_moment": 4.0}
        self.assertEqual(checks.club_foot([mild, hard], 25.0), checks.club_foot([hard], 25.0))


if __name__ == "__main__":
    unittest.main()
