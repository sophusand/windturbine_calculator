"""
The choices for Fusion: what the app promises must be what YBlade v5 builds, with
the same hub, and a choice that cannot be built is stopped in the app.
"""
import base64
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import server  # noqa: E402
from core import designs, export, parts  # noqa: E402
from core.design import Design  # noqa: E402
from test_export import HAVE_YBLADE, import_yblade  # noqa: E402

CLUB = dict(hub_radius=parts.CLUB_HUB)


def choices(**kw):
    return dict(parts.DEFAULTS, **kw)


class Choices(unittest.TestCase):
    def test_in_words(self):
        p = parts.plan(Design(**CLUB), choices())
        self.assertIsNone(p["problem"])
        self.assertEqual(p["cut"], 0.5)
        self.assertAlmostEqual(p["longest"], 200 + 25.63, places=1)       # half a blade and the foot
        text = " ".join(p["lines"])
        for words in ("3 blade", "200 mm from the root", "2 holes", "whole rotor", "226 mm"):
            self.assertIn(words, text)

    def test_what_cannot_be_built_is_said(self):
        for design, build, words in (
                (Design(**CLUB), choices(pin=0.012), "room for at most"),
                (Design(**CLUB), choices(cut_at=0.39), "too close to"),
                (Design(**CLUB), choices(pin=0.0), "at least 1 mm"),
                (Design(**CLUB), choices(shaft=0.02), "shaft hole"),
                (Design(hub_radius=0.05), choices(), "60 mm"),
                (Design(blades=6, **CLUB), choices(), "2 to 5")):
            p = parts.plan(design, build)
            self.assertIn(words, p["problem"] or "", build)
            with self.assertRaises(ValueError):
                parts.for_file(design, build)

    def test_older_designs_get_the_hub_they_were_made_for(self):
        self.assertTrue(parts.clean(None, Design(**CLUB))["hub"])
        self.assertFalse(parts.clean(None, Design(hub_radius=0.05))["hub"])
        self.assertFalse(parts.clean({"hub": False}, Design(**CLUB))["hub"])
        for bad in ({"split": 1}, {"pin": "x"}, {"pin": float("nan")}, {"shaft": -1.0}, []):
            with self.assertRaises((ValueError, TypeError)):
                parts.clean(bad, Design())

    def test_saved_with_the_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            build = choices(split=False, shaft=0.006)
            designs.save({"name": "a", "design": Design(**CLUB).to_dict(), "build": build}, folder=tmp)
            self.assertEqual(designs.load("a", folder=tmp)["build"], build)

    def test_through_the_server(self):
        design = Design(**CLUB).to_dict()
        g = server.handle_api("/api/geometry", {"design": design, "build": choices()})
        self.assertEqual(g["parts"]["cut"], 0.5)
        self.assertNotIn("parts", server.handle_api("/api/geometry", {"design": design}))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(export, "EXPORT_DIR", tmp):
            out = server.handle_api("/api/export", {"design": design, "name": "x", "build": choices(shaft=0.006)})
            self.assertTrue(out["build"])
            self.assertEqual(designs.load("x", "export", export_folder=tmp)["build"]["shaft"], 0.006)
            bad = server.handle_api("/api/export", {"design": design, "name": "y", "build": choices(pin=0.02)})
            self.assertIn("error", bad)
            self.assertEqual(os.listdir(tmp), ["x.json"])
            # the classic page sends no choices and gets the blade alone
            server.handle_api("/api/export", {"design": design, "name": "z"})
            with open(os.path.join(tmp, "z.json")) as f:
                self.assertNotIn("build", json.load(f))


@unittest.skipUnless(HAVE_YBLADE, "YBlade v5 not found")
class SameAsFusion(unittest.TestCase):
    def test_same_hub(self):
        self.assertEqual(import_yblade().hub_measures(), parts.HUB)

    def test_the_drawn_hub_has_the_same_measures(self):
        with open(os.path.join(ROOT, "web", "hub.json")) as f:
            data = json.load(f)
        self.assertEqual(data["hub"], parts.HUB)
        size = {}
        for name, p in data["parts"].items():
            v = np.frombuffer(base64.b64decode(p["v"]), "<i2").reshape(-1, 3) / data["steps"]
            i = np.frombuffer(base64.b64decode(p["i"]), "<u2").reshape(-1, 3)
            self.assertLess(i.max(), len(v))
            t = v[i]                                                      # a closed solid has this volume
            self.assertGreater(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6, 5000)
            size[name] = v.min(0), v.max(0)
        h = parts.HUB
        for n in (2, 3, 4, 5):
            self.assertAlmostEqual(size[f"back{n}"][1][1], h["half_thickness"], delta=0.02)
            self.assertAlmostEqual(size[f"front{n}"][0][1], -h["half_thickness"], delta=0.02)
            self.assertAlmostEqual(size[f"front{n}"][1][1], -h["gap"] / 2, delta=0.02)
            self.assertAlmostEqual(size[f"back{n}"][1][0], h["radius"], delta=0.1)
        self.assertAlmostEqual(size["dome"][0][1], -h["half_thickness"] - h["dome_height"], delta=0.02)
        self.assertAlmostEqual(size["foot"][1][0], h["plate_width"] / 2, delta=0.02)
        self.assertAlmostEqual(size["foot"][1][1], h["plate_depth"] / 2, delta=0.02)
        self.assertAlmostEqual(size["foot"][0][2], h["plate_bottom"], delta=0.02)
        self.assertAlmostEqual(size["foot"][1][2], h["neck_top"], delta=0.02)

    def test_yblade_builds_what_the_app_says(self):
        yb = import_yblade()
        import adsk.fusion
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(export, "EXPORT_DIR", tmp):
            for blades, build in ((3, choices()), (5, choices(pin=0.002)), (2, choices(split=False, rotor=False)),
                                  (4, choices(cut_at=0.12, shaft=0.006))):
                d = Design(blades=blades, tip_shape="rounded", **CLUB)
                self.assertIsNone(parts.plan(d, build)["problem"])
                yb._files.update(blade=export.export_blade(d, "v", build=build)[0], airfoil="")
                blade, plan, p, _ = yb._prepare()
                design = adsk.fusion.Design()
                yb.build_blade(design, design.rootComponent, plan, blade.name, None, p)
                pieces = (2 if build["split"] else 1) * (blades if build["rotor"] else 1)
                self.assertEqual(len(design.rootComponent.bodies), 3 + pieces)
                self.assertAlmostEqual(p.foot.shaft * 10, build["shaft"] * 1000)
                if build["split"]:
                    self.assertAlmostEqual((p.cut - 6.0) * 10, (build["cut_at"] or 0.2) * 1000)

    def test_a_pin_the_app_accepts_fits_in_yblade(self):
        yb, accepted, refused = import_yblade(), 0, 0
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(export, "EXPORT_DIR", tmp):
            for d in (Design(**CLUB), Design(blades=5, **CLUB), Design(blade_length=0.25, design_tsr=6.0, **CLUB)):
                yb._files.update(blade=export.export_blade(d, "v", build=choices(split=False))[0], airfoil="")
                blade, plan, _, _ = yb._prepare()
                for pin in np.arange(1.0, 7.0, 0.1):
                    if parts.plan(d, choices(pin=pin / 1000))["problem"]:
                        refused += 1
                        continue
                    accepted += 1
                    yb.find_pins(plan, plan.zs[0] + d.blade_length * 50, pin / 10 + yb.PIN_PLAY, 1.5)     # raises if not
        self.assertGreater(min(accepted, refused), 20)


if __name__ == "__main__":
    unittest.main()
