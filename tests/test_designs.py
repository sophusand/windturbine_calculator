"""
Saving and opening designs through the API, in temporary folders so the
user's own designs/ and exports/ are never touched.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import designs, export  # noqa: E402
from core.design import Design  # noqa: E402
from core.generator import Generator, Drivetrain  # noqa: E402


def api(path, payload=None):
    out = server.handle_api(path, payload or {})
    return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain, allow_nan=False))


def sample(name="bred vinge"):
    return {
        "name": name,
        "design": dict(Design().to_dict(), blade_length=0.55, design_tsr=5.2,
                       family="e387", shape_root=0.15, shape_tip=0.085, sections=30),
        "generator": dict(Generator().to_dict(), ke=7.9, friction0=0.012),
        "drivetrain": dict(Drivetrain().to_dict(), gear_ratio=4.25, load_ohm=18.0),
        "mean_wind": 5.3,
        "measurements": [{"wind": 6.0, "power": 14.2}],
        "generator_source": "Tilpasset til full_2.",
    }


class Designs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.designs = os.path.join(self.root, "designs")
        self.exports = os.path.join(self.root, "exports")
        os.makedirs(self.exports)
        for target, attr, value in ((designs, "DESIGN_DIR", self.designs),
                                    (export, "EXPORT_DIR", self.exports)):
            p = mock.patch.object(target, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)

    def files(self):
        out = []
        for d, _, names in os.walk(self.root):
            out += [os.path.relpath(os.path.join(d, n), self.root) for n in names]
        return sorted(out)

    def test_save_list_open(self):
        out = api("/api/designs/save", sample())
        self.assertEqual(out["name"], "bred vinge")
        self.assertEqual(out["path"], os.path.join(self.designs, "bred vinge.json"))
        self.assertEqual(self.files(), ["designs/bred vinge.json"])

        listed = api("/api/designs")
        self.assertEqual([d["name"] for d in listed["designs"]], ["bred vinge"])
        self.assertEqual(listed["exports"], [])

        back = api("/api/designs/open", {"name": "bred vinge"})
        want = sample()
        self.assertEqual(back["source"], "design")
        self.assertEqual(back["name"], "bred vinge")
        for key in ("blade_length", "design_tsr", "family", "shape_root", "shape_tip", "sections"):
            self.assertEqual(back["design"][key], want["design"][key], key)
        self.assertEqual(back["generator"], want["generator"])
        self.assertEqual(back["drivetrain"], want["drivetrain"])
        self.assertEqual(back["mean_wind"], 5.3)
        self.assertEqual(back["measurements"], want["measurements"])
        self.assertEqual(back["generator_source"], want["generator_source"])

    def test_file_reproduces_the_analysis_inputs(self):
        api("/api/designs/save", sample())
        with open(os.path.join(self.designs, "bred vinge.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual((data["kind"], data["version"], data["name"]), ("design", 1, "bred vinge"))
        want = sample()
        self.assertEqual(Design.from_dict(data["design"]), Design.from_dict(want["design"]))
        self.assertEqual(Generator.from_dict(data["generator"]), Generator.from_dict(want["generator"]))
        self.assertEqual(Drivetrain.from_dict(data["drivetrain"]), Drivetrain.from_dict(want["drivetrain"]))
        # derived values are not stored: they follow from the rest
        self.assertNotIn("tip_radius", data["design"])

    def test_missing_parts_get_defaults(self):
        api("/api/designs/save", {"name": "kun navn"})
        back = api("/api/designs/open", {"name": "kun navn"})
        self.assertEqual(back["design"]["blade_length"], Design().blade_length)
        self.assertEqual(back["generator"], Generator().to_dict())
        self.assertEqual(back["measurements"], [])
        self.assertNotIn("generator_source", back)

    def test_measurements_are_checked(self):
        rows = [{"wind": "6", "power": 14.2, "current": "", "note": "bil"},
                {"wind": 4.5, "power": 5.0, "current": 0.61}]
        api("/api/designs/save", dict(sample(), measurements=rows))
        self.assertEqual(api("/api/designs/open", {"name": "bred vinge"})["measurements"],
                         [{"wind": 6.0, "power": 14.2}, {"wind": 4.5, "power": 5.0, "current": 0.61}])
        out = api("/api/designs/save", dict(sample("anden"), measurements=[{"wind": 6, "power": -1}]))
        self.assertIn("Measurement 1", out["error"])

    def test_does_not_overwrite_unless_asked(self):
        api("/api/designs/save", sample())
        second = dict(sample(), mean_wind=3.0)
        self.assertEqual(api("/api/designs/save", second), {"exists": True, "name": "bred vinge"})
        self.assertEqual(api("/api/designs/open", {"name": "bred vinge"})["mean_wind"], 5.3)
        api("/api/designs/save", dict(second, overwrite=True))
        self.assertEqual(api("/api/designs/open", {"name": "bred vinge"})["mean_wind"], 3.0)
        self.assertEqual(self.files(), ["designs/bred vinge.json"])

    def test_danish_name(self):
        out = api("/api/designs/save", sample("Møllevinge (spids 9 pct)"))
        self.assertNotIn("error", out)
        self.assertEqual(api("/api/designs")["designs"][0]["name"], "Møllevinge (spids 9 pct)")

    def test_refuses_unsafe_names(self):
        for name in ("", "   ", "../ude", "..", ".skjult", "a/b", "a\\b", "x\0y", "C:ting",
                     "*", "slut.", "x" * 81, "../../../../tmp/ude"):
            out = api("/api/designs/save", sample(name))
            self.assertIn("error", out, repr(name))
        self.assertEqual(self.files(), [])
        for name in ("../ude", "..", "a/b", ".skjult", "", "/etc/passwd", "../exports/x"):
            self.assertIn("error", api("/api/designs/open", {"name": name}), repr(name))

    def test_open_does_not_leave_the_folder(self):
        # a design file one level up must not be reachable from the designs folder
        with open(os.path.join(self.root, "ude.json"), "w") as f:
            json.dump(sample("ude"), f)
        self.assertIn("error", api("/api/designs/open", {"name": "../ude"}))
        self.assertIn("error", api("/api/designs/open", {"name": "ude", "source": "andet"}))

    def test_refuses_bad_values(self):
        for bad in ({"design": {"blade_length": "lang"}}, {"design": {"chord_max": None}},
                    {"generator": {"ke": float("nan")}}, {"drivetrain": "3:1"},
                    {"mean_wind": -1}, {"mean_wind": True}, {"measurements": {"wind": 6}},
                    {"measurements": [1, 2]}, {"measurements": [{"wind": 6}]}):
            out = api("/api/designs/save", dict(sample(), **bad))
            self.assertIn("error", out, bad)
        self.assertEqual(self.files(), [])

    def test_missing_and_broken_files(self):
        self.assertIn("does not exist", api("/api/designs/open", {"name": "intet"})["error"])
        os.makedirs(self.designs)
        with open(os.path.join(self.designs, "itu.json"), "w") as f:
            f.write("{ikke json")
        self.assertEqual(api("/api/designs")["designs"], [])
        self.assertIn("error", api("/api/designs/open", {"name": "itu"}))

    def test_open_exported_blade(self):
        d = Design(blade_length=0.35, design_tsr=4.6, family="sg6043", shape_root=0.14)
        export.export_blade(d, "fysik_vinge")
        with open(os.path.join(self.exports, "andet.json"), "w") as f:
            json.dump({"blade": []}, f)  # not one of ours: no meta.design

        listed = api("/api/designs")
        self.assertEqual([e["name"] for e in listed["exports"]], ["fysik_vinge"])

        back = api("/api/designs/open", {"name": "fysik_vinge", "source": "export"})
        self.assertEqual(back["source"], "export")
        self.assertEqual(Design.from_dict(back["design"]), d)
        # only the blade: the export never held the generator or the load
        for key in ("generator", "drivetrain", "mean_wind"):
            self.assertNotIn(key, back)
        self.assertIn("error", api("/api/designs/open", {"name": "andet", "source": "export"}))

    def test_the_users_export_opens(self):
        # the real file in exports/, read only
        p = os.path.join(os.path.dirname(export.__file__), "..", "exports",
                         "fysikklubben_vinge_40cm_tsr4.json")
        if not os.path.isfile(p):
            self.skipTest("ingen eksport i exports/")
        back = designs.load("fysikklubben_vinge_40cm_tsr4", "export",
                            export_folder=os.path.dirname(p))
        self.assertEqual(back["design"]["blade_length"], 0.40)


if __name__ == "__main__":
    unittest.main()
