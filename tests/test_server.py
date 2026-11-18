"""
The JSON API the page talks to, called directly through handle_api (no
socket, no browser). Every answer must also survive the server's own JSON
encoding, since that is what the page receives.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402
from core import export  # noqa: E402


def api(path, payload=None):
    out = server.handle_api(path, payload or {})
    return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain))


class Api(unittest.TestCase):
    def test_options(self):
        out = api("/api/options")
        self.assertEqual({f["key"] for f in out["families"]}, {"naca44", "s82x", "sg6043", "e387"})
        self.assertEqual(set(out["flows"]), {"n9", "n5"})
        self.assertEqual(set(out["defaults"]), {"design", "generator", "drivetrain"})
        self.assertEqual(out["defaults"]["design"]["blade_length"], 0.40)

    def test_geometry(self):
        out = api("/api/geometry", {"design": {"design_tsr": 5.0}})
        for key in ("radius", "chord", "twist", "thickness", "reynolds"):
            self.assertEqual(len(out[key]), 25, key)
        self.assertGreater(out["section"]["glide"], 0.0)
        self.assertGreater(out["cl_ref"], 0.0)

    def test_geometry_ignores_unknown_fields(self):
        out = api("/api/geometry", {"design": {"family": "findes ikke", "foo": 1}})
        self.assertEqual(len(out["radius"]), 25)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(export, "EXPORT_DIR", tmp):
            out = api("/api/export", {"design": {}, "name": "api/test"})
            self.assertEqual(out["path"], os.path.join(tmp, "api_test.json"))
            self.assertEqual((out["sections"], out["points"]), (25, 79))
            self.assertTrue(os.path.isfile(out["path"]))

    def test_analyse_job(self):
        jid = api("/api/analyse", {})["job"]
        deadline = time.time() + 60.0
        while True:
            job = api(f"/api/job/{jid}")
            if job["state"] != "running" or time.time() > deadline:
                break
            time.sleep(0.1)
        self.assertEqual(job["state"], "done", job.get("error"))
        res = job["result"]
        six = next(o for o in res["operating"] if o["wind"] == 6.0)
        self.assertAlmostEqual(six["power"], 19.3, delta=0.05 * 19.3)
        self.assertEqual(job["progress"], 1.0)

    def test_unknown(self):
        self.assertIn("error", api("/api/findes-ikke"))
        self.assertIn("error", api("/api/job/findes-ikke"))


if __name__ == "__main__":
    unittest.main()
