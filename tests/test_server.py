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
from core.design import Design, blade_geometry  # noqa: E402


def api(path, payload=None):
    out = server.handle_api(path, payload or {})
    return json.loads(json.dumps(out, ensure_ascii=False, default=server._plain, allow_nan=False))


class Api(unittest.TestCase):
    def test_options(self):
        out = api("/api/options")
        self.assertEqual({f["key"] for f in out["families"]}, {"naca44", "s82x", "sg6043", "e387"})
        self.assertEqual(set(out["flows"]), {"n9", "n5"})
        self.assertEqual(set(out["defaults"]), {"design", "build", "generator", "drivetrain"})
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

    def test_loads_add_up_to_the_rotor(self):
        design = {"design_tsr": 5.0}
        out = api("/api/loads", {"design": design, "wind": 6.0, "rpm": 600.0})
        geom = blade_geometry(Design.from_dict(design))
        self.assertEqual(len(out["r"]), len(geom["r"]))
        thrust = geom["blades"] * sum(f * dr for f, dr in zip(out["fn"], geom["dr"]))
        torque = geom["blades"] * sum(f * r * dr for f, r, dr in zip(out["ft"], out["r"], geom["dr"]))
        self.assertAlmostEqual(thrust, out["thrust"], places=6)
        self.assertAlmostEqual(torque, out["torque"], places=6)
        self.assertTrue(0.0 < out["induction"] <= 0.35)

    def test_loads_at_standstill_and_bad_input(self):
        out = api("/api/loads", {"design": {}, "wind": 6.0, "rpm": 0.0})
        self.assertEqual(out["tsr"], 0.0)
        self.assertGreater(out["thrust"], 0.0)
        for bad in ({"wind": 0}, {"wind": "nan"}, {"rpm": -1}, {"wind": None}):
            self.assertIn("error", api("/api/loads", bad))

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
        self.assertIn("error", api("/api/no-such-thing"))
        self.assertIn("error", api("/api/job/no-such-thing"))


if __name__ == "__main__":
    unittest.main()



class Surface(unittest.TestCase):
    """The 3D view's outlines: in the frame YBlade v3 builds in, and following the design."""

    def test_rings_follow_the_design(self):
        import numpy as np
        from core.design import Design, stations, blade_surface
        d = Design()
        rings = np.array(blade_surface(d))
        st = stations(d, 25)
        self.assertEqual(rings.shape, (25, 39, 3))
        # each ring sits at its station's radius, in mm
        self.assertTrue(np.allclose(rings[:, :, 2], st["r"][:, None] * 1000.0, atol=0.01))   # rounded to 0.01 mm
        # its size is its chord: the largest distance across the outline
        for ring, c in zip(rings, st["chord"]):
            across = max(np.hypot(*(a[:2] - b[:2])) for a in ring for b in ring)
            self.assertAlmostEqual(across, c * 1000.0, delta=0.02 * c * 1000.0)
        # turned by the twist: root and tip chords point different ways
        def angle(ring):
            nose = ring[len(ring) // 2][:2]
            tail = (ring[0][:2] + ring[-1][:2]) / 2
            return np.degrees(np.arctan2(*(tail - nose)[::-1]))
        self.assertAlmostEqual(angle(rings[0]) - angle(rings[-1]),
                               st["twist"][0] - st["twist"][-1], delta=1.0)

    def test_geometry_carries_the_surface(self):
        g = api("/api/geometry", {"design": {"blades": 4}})
        self.assertEqual(len(g["surface"]), 25)
        self.assertEqual(g["blades"], 4)
        self.assertAlmostEqual(g["hub_radius"], 0.05)

class SameOriginOnly(unittest.TestCase):
    """A POST from another web page must be refused before it does anything."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import ThreadingHTTPServer
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls._old_port, server.PORT = server.PORT, cls.port
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        server.PORT = cls._old_port

    def post(self, headers):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/api/geometry", body=b"{}", headers=headers)
        r = conn.getresponse()
        r.read()
        conn.close()
        return r.status

    def test_own_page(self):
        self.assertEqual(self.post({"Content-Type": "application/json",
                                    "Origin": f"http://localhost:{self.port}"}), 200)

    def get(self, path):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", path)
        r = conn.getresponse()
        body = r.read().decode("utf-8", "replace")
        conn.close()
        return r, body

    def test_pages_and_their_files(self):
        """Every file a page asks for is there, for the new page and the classic one."""
        import re
        for base in ("/", "/klassisk/"):
            r, body = self.get(base)
            self.assertEqual(r.status, 200)
            files = re.findall(r'(?:src|href)="([\w.]+\.(?:js|css))"', body)
            self.assertGreaterEqual(len(files), 4)
            for f in files:
                self.assertEqual(self.get(base + f)[0].status, 200, base + f)
        r, _ = self.get("/klassisk")
        self.assertEqual((r.status, r.getheader("Location")), (301, "/klassisk/"))
        self.assertEqual(self.get("/../server.py")[0].status, 404)

    def test_other_site(self):
        self.assertEqual(self.post({"Content-Type": "application/json",
                                    "Origin": "http://evil.example"}), 403)

    def test_simple_cross_site_request(self):
        # text/plain needs no CORS preflight, so it must be refused here
        self.assertEqual(self.post({"Content-Type": "text/plain"}), 403)
