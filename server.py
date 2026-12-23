#!/usr/bin/env python3
"""
Wind Turbine Designer -- local web app.

Run:  python3 server.py      (then open http://localhost:8765)

Uses only the standard library plus numpy and scipy, so there is nothing
extra to install.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from core import airfoil, analysis, autodesign, designs, dyno, energy, export, measured, parts, polars, tuning  # noqa: E402
from core.design import Design, TIPS, blade_surface, stations, thickness_ratio, DESIGN_WIND  # noqa: E402
from core.generator import Generator, Drivetrain  # noqa: E402

PORT = int(os.environ.get("PORT", "8765"))

# Background jobs: an analysis takes a few seconds and the AI assistant up to a
# few minutes, so both run off-thread and the page polls for progress.
JOBS = {}
JOBS_LOCK = threading.Lock()


def new_job():
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {"state": "running", "progress": 0.0, "message": "starter...",
                     "result": None, "error": None}
    return jid


def set_progress(jid, frac, msg=""):
    with JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid]["progress"] = float(frac)
            JOBS[jid]["message"] = msg


def finish_job(jid, result=None, error=None):
    with JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid]["state"] = "error" if error else "done"
            JOBS[jid]["result"] = result
            JOBS[jid]["error"] = error
            JOBS[jid]["progress"] = 1.0


def run_in_background(fn):
    jid = new_job()

    def wrapper():
        try:
            finish_job(jid, result=fn(lambda f, m="": set_progress(jid, f, m)))
        except Exception:
            finish_job(jid, error=traceback.format_exc(limit=3))

    threading.Thread(target=wrapper, daemon=True).start()
    return jid


# ---------------------------------------------------------------- compute jobs

def job_analyse(payload):
    design = Design.from_dict(payload.get("design"))
    gen = Generator.from_dict(payload.get("generator"))
    drive = Drivetrain.from_dict(payload.get("drivetrain"))
    return run_in_background(lambda progress: analysis.analyse(design, gen, drive, progress))


def job_convergence(payload):
    design = Design.from_dict(payload.get("design"))
    v = float(payload.get("wind_speed", 6.0))
    counts = [int(c) for c in (payload.get("sections") or [8, 12, 16, 24, 32, 48])]
    return run_in_background(
        lambda progress: {"rows": analysis.mesh_convergence(design, v, counts, progress)})


def _search_input(payload):
    """What the gear/load search and the blade search both start from."""
    design = Design.from_dict(payload.get("design"))
    gen = Generator.from_dict(payload.get("generator"))
    drive = Drivetrain.from_dict(payload.get("drivetrain"))
    mean_wind = float(payload.get("mean_wind", energy.DEFAULT_MEAN_WIND))
    if not np.isfinite(mean_wind) or mean_wind <= 0.0:
        raise ValueError("the average wind must be above 0 m/s")
    return design, gen, drive, mean_wind, bool(payload.get("within_tested", False))


def job_tuning(payload):
    design, gen, drive, mean_wind, within = _search_input(payload)
    return run_in_background(
        lambda progress: tuning.search(design, gen, drive, mean_wind, within, progress=progress))


def job_autodesign(payload):
    design, gen, drive, mean_wind, within = _search_input(payload)
    return run_in_background(
        lambda progress: autodesign.search(design, gen, drive, mean_wind, within, progress=progress))


# ------------------------------------------------------------------ AI assist

def find_claude():
    """Locate the Claude Code CLI.

    Double-clicking start.command does not always give the same PATH as the
    user's terminal, so fall back to the usual install locations.
    """
    found = shutil.which("claude")
    if found:
        return found
    for cand in (os.path.expanduser("~/.local/bin/claude"),
                 os.path.expanduser("~/.claude/local/claude"),
                 "/opt/homebrew/bin/claude", "/usr/local/bin/claude"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _rounded(obj):
    """Four significant figures is plenty for the assistant, and it keeps the
    whole context inside the prompt instead of being cut off mid-number."""
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, (float, np.floating)):
        return float(f"{float(obj):.4g}")
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rounded(v) for v in obj]
    return obj


def job_ai(payload):
    """Hand the current design to Claude Code and return its answer.

    Runs `claude -p` (headless mode) as a subprocess, so it uses whatever
    Claude Code login is already set up on this machine.
    """
    question = (payload.get("question") or "").strip()
    context = payload.get("context") or {}

    def run(progress):
        progress(0.1, "asking Claude...")
        prompt = (
            "You are an assistant in a school wind turbine project. Answer briefly and concretely, in the language the question is written in.\n"
            "Here are the current design and the calculated results as JSON. The units "
            "are SI: m, m/s, rpm, Nm, W, A, V, ohm. 'rotor' is the rotor alone at its "
            "best speed, 'operating' holds the operating points with gear, generator "
            "and load, and 'start.wind' is the lightest wind the turbine starts in by itself. "
            "'measurements' were taken on the real turbine (wind, power, perhaps current), and "
            "'measured_vs_computed' compares them with the calculation.\n\n"
            + json.dumps(_rounded(context), ensure_ascii=False, default=_plain)[:24000]
            + "\n\nQuestion: " + (question or
               "Assess the design. What is the most important thing to improve, and why?")
        )
        exe = find_claude()
        if not exe:
            raise RuntimeError(
                "Claude Code (the command 'claude') was not found. "
                "Install it from claude.com/claude-code, or leave "
                "the AI assistant unused.")
        try:
            proc = subprocess.run(
                [exe, "-p", prompt],
                capture_output=True, text=True, timeout=240,
                cwd=HERE,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Claude did not answer within 4 minutes.")
        progress(0.95, "receiving the answer...")
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or "unknown error").strip()[:500])
        return {"answer": proc.stdout.strip()}

    return run_in_background(run)


# -------------------------------------------------------------------- geometry

def geometry(design):
    """Blade shape for the live preview, plus how the section at 75 % radius
    behaves around the chosen design angle -- which is what tells you whether
    that angle is a sensible choice."""
    st = stations(design, 25)
    thick = [thickness_ratio(design, s, c) for s, c in zip(st["shape"], st["chord"])]
    pol = polars.load(design.family, design.flow)
    r75 = 0.75 * design.tip_radius
    i = int(np.argmin(np.abs(st["r"] - r75)))
    shape, re = float(st["shape"][i]), float(st["reynolds"][i])
    glide = pol.best_glide(shape, re)
    cl, cd = pol.lookup(pol.section(shape), design.design_alpha, re)
    return {"radius": st["r"].tolist(), "chord": st["chord"].tolist(),
            "twist": st["twist"].tolist(), "thickness": thick,
            "reynolds": st["reynolds"].tolist(),
            "cl_ref": st["cl_ref"], "design_wind": DESIGN_WIND,
            "section": {"reynolds": re, "cl": cl, "glide": cl / cd,
                        "alpha_best": glide["alpha"], "glide_best": glide["glide"],
                        "alpha_stall": glide["alpha_stall"]},
            "tip_radius": design.tip_radius, "swept_area": design.swept_area,
            "hub_radius": design.hub_radius, "blades": design.blades,
            "tip": {"shape": design.tip_shape, "length": design.tip_length, "sweep": design.tip_sweep,
                    "end_chord": float(st["chord"][-1]), "end_thickness": float(thick[-1] * st["chord"][-1])},
            "surface": blade_surface(design)}


# --------------------------------------------------------------------- routing

def handle_api(path, payload):
    if path == "/api/options":
        return {"families": [dict(v, key=k) for k, v in airfoil.FAMILIES.items()],
                "flows": polars.FLOWS,
                "tips": {k: {"label": t["label"], "short": t["short"]} for k, t in TIPS.items()},
                "energy": {"mean_wind": energy.DEFAULT_MEAN_WIND,
                           "stop_wind": energy.STOP_WIND},
                "hub": parts.HUB,
                # the page opens with the club's hub, which fits blades of any length
                "defaults": {"design": Design(hub_radius=parts.CLUB_HUB).to_dict(),
                             "build": parts.DEFAULTS,
                             "generator": Generator().to_dict(),
                             "drivetrain": Drivetrain().to_dict()}}

    if path == "/api/geometry":
        design = Design.from_dict(payload.get("design"))
        out = geometry(design)
        if "build" in payload:
            try:
                out["parts"] = parts.plan(design, payload["build"])
            except (TypeError, ValueError) as e:
                return {"error": str(e)}
        return out

    if path == "/api/loads":
        # one rotor solution: the 3D view asks for it while the wind slider moves
        try:
            wind, rpm = float(payload.get("wind", 6.0)), float(payload.get("rpm", 0.0))
            if not (0.0 < wind <= 60.0 and 0.0 <= rpm <= 20000.0):
                raise ValueError("wind or speed is out of range")
            return analysis.blade_loads(Design.from_dict(payload.get("design")), wind, rpm)
        except (TypeError, ValueError) as e:
            return {"error": str(e)}

    if path == "/api/analyse":
        return {"job": job_analyse(payload)}

    if path == "/api/convergence":
        return {"job": job_convergence(payload)}

    if path == "/api/tuning":
        try:
            return {"job": job_tuning(payload)}
        except (TypeError, ValueError) as e:
            return {"error": str(e)}

    if path == "/api/autodesign":
        try:
            return {"job": job_autodesign(payload)}
        except (TypeError, ValueError) as e:
            return {"error": str(e)}

    if path == "/api/ai":
        return {"job": job_ai(payload)}

    if path == "/api/energy":
        # cheap enough to answer directly: the page calls it while the
        # mean-wind slider moves
        try:
            return energy.annual_energy(payload.get("power_curve") or [],
                                        payload.get("mean_wind", energy.DEFAULT_MEAN_WIND),
                                        payload.get("stop_wind", energy.STOP_WIND))
        except (TypeError, ValueError, ArithmeticError) as e:
            return {"error": str(e)}

    if path == "/api/measured":
        # cheap as well: the page calls it while measurements are typed in
        try:
            return measured.compare(payload.get("measurements") or [],
                                    payload.get("operating") or [])
        except (TypeError, ValueError) as e:
            return {"error": str(e)}

    if path in ("/api/dyno/runs", "/api/dyno/fit"):
        # quick enough to answer directly; the folder is only read
        folder = os.path.expanduser(str(payload.get("folder") or "").strip() or dyno.DEFAULT_RUNS_DIR)
        try:
            if path == "/api/dyno/runs":
                return {"folder": folder, "runs": dyno.list_runs(folder)}
            return dyno.fit(payload.get("runs") or [], folder)
        except (OSError, TypeError, ValueError) as e:
            return {"error": str(e)}

    if path in ("/api/designs", "/api/designs/save", "/api/designs/open"):
        # small files in designs/ (and exports/, which is only read)
        try:
            if path == "/api/designs":
                return designs.list_all()
            if path == "/api/designs/save":
                return designs.save(payload, overwrite=bool(payload.get("overwrite")))
            return designs.load(payload.get("name"), payload.get("source") or "design")
        except (OSError, TypeError, ValueError) as e:
            return {"error": str(e)}

    if path == "/api/export":
        design = Design.from_dict(payload.get("design"))
        name = payload.get("name") or "vinge"
        n = int(payload.get("stations", 25))
        try:
            p, nsec, npts = export.export_blade(design, name, n_stations=n, build=payload.get("build"))
        except ValueError as e:
            return {"error": str(e)}
        return {"path": p, "sections": nsec, "points": npts, "build": payload.get("build") is not None}

    if path.startswith("/api/job/"):
        jid = path.rsplit("/", 1)[-1]
        with JOBS_LOCK:
            job = JOBS.get(jid)
        if not job:
            return {"error": "unknown job"}
        return job

    return {"error": f"unknown endpoint: {path}"}


def _plain(obj):
    """numpy values the json module does not know how to write."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot be written as JSON: {type(obj).__name__}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # keep the console quiet

    def _send(self, code, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            # allow_nan=False: the browser's JSON.parse refuses NaN and Infinity,
            # so a non-finite number must fail here, loudly, not in the page
            body = json.dumps(body, ensure_ascii=False, default=_plain, allow_nan=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            try:
                self._send(200, handle_api(path, {}))
            except Exception:
                self._send(500, {"error": traceback.format_exc(limit=3)})
            return

        if path == "/favicon.ico":
            self.send_response(204)     # no icon; saying so keeps the browser console clean
            self.end_headers()
            return
        if path == "/klassisk":         # without the slash its files would not be found
            self.send_response(301)
            self.send_header("Location", "/klassisk/")
            self.end_headers()
            return
        rel = path.lstrip("/")
        if not rel or rel.endswith("/"):
            rel += "index.html"
        full = os.path.normpath(os.path.join(HERE, "web", rel))
        if not full.startswith(os.path.join(HERE, "web")) or not os.path.isfile(full):
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        ctype = {".html": "text/html; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8",
                 ".json": "application/json; charset=utf-8",
                 ".css": "text/css; charset=utf-8"}.get(os.path.splitext(full)[1],
                                                        "application/octet-stream")
        with open(full, "rb") as f:
            self._send(200, f.read(), ctype)

    def _from_elsewhere(self):
        """True for a request another web page sent. Every POST here changes
        something (saves a design, writes an export, asks Claude), and any page
        open in the browser can send a plain cross-site POST to localhost."""
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"):
            return True
        # the page always sends JSON; a form or a "simple" cross-site request cannot
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        return ctype != "application/json"

    def do_POST(self):
        path = urlparse(self.path).path
        if self._from_elsewhere():
            self._send(403, {"error": "refused: the request did not come from the app's own page"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
            return
        try:
            self._send(200, handle_api(path, payload))
        except Exception:
            self._send(500, {"error": traceback.format_exc(limit=3)})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print("=" * 54)
    print("  Wind Turbine Designer is running")
    print(f"  Open: {url}")
    print("  Stop: Ctrl+C")
    print("=" * 54)
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLukket.")


if __name__ == "__main__":
    main()
