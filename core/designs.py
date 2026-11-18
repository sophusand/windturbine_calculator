"""
Saved designs.

A design file holds everything the analysis needs -- design, generator,
drivetrain and mean wind -- plus a name and an optional list of measurements
(for comparing with the real turbine later). They are plain JSON in designs/,
one file per design, named after the design.

An exported blade (exports/*.json) carries the design in meta.design, so it
can be opened too, but it only gives the blade back: the generator and the
load were never written to it.
"""
import json
import math
import os
import unicodedata
from dataclasses import asdict, fields
from datetime import datetime

from . import energy, export
from .design import Design
from .generator import Generator, Drivetrain

DESIGN_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "designs")

VERSION = 1
MAX_NAME = 80
# besides letters and digits; nothing that means something in a path
NAME_CHARS = set(" -_.,()+")


def check_name(name):
    """The name a design is saved under is also its file name, so only
    letters, digits and a few harmless characters are allowed."""
    name = unicodedata.normalize("NFC", str(name or "")).strip()
    if not name:
        raise ValueError("Skriv et navn til designet.")
    if len(name) > MAX_NAME:
        raise ValueError(f"Navnet er for langt (højst {MAX_NAME} tegn).")
    bad = sorted({c for c in name if not (c.isalnum() or c in NAME_CHARS)})
    if bad:
        shown = " ".join(repr(c)[1:-1] for c in bad)
        raise ValueError(f"Navnet må ikke indeholde {shown}. Brug bogstaver, tal, "
                         "mellemrum og - _ . , ( ) +")
    if name.startswith(".") or name.endswith("."):
        raise ValueError("Navnet må ikke starte eller slutte med et punktum.")
    return name


def _path(folder, name):
    """The file for a listed name. Only the name of a file directly in the
    folder is accepted -- anything that would lead out of it is refused."""
    name = unicodedata.normalize("NFC", str(name or "")).strip()
    if (not name or name.startswith(".") or "/" in name or "\\" in name
            or "\0" in name or os.sep in name):
        raise ValueError(f"Ugyldigt navn: {name!r}")
    path = os.path.join(folder, name + ".json")
    if os.path.dirname(os.path.realpath(path)) != os.path.realpath(folder):
        raise ValueError(f"Ugyldigt navn: {name!r}")
    return path


def _finite(value, what):
    if isinstance(value, bool):
        raise ValueError(f"{what} skal være et tal")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} skal være et tal, ikke {value!r}")
    if not math.isfinite(v):
        raise ValueError(f"{what} skal være et tal, ikke {value!r}")
    return v


def _clean(cls, d, what):
    """A complete, valid set of fields for one of the dataclasses: missing
    fields get their default, unknown ones are dropped."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise ValueError(f"'{what}' skal være et objekt")
    out = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        if isinstance(f.default, str):
            out[f.name] = str(d[f.name])
        else:
            out[f.name] = _finite(d[f.name], f"{what}.{f.name}")
    return asdict(cls.from_dict(out))


def normalise(data):
    """Everything a design file holds, checked and completed."""
    if not isinstance(data, dict):
        raise ValueError("Designet skal være et JSON-objekt")
    mean_wind = data.get("mean_wind")
    mean_wind = energy.DEFAULT_MEAN_WIND if mean_wind is None else _finite(mean_wind, "mean_wind")
    if mean_wind <= 0.0:
        raise ValueError("Gennemsnitsvinden skal være over 0 m/s")
    measurements = data.get("measurements")
    if measurements is None:
        measurements = []
    if not isinstance(measurements, list) or not all(isinstance(m, dict) for m in measurements):
        raise ValueError("'measurements' skal være en liste af objekter")
    out = {
        "design": _clean(Design, data.get("design"), "design"),
        "generator": _clean(Generator, data.get("generator"), "generator"),
        "drivetrain": _clean(Drivetrain, data.get("drivetrain"), "drivetrain"),
        "mean_wind": mean_wind,
        "measurements": measurements,
    }
    # the note under the generator constants says where they came from
    if isinstance(data.get("generator_source"), str):
        out["generator_source"] = data["generator_source"][:2000]
    return out


def save(data, overwrite=False, folder=None):
    """Write a design. Returns {"exists": True} instead of replacing a file
    with the same name, unless overwrite is set."""
    folder = folder or DESIGN_DIR
    name = check_name((data or {}).get("name") if isinstance(data, dict) else None)
    body = normalise(data)
    path = _path(folder, name)
    if os.path.exists(path) and not overwrite:
        return {"exists": True, "name": name}
    saved = datetime.now().isoformat(timespec="seconds")
    record = {"app": "Vindmølle Designer", "kind": "design", "version": VERSION,
              "name": name, "saved": saved}
    record.update(body)
    os.makedirs(folder, exist_ok=True)
    # written next to it and moved into place, so a crash never leaves half a file
    tmp = os.path.join(folder, f".{name}.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return {"name": name, "saved": saved, "path": path}


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise ValueError(f"Filen findes ikke: {os.path.basename(path)}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"Filen kan ikke læses som JSON: {os.path.basename(path)}")


def _mtime(path):
    return datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")


def _json_files(folder):
    if not os.path.isdir(folder):
        return []
    names = [n for n in os.listdir(folder) if n.endswith(".json") and not n.startswith(".")]
    paths = [os.path.join(folder, n) for n in names]
    return sorted(paths, key=os.path.getmtime, reverse=True)


def list_all(folder=None, export_folder=None):
    """Saved designs and exported blades, newest first. Files that cannot be
    read, and exports without a design in them, are left out."""
    folder = folder or DESIGN_DIR
    export_folder = export_folder or export.EXPORT_DIR
    saved, exported = [], []
    for p in _json_files(folder):
        try:
            data = _read(p)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("design"), dict):
            saved.append({"name": unicodedata.normalize("NFC", os.path.basename(p)[:-5]),
                          "saved": data.get("saved") or _mtime(p)})
    for p in _json_files(export_folder):
        try:
            data = _read(p)
        except ValueError:
            continue
        meta = data.get("meta") if isinstance(data, dict) else None
        if isinstance(meta, dict) and isinstance(meta.get("design"), dict):
            exported.append({"name": unicodedata.normalize("NFC", os.path.basename(p)[:-5]),
                             "saved": _mtime(p)})
    return {"folder": folder, "designs": saved, "exports": exported}


def load(name, source="design", folder=None, export_folder=None):
    """A saved design, or the design part of an exported blade."""
    if source == "design":
        data = _read(_path(folder or DESIGN_DIR, name))
        if not isinstance(data, dict) or not isinstance(data.get("design"), dict):
            raise ValueError(f"'{name}' er ikke et gemt design")
        out = normalise(data)
        out.update(source="design", name=unicodedata.normalize("NFC", str(name)).strip(),
                   saved=data.get("saved"))
        return out
    if source == "export":
        data = _read(_path(export_folder or export.EXPORT_DIR, name))
        meta = data.get("meta") if isinstance(data, dict) else None
        if not isinstance(meta, dict) or not isinstance(meta.get("design"), dict):
            raise ValueError(f"'{name}' har ingen designdata (meta.design) — den er ikke "
                             "eksporteret fra Vindmølle Designer")
        return {"source": "export", "name": unicodedata.normalize("NFC", str(name)).strip(),
                "design": _clean(Design, meta["design"], "design")}
    raise ValueError(f"Ukendt kilde: {source!r}")
