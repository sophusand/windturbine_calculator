"""
Saved designs.

A design file holds everything the analysis needs -- design, generator,
drivetrain and mean wind -- what to build of it in Fusion (core/parts.py), plus a name and an optional list of measurements
on the real turbine (core/measured.py). They are plain JSON in designs/, one
file per design, named after the design.

An exported blade (exports/*.json) carries the design in meta.design, so it
can be opened too, but it only gives the blade back: the generator and the
load were never written to it.
"""
import json
import os
import unicodedata
from dataclasses import asdict, fields
from datetime import datetime

from . import energy, export, measured, parts
from .numbers import finite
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
        raise ValueError("Enter a name for the design.")
    if len(name) > MAX_NAME:
        raise ValueError(f"The name is too long (at most {MAX_NAME} characters).")
    bad = sorted({c for c in name if not (c.isalnum() or c in NAME_CHARS)})
    if bad:
        shown = " ".join(repr(c)[1:-1] for c in bad)
        raise ValueError(f"The name must not contain {shown}. Use letters, digits, "
                         "spaces and - _ . , ( ) +")
    if name.startswith(".") or name.endswith("."):
        raise ValueError("The name must not start or end with a full stop.")
    return name


def _path(folder, name):
    """The file for a listed name. Only the name of a file directly in the
    folder is accepted -- anything that would lead out of it is refused."""
    name = unicodedata.normalize("NFC", str(name or "")).strip()
    if (not name or name.startswith(".") or "/" in name or "\\" in name
            or "\0" in name or os.sep in name):
        raise ValueError(f"Invalid name: {name!r}")
    path = os.path.join(folder, name + ".json")
    if os.path.dirname(os.path.realpath(path)) != os.path.realpath(folder):
        raise ValueError(f"Invalid name: {name!r}")
    return path


def _clean(cls, d, what):
    """A complete, valid set of fields for one of the dataclasses: missing
    fields get their default, unknown ones are dropped."""
    if d is None:
        d = {}
    if not isinstance(d, dict):
        raise ValueError(f"'{what}' must be an object")
    out = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        if isinstance(f.default, str):
            out[f.name] = str(d[f.name])
        else:
            out[f.name] = finite(d[f.name], f"{what}.{f.name}")
    return asdict(cls.from_dict(out))


def normalise(data):
    """Everything a design file holds, checked and completed."""
    if not isinstance(data, dict):
        raise ValueError("The design must be a JSON object")
    mean_wind = data.get("mean_wind")
    mean_wind = energy.DEFAULT_MEAN_WIND if mean_wind is None else finite(mean_wind, "mean_wind")
    if mean_wind <= 0.0:
        raise ValueError("The average wind must be above 0 m/s")
    measurements = measured.clean(data.get("measurements"))
    design = _clean(Design, data.get("design"), "design")
    out = {
        "design": design,
        "build": parts.clean(data.get("build"), Design.from_dict(design)),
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
    record = {"app": "Wind Turbine Designer", "kind": "design", "version": VERSION,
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
        raise ValueError(f"The file does not exist: {os.path.basename(path)}")
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError(f"The file cannot be read as JSON: {os.path.basename(path)}")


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
            raise ValueError(f"'{name}' is not a saved design")
        out = normalise(data)
        out.update(source="design", name=unicodedata.normalize("NFC", str(name)).strip(),
                   saved=data.get("saved"))
        return out
    if source == "export":
        data = _read(_path(export_folder or export.EXPORT_DIR, name))
        meta = data.get("meta") if isinstance(data, dict) else None
        if not isinstance(meta, dict) or not isinstance(meta.get("design"), dict):
            raise ValueError(f"'{name}' has no design data (meta.design); it was not "
                             "exported from Wind Turbine Designer")
        design = _clean(Design, meta["design"], "design")
        return {"source": "export", "name": unicodedata.normalize("NFC", str(name)).strip(),
                "design": design, "build": parts.clean(data.get("build"), Design.from_dict(design))}
    raise ValueError(f"Unknown source: {source!r}")
