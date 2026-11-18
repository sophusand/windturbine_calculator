"""
Measurements on the real turbine, next to the calculation.

The club measures the turbine in front of a large fan or on a car at a steady
speed: the wind speed, and the voltage and current over the load, which give
the electrical power. Each measurement is {wind, power} and optionally
{current}. They are kept in the design file, so they stay with the gear and
the load they were made with.

The comparison reads the computed power on a straight line between the
analysed wind speeds, like the energy per year does, and averages
measured / computed over the points where the calculation has a working point.
"""
import math


def _number(value, what, row):
    if isinstance(value, bool):
        raise ValueError(f"Måling {row}: {what} skal være et tal")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Måling {row}: {what} skal være et tal, ikke {value!r}")
    if not math.isfinite(v):
        raise ValueError(f"Måling {row}: {what} skal være et tal, ikke {value!r}")
    return v


def clean(measurements):
    """The measurements checked: wind above 0, power and current not negative.
    A missing or empty current is left out; anything else in a row is dropped."""
    if measurements is None:
        return []
    if not isinstance(measurements, list):
        raise ValueError("'measurements' skal være en liste af objekter")
    out = []
    for i, m in enumerate(measurements, start=1):
        if not isinstance(m, dict):
            raise ValueError("'measurements' skal være en liste af objekter")
        if m.get("wind") is None or m.get("power") is None:
            raise ValueError(f"Måling {i} mangler vind eller effekt")
        row = {"wind": _number(m["wind"], "vinden", i),
               "power": _number(m["power"], "effekten", i)}
        if row["wind"] <= 0.0:
            raise ValueError(f"Måling {i}: vinden skal være over 0 m/s")
        if row["power"] < 0.0:
            raise ValueError(f"Måling {i}: effekten kan ikke være negativ")
        if m.get("current") not in (None, ""):
            row["current"] = _number(m["current"], "strømmen", i)
            if row["current"] < 0.0:
                raise ValueError(f"Måling {i}: strømmen kan ikke være negativ")
        out.append(row)
    return out


def _curve(operating, key):
    """(winds, values) at the analysed winds that have a working point."""
    pts = sorted((float(o["wind"]), float(o[key])) for o in operating
                 if isinstance(o, dict) and o.get("ok") and o.get(key) is not None)
    return [w for w, _ in pts], [v for _, v in pts]


def _interp(winds, values, v):
    """Linear between the analysed winds; None outside them, where the
    calculation says nothing (below: no working point, above: not analysed)."""
    if not winds or v < winds[0] - 1e-9 or v > winds[-1] + 1e-9:
        return None
    for i in range(1, len(winds)):
        if v <= winds[i]:
            f = (v - winds[i - 1]) / (winds[i] - winds[i - 1])
            return values[i - 1] + f * (values[i] - values[i - 1])
    return values[-1]


def _mean(values):
    return sum(values) / len(values) if values else None


def compare(measurements, operating):
    """Each measurement with the computed power (and current) at its wind, and
    the mean of measured / computed over the points that can be compared.

    operating is analyse()'s list of operating points."""
    rows = clean(measurements)
    if not isinstance(operating, list):
        raise ValueError("'operating' skal være en liste")
    pw, pv = _curve(operating, "power")
    cw, cv = _curve(operating, "current")
    points = []
    for m in rows:
        p = _interp(pw, pv, m["wind"])
        c = _interp(cw, cv, m["wind"])
        row = dict(m, computed_power=p, computed_current=c, ratio=None, current_ratio=None,
                   reason=None)
        if p is None:
            row["reason"] = "below" if pw and m["wind"] < pw[0] else "above" if pw else "none"
        elif p <= 0.0:
            row["reason"] = "zero"
        else:
            row["ratio"] = m["power"] / p
            if "current" in m and c and c > 0.0:
                row["current_ratio"] = m["current"] / c
        points.append(row)
    ratios = [r["ratio"] for r in points if r["ratio"] is not None]
    current_ratios = [r["current_ratio"] for r in points if r["current_ratio"] is not None]
    return {"points": points, "used": len(ratios), "mean_ratio": _mean(ratios),
            "current_used": len(current_ratios), "mean_current_ratio": _mean(current_ratios),
            # the range the comparison covers, for the explanation on the page
            "winds": [pw[0], pw[-1]] if pw else None}
