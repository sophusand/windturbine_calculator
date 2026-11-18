"""
Energy over a year from the power curve and a mean wind speed.

The wind is spread over a Rayleigh distribution, the usual stand-in when only
the mean wind at a site is known:

    f(v) = pi*v / (2*vm^2) * exp(-pi*v^2 / (4*vm^2))

Kept apart from analyse() so the page can move the mean wind without running
the BEM again: analyse() returns the power curve, and this is cheap.
"""
import numpy as np

HOURS_PER_YEAR = 8760.0
DEFAULT_MEAN_WIND = 4.5     # m/s, a fair guess for an open site in Denmark
# The app tells you to stop the turbine in hard wind, so above this it makes
# nothing. It is also the highest wind the analysis covers.
STOP_WIND = 12.0
STEP = 0.01                 # m/s, integration grid
BIN = 1.0                   # m/s, width of the bars in the chart


def power_curve(operating):
    """[[wind, electrical power]] from analyse()'s operating points, with 0
    where there is no working point."""
    return [[float(o["wind"]), float(o["power"]) if o.get("ok") else 0.0] for o in operating]


def rayleigh(v, mean_wind):
    """Probability density of the wind speed [per m/s]."""
    v = np.asarray(v, float)
    return np.pi * v / (2.0 * mean_wind ** 2) * np.exp(-np.pi * v ** 2 / (4.0 * mean_wind ** 2))


def power_at(curve, v, stop_wind=STOP_WIND):
    """Electrical power [W] at wind speeds v: linear between the analysed
    winds, 0 below the lowest wind with a working point (whether it would turn
    there is unknown), 0 above the last analysed wind and above stop_wind."""
    v = np.asarray(v, float)
    pts = sorted((float(w), float(p)) for w, p in curve)
    winds = np.array([w for w, _ in pts])
    power = np.array([p for _, p in pts])
    out = np.zeros_like(v)
    working = winds[power > 0.0]
    if not len(working):
        return out
    on = (v >= working[0]) & (v <= min(winds[-1], stop_wind))
    out[on] = np.interp(v[on], winds, power)
    return out


def annual_energy(curve, mean_wind=DEFAULT_MEAN_WIND, stop_wind=STOP_WIND):
    """kWh per year, mean power and hours producing, plus energy per 1 m/s
    wind bin for the chart."""
    mean_wind = float(mean_wind)
    if not np.isfinite(mean_wind) or mean_wind <= 0.0:
        raise ValueError("gennemsnitsvinden skal være over 0 m/s")
    # midpoints of a fine grid: the power steps up at the lowest working wind,
    # which the trapezoid rule would smear over a whole step
    edges = np.arange(0.0, stop_wind + STEP / 2, STEP)
    v = 0.5 * (edges[:-1] + edges[1:])
    share = rayleigh(v, mean_wind) * STEP           # fraction of the year in each step
    p = power_at(curve, v, stop_wind)
    kwh = p * share * HOURS_PER_YEAR / 1000.0

    bins = []
    for lo in np.arange(0.0, stop_wind, BIN):
        m = (v >= lo) & (v < lo + BIN)
        bins.append({"from": float(lo), "to": float(lo + BIN), "wind": float(lo + BIN / 2),
                     "kwh": float(kwh[m].sum()),
                     "hours": float(share[m].sum() * HOURS_PER_YEAR)})
    return {
        "mean_wind": mean_wind, "stop_wind": float(stop_wind),
        "kwh_year": float(kwh.sum()),
        "mean_power": float((p * share).sum()),
        "hours_producing": float(share[p > 0.0].sum() * HOURS_PER_YEAR),
        # Rayleigh: P(v > s) = exp(-pi/4 (s/vm)^2)
        "hours_stopped": float(np.exp(-np.pi / 4.0 * (stop_wind / mean_wind) ** 2) * HOURS_PER_YEAR),
        "bins": bins,
    }
