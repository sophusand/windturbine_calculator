"""Checking numbers that come from the page or from a file."""
import math


def finite(value, what):
    """value as a float, or a ValueError naming `what`. A bool is refused
    although Python counts it as a number: in a file it is always a mistake."""
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a number")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, not {value!r}")
    if not math.isfinite(v):
        raise ValueError(f"{what} must be a number, not {value!r}")
    return v
