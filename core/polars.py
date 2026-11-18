"""
Lift and drag of the blade sections.

One table per aerofoil family: cl and cd as a function of the shape parameter
(see airfoil.py), the Reynolds number and the angle of attack through the full
+-180 degrees. tools/build_polars.py writes the tables; nothing here needs
anything beyond numpy.

A small blade lives at Reynolds numbers of 30,000-100,000, where lift and drag
change a lot with Reynolds number and with section thickness, so the solver
looks both up per section instead of using one curve for the whole blade.
"""
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# "n9": smooth surface in calm air. "n5": rough surface or turbulent air, where
# the boundary layer trips earlier (the XFOIL e^N transition parameter).
FLOWS = {"n9": "Glat overflade, rolig luft", "n5": "Ru overflade eller turbulent luft"}

_cache = {}


class PolarTable:
    def __init__(self, family, flow="n9", cd_factor=1.0):
        path = os.path.join(DATA_DIR, f"polars_{family}.npz")
        d = np.load(path)
        self.family, self.flow = family, flow
        self.shape = d["shape"].astype(float)
        self.re = d["re"].astype(float)
        self.logre = np.log(self.re)
        self.alpha = d["alpha"].astype(float)
        self.cl = d[f"cl_{flow}"].astype(float)
        cd = d[f"cd_{flow}"].astype(float)
        if cd_factor != 1.0:
            # Extra drag only where the flow is attached. In deep stall the drag
            # is bluff-body drag and does not care about surface finish.
            cd = cd * (1.0 + (cd_factor - 1.0) * np.clip((0.20 - cd) / 0.15, 0.0, 1.0))
        self.cd = cd
        self._a0 = self.alpha[0]
        self._da = self.alpha[1] - self.alpha[0]

    def section(self, shape):
        """The [Reynolds, alpha] tables for one section shape."""
        s = float(np.clip(shape, self.shape[0], self.shape[-1]))
        i = int(np.clip(np.searchsorted(self.shape, s) - 1, 0, len(self.shape) - 2))
        w = (s - self.shape[i]) / (self.shape[i + 1] - self.shape[i])
        return ((1 - w) * self.cl[i] + w * self.cl[i + 1],
                (1 - w) * self.cd[i] + w * self.cd[i + 1])

    def lookup(self, section, alpha_deg, re):
        cl_tab, cd_tab = section
        a = (alpha_deg + 180.0) % 360.0 - 180.0
        x = (a - self._a0) / self._da
        j = int(np.clip(np.floor(x), 0, len(self.alpha) - 2))
        wa = x - j
        lr = np.log(np.clip(re, self.re[0], self.re[-1]))
        i = int(np.clip(np.searchsorted(self.logre, lr) - 1, 0, len(self.re) - 2))
        wr = (lr - self.logre[i]) / (self.logre[i + 1] - self.logre[i])
        cl = ((1 - wr) * ((1 - wa) * cl_tab[i, j] + wa * cl_tab[i, j + 1])
              + wr * ((1 - wa) * cl_tab[i + 1, j] + wa * cl_tab[i + 1, j + 1]))
        cd = ((1 - wr) * ((1 - wa) * cd_tab[i, j] + wa * cd_tab[i, j + 1])
              + wr * ((1 - wa) * cd_tab[i + 1, j] + wa * cd_tab[i + 1, j + 1]))
        return float(cl), float(cd)

    def best_glide(self, shape, re, lo=0.0, hi=14.0):
        """Angle of attack with the best lift/drag, the ratio there, and the
        stall angle (where lift peaks)."""
        sec = self.section(shape)
        al = np.arange(lo, hi + 1e-9, 0.25)
        cl = np.array([self.lookup(sec, a, re)[0] for a in al])
        cd = np.array([self.lookup(sec, a, re)[1] for a in al])
        i = int(np.argmax(cl / cd))
        return {"alpha": float(al[i]), "glide": float(cl[i] / cd[i]), "cl": float(cl[i]),
                "alpha_stall": float(al[int(np.argmax(cl))]), "cl_max": float(cl.max())}


def load(family, flow="n9", cd_factor=1.0):
    key = (family, flow, round(float(cd_factor), 3))
    if key not in _cache:
        _cache[key] = PolarTable(family, flow, cd_factor)
    return _cache[key]
