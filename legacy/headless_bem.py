"""
Shared bootstrap for calling Python-BEM's solver/optimizer/xfoil/montgomerie modules
headlessly (no Qt event loop, no multiprocessing).

bem.py / UI / xfoil.py have a circular-import quirk that only resolves cleanly when
bem.py itself is executed as __main__. Any other entry point trips
"ImportError: cannot import name 'ICON_PATH' from 'bem'" because the partial 'bem'
module is cached in sys.modules before UI.helpers can pull ICON_PATH from it.
We avoid pulling in PyQt5/UI at all (never needed for the solver) by pre-registering
a stub 'bem' module with just the two attributes xfoil.py needs.
"""
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if "bem" not in sys.modules:
    _stub = types.ModuleType("bem")
    _stub.data_path = REPO_ROOT
    _stub.ICON_PATH = os.path.join(REPO_ROOT, "icon_bem.ico")
    sys.modules["bem"] = _stub

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402
import xfoil  # noqa: E402
from montgomerie import Montgomerie  # noqa: E402
from calculation import Calculator  # noqa: E402
import optimization  # noqa: E402
import calculation_runner  # noqa: E402
from utils import (  # noqa: E402
    import_dat,
    get_centroid_coordinates,
    generate_chord_lengths_schmitz,
    generate_twists_schmitz,
    generate_chord_lengths_betz,
    generate_twists_betz,
    get_transition_foils,
)


# calculation.py sets numpy.seterr(all="raise") at import time. That turns a
# transient divide-by-zero inside popravki.fTipLoss (hit whenever phi==0 exactly,
# e.g. during scipy Powell's own internal trial steps in
# use_minimization_solver=True mode) into an uncaught exception instead of the
# harmless inf/nan + warning numpy would otherwise produce -- verified this alone
# was responsible for ~80% of BEM points failing to converge across a wind-speed
# sweep with no physical explanation for the failure pattern. Reset to numpy's
# default (non-raising) error mode; downstream code already tolerates nan/inf via
# its normal "section failed to converge -> return None" handling.
np.seterr(all="warn")


def make_eof_stub():
    return types.SimpleNamespace(value=False)
