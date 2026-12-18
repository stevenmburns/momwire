"""razor2p's drive Z on a deck, with the grounded base segment's loading
block reweighted: L_base = Zs*h*[[a, b], [b, c]] over (grounded tent g,
first tent t).  COEF = None leaves the tree's stencil alone.
"""

from __future__ import annotations

import pathlib
import re
import tempfile

import numpy as np

from momwire import razor
from momwire.dropin.nec5 import _shell

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
COEF = None
SEEN = []
_orig = razor.RazorSolver._loading_stencil


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def _patched(self, geom):
    st = _orig(self, geom)
    if COEF is None:
        return st
    if len(COEF) == 3:
        a, b, c = COEF
        bgt = btg = b
    else:
        a, bgt, btg, c = COEF
    sig = geom["wing_sigma"]
    wseg = geom["wing_seg"]
    h_all = np.asarray(geom["seg_h"], dtype=np.float64)
    vals = st["vals"].copy()
    for g in np.nonzero((sig == 0.0).any(axis=1))[0]:
        j = int(np.nonzero(sig[g] != 0.0)[0][0])
        s0 = int(wseg[g, j])
        h = h_all[s0]
        on = st["seg"] == s0
        r, cc = st["rows"], st["cols"]
        gg = on & (r == g) & (cc == g)
        gt = on & (r == g) & (cc != g)
        tg = on & (r != g) & (cc == g)
        tt = on & (r != g) & (cc != g)
        vals[gg] = a * h * np.sign(vals[gg])
        vals[gt] = bgt * h * np.sign(vals[gt])
        vals[tg] = btg * h * np.sign(vals[tg])
        vals[tt] = c * h * np.sign(vals[tt])
        SEEN.append((int(gg.sum()), int(gt.sum()), int(tt.sum())))
    return {**st, "vals": vals}


razor.RazorSolver._loading_stencil = _patched


def solve(text: str, coef=None) -> complex:
    global COEF
    COEF = coef
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "m.nec").write_text(text)
        code = _shell.main(
            [str(p / "m.nec"), str(p / "m.out")], basis="razor2p", dialect="nec5"
        )
        assert code == 0, code
        return drive_z((p / "m.out").read_text())


import os  # noqa: E402

if os.environ.get("R2P_CXX") == "1":
    razor._RAZOR_CXX = True
    import atexit  # noqa: E402

    atexit.register(
        lambda: print(
            "CXX_FRONT_ROUTE", razor._CXX_FRONT_ROUTE, "CXX_ROUTE", razor._CXX_ROUTE
        )
    )
