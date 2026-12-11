"""Which decks' restricted table rows depend on the replay (momwire#2323):
the in-seam bit check with `crossing_cheb_set_preload(False)`."""

import os
import sys
import warnings
import numpy as np
from momwire import razor
from momwire._accel import acc
from momwire.dropin.nec5._shell import render

warnings.simplefilter("ignore")
orig = razor.RazorSolver._crossing_cheb_terms
seen = []


def checked(self, geom, k, Z, z_of):
    if z_of is None:
        return orig(self, geom, k, Z, z_of)
    kept = np.flatnonzero(z_of >= 0)
    n = z_of.size
    sq = np.zeros((n, n), dtype=complex, order="F")
    sq[kept] = Z[z_of[kept]]
    square = orig(self, geom, k, sq, None)
    served = orig(self, geom, k, Z, z_of)
    if served and square:
        d = np.abs(Z[z_of[kept]] - sq[kept])
        seen.append(
            (
                bool(np.array_equal(Z[z_of[kept]], sq[kept])),
                float(d.max()),
                float(d.max() / np.abs(sq[kept]).max()),
            )
        )
    return served


razor.RazorSolver._crossing_cheb_terms = checked
acc.crossing_cheb_set_preload(sys.argv[1] == "on")
for spec in sys.argv[2:]:
    deck, var = spec.split(":")
    for v in ("MOMWIRE_X_ROTATIONAL_SYMMETRY", "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"):
        os.environ.pop(v, None)
    os.environ[
        "MOMWIRE_X_ROTATIONAL_SYMMETRY"
        if var == "rot"
        else "MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"
    ] = "1"
    seen.clear()
    render(open(deck + ".nec").read(), basis="razor2p")
    print(deck, var, sys.argv[1], seen, flush=True)
