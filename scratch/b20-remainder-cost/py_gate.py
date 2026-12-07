"""B20 Python gate: per deck and reuse state, the bs2 (NEC-5, EK) Z, Zin and
currents of one frequency, saved for comparison between trees.

    PYTHONPATH=<tree>/src python py_gate.py OUT.npz DECK...

The tree is whichever momwire the interpreter imports (printed first).
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np

import momwire
from momwire import deck as dk
from momwire.bspline import BSplineSolver

SEEN = {}
_op = BSplineSolver._compute_Z_operator


def _capture(self, *a, **k):
    Z = _op(self, *a, **k)
    SEEN["Z"] = np.array(Z, copy=True)
    return Z


BSplineSolver._compute_Z_operator = _capture

print("momwire from", momwire.__file__, flush=True)
out = {}
for path in sys.argv[2:]:
    text = Path(path).read_text(errors="replace")
    for state in ("off", "on"):
        try:
            model = dk.parse(text, "nec4")
            # the switch as a drop-in reads it
            os.environ["MOMWIRE_X_PAIR_REUSE"] = "1" if state == "on" else "0"
            s = dk.build_solver(model, basis="bs2", extended_kernel=True).solver
            os.environ.pop("MOMWIRE_X_PAIR_REUSE")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                zin = s.compute_impedance()[0]
        except Exception as e:  # noqa: BLE001 -- a fixture this route does not take is skipped, named
            print(
                f"{Path(path).stem}: skipped ({type(e).__name__}: {e})"[:200],
                flush=True,
            )
            break
        key = f"{Path(path).stem}:{state}"
        out[key + ":Z"] = SEEN.pop("Z")
        out[key + ":zin"] = np.asarray(zin).copy()
        rep = s.fill_report(wires=False)["reuse"] or {}
        fam = (rep.get("families") or {}).get("remainder")
        print(
            key,
            rep.get("state"),
            "remainder",
            fam,
            "declined",
            rep.get("declined"),
            flush=True,
        )
np.savez(sys.argv[1], **out)
