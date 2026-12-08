"""momwire#2289: one bs2 fill of the 2238 measuring deck
(`scratch/2238-ground/decks.py`, `measuring(N, ground=..., fine=...)`), one
frequency, in a fresh process. Prints one JSON line: the wall and the fill
report's fill_s, the driving-point Z, the far-block routes taken, and with
an output path the sha of the whole impedance matrix Z (saved there as .npy,
captured from `_compute_Z_operator` before the solve).

    python run.py <N> <buried|over> [fine] [z_out.npy]

ACA_PY=1 runs the Python ACA loop (`_crossing_fill._ACA_CXX = False`), the
reference of stage 1's C++ route; PLAN_PY=1 the Python sheet census
(`_near_interface._PLAN_CXX = False`), stage 2's; DIRECT_PY=1 the direct
groups' Python tables (`_crossing_fill._DIRECT_CXX = False`), stage 3's. Runs on the base worktree too (its
`_ROUTES` lacks the new keys and reports them null)."""

import hashlib
import os
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2238-ground"))
import decks  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _crossing_fill as cf  # noqa: E402

if os.environ.get("ACA_PY") == "1":
    cf._ACA_CXX = False
if os.environ.get("PLAN_PY") == "1":
    cf._near_interface._PLAN_CXX = False
if os.environ.get("DIRECT_PY") == "1":
    cf._DIRECT_CXX = False

n = int(sys.argv[1])
ground = sys.argv[2]
fine = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
kw, _ = decks.measuring(n, ground=ground, fine=fine)
_CAP = []
_orig = BSplineSolver._compute_Z_operator


def _cap(self, *a, **k):
    Z = _orig(self, *a, **k)
    _CAP.append(np.array(Z, copy=True))
    return Z


BSplineSolver._compute_Z_operator = _cap
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s = BSplineSolver(**kw)
    t0 = time.perf_counter()
    z, _c = s.compute_impedance()
    wall = time.perf_counter() - t0
Z = np.ascontiguousarray(_CAP[-1])
rep = s.fill_report(wires=False)["times"]
out = {
    "N": n,
    "ground": ground,
    "fine": fine,
    "wall_s": round(wall, 3),
    "fill_s": round(rep["fill_s"], 3),
    "z": [z.real, z.imag],
}
if len(sys.argv) > 4:
    np.save(sys.argv[4], Z)
    out["Zsha"] = hashlib.sha256(Z.tobytes()).hexdigest()[:16]
out["routes"] = {
    k: cf._ROUTES.get(k) for k in ("far_aca_cxx", "far_aca_py", "far_aca_blocks")
}
print(json.dumps(out))
