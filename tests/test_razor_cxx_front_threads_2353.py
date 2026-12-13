"""momwire#2353: the C++ front route's first LU runs on the requested threads.

The core factors with SciPy's own zgetrf, reached through the capsule it
imports on its first call. That import is what loads SciPy's OpenBLAS, after an
answer's pools were set, so on a fresh process the first LU ran at the
library's default width (16 threads on the box that found it) whatever
MOMWIRE_THREADS said; later solves obeyed the cap. The Python route holds the
pools before each LU, so this route now does too, before it enters the core.

A test inside the pytest process cannot see it: SciPy's OpenBLAS is long
loaded there. Each case is a fresh interpreter that solves one invented buried
hub inside an answer's pool scope, and reports the BLAS count the first solve
left in force, the route it took and the bytes of its coefficients. The route
is read before the thread count is believed. The coefficients at T=2 and T=3
are equal to the bit; T=1 is left out of that, because OpenBLAS's one-thread
path rounds differently from its threaded one (see `_thread_policy`).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from momwire import _features, razor

pytestmark = [
    pytest.mark.skipif(
        not razor._HAVE_RAZOR_FRONT_CXX, reason="accelerator without razor_front_proto"
    ),
    # The children turn the native feature on by env, and it refuses outside
    # its reach (macOS, Windows), so the test runs only where it is certified.
    pytest.mark.skipif(
        not _features.certified("razor_cxx"),
        reason="razor_cxx is not certified on this platform",
    ),
]

CHILD = r"""
import hashlib, json, warnings
from momwire import RazorSolver, _thread_policy, razor
HUB = [
    [(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)],
    [(0.0, 0.0, 0.0), (0.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (5.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (-5.0, 0.0, -0.1)],
]
kw = dict(
    wire_radius=0.002, wavelength=22.0, nec5_quadrature=True, exact_kernel="auto",
    ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld",
    wires=HUB, n_per_edge_per_wire=[[8], [2], [8], [8]], feeds=[(0, 2.5, 1.0 + 0j)],
)
warnings.simplefilter("ignore")
out = {"first": None, "second": None}
with _thread_policy.answering():
    for key in ("first", "second"):
        sol = RazorSolver(**kw).compute_port_solution()
        out[key] = {
            "blas": _thread_policy.used("blas"),
            "openmp": _thread_policy.used("openmp"),
            "coeffs": hashlib.sha256(sol.coeffs.tobytes()).hexdigest(),
        }
out["route"] = dict(razor._CXX_FRONT_ROUTE)
print("RESULT" + json.dumps(out))
"""


def _run(threads):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS")
    }
    env["MOMWIRE_THREADS"] = str(threads)
    env["MOMWIRE_X_RAZOR_CXX"] = "1"
    src = str(Path(razor.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.run(
        [sys.executable, "-c", CHILD],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert p.returncode == 0, p.stderr[-2000:]
    line = next(x for x in p.stdout.splitlines() if x.startswith("RESULT"))
    return json.loads(line[len("RESULT") :])


def test_the_first_cxx_front_lu_obeys_momwire_threads():
    got = {t: _run(t) for t in (1, 2, 3)}
    for t, r in got.items():
        # The route ran, both solves, before any thread count is believed.
        assert r["route"] == {"front": 2}, r
        assert r["first"]["blas"] == t, (t, r)
        assert r["second"]["blas"] == t, (t, r)
    for key in ("first", "second"):
        assert got[2][key]["coeffs"] == got[3][key]["coeffs"]
