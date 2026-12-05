"""Per-stage wall time of the bs2 drop-in's per-frequency fill, reuse off or
on, in-process (the Python route of `momwire-nec5-bs2`).

    MOMWIRE_X_PAIR_REUSE=0|1 python stages_py.py DECK [REPEATS]

Each stage is the outermost call of one solver method (nested calls of the
same method are not double counted); `offedge` is the off-edge moment kernel
wherever it is called from (the off fill's whole-mesh call, or the reuse
plan's class groups). Times are per frequency, the median over REPEATS
renders after a warm one (imports, the process's plan cache).
"""

import functools
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from momwire import bspline
from momwire.dropin.nec5 import _shell

deck = Path(sys.argv[1]).read_text()
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 5
acc = defaultdict(float)
depth = defaultdict(int)


def timed(name, fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        if depth[name]:
            return fn(*a, **k)
        depth[name] += 1
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc[name] += time.perf_counter() - t0
            depth[name] -= 1

    return wrap


bspline._seg_seg_full_moments_offedge = timed(
    "offedge", bspline._seg_seg_full_moments_offedge
)
for meth in (
    "compute_port_solution",
    "_compute_Z_operator",
    "_build_J_blocks",
    "_assemble_Z",
    "_tensor_reuse_Z",
    "_reuse_values",
    "_same_edge_class_values",
    "_same_edge_prep",
    "_reuse_plan",
):
    if hasattr(bspline.BSplineSolver, meth):
        setattr(
            bspline.BSplineSolver,
            meth,
            timed(meth, getattr(bspline.BSplineSolver, meth)),
        )

solvers = []
_init = bspline.BSplineSolver.__init__


def _keep(self, *a, **k):
    _init(self, *a, **k)
    solvers.append(self)


bspline.BSplineSolver.__init__ = _keep
_shell.render(deck, basis="bs2")
runs = []
for _ in range(repeats):
    acc.clear()
    solvers.clear()
    t0 = time.perf_counter()
    _shell.render(deck, basis="bs2")
    wall = time.perf_counter() - t0
    n = len(solvers)
    row = {k: v / n * 1e3 for k, v in acc.items()}
    row["render_wall"] = wall / n * 1e3
    runs.append(row)
keys = sorted(set().union(*runs))
print(f"steps {len(solvers)}; ms per step, median of {repeats}")
for k in keys:
    print(f"  {k:28s} {statistics.median(r.get(k, 0.0) for r in runs):9.3f}")
rep = solvers[-1].fill_report(wires=False)
if rep["reuse"]:
    r = rep["reuse"]
    print(
        json.dumps(
            {k: r[k] for k in ("pairs", "computed", "reused", "near", "kernel_evals")}
        )
    )
    print("served", json.dumps(solvers[-1].pair_reuse_served))
