"""One deck through the bs2 drop-in seam in-process, reuse off or on:
cProfile of the solve, and the last solver's fill report (census numbers).

    MOMWIRE_X_PAIR_REUSE=0|1 python profile_py.py DECK [TOP]

The first render warms imports and the process's plan cache, so the profiled
render is a resident server's second request.
"""

import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

from momwire import bspline
from momwire.dropin.nec5 import _shell

deck = Path(sys.argv[1]).read_text()
top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
solvers = []
_init = bspline.BSplineSolver.__init__


def _keep(self, *a, **k):
    _init(self, *a, **k)
    solvers.append(self)


bspline.BSplineSolver.__init__ = _keep
_shell.render(deck, basis="bs2")
solvers.clear()
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable()
out = _shell.render(deck, basis="bs2")
pr.disable()
wall = time.perf_counter() - t0
print(f"wall {wall:.3f} s, solvers {len(solvers)}")
print(out.splitlines()[1:4])
st = pstats.Stats(pr)
st.sort_stats("tottime").print_stats(top)
if solvers:
    rep = solvers[-1].fill_report(wires=False)
    print(json.dumps(rep, indent=1, default=str))
