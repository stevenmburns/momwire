"""momwire#2182: what the always-on estimate costs a whole render. A/B on
invented long dipoles through the EZNEC entry (bs2, razor2p), alternating
MOMWIRE_CONDITION_CHECK=0 and the default, median of REPS; plus the time
spent inside gecon itself, read by a spy. Rocketlake is shared: read the
ratio, and rerun on a quiet box before quoting absolutes.

    python probe_render_cost.py SEGS [THREADS]
"""

import os
import statistics
import sys
import time

import scipy.linalg
from threadpoolctl import threadpool_limits

from momwire.dropin.nec5 import _shell

segs = int(sys.argv[1])
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
REPS = 3
gecon_t = [0.0]
real = scipy.linalg.get_lapack_funcs


def spy(names, *a, **k):
    fns = real(names, *a, **k)

    def timed(fn):
        def g(*aa, **kk):
            t = time.perf_counter()
            try:
                return fn(*aa, **kk)
            finally:
                gecon_t[0] += time.perf_counter() - t

        return g

    if isinstance(names, str):
        return timed(fns) if names == "gecon" else fns
    return [timed(f) if n == "gecon" else f for n, f in zip(names, fns)]


scipy.linalg.get_lapack_funcs = spy

L = 0.5 * segs / 11  # keep the segment length of a 11-segment halfwave at 300 MHz
deck = f"""CM invented long wire, {segs} segments
CE
GW 1,{segs},0.,{-L / 2},10.,0.,{L / 2},10.,.0005
GE 0,-1
FR 0,2,0,0,299.793,1.
GN -1
EX 4,1,{segs // 2},0,1.,0.
XQ 0
EN
"""
for basis in ("bs2", "razor2p"):
    res = {"0": [], "": []}
    gt = []
    for rep in range(REPS):
        for val in ("0", ""):
            os.environ["MOMWIRE_CONDITION_CHECK"] = val
            gecon_t[0] = 0.0
            with threadpool_limits(limits=threads):
                t = time.perf_counter()
                _shell.render(deck, basis=basis)
                res[val].append(time.perf_counter() - t)
            if val == "":
                gt.append(gecon_t[0])
    off, on = statistics.median(res["0"]), statistics.median(res[""])
    print(
        f"segs={segs} threads={threads} {basis}: off={off:.3f}s on={on:.3f}s "
        f"on/off={on / off:.3f} gecon_in_on={statistics.median(gt):.3f}s (2 freqs)",
        flush=True,
    )
