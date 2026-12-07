"""momwire#2256 reuse_values: `shim.sh` lines, the reuse_values phase per
(variant, threads, tree), medians over the repetitions.

    shimstat.py SHIM.txt

The phase is `reuse_values` (the instrumented build opens it, `inst.py`).
Inside it: W its wall time, Rw the wall time of its top-level parallel
regions, Rb those regions' busy thread time (body less in-region barrier).
The calling thread works alone for W - Rw, so busy = (W - Rw) + Rb, and the
lost thread time is T * W - busy: the idle workers during the serial
stretches, fork/join, and the end-of-region waits.
"""

import re
import statistics as st
import sys
from collections import defaultdict

PAT = re.compile(
    r"(\d+) (\w+) (\d+) (\w+) # phase calls=(\d+) wall_ms=([0-9.]+) regions=(\d+) "
    r"region_wall_ms=([0-9.]+) region_busy_ms=([0-9.]+) fill_ms=([0-9.]+)"
)
d = defaultdict(list)
for ln in open(sys.argv[1]):
    m = PAT.match(ln)
    if not m:
        continue
    _r, v, T, tr, _calls, W, nreg, Rw, Rb, fill = m.groups()
    T = int(T)
    W, Rw, Rb, fill = map(float, (W, Rw, Rb, fill))
    busy = (W - Rw) + Rb
    d[(v, T, tr)].append((W, busy, T * W - busy, fill, int(nreg)))


def med(xs, i):
    return st.median(x[i] for x in xs)


print("var T tree  n  reuse_values_wall  busy  lost_thread_ms  fill_ms  regions")
for k in sorted(d):
    xs = d[k]
    print(
        f"{k[0]} {k[1]} {k[2]:4} {len(xs)} {med(xs, 0):9.1f} {med(xs, 1):9.1f} "
        f"{med(xs, 2):9.1f} {med(xs, 3):9.1f} {med(xs, 4):7.0f}"
    )
