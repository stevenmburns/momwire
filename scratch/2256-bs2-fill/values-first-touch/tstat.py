"""momwire#2256 values first-touch: `timing.sh` lines, per (deck, variant),
per frequency, the base and head medians and the median paired head - base.

    tstat.py TIMING.txt

rv_wall is `reuse_values`' wall time; busy the thread time spent working in
it (the calling thread alone outside its regions, plus the regions' busy
time); lost_thr = T * rv_wall - busy; serial the time outside its regions.
"""

import re
import statistics as st
import sys
from collections import defaultdict

P = re.compile(
    r"(\d+) (\S+) (\w+) (\d+) (\w+) # phase calls=(\d+) wall_ms=([0-9.]+) "
    r"regions=(\d+) region_wall_ms=([0-9.]+) region_busy_ms=([0-9.]+) "
    r"fill_ms=([0-9.]+) total_ms=([0-9.]+)"
)
d = defaultdict(dict)
for ln in open(sys.argv[1]):
    m = P.match(ln)
    if not m:
        continue
    r, dk, v, T, tr, calls, W, _nreg, Rw, Rb, fill, _tot = m.groups()
    T = int(T)
    calls = int(calls)
    W, Rw, Rb, fill = map(float, (W, Rw, Rb, fill))
    busy = (W - Rw) + Rb
    d[(dk, v)].setdefault(r, {})[tr] = tuple(
        x / calls for x in (W, busy, T * W - busy, W - Rw, fill)
    )
names = ["rv_wall", "busy", "lost_thr", "serial", "fill"]
print("per frequency, ms; medians over reps; d = median paired head-base")
for k in sorted(d):
    ps = [p for p in d[k].values() if "base" in p and "head" in p]
    row = f"{k[0]:12} {k[1]} n={len(ps)}"
    for i, nm in enumerate(names):
        b = st.median(p["base"][i] for p in ps)
        h = st.median(p["head"][i] for p in ps)
        dd = st.median(p["head"][i] - p["base"][i] for p in ps)
        row += f" | {nm} {b:7.1f}->{h:7.1f} ({dd:+6.1f})"
    print(row)
