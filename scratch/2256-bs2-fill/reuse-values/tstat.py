"""momwire#2256 reuse_values: `timing.sh` lines, per (variant, threads), the
base and head medians and the paired head - base deltas (a pair is the two
runs of one repetition, back to back), fill and total.

    tstat.py TIMING.txt
"""

import re
import statistics as st
import sys
from collections import defaultdict

runs = defaultdict(dict)
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) < 5 or not f[0].isdigit():
        continue
    rep, v, T, tree, rc = f[:5]
    if rc != "rc=0":
        print("FAILED", line.strip())
        continue
    thr = re.search(r"threads=(\d+)", line).group(1)
    assert "t" + thr == T, line
    fill = float(re.search(r"fill_ms=([0-9.]+)", line).group(1))
    tot = float(re.search(r"total_ms=([0-9.]+)", line).group(1))
    runs[(v, int(T[1:]))].setdefault(rep, {})[tree] = (fill, tot)


def pct(d, b):
    return 100 * st.median(d) / st.median(b)


print(
    "var    T  n fill_base fill_head  dfill med (pct) [min,max]  faster  tot_base tot_head dtot (pct)"
)
for k in sorted(runs):
    ps = [p for p in runs[k].values() if "base" in p and "head" in p]
    fb = [p["base"][0] for p in ps]
    fh = [p["head"][0] for p in ps]
    tb = [p["base"][1] for p in ps]
    th = [p["head"][1] for p in ps]
    df = [h - b for b, h in zip(fb, fh, strict=True)]
    dt = [h - b for b, h in zip(tb, th, strict=True)]
    print(
        f"{k[0]:5} {k[1]:2d} {len(ps):2d} {st.median(fb):9.0f} {st.median(fh):9.0f} "
        f"{st.median(df):+7.0f} ({pct(df, fb):+5.1f} %) [{min(df):+.0f},{max(df):+.0f}] "
        f"{sum(d < 0 for d in df):3d}/{len(df)} {st.median(tb):9.0f} {st.median(th):9.0f} "
        f"{st.median(dt):+7.0f} ({pct(dt, tb):+5.1f} %)"
    )
