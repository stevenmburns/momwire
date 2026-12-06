"""tstat.py TIMING.txt: paired base/head deltas per (engine, deck, reuse),
from timing.sh lines. A pair is the base and head run of one repetition,
which ran back to back. Prints medians, the paired head-base delta of
fill_ms and total_ms (median, min, max, and how many pairs were faster),
and the bs2/razor2p ratio of median totals per tree."""

import re
import statistics as st
import sys
from collections import defaultdict

runs = defaultdict(dict)  # (eng, deck, reuse) -> rep -> tree -> (fill, total)
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) < 6 or not f[0].isdigit():
        continue
    rep, eng, tree, deck, reuse, rc = f[:6]
    if rc != "rc=0":
        print("FAILED", line.strip())
        continue
    fill = float(re.search(r"fill_ms=([0-9.]+)", line).group(1))
    total = float(re.search(r"total_ms=([0-9.]+)", line).group(1))
    thr = re.search(r"threads=(\d+)", line).group(1)
    assert thr == "4", line
    runs[(eng, deck, reuse)].setdefault(rep, {})[tree] = (fill, total)

med = {}
print(
    f"{'engine':8} {'deck':15} {'reuse':5} {'n':>2} {'fill base':>9} {'fill head':>9} "
    f"{'dfill med [min, max]':>26} {'faster':>6} {'total base':>10} {'total head':>10} {'dtotal med [min, max]':>26}"
)
for key in sorted(runs):
    pairs = [v for v in runs[key].values() if "base" in v and "head" in v]
    fb = [p["base"][0] for p in pairs]
    fh = [p["head"][0] for p in pairs]
    tb = [p["base"][1] for p in pairs]
    th = [p["head"][1] for p in pairs]
    df = [h - b for b, h in zip(fb, fh)]
    dt = [h - b for b, h in zip(tb, th)]
    rf = 100 * st.median(df) / st.median(fb)
    rt = 100 * st.median(dt) / st.median(tb)
    med[key] = (st.median(tb), st.median(th))
    print(
        f"{key[0]:8} {key[1]:15} {key[2]:5} {len(pairs):2d} {st.median(fb):9.0f} {st.median(fh):9.0f} "
        f"{st.median(df):+7.0f} ({rf:+.1f} %) [{min(df):+.0f}, {max(df):+.0f}] {sum(d < 0 for d in df):3d}/{len(df)} "
        f"{st.median(tb):10.0f} {st.median(th):10.0f} {st.median(dt):+7.0f} ({rt:+.1f} %) [{min(dt):+.0f}, {max(dt):+.0f}]"
    )
print()
print("bs2 / razor2p, median totals:")
for (eng, deck, reuse), (b, h) in sorted(med.items()):
    if eng != "bs2":
        continue
    r = med.get(("razor2p", deck, reuse))
    if r:
        print(f"  {deck:15} {reuse:3}  base {b / r[0]:.2f}  head {h / r[1]:.2f}")
