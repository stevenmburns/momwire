"""medians of runs/timing.log: python tsum.py runs/timing.log"""
import collections, re, statistics as st, sys
d = collections.defaultdict(list)
for ln in open(sys.argv[1]):
    m = re.match(r"(\S+) (\S+) T=(\d+) .*?wall=([\d.]+) rss_mb=(\d+)", ln)
    l0 = re.search(r"load0=([\d.]+)", ln)
    if m:
        d[(m.group(2), m.group(1), int(m.group(3)))].append((float(m.group(4)), int(m.group(5)), float(l0.group(1)) if l0 else float("nan")))
order = ["nec5simd", "nec5x13", "ship", "shipcc", "shipcc-warm", "hca2", "bs2ship", "bs2hca2"]
n5 = {(k[0], k[2]): st.median([x[0] for x in v]) for k, v in d.items() if k[1] == "nec5simd"}
print("| deck | config | T | median wall s | reps | x NEC-5 SIMD | RSS MB | load at start |")
print("|---|---|---|---|---|---|---|---|")
for deck in ("rf32", "rf64"):
    for T in (1, 2, 8):
        for c in order:
            v = d.get((deck, c, T))
            if not v: continue
            w = [x[0] for x in v]; med = st.median(w)
            ratio = med / n5[(deck, T)] if (deck, T) in n5 else float("nan")
            print(f"| {deck} | {c} | {T} | {med:.2f} | {' '.join('%.2f' % x for x in w)} | {ratio:.2f} | {max(x[1] for x in v)} | {' '.join('%.2f' % x[2] for x in v)} |")
