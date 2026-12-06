import collections
import statistics
import sys


def med(pairs, tag, k):
    return statistics.median(p[tag][k] for p in pairs)


rows = collections.defaultdict(lambda: collections.defaultdict(dict))
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) < 7:
        continue
    deck, tag, r = f[0], f[1], int(f[2])
    fill, tot, usr, sy = map(float, f[3:7])
    rows[deck][r][tag] = (fill, tot, usr + sy)
print(
    f"{'deck':16s} {'n':>2s} {'base fill':>10s} {'head fill':>10s} {'d fill':>8s} {'paired d (min..max)':>22s} {'base tot':>9s} {'head tot':>9s} {'base cpu':>9s} {'head cpu':>9s}"
)
for deck, rr in rows.items():
    pairs = [v for v in rr.values() if "base" in v and "head" in v]
    d = [p["head"][0] - p["base"][0] for p in pairs]
    bf, hf = med(pairs, "base", 0), med(pairs, "head", 0)
    print(
        f"{deck:16s} {len(pairs):2d} {bf:10.1f} {hf:10.1f} {100 * (hf - bf) / bf:+7.1f}% {statistics.median(d):+8.1f} ({min(d):+.0f}..{max(d):+.0f}) {med(pairs, 'base', 1):9.1f} {med(pairs, 'head', 1):9.1f} {med(pairs, 'base', 2):9.2f} {med(pairs, 'head', 2):9.2f}"
    )
