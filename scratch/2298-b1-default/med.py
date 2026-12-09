"""Medians of `one.sh` lines: wall, max RSS, CPU, per run key."""

import collections
import re
import statistics
import sys

LINE = re.compile(
    r"(\S+)-p\d th=(\d+) wall=([\d.]+) rss_mb=(\d+) user=([\d.]+) sys=([\d.]+)"
)
d = collections.defaultdict(list)
for f in sys.argv[1:]:
    for line in open(f):
        m = LINE.match(line)
        if m:
            cpu = float(m.group(5)) + float(m.group(6))
            d[m.group(1)].append((float(m.group(3)), int(m.group(4)), cpu))
for k in sorted(d, key=lambda k: (k.rsplit("-t", 1)[0], int(k.rsplit("-t", 1)[1]))):
    v = d[k]
    wall = statistics.median(x[0] for x in v)
    cpu = statistics.median(x[2] for x in v)
    rss = max(x[1] for x in v)
    print(f"{k:34s} n={len(v)} wall_med={wall:7.2f} rss={rss:4d} cpu_med={cpu:6.2f}")
