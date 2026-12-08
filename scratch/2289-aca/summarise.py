"""Medians of paired base/branch fill_s per (N, fine) from time_pairs.sh output."""

import json
import statistics
import sys
from collections import defaultdict

rows = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    for line in open(path):
        d = json.loads(line)
        r = d["run"]
        rows[(r["N"], r["fine"])][d["side"]].append(r["fill_s"])
for key, sides in sorted(rows.items()):
    b, n = sides["base"], sides["branch"]
    diffs = [x - y for x, y in zip(b, n, strict=True)]
    print(
        json.dumps(
            {
                "N": key[0],
                "fine": key[1],
                "pairs": len(diffs),
                "base_median_s": round(statistics.median(b), 3),
                "branch_median_s": round(statistics.median(n), 3),
                "paired_saving_median_s": round(statistics.median(diffs), 3),
                "base": b,
                "branch": n,
            }
        )
    )
