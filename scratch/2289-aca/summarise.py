"""Medians of paired fills per (comparison, N, fine) from time_pairs.sh /
time_toggle.sh output: base against branch, or a stage's Python reference
(py) against its C++ route (cxx) on one build. The saving is the median of
the per-pair differences, reference minus route."""

import json
import statistics
import sys
from collections import defaultdict

REF = {"base": "branch", "py": "cxx"}
rows = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    for line in open(path):
        d = json.loads(line)
        r = d["run"]
        rows[(d.get("toggle", "base/branch"), r["N"], r["fine"])][d["side"]].append(
            r["fill_s"]
        )
for key, sides in sorted(rows.items()):
    ref = next(s for s in sides if s in REF)
    b, n = sides[ref], sides[REF[ref]]
    diffs = [x - y for x, y in zip(b, n, strict=True)]
    print(
        json.dumps(
            {
                "comparison": key[0],
                "N": key[1],
                "fine": key[2],
                "pairs": len(diffs),
                f"{ref}_median_s": round(statistics.median(b), 3),
                f"{REF[ref]}_median_s": round(statistics.median(n), 3),
                "paired_saving_median_s": round(statistics.median(diffs), 3),
                ref: b,
                REF[ref]: n,
            }
        )
    )
