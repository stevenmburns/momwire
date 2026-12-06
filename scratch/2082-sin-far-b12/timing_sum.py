import json
import sys
import statistics
import collections

rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows:
    by[r["cell"]].append(r)
for c, rs in by.items():
    w = [x["r"]["wall"] for x in rs]
    pf = [x["r"]["walls"] for x in rs]
    hashes = sorted({x["r"]["zhash"] for x in rs})
    print(
        f"{c:18s} n={len(w)} median {statistics.median(w):7.2f} s  runs {[round(v, 2) for v in w]}  per-freq med {[round(statistics.median(p[i] for p in pf), 2) for i in range(len(pf[0]))]}  z {hashes} zin {rs[0]['r']['zin']} loads {[x['load'] for x in rs]}"
    )
