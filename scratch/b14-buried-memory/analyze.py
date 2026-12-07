"""B14: paired.jsonl -> per case, base vs head: median peak RSS (MB, the
process high-water mark from /usr/bin/time -v), median wall, the paired
head/base wall ratio (median over reps), and whether every run of a case
printed the same answer."""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict


def secs(w):
    if ":" in w:
        m, s = w.split(":")
        return 60 * float(m) + float(s)
    return float(w)


rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip() and '"rep"' in x]
by = defaultdict(lambda: defaultdict(dict))
for r in rows:
    key = (r["kind"], r["deck"].split("/")[-1], r["basis"])
    by[key][r["rep"]][r["build"]] = r
head = (
    f"{'case':40s} {'n':>2s} {'base MB':>8s} {'head MB':>8s} {'dMB':>6s}"
    f" {'base s':>7s} {'head s':>7s} {'h/b':>6s} answers"
)
print(head)
for key, reps in by.items():
    pairs = [v for v in reps.values() if "base" in v and "head" in v]
    if not pairs:
        continue
    bm = [p["base"]["maxrss_kb"] / 1024 for p in pairs]
    hm = [p["head"]["maxrss_kb"] / 1024 for p in pairs]
    bw = [secs(p["base"]["wall"]) for p in pairs]
    hw = [secs(p["head"]["wall"]) for p in pairs]
    ratio = statistics.median(h / b for h, b in zip(hw, bw))
    outs = {p[b]["out"] for p in pairs for b in ("base", "head")}
    bad = sum(p[b]["exit"] != 0 for p in pairs for b in ("base", "head"))
    same = "same" if len(outs) == 1 else f"{len(outs)} distinct"
    if key[0] == "exe":
        same += " (md5 incl. timing lines)"
    mb, mh = statistics.median(bm), statistics.median(hm)
    print(
        f"{' '.join(key):40s} {len(pairs):2d} {mb:8.1f} {mh:8.1f} {mh - mb:6.1f}"
        f" {statistics.median(bw):7.2f} {statistics.median(hw):7.2f} {ratio:6.3f} {same}"
        + (f" EXIT!=0 x{bad}" if bad else "")
    )
    print(f"{'':43s} base {[round(x) for x in bm]} head {[round(x) for x in hm]}")
