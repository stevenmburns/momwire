import collections
import statistics
import sys

rows = collections.defaultdict(lambda: collections.defaultdict(dict))
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) < 10:
        continue
    key = (f[0], f[1])
    tag = f[2]
    r = int(f[3])
    rows[key][r][tag] = list(map(float, f[4:10]))  # fill tot usr sys rss flt
names = ["fill_ms", "total_ms", "usr_s", "sys_s", "rss_kb", "minflt"]
for key, rr in rows.items():
    pairs = [v for v in rr.values() if "base" in v and "head" in v]
    print(f"== {key[0]} reuse {key[1]}  n={len(pairs)}")
    for k, nm in enumerate(names):
        b = statistics.median(p["base"][k] for p in pairs)
        h = statistics.median(p["head"][k] for p in pairs)
        d = [p["head"][k] - p["base"][k] for p in pairs]
        bm = max(p["base"][k] for p in pairs)
        hm = max(p["head"][k] for p in pairs)
        print(
            f"  {nm:8s} base {b:11.2f} head {h:11.2f} ({100 * (h - b) / b:+6.1f} %)  paired d med {statistics.median(d):+.2f} [{min(d):+.2f}..{max(d):+.2f}]  max base {bm:.2f} head {hm:.2f}"
        )
