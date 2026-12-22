import json
import sys
import collections
import os

rs = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
err = collections.Counter()
for r in rs:
    k = (r["slot"], r["basis"])
    if "error" in r:
        err[(k, r["error"][:40])] += 1
        continue
    by[k].append(r)
for k, v in by.items():
    d = sorted(x["dmax"] for x in v)
    gm = sorted(abs(x["gmax_on"] - x["gmax_off"]) for x in v)
    moved = sum(1 for x in v if x["dmax"] > 0)
    oth = sum(1 for x in v if x["other"])
    print(
        f"{k}: decks={len(v)} moved={moved} max|Δ row|={d[-1]:.2f} median={d[len(d) // 2]:.2f}  max|Δ gmax|={gm[-1]:.2f} median={gm[len(gm) // 2]:.2f} other-lines-moved={oth}"
    )
for (k, e), n in sorted(err.items()):
    print("  err", k, e, n)
print("\n## largest |Δ max gain|, per slot")
for k, v in by.items():
    for x in sorted(v, key=lambda x: -abs(x["gmax_on"] - x["gmax_off"]))[:6]:
        print(
            f"{k[0]}/{k[1]} {os.path.relpath(x['deck'], os.path.expanduser('~/sh-24'))}: gmax {x['gmax_off']:.2f} -> {x['gmax_on']:.2f}; max row Δ {x['dmax']:.2f}"
        )
print("\n## other lines moved")
for k, v in by.items():
    for x in v:
        if x["other"]:
            print(k, os.path.basename(x["deck"]), x["other"], x["other_txt"][:2])
