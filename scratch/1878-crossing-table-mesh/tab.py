from collections import defaultdict
import json
import glob
import sys

rows = []
for fn in glob.glob(sys.argv[1] + "/*.log") + glob.glob(sys.argv[1] + "/*.jsonl"):
    for l in open(fn):
        if l.startswith("{") and '"rel"' in l:
            rows.append(json.loads(l))

g = defaultdict(dict)
for r in rows:
    g[(r["deck"], r["basis"], r["f"], r["D"])][r["m"]] = r
for (d, b, f, D), ms in sorted(
    g.items(), key=lambda k: (k[0][0], k[0][1], k[0][2], str(k[0][3]))
):
    keys = sorted(ms)
    out = [f"{d:8s} {b:7s} f={f:<6} D={D}"]
    for i, m in enumerate(keys):
        r = ms[m]
        a = complex(*r["off"])
        e = r["rel"]
        if i + 1 < len(keys):
            disc = abs(complex(*ms[keys[i + 1]]["off"]) - a) / abs(a)
            out.append(
                f"m{m}: err {e:.1e} rows {r['rows_on']} | disc {disc:.1e} ratio {e / disc:.3f}"
            )
        else:
            out.append(f"m{m}: err {e:.1e} rows {r['rows_on']}")
    print("  ".join(out))
