"""Medians of timing2.jsonl: fill / route / wall, base vs change."""

import json
import statistics as st
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
print("null", sum(r["r"] is None for r in rows))
for th in (8, 1):
    for d in ("r16.nec", "r64.nec", "r256.nec"):
        g = {
            t: [
                r
                for r in rows
                if r["th"] == th and r["r"]["deck"] == d and r["tree"] == t
            ]
            for t in ("base", "chg")
        }
        m = {
            t: [
                st.median(x["r"][k][0] for x in g[t]) for k in ("fill", "route", "wall")
            ]
            for t in g
        }
        ref = g["base"][0]["r"]
        same = all(
            x["r"]["sha"] == ref["sha"] and x["r"]["zsha"] == ref["zsha"]
            for t in g
            for x in g[t]
        )
        loads = [float(x["load"].split()[0]) for t in g for x in g[t]]
        b, c = m["base"], m["chg"]
        print(
            f"T{th} {d:9s} base fill {b[0]:6.2f} route {b[1]:6.2f} wall {b[2]:6.2f} | "
            f"chg fill {c[0]:6.2f} route {c[1]:6.2f} wall {c[2]:6.2f} | "
            f"fill x{b[0] / c[0]:.2f} wall x{b[2] / c[2]:.2f} | bits {same} "
            f"load {min(loads):.1f}-{max(loads):.1f}"
        )
        print(
            "   fills base",
            [x["r"]["fill"][0] for x in g["base"]],
            "chg",
            [x["r"]["fill"][0] for x in g["chg"]],
        )
