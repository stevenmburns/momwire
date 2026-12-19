import json
import math
import sys

EPS0 = 8.8541878128e-12
for f, freq in [(x.split(":")[0], float(x.split(":")[1])) for x in sys.argv[1:]]:
    td = 0.005 / (2 * math.pi * freq * EPS0 * 13.0)
    rows = json.load(open(f))
    print(f"== {f} tan d {td:.4f}")
    for r in rows:
        go, bo = r["off"]
        gn, bn = r["on"]
        qo, qn = go - td * bo, gn - td * bn
        print(
            f"  n={r['n']:4d} half h/a={r['h_over_a'] / 2:7.2f}  Q off {qo:.6e} on {qn:.6e} rel {abs(qn - qo) / abs(qo):.1e}   dB(on-off) {bn - bo:+.3e}  dG {gn - go:+.3e}"
        )
