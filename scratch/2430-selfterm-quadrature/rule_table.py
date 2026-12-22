"""Tables from rule.jsonl: max over kh of err, per (kernel, h/a) x n_qp; then per kh at n_qp=4."""

import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "rule.jsonl")]
for key in ("err", "self_err"):
    for ek in (False, True):
        t = defaultdict(dict)
        for r in rows:
            if r["ek"] != ek:
                continue
            c = t[r["h_over_a"]]
            c[r["n_qp"]] = max(c.get(r["n_qp"], 0.0), r[key])
        ords = sorted({r["n_qp"] for r in rows})
        print(f"\n### {key}, {'extended' if ek else 'reduced'} kernel, max over kh")
        print("| h/a | " + " | ".join(f"n={n}" for n in ords) + " |")
        print("|---" * (len(ords) + 1) + "|")
        for hoa in sorted(t):
            print(f"| {hoa:g} | " + " | ".join(f"{t[hoa][n]:.1e}" for n in ords) + " |")
for ek in (False, True):
    t = defaultdict(dict)
    for r in rows:
        if r["ek"] == ek and r["n_qp"] == 4:
            t[r["h_over_a"]][r["kh"]] = r["err"]
    khs = sorted({r["kh"] for r in rows})
    print(f"\n### err at n_qp=4 by kh, {'extended' if ek else 'reduced'}")
    print("| h/a | " + " | ".join(f"kh={k:g}" for k in khs) + " |")
    print("|---" * (len(khs) + 1) + "|")
    for hoa in sorted(t):
        print(f"| {hoa:g} | " + " | ".join(f"{t[hoa][k]:.1e}" for k in khs) + " |")
