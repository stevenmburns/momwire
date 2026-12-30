"""Summarize scan.py JSONs: rel L2 and worst pointwise per zone, per component."""

import json
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    d = json.load(open(path))
    worst = defaultdict(lambda: defaultdict(float))
    for row in d["rows"]:
        z = max(row["zones"])
        for c in ("Ez", "Erho", "Hphi"):
            worst[z][c] = max(worst[z][c], row[c])
    l2 = "  ".join(f"{c} {v:.1e}" for c, v in d["l2"].items())
    per = "  ".join(
        f"z{z}: " + "/".join(f"{worst[z][c]:.0e}" for c in ("Ez", "Erho", "Hphi"))
        for z in sorted(worst)
    )
    print(f"rho {d['rho']:5.0f} {d['study'] or 'base':22s} L2 {l2} | worst pt {per}")
