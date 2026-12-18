"""momwire#2418 fix: f(h/a) on the buried ladders, against the homogeneous table.

f = (B_reduced - B_exact) / (w |eps_m| a), the split dipole node-gap excess,
from ladders.jsonl (bs2 exact_kernel False vs True), next to
_exact_kernel_seam.gap_excess(h/a), which was measured in a homogeneous medium.
"""

import json
import math

from momwire import _exact_kernel_seam as SEAM

EPS0 = 8.8541878128e-12
CASES = {"b300": (299.7925e6, 0.5e-3), "b715": (7.15e6, 1e-3)}
rows = {}
for line in open("ladders.jsonl"):
    r = json.loads(line)
    if r["case"] in CASES and r["solver"] == "bs2":
        rows[(r["case"], str(r["extra"].get("exact_kernel")), r["n"])] = r
print("case n h/a f_buried f_table(homog) ratio")
for (case, ek, n), r in sorted(rows.items()):
    if ek != "False" or (case, "True", n) not in rows and (case, "auto", n) not in rows:
        continue
    e = rows.get((case, "True", n)) or rows[(case, "auto", n)]
    f0, a = CASES[case]
    w = 2 * math.pi * f0
    eps_abs = EPS0 * abs(complex(13.0, -0.005 / (w * EPS0)))
    fb = (r["B"] - e["B"]) / (w * eps_abs * a)
    ft = SEAM.gap_excess(r["h_over_a"])
    print(f"{case} {n:4d} {r['h_over_a']:8.3f} {fb:9.4f} {ft:9.4f} {fb / ft:6.3f}")
