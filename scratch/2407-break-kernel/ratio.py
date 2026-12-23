"""Per rung (above ground, not the finest): the break's own share of the
kernel's move and the whole move, against the rung's discretisation error
measured against the deck's finest "on" rung (a lower bound on it)."""

import json
import sys
from collections import defaultdict

rows = defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "err" not in r:
        rows[r["deck"]].append(r)
out = []
for deck, rs in rows.items():
    ref = complex(*rs[-1]["Z_on"])
    for r in rs[:-1]:
        zo = complex(*r["Z_on"])
        zn = complex(*r["Z_noek"])
        d = abs(zo - ref) / abs(ref)
        dn = abs(zn - ref) / abs(ref)
        out.append((r["ha_break"], deck, r["n"], r["rel_break"], r["rel"], d, dn))
out.sort()
print(
    "  h/a    deck     n   break     move      disc_fin  disc/brk disc/move noek-closer"
)
for ha, deck, n, b, m, d, dn in out:
    print(
        f"{ha:7.2f} {deck:7} {n:5} {b:.2e}  {m:.2e}  {d:.2e}  {d / b:7.1f}  {d / m:7.1f}   {dn < d}"
    )
