"""Tabulate cal.jsonl (momwire#2407 PR 2).

Per deck and rung: the break's smallest solved h/a, the break-site gap
estimate, the kernel's measured move at the rung (on - noek), its global part
(offT - off, no break), the break's own share (the on/noek move less the
off/offT one, in admittance, times |Z|), feed_break's own move (noek - off),
and the rung's discretisation error |Z_on - Z_ref| / |Z_ref| and the noek
arm's against the same reference. Z_ref: Richardson on the three finest "on"
rungs of the deck's doubling ladder, order from their differences (clipped to
[0.5, 4]); 'fin' when the finest rung is used instead.
"""

import json
import math
import sys
from collections import defaultdict

rows = defaultdict(list)
for line in open(sys.argv[1] if len(sys.argv) > 1 else "cal.jsonl"):
    r = json.loads(line)
    if "err" not in r:
        rows[r["deck"]].append(r)
X = float(sys.argv[2]) if len(sys.argv) > 2 else None


def ref_of(rs):
    z = [complex(*r["Z_on"]) for r in rs[-3:]]
    if len(z) < 3:
        return z[-1], "fin", None
    d1, d2 = abs(z[1] - z[0]), abs(z[2] - z[1])
    p = min(4.0, max(0.5, math.log2(d1 / d2))) if d2 > 0 else 4.0
    return z[2] + (z[2] - z[1]) / (2**p - 1), "rich", p


worst = []
for deck, rs in rows.items():
    ref, how, p = ref_of(rs)
    print(f"== {deck}  ref={how}" + (f" p={p:.2f}" if p else ""))
    print(
        "     n  h/a@brk  est       on-noek   global    break     fb-move   disc_on   disc_noek |Z|/eta"
    )
    for r in rs:
        zo, zn = complex(*r["Z_on"]), complex(*r["Z_noek"])
        zf = complex(*r["Z_off"]) if "Z_off" in r else None
        d_on = abs(zo - ref) / abs(ref)
        d_no = abs(zn - ref) / abs(ref)
        fbm = abs(zn - zf) / abs(zo) if zf is not None else float("nan")
        brk = r.get("rel_break", float("nan"))
        print(
            f"{r['n']:6} {r['ha_break']:7.2f} {r['est']:.2e}  {r['rel']:.2e}  "
            f"{r.get('rel_global', float('nan')):.2e}  {brk:.2e}  {fbm:.2e}  {d_on:.2e}  {d_no:.2e}  "
            f"{r['absZ_over_eta']:6.2f}"
        )
        if X is not None and r["ha_break"] >= X and deck != "bur":
            worst.append((r["rel"], brk, d_on, d_no, deck, r["n"], r["ha_break"]))
if X is not None:
    worst.sort(reverse=True)
    print(f"\nabove ground, break h/a >= {X:g}: the largest kernel moves skipped")
    for w in worst[:8]:
        print(
            f"  {w[4]:6} n={w[5]:5} h/a={w[6]:7.2f}  |on-noek|={w[0]:.2e} break share={w[1]:.2e}"
            f"  disc_on={w[2]:.2e} disc_noek={w[3]:.2e}  ratio disc/move={w[2] / w[0]:.1f}"
        )
