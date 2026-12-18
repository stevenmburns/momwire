"""Grounded-end hypotheses (seam.py, Python route, any tree): Gram weights
everywhere plus c*h on each grounded tent's diagonal, c from $CS (comma list;
default 0, 1/6, 1/3, 2/3; c = 1/3 is "the image wing counts as loaded").
Usage: scout_gnd.py <NEC-5 outs dir> <decks...>"""

import os
import pathlib
import sys

import seam
from probe_ours import drive_z, solve

CS = tuple(
    float(x)
    for x in os.environ.get("CS", "0,0.1666666667,0.3333333333,0.6666666667").split(",")
)
outs = pathlib.Path(sys.argv[1])
print("deck                 " + "  ".join(f"c={c:+.3f}" for c in CS))
for f in sys.argv[2:]:
    p = pathlib.Path(f)
    n5 = drive_z((outs / f"{p.stem}.out").read_text(errors="replace"))
    gaps = []
    for c in CS:
        seam.use(1 / 3, 1 / 6, grounded_diag=c)
        z = solve(p.read_text())
        gaps.append(abs(z - n5) / abs(n5) * 100)
    seam.restore()
    print(f"{p.stem:20} " + "  ".join(f"{x:7.3f}%" for x in gaps), flush=True)
