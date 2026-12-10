"""momwire#2314 O-pair (PLAN.md Amendment 2): `two_node_deck`'s two rods and
monopoles at (a, Delta) on soil A, as a NEC-5 deck, through the licensed
NEC-5 (black box) and momwire's NEC-5 drop-in (razor2p, bs2, sg) with the
floor patched to 0, the production verdict recorded.

    python oracle_pair.py --a 0.001 --delta 0.05 --f 7 --d 0.5 ... --out F.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))
sys.path.insert(0, str(HERE))

import cells  # noqa: E402
import engines  # noqa: E402
import oracle  # noqa: E402

SOIL = (13.0, 0.005)  # SOIL_A


def deck(a, delta, f, d):
    (bz, nb), (az, na) = cells.grade(delta)
    below = [-2.0, *bz[1:], 0.0]
    above = [0.0, *az]
    lines = [
        f"CM momwire#2314 invented: two rods + monopoles {d:g} m apart, "
        f"a={a:g} delta={delta:g}",
        "CE",
    ]
    tag = 1
    edges = []
    for x in (0.0, d):
        for zs, ns in ((above[::-1], na[::-1]), (below[::-1], nb[::-1])):
            for z0, z1, n in zip(zs, zs[1:], ns):
                edges.append((x, z0, z1, n))
    # tag 1 is rod 1's top edge (10 -> 0.5), so the source is on tag 1
    for x, z0, z1, n in edges:
        lines.append(f"GW {tag},{n},{x:.9g},0,{z0:.9g},{x:.9g},0,{z1:.9g},{a:.9g}")
        tag += 1
    lines += [
        "GE -1",
        f"FR 0,1,0,0,{f:g}",
        f"GN 2,0,0,0,{SOIL[0]:g},{SOIL[1]:g}",
        # the knot at 4.5 m on rod 1's top edge (10 -> 0.5 m, na[-1] segments)
        f"EX 0,1,{round(5.5 * na[-1] / 9.5)},2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"


def main():
    oracle.deck = deck  # same runner, this deck
    oracle.main()


if __name__ == "__main__":
    main()
