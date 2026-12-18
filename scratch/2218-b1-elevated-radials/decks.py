"""momwire#2218's invented decks (momwire#2209 Amendment 5, `specs.h_deck`),
restated here so this study stands alone; `python decks.py --check` holds the
text byte-equal to the 2209 record's sha256 at m = 1, 2, 4.

N 1 mm radials leave a hub 3 tan(slope) m above the soil, reach it at 3 m
and run straight on, at the same slope, to 0.1 m deep. A 10 m 1 mm vertical
stands on the hub, fed at its first knot. Soil 13 / 0.005, 7.1 MHz, GE -1.
`m` multiplies every wire's segment count (mast 40, above leg 12, buried leg
8 at m = 1), so the source stays on the same physical knot.

`legs_only` (the no-crossing control, not a 2209 deck): the buried leg is
dropped and the above leg stops `stop` metres short of the soil along its own
line, so the deck has no crossing and bs2 fills every above pair at the
all-above rule that B1 borrows.
"""

from __future__ import annotations

import hashlib
import math
import sys

NS = (4, 8, 16)
MS = (1, 2, 4, 8)

# The 2209 record's deck hashes (`scratch/2209-many-radials/nec5_h.json`).
REF_SHA = {
    (4, 1): "aa6bbb1227f7dc91502a99b1a4b8581e19a8237d3f90a468c62e2850da55bf14",
    (4, 2): "e99f35af1718da7adf760b464f9e7310e7df03a655d3a2fc60e7614d6a43f01b",
}


def _gw(tag, n, p, q, a):
    return (
        f"GW {tag},{n},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g},"
        f"{q[0]:.9g},{q[1]:.9g},{q[2]:.9g},{a:.9g}"
    )


def _clean(p):
    return tuple(0.0 if abs(c) < 1e-12 else c for c in p)


def deck(n_rad, m=1, slope_deg=1.0, *, legs_only=False, stop=0.01, parts=None):
    """`parts` = (mast, above leg, buried leg) multipliers, overriding `m`
    per part (the localisation probe); the source stays on the mast's first
    knot."""
    mm, ma, mb = parts if parts is not None else (m, m, m)
    t = math.tan(math.radians(slope_deg))
    hub_h, r_cross, depth = 3.0 * t, 3.0, 0.1
    r_tip = r_cross + depth / t
    label = f"H slope {slope_deg:g} deg both legs"
    if legs_only:
        label = f"2218 control: above legs only, stop {stop:g} m short"
    lines = [
        f"CM momwire#2209 invented: {n_rad} radials hub {hub_h} m, cross r "
        f"{r_cross} m, depth {depth} m {label}",
        "CE",
    ]
    hub = (0.0, 0.0, hub_h)
    lines.append(_gw(1, 40 * mm, hub, (0, 0, hub_h + 10.0), 0.001))
    tag = 2
    for i in range(n_rad):
        phi = 2 * math.pi * i / n_rad
        c, s = math.cos(phi), math.sin(phi)
        node = _clean((r_cross * c, r_cross * s, 0.0))
        tip = _clean((r_tip * c, r_tip * s, -depth))
        if legs_only:
            f = 1.0 - stop / math.dist(hub, node)
            end = _clean(tuple(a + f * (b - a) for a, b in zip(hub, node)))
            pieces = [(12 * ma, hub, end)]
        else:
            pieces = [(12 * ma, hub, node), (8 * mb, node, tip)]
        for nseg, p, q in pieces:
            lines.append(_gw(tag, nseg, _clean(p), _clean(q), 0.001))
            tag += 1
    lines += [
        "GE -1",
        "FR 0,1,0,0,7.1",
        "GN 2,0,0,0,13,0.005",
        f"EX 0,1,{mm},2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        for (n, m), want in REF_SHA.items():
            got = sha(deck(n, m))
            print(n, m, "OK" if got == want else f"MISMATCH {got}")
            assert got == want
    else:
        sys.stdout.write(deck(int(sys.argv[1]), int(sys.argv[2])))
