"""Invented decks for momwire#2192: a vertical whose base is joined, through a
stub that crosses the surface, to buried radials bonded to the stub's LOWER
end. Only the stub meets the crossing node; the radials join it at an ordinary
below-below junction at depth, which is the class the whole-side rule refused.

One wire per tag (the NEC-5 dialect refuses a GM tag increment of 0), GE -1
(NEC-5's flag 1 is not for buried wires, and does not conserve current on this
shape), a knot source on the vertical (EX type 0, end 2 of segment `feed_seg`).
The same text goes to the licensed NEC-5 (black box) and to momwire's NEC-5
drop-in, so both engines read one deck.
"""

from __future__ import annotations

import math

SOILS = {"A": (13.0, 0.005), "poor": (5.0, 0.001)}


def _gw(tag, n, p, q, a):
    return (
        f"GW {tag},{n},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g},"
        f"{q[0]:.9g},{q[1]:.9g},{q[2]:.9g},{a:.9g}"
    )


def deck(
    *,
    a_v=0.006,
    a_s=0.006,
    a_r=0.0015,
    depth=0.15,
    n_stub=1,
    n_rad=8,
    l_rad=4.0,
    seg_rad=16,
    h_v=5.0,
    seg_v=40,
    feed_seg=4,
    freq=14.0,
    soil="A",
    fan_radii=None,
):
    """The deck text. `fan_radii` (a list) instead builds the still-refused
    FAN: no stub, each radial sloping from the node itself to `depth`, with
    its own radius — several below members at different radii AT the node."""
    eps, sig = SOILS[soil]
    lines = [f"CM momwire#2192 invented: stub {a_s} radials {a_r} depth {depth}", "CE"]
    lines.append(_gw(1, seg_v, (0, 0, 0), (0, 0, h_v), a_v))
    tag = 2
    if fan_radii is None:
        hub = (0.0, 0.0, -depth)
        lines.append(_gw(tag, n_stub, (0, 0, 0), hub, a_s))
        tag += 1
        for i in range(n_rad):
            phi = 2 * math.pi * i / n_rad
            far = (l_rad * math.cos(phi), l_rad * math.sin(phi), -depth)
            far = tuple(0.0 if abs(c) < 1e-12 else c for c in far)
            lines.append(_gw(tag, seg_rad, hub, far, a_r))
            tag += 1
    else:
        for i, a in enumerate(fan_radii):
            phi = 2 * math.pi * i / len(fan_radii)
            far = (l_rad * math.cos(phi), l_rad * math.sin(phi), -depth)
            far = tuple(0.0 if abs(c) < 1e-12 else c for c in far)
            lines.append(_gw(tag, seg_rad, (0, 0, 0), far, a))
            tag += 1
    lines += [
        "GE -1",
        f"FR 0,1,0,0,{freq:g}",
        f"GN 2,0,0,0,{eps:g},{sig:g}",
        f"EX 0,1,{feed_seg},2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"
