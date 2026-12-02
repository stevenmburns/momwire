"""Invented decks for momwire#2209: an elevated-hub radial field whose radials
enter the soil. A vertical stands on a hub `hub_h` above the interface; N
radials leave the hub, cross the interface at radius `r_cross` (one crossing
node each, neighbours 2 r_cross sin(pi/N) apart) and continue STRAIGHT on the
same slope until `depth` below it. Every radial is two wires joined at its
crossing node: the above piece (hub -> node) and the buried piece (node ->
tip), so each node has ONE above member and ONE below member.

One wire per tag (the NEC-5 dialect refuses a GM tag increment of 0), GE -1
(as `scratch/2192-below-member/decks.py`), a knot source on the vertical
(EX type 0, end 2 of segment `feed_seg`, the 2192 spelling). The same text
goes to the licensed NEC-5 (black box) and to momwire's NEC-5 drop-in.

`refine` multiplies every wire's segment count, so a refinement ladder moves
the whole mesh and keeps the source on the same physical knot
(`feed_seg * refine`) — except the graded node pieces, which hold the node
mesh at a fixed h/a (#1140's far-mesh ladder: the node segment sits at the
thin-wire floor, so refining it is not available).

`bend` (the C2 reading) drops each buried piece at 45 degrees from its node
to `depth` (a knee, one buried wire) and runs it level from there to the same
tip, so the node's one below member leaves the interface steeply; the knee is
an ordinary below-below junction.

`grade` (the differential family) splits each radial piece at `grade_len`
from its node into a short piece of `grade_n` segments, so the node-adjacent
segment can be brought to a few wire radii without refining the whole field.
"""

from __future__ import annotations

import math

SOILS = {
    "issue": (15.0, 0.01),
    "A": (13.0, 0.005),
    "poor": (5.0, 0.001),
}


def _gw(tag, n, p, q, a):
    return (
        f"GW {tag},{n},{p[0]:.9g},{p[1]:.9g},{p[2]:.9g},"
        f"{q[0]:.9g},{q[1]:.9g},{q[2]:.9g},{a:.9g}"
    )


def _clean(p):
    return tuple(0.0 if abs(c) < 1e-12 else c for c in p)


def _lerp(p, q, t):
    return tuple(a + t * (b - a) for a, b in zip(p, q))


def radial_field(
    n_rad,
    *,
    hub_h=0.2,
    r_cross=3.5,
    depth=0.1,
    a_mast=0.020,
    a_top=0.005,
    h_mast=7.0,
    h_top=3.0,
    seg_mast=28,
    seg_top=12,
    a_above=0.001,
    a_below=0.001,
    seg_above=14,
    seg_below=7,
    feed_seg=1,
    freq=7.0,
    soil="issue",
    refine=1,
    grade=False,
    grade_len=0.1,
    grade_n=4,
    bend=False,
    seg_bend=1,
    r_tip=None,
    label="",
):
    """The deck text. Tags: 1 mast, 2 top section (omitted when h_top == 0),
    then per radial its above piece(s) and its buried piece(s)."""
    eps, sig = SOILS[soil]
    m = int(refine)
    lines = [
        f"CM momwire#2209 invented: {n_rad} radials hub {hub_h} m, cross r "
        f"{r_cross} m, depth {depth} m {label}".rstrip(),
        "CE",
    ]
    hub = (0.0, 0.0, hub_h)
    lines.append(_gw(1, seg_mast * m, hub, (0, 0, hub_h + h_mast), a_mast))
    tag = 2
    if h_top > 0:
        lines.append(
            _gw(
                tag,
                seg_top * m,
                (0, 0, hub_h + h_mast),
                (0, 0, hub_h + h_mast + h_top),
                a_top,
            )
        )
        tag += 1
    if r_tip is None:
        r_tip = r_cross * (1.0 + depth / hub_h)
    for i in range(n_rad):
        phi = 2 * math.pi * i / n_rad
        c, s = math.cos(phi), math.sin(phi)
        node = _clean((r_cross * c, r_cross * s, 0.0))
        tip = _clean((r_tip * c, r_tip * s, -depth))
        if grade:
            la = math.dist(hub, node)
            lb = math.dist(node, tip)
            near_a = _lerp(node, hub, grade_len / la)
            near_b = _lerp(node, tip, grade_len / lb)
            pieces = [
                (seg_above * m, hub, near_a, a_above),
                (grade_n, near_a, node, a_above),
                (grade_n, node, near_b, a_below),
                (seg_below * m, near_b, tip, a_below),
            ]
        elif bend:
            knee = _clean(((r_cross + depth) * c, (r_cross + depth) * s, -depth))
            pieces = [
                (seg_above * m, hub, node, a_above),
                (seg_bend * m, node, knee, a_below),
                (seg_below * m, knee, tip, a_below),
            ]
        else:
            pieces = [
                (seg_above * m, hub, node, a_above),
                (seg_below * m, node, tip, a_below),
            ]
        for n, p, q, a in pieces:
            lines.append(_gw(tag, n, _clean(p), _clean(q), a))
            tag += 1
    lines += [
        "GE -1",
        f"FR 0,1,0,0,{freq:g}",
        f"GN 2,0,0,0,{eps:g},{sig:g}",
        f"EX 0,1,{feed_seg * m},2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"


def node_separation(n_rad, r_cross=3.5):
    return 2.0 * r_cross * math.sin(math.pi / n_rad)


def rod_field(
    n_rod,
    *,
    a_node=0.01,
    a_rad=0.01,
    a_rise=0.01 * (1 - 1e-9),
    ring=1.5,
    depth=0.3,
    h=0.025,
    height=10.7,
    seg_rad=40,
    freq=7.0,
    soil="poor",
    refine=1,
    label="",
):
    """#1140's step rod (`scratch/u5-mixed-radius`, git db439aae
    d_step_rod.py), `n_rod` copies on a ring of radius `ring`: each a buried
    rise (a_rise) up to its own crossing node, a fed-stub-shaped piece at the
    node (a_node, 3h long, 3 segments of h) and a radiator above (a_rad) from
    the stub's top. Only rod 0 carries the source (a knot source on its stub,
    h above the node); the others are parasitic, so every node is a crossing
    node whose above member is the stub. `refine` multiplies the radiator's
    far mesh only; the node mesh is held at h (h/a = 2.5 at a_node = 1e-2)."""
    eps, sig = SOILS[soil]
    m = int(refine)
    lines = [
        f"CM momwire#2209 invented: {n_rod} step rods (#1140) ring {ring} m "
        f"{label}".rstrip(),
        "CE",
    ]
    tag = 1
    feed_tag = None
    for i in range(n_rod):
        phi = 2 * math.pi * i / n_rod
        x, y = (ring * math.cos(phi), ring * math.sin(phi)) if n_rod > 1 else (0, 0)
        x, y = _clean((x, y))

        def p(z, x=x, y=y):
            return (x, y, z)

        e1 = 3 * h
        e2 = e1 + 12 * h
        pieces = [
            (int(round((depth - 2 * h) / (2 * h))), p(-depth), p(-2 * h), a_rise),
            (1, p(-2 * h), p(0.0), a_rise),
            (3, p(0.0), p(e1), a_node),
            (4, p(e1), p(e2), a_rad),
            (seg_rad * m, p(e2), p(height), a_rad),
        ]
        for k, (n, a, b, r) in enumerate(pieces):
            lines.append(_gw(tag, n, a, b, r))
            if i == 0 and k == 2:
                feed_tag = tag
            tag += 1
    lines += [
        "GE -1",
        f"FR 0,1,0,0,{freq:g}",
        f"GN 2,0,0,0,{eps:g},{sig:g}",
        f"EX 0,{feed_tag},1,2,1.,0.",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"
