"""Invented decks for momwire#2238 step 1 (mirror groups in the sector route).

(a) a mast on the z axis, base-fed, over N radials;
(b) the same with a flat zig-zag head in the x-z plane, mirror-symmetric in
    x and closed by a bar that crosses over the axis, so the deck is C2v and
    not C_N for N > 2 (the bar is its own image under the C2 rotation, run
    backwards, which the rotation reading cannot place in an orbit);
(c) a 4-fold cage (C4v): momwire#1897's mast inside four verticals with a
    top ring and spokes;
(d) an off-axis feed on a C_Nv deck.
"""

from __future__ import annotations

import math

import numpy as np


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def radials(n=16, *, arm=0.5, mast=0.48, z0=0.0, n_arm=7, n_mast=12, phase=0.0):
    """`(wires, npe, feeds)`: a mast from (0, 0, z0) up and n radials from
    its foot, fed 0.02 m up the mast."""
    wires = [np.array([(0.0, 0.0, z0), (0.0, 0.0, z0 + mast)])]
    npe = [[n_mast]]
    for i in range(n):
        th = phase + 2 * math.pi * i / n
        wires.append(
            np.array(
                [(0.0, 0.0, z0), (_c(arm * math.cos(th)), _c(arm * math.sin(th)), z0)]
            )
        )
        npe.append([n_arm])
    return wires, npe, [(0, 0.02, 1 + 0j)]


def head(wires, npe, top, *, a=0.2, b=0.08, n_edge=4, n_bar=7):
    """Add a flat zig-zag head in the x-z plane at `top` (the mast's top
    point): two arms, each three edges, mirror images in x, joined at their
    far ends by a bar that crosses over the axis."""
    x0, y0, z = top
    right = np.array(
        [
            (x0, y0, z),
            (x0 + a, y0, z + b),
            (x0 + a / 3, y0, z + 2 * b),
            (x0 + a, y0, z + 3 * b),
        ]
    )
    left = right.copy()
    left[:, 0] = 2 * x0 - left[:, 0]
    bar = np.array([left[-1], right[-1]])
    wires = list(wires) + [right, left, bar]
    npe = list(npe) + [[n_edge] * 3, [n_edge] * 3, [n_bar]]
    return wires, npe


def headed(n=16, **kw):
    """(b): `radials` plus `head` on the mast top."""
    hk = {k: kw.pop(k) for k in ("a", "b", "n_edge", "n_bar") if k in kw}
    wires, npe, feeds = radials(n, **kw)
    top = tuple(wires[0][-1])
    wires, npe = head(wires, npe, top, **hk)
    return wires, npe, feeds


def cage(n=4, *, lift=0.0, move=0.0):
    """(c): momwire#1897's cage: feed stub and mast on the axis (wires 0,
    1), n verticals, n top-ring chords, n spokes."""
    H, FOOT, R = 0.5, 0.05, 0.08
    z0, z1, z2 = lift, lift + FOOT, lift + H
    foot = [
        (
            _c(R * math.cos(2 * math.pi * i / n)) + (move if i == 1 else 0.0),
            _c(R * math.sin(2 * math.pi * i / n)),
        )
        for i in range(n)
    ]
    wires = [
        np.array([(0.0, 0.0, z0), (0.0, 0.0, z1)]),
        np.array([(0.0, 0.0, z1), (0.0, 0.0, z2)]),
    ]
    npe = [[3], [10]]
    for x, y in foot:
        wires.append(np.array([(x, y, z1), (x, y, z2)]))
        npe.append([8])
    for i in range(n):
        (ax, ay), (bx, by) = foot[i], foot[(i + 1) % n]
        wires.append(np.array([(ax, ay, z2), (bx, by, z2)]))
        npe.append([3])
    for x, y in foot:
        wires.append(np.array([(0.0, 0.0, z1), (x, y, z1)]))
        npe.append([3])
    return wires, npe, [(0, 0.025, 1 + 0j)]
