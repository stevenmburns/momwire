"""Invented decks whose global Sommerfeld ACA stagnates on the SHIPPED lattice
(momwire#2543), shared by the #973 guard tests.

momwire#2525's finer outer theta steps left one banked catalog cell still
stagnating, and the guard tests reached the fallback through
`pre_2525_lattice`, which patches a lattice nobody ships back in. These two
decks need no patch. Both are two 10 m half-wave dipoles for a 20 m wave over
(13, 0.005 S/m) Sommerfeld ground, fed in quadrature, with round dimensions
chosen here rather than taken from any catalog or user deck:

* ``crossed``: crossed at their centres, 6.0 m and 6.1 m up (a turnstile).
* ``tee``: a T seen from above, both 8 m up. One lies along x, the other
  along y, 0.5 m beyond the first one's end.

The stagnation is total: the probe reads ~1.0, the factorisation stops at
rank 9 or less of 80, and the currents it serves with the check off are 5 to
6 % from dense. Measured while choosing them: the verdict holds at every
combination of -5/0/+5 % in height, length and wavelength with -1/0/+1
segment on each wire (243 cells a deck, on 1 and 4 threads).

BOTH FEEDS MUST STAY DRIVEN. What the low-rank route drops is the second
dipole's own remainder block, whole (error equal to the block's largest entry,
while the other three blocks are approximated). An error taken at the first
port alone, or with only the first feed driven, reads 1e-5 or less and measures
nothing. Compare the whole current or impedance vector.

The healthy siblings are the same two dipoles moved apart, where the ACA
converges on its own: side by side 10 m apart, and the T's stem 3 m beyond the
end.
"""

import numpy as np


def _two_dipoles(first, second):
    """Two 40-segment dipoles, each centre-fed, the second 90 degrees behind."""
    return dict(
        wires=[np.array(first, dtype=float), np.array(second, dtype=float)],
        n_per_edge_per_wire=[[40], [40]],
        feeds=[(0, 5.0, 1.0 + 0j), (1, 5.0, 1.0j)],
        wavelength=20.0,
        wire_radius=0.001,
        ground_z=0.0,
        ground_eps=(13.0, 0.005),
        ground_model="sommerfeld",
        degree=2,
    )


STAGNANT = {
    "crossed": _two_dipoles(
        [(-5.0, 0.0, 6.0), (5.0, 0.0, 6.0)], [(0.0, -5.0, 6.1), (0.0, 5.0, 6.1)]
    ),
    "tee": _two_dipoles(
        [(-5.0, 0.0, 8.0), (5.0, 0.0, 8.0)], [(5.5, -5.0, 8.0), (5.5, 5.0, 8.0)]
    ),
}

HEALTHY_SIBLING = {
    "crossed": _two_dipoles(
        [(-5.0, 0.0, 8.0), (5.0, 0.0, 8.0)], [(-5.0, 10.0, 8.0), (5.0, 10.0, 8.0)]
    ),
    "tee": _two_dipoles(
        [(-5.0, 0.0, 8.0), (5.0, 0.0, 8.0)], [(8.0, -5.0, 8.0), (8.0, 5.0, 8.0)]
    ),
}
