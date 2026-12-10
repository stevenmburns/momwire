"""momwire#2314: the decks of the sweep, parametrised by (a, Delta, f).

`two_node_deck`'s pairs (`tests/test_crossing_serve_524.py`, grade 1) with the
wire radius `a`, the NODE-ADJACENT segment `Delta` (the 0.1 m edges on each
side of the node split into n = 0.1 / Delta segments; every other edge as
grade 1 has it) and the frequency `f`. Everything else is #2209's
construction (`scratch/2209-many-radials/pb4.py`, `tests/test_razor_multi_node_1149.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from test_buried_serve_553 import SOIL_A  # noqa: E402
from test_crossing_serve_524 import _COLLAPSE_N_QP  # noqa: E402

C0 = 299_792_458.0
NODE_EDGE = 0.1


def grade(delta):
    n = int(round(NODE_EDGE / delta))
    assert abs(n * delta - NODE_EDGE) < 1e-12, delta
    below = ([-2.0, -0.5, -NODE_EDGE], [3, 2, n])
    above = ([NODE_EDGE, 0.5, 10.0], [n, 2, 19])
    return below, above


def pieces(delta):
    (bz, nb), (az, na) = grade(delta)
    below = np.array([(0.0, 0.0, z) for z in bz + [0.0]])
    above = np.array([(0.0, 0.0, z) for z in [0.0] + az])
    return below, above, list(nb), list(na)


def two_node(a, delta, f_mhz, d, *, soil=SOIL_A, m=1):
    """`two_node_deck(d)` at (a, delta, f), every segment count times m."""
    below, above, nb, na = pieces(delta)
    shift = np.array([d, 0.0, 0.0])
    return dict(
        wires=[below, above, below + shift, above + shift],
        n_per_edge_per_wire=[[n * m for n in e] for e in (nb, na, nb, na)],
        junctions=[[(0, "end"), (1, "start")], [(2, "end"), (3, "start")]],
        feeds=[(1, 4.3333333333, 1 + 0j)],
        wavelength=C0 / (f_mhz * 1e6),
        wire_radius=a,
        ground_z=0.0,
        ground_eps=soil,
        ground_model="sommerfeld",
    )


def two(a, delta, f_mhz, d, m):
    """A3's deck: ports above on rod 1 (4.5) and BURIED on rod 2 (1.0)."""
    out = two_node(a, delta, f_mhz, d, m=m)
    out["feeds"] = [(1, 4.5, 1 + 0j), (2, 1.0, 1 + 0j)]
    return out


def pair_decks(a, delta, f_mhz, d, spelling):
    """(crossing kwargs, truth kwargs): `test_g524_8`'s construction at eps~ = 1."""
    below, above, nb, na = pieces(delta)
    shift = np.array([d, 0.0, 0.0])
    feed, top = 4.3333333333, 10.0
    line = np.vstack([below, above[1:]])
    if spelling == "A":
        rod2, mono2, nb2, na2 = below + shift, above + shift, nb, na
        j2, f2 = [(2, "end"), (3, "start")], feed
        truth2, n2, tf2 = line + shift, nb + na, 2.0 + feed
    else:
        rod2, mono2 = below[::-1] + shift, above[::-1] + shift
        nb2, na2 = nb[::-1], na[::-1]
        j2, f2 = [(2, "start"), (3, "end")], top - feed
        truth2, n2, tf2 = line[::-1] + shift, (nb + na)[::-1], top - feed
    common = dict(
        wavelength=C0 / (f_mhz * 1e6), wire_radius=a, n_qp_pair=_COLLAPSE_N_QP
    )
    cross = dict(
        wires=[below, above, rod2, mono2],
        n_per_edge_per_wire=[nb, na, nb2, na2],
        junctions=[[(0, "end"), (1, "start")], j2],
        feeds=[(1, feed, 1 + 0j), (3, f2, 1 + 0j)],
        ground_z=0.0,
        ground_eps=(1.0, 0.0),
        ground_model="sommerfeld",
        **common,
    )
    truth = dict(
        wires=[line, truth2],
        n_per_edge_per_wire=[nb + na, n2],
        feeds=[(0, 2.0 + feed, 1 + 0j), (1, tf2, 1 + 0j)],
        **common,
    )
    return cross, truth
