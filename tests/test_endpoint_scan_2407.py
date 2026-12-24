"""momwire#2407: the symmetry search's endpoint index, scan or k-d tree.

`_first_vertex_index` scans the wire endpoints in numpy up to
`_ENDPOINT_SCAN_MAX_WIRES` wires and builds a scipy k-d tree above it, so the
feed_break symmetry search (run on every deck) does not import scipy.spatial
for a small deck. The two must accept the same wires in the same order: here
`find_group` is run with each path forced, on the rotational and mirror test
decks and on decks past the threshold, and must answer identically.
Invented decks only.
"""

import math

import numpy as np
import pytest
from test_rotational_higher_order_2340 import screen
from test_rotational_mirrors_2238 import _moved, cage, headed, radials

import momwire._rotational_symmetry as rs
from momwire import _mirror_symmetry as ms


def _fan(n, arm=10.0):
    """A mast over `n` radials, the 400-radial case of momwire#2407."""
    out = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])]
    for i in range(n):
        t = 2 * math.pi * i / n
        out.append(
            np.array([(0.0, 0.0, 0.0), (arm * math.cos(t), arm * math.sin(t), 0.0)])
        )
    return out


def _lattice(m):
    """An edge-built square lattice, every other row drawn backwards, so some
    images are found reversed (the momwire#1897 shape)."""
    out = []
    for i in range(m + 1):
        for j in range(m):
            h = np.array([(j - m / 2, i - m / 2, 0.0), (j + 1 - m / 2, i - m / 2, 0.0)])
            v = np.array([(i - m / 2, j - m / 2, 0.0), (i - m / 2, j + 1 - m / 2, 0.0)])
            out += [h[::-1] if i % 2 else h, v]
    return out


def _grid(side):
    return [
        np.array([(i * 10.0, j * 12.0 - 5.0, 10.0), (i * 10.0, j * 12.0 + 5.0, 10.0)])
        for i in range(side)
        for j in range(side)
    ]


DECKS = {
    "radials16": radials()[0],
    "headed16": headed()[0],
    "cage4": cage()[0],
    "cage6_lifted": cage(6, lift=0.1)[0],
    "screen16": screen()[0],
    "screen16_full": screen(decimals=None)[0],
    "headed_moved": _moved(headed()[0], 17, (0.0, 0.001, 0.0)),
    "radial_lengthened": _moved(radials()[0], 3, (0.001, 0.0, 0.0)),
    "grid3": _grid(3),
    "grid9": _grid(9),
    "lattice6": _lattice(6),
    "fan400": _fan(400),
}


def _group(polylines, rel, max_wires, monkeypatch):
    monkeypatch.setattr(rs, "_ENDPOINT_SCAN_MAX_WIRES", max_wires)
    pls = [np.asarray(p, dtype=float) for p in polylines]
    extent = max(float(np.max(np.abs(p))) for p in pls)
    return ms.find_group(pls, rel * extent)


@pytest.mark.parametrize("rel", ["TOL_REL", "EXACT_REL"])
@pytest.mark.parametrize("name", sorted(DECKS))
def test_both_indexes_find_the_same_group(name, rel, monkeypatch):
    rel = getattr(rs, rel)
    scan = _group(DECKS[name], rel, 10**9, monkeypatch)
    tree = _group(DECKS[name], rel, -1, monkeypatch)
    assert scan == tree


def test_each_path_is_the_one_forced(monkeypatch):
    pls = DECKS["headed16"]
    wires = list(range(len(pls)))
    monkeypatch.setattr(rs, "_ENDPOINT_SCAN_MAX_WIRES", 10**9)
    assert isinstance(rs._first_vertex_index(pls, wires), rs._EndpointScan)
    monkeypatch.setattr(rs, "_ENDPOINT_SCAN_MAX_WIRES", -1)
    assert not isinstance(rs._first_vertex_index(pls, wires), rs._EndpointScan)


def test_the_default_threshold_splits_small_and_large_decks():
    small = DECKS["headed16"]
    assert len(small) <= rs._ENDPOINT_SCAN_MAX_WIRES
    assert isinstance(
        rs._first_vertex_index(small, list(range(len(small)))), rs._EndpointScan
    )
    big = DECKS["fan400"]
    assert not isinstance(
        rs._first_vertex_index(big, list(range(len(big)))), rs._EndpointScan
    )


def test_the_scan_answers_the_ball_query_as_the_tree_does():
    rng = np.random.default_rng(7)
    ends = rng.standard_normal((300, 6))
    from scipy.spatial import cKDTree

    tree, scan = cKDTree(ends), rs._EndpointScan(ends)
    for x in list(ends[:40]) + list(rng.standard_normal((40, 6))):
        for r in (1e-9, 0.5, 1.5):
            assert sorted(scan.query_ball_point(x, r)) == sorted(
                tree.query_ball_point(x, r)
            )
