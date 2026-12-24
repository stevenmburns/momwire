"""momwire#2407: identical edges share one same-edge block, bit for bit.

A broken array has four edges an element, most of them copies of one another,
so the swept fills build each distinct edge's static and regular moments once
(`_same_edge_groups`) and write them into every copy. The gate: the sweep with
grouping on equals, bit for bit, the sweep with every edge its own group.
Invented decks only.
"""

import numpy as np
import pytest

import momwire.bspline as bs
from momwire import BSplineSolver

WL = 299.792458 / 14.0


def _row(n_el=4, n_seg=11, **extra):
    wires = [
        np.array([(i * 0.5 * WL, -5.0, 10.0), (i * 0.5 * WL, 5.0, 10.0)])
        for i in range(n_el)
    ]
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=[[n_seg]] * n_el,
        feeds=[(1, None, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=1e-3,
        feed_break=True,
        pair_reuse=False,
        **extra,
    )


def _singletons(edges):
    return [[e] for e in range(len(edges))]


def test_groups_are_identical_inputs_in_list_order():
    a = np.array([0.0, 1.0, 2.0])
    b = np.array([0.0, 1.0, np.nextafter(2.0, 3.0)])
    edges = [("x", a, 1e-3), ("y", b, 1e-3), ("z", a.copy(), 1e-3), ("w", a, 2e-3)]
    assert bs._same_edge_groups(edges) == [[0, 2], [1], [3]]


@pytest.mark.parametrize(
    "extra",
    [{}, {"ground_z": 0.0}, {"extended_kernel": True}, {"exact_kernel": True}],
    ids=["free", "pec", "ek", "per-k"],
)
def test_grouped_sweep_is_bit_identical(monkeypatch, extra):
    k = 2 * np.pi / WL * np.array([0.99, 1.0, 1.01])
    s = _row(**extra)
    geom = s._build_geometry()
    edges = s._edge_ingredients(geom)
    # the grouping acts on this deck: fewer distinct edges than edges
    assert len(bs._same_edge_groups(edges)) < len(edges)
    grouped = np.asarray(s.compute_impedance_swept(k))
    monkeypatch.setattr(bs, "_same_edge_groups", _singletons)
    alone = np.asarray(_row(**extra).compute_impedance_swept(k))
    assert grouped.tobytes() == alone.tobytes()
