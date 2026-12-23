"""momwire#2407: `feed_break` and bs2's `pair_reuse` census.

A halved fed segment cuts each broken element's wire into four edges (the
run before the break, the two halves, the run after). Pairs of one element
across the break are then the off-edge kernel's, not the same-edge routine's,
and two kinds of them used to be their own classes in EVERY element, so a
broken array paid for them once per element (measured, Haswell avx2, 4
threads: a 16-element row centre fed, 41 segments an element, filled 1.65x
the flag-off plan's time; 653 classes became 1,966 and the groups' kernel
pairs 1,230 became 13,107):

- the NEAR pairs of two edges (the halves against their neighbours), and
- the TIER TIES: on a uniform wire the full-length segments either side of
  the break sit a whole number of lengths apart, so the pairs 16 lengths
  apart sit exactly on the default ladder's threshold (16.0).

THE NEAR KEY keys a near pair of two edges on its invariants' exact bits, and
THE TIER TAG keys a tie on its own tier by the kernel's rule
(`_bspline_pair_reuse_core.cpp`), so the congruent elements share both again
and no member can take another tier than its representative. The decks are
invented.
"""

from __future__ import annotations

import numpy as np
import pytest

import momwire.bspline as bs
from momwire.bspline import BSplineSolver

pytestmark = [
    pytest.mark.reach(9),
    pytest.mark.skipif(
        bs._acc is None or not hasattr(bs._acc, "bspline_reuse_set_own_rule_probe"),
        reason="bs2's pair-reuse census (with the own-rule probe) is not built",
    ),
]

WL = 299.792458 / 14.0
A = 1e-3


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)
    monkeypatch.delenv("MOMWIRE_X_PAIR_REUSE", raising=False)
    bs._acc.bspline_reuse_cache_clear()
    bs._acc.bspline_reuse_set_own_rule_probe(0)
    yield
    bs._acc.bspline_reuse_set_own_rule_probe(0)
    bs._acc.bspline_reuse_cache_clear()


def _row(n_elem=8, nseg=41, fed=4, dx=0.5 * WL, y0=0.0):
    wires = [
        np.array([(i * dx, y0 - 5.0, 10.0), (i * dx, y0 + 5.0, 10.0)])
        for i in range(n_elem)
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[nseg]] * n_elem,
        feeds=[(fed, None, 1.0 + 0j)],
        wavelength=WL,
        wire_radius=A,
    )


def _solver(**kw):
    return BSplineSolver(feed_break=True, pair_reuse=True, **kw)


def _plan(s):
    plan = s._reuse_plan(s._build_geometry())
    assert plan is not None, s.pair_reuse_declined
    return plan


def _tier(geom, rows, cols, thresholds):
    """The kernel's tier of each (row, col) pair, its rule in numpy on the
    kernel's arithmetic (`pair_tier_table`)."""
    L, R = geom["seg_l"], geom["seg_r"]
    c = 0.5 * (L + R)
    d = R - L
    ln = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
    m = c[rows] - c[cols]
    dm = np.sqrt(m[:, 0] * m[:, 0] + m[:, 1] * m[:, 1] + m[:, 2] * m[:, 2])
    ratio = dm / np.maximum(ln[rows], ln[cols])
    return sum((ratio >= t).astype(int) for t in thresholds)


def _element_census(s, plan, geom, n_elem):
    """Each element's classes of its pairs of two edges (the break's: near
    pairs, ties and the rest; the same-edge routine's near singles are each
    edge's own, flag off as on, and are left out)."""
    off = np.asarray(geom["seg_offsets"])
    edge = np.empty(int(geom["n_segs_total"]), dtype=int)
    for e, sl in enumerate(s._same_edge_slices(geom)):
        edge[sl] = e
    per = []
    for e in range(n_elem):
        idx = np.arange(off[e], off[e + 1])
        two = edge[idx][:, None] != edge[idx][None, :]
        per.append(np.asarray(plan.classes_of(0, idx, idx))[two])
    return per


def test_congruent_broken_elements_share_their_own_pairs():
    """Every element's pairs with itself, the break's near pairs and ties
    included, are the first element's classes: one census of them, not one
    per element. Under the probe (the plan before) they are not."""
    s = _solver(**_row())
    geom = s._build_geometry()
    assert len(s._same_edge_slices(geom)) == 4 * 8  # every element broken
    per = _element_census(s, _plan(s), geom, 8)
    for c in per[1:]:
        assert np.array_equal(c, per[0])
    bs._acc.bspline_reuse_cache_clear()
    bs._acc.bspline_reuse_set_own_rule_probe(3)
    s = _solver(**_row())
    per = _element_census(s, _plan(s), s._build_geometry(), 8)
    assert not np.array_equal(per[1], per[0])


@pytest.mark.parametrize("probe", [1, 2])
def test_each_rule_alone_leaves_classes_per_element(probe):
    """The near key and the tier tag are each needed: either probe alone
    leaves some of an element's pairs its own."""
    bs._acc.bspline_reuse_set_own_rule_probe(probe)
    s = _solver(**_row())
    per = _element_census(s, _plan(s), s._build_geometry(), 8)
    assert not np.array_equal(per[1], per[0])


def test_the_classes_cost_less_than_the_plan_before():
    s = _solver(**_row())
    new = _plan(s).stats()
    bs._acc.bspline_reuse_cache_clear()
    bs._acc.bspline_reuse_set_own_rule_probe(3)
    old = _plan(_solver(**_row())).stats()
    assert new["near_pairs"] < old["near_pairs"]
    assert new["rep_evals"] < old["rep_evals"] / 2


def test_no_member_takes_another_tier_than_its_representative():
    """Every class of off-edge pairs, tier ties included, holds pairs of one
    kernel tier: the rule on each member's own geometry. A translated row (y0 off the axis,
    so the elements' coordinates round differently) and a row at the axis."""
    for y0 in (0.0, 1.37):
        bs._acc.bspline_reuse_cache_clear()
        s = _solver(**_row(y0=y0))
        geom = s._build_geometry()
        plan = _plan(s)
        n = int(geom["n_segs_total"])
        idx = np.arange(n)
        cls = np.asarray(plan.classes_of(0, idx, idx)).ravel()
        rows, cols = np.divmod(np.arange(n * n), n)
        # The off-edge kernel's pairs: the same-edge routine reads no tier.
        edge = np.empty(n, dtype=int)
        for e, sl in enumerate(s._same_edge_slices(geom)):
            edge[sl] = e
        two = edge[rows] != edge[cols]
        cls, rows, cols = cls[two], rows[two], cols[two]
        thr = [t for t, _q in bs._normalize_ladder(s.pair_order_ladder, s.n_qp_pair)]
        tier = _tier(geom, rows, cols, thr)
        order = np.argsort(cls, kind="stable")
        c_s, t_s = cls[order], tier[order]
        first = np.r_[True, c_s[1:] != c_s[:-1]]
        rep_t = np.maximum.accumulate(np.where(first, np.arange(c_s.size), 0))
        assert np.array_equal(t_s, t_s[rep_t])


def test_pair_reuse_moves_the_broken_rows_z_within_its_drift():
    """pair_reuse on against off, both broken: within the feature's stated
    bs2 drift (2e-9), at the axis and translated off it."""
    for y0 in (0.0, 1.37):
        kw = _row(y0=y0)
        on = np.asarray(_solver(**kw).compute_impedance()[0])
        off = BSplineSolver(feed_break=True, pair_reuse=False, **kw)
        off = np.asarray(off.compute_impedance()[0])
        assert np.max(np.abs(on - off)) / np.max(np.abs(off)) <= 2e-9
