"""The premise of running bs2's `reuse_values` groups side by side
(momwire#2256): every class the groups evaluate is written by exactly one
group, so the groups' writes are disjoint and the order they finish in
cannot reach a value.

`reuse_values` (`_bspline_fill_core.cpp`) evaluates the plan's off-edge
groups in one `schedule(dynamic, 1)` loop, each writing its classes'
values; the same-edge routine writes the apart classes after the loop. That
is byte-identical to the serial loop only while `build_groups`
(`_pair_reuse_core.cpp`) puts each non-apart class in one group and no
apart class in any. A change there that listed a class twice would make
two threads write one value from two differently shaped kernel calls (each
block trims its own ladder), and only a byte sweep at several thread
counts could see it. This pins the invariant on the plan itself, direct
and image blocks, on invented decks: tapered elements (radius steps) in
free space and over a PEC plane.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import bspline as bs
from momwire.bspline import BSplineSolver

pytestmark = pytest.mark.skipif(
    bs._acc is None or not hasattr(bs._acc, "bspline_reuse_plan"),
    reason="bs2's pair-reuse census is not built",
)

LAM = 21.0
# Each element: three collinear wires, thin-thick-thin, one segment length
# throughout (so congruent pairs repeat), 0.2 lambda apart.
SECTIONS = ((1.6, 16, 0.0060), (6.4, 64, 0.0090), (1.6, 16, 0.0060))


@pytest.fixture(autouse=True)
def _fresh_plans():
    bs._acc.bspline_reuse_cache_clear()
    yield
    bs._acc.bspline_reuse_cache_clear()


def tapered_row(n_el=4, height=None):
    wires, n_seg, radii = [], [], []
    z = 0.0 if height is None else height
    total = sum(L for L, _n, _a in SECTIONS)
    for i in range(n_el):
        x = 0.2 * LAM * i
        y = -total / 2
        for L, n, a in SECTIONS:
            wires.append(np.array([[x, y, z], [x, y + L, z]]))
            n_seg.append([n])
            radii.append(a)
            y += L
    kw = {} if height is None else {"ground_z": 0.0}
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=n_seg,
        feeds=[(1, None, 1.0 + 0j)],
        wavelength=LAM,
        wire_radius=radii,
        pair_reuse=True,
        **kw,
    )


@pytest.mark.parametrize("height", [None, 6.0], ids=["free-space", "pec-image"])
def test_each_class_is_written_by_one_group_or_the_same_edge_routine(height):
    s = tapered_row(height=height)
    plan = s._reuse_plan(s._build_geometry())
    assert plan is not None, s.pair_reuse_declined
    assert plan.image == (height is not None)
    groups = plan.groups()
    # more than one group, or the loop would not run side by side at all
    assert len(groups) > 1
    blocks = plan.group_blocks()
    if height is not None:
        assert set(blocks.tolist()) == {0, 1}
    written = np.zeros(plan.classes, dtype=np.int64)
    for obs, src, cls, at in groups:
        np.add.at(written, cls, 1)
        # each class's value comes from inside its own group's call
        assert np.all((at >= 0) & (at < obs.size * src.size))
    apart_cls, _rep = plan.apart()
    assert apart_cls.size > 0
    assert np.all(written[apart_cls] == 0)
    written[apart_cls] += 1
    assert np.all(written == 1), np.flatnonzero(written != 1)[:10]
