"""momwire#1783: SG's below-class field-form remainder
(`_sinusoidal_mp.remainder_Q_field`) must scatter its raised pairs onto the
segments that raised them.

`remainder_raised_pairs` is handed the CLASS's own arrays, so the `(I, J)` it
returns are positions in the class list `segs`. The suspicion was that they
were then mapped through a table keyed by GLOBAL segment id, which is the
identity only when the class is a prefix of the deck (`hub_deck` at 5 cm
depth, whose buried wires come first). This deck is the same structure with the mast
listed FIRST, so every buried segment's global id differs from its class
position and a wrong mapping drops or misplaces the pairs.

The gate is the raised-pair set itself against an independent reading: the
pairs the lister returned, taken through `segs` (class position -> global
id), must be exactly the pairs the fill scatters, and every scattered segment
must be a buried one.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire import _sinusoidal_mp
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

from test_crossing_serve_524 import hub_deck as _hub_deck

pytestmark = [
    pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode"),
    pytest.mark.skipif(
        not _sinusoidal_mp._HAVE_FIELD_MOMENTS,
        reason="the field-form remainder needs the accelerator",
    ),
]


# 5 cm deep: the radials' 0.5 m segments sit close enough to the surface for
# the pair rule to raise them (229 pairs at order 5); at hub_deck's own 15 cm
# it raises none, and the gate would measure nothing.
DEPTH = 0.05


def hub_deck():
    return _hub_deck(depth=DEPTH)


def _mast_first():
    """`hub_deck` with the mast (its last wire) moved to index 0: the same
    antenna, the buried class no longer a prefix of the segment list."""
    d = hub_deck()
    last = len(d["wires"]) - 1
    perm = [last, *range(last)]  # new index -> old index
    new_of = {old: new for new, old in enumerate(perm)}
    d["wires"] = [d["wires"][o] for o in perm]
    d["n_per_edge_per_wire"] = [d["n_per_edge_per_wire"][o] for o in perm]
    d["junctions"] = [[(new_of[w], end) for w, end in j] for j in d["junctions"]]
    d["feeds"] = [(new_of[w], arc, v) for w, arc, v in d["feeds"]]
    return d


def _fill_with_probes(build, monkeypatch):
    """Solve `build` on SG, recording the class list, the lister's pairs and
    the pairs the remainder scatters. Returns (z, record)."""
    rec = {"scattered": [], "inside": False}
    q_field = _sinusoidal_mp.remainder_Q_field
    lister = _sinusoidal_mp.remainder_raised_pairs
    scatter = _sinusoidal_mp.scatter_pair_moments

    def q_probe(G, starts, jbasis, coef, seg_l, seg_r, tang, h, segs, *a, **kw):
        rec["segs"] = np.asarray(segs).copy()
        rec["inside"] = True
        try:
            return q_field(
                G, starts, jbasis, coef, seg_l, seg_r, tang, h, segs, *a, **kw
            )
        finally:
            rec["inside"] = False

    def lister_probe(*a, **kw):
        out = lister(*a, **kw)
        if rec["inside"]:
            rec["listed"] = tuple(np.asarray(x).copy() for x in out)
        return out

    def scatter_probe(G, starts, jbasis, coef, gi, gj, dJ, scale):
        if rec["inside"]:
            rec["scattered"].append((np.asarray(gi).copy(), np.asarray(gj).copy()))
        return scatter(G, starts, jbasis, coef, gi, gj, dJ, scale)

    monkeypatch.setattr(_sinusoidal_mp, "remainder_Q_field", q_probe)
    monkeypatch.setattr(_sinusoidal_mp, "remainder_raised_pairs", lister_probe)
    monkeypatch.setattr(_sinusoidal_mp, "scatter_pair_moments", scatter_probe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = SinusoidalGalerkinSolver(**build).compute_impedance()
    return complex(out[0] if isinstance(out, tuple) else out), rec


@pytest.mark.parametrize("spelling", ["prefix", "mast_first"])
def test_raised_pairs_land_on_the_segments_that_raised_them(spelling, monkeypatch):
    build = hub_deck() if spelling == "prefix" else _mast_first()
    _z, rec = _fill_with_probes(build, monkeypatch)
    segs = rec["segs"]
    I, J, _Q = rec["listed"]
    assert I.size > 0, "the deck must raise pairs, or the gate measures nothing"
    if spelling == "mast_first":
        # the premise: the class is not a prefix, so a global-id table is
        # not the identity on class positions
        assert not np.array_equal(segs, np.arange(segs.size))
    assert I.max() < segs.size and J.max() < segs.size  # class positions
    want = set(zip(segs[I].tolist(), segs[J].tolist()))
    got = set()
    for gi, gj in rec["scattered"]:
        got |= set(zip(gi.tolist(), gj.tolist()))
    assert got == want
    buried = set(segs.tolist())
    assert all(a in buried and b in buried for a, b in got)


def test_the_two_spellings_agree():
    """The same antenna listed in two orders: the feed-point impedance does
    not depend on which wire the deck names first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        za = SinusoidalGalerkinSolver(**hub_deck()).compute_impedance()
        zb = SinusoidalGalerkinSolver(**_mast_first()).compute_impedance()
    za = complex(za[0] if isinstance(za, tuple) else za)
    zb = complex(zb[0] if isinstance(zb, tuple) else zb)
    assert abs(za - zb) <= 1e-9 * abs(za), (za, zb)
