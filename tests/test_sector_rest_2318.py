"""momwire#2318: a restricted buried fill evaluates only the above-ground
remainder's raised pairs (B1, `_below_interface._crossing_above_remainder`)
that are observed on its rows.

A sector route fills one sector's rows. The raised-pair correction used to
be formed for every listed pair and then cut to the kept rows, so on r64 (a
vertical over 64 buried radials) the route evaluated 58,499 pairs to keep
1,232. A pair writes only the rows of the bases resting on its observer
segment, and the kept basis rows are whole supports inside the observer set,
so the pairs observed elsewhere can be dropped first.

Two later cuts, which move no number either, are pinned at the end: the B1
rule lists only the observed pairs to begin with (its dilation's `unique`
over every pair was the rest of the route's B1 cost), and the plan decides
the grazing passes it would refuse on the cloud's shallowest nodes
(`_below_interface.grazing_certain`) instead of walking every pair of a
cloud it then throws away.

The first two tests drive the routine with stand-ins for the solver's two pair
callables, so they count which pairs reach the correction and check that the
kept rows are the unrestricted call's rows bit for bit. The real fills' rows
are pinned against the full fill by
`test_crossing_above_rule_1860.test_restricted_rows_are_the_full_fills_rows`.
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _below_interface, _features, _rotational_symmetry, bspline
from momwire._accel import acc
from momwire import _below_geometry as _bg
from momwire.deck import build_solver, parse

_linux = pytest.mark.skipif(
    sys.platform != "linux", reason="bit identity is Linux's contract alone"
)

N_SEG = 6  # one basis per segment in the stand-ins: basis m rests on segment m


def _pairs():
    """Raised pairs over every observer, sorted by observer then source, as
    the rule lists them; orders vary so a dropped or reordered pair shows."""
    I, J = np.meshgrid(np.arange(N_SEG), np.arange(N_SEG), indexing="ij")
    keep = np.abs(I - J) <= 2
    I, J = I[keep].astype(np.int64), J[keep].astype(np.int64)
    return I, J, (8 + (I + 2 * J) % 5).astype(np.int64)


def _fill(obs_a_idx, basis_rows):
    seen = []

    def pair_entries(supp_seg, polys, n_seg, I, J):
        return np.unique(I * supp_seg.shape[0] + J)

    def pair_correction(side, geom, supp_seg, polys, grid, pairs, entries):
        I, J, Q = pairs
        seen.append((I.copy(), J.copy(), Q.copy()))
        val = (1.0 + I) / 3.0 + 1j * np.sqrt(1.0 + J) * Q
        np.add.at(side, np.searchsorted(entries, I * supp_seg.shape[0] + J), val)
        # a second sweep onto the same entries, so the summation order counts
        np.add.at(side, np.searchsorted(entries, I * supp_seg.shape[0] + J), val / 7.0)

    def narrow(idx, keep, obs, t_obs, W):
        return obs, t_obs, W

    def sub_field_galerkin(*args):
        return None

    supp_seg = np.arange(N_SEG, dtype=np.int64)[:, None]
    polys = np.ones((N_SEG, 1, 3))
    Z = np.zeros((N_SEG, N_SEG), dtype=np.complex128)
    a_idx = np.arange(N_SEG, dtype=np.int64)
    rule = (None, None, None, _pairs(), None)
    _below_interface._crossing_above_remainder(
        Z,
        None,
        rule,
        pair_entries,
        pair_correction,
        {"n_segs_total": N_SEG},
        supp_seg,
        polys,
        a_idx,
        obs_a_idx,
        narrow,
        sub_field_galerkin,
        grid=None,
        ground_z=0.0,
        k_p=1.0,
        cancel_flag=0,
        basis_rows=basis_rows,
        row_of=None,
    )
    return Z, seen


def test_a_restricted_fill_corrects_only_its_observed_pairs():
    rows = np.array([1, 2, 4], dtype=np.int64)
    full, seen_full = _fill(np.arange(N_SEG, dtype=np.int64), None)
    part, seen_part = _fill(rows, rows)
    I, J, Q = _pairs()
    assert [p.size for p in seen_full[0]] == [I.size] * 3
    on = np.isin(I, rows)
    # the observed pairs only, in the listed order
    for got, want in zip(seen_part[0], (I[on], J[on], Q[on]), strict=True):
        assert np.array_equal(got, want)
    assert seen_part[0][0].size < I.size
    # the kept rows are the unrestricted call's, bit for bit; the rest zero
    assert np.array_equal(part[rows], full[rows])
    others = np.setdiff1d(np.arange(N_SEG), rows)
    assert np.all(part[others] == 0.0)


def test_a_restriction_with_no_observed_pair_corrects_nothing():
    part, seen = _fill(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    assert seen == []
    assert np.all(part == 0.0)


# --- the rule lists only the observed pairs, and the plan's grazing probe ---
#
# The two cuts below (momwire#2318) move no number: the rule lists, for a
# restricted fill, exactly the full list's pairs with those observers, and
# the plan decides the grazing passes it would refuse on a subset first. Each
# is pinned twice: at its own level (the list, the plan), and at the
# production seam, where the route's compact Z is compared byte for byte with
# the same fill with the cut taken out (the pre-#2318 code path).

ROT = "MOMWIRE_X_ROTATIONAL_SYMMETRY"
_DATA = Path(__file__).resolve().parent / "data" / "symmetry_rows_2320"


def _solver(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_solver(
            parse((_DATA / f"{name}.nec").read_text()), basis="bs2"
        ).solver


@pytest.fixture
def no_features(monkeypatch):
    for f in _features.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside; this module's subject is the route's own machinery, so
    # it runs on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    return monkeypatch


def _above(solver):
    geom = solver._build_geometry()
    return geom, np.flatnonzero(~solver._below_segments(geom))


@pytest.mark.parametrize("name", ["r16", "r16h"])
def test_the_rules_observed_pairs_are_the_full_lists(name):
    s = _solver(name)
    geom, a_idx = _above(s)
    seg_l, seg_r = geom["seg_l"][a_idx], geom["seg_r"][a_idx]
    I, J, Q = s._remainder_qp_pairs(seg_l, seg_r, s.ground_z)
    assert I.size > 0, "the deck lists no raised pair: nothing is pinned"
    rng = np.random.default_rng(2318)
    # the vertical's segments (a route's axial rows), a scattered subset that
    # no route takes, and one segment: the cut must not lean on whole wires
    subsets = [
        np.arange(24),
        np.sort(rng.choice(a_idx.size, a_idx.size // 5, replace=False)),
        np.array([30]),
    ]
    for obs in subsets:
        got = s._remainder_qp_pairs(seg_l, seg_r, s.ground_z, obs=obs)
        on = np.isin(I, obs)
        assert on.any() and not on.all()
        for g, w in zip(got, (I[on], J[on], Q[on]), strict=True):
            assert g.dtype == w.dtype and np.array_equal(g, w)
    # and the B1 rule that reads it: the observed pairs of the full rule's
    pts, tang, W, pairs, _reads = s._crossing_above_remainder_rule(geom, a_idx)
    obs_idx = a_idx[subsets[1]]
    p2, t2, W2, pairs2, _reads2 = s._crossing_above_remainder_rule(geom, a_idx, obs_idx)
    assert np.array_equal(p2, pts) and np.array_equal(t2, tang)
    assert np.array_equal(W2, W)
    on = np.isin(pairs[0], obs_idx)
    for g, w in zip(pairs2, (p[on] for p in pairs), strict=True):
        assert np.array_equal(g, w)


def _route_fill(name, *, full_rule=False, no_probe=False):
    """The route's compact Z (the production seam, `sector_fill`), its row
    map and the port admittance, with either cut taken out on request."""
    cap = {}
    orig = _rotational_symmetry.sector_fill

    def grab(*a, **k):
        Z, row_of = orig(*a, **k)
        cap["Z"], cap["row_of"] = np.array(Z), row_of
        return Z, row_of

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_rotational_symmetry, "sector_fill", grab)
        if full_rule:
            rule = bspline.BSplineSolver._crossing_above_remainder_rule
            mp.setattr(
                bspline.BSplineSolver,
                "_crossing_above_remainder_rule",
                lambda self, geom, a_idx, obs_idx=None: rule(self, geom, a_idx),
            )
        if no_probe:
            mp.setattr(_below_interface, "grazing_certain", lambda *a: False)
        s = _solver(name)
        y = np.array(s.compute_port_solution().y)
    assert s._rotational_map is not None, "the route did not serve"
    return cap["Z"], cap["row_of"], y


@_linux
@pytest.mark.reach(4)
@pytest.mark.skipif(acc is None, reason="needs the accelerator")
@pytest.mark.filterwarnings("ignore::momwire._crossing_fill.CoarseCrossingNode")
@pytest.mark.parametrize("name", ["r16", pytest.param("r16h", marks=pytest.mark.slow)])
def test_the_routes_rows_are_the_uncut_fills_bit_for_bit(no_features, name):
    no_features.setenv(ROT, "1")
    calls = []
    real = _below_interface.grazing_certain

    def counted(*a):
        v = real(*a)
        calls.append(v)
        return v

    no_features.setattr(_below_interface, "grazing_certain", counted)
    rule_calls = []
    real_rule = bspline.BSplineSolver._crossing_above_remainder_rule

    def rule(self, geom, a_idx, obs_idx=None):
        out = real_rule(self, geom, a_idx, obs_idx)
        rule_calls.append(
            (obs_idx is not None, 0 if out[3] is None else out[3][0].size)
        )
        return out

    no_features.setattr(bspline.BSplineSolver, "_crossing_above_remainder_rule", rule)
    Z, row_of, y = _route_fill(name)
    # both cuts ran on this fill: passes decided by the probe, and a rule
    # restricted to the route's observers
    assert any(calls), calls
    assert rule_calls and all(r for r, _n in rule_calls), rule_calls
    no_features.setattr(_below_interface, "grazing_certain", real)
    no_features.setattr(
        bspline.BSplineSolver, "_crossing_above_remainder_rule", real_rule
    )
    Z0, row_of0, y0 = _route_fill(name, full_rule=True, no_probe=True)
    assert np.array_equal(row_of, row_of0)
    assert Z.tobytes() == Z0.tobytes()
    assert np.array_equal(y, y0)


def test_a_certain_refusal_is_one_the_full_plan_raises(no_features):
    """Every pass the probe calls refused, the full serve plan refuses too,
    and the plan the fill gets is the probe-less plan's bytes."""
    s = _solver("r16h")
    geom = s._build_geometry()
    certain = []
    real = _below_interface.grazing_certain

    def confirmed(pb, gz, k_m, pe):
        v = real(pb, gz, k_m, pe)
        if v:
            with pytest.raises(ValueError) as exc:
                _below_interface.serve_plan(
                    gz,
                    geom["seg_l"],
                    geom["seg_r"],
                    np.zeros(0, dtype=np.int64),
                    pb[:0],
                    pb,
                    1.0,
                    k_m,
                    crossing=True,
                    pair_extents=_bg.pair_extents_below,
                )
            assert _below_interface._is_grazing_refusal(exc.value)
        certain.append(v)
        return v

    no_features.setattr(_below_interface, "grazing_certain", confirmed)

    def plan(**kw):
        return _below_interface.plan_buried(
            geom,
            nodes=s._buried_nodes,
            below_segments=s._below_segments,
            buried_medium=s._buried_medium,
            refuse_out_of_scope_fn=s._refuse_buried_out_of_scope,
            crossing_junctions_fn=s._crossing_junctions,
            serve_plan_fn=s._buried_serve_plan,
            below_pairs_fn=s._below_remainder_pairs,
            ground_z=s.ground_z,
            remainder_nodes=s._buried_remainder_nodes,
            **kw,
        )

    with_probe = plan(pair_extents=_bg.plan_pair_extents)
    assert sum(certain) >= 1 and not certain[-1], certain
    without = plan()

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(map(same, a, b))
        if isinstance(a, np.ndarray):
            return a.dtype == b.dtype and a.tobytes() == b.tobytes()
        return a == b

    assert same(tuple(with_probe), tuple(without))


def test_the_probe_keeps_its_margin():
    """A subset clear of the floor, or under it by less than the margin, or
    reaching past the cap, promises nothing; well under the floor inside the
    cap is certain."""
    floor = math.radians(_below_interface._sommerfeld_below._SOMM_BELOW_TH_MIN_DEG)
    k_m = 1.0 + 0.0j
    cap = _below_interface.plan_r1_cap(
        _below_interface._sommerfeld_below.below_r1_cap(k_m)
    )
    pts = np.array([[0.0, 0.0, -0.01], [1.0, 0.0, -0.01]])

    def extents(r1, th):
        return lambda x, y, d, **kw: (r1, th)

    def certain(r1, th):
        return _below_interface.grazing_certain(pts, 0.0, k_m, extents(r1, th))

    assert certain(0.5 * cap, 0.5 * floor)
    assert not certain(0.5 * cap, floor)
    assert not certain(0.5 * cap, floor * (1.0 - 1e-9))
    assert not certain(cap, 0.5 * floor)
    assert not certain(0.5 * cap, float("nan"))


def test_the_probe_walks_the_shallowest_nodes():
    n = _below_interface._GRAZING_PROBE_NODES
    rng = np.random.default_rng(7)
    pts = np.column_stack(
        [
            rng.uniform(-5, 5, 3 * n),
            rng.uniform(-5, 5, 3 * n),
            -rng.uniform(0, 1, 3 * n),
        ]
    )
    seen = {}

    def extents(x, y, d, **kw):
        seen["d"] = np.array(d)
        return 1.0, 1.0

    _below_interface.grazing_certain(pts, 0.0, 1.0 + 0.0j, extents)
    assert seen["d"].size == n
    assert seen["d"].max() <= np.sort(-pts[:, 2])[n - 1]
