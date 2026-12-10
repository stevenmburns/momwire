"""momwire#2318: a restricted buried fill evaluates only the above-ground
remainder's raised pairs (B1, `_below_interface._crossing_above_remainder`)
that are observed on its rows.

A sector route fills one sector's rows. The raised-pair correction used to
be formed for every listed pair and then cut to the kept rows, so on r64 (a
vertical over 64 buried radials) the route evaluated 58,499 pairs to keep
1,232. A pair writes only the rows of the bases resting on its observer
segment, and the kept basis rows are whole supports inside the observer set,
so the pairs observed elsewhere can be dropped first.

These tests drive the routine with stand-ins for the solver's two pair
callables, so they count which pairs reach the correction and check that the
kept rows are the unrestricted call's rows bit for bit. The real fills' rows
are pinned against the full fill by
`test_crossing_above_rule_1860.test_restricted_rows_are_the_full_fills_rows`.
"""

from __future__ import annotations

import numpy as np

from momwire import _below_interface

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
