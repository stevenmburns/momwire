"""momwire#1130 (#1173 U4): the dense factor's finiteness check holds no
N-squared temporary.

`lu_factor` factors an F-ordered Z in place (`overwrite_a`, #1184 / #1798),
so the 2.0x Z the issue measured is gone; what was left at the factor was
scipy's `check_finite`, `np.isfinite(Z).all()`, an n-by-n bool beside Z
(1/16 of it). `_lapack._all_finite` gives the same verdict by slabs.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
import scipy.linalg

from momwire import _lapack


def _z(n, order, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    a += n * np.eye(n)
    return np.asarray(a, order=order)


@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf, complex(0, np.nan)])
@pytest.mark.parametrize("where", ["first", "last", "middle"])
def test_the_slab_scan_is_isfinite_all(monkeypatch, order, bad, where):
    monkeypatch.setattr(_lapack, "_FINITE_SLAB", 64)  # many slabs, ragged last
    a = _z(37, order)
    if bad is not None:
        i = {"first": (0, 0), "last": (36, 36), "middle": (17, 23)}[where]
        a[i] = bad
    assert _lapack._all_finite(a) is bool(np.isfinite(a).all())


def test_other_layouts_take_the_one_shot_test(monkeypatch):
    monkeypatch.setattr(_lapack, "_FINITE_SLAB", 8)
    a = _z(20, "C")
    v = a[::2, ::2]  # neither C nor F contiguous
    assert _lapack._all_finite(v)
    v[3, 4] = np.nan
    assert not _lapack._all_finite(v)
    assert _lapack._all_finite(np.ones(100))
    assert not _lapack._all_finite(np.array([1.0, np.inf]))


@pytest.mark.parametrize("order", ["F", "C"])
def test_lu_factor_is_scipys_to_the_bit(monkeypatch, order):
    monkeypatch.setattr(_lapack, "_FINITE_SLAB", 64)
    a = _z(48, order, seed=1)
    lu, piv = _lapack.lu_factor(a.copy(order="A"))
    want_lu, want_piv = scipy.linalg.lu_factor(a.copy(order="A"))
    assert np.array_equal(
        np.ascontiguousarray(lu).view(np.uint64),
        np.ascontiguousarray(want_lu).view(np.uint64),
    )
    assert np.array_equal(piv, want_piv)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_nonfinite_z_is_scipys_error(monkeypatch, bad):
    monkeypatch.setattr(_lapack, "_FINITE_SLAB", 64)
    a = _z(40, "F")
    a[39, 39] = bad
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        _lapack.lu_factor(a, overwrite_a=True)
    with pytest.raises(ValueError, match="array must not contain infs or NaNs"):
        scipy.linalg.lu_factor(a)


@pytest.mark.memgate
def test_the_in_place_factor_allocates_no_n_squared_bool():
    """tracemalloc sees numpy's allocations. n = 2048: Z is 64 MiB, the
    one-shot check's bool 4 MiB; the slab scan's is 1 MiB."""
    n = 2048
    a = _z(n, "F", seed=2)
    _lapack.lu_factor(_z(4, "F"))  # scipy's lazy imports, outside the trace
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        lu, _piv = _lapack.lu_factor(a, overwrite_a=True)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    assert np.shares_memory(lu, a)  # in place: no copy of Z either
    assert peak < (n * n) // 2, peak  # well under the 4 MiB bool
