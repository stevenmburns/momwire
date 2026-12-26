"""momwire#2503: bs2's bend correction (`bend_exact_kernel`) is reciprocal.

bs2 tests with its expansion functions, so its operator is symmetric where
its kernel is; the split route reads a block by that identity. The one-sided
correction was not (0.60, 4.2e-3, 2.8e-3 and 1.0 in max|dZ - dZ^T| / max|dZ|
on the four decks below, none of it quadrature: the observer-side surface
point and weights, `_bend_exact_kernel_bs2`'s docstring). It is now the
Galerkin projection of the symmetrised kernel, written at (m, n) and (n, m).

Held here, on the issue's two deck shapes (the lone loaded 30 mm radial with
`feed_break`, the Sommerfeld head deck of the partial split) and on fixtures
B and D of momwire#2497, plus the head deck with a thicker mast (the radius
step, where the fill itself is not reciprocal but the correction still is):

- the C++ assembly onto a zero matrix is symmetric to rounding, and equal to
  the numpy reference's entries, which are symmetric exactly;
- an observer restriction (the sector routes' `row_of`) takes the held rows
  of the same symmetric matrix.

The decks are invented.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _bend_exact_kernel_bs2 as BB
from momwire.dropin.nec5._shell import close_deck, render

pytestmark = pytest.mark.reach(5)

DATA = Path(__file__).resolve().parent / "data" / "bs2_bend_exact_kernel_2497"
ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
# max|dZ - dZ^T| / max|dZ| of the C++ assembly. Zero as built (each addend
# goes to both entries in the same order); the bar is the brief's, rounding,
# so a reordered assembly stays inside it.
RECIPROCAL = 1e-12


def _capture(monkeypatch, run):
    """(plan, dN, omega, eps, mu) of the last correction `run` applied."""
    got = {}
    real = BB.apply

    def apply(plan, dN, omega, eps, mu, Z, row_of=None):
        got["args"] = (plan, dN, omega, eps, mu)
        return real(plan, dN, omega, eps, mu, Z, row_of=row_of)

    monkeypatch.setattr(BB, "apply", apply)
    BB.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run()
    monkeypatch.setattr(BB, "apply", real)
    return got["args"]


def _lone():
    from test_feed_break_routes_2407 import _lone as lone

    kw = lone(feed_break=True, exact_kernel="auto", a=0.03, bend_exact_kernel=True)
    BSplineSolver(**kw).compute_y_matrix()


def _head(thick):
    from test_sector_exact_kernel_2407 import _headed

    def run():
        kw = _headed("sommerfeld", thick)
        BSplineSolver(
            **kw, exact_kernel=True, bend_exact_kernel=True
        ).compute_y_matrix()

    return run


def _fixture(name):
    def run():
        os.environ[ENV] = "1"
        try:
            render(close_deck((DATA / name).read_text()), basis="bs2")
        finally:
            del os.environ[ENV]

    return run


DECKS = {
    "lone radial": _lone,
    "sommerfeld head": _head(False),
    "sommerfeld head, thick mast": _head(True),
    "loop B N108": _fixture("B_a0.01_n108.nec"),
    "90-degree V D N48": _fixture("D_a0.01_n48.nec"),
}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _dense(plan, dN, omega, eps, mu):
    Z = np.zeros((plan.n_basis, plan.n_basis), dtype=np.complex128)
    BB.apply(plan, dN, omega, eps, mu, Z)
    return Z


@pytest.mark.parametrize("deck", list(DECKS))
def test_the_correction_is_reciprocal(deck, monkeypatch):
    plan, dN, omega, eps, mu = _capture(monkeypatch, DECKS[deck])
    assert plan.n_pairs > 0
    Z = _dense(plan, dN, omega, eps, mu)
    scale = np.abs(Z).max()
    assert scale > 0
    assert np.abs(Z - Z.T).max() / scale < RECIPROCAL
    rows, cols, vals = BB.entries(plan, dN, omega, eps, mu)
    ref = np.zeros_like(Z)
    ref[rows, cols] = vals
    assert np.array_equal(ref, ref.T)
    assert np.abs(Z - ref).max() / scale < RECIPROCAL


@pytest.mark.skipif(not BB._HAVE_ACCEL, reason="momwire C++ accelerators not built")
def test_a_row_restriction_takes_the_held_rows(monkeypatch):
    """The sector routes fill some rows only (`row_of`, -1 for a row not
    held); each held row is the full matrix's, both orientations included."""
    plan, dN, omega, eps, mu = _capture(monkeypatch, DECKS["90-degree V D N48"])
    full = _dense(plan, dN, omega, eps, mu)
    n = plan.n_basis
    held = np.arange(0, n, 3)
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[held] = np.arange(held.size)
    Zr = np.zeros((held.size, n), dtype=np.complex128)
    BB.apply(plan, dN, omega, eps, mu, Zr, row_of=row_of)
    assert np.abs(Zr - full[held]).max() <= 1e-14 * np.abs(full).max()


def test_the_plan_pairs_are_unordered(monkeypatch):
    """Each segment pair once, (si < sj); a node pair on sj is the flipped
    one."""
    plan, *_ = _capture(monkeypatch, DECKS["90-degree V D N48"])
    assert np.all(plan.si < plan.sj)
    assert plan.flip.any() and not plan.flip.all()
