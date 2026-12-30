"""The `IllConditioned` advisory: a matrix whose conditioning costs printed
digits warns, though it is not numerically singular (momwire#2182).

Before it only rcond below machine epsilon warned (scipy's ``LinAlgWarning``),
and the estimate ran only behind the pivot screen, so a matrix with kappa of
1e10 solved silently while rounding alone could move its answer by 1e-6.

What is held:

- the bar is the derived one (`_lapack.ROUNDING_BAR`, one decade under the
  printout's 1e-6), and `_warn_ill` splits the estimate three ways;
- every dense route that estimates warns on a matrix between epsilon and the
  bar and stays quiet on a well-conditioned one, by default;
- a deck through the EZNEC entry warns: Sinusoidal-Galerkin on a hairpin
  whose bridge segments are shorter than the wire radius. The same hairpin
  with a one-segment bridge (h/a = 2) does not, and neither does it with the
  check turned off (``MOMWIRE_CONDITION_CHECK=0``);
- razor2p's reduced-kernel solve of the #1971 hairpin warns, its exact-kernel
  solve does not: the advisory names the matrix, not the geometry.

Removing the estimate (or the advisory) fails the route and deck tests here.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg

from momwire import _features, _lapack, razor
from momwire.dropin.nec5 import _shell
from momwire.razor import RazorSolver

EPS = np.finfo(np.float64).eps


@pytest.fixture(autouse=True)
def _condition_default(monkeypatch):
    """The default: unset, the estimate is on."""
    monkeypatch.delenv(_lapack.CONDITION_CHECK_ENV, raising=False)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w for w in seen if w.category is _lapack.IllConditioned], seen


def _conditioned(kappa, n=40, seed=2182):
    """A complex n x n matrix with 2-norm condition number `kappa`."""
    rng = np.random.default_rng(seed)

    def rand():
        return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

    q1, _ = np.linalg.qr(rand())
    q2, _ = np.linalg.qr(rand())
    return np.ascontiguousarray((q1 * np.logspace(0, -np.log10(kappa), n)) @ q2)


# ---- the bar ------------------------------------------------------------------


def test_the_bar_is_a_decade_under_the_printouts_drift():
    """1e-6 is the house bar for a move a five-figure printout cannot see;
    one decade more covers gecon's under-estimate and the driving point being
    one component of the solution."""
    assert _lapack.ROUNDING_BAR == pytest.approx(_features.DEFAULT_DRIFT_MAX / 10)
    # rcond 2.2e-9, kappa 4.5e8, in double precision.
    assert EPS / _lapack.ROUNDING_BAR == pytest.approx(2.22e-9, rel=1e-2)


@pytest.mark.parametrize(
    ("rcond", "expect"),
    [
        (0.5 * EPS, _lapack.NumericallySingular),
        (10 * EPS, _lapack.IllConditioned),
        (0.5 * EPS / _lapack.ROUNDING_BAR, _lapack.IllConditioned),
        (2.0 * EPS / _lapack.ROUNDING_BAR, None),
        (1e-3, None),
        (float("nan"), None),
    ],
)
def test_one_estimate_warns_at_most_one_way(rcond, expect):
    x = object()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert _lapack._warn_ill(rcond, np.complex128, x) is x
    assert [w.category for w in seen] == ([] if expect is None else [expect])


def test_the_advisory_says_how_much_rounding_can_move():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _lapack._warn_ill(1.0 / 7e9, np.complex128, None)
    (w,) = seen
    text = str(w.message)
    assert "condition number about 7e+09" in text
    assert f"{7e9 * EPS:.0e}" in text
    assert "momwire#2182" in text


# ---- every route that estimates -------------------------------------------------


def _routes():
    b = np.ones((40, 2), dtype=np.complex128)
    return {
        "solve": lambda a: _lapack.solve(a, b),
        "solve_transposed": lambda a: _lapack.solve_transposed(a, b),
        "factor_and_solve C": lambda a: _lapack.factor_and_solve(a, b),
        "factor_and_solve F": lambda a: _lapack.factor_and_solve(
            np.asfortranarray(a), b, overwrite_a=True
        ),
        "lu_factor_strict": lambda a: _lapack.lu_factor_strict(a),
    }


@pytest.mark.parametrize("route", list(_routes()))
def test_each_dense_route_warns_between_epsilon_and_the_bar(route):
    fn = _routes()[route]
    ill = _conditioned(1e11)
    _, named, seen = _caught(fn, ill.copy())
    assert len(named) == 1, [str(w.message) for w in seen]
    assert not any(w.category is scipy.linalg.LinAlgWarning for w in seen)
    _, named, _ = _caught(fn, _conditioned(1e3))
    assert named == []


@pytest.mark.parametrize("route", ["factor_and_solve C", "lu_factor_strict"])
def test_turned_off_the_factor_routes_take_no_estimate(route, monkeypatch):
    monkeypatch.setenv(_lapack.CONDITION_CHECK_ENV, "0")
    _, named, _ = _caught(_routes()[route], _conditioned(1e11))
    assert named == []


def test_the_estimate_moves_no_bits(monkeypatch):
    ill = _conditioned(1e11)
    b = np.ones((40, 2), dtype=np.complex128)
    on, _, _ = _caught(_lapack.factor_and_solve, ill.copy(), b)
    monkeypatch.setenv(_lapack.CONDITION_CHECK_ENV, "0")
    off = _lapack.factor_and_solve(ill.copy(), b)
    assert on.tobytes() == off.tobytes()


# ---- decks ----------------------------------------------------------------------


def _hairpin_deck(bridge_segments, gap=0.002, radius=0.001):
    """Invented: two 10 m wires `gap` apart joined by a bridge in
    `bridge_segments` segments, fed near the middle of the first, at a 20 m
    wavelength."""
    return f"""CM invented hairpin (momwire#2182)
CE
GW 1,21,0.,-5.,8.,0.,5.,8.,{radius}
GW 2,{bridge_segments},0.,5.,8.,{gap},5.,8.,{radius}
GW 3,21,{gap},5.,8.,{gap},-5.,8.,{radius}
GE 0,-1
FR 0,1,0,0,14.9896229
GN -1
EX 4,1,11,0,1.,0.
XQ 0
EN
"""


def test_sg_warns_on_a_bridge_of_segments_shorter_than_the_radius():
    """Measured on Rocketlake: rcond 2.6e-11 with three bridge segments
    (h/a = 0.67), 9.7e-7 with one (h/a = 2). Both are two decades or more
    from the bar."""
    out, named, _ = _caught(_shell.render, _hairpin_deck(3), basis="sg")
    assert "NEC ERROR" not in out
    assert len(named) == 1
    _, named, _ = _caught(_shell.render, _hairpin_deck(1), basis="sg")
    assert named == []


def test_the_deck_warning_follows_the_switch(monkeypatch):
    monkeypatch.setenv(_lapack.CONDITION_CHECK_ENV, "0")
    _, named, _ = _caught(_shell.render, _hairpin_deck(3), basis="sg")
    assert named == []


def _razor_hairpin(exact_kernel):
    ws = [
        [[0, -5, 8], [0, 5, 8]],
        [[0, 5, 8], [0.002, 5, 8]],
        [[0.002, 5, 8], [0.002, -5, 8]],
    ]
    s = RazorSolver(
        wires=[np.array(w, dtype=float) + [3.3, 0.0, 0.0] for w in ws],
        n_per_edge_per_wire=[[21], [21], [21]],
        feeds=[(0, 5.238095238095238, 1 + 0j)],
        wire_radius=0.001,
        wavelength=20.0,
        nec5_quadrature=True,
        extended_kernel=False,
        exact_kernel=exact_kernel,
    )
    return s.compute_port_solution()


@pytest.mark.parametrize(("exact_kernel", "warns"), [(False, True), (True, False)])
def test_the_1971_hairpin_warns_on_its_reduced_kernel_only(
    exact_kernel, warns, monkeypatch
):
    """The #1971 hairpin (a 2 mm bridge in 21 segments of 95 um on a 1 mm
    radius). Reduced kernel: rcond 5.6e-13. Exact kernel: 6.5e-6."""
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    _, named, _ = _caught(_razor_hairpin, exact_kernel)
    assert bool(named) is warns
