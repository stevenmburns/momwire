"""momwire#1101 follow-up: when the R-resolution estimate fires, the dense
route answers, if its matrix fits.

Steve's decision (2026-12-19): solve dense automatically when the problem fits
in memory, otherwise keep the advisory and the H-matrix answer. "Fits" is the
fragmentation fallback's budget (`_dense_matrix_gb(n) <= _FRAG_DENSE_MAX_GB`),
not a new threshold.

THE DECK IS INVENTED: the 16-gon, 1 m loop of
tests/test_hmatrix_r_advisory_1101.py at 1 MHz, the issue's class (R of tens
of microohms beside |X| of 55 ohm). Measured on rocketlake through the NEC-5
drop-in: the H-matrix route serves R = -4.23e-04 ohm, dense bs2
3.63e-05 ohm, and with the fallback the hmatrix basis serves bs2's impedance
bit for bit.

Each gate is paired with what would make it vacuous: "it answers dense" with
the answer differing from the H-matrix one; "opt-out" and "too big" with the
dense route spied and never entered; "no new branch" with the check having
run.
"""

from __future__ import annotations

import io
import re
import warnings

import pytest

from momwire import BSplineSolver, HMatrixSolver
from momwire import hmatrix as _hm
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c import _portal
from momwire.dropin.nec5 import _serve
from momwire.hmatrix import HMatrixUnresolvedResistance

from test_hmatrix_r_advisory_1101 import DIPOLES, SMALL_LOOP

ENV = "MOMWIRE_HMATRIX_R_DENSE_FALLBACK"


def _advisories(caught):
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, HMatrixUnresolvedResistance)
    ]


def _serve_z(text, basis="hmatrix"):
    """(impedance, [advisory texts]) through the NEC-5 drop-in's serve."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = _serve.serve(parse_nec5(text), basis=basis)
    return run.sources[0].impedance, _advisories(caught)


def _portal_tables(text, prog="momwire-nec2c-hmatrix"):
    """(printout from ANTENNA INPUT PARAMETERS on, [advisory texts]) through
    the NEC-2 drop-in. From there on, so the MATRIX TIMING lines (wall clock)
    are not compared."""
    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _portal.engine_scope():
            rc = _portal.main(
                [],
                stdin=io.StringIO(text),
                stdout=out,
                stderr=io.StringIO(),
                prog=prog,
            )
    assert rc == 0, out.getvalue()
    text_out = out.getvalue()
    start = text_out.index("ANTENNA INPUT PARAMETERS")
    return text_out[start:], _advisories(caught)


@pytest.fixture
def dense_route_forbidden(monkeypatch):
    """The two ways the fallback enters the dense route, made to fail loudly,
    so "the H-matrix answer was kept" cannot pass by the dense route running
    and agreeing."""

    def forbidden(*a, **k):
        raise AssertionError("the dense fallback ran")

    monkeypatch.setattr(HMatrixSolver, "dense_port_solution", forbidden)
    monkeypatch.setattr(BSplineSolver, "compute_impedance", forbidden)


@pytest.fixture
def hmatrix_answer(monkeypatch):
    """The H-matrix route's own answer on the invented loop: the fallback
    opted out by its environment variable."""
    monkeypatch.setenv(ENV, "0")
    z, said = _serve_z(SMALL_LOOP)
    monkeypatch.delenv(ENV)
    return z


def test_the_nec5_serve_answers_dense_and_says_so(hmatrix_answer):
    z, said = _serve_z(SMALL_LOOP)
    z_dense, said_dense = _serve_z(SMALL_LOOP, basis="bs2")
    assert said_dense == []
    assert z == z_dense, (z, z_dense)
    # Not vacuous: the H-matrix answer it replaced is a different number,
    # with a negative R (the issue's symptom).
    assert hmatrix_answer != z_dense
    assert hmatrix_answer.real < 0 < z.real
    assert len(said) == 1, said
    assert "cannot resolve R" in said[0]
    assert "this answer is the DENSE route's" in said[0]
    assert f"r_dense_fallback=False or {ENV}=0" in said[0]


def test_the_nec2_portal_answers_dense_and_says_so(monkeypatch):
    # momwire#2407: feed_break is opt-in (Steve, 12-22). On this NEC-2
    # deck (reduced kernel) its break halves engage bs2's exact_kernel="auto",
    # which the H-matrix class never serves (`_serves_exact_kernel` False), so
    # its dense fallback is BSplineSolver's flag-for-flag answer with the
    # kernel off, 1.1e-4 in X from the bs2 engine's. That gap is the
    # fallback's, not the break's (any deck where "auto" engages shows it):
    # a follow-up. This pins the fallback's identity on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    tables, said = _portal_tables(SMALL_LOOP)
    dense_tables, said_dense = _portal_tables(SMALL_LOOP, "momwire-nec2c-bs2")
    assert said_dense == []
    assert tables == dense_tables
    monkeypatch.setenv(ENV, "0")
    kept, _ = _portal_tables(SMALL_LOOP)
    assert kept != dense_tables
    assert len(said) == 1 and "this answer is the DENSE route's" in said[0], said


def test_compute_impedance_answers_dense(monkeypatch):
    """The class API: on the very solver the serve built, `compute_impedance`
    returns `BSplineSolver.compute_impedance`'s answer."""
    built = {}
    real = _serve.construct_solver

    def capture(cls, kwargs, **rest):
        built.update(cls=cls, kwargs=dict(kwargs), rest=rest)
        return real(cls, kwargs, **rest)

    monkeypatch.setattr(_serve, "construct_solver", capture)
    _serve_z(SMALL_LOOP)
    monkeypatch.undo()
    rest = dict(built["rest"])
    # The serve feeds a node gap at 0 V; the class API needs it driven
    # (momwire#1164).
    rest["node_gaps"] = [(w, end, 1.0 + 0j) for w, end, _v in rest["node_gaps"]]

    def solver(**extra):
        made, _ek = _serve.construct_solver(
            built["cls"], {**built["kwargs"], **extra}, **rest
        )
        return made

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z, _coeffs = solver().compute_impedance()
    z_dense, _ = BSplineSolver.compute_impedance(solver())
    z_kept, _ = solver(r_dense_fallback=False).compute_impedance()
    assert z == z_dense
    assert z_kept != z_dense
    said = _advisories(caught)
    assert len(said) == 1 and "this answer is the DENSE route's" in said[0], said


@pytest.mark.parametrize("how", ["env", "kwarg"])
def test_the_opt_out_keeps_the_hmatrix_answer_and_the_old_sentence(
    monkeypatch, hmatrix_answer, dense_route_forbidden, how
):
    if how == "env":
        monkeypatch.setenv(ENV, "0")
    else:
        real_init = HMatrixSolver.__init__

        def init(self, *a, **k):
            real_init(self, *a, r_dense_fallback=False, **k)

        monkeypatch.setattr(HMatrixSolver, "__init__", init)
    z, said = _serve_z(SMALL_LOOP)
    assert z == hmatrix_answer
    assert len(said) == 1, said
    assert said[0].endswith(
        "Use the dense bs2 basis instead, or tighten aca_tol and solve_tol together."
    )


def test_too_big_for_dense_keeps_the_advisory_without_solving_dense(
    monkeypatch, hmatrix_answer, dense_route_forbidden
):
    """The memory rule mocked, not met: `_dense_matrix_gb` reports a matrix
    over the budget, and nothing of that size is allocated."""
    monkeypatch.setattr(_hm, "_dense_matrix_gb", lambda n: 2 * _hm._FRAG_DENSE_MAX_GB)
    z, said = _serve_z(SMALL_LOOP)
    assert z == hmatrix_answer
    assert len(said) == 1, said
    assert re.search(
        r"would need 12\.0 GB, over the 6 GB the dense fallback allows, so "
        r"the H-matrix answer is served",
        said[0],
    ), said[0]


def test_the_budget_is_the_fragmentation_fallbacks(monkeypatch):
    """One memory rule, two fallbacks: the line moves with
    `_FRAG_DENSE_MAX_GB`, so a matrix just over it is refused and one at it
    is taken."""
    n = None

    def size(n_basis):
        nonlocal n
        n = n_basis
        return 1.0

    monkeypatch.setattr(_hm, "_dense_matrix_gb", size)
    monkeypatch.setattr(_hm, "_FRAG_DENSE_MAX_GB", 1.0)
    _, said = _serve_z(SMALL_LOOP)
    assert "this answer is the DENSE route's" in said[0]
    assert n is not None and n > 0
    monkeypatch.setattr(_hm, "_FRAG_DENSE_MAX_GB", 0.999)
    _, said = _serve_z(SMALL_LOOP)
    assert "the H-matrix answer is served" in said[0]


def test_an_ordinary_deck_takes_no_new_branch(monkeypatch, dense_route_forbidden):
    """The check runs and passes, and the dense route is never entered."""
    floors = []
    real = HMatrixSolver.advise_r_resolution

    def spy(self, *a, **k):
        out = real(self, *a, **k)
        floors.append((out, self.r_dense_fallback_due))
        return out

    monkeypatch.setattr(HMatrixSolver, "advise_r_resolution", spy)
    z, said = _serve_z(DIPOLES)
    assert said == []
    ((floor, due),) = floors
    assert floor is not None and floor < abs(z.real) and due is False
