"""momwire#1882 items 1-2 — the names antennaknobs' layer reaches privately,
published, and the swept `PortSolution` stream as public API.

Item 1. antennaknobs' `mw._private` (AK#2219) is the one module there that
imports private momwire names. Each is now also a public momwire name, as an
ALIAS: the first test pins that the public name IS the private object, on the
#855 / #884 precedent, because a public name that grew its own body would be
the drift publishing it exists to prevent. The private spellings keep working
(a consumer pins momwire exactly, and moves to the public name with a pin).

Not published, because antennaknobs no longer imports them from momwire: the
four network helpers the issue's table lists (`_series_rlc_impedance`,
`_parallel_rlc_admittance`, `_branch_port_refs`, `_rewrite_branch`). AK#2219
stage 1 copied the reducer into `antennaknobs.mw.networks`, so they are
antennaknobs' own names now.

Item 2. `iter_port_solutions_swept(k_array)` hands back the per-k generator
`compute_y_matrix_swept` and `compute_port_solution_swept` both read. Its
entries are bit-identical to those two; against a single-point
`compute_port_solution()` they are bit-identical wherever the family's sweep
core IS the single-point core, and inside `SWEPT_REASSOC_RTOL` on bspline's
batched route, which reassociates over the k axis (#252's two-tier armor).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import momwire
from momwire import (
    ArrayBlockSolver,
    BSplineSolver,
    HarringtonSolver,
    HMatrixSolver,
    PortSolution,
    PulseSolver,
    RazorSolver,
    SinusoidalGalerkinSolver,
    SinusoidalSolver,
    _couplings,
    _features,
    _ground_refl,
    _sommerfeld_below,
    bspline,
)

# (public name, module holding the private object, private name)
PUBLISHED = [
    ("eps_tilde", _ground_refl, "eps_tilde"),
    ("lambda_medium", _sommerfeld_below, "lambda_medium"),
    ("k_medium", _sommerfeld_below, "k_medium"),
    ("COUPLINGS", _couplings, "COUPLINGS"),
    ("FEATURES", _features, "FEATURES"),
    ("deck_pragmas", _features, "deck_pragmas"),
    ("feature_certified", _features, "certified"),
    ("PAIR_REUSE_MIN_PAIRS_PER_MEMBER", bspline, "_PAIR_REUSE_MIN_PAIRS_PER_MEMBER"),
]


@pytest.mark.parametrize(
    "public, mod, private", PUBLISHED, ids=[p[0] for p in PUBLISHED]
)
def test_the_public_name_is_the_private_object(public, mod, private):
    assert getattr(momwire, public) is getattr(mod, private)


@pytest.mark.parametrize(
    "public, mod, private", PUBLISHED, ids=[p[0] for p in PUBLISHED]
)
def test_the_public_name_is_exported(public, mod, private):
    assert public in momwire.__all__


def test_the_private_spellings_antennaknobs_uses_still_resolve():
    """The exact import statements in antennaknobs' `mw/_private.py`."""
    from momwire import _features as f
    from momwire._couplings import COUPLINGS
    from momwire._ground_refl import eps_tilde
    from momwire._sommerfeld_below import k_medium, lambda_medium

    assert eps_tilde is momwire.eps_tilde
    assert lambda_medium is momwire.lambda_medium
    assert k_medium is momwire.k_medium
    assert COUPLINGS is momwire.COUPLINGS
    assert f.FEATURES is momwire.FEATURES
    assert f.certified is momwire.feature_certified
    assert f.deck_pragmas is momwire.deck_pragmas
    assert getattr(bspline, "_PAIR_REUSE_MIN_PAIRS_PER_MEMBER") == (
        momwire.PAIR_REUSE_MIN_PAIRS_PER_MEMBER
    )


# ---------------------------------------------------------------------------
# Item 2: the swept PortSolution stream
# ---------------------------------------------------------------------------

WL = 10.0
L = 0.48 * WL
SWEPT_REASSOC_RTOL = 1e-12
TIGHT = dict(aca_tol=1e-10, solve_tol=1e-11, swept_dense_max_bases=0)
FAMILIES = [
    BSplineSolver,
    HMatrixSolver,
    ArrayBlockSolver,
    SinusoidalSolver,
    SinusoidalGalerkinSolver,
    RazorSolver,
    PulseSolver,
    HarringtonSolver,
]


def _two_dipoles(cls):
    kw = dict(
        wires=[
            np.array([(0.0, 0.0, -L / 2), (0.0, 0.0, L / 2)]),
            np.array([(1.5, 0.0, -L / 2), (1.5, 0.0, L / 2)]),
        ],
        n_per_edge_per_wire=[[21], [21]],
        wavelength=WL,
        wire_radius=1e-3,
        feeds=[(0, None, 1.0 + 0j), (1, None, 0.5 - 0.25j)],
    )
    if cls in (HMatrixSolver, ArrayBlockSolver):
        kw.update(TIGHT)
    return cls(**kw)


def _reassociates(solver):
    """bspline's batched sweep route, and only it (test_port_solution gate 5)."""
    if not isinstance(solver, BSplineSolver) or isinstance(solver, HMatrixSolver):
        return False
    return solver._swept_batched_available()


def _single_point(solver, ks):
    """`compute_port_solution()` at each k, frequency set by hand — the
    reference side shares no code with the stream it checks."""
    saved = (solver.k, solver.wavelength, solver.omega)
    out = []
    try:
        for kk in ks:
            solver.k = float(kk)
            solver.omega = solver.k * solver.c
            solver.wavelength = solver.c / (solver.omega / (2 * np.pi))
            out.append(solver.compute_port_solution())
    finally:
        solver.k, solver.wavelength, solver.omega = saved
    return out


@pytest.fixture(params=FAMILIES, ids=lambda c: c.__name__)
def solver(request):
    return _two_dipoles(request.param)


def test_every_family_publishes_the_stream(solver):
    assert callable(getattr(solver, "iter_port_solutions_swept", None))
    assert inspect.isgeneratorfunction(type(solver)._port_solutions_swept)


def test_the_stream_is_the_swept_entry_points_bit_for_bit(solver):
    ks = solver.k * np.array([0.93, 1.04, 1.11])
    stream = solver.iter_port_solutions_swept(ks)
    assert not isinstance(stream, list)
    got = list(stream)
    listed = solver.compute_port_solution_swept(ks)
    y = solver.compute_y_matrix_swept(ks)
    assert len(got) == len(listed) == len(ks)
    for i, (a, b) in enumerate(zip(got, listed)):
        assert isinstance(a, PortSolution)
        assert a.y.shape == (2, 2) and a.n_ports == 2
        assert a.y.tobytes() == b.y.tobytes() == y[i].tobytes()
        assert a.coeffs.tobytes() == b.coeffs.tobytes()
        assert a.port_currents.tobytes() == b.port_currents.tobytes()


def test_the_stream_is_the_single_point_solve_at_each_k(solver):
    ks = solver.k * np.array([0.93, 1.04, 1.11])
    got = list(solver.iter_port_solutions_swept(ks))
    refs = _single_point(solver, ks)
    reassoc = _reassociates(solver)
    for a, ref in zip(got, refs):
        for name in ("y", "coeffs"):
            x, r = getattr(a, name), getattr(ref, name)
            assert x.shape == r.shape
            if reassoc:
                rel = np.abs(x - r).max() / np.abs(r).max()
                assert rel < SWEPT_REASSOC_RTOL, f"{name}: rel {rel:.3e}"
            else:
                assert x.tobytes() == r.tobytes(), f"{name} not bit-identical"


def test_the_stream_is_lazy_and_puts_the_frequency_back():
    solver = _two_dipoles(BSplineSolver)
    k0 = (solver.k, solver.wavelength, solver.omega)
    ks = solver.k * np.array([0.9, 1.1, 1.2])
    stream = solver.iter_port_solutions_swept(ks)
    assert (solver.k, solver.wavelength, solver.omega) == k0
    next(stream)
    stream.close()  # abandoned mid-sweep
    assert (solver.k, solver.wavelength, solver.omega) == k0
    assert list(solver.iter_port_solutions_swept(ks[:0])) == []
