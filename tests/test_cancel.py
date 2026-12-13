"""Cooperative-cancellation tests (Phases 1 and 2).

A CancelToken threads into a solver via the ``cancel=`` constructor kwarg.
Phase 1: the Python-level checkpoints (``self._checkpoint()``) poll it at phase
boundaries, sweep iterations, and H-matrix/array build + matvec loops. Phase 2:
the token's raw flag address is also threaded into the long C++ kernels, which
poll it per outer loop iteration and raise mid-fill. Either way the caller sees
``SolveAborted``; the default no-token path must be byte-identical to before.

Mid-solve cancellation is driven deterministically by shadowing the instance's
``_checkpoint`` with a counter that trips the token on the Nth poll — no timer
threads, so the tests are not timing-flaky. The Phase 2 tests neutralize the
Python checkpoints entirely, so an abort can only come from the C++ kernels.
"""

import numpy as np
import pytest

import momwire
from momwire import (
    ArrayBlockSolver,
    BSplineSolver,
    CancelToken,
    HMatrixSolver,
    SinusoidalSolver,
    SolveAborted,
)

HALF = 0.962 * 22 / 4
DIPOLE = [np.array([[0.0, 0.0, -HALF], [0.0, 0.0, HALF]])]
BASE_SOLVERS = [SinusoidalSolver, BSplineSolver]


def _dipole(cls, *, cancel=None, nsegs=60):
    return cls(
        wires=DIPOLE,
        n_per_edge_per_wire=[[nsegs]],
        nsegs=nsegs,
        wavelength=22.0,
        cancel=cancel,
    )


def _dipole_array(cls, *, cancel=None, n_elem=4, nsegs=14):
    """A row of separated dipoles — exercises the H-matrix / array-block far
    blocks and the GMRES matvec path."""
    ys = np.linspace(-3.0, 3.0, n_elem)
    wires = [np.array([[0.0, y, -HALF], [0.0, y, HALF]]) for y in ys]
    return cls(
        wires=wires,
        n_per_edge_per_wire=[[nsegs]] * n_elem,
        nsegs=nsegs,
        wavelength=22.0,
        feeds=[(i, None, 1.0 + 0.0j) for i in range(n_elem)],
        cancel=cancel,
    )


def _trip_on_nth_checkpoint(solver, token, n):
    """Shadow ``solver._checkpoint`` so the Nth call cancels ``token`` (then the
    real checkpoint raises). Returns a one-element list holding the call count.
    """
    calls = [0]
    real = solver._checkpoint

    def counting():
        calls[0] += 1
        if calls[0] == n:
            token.cancel()
        real()

    solver._checkpoint = counting
    return calls, real


# --------------------------------------------------------------------------
# Pre-cancelled: the first checkpoint raises before any heavy work.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("cls", BASE_SOLVERS, ids=lambda c: c.__name__)
def test_precancelled_compute_impedance_raises(cls):
    token = CancelToken()
    token.cancel()
    with pytest.raises(SolveAborted):
        _dipole(cls, cancel=token).compute_impedance()


@pytest.mark.parametrize(
    "cls", [HMatrixSolver, ArrayBlockSolver], ids=lambda c: c.__name__
)
def test_precancelled_array_solver_raises(cls):
    # Covers the build-loop / matvec checkpoints on the H-matrix and array-block
    # solve paths, not just the dense phase boundaries.
    token = CancelToken()
    token.cancel()
    with pytest.raises(SolveAborted):
        _dipole_array(cls, cancel=token).compute_impedance()


def test_precancel_raises_before_the_fill(monkeypatch):
    """The pre-cancelled solve raises at the first checkpoint (after geometry,
    before the fill), so it never pays for the fill.

    This used to be a wall-clock ratio (the aborted solve under half a full
    one, best of three), which flipped on a loaded runner: 15.0 vs 19.3 ms on
    a macOS runner at 120 segments. The ratio was only ever a stand-in for the
    fact asserted here, that the fill never starts. A spy on the fill counts
    its calls; the uncancelled solve proves the spy sits on the route a solve
    takes, so a fill moved off `_assemble_Z` cannot leave this passing on
    nothing."""
    calls = []
    real = SinusoidalSolver._assemble_Z

    def counted(self, *args, **kwargs):
        calls.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SinusoidalSolver, "_assemble_Z", counted)
    _dipole(SinusoidalSolver).compute_impedance()
    assert len(calls) == 1, "the spy is not on the solve's fill route"

    token = CancelToken()
    token.cancel()
    with pytest.raises(SolveAborted):
        _dipole(SinusoidalSolver, cancel=token).compute_impedance()
    assert len(calls) == 1, "the pre-cancelled solve entered the fill"


# --------------------------------------------------------------------------
# No-token path is unchanged (result byte-identical to omitting the kwarg).
# --------------------------------------------------------------------------
@pytest.mark.parametrize("cls", BASE_SOLVERS, ids=lambda c: c.__name__)
def test_no_token_result_identical(cls):
    z_ref, a_ref = _dipole(cls).compute_impedance()  # cancel defaults to None
    z_none, a_none = _dipole(cls, cancel=None).compute_impedance()
    assert np.array_equal(np.atleast_1d(z_ref), np.atleast_1d(z_none))
    assert np.array_equal(a_ref, a_none)


# --------------------------------------------------------------------------
# Mid-sweep cancellation: raises well before the sweep completes.
# --------------------------------------------------------------------------
def test_container_matvec_checks_token():
    # GMRES calls the operator's matvec every iteration; a tripped token must
    # break out within one matvec (not just at build time). Test the containers
    # directly so this pins the solve-time seam, not the build-loop one.
    from momwire._aca import HMatrix
    from momwire.array_block import ArrayBlock

    token = CancelToken()
    token.cancel()

    h = HMatrix(2, near=[], far=[], cancel=token)
    with pytest.raises(SolveAborted):
        h.matvec(np.zeros(2, dtype=np.complex128))
    with pytest.raises(SolveAborted):
        h.matmat(np.zeros((2, 1), dtype=np.complex128))

    ab = ArrayBlock(
        0,
        groups=[],
        shape_of_elem=np.array([], dtype=int),
        shape_blocks={},
        coupling=[],
        cancel=token,
    )
    with pytest.raises(SolveAborted):
        ab.matvec(np.zeros(0, dtype=np.complex128))


def test_deterministic_cancel_mid_sweep():
    token = CancelToken()
    s = _dipole(SinusoidalSolver, cancel=token, nsegs=40)
    k_arr = np.linspace(0.8 * s.k, 1.2 * s.k, 40)
    calls, _ = _trip_on_nth_checkpoint(s, token, n=5)
    with pytest.raises(SolveAborted):
        s.compute_impedance_swept(k_arr)
    # The swept loop checkpoints once per frequency; tripping on the 5th means
    # it aborted after ~4 of 40 frequencies, not the full sweep.
    assert calls[0] == 5


# --------------------------------------------------------------------------
# An aborted solve leaves no instance-cache residue that corrupts a re-run.
# --------------------------------------------------------------------------
def test_abort_leaves_no_instance_cache_residue():
    z_ref, a_ref = _dipole(SinusoidalSolver, nsegs=40).compute_impedance()

    token = CancelToken()
    s = _dipole(SinusoidalSolver, cancel=token, nsegs=40)
    # Trip the 2nd checkpoint: after the fill/assembly, before the dense solve —
    # squarely mid-solve.
    _, real = _trip_on_nth_checkpoint(s, token, n=2)
    with pytest.raises(SolveAborted):
        s.compute_impedance()

    # Clear the token and re-run on the SAME instance: it must match a fresh
    # solver, proving the aborted attempt left no partial state behind.
    s._cancel = None
    s._checkpoint = real
    z2, a2 = s.compute_impedance()
    assert np.allclose(z2, z_ref)
    assert np.allclose(a2, a_ref)


# --------------------------------------------------------------------------
# Phase 2: the C++ kernels poll the cancel_flag mid-fill and raise.
# --------------------------------------------------------------------------
requires_accel = pytest.mark.skipif(
    not momwire.accelerated, reason="C++ accelerator not built"
)


@requires_accel
@pytest.mark.parametrize("cls", BASE_SOLVERS, ids=lambda c: c.__name__)
def test_cpp_polling_aborts_without_python_checkpoints(cls):
    # Neutralize every Python-level checkpoint, so the ONLY thing that can
    # observe the tripped token is the C++ kernel polling its cancel_flag. If
    # the solve still aborts, the flag really is threaded into the kernels and
    # polled mid-fill (Phase 2), independent of the Phase 1 seams.
    token = CancelToken()
    token.cancel()
    s = _dipole(cls, cancel=token, nsegs=80)
    s._checkpoint = lambda: None
    with pytest.raises(SolveAborted):
        s.compute_impedance()


@requires_accel
def test_accelerator_aborted_maps_to_solve_aborted():
    # The raw C++ exception must reach callers as the shared SolveAborted, not
    # the extension-private AcceleratorAborted.
    from momwire._accel import acc

    flag = np.ones(1, dtype=np.int32)
    n_seg, n_basis, d = 5, 4, 1
    J = np.zeros((d + 1, d + 1, n_seg, n_seg), dtype=np.complex128)
    supp = np.zeros((n_basis, d + 1), dtype=np.int64)
    polys = np.zeros((n_basis, d + 1, d + 1), dtype=np.float64)
    td = np.zeros((n_seg, n_seg), dtype=np.float64)
    with pytest.raises(SolveAborted):
        acc.assemble_Z_bspline(
            J, supp, polys, td, 1.0e6, 8.85e-12, 1.26e-6, d, flag.ctypes.data
        )


@requires_accel
def test_untripped_flag_leaves_result_unchanged():
    # Passing a live-but-untripped token must produce the identical result as
    # no token (the drain adds no arithmetic on the happy path).
    z_ref, a_ref = _dipole(BSplineSolver, nsegs=60).compute_impedance()
    z_tok, a_tok = _dipole(
        BSplineSolver, cancel=CancelToken(), nsegs=60
    ).compute_impedance()
    assert np.allclose(z_ref, z_tok)
    assert np.allclose(a_ref, a_tok)
