"""ArrayBlockSolver judges its OWN operator for the dense route (momwire#2486).

`ArrayBlockSolver` inherited `HMatrixSolver._prefers_dense_for_fragmentation`,
which judges the H-matrix cluster tree. This class builds that tree only when
its element partition is degenerate, so on a large regular array the tree's
far-block count sent the solve dense although the lattice-FFT operator would
have served it. Measured on an invented 20x20 grid of half-wave dipoles
(16,400 bases, 0.6 lambda spacing): the default route equalled dense, 45.8 s,
while the lattice operator took 6.5 s, 2.7e-10 from dense. And nothing in the
result said the dense route had run: `fill_report()["route"]` read
"array-block" on a dense fill.

Now:
* the lattice-FFT operator never yields to dense;
* the per-pair operator yields when its pair count crosses the tree's measured
  thresholds (and dense fits the budget), with its own advisory;
* a degenerate partition still runs the tree's check, because the tree is
  what runs;
* every dense fallback reads "dense" in `fill_report()` and `solver_diag()`.

The 16,400-basis deck is far too heavy for a lane, so the thresholds are
lowered to toy scale here, the way test_fragmentation_fallback_972 does.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import momwire.hmatrix as _hm
from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire.array_block import ArrayBlockFragmented, LatticeFFTUnavailable
from momwire.hmatrix import HMatrixFragmented

LAM = 10.0
HALF = 0.24 * LAM
D = 0.6 * LAM
NSEG = 6


def _grid_wires(nx, ny, jitter=0.0):
    """An invented nx x ny grid of identical x-directed half-wave dipoles.
    `jitter` (metres) moves each element off the lattice, deterministically,
    so the elements stay identical but the lattice FFT cannot engage."""
    rng = np.random.default_rng(2486)
    wires = []
    for i in range(nx):
        for j in range(ny):
            x, y = i * D, j * D
            if jitter:
                x += jitter * rng.uniform(-1, 1)
                y += jitter * rng.uniform(-1, 1)
            wires.append(np.array([[x - HALF, y, 0.0], [x + HALF, y, 0.0]]))
    return wires


def _grid(cls, nx, ny, jitter=0.0, **kw):
    w = _grid_wires(nx, ny, jitter)
    return cls(
        wires=w,
        degree=2,
        n_per_edge_per_wire=[[NSEG]] * len(w),
        nsegs=NSEG,
        wavelength=LAM,
        feeds=[(i, None, 1.0 + 0.0j) for i in range(len(w))],
        **kw,
    )


def _solve(sim):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z = np.atleast_1d(np.asarray(sim.compute_impedance()[0], dtype=complex))
    return z, caught


def _dense_z(nx, ny, jitter=0.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.atleast_1d(
            np.asarray(_grid(BSplineSolver, nx, ny, jitter).compute_impedance()[0])
        )


def _trip_the_tree(monkeypatch, sim):
    """Lower the tree's thresholds until THIS deck's cluster tree reads as
    fragmented, so the old inherited check would have routed it dense."""
    part = sim.build_partition()
    far, n_basis = len(part["far"]), int(part["root"].size)
    assert far >= 4, "this toy has too few far blocks to exercise anything"
    monkeypatch.setattr(_hm, "_FRAG_MIN_FAR_BLOCKS", 1)
    monkeypatch.setattr(_hm, "_FRAG_FAR_PER_BASIS", far / n_basis / 2.0)
    assert HMatrixSolver._prefers_dense_for_fragmentation(sim)


# ---------------------------------------------------------------------
# The lattice operator is judged on itself, not on the tree
# ---------------------------------------------------------------------


def test_a_lattice_takes_the_lattice_route_although_the_tree_fragments(monkeypatch):
    """The bug, at toy scale: the tree reads fragmented (the inherited check
    is True), and the lattice operator still serves the solve."""
    _trip_the_tree(monkeypatch, _grid(ArrayBlockSolver, 6, 6))
    sim = _grid(ArrayBlockSolver, 6, 6)
    z, caught = _solve(sim)
    assert not any(issubclass(w.category, HMatrixFragmented) for w in caught), [
        str(w.message) for w in caught
    ]
    assert sim.fill_report(wires=False)["route"] == "array-block"
    diag = sim.solver_diag()
    assert diag["operator"] == "LatticeArrayBlock" and diag["lattice_fft"], diag
    dz = np.max(np.abs(z - _dense_z(6, 6)) / np.abs(_dense_z(6, 6)))
    assert dz < 1e-5, dz


def test_the_lattice_route_ignores_even_a_lowered_pair_threshold(monkeypatch):
    """The lattice operator stores one block per displacement and applies one
    FFT per matvec, so the per-pair count is not its cost: thresholds low
    enough to send any per-pair operator dense leave it alone."""
    monkeypatch.setattr(_hm, "_FRAG_MIN_FAR_BLOCKS", 1)
    monkeypatch.setattr(_hm, "_FRAG_FAR_PER_BASIS", 1e-6)
    sim = _grid(ArrayBlockSolver, 4, 4)
    assert sim._prefers_dense_for_fragmentation() is False


# ---------------------------------------------------------------------
# The per-pair operator yields when ITS count says so, and says so
# ---------------------------------------------------------------------


def test_a_jittered_grid_goes_dense_and_says_so():
    """49 identical elements off-lattice: the per-pair operator would apply
    49*48 = 2,352 coupling blocks per matvec over 196 bases, past both shipped
    thresholds. Dense is right there, and the result names it."""
    sim = _grid(ArrayBlockSolver, 7, 7, jitter=0.3)
    z, caught = _solve(sim)
    frag = [w for w in caught if issubclass(w.category, ArrayBlockFragmented)]
    assert len(frag) == 1, [str(w.message) for w in caught]
    msg = str(frag[0].message)
    assert "took the DENSE route" in msg and "2352 coupling blocks" in msg, msg
    assert "regular lattice" in msg, msg  # why the FFT did not serve it
    assert sim.fill_report(wires=False)["route"] == "dense"
    diag = sim.solver_diag()
    assert diag["operator"] == "dense", diag
    assert "2352" in diag["reason"], diag
    # The answer IS the dense one, which is what the sentence claims.
    np.testing.assert_array_equal(z, _dense_z(7, 7, jitter=0.3))


def test_a_small_jittered_grid_stays_on_the_array_operator():
    """Below the count floor the per-pair operator serves: 16 elements, 240
    pairs, nowhere near 2,000."""
    sim = _grid(ArrayBlockSolver, 4, 4, jitter=0.3)
    z, caught = _solve(sim)
    assert not any(issubclass(w.category, HMatrixFragmented) for w in caught)
    assert sim.fill_report(wires=False)["route"] == "array-block"
    assert sim.solver_diag()["operator"] == "ArrayBlock"


def test_the_pair_route_refuses_to_fall_back_into_an_out_of_memory(monkeypatch):
    monkeypatch.setattr(_hm, "_FRAG_DENSE_MAX_GB", 1e-12)
    sim = _grid(ArrayBlockSolver, 7, 7, jitter=0.3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert sim._prefers_dense_for_fragmentation() is False
    frag = [w for w in caught if issubclass(w.category, ArrayBlockFragmented)]
    assert len(frag) == 1
    assert "array operator ran anyway" in str(frag[0].message)


def test_the_advisory_is_an_hmatrix_fragmented():
    """A filter written for the tree's advisory still catches this one."""
    assert issubclass(ArrayBlockFragmented, HMatrixFragmented)


def test_require_lattice_fft_raises_instead_of_going_dense():
    """The caller asked for an assertion: a dense answer would satisfy no part
    of it, so the build's own refusal must be what they see."""
    sim = _grid(ArrayBlockSolver, 7, 7, jitter=0.3, require_lattice_fft=True)
    assert sim._prefers_dense_for_fragmentation() is False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(LatticeFFTUnavailable, match="regular lattice"):
            sim.compute_impedance()


# ---------------------------------------------------------------------
# Every dense fallback reads "dense" in the result
# ---------------------------------------------------------------------


def test_the_hmatrix_fragmentation_fallback_reports_the_dense_route(monkeypatch):
    """The same defect on the parent: a fragmentation fallback reported
    "hmatrix" in `fill_report()` on a dense fill."""
    sim = _grid(HMatrixSolver, 6, 6)
    _trip_the_tree(monkeypatch, sim)
    fresh = _grid(HMatrixSolver, 6, 6)
    _solve(fresh)
    assert fresh.fill_report(wires=False)["route"] == "dense"
    # And the accelerated route still names itself.
    monkeypatch.undo()
    accel = _grid(HMatrixSolver, 6, 6)
    _solve(accel)
    assert accel.fill_report(wires=False)["route"] == "hmatrix"


def test_a_degenerate_partition_still_runs_the_trees_check(monkeypatch):
    """One connected structure: nothing to block, so the H-matrix is what
    would run, and its fragmentation still sends the solve dense -- now
    reported as such."""
    zs = np.linspace(-3.0, 3.0, 41)
    w = [np.array([(0.0, 0.0, zs[i]), (0.0, 0.0, zs[i + 1])]) for i in range(40)]
    kw = dict(
        wires=w,
        n_per_edge_per_wire=[[2]] * len(w),
        wavelength=8.0,
        wire_radius=0.005,
        feeds=[(20, 0.0, 1 + 0j)],
        degree=2,
    )
    _trip_the_tree(monkeypatch, ArrayBlockSolver(**kw))
    sim = ArrayBlockSolver(**kw)
    _z, caught = _solve(sim)
    kinds = [x.category for x in caught]
    assert kinds.count(HMatrixFragmented) == 1, kinds
    assert sim.fill_report(wires=False)["route"] == "dense"
    diag = sim.solver_diag()
    assert diag["operator"] == "dense" and "cluster tree" in diag["reason"], diag
