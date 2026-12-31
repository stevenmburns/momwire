"""The ACA truncation default, and what it does and does not fix (momwire#971).

`aca_tol` bounded the rank truncation of ONE admissible block; the error in Z
is the accumulation over all of them. Measured, that runs 10^2 to 10^3 times
`aca_tol`, erratically — so the old 1e-4 read as "0.1 % accurate" and left up
to 7.4 % on the driving-point impedance of repeated-element decks.

It is 1e-6 since #971. Four of the five designs the catalog ladder flagged
improve by two to three orders of magnitude.

THE FIFTH IS NOT A TOLERANCE PROBLEM AND THIS FILE SAYS SO RATHER THAN
LOOSENING TO FIT. `loops.skyloop_lmatch` returns the SAME answer at 1e-4 and
1e-6 — 4.79e-03 relative, unchanged to five decimals — and then collapses to
5e-08 somewhere between 3e-08 and 1e-08:

    aca_tol   1e-04    1e-06    1e-07    3e-08    1e-08
    rel       4.80e-3  4.80e-3  4.80e-3  3.32e-4  3.59e-7

That is a step, not convergence: a block whose ACA stops one rank early and
needs a tolerance two orders tighter to take the extra iteration. `aca_eta`
moves it not at all. Tightening the default far enough to catch it would cost
9.4x dense on that deck, so it is filed separately rather than paid for here,
and gated below as UNCHANGED — this PR neither fixes nor breaks it.

momwire#2525's outer theta steps (Steve 12-30) took the step out of this
design: on the new lattice its ACA converges at 1e-6 (4.6e-7 from dense with
the check off; 1e-4 still leaves 4.7e-3, as an ordinary tolerance would). The
step was the operator's on the coarse zone-4 lattice. The same two claims are
made first on the invented decks of `_stagnation_decks` (momwire#2543), which
stagnate on the shipped lattice; the two skyloop tests that measured the step
follow on the lattice they were measured on (`pre_2525_lattice`, conftest).
"""

from __future__ import annotations


import warnings

import numpy as np
import pytest

from _catalog_fixture import catalog_cell
from _stagnation_decks import STAGNANT
from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire.hmatrix import DEFAULT_ACA_TOL

# The five the catalog ladder flagged over 1e-3 (antennaknobs#1282 rows).
TOLERANCE_FIXED = [
    "arrays.folded_invveearray",
    "arrays.moxonarray",
    "wire.sterba",
    "wire.sterba_bl",
]
STEP_NOT_TOLERANCE = "loops.skyloop_lmatch"
# The pre-#979 operator: the sampled-residual check can never fire, so the
# step-function defect #973 was filed on is reproduced rather than described.
_NO_CHECK = {"somm_residual_tol": float("inf")}
GROUND = ("finite", 13.0, 0.005)

# momwire#988: these decks gate momwire's own accelerator behaviour, so they
# read the banked geometry rather than importing antennaknobs -- no momwire CI
# lane installs it, so the old importorskip meant this whole file ran nowhere,
# and three of its cases sat red through a nine-lane dispatch.
# This file parametrises mult as [1, 2]; the bank names those rungs.
_RUNG = {1: "coarse", 2: "default", 4: "refined"}


def _z(design, mult, cls, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = cls(**catalog_cell(design, _RUNG[mult], degree=2, **kw))
        return complex(np.asarray(solver.compute_impedance()[0]).ravel()[0])


def test_the_default_is_the_one_written_down_once():
    """`ArrayBlockSolver` subclasses `HMatrixSolver` and inherits its
    constructor, so there is one literal. A second one is how the two
    accelerators would come to disagree about their own default.

    CONSTRUCTED, not introspected. `ArrayBlockSolver.__init__` forwards through
    `**kwargs`, so `inspect.signature` has no `aca_tol` parameter to report and
    the introspective version of this test raised `KeyError` — the same trap
    momwire has hit before with `HMatrixSolver` reporting zero keyword
    arguments while accepting the whole B-spline option set. Build the object
    and read what it actually holds.
    """
    import numpy as np

    wires = [np.array([(0.0, 0.0, -2.0), (0.0, 0.0, 2.0)])]
    for cls in (HMatrixSolver, ArrayBlockSolver):
        s = cls(
            wires=wires,
            n_per_edge_per_wire=[[8]],
            wavelength=8.0,
            wire_radius=0.01,
            feeds=[(0, 2.0, 1 + 0j)],
            degree=2,
        )
        assert s.aca_tol == DEFAULT_ACA_TOL, cls.__name__
    assert DEFAULT_ACA_TOL == 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("cls", [HMatrixSolver, ArrayBlockSolver], ids=["hm", "ab"])
@pytest.mark.parametrize("mult", [1, 2], ids=["default", "refined"])
@pytest.mark.parametrize("design", TOLERANCE_FIXED)
def test_the_accelerators_agree_with_dense_on_the_flagged_designs(design, mult, cls):
    """Within 1e-3 relative of dense b-spline degree 2 at the same mesh.

    Measured worst over these sixteen cells: 1.15e-04 — an order of magnitude
    inside the bar, which is stated rather than pinned so a regression that
    stays under 1e-3 is still a regression someone can see.
    """
    ref = _z(design, mult, BSplineSolver)
    got = _z(design, mult, cls)
    rel = abs(got - ref) / abs(ref)
    assert rel < 1e-3, (
        f"{design} x{mult} {cls.__name__}: {rel:.3e} ({got!r} vs {ref!r})"
    )


@pytest.mark.slow
@pytest.mark.parametrize("mult", [1, 2], ids=["default", "refined"])
def test_the_old_default_fails_that_bar(mult):
    """Delete-the-line. `arrays.folded_invveearray` is the worst cell in the
    ladder and 1e-4 misses the bar on it by an order of magnitude at the
    default mesh and two at the refined one."""
    ref = _z("arrays.folded_invveearray", mult, BSplineSolver)
    old = _z("arrays.folded_invveearray", mult, ArrayBlockSolver, aca_tol=1e-4)
    rel = abs(old - ref) / abs(ref)
    assert rel > 1e-3, (
        f"the old 1e-4 default now passes the bar at x{mult} ({rel:.3e}) — the "
        f"gate above no longer demonstrates anything"
    )


def _deck_currents(deck, cls, **kw):
    """The whole current vector: one port of these decks does not see what the
    stagnated factorisation drops (see `_stagnation_decks`)."""
    solver = cls(**STAGNANT[deck], **kw)
    return np.asarray(solver.compute_impedance()[1])


def _deck_rel(a, ref):
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


@pytest.mark.parametrize("deck", sorted(STAGNANT))
def test_a_stagnating_deck_is_fixed_by_the_check_not_by_this_default(deck):
    """Both arms, on the shipped lattice. With the check off the tolerance is
    irrelevant between the old default and this one; with it on the deck agrees
    with dense."""
    ref = _deck_currents(deck, BSplineSolver)
    off_old = _deck_currents(deck, HMatrixSolver, aca_tol=1e-4, **_NO_CHECK)
    off_new = _deck_currents(deck, HMatrixSolver, **_NO_CHECK)
    rel_off = _deck_rel(off_new, ref)
    moved = float(np.linalg.norm(off_new - off_old) / np.linalg.norm(ref))
    assert moved < rel_off * 1e-4, (
        f"{deck}: with the check disabled the tolerance moves the answer by "
        f"{moved:.3e} against an error of {rel_off:.3e}"
    )
    assert 1e-2 < rel_off < 2e-1, f"{deck} moved: {rel_off:.3e}"

    rel_on = _deck_rel(_deck_currents(deck, HMatrixSolver), ref)
    assert rel_on < 1e-5, f"{deck}: the sampled check should fix this, {rel_on:.3e}"
    assert rel_on < rel_off / 100.0


@pytest.mark.parametrize("deck", sorted(STAGNANT))
def test_a_stagnating_deck_shows_a_step_and_the_check_removes_it(deck):
    """Flat, then a cliff, on the shipped lattice. Flat over 1e-4..1e-6 on both
    decks. Where the cliff falls differs (the crossed deck escapes at 1e-7, the
    tee only at 1e-10), so the far rung asserted is the one past both."""
    ref = _deck_currents(deck, BSplineSolver)
    off, on = {}, {}
    for tol in (1e-4, 1e-5, 1e-6, 1e-10):
        off[tol] = _deck_rel(
            _deck_currents(deck, HMatrixSolver, aca_tol=tol, **_NO_CHECK), ref
        )
        on[tol] = _deck_rel(_deck_currents(deck, HMatrixSolver, aca_tol=tol), ref)
    flat = [off[t] for t in (1e-4, 1e-5, 1e-6)]
    assert max(flat) / min(flat) < 1.01, f"the plateau is not flat: {off}"
    assert off[1e-10] < flat[0] / 1e3, f"no cliff by 1e-10: {off}"
    assert max(on.values()) < 1e-5, f"the check should flatten all rungs: {on}"


@pytest.mark.slow
@pytest.mark.usefixtures("pre_2525_lattice")
@pytest.mark.parametrize("mult", [1, 2], ids=["default", "refined"])
def test_the_step_design_is_unchanged_by_this_default(mult):
    """`loops.skyloop_lmatch` is not fixed by the TOLERANCE — and since #979 it
    is fixed by the sampled-residual check instead.

    Both arms are asserted, so neither can pass vacuously. With the check
    DISABLED (`somm_residual_tol=inf`, the pre-#979 operator) the tolerance is
    still irrelevant and the error is still ~4.8e-03, which is the premise
    #973 was filed on. With the check ON — the shipped default — the design
    agrees with dense at every tolerance.
    """
    ref = _z(STEP_NOT_TOLERANCE, mult, BSplineSolver)
    off_old = _z(STEP_NOT_TOLERANCE, mult, HMatrixSolver, aca_tol=1e-4, **_NO_CHECK)
    off_new = _z(STEP_NOT_TOLERANCE, mult, HMatrixSolver, **_NO_CHECK)
    rel_off = abs(off_new - ref) / abs(ref)
    moved = abs(off_new - off_old) / abs(ref)
    # The original claim, still true of the operator underneath: the two
    # tolerances agree to ~1e-6 of the error they leave, so the mechanism is
    # not truncation. A converging scheme would move.
    assert moved < rel_off * 1e-4, (
        f"with the check disabled the tolerance now moves this design by "
        f"{moved:.3e} against an error of {rel_off:.3e}; #973 rests on the "
        f"premise that it does not"
    )
    assert 1e-3 < rel_off < 6e-3, f"skyloop_lmatch moved: {rel_off:.3e}"

    # And what #979 changed: the shipped default fixes it.
    on_new = _z(STEP_NOT_TOLERANCE, mult, HMatrixSolver)
    rel_on = abs(on_new - ref) / abs(ref)
    assert rel_on < 1e-5, f"the sampled check should fix this design, got {rel_on:.3e}"
    assert rel_on < rel_off / 100.0


@pytest.mark.slow
@pytest.mark.usefixtures("pre_2525_lattice")
def test_the_step_really_is_a_step_and_not_slow_convergence():
    """The claim #973's separate filing rests on: flat, then a cliff — and
    that #979's check removes it rather than tightening into it.

    Measured on the pre-#979 operator (`somm_residual_tol=inf`): 4.802e-03,
    4.803e-03, 4.803e-03 across aca_tol 1e-4/1e-6/1e-7, then 3.59e-07 at 1e-8.
    If this were ordinary convergence the middle rungs would improve
    gradually and the right answer would be to tighten the default further.
    They do not.
    """
    ref = _z(STEP_NOT_TOLERANCE, 2, BSplineSolver)
    off, on = {}, {}
    for tol in (1e-4, 1e-6, 1e-7, 1e-8):
        off[tol] = abs(
            _z(STEP_NOT_TOLERANCE, 2, HMatrixSolver, aca_tol=tol, **_NO_CHECK) - ref
        ) / abs(ref)
        on[tol] = abs(
            _z(STEP_NOT_TOLERANCE, 2, HMatrixSolver, aca_tol=tol) - ref
        ) / abs(ref)
    flat = [off[t] for t in (1e-4, 1e-6, 1e-7)]
    assert max(flat) / min(flat) < 1.01, f"the plateau is not flat: {off}"
    assert off[1e-8] < flat[0] / 1e3, f"no cliff between 1e-7 and 1e-8: {off}"
    # #979: with the check on there is no plateau to step over.
    assert max(on.values()) < 1e-5, f"the check should flatten all rungs: {on}"
