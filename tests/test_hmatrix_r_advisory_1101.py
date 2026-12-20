"""momwire#1101: the H-matrix route says when it cannot resolve R.

Its far blocks are ACA factorisations truncated at `aca_tol` and its solve
stops at `solve_tol`. Both errors are relative to the structure, so they land
on Z_in as an ABSOLUTE floor, and on a small, heavily reactive loop the floor
is larger than R itself. Steve's decision (12-18): an advisory, not a
refusal. `HMatrixSolver.resistance_floor` estimates the floor from the solve
already paid for, and the comment above `HMatrixUnresolvedResistance` derives
it.

THE DECK IS INVENTED. The issue's motivating deck is a user's; this one is a
regular 16-gon loop of 1 m radius, 1 mm wire, 12 segments a side, in free
space at 1 MHz. Measured on it (rocketlake, defaults): dense bs2 serves
R = 3.63e-05 ohm, X = +54.61 ohm (R/|X| = 6.7e-07); the H-matrix route serves
R = -4.23e-04 ohm, NEGATIVE, the issue's own symptom; its floor is 0.207 ohm.
The same loop at 14 MHz has R = 4.57 ohm and is served to 3e-4, which is the
ordinary-deck control on the same geometry.

Each gate is paired with the thing that would make it vacuous: "it fires" with
"it is silent on an ordinary deck", both with a mutation of the condition, and
"advisory" with the served answer staying bit-identical.
"""

from __future__ import annotations

import io
import math
import re
import warnings

import pytest

from momwire import HMatrixSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c import _portal
from momwire.dropin.nec5 import _serve
from momwire.hmatrix import HMatrixUnresolvedResistance


def _loop(mhz, sides=16, per_side=12, radius=1.0, wire=1e-3):
    """The invented loop: a regular `sides`-gon in the z = 0 plane, fed at
    the middle of its first side."""
    pts = [
        (
            radius * math.cos(2 * math.pi * i / sides),
            radius * math.sin(2 * math.pi * i / sides),
        )
        for i in range(sides)
    ]
    cards = ["CM momwire#1101 invented small loop", "CE"]
    for i in range(sides):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % sides]
        cards.append(
            f"GW {i + 1},{per_side},{x1:.6f},{y1:.6f},0.,{x2:.6f},{y2:.6f},0.,{wire}"
        )
    mid = (per_side + 1) // 2
    cards += ["GE 0", f"FR 0,1,0,0,{mhz}", f"EX 0,1,{mid},0,1.,0.", "XQ", "EN"]
    return "\n".join(cards) + "\n"


SMALL_LOOP = _loop(1.0)
SAME_LOOP_14MHZ = _loop(14.0)
# Three parallel half-wave-ish dipoles at 14 MHz: a deck of the class the
# route serves (R 15.65 ohm, floor/R 2e-6 measured).
DIPOLES = (
    "CM momwire#1101 three dipoles\nCE\n"
    "GW 1,41,0,0,-5,0,0,5,.001\nGW 2,41,1,0,-5,1,0,5,.001\n"
    "GW 3,41,2,0,-5,2,0,5,.001\nGE 0\nFR 0,1,0,0,14.\n"
    "EX 0,1,21,0,1.,0.\nXQ\nEN\n"
)


def _serve_hm(text):
    """(impedance, [advisory texts]) through the NEC-5 drop-in's serve."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = _serve.serve(parse_nec5(text), basis="hmatrix")
    said = [
        str(w.message)
        for w in caught
        if issubclass(w.category, HMatrixUnresolvedResistance)
    ]
    return run.sources[0].impedance, said


@pytest.fixture
def floors(monkeypatch):
    """Every floor `advise_r_resolution` judged, so a silent result can be
    told apart from a check that never ran."""
    seen = []
    real = HMatrixSolver.advise_r_resolution

    def spy(self, *a, **k):
        out = real(self, *a, **k)
        seen.append(out)
        return out

    monkeypatch.setattr(HMatrixSolver, "advise_r_resolution", spy)
    return seen


@pytest.fixture
def fallback_off(monkeypatch):
    """The advisory as #2446 shipped it: the dense fallback that now answers
    when it fires (tests/test_hmatrix_r_dense_fallback_1101.py) opted out."""
    monkeypatch.setenv("MOMWIRE_HMATRIX_R_DENSE_FALLBACK", "0")


def test_it_fires_on_the_invented_loop_with_its_sentence(floors, fallback_off):
    z, said = _serve_hm(SMALL_LOOP)
    assert len(said) == 1, said
    assert "cannot resolve R" in said[0]
    assert "Use the dense bs2 basis instead" in said[0]
    assert "tighten aca_tol and solve_tol together" in said[0]
    # The floor is far above what was served, not borderline: the issue's
    # "self-protecting" property, an unresolved R is of the order of the
    # floor or below it.
    (floor,) = floors
    assert floor > 10 * abs(z.real), (floor, z)


def test_it_is_silent_on_ordinary_decks_and_the_check_ran(floors):
    for text in (DIPOLES, SAME_LOOP_14MHZ):
        floors.clear()
        z, said = _serve_hm(text)
        assert said == [], said
        (floor,) = floors  # judged, not skipped
        assert floor is not None and floor < abs(z.real), (floor, z)
    # The dipoles clear it by five orders of magnitude, the 14 MHz loop by
    # more than ten times.
    assert floor < 0.2 * abs(z.real)


def test_the_answer_is_served_unchanged(monkeypatch, fallback_off):
    """Advisory in fact, with the fallback off: with the check stubbed out
    the bytes are the same."""
    z, said = _serve_hm(SMALL_LOOP)
    assert said
    monkeypatch.setattr(HMatrixSolver, "advise_r_resolution", lambda *a, **k: None)
    z_off, said_off = _serve_hm(SMALL_LOOP)
    assert said_off == []
    assert z == z_off


@pytest.mark.parametrize("floor_value", [0.0, math.inf])
def test_mutating_the_condition_flips_both_verdicts(monkeypatch, floor_value):
    """Delete the condition and the gates above go red. A floor of zero (the
    estimate gone) silences the loop; an infinite one (the comparison gone,
    i.e. always fire) stamps the ordinary deck."""
    monkeypatch.setattr(
        HMatrixSolver, "resistance_floor", lambda self, *a, **k: floor_value
    )
    _, loop_said = _serve_hm(SMALL_LOOP)
    _, dipole_said = _serve_hm(DIPOLES)
    if floor_value == 0.0:
        assert loop_said == []
        assert dipole_said == []
    else:
        assert len(loop_said) == 1
        assert len(dipole_said) == 1


def test_the_aca_half_is_what_catches_this_loop(monkeypatch):
    """The derivation says the truncation term dominates on this deck (the
    GMRES half is computed exactly, the ACA half estimated). Drop the ACA
    half and the loop goes silent, so that term is load-bearing; it is not
    the residual alone that decides."""
    real = HMatrixSolver.resistance_floor_parts
    monkeypatch.setattr(
        HMatrixSolver,
        "resistance_floor_parts",
        lambda self, *a, **k: (lambda p: None if p is None else (p[0], 0.0))(
            real(self, *a, **k)
        ),
    )
    _, said = _serve_hm(SMALL_LOOP)
    assert said == []


def test_the_solver_api_and_the_nec2_portal_say_it_too(monkeypatch):
    """The other two ways a deck reaches this route: `compute_impedance` on
    the class (here on the very solver the serve built), and the NEC-2
    drop-in (`momwire-nec2c-hmatrix`)."""
    built = {}
    real = _serve.construct_solver

    def capture(cls, kwargs, **rest):
        built.update(cls=cls, kwargs=dict(kwargs), rest=rest)
        return real(cls, kwargs, **rest)

    monkeypatch.setattr(_serve, "construct_solver", capture)
    _serve_hm(SMALL_LOOP)
    monkeypatch.undo()
    assert built["cls"] is HMatrixSolver
    # The serve cuts the fed wire and feeds a node gap through its port
    # column, at 0 V; the class API needs that gap driven (momwire#1164).
    rest = dict(built["rest"])
    assert rest["feeds"] == [] and len(rest["node_gaps"]) == 1, rest["node_gaps"]
    rest["node_gaps"] = [(w, end, 1.0 + 0j) for w, end, _v in rest["node_gaps"]]
    solver, _ek = _serve.construct_solver(built["cls"], built["kwargs"], **rest)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.compute_impedance()
    assert any(issubclass(w.category, HMatrixUnresolvedResistance) for w in caught)

    out = io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _portal.engine_scope():
            rc = _portal.main(
                [],
                stdin=io.StringIO(SMALL_LOOP),
                stdout=out,
                stderr=io.StringIO(),
                prog="momwire-nec2c-hmatrix",
            )
    assert rc == 0, out.getvalue()
    assert re.search(r"ANTENNA INPUT PARAMETERS", out.getvalue())
    assert any(issubclass(w.category, HMatrixUnresolvedResistance) for w in caught)


def test_the_advisory_is_discoverable_the_way_antennaknobs_finds_them():
    assert HMatrixUnresolvedResistance.__module__.split(".")[0] == "momwire"
    assert issubclass(HMatrixUnresolvedResistance, UserWarning)
