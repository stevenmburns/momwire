"""Plain `razor` is no longer a NAME anywhere (momwire#2429 stage 1).

momwire#2429 asked for a deprecation warning on every by-name route to the
plain `razor` basis. The census found no such route: plain razor (the same
`RazorSolver` without `nec5_quadrature`) left the deck roster at momwire#753,
so `razor` has been refused as an unknown basis on every front door ever
since. What survives is the CLASS, `RazorSolver(...)` constructed directly,
whose `nec5_quadrature` kwarg defaults to False; that is the shared core
razor2p is built on, and it stays silent (the brief: the shared core stays).

So stage 1 pins what is true rather than inventing a route to warn on:

* `razor` is refused by name, with no DeprecationWarning and no silent
  re-meaning, through `basis_entry`, `build_solver` and the NEC-5 serve entry,
  and is in no roster or alias table;
* razor2p raises nothing, by name or through a solve;
* a direct `RazorSolver` is silent in both lanes, and razor2p's roster entry
  answers bit-for-bit what the same class built by hand with its kwargs does.

Stage 2 removes the plain lane (`nec5_quadrature=False`); the census in
docs/razor-solver.md ("Retiring plain razor") lists where.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import RazorSolver, _basis_names
from momwire.deck import BASES, NEC2_BASES, build_solver
from momwire.deck._nec5 import parse_nec5
from momwire.deck._solver import basis_entry
from momwire.dropin.nec5 import _serve

ROOT = Path(__file__).resolve().parents[1]
NEC5_DECK = (
    ROOT / "tests" / "fixtures" / "eznec" / "decks" / "0036_dipole-in-free-space.nec"
)

PLAIN_NAMES = ("razor", "nec5-razor", "nec42-razor")


def _no_deprecation():
    # Only the deprecation classes: razor2p carries an unrelated, standing
    # far-mesh advisory (RazorFarMeshClass) that this test must not trip on.
    warnings.simplefilter("error", DeprecationWarning)
    warnings.simplefilter("error", FutureWarning)


def _wire_kw():
    length, n = 10.18946, 12
    pts = np.array([[0.0, 0.0, 0.0], [0.0, length, 0.0]])
    return dict(
        wires=[pts],
        nsegs=n,
        wire_radius=0.0010262,
        wavelength=299792458.0 / 14.0e6,
    )


def test_plain_razor_is_not_in_any_roster_or_alias_table():
    assert "razor" not in BASES
    assert "razor" not in NEC2_BASES
    assert "razor" not in _basis_names.BASIS_ALIASES
    assert "razor" not in _basis_names.RETIRED_BASES
    assert "razor2p" in BASES


@pytest.mark.parametrize("name", PLAIN_NAMES)
def test_plain_razor_is_refused_by_name_never_warned_never_remeant(name):
    with warnings.catch_warnings():
        _no_deprecation()
        with pytest.raises(ValueError, match="unknown basis"):
            basis_entry(name)
        model = parse_nec5(NEC5_DECK.read_text())
        with pytest.raises(ValueError, match="unknown basis"):
            build_solver(model, basis=name)


def test_the_nec5_serve_entry_refuses_plain_razor_by_name():
    with warnings.catch_warnings():
        _no_deprecation()
        with pytest.raises(_serve.ServeRefusal, match="unknown basis"):
            _serve.serve(parse_nec5(NEC5_DECK.read_text()), basis="razor")


def test_razor2p_by_name_emits_nothing():
    with warnings.catch_warnings():
        _no_deprecation()
        solver_class, kwargs = basis_entry("razor2p")
        assert solver_class is RazorSolver
        assert kwargs["nec5_quadrature"] is True
        assert _basis_names.canonical_basis("razor2p") == "razor2p"
        _serve.serve(parse_nec5(NEC5_DECK.read_text()), basis="razor2p")


def test_direct_razor_solver_is_silent_in_both_lanes_and_razor2p_is_unchanged():
    kw = _wire_kw()
    with warnings.catch_warnings():
        _no_deprecation()
        plain = RazorSolver(**kw)
        assert plain.nec5_quadrature is False
        z_plain = plain.compute_impedance()[0]
        entry_class, entry_kwargs = basis_entry("razor2p")
        z_entry = entry_class(**kw, **entry_kwargs).compute_impedance()[0]
        z_hand = RazorSolver(
            **kw, nec5_quadrature=True, exact_kernel="auto"
        ).compute_impedance()[0]
    assert z_entry == z_hand  # the roster entry is the class plus its kwargs
    assert z_plain != z_entry  # and the two lanes really are different answers
