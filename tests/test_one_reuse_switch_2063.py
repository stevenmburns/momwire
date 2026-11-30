"""One fill-reuse switch, `pair_reuse` (momwire#2063 step 4).

`pair_reuse=True` (or MOMWIRE_X_PAIR_REUSE=1) turns on everything each
solver reuses: bs2's census and its same-edge Toeplitz form, razor2p's
fill-pair reuse, the sinusoidal class map. False turns all of it off. It is
the only spelling: the per-family keywords `offset_reuse` and
`razor_pair_reuse` and their variables MOMWIRE_X_OFFSET_REUSE and
MOMWIRE_X_RAZOR_PAIR_REUSE were removed in 0.100.0, and are inert or refused
(the last section).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from momwire import _features as F
from momwire.bspline import BSplineSolver
from momwire.razor import RazorSolver
from momwire.sinusoidal import SinusoidalSolver

OFFSET = "MOMWIRE_X_OFFSET_REUSE"
RAZOR = "MOMWIRE_X_RAZOR_PAIR_REUSE"
WHOLE = "MOMWIRE_X_PAIR_REUSE"


@pytest.fixture
def no_features(monkeypatch):
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    return monkeypatch


def _bspline(n=21, **kw):
    wire = [[[0.0, -2.5, 10.0], [0.0, 2.5, 10.0]]]
    return BSplineSolver(wires=wire, n_per_edge_per_wire=[[n]], wire_radius=1e-3, **kw)


def _razor(**kw):
    return RazorSolver(
        wires=[np.array([[0.0, -5.0, 8.0], [0.0, 5.0, 8.0]])],
        nsegs=31,
        wire_radius=0.001,
        wavelength=20.0,
        nec5_quadrature=True,
        **kw,
    )


def _sin(**kw):
    return SinusoidalSolver(
        wires=[np.array([[0.0, -2.6, 8.0], [0.0, 2.6, 8.0]])],
        n_per_edge_per_wire=[[41]],
        wavelength=10.7,
        wire_radius=1e-3,
        **kw,
    )


def _bs_on(s):
    assert s._reuse_on is s._offset_reuse, "the census and the Toeplitz form apart"
    return s._reuse_on


razor_certified = pytest.mark.skipif(
    not F.certified("pair_reuse", solver="razor"),
    reason="razor2p's pair reuse is not certified on this platform",
)


# --- the whole switch -----------------------------------------------------------


def test_the_switch_turns_bs2s_census_and_toeplitz_form_on_and_off(no_features):
    assert _bs_on(_bspline()) is False
    assert _bs_on(_bspline(pair_reuse=True)) is True
    assert _bs_on(_bspline(pair_reuse=False)) is False
    no_features.setenv(WHOLE, "1")
    assert _bs_on(_bspline()) is True
    assert _bs_on(_bspline(pair_reuse=False)) is False


@razor_certified
def test_the_switch_turns_razor2ps_reuse_on_and_off(no_features):
    assert _razor()._pair_reuse == 0
    assert _razor(pair_reuse=True)._pair_reuse == 1
    assert _razor(pair_reuse=False)._pair_reuse == 0
    no_features.setenv(WHOLE, "1")
    assert _razor()._pair_reuse == 1
    assert _razor(pair_reuse=False)._pair_reuse == 0


def test_the_switch_turns_the_sinusoidal_class_map_on_and_off(no_features):
    assert _sin().features_bound["pair_reuse"] is False
    assert _sin(pair_reuse=True).features_bound["pair_reuse"] is True
    no_features.setenv(WHOLE, "1")
    assert _sin().features_bound["pair_reuse"] is True
    assert _sin(pair_reuse=False).features_bound["pair_reuse"] is False


def test_the_cpp_routes_read_the_one_slot():
    # The executables' C++ fills read the switch's one slot: no route keeps
    # a request slot of an old part.
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "momwire"
    bs2 = (src / "_nec5_bspline_printout_core.cpp").read_text(encoding="utf-8")
    assert "fp.offset_reuse = fp.pair_reuse;" in bs2
    razor = (src / "_nec5_razor_seam_core.cpp").read_text(encoding="utf-8")
    assert "requested_features().pair_reuse ? 1 : 0" in razor


# --- the registry -------------------------------------------------------------------


def test_the_registry_carries_no_switchable_part():
    for old in ("offset_reuse", "razor_pair_reuse"):
        assert old not in F.FEATURES
        with pytest.raises(KeyError):
            F.enabled(old)
    pr = F.FEATURES["pair_reuse"]
    # per-family reach, kind and drift are data on the one row
    rows = {r.solver: (r.reach, r.kind, r.drift) for r in pr.families}
    assert rows == {
        "bspline": (9, "python", 2e-9),
        "razor": (8, "native", 2e-9),
        "sinusoidal": (11, "python", 5e-10),
    }
    assert pr.drift == max(r.drift for r in pr.families)
    assert pr.drift <= F.DEFAULT_DRIFT_MAX
    # a front end's fields stay the one row's
    assert pr.label and pr.summary and pr.offer is False
    # the only bound answer for the switch is the switch's
    s = _bspline(pair_reuse=True)
    assert set(s.features_bound) & {"offset_reuse", "razor_pair_reuse"} == set()
    assert s.features_bound["pair_reuse"] is True


# --- the bits -------------------------------------------------------------------------


def _bits(z):
    return np.atleast_1d(np.asarray(z, dtype=complex)).view(np.uint64)


# --- the removed spellings -------------------------------------------------------


def test_a_removed_keyword_is_refused_like_any_unknown_one(no_features):
    with pytest.raises(TypeError, match="offset_reuse"):
        _bspline(offset_reuse=True)
    with pytest.raises(TypeError, match="razor_pair_reuse"):
        _razor(razor_pair_reuse=True)
    with pytest.raises(TypeError, match="razor_pair_reuse"):
        _bspline(razor_pair_reuse=True)
    with pytest.raises(TypeError, match="offset_reuse"):
        _razor(offset_reuse=True)


def test_a_removed_variable_is_ignored_with_a_note(no_features):
    no_features.setattr(F, "_removed_env_warned", False)
    for var in (OFFSET, RAZOR):
        no_features.setenv(var, "1")
    with pytest.warns(FutureWarning) as seen:
        assert _bs_on(_bspline()) is False
    texts = sorted(str(w.message) for w in seen if w.category is FutureWarning)
    assert texts == sorted(
        f"{var} was removed in 0.100.0 and is ignored; use MOMWIRE_X_PAIR_REUSE"
        for var in (OFFSET, RAZOR)
    )
    # once per process, not per solver
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        assert _razor()._pair_reuse == 0
        assert _sin().features_bound["pair_reuse"] is False
        assert F.active() == [] and F.stamp() == ""
    # at "0" it does not override the switch, and under a deck's card it does
    # not override the card (the variable the card is read against is
    # MOMWIRE_X_PAIR_REUSE alone)
    for var in (OFFSET, RAZOR):
        no_features.setenv(var, "0")
    no_features.setenv(WHOLE, "1")
    assert _bs_on(_bspline()) is True
    assert F.enabled("pair_reuse", solver="razor") is True
    no_features.delenv(WHOLE)
    with F.pragma_scope("CM momwire: pair_reuse\nCE\n"):
        assert F.enabled("pair_reuse", solver="bspline") is True
        assert F.enabled("pair_reuse", solver="razor") is True


def test_a_removed_variable_is_named_at_any_non_blank_value(no_features):
    no_features.setattr(F, "_removed_env_warned", False)
    no_features.setenv(OFFSET, "0")
    no_features.setenv(RAZOR, " ")  # blank: not named
    with pytest.warns(FutureWarning, match=f"{OFFSET} was removed") as seen:
        _bspline()
    assert len(seen) == 1
