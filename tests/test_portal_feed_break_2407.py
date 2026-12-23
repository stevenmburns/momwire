"""momwire#2407 step 1: the NEC-2 portal carries `feed_break`.

`feed_break` is an opt-in Python-kind feature of the B-spline family
(`momwire._features`, reach 1). The portal (`momwire.dropin.nec2c`) builds its
solver through `momwire.deck.build_solver` without a `feed_break` keyword, so
the registry decides: the variable `MOMWIRE_X_FEED_BREAK` seeds it, and an
unset one means momwire's default. A NEC-2 deck addresses segment CENTRES, so
every `EX` with the feature on is a fed segment centre that `BSplineSolver`
solves as two halves with the C0 break between them.

What this file holds:

* the portal's impedance with the feature on is the in-process solver's on
  the same geometry, built with the roster's bs2 keywords
  (`momwire.deck.BASES["bs2"]`, i.e. `exact_kernel="auto"`), to the house
  bound for a portal-vs-Python comparison: 1e-4 relative, the printed
  ANTENNA INPUT PARAMETERS row's own quantization
  (`tests/test_portal.py::test_is_card_matches_a_direct_momwire_solve`);
* a portal that dropped the flag would print the flag-off number, which on
  these decks is 3.5e-1 to 9e-3 away (the adversarial half of each check);
* the portal's port union: every `EX` of every execute group is a port of one
  solver, so each one is broken, as a Python solver given all the feeds is;
* with the feature off the banner and the numbers are the ones before.

The nec2c layout names no feature in its printout (its line 2 is a blank
line of the oracle's banner); the nec2d layout's line 2 does, through
`momwire._features.stamp`. Neither is pinned here.

Why `exact_kernel="auto"` matters here: with the break on, "auto" sees the
break's two halves as a C0 gap under the reduced kernel, where they are under
20 radii (`EXACT_KERNEL_AUTO_BREAK_H_OVER_A`, momwire#2407), and can resolve
True (momwire#2418, `_exact_kernel_gap_estimate`), so a bare
`BSplineSolver(feed_break=True)` (exact_kernel False) can differ from the
portal's bs2. On these decks the halves are 248 radii long, so "auto" stays
False and the two agree. That is the roster's choice, shared by every front
door's bs2, not the portal dropping anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire.deck import BASES
from momwire.dropin.nec2c import _portal as nec_portal
from momwire.dropin.nec2c import deck_frame

ENV = "MOMWIRE_X_FEED_BREAK"
# The house bound for portal against in-process (the printed row's own
# quantization; `test_is_card_matches_a_direct_momwire_solve`).
PORTAL_VS_PYTHON = 1e-4

L = 10.4
N = 21
A = 0.001
F_MHZ = 28.0
H = L / N


@pytest.fixture(autouse=True)
def _one_engine_per_test(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    with nec_portal.engine_scope():
        yield


def _deck(*ex_segs: int) -> str:
    """An invented 10.4 m dipole at 28 MHz (near a full wave, so a high
    impedance at the centre), one execute group per fed segment."""
    groups = "".join(f"EX 0 1 {seg} 0 1. 0.\nXQ\n" for seg in ex_segs)
    return (
        "CE invented full-wave dipole (momwire#2407)\n"
        f"GW 1 {N} 0. {-L / 2} 10. 0. {L / 2} 10. {A}\n"
        "GE 0\n"
        f"FR 0 1 0 0 {F_MHZ} 0.\n" + groups + "EN\n"
    )


def _aip_z(text: str) -> list[complex]:
    """Every ANTENNA INPUT PARAMETERS row's impedance, in order."""
    out, inside = [], False
    for line in text.splitlines():
        if line.strip(" -") == "ANTENNA INPUT PARAMETERS":
            inside = True
            continue
        tokens = line.split()
        if inside and len(tokens) == 11 and tokens[0].isdigit():
            out.append(complex(float(tokens[6]), float(tokens[7])))
            inside = False
    return out


def _portal(body: str) -> tuple[str, list[complex]]:
    out, err = deck_frame(body, terminator="EN")
    text = "\n".join(out)
    assert "ERROR" not in text, text
    return text, _aip_z(text)


def _python_y(feed_segs, feed_break):
    """The in-process solver on the portal's geometry: the roster's bs2
    keywords, one feed per segment centre (1-based NEC segment numbers)."""
    _cls, kwargs = BASES["bs2"]
    s = BSplineSolver(
        wires=[np.array([(0.0, -L / 2, 10.0), (0.0, L / 2, 10.0)])],
        n_per_edge_per_wire=[[N]],
        feeds=[(0, (seg - 0.5) * H, 1.0 + 0j) for seg in feed_segs],
        wavelength=nec_portal._C_LIGHT / (F_MHZ * 1e6),
        wire_radius=A,
        feed_break=feed_break,
        **kwargs,
    )
    return np.asarray(s.compute_y_matrix())


def _rel(a: complex, b: complex) -> float:
    return abs(a - b) / abs(b)


@pytest.mark.parametrize(
    ("seg", "moves_at_least"),
    [(11, 0.1), (5, 5e-3)],
    ids=["centre-fed", "off-centre-fed"],
)
def test_the_portal_answers_with_the_break_python_puts_there(
    monkeypatch, seg, moves_at_least
):
    _, (z_off,) = _portal(_deck(seg))
    monkeypatch.setenv(ENV, "1")
    _, (z_on,) = _portal(_deck(seg))
    z_py_on = 1.0 / complex(_python_y([seg], True)[0, 0])
    z_py_off = 1.0 / complex(_python_y([seg], False)[0, 0])
    # Off is the flag-off solve: the portal and Python agree there too.
    assert _rel(z_off, z_py_off) < PORTAL_VS_PYTHON, (z_off, z_py_off)
    # On, the portal is the Python solver with the break...
    assert _rel(z_on, z_py_on) < PORTAL_VS_PYTHON, (z_on, z_py_on)
    # ...and NOT the flag-off answer: a portal that dropped the flag prints
    # z_off, which these decks put 50 times the bound away or more (measured:
    # 3.5e-1 centre-fed, 9.2e-3 off-centre at segment 5).
    assert _rel(z_on, z_off) > moves_at_least, (z_on, z_off)
    assert _rel(z_py_on, z_py_off) > moves_at_least


def test_the_keyword_false_is_what_a_dropped_flag_would_print(monkeypatch):
    """The adversarial reference, computed rather than assumed: with the
    variable on, a solver built with `feed_break=False` (what a portal that
    passed an explicit off, or lost the flag on the way, would build) prints
    a number the portal's must not match."""
    monkeypatch.setenv(ENV, "1")
    _, (z_on,) = _portal(_deck(11))
    z_dropped = 1.0 / complex(_python_y([11], False)[0, 0])
    assert _rel(z_on, z_dropped) > 0.1, (z_on, z_dropped)


def test_the_portal_builds_a_broken_basis(monkeypatch):
    """Instrumented: the solver the portal constructs has the feature bound
    on, and its refinement site is the fed segment (0-based 10 of 21)."""
    seen = []
    real = BSplineSolver._feed_refine_sites

    def spy(self):
        sites = real(self)
        seen.append((dict(self.features_bound), sites))
        return sites

    monkeypatch.setattr(BSplineSolver, "_feed_refine_sites", spy)
    monkeypatch.setenv(ENV, "1")
    _portal(_deck(11))
    assert seen, "the portal never asked where to break"
    assert all(bound["feed_break"] for bound, _ in seen)
    assert {0: (10,)} in [sites for _, sites in seen]


def test_every_execute_groups_feed_is_broken(monkeypatch):
    """One fill answers every group (the portal's port union), so each
    group's `EX` is a port of the one solver and each is broken: group g's
    impedance is 1 / Y[g, g] of a Python solver given both feeds."""
    monkeypatch.setenv(ENV, "1")
    _, z = _portal(_deck(6, 16))
    y = _python_y([6, 16], True)
    assert len(z) == 2
    for g in range(2):
        z_py = 1.0 / complex(y[g, g])
        assert _rel(z[g], z_py) < PORTAL_VS_PYTHON, (g, z[g], z_py)


def test_off_is_the_banner_and_the_answer_before(monkeypatch):
    text_unset, z_unset = _portal(_deck(11))
    monkeypatch.setenv(ENV, "0")
    text_zero, z_zero = _portal(_deck(11))
    assert z_unset == z_zero
    assert nec_portal._banner_lines() == nec_portal._BANNER
    # The deck's own printout carries the trailing banner (NX frames only),
    # so compare the whole frame of an NX deck too, clocks masked.
    body = _deck(11).replace("EN\n", "NX\n")
    monkeypatch.delenv(ENV)
    a = _mask_clock(deck_frame(body)[0])
    monkeypatch.setenv(ENV, "0")
    b = _mask_clock(deck_frame(body)[0])
    assert a == b


def _mask_clock(lines: list[str]) -> list[str]:
    return [ln if "FILL:" not in ln else "<clock>" for ln in lines]
