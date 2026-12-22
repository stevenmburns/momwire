"""The sector route's declines name the deck's own wires, and say when it is
the loads, not the geometry, that break the symmetry (momwire#2111, the
rotational-symmetry subset; momwire 0.100.1).

- Through a deck, a wire is named by its GW tag, the way the radius-step
  advisory does since momwire#2088; a solver wire the importer chained from
  several cards names each of them. Through the Python API, which has no
  tags, the message says "wire index N" (`test_rotational_off_axis_1897`
  and `test_rotational_symmetry_1029` hold that side).
- A deck whose CONDUCTORS are N copies of a sector, with a load (or a
  source) on one sector only, is declined with a sentence that says so and
  names the loaded wire. It used to read the load's split as geometry: the
  NEC-5 drop-in, which cuts a wire at a loaded node, saw 13 off-axis wires
  and blamed "rotation by 2*pi/13"; the portal blamed a vertex count.
- A deck with every sleeve loaded is still served.

The decks are invented: a whip over four radials with four sleeve wires,
one load per sleeve.
"""

from __future__ import annotations

import io
import re
import warnings

import pytest

from momwire import _features as F
from momwire import _rotational_symmetry as rs
from momwire.bspline import BSplineSolver
from momwire.dropin.nec2c import _portal
from momwire.dropin.nec5 import _shell
from momwire.sinusoidal import SinusoidalSolver

ENV = "MOMWIRE_X_ROTATIONAL_SYMMETRY"

_GEOMETRY = """\
GW 1 12 0 0 1.0 0 0 1.3 0.002
GW 2 8 0 0 1.3 0 0 1.5 0.002
GW 3 10 0 0 1.0 0.5000 0.0000 1.0 0.002
GW 4 10 0 0 1.0 0.0000 0.5000 1.0 0.002
GW 5 10 0 0 1.0 -0.5000 0.0000 1.0 0.002
GW 6 10 0 0 1.0 0.0000 -0.5000 1.0 0.002
GW 7 1 0 0 1.3 0.0200 0.0000 1.3 0.002
{sleeve8}
GW 9 1 0 0 1.3 0.0000 0.0200 1.3 0.002
GW 10 8 0.0000 0.0200 1.3 0.0000 0.0200 1.1 0.002
GW 11 1 0 0 1.3 -0.0200 0.0000 1.3 0.002
GW 12 8 -0.0200 0.0000 1.3 -0.0200 0.0000 1.1 0.002
GW 13 1 0 0 1.3 0.0000 -0.0200 1.3 0.002
GW 14 8 0.0000 -0.0200 1.3 0.0000 -0.0200 1.1 0.002
"""
_SLEEVE8 = "GW 8 8 0.0200 0.0000 1.3 0.0200 0.0000 1.1 0.002"


def sleeve_deck(loads=(8, 10, 12, 14), *, sleeve8=_SLEEVE8, ex="EX 0 1 1 0 1 0"):
    lines = [
        "CM invented sleeve whip, 4 radials, sleeve loads",
        "CE",
        _GEOMETRY.format(sleeve8=sleeve8).rstrip("\n"),
        "GE 1",
        "GN 2 0 0 0 13 0.005",
        *(f"LD 0 {t} 4 0 10 1e-7 0" for t in loads),
        ex,
        "FR 0 2 0 0 140 3",
        "XQ",
        "EN",
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def on(monkeypatch):
    for f in F.FEATURES.values():
        for var in (f.env, *f.aliases):
            monkeypatch.delenv(var, raising=False)
    # momwire#2407: feed_break is opt-in (Steve, 12-22), and where its
    # break engages exact_kernel="auto" on the dense solve the sector route
    # steps aside; this module's subject is the route's own machinery, so
    # it runs on the flag-off basis.
    monkeypatch.setenv("MOMWIRE_X_FEED_BREAK", "0")
    monkeypatch.setenv(ENV, "1")
    return monkeypatch


def run(monkeypatch, deck, route, basis):
    """`(declined messages, whether any solve was on the route)`."""
    mapped = []
    with monkeypatch.context() as m:
        for cls in (BSplineSolver, SinusoidalSolver):
            original = cls.compute_port_solution

            def recorded(solver, *a, _f=original, **k):
                mapped.append(solver._rotational_map is not None)
                return _f(solver, *a, **k)

            m.setattr(cls, "compute_port_solution", recorded)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if route == "nec2c":
                with _portal.engine_scope():
                    rc = _portal.main(
                        [],
                        stdin=io.StringIO(deck),
                        stdout=io.StringIO(),
                        stderr=io.StringIO(),
                        prog=f"momwire-nec2c-{basis}",
                    )
                assert rc == 0
            else:
                _shell.render(deck, basis=basis, dialect=route)
    declined = sorted(
        {
            str(w.message)
            for w in caught
            if issubclass(w.category, rs.RotationalSymmetryDeclined)
        }
    )
    return declined, any(mapped)


ROUTES = [("nec2c", "bs2"), ("nec2c", "sinusoidal"), ("nec5", "bs2")]


@pytest.mark.parametrize(("route", "basis"), ROUTES)
def test_every_sleeve_loaded_is_served(on, route, basis):
    declined, mapped = run(on, sleeve_deck(), route, basis)
    assert mapped and not declined


@pytest.mark.parametrize(("route", "basis"), ROUTES)
def test_one_load_is_named_as_the_loads_breaking_the_symmetry(on, route, basis):
    (why,) = run(on, sleeve_deck(loads=(8,)), route, basis)[0]
    assert "the conductors are 4-fold symmetric about the axis (0.000, 0.000)" in why
    assert "but the loads and sources are not" in why
    assert "a load (an undriven port)" in why
    assert "The loads break the symmetry" in why
    # Not the geometry's sentences, and not the wrong N.
    assert "2*pi/13" not in why and "vertices against" not in why
    assert "index" not in why
    if route == "nec5":
        # The NEC-5 drop-in cuts GW 8 at the loaded node; both pieces are
        # GW 8's.
        assert "on wire 8," in why
    else:
        # The portal chains the one-segment stub GW 7 and the sleeve GW 8
        # into one solver wire, and names both cards.
        assert "on wires 7 and 8 (chained into one)," in why


def test_a_source_on_one_sleeve_is_named_as_a_source(on):
    deck = sleeve_deck(loads=(), ex="EX 0 8 2 0 1 0")
    (why,) = run(on, deck, "nec2c", "bs2")[0]
    assert "but the loads and sources are not" in why
    assert "its rotated images are not all ports" in why
    assert "on wires 7 and 8 (chained into one)," in why
    assert "load" not in why.split("are not:")[1].split(".")[0]


def test_a_radius_step_on_one_sleeve_is_named_as_a_split(on):
    """GW 8 written as two cards of two radii: the conductors are the same,
    but one sleeve is two solver wires where its copies are one."""
    split = (
        "GW 8 4 0.0200 0.0000 1.3 0.0200 0.0000 1.2 0.002\n"
        "GW 15 4 0.0200 0.0000 1.2 0.0200 0.0000 1.1 0.003"
    )
    (why,) = run(on, sleeve_deck(loads=(), sleeve8=split), "nec2c", "bs2")[0]
    assert "the conductors are 4-fold symmetric" in why
    assert "but their division into wires is not" in why
    assert "is split where its rotated copies are not" in why
    assert re.search(r": wires? [0-9]", why) and "index" not in why


def test_a_moved_post_is_named_by_its_tag(on):
    """momwire#1897's shape through a deck: a whip on the axis inside four
    off-axis posts, one post moved. The tags run out of line order, so a tag
    is not an index plus one."""
    deck = "\n".join(
        [
            "CM invented caged whip",
            "CE",
            "GW 40 11 0 0 0.0 0 0 1.0 0.002",
            "GW 24 5 0.0 -0.08 0.1 0.0 -0.08 0.4 0.002",
            "GW 21 5 0.08 0.0 0.1 0.08 0.0 0.4 0.002",
            "GW 23 5 -0.09 0.0 0.1 -0.09 0.0 0.4 0.002",
            "GW 22 5 0.0 0.08 0.1 0.0 0.08 0.4 0.002",
            "GE 0",
            "EX 0 40 6 0 1 0",
            "FR 0 1 0 0 140 0",
            "XQ",
            "EN",
        ]
    )
    (why,) = run(on, deck + "\n", "nec2c", "bs2")[0]
    found = re.search(r"the first is wire (\d+), which stands", why)
    assert found and int(found.group(1)) in (21, 22, 23, 24), why
    assert "index" not in why
