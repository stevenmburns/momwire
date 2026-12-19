"""The C++ sinusoidal front half is `SinusoidalSolver`'s, to the bit.

`src/momwire/_sinusoidal_front_core.cpp` copies what the solver derives from
its constructor arguments before any fill (momwire#1607 B2): the constants,
the junction normalisation, `_build_geometry` and `_basis_coefs(geom, k)`.
`scripts/core_split/sinusoidal_front_compare.py` feeds the REAL solver the
arguments the NEC-4.2 build records at every operating point of a deck, and
these tests hold the C++ dump equal to it over:
- the NEC-4.2 fixtures and the whole fixture tree;
- hand-written decks for each shape `_build_geometry` and `_basis_coefs`
  branch on: in-wire neighbours only, V / T / cross junctions (N- and N+
  with both sigma signs), a closed loop, a radius step (the per-segment
  `a_const`), a free end at each side, a wire end on a perfect ground and a
  grounded junction (`ground_minus` / `ground_plus` and their P-sum atoms),
  the Sommerfeld ground above the plane, an FR sweep (one point per
  frequency), and the segment-in-the-plane refusal;
- a wire listed twice (momwire#1042): merged as it runs, merged reversed
  under wire loading, and refused when the copy carries the feed;
- a wholly-buried deck at k_m (momwire#1607 B6a), and one with wires on
  both sides of the interface and no crossing junction (momwire#1718 S12);
- a buried wire's free end in the plane (momwire#2222).
- two crossing nodes either side of the crossing-node floor (momwire#2209).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the reader copies CPython 3.12's float rules"
)


def _compare_module():
    spec = importlib.util.spec_from_file_location(
        "core_split_sinusoidal_front_compare",
        ROOT / "scripts" / "core_split" / "sinusoidal_front_compare.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nc = _compare_module()


@pytest.fixture(scope="module")
def acc():
    from momwire import _accel

    if _accel.acc is None or not hasattr(_accel.acc, "sinusoidal_front_dump"):
        pytest.skip("no compiled accelerator with the sinusoidal front half")
    return _accel.acc


def _decks(root):
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in (".nec", ".deck")
    ]


def test_the_nec42_fixtures_have_the_same_front(acc):
    counts, mismatches = nc.compare(_decks(FIXTURES / "eznec_nec42"))
    assert not mismatches, mismatches[:2]
    assert counts["fronts"] >= 50, counts


# Default-lane budget is 5 s; CI median 5.4 s Linux (momwire 0.85.0 release prep).
@pytest.mark.slow
def test_every_fixture_deck_has_the_same_front(acc):
    counts, mismatches = nc.compare(_decks(FIXTURES))
    assert not mismatches, mismatches[:2]
    assert counts["fronts"] >= 200, counts


@pytest.mark.parametrize("rule", [None, "nec2", "nec42"])
def test_the_radius_step_decks_have_the_same_front(rule, acc, monkeypatch):
    # momwire#1644: the per-end basis under both junction rules
    if rule is None:
        monkeypatch.delenv("MOMWIRE_JUNCTION_RULE", raising=False)
    else:
        monkeypatch.setenv("MOMWIRE_JUNCTION_RULE", rule)
    counts, mismatches = nc.compare(_decks(FIXTURES / "nec42_radius_step_1644"))
    assert not mismatches, mismatches[:2]
    assert counts["fronts"] >= 80, counts


FR = "FR 0 1 0 0 299.7925\n"


def deck(geometry: str, body: str, ge: str = "GE 0") -> str:
    return "CM front\nCE\n" + geometry + ge + "\n" + body + "EN\n"


DIPOLE = "GW 1 11 0 0 -.25 0 0 .25 .001\n"
# An even count puts a segment boundary at the origin, where NEC connects.
EVEN = "GW 1 10 0 0 -.25 0 0 .25 .001\n"
SQUARE = (
    "GW 1 4 0 0 0 .2 0 0 .001\nGW 2 4 .2 0 0 .2 .2 0 .001\n"
    "GW 3 4 .2 .2 0 0 .2 0 .001\nGW 4 4 0 .2 0 0 0 0 .001\n"
)

PARASITE = "GW 2 9 .2 0 -.23 .2 0 .23 .001\n"
# Two buried rods, each risen to its own crossing node and on as a monopole
TWO_RODS = (
    "GW 1 4 0 0 -.5 0 0 0 .001\nGW 2 10 0 0 0 0 0 5 .001\n"
    "GW 3 4 {sep} 0 -.5 {sep} 0 0 .001\nGW 4 10 {sep} 0 0 {sep} 0 5 .001\n"
)
TWO_RODS_THICK = TWO_RODS.replace(" .001\n", " .01\n")


def rods(spec) -> str:
    """Buried rods each risen to its own crossing node and on as a monopole,
    one `(x, radius)` per rod."""
    out = []
    for i, (x, a) in enumerate(spec):
        out.append(f"GW {2 * i + 1} 4 {x} 0 -.5 {x} 0 0 {a}\n")
        out.append(f"GW {2 * i + 2} 10 {x} 0 0 {x} 0 5 {a}\n")
    return "".join(out)


# momwire#2314: the pair binding the floor is the smallest separation / floor,
# not the closest: 1 mm rods 0.015 m apart (0.75 of 0.02 m) and 5 mm rods
# 0.02 m apart (0.667 of 0.03 m) bind on the 5 mm pair.
MIXED_RADIUS_RODS = rods([(0, 0.001), (0.015, 0.001), (1, 0.005), (1.02, 0.005)])
# ... and at a = 0.02 / 6 the two terms tie exactly (6 x 0.0033333333333333335
# == 0.02 in binary): the floor is 0.02 m and the metre term is the one named.
TIE_RODS = TWO_RODS.replace(" .001\n", " .0033333333333333335\n")
GROUND = "GN 2 0 0 0 13 .005\n"

CASES = [
    ("dipole", deck(DIPOLE, FR + "EX 0 1 6 0 1\nXQ\n"), "fronts"),
    (
        "v_junction",
        deck(
            "GW 1 5 0 0 0 .2 0 .2 .001\nGW 2 5 0 0 0 -.2 0 .2 .001\n",
            FR + "EX 0 1 1 0 1\nXQ\n",
        ),
        "fronts",
    ),
    (
        "t_junction",
        deck(EVEN + "GW 2 5 0 0 0 .3 0 0 .001\n", FR + "EX 0 1 5 0 1\nXQ\n"),
        "fronts",
    ),
    (
        "cross_junction",
        deck(
            EVEN + "GW 2 5 0 0 0 .3 0 0 .001\nGW 3 5 0 0 0 -.3 0 0 .001\n",
            FR + "EX 0 1 5 0 1\nXQ\n",
        ),
        "fronts",
    ),
    (
        "end_to_end",
        deck(
            "GW 1 5 0 0 -.25 0 0 0 .001\nGW 2 5 0 0 .25 0 0 0 .001\n",
            FR + "EX 0 1 5 0 1\nXQ\n",
        ),
        "fronts",
    ),
    ("square_loop", deck(SQUARE, FR + "EX 0 1 2 0 1\nXQ\n"), "fronts"),
    (
        "radius_step",
        deck(
            "GW 1 5 0 0 -.25 0 0 0 .001\nGW 2 5 0 0 0 0 0 .25 .002\n",
            FR + "EX 0 1 5 0 1\nXQ\n",
        ),
        "fronts",
    ),
    (
        "single_segment_wire",
        deck(DIPOLE + "GW 2 1 .3 0 -.05 .3 0 .05 .001\n", FR + "EX 0 1 6 0 1\nXQ\n"),
        "fronts",
    ),
    (
        "monopole_on_pec",
        deck(
            "GW 1 10 0 0 0 0 0 .25 .001\n",
            "GN 1\n" + FR + "EX 0 1 1 0 1\nXQ\n",
            ge="GE 1",
        ),
        "fronts",
    ),
    (
        "grounded_junction",
        deck(
            "GW 1 10 0 0 0 0 0 .25 .001\nGW 2 5 0 0 0 .2 0 .1 .001\nGW 3 5 0 0 0 -.2 0 .1 .001\n",
            "GN 1\n" + FR + "EX 0 1 1 0 1\nXQ\n",
            ge="GE 1",
        ),
        "fronts",
    ),
    (
        "sommerfeld_above",
        deck(
            "GW 1 11 0 0 .1 0 0 .6 .001\n",
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 1 6 0 1\nXQ\n",
        ),
        "fronts",
    ),
    ("sweep", deck(DIPOLE, "FR 0 4 0 0 250 25\nEX 0 1 6 0 1\nXQ\n"), "fronts"),
    (
        "loaded",
        deck(DIPOLE, "LD 4 1 3 3 50 0\nLD 5 0 0 0 5.8e7\n" + FR + "EX 0 1 6 0 1\nXQ\n"),
        "fronts",
    ),
    (
        "buried_vertical_at_k_m",
        deck(
            "GW 1 11 0 0 -1 0 0 -.5 .001\n",
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 1 6 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    (
        # momwire#1718 S12: wires on both sides with no crossing junction,
        # D2's stitched basis (each entry from its segment's medium's view)
        "above_and_below_stitched",
        deck(
            "GW 1 11 0 0 -1 0 0 -.5 .001\nGW 2 5 1 0 .5 1 0 2 .001\n",
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#2222: a buried wire's free end in the plane, read as ending in
    # the soil by both halves
    (
        "buried_free_end_in_plane",
        deck(
            "GW 1 21 -5 0 -.3 5 0 -.3 .001\nGW 2 3 5 0 -.3 5 0 0 .001\n",
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 1 11 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#1607 B6a: a wholly-buried deck's basis at k_m
    (
        "buried_at_k_m",
        deck(
            "GW 1 11 -3 0 -.3 3 0 -.3 .001\nGW 2 11 -3 1 -.3 3 1 -.3 .002\n",
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 1 6 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#2209: two crossing nodes 5 cm apart (over the 0.02 m floor:
    # refused by this family's one-node rule) and 1 cm apart (under it:
    # refused by the floor, its reason and remedy), the same words both halves
    (
        "two_crossing_nodes_5cm",
        deck(
            TWO_RODS.format(sep=0.05),
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    (
        "two_crossing_nodes_1cm",
        deck(
            TWO_RODS.format(sep=0.01),
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#2314: 10 mm rods, where six radii (0.06 m) binds over 0.02 m
    (
        "two_thick_crossing_nodes_5cm",
        deck(
            TWO_RODS_THICK.format(sep=0.05),
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    (
        "two_thick_crossing_nodes_12cm",
        deck(
            TWO_RODS_THICK.format(sep=0.12),
            "GN 2 0 0 0 13 .005\n" + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#2314: the binding pair, and the tie between the two terms
    (
        "mixed_radius_crossing_nodes",
        deck(MIXED_RADIUS_RODS, GROUND + FR + "EX 0 2 3 0 1\nXQ\n", ge="GE -1"),
        "fronts",
    ),
    (
        "tie_crossing_nodes_under",
        deck(
            TIE_RODS.format(sep=0.0199),
            GROUND + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    (
        "tie_crossing_nodes_at",
        deck(
            TIE_RODS.format(sep=0.02),
            GROUND + FR + "EX 0 2 3 0 1\nXQ\n",
            ge="GE -1",
        ),
        "fronts",
    ),
    # momwire#1042: a wire listed twice is solved once, or refused by name
    (
        "duplicate_merged",
        deck(
            DIPOLE + PARASITE + PARASITE.replace("GW 2", "GW 3"),
            FR + "EX 0 1 6 0 1\nXQ\n",
        ),
        "fronts",
    ),
    (
        "duplicate_reversed_merged",
        deck(
            DIPOLE + PARASITE + "GW 3 9 .2 0 .23 .2 0 -.23 .001\n",
            "LD 5 0 0 0 3.5e7\n" + FR + "EX 0 1 6 0 1\nXQ\n",
        ),
        "fronts",
    ),
    (
        "duplicate_fed_refused",
        deck(DIPOLE + "GW 2 11 0 0 -.25 0 0 .25 .001\n", FR + "EX 0 1 6 0 1\nXQ\n"),
        "fronts",
    ),
]


@pytest.mark.parametrize("name, text, expect", CASES, ids=[c[0] for c in CASES])
def test_a_hand_written_deck_has_the_same_front(name, text, expect, acc):
    cxx = nc.cxx_front(text, acc)
    assert nc.classify(cxx) == expect, cxx[:500]
    if expect == "declined":
        return
    diff = nc.dc.first_difference(nc.py_front(text), cxx)
    assert diff is None, diff


def test_crossing_nodes_under_the_floor_refuse_with_the_floor_words(acc):
    """momwire#2209: at 1 cm the C++ half refuses on the 0.02 m crossing-node
    floor (and names the remedy), not on the one-node rule; at 5 cm it does
    not reach the floor. momwire#2314: 10 mm rods refuse at 5 cm on the
    six-radii term, which the sentence names, and are served at 12 cm. The
    pair named is the first argmin of separation / floor, and at a = 0.02 / 6
    m, where the two terms tie, the metre term is the one named."""
    names = dict((c[0], c[1]) for c in CASES)
    under = nc.cxx_front(names["two_crossing_nodes_1cm"], acc)
    over = nc.cxx_front(names["two_crossing_nodes_5cm"], acc)
    floor = "from max(0.02 m, 6 x the larger wire radius at either node) apart".encode().hex()
    remedy = "Move the two nodes at least 0.02 m apart".encode().hex()
    assert floor in under and remedy in under
    assert floor not in over
    thick = nc.cxx_front(names["two_thick_crossing_nodes_5cm"], acc)
    thick_over = nc.cxx_front(names["two_thick_crossing_nodes_12cm"], acc)
    binds = "Here the wire radius binds: a = 0.01 m, so the floor is 6a = 0.06 m"
    assert binds.encode().hex() in thick
    assert "or use thinner wires at them".encode().hex() in thick
    assert floor not in thick_over
    # the binding pair is junctions 2 and 3 (the 5 mm rods), not the closest
    mixed = nc.cxx_front(names["mixed_radius_crossing_nodes"], acc)
    pair = "crossing junctions 2 and 3, at (1, 0) and (1.02, 0), stand 0.02 m"
    assert pair.encode().hex() in mixed
    assert "a = 0.005 m, so the floor is 6a = 0.03 m".encode().hex() in mixed
    # the tie: the floor is 0.02 m, the metre term is named, 0.02 m is served
    tie = nc.cxx_front(names["tie_crossing_nodes_under"], acc)
    assert "Here the 0.02 m term binds (a = 0.00333333 m".encode().hex() in tie
    assert "or use thinner wires".encode().hex() not in tie
    assert floor not in nc.cxx_front(names["tie_crossing_nodes_at"], acc)


def _values(dump: str, name: str) -> list[str]:
    """The first point's values under geometry/basis key `name`, as dumped."""
    lines = dump.splitlines()
    hexed = name.encode().hex()
    for line in lines:
        if line.startswith("front.structures[0].points[0].") and line.endswith(
            f".key = str {hexed}"
        ):
            prefix = line[: -len(f".key = str {hexed}")] + ".value["
            return [x.rsplit(" ", 1)[1] for x in lines if x.startswith(prefix)]
    raise AssertionError(f"no key {name!r}")


def test_the_branches_are_reached(acc):
    """Not vacuous: both sigma signs, a ground flag on each side, a grounded
    junction and several operating points appear in the C++ dumps."""
    dumps = {name: nc.cxx_front(text, acc) for name, text, _e in CASES}
    # (a V and two collinear wires chain into one polyline at a degree-2
    # node; the signs come from the three- and four-way junctions)
    signs = [
        v
        for name in ("t_junction", "cross_junction")
        for key in ("nm_sigma", "np_sigma")
        for v in _values(dumps[name], key)
    ]
    assert "-1" in signs and "1" in signs
    assert "True" in _values(dumps["monopole_on_pec"], "ground_minus")
    assert _values(dumps["grounded_junction"], "grounded_junctions")
    assert "True" in _values(dumps["grounded_junction"], "ground_minus")
    assert ".points : list 4" in dumps["sweep"]


def test_a_segment_in_the_plane_is_refused_as_python_refuses(acc):
    text = deck(
        "GW 1 5 0 0 .5 0 0 .1 .001\nGW 2 5 0 0 .1 .3 0 .1 .001\nGW 3 4 .3 0 .1 .3 0 0 .001\n"
        "GW 4 4 .3 0 0 .6 0 0 .001\n",
        "GN 1\n" + FR + "EX 0 1 1 0 1\nXQ\n",
        ge="GE 1",
    )
    cxx = nc.cxx_front(text, acc)
    py = nc.py_front(text)
    assert nc.dc.first_difference(py, cxx) is None
    if " ! ValueError " not in cxx:
        pytest.skip("the deck reader or build refuses this geometry before the front")
