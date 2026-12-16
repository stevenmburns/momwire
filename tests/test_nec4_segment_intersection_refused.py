"""The NEC-4.2 slot refuses a deck whose segments intersect away from a
junction, as licensed NEC-4.2's geometry check does (Steve, 12-15: each
dialect follows its reference program).

Mapped black box on invented decks (12-15, licensed NEC-4.2 Linux build,
inputs and outputs only): two segments refuse when they come closer than
1/1000 of the shorter one's length at a point that is not an end of both.
The radii and the angle do not enter, and the distance is Euclidean. A
point within the same bound of a segment's end counts as that end, so
wires that meet at segment ends (T, X, V, a wire ending on another's
interior segment boundary, an X whose crossing is a segment end on both)
are junctions and solve. A negative second integer on GE switches the check
off; EZNEC writes -1 there, and 0 and -1 are the values this dialect reads. Every refused and solved deck below gave the same verdict from NEC-4.2. NEC-5 and nec2c solve the refused decks, and their
dialects do not change. The C++ run half (the nec42 executables' route)
says the Python slot's sentence word for word.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import warnings

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the reader copies CPython 3.12's float rules"
)

FR = "FR 0 1 0 0 14\n"
# 11 segments of 10/11 m: the bound against an equal segment is 9.09e-4 m
A = "GW 1 11 0 0 -5 0 0 5 .01\n"


def deck(*wires: str, ex: str = "EX 0 1 6 0 1 0\n") -> str:
    return "CM intersecting\nCE\n" + "".join(wires) + "GE 0\n" + ex + FR + "XQ\nEN\n"


# (deck, the pairs the sentence names). Every one refused by NEC-4.2, which
# named the same first pair in its own numbering.
REFUSED = {
    "both_midpoints": (
        deck(A, "GW 2 11 -5 0 0 5 0 0 .01\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    "one_midpoint": (
        deck(A, "GW 2 11 -4.8 0 0 5.2 0 0 .01\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    "both_interiors": (
        deck(A, "GW 2 11 -4.8 0 .2 5.2 0 .2 .01\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    # 0.55 of the bound apart: skew wires that pass this close intersect
    "skew_within_bound": (
        deck(A, "GW 2 11 -5 .0005 0 5 .0005 0 .01\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    # a wire ending on another's segment interior: no junction there
    "end_on_interior": (
        deck(A, "GW 2 5 0 0 .2 5 0 .2 .01\n"),
        "tag 1 segment 6 and tag 2 segment 1",
    ),
    "through_a_wire_end": (
        deck(A, "GW 2 11 -5 0 5 5 0 5 .01\n"),
        "tag 1 segment 11 and tag 2 segment 6",
    ),
    "collinear_overlap": (
        deck(A, "GW 2 5 0 0 4.99 0 0 8 .01\n"),
        "tag 1 segment 11 and tag 2 segment 1",
    ),
    "thin_and_fat": (
        deck(A, "GW 2 11 -5 0 .2 5 0 .2 .05\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    # the crossing made by a GM copy: the check reads the built structure
    "gm_copy": (
        deck(A, "GM 1 1 0 90 0 0 0 0 1\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
    # through the midpoint of an arc's sixth chord, R cos(pi/22) from the axis
    "arc_chord": (
        deck("GW 1 11 0 -5 2.9694643 0 5 2.9694643 .01\n", "GA 2 11 3 0 180 .01\n"),
        "tag 1 segment 6 and tag 2 segment 6",
    ),
}
# Parallel 0.55 of the bound apart and half a segment along: every segment of
# one overlaps two of the other, 21 pairs, six named.
PARALLEL = deck(A, "GW 2 11 .0005 0 -4.5 .0005 0 5.5 .01\n")
PARALLEL_NAMED = (
    "tag 1 segment 1 and tag 2 segment 1; tag 1 segment 2 and tag 2 segment 1; "
    "tag 1 segment 2 and tag 2 segment 2; tag 1 segment 3 and tag 2 segment 2; "
    "tag 1 segment 3 and tag 2 segment 3; tag 1 segment 4 and tag 2 segment 3; "
    "and 15 more pairs"
)

# Every one solved by NEC-4.2.
SOLVED = {
    # 2.2 times the bound apart
    "skew_past_bound": deck(A, "GW 2 11 -5 .002 0 5 .002 0 .01\n"),
    "tee_at_a_wire_end": deck(A, "GW 2 5 0 0 5 5 0 5 .01\n"),
    "cross_at_shared_ends": deck(
        "GW 1 5 0 0 -5 0 0 0 .01\n",
        "GW 2 5 0 0 0 0 0 5 .01\n",
        "GW 3 5 -5 0 0 0 0 0 .01\n",
        "GW 4 5 0 0 0 5 0 0 .01\n",
        ex="EX 0 1 5 0 1 0\n",
    ),
    "end_on_a_segment_boundary": deck(
        "GW 1 10 0 0 -5 0 0 5 .01\n", "GW 2 5 0 0 0 5 0 0 .01\n"
    ),
    # an X through a segment end of both wires
    "cross_at_both_boundaries": deck(
        A, "GW 2 11 -4.5454545 0 .45454545 5.4545455 0 .45454545 .01\n"
    ),
    "vee": deck(A, "GW 2 11 0 0 5 1.7364818 0 -4.8480775 .01\n"),
    "collinear_end_to_end": deck(A, "GW 2 5 0 0 5 0 0 8 .01\n"),
    # GE's second integer negative: NEC-4.2 skips the check (-1 to -3 on GE
    # 0, 1 and -1 measured), and the crossing solves
    "check_switched_off": deck(A, "GW 2 11 -5 0 0 5 0 0 .01\n").replace(
        "GE 0\n", "GE 0 -1\n"
    ),
}


def sentence(named: str) -> str:
    return (
        f"NEC ERROR - segments of the deck's wires intersect: {named}. Each "
        "pair comes closer than 1/1000 of the shorter segment's length at a "
        "point that is not a segment end of both, so the wires cross or "
        "overlap where the deck joins nothing. NEC-4.2 refuses such a deck at "
        "its geometry check, and this engine's NEC-4.2 slot does too: move "
        "the wires apart, or divide them so that both have a segment end "
        "where they meet, and run the deck again"
    )


def _nec4(text: str, basis: str) -> str:
    from momwire.dropin.nec5 import _nec4

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _nec4.render(text, basis=basis)


def _structure(text: str):
    from momwire.dropin.nec2c._portal import parse_deck

    return parse_deck(text, dialect="nec4").structure


def _bases() -> list[str]:
    from momwire.deck import NEC2_BASES

    return sorted(NEC2_BASES)


# -- the rule, on the structure --------------------------------------------


@pytest.mark.parametrize("name", list(REFUSED))
def test_the_mapped_refusals_intersect(name):
    from momwire.dropin.nec5._nec4 import intersecting_segments

    assert intersecting_segments(_structure(REFUSED[name][0]))


# the geometry alone: the switched-off deck does cross
@pytest.mark.parametrize("name", [n for n in SOLVED if n != "check_switched_off"])
def test_the_mapped_junctions_and_clear_wires_do_not(name):
    from momwire.dropin.nec5._nec4 import intersecting_segments

    assert intersecting_segments(_structure(SOLVED[name])) == []


@pytest.mark.parametrize(
    ("offset", "refused"),
    # the bound against equal 10/11 m segments is 9.0909e-4 m, measured
    # 9.0909e-4 on NEC-4.2 (bisected), at both midpoints and off them
    [(8.9e-4, True), (9.3e-4, False)],
)
@pytest.mark.parametrize("along", [0.0, 0.2])
def test_the_bound_is_a_thousandth_of_the_shorter_segment(offset, refused, along):
    from momwire.dropin.nec5._nec4 import intersecting_segments

    b = f"GW 2 11 {-5 + along} {offset} {along} {5 + along} {offset} {along} .01\n"
    assert bool(intersecting_segments(_structure(deck(A, b)))) is refused
    # a wire of 55 segments of 2/11 m: the bound shrinks to 1.8e-4 m
    b = f"GW 2 55 -5 {offset / 5} 0 5 {offset / 5} 0 .01\n"
    assert bool(intersecting_segments(_structure(deck(A, b)))) is refused


def test_pairs_are_numbered_as_nec42_numbers_segments():
    from momwire.dropin.nec5._nec4 import intersecting_segments

    # NEC-4.2 named its segments 6 and 17 (0-based 5 and 16), and on the
    # parallel deck 21 pairs from (1, 12) to (11, 22)
    assert intersecting_segments(_structure(REFUSED["both_midpoints"][0])) == [(5, 16)]
    pairs = intersecting_segments(_structure(PARALLEL))
    assert len(pairs) == 21
    assert pairs[0] == (0, 11) and pairs[-1] == (10, 21)


# -- the slot ----------------------------------------------------------------


@pytest.mark.parametrize("name", list(REFUSED))
def test_the_slot_refuses_an_intersecting_deck(name):
    text, named = REFUSED[name]
    out = _nec4(text, "bs2")
    assert sentence(named) in out, out[-900:]
    assert "CURRENTS AND LOCATION" not in out


@pytest.mark.parametrize(
    "basis", ["sinusoidal", "bs1", "sg", "hmatrix", "arrayblock", "pulse"]
)
def test_every_basis_refuses_it(basis):
    text, named = REFUSED["both_interiors"]
    out = _nec4(text, basis)
    assert sentence(named) in out, out[-900:]


def test_six_pairs_are_named_and_the_rest_counted():
    out = _nec4(PARALLEL, "bs2")
    assert sentence(PARALLEL_NAMED) in out, out[-900:]


@pytest.mark.parametrize("name", list(SOLVED))
def test_the_slot_still_solves_junctions_and_clear_wires(name):
    out = _nec4(SOLVED[name], "bs2")
    assert "NEC ERROR" not in out, out[-900:]
    assert "ANTENNA INPUT PARAMETERS" in out


def test_a_second_ge_integer_of_zero_keeps_the_check():
    text, named = REFUSED["both_midpoints"]
    out = _nec4(text.replace("GE 0\n", "GE 0 0\n"), "bs2")
    assert sentence(named) in out, out[-900:]


def test_a_wire_listed_twice_keeps_its_own_sentence():
    # a copy is also a full overlap; the duplicate's sentence, which names
    # the copy to delete, is the one a deck hears (momwire#2107), and pulse
    # keeps its own words
    text = deck(A, A.replace("GW 1", "GW 2"))
    assert "momwire#2107" in _nec4(text, "bs2")
    pulse = _nec4(text, "pulse")
    assert REFUSAL not in pulse


# -- the other dialects: unchanged -------------------------------------------

# the sentence's own words: the decks' comment card says "intersecting"
REFUSAL = "segments of the deck's wires intersect"


@pytest.mark.parametrize(
    "name", ["both_midpoints", "end_on_interior", "collinear_overlap"]
)
def test_the_nec5_slot_still_solves_it(name):
    from momwire.dropin.nec5._shell import render

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = render(REFUSED[name][0], basis="bs2")
    assert REFUSAL not in out
    assert "ANTENNA INPUT PARAMETERS" in out, out[-900:]


@pytest.mark.parametrize(
    "name", ["both_midpoints", "end_on_interior", "collinear_overlap"]
)
def test_the_nec2c_portal_still_solves_it(name):
    path = pathlib.Path(sys.executable).parent / "momwire-nec2c-bs2"
    if not path.exists():
        pytest.skip(f"{path.name} is not installed beside this interpreter")
    out = subprocess.run(
        [str(path), "-", "-"],
        input=REFUSED[name][0],
        capture_output=True,
        text=True,
        env={"PATH": str(path.parent), "MOMWIRE_ADVISORIES": "deck"},
        check=True,
        timeout=300,
    ).stdout
    assert REFUSAL not in out
    assert "ANTENNA INPUT PARAMETERS" in out, out[-900:]


# -- the C++ run half (the executables' route) -------------------------------


def _run_compare():
    spec = importlib.util.spec_from_file_location(
        "core_split_nec4_run_compare_intersect",
        ROOT / "scripts" / "core_split" / "nec4_run_compare.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", params=["sinusoidal", "bs2"])
def cxx(request):
    from momwire import _accel

    rc = _run_compare()
    basis = request.param
    if _accel.acc is None or not hasattr(_accel.acc, rc.BINDINGS[basis]):
        pytest.skip(f"no compiled accelerator with the {basis} NEC-4.2 run half")
    try:
        rc.blas_addresses(basis)
    except (IndexError, AttributeError, OSError):
        pytest.skip("no bundled OpenBLAS beside numpy / SciPy (not a wheel install)")
    return rc, _accel.acc, basis


@pytest.mark.parametrize("name", [*REFUSED, "parallel"])
def test_the_cxx_run_half_refuses_it_in_the_same_words(name, cxx):
    rc, acc, basis = cxx
    text, named = (PARALLEL, PARALLEL_NAMED) if name == "parallel" else REFUSED[name]
    ok, out = rc.cxx_printout(text, acc, basis=basis)
    assert ok, out[:400]
    assert sentence(named) in out, out[-900:]
    a, _ = rc.mask(rc.py_printout(text, basis))
    b, _ = rc.mask(out)
    assert rc.first_difference(a, b) is None, rc.first_difference(a, b)


@pytest.mark.parametrize("name", list(SOLVED))
def test_the_cxx_run_half_still_prints_them(name, cxx):
    rc, acc, basis = cxx
    ok, out = rc.cxx_printout(SOLVED[name], acc, basis=basis)
    assert ok, out[:400]
    assert "NEC ERROR" not in out, out[-900:]
