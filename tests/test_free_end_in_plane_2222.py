"""A buried wire whose free end stands in the ground plane is served (momwire#2222).

Under GE -1 a wire wholly below the interface whose end rises exactly to it,
with nothing joined there, is a buried wire ending a hair below the surface:
the licensed NEC-5 is continuous through z = 0 (221.69 + j52.20 ohm on the
issue's deck at -10 mm, -1 mm, 0, +1 mm and +10 mm). momwire refused it on
every door. `_medium_spec.soil_free_ends` now reads that end as ending in the
soil, in every solver's constructor and in the C++ front halves that replay
them. Invented decks only.
"""

from __future__ import annotations

import ctypes
import glob
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel, _ground_spec, _medium_spec
from momwire.bspline import BSplineSolver
from momwire.deck._cards import DeckError
from momwire.deck._nec2 import parse_nec2
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec2c._portal import run_deck
from momwire.dropin.nec5 import _nec4, _serve

# The issue's deck, the riser's free end at {z}.
_DECK = """CE free end in plane
GW 1 21 -5. 0. -0.3 5. 0. -0.3 0.001
GW 2 3 5. 0. -0.3 5. 0. {z} 0.001
GE -1
GN 2 0 0 0 13.0 0.005
FR 0 1 0 0 7.1 0.
EX 0 1 11 0 1. 0.
XQ 0
EN
"""

_SOIL = dict(ground_z=0.0, ground_eps=(13.0, 0.005), ground_model="sommerfeld")


def _z(run):
    return run.sources[0].impedance


def _nec5_z(z, basis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _z(_serve.serve(parse_nec5(_DECK.format(z=z)), basis=basis))


# --- the helper --------------------------------------------------------------


def test_a_buried_free_end_in_the_plane_moves_ten_tolerances_down():
    riser = np.array([(5.0, 0.0, -0.3), (5.0, 0.0, 0.0)])
    radial = np.array([(-5.0, 0.0, -0.3), (5.0, 0.0, -0.3)])
    out, moved = _medium_spec.soil_free_ends([radial, riser], 0.0)
    assert moved == ((1, "end"),)
    tol = _ground_spec.ground_touch_tol(riser)
    assert out[1][-1, 2] == 0.0 - 10.0 * tol
    # only that coordinate moves, and the caller's arrays are not written
    assert np.array_equal(out[1][:-1], riser[:-1])
    assert np.array_equal(out[1][-1, :2], riser[-1, :2])
    assert riser[-1, 2] == 0.0
    assert out[0] is radial


def test_both_free_ends_of_a_buried_u_move():
    u = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, -0.5), (2.0, 0.0, -0.5), (2.0, 0.0, 0.0)])
    _out, moved = _medium_spec.soil_free_ends([u], 0.0)
    assert moved == ((0, "start"), (0, "end"))


@pytest.mark.parametrize(
    "wires",
    [
        # a contact ABOVE the plane: the ground-contact case, untouched
        [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)])],
        # a crossing junction: a wire above starts where the buried one ends
        [
            np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)]),
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 10.0)]),
        ],
        # two buried wires meeting in the plane: a junction, not a free end
        [
            np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)]),
            np.array([(1.0, 0.0, -0.3), (0.0, 0.0, 0.0)]),
        ],
        # an end already clear of the touch band is served where it is
        [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, -1e-6)])],
        # a wire through the plane is the deck seams' split, not this
        [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.3)])],
        # an interior anchor in the plane is mid-span touchdown
        [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0), (1.0, 0.0, -0.3)])],
        # an edge lying in the plane
        [np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)])],
    ],
    ids=[
        "contact",
        "crossing",
        "buried-junction",
        "clear",
        "through",
        "touchdown",
        "in-plane",
    ],
)
def test_nothing_else_moves(wires):
    out, moved = _medium_spec.soil_free_ends(wires, 0.0)
    assert moved == ()
    assert out is wires


def test_free_space_is_never_an_interface():
    wires = [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)])]
    assert _medium_spec.soil_free_ends(wires, None) == (wires, ())


# --- the doors ----------------------------------------------------------------


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_the_nec5_seam_serves_it_continuously(basis):
    """At z = 0 the answer is the free end's depth -> 0 limit: within 1e-5
    of the 0.1 mm-deep end, and between it and the end 1 mm deep would put
    it no further than the change from -1 mm to -0.1 mm."""
    at_0 = _nec5_z("0.", basis)
    below = _nec5_z("-0.0001", basis)
    deeper = _nec5_z("-0.001", basis)
    assert abs(at_0 - below) <= 1e-5 * abs(below), (at_0, below)
    assert abs(at_0 - below) <= abs(below - deeper), (at_0, below, deeper)


@pytest.mark.parametrize("basis", ["bs2", "razor2p", "sg"])
def test_an_address_on_the_free_end_is_refused_as_a_free_end(basis):
    """The narrowed refusal's other inputs (momwire CLAUDE.md): a source AT
    the in-plane end. The seam used to read that node as a ground contact; on
    a buried wire it is a free end, refused exactly as it is 0.1 mm deeper
    (before the fix razor2p served it as the node below and SG returned
    1e33 ohm)."""
    text = _DECK.format(z="{z}").replace("EX 0 1 11 0", "EX 0 2 3 0")
    said = []
    for z in ("0.", "-0.0001"):
        with pytest.raises(_serve.ServeRefusal) as exc:
            _serve.serve(parse_nec5(text.format(z=z)), basis=basis)
        said.append(str(exc.value))
    assert said[0] == said[1]
    assert "addresses a FREE end of wire 2" in said[0]


def test_the_nec42_slot_serves_it():
    out = _nec4.render(_DECK.format(z="0."), basis="bs2")
    assert "NEC ERROR" not in out
    assert "ANTENNA INPUT PARAMETERS" in out


def test_the_nec2c_portal_serves_it_and_never_says_write_ge_1():
    out, _err = run_deck(_DECK.format(z="0."))
    assert "ERROR" not in out, out[-600:]
    assert "write GE 1" not in out
    below, _err = run_deck(_DECK.format(z="-0.0001"))
    assert "ERROR" not in below


def test_the_portal_names_a_contact_beside_buried_wires_without_ge_1():
    """A vertical standing on the plane beside a buried radial it is not
    joined to is still refused under GE -1, but GE 1 is refused for a deck
    with buried wires (momwire#2210), so the sentence offers the crossing."""
    deck = (
        "CE c\nGW 1 9 0 0 0 0 0 10 .001\nGW 2 5 1 0 -.3 4 0 -.3 .001\nGE -1\n"
        "GN 2 0 0 0 13. .005\nEX 0 1 1 0 1.\nFR 0 1 0 0 7.1\nXQ\nEN\n"
    )
    out, _err = run_deck(deck)
    assert "write GE 1" not in out
    said = (
        "wire 1's end stands in the ground plane (z = 0) on a deck with buried "
        "wires, and nothing below continues it"
    )
    assert said in out
    # the Python reader says the same words as the C++ one run_deck reached
    with pytest.raises(DeckError, match="nothing below continues it") as exc:
        parse_nec2(deck)
    assert str(exc.value) in out
    # and reads the buried free end as no contact at all
    parse_nec2(_DECK.format(z="0."))


@pytest.mark.parametrize("cls", ["bs2", "razor", "sinusoidal"])
def test_the_native_api_serves_it(cls):
    from momwire.razor import RazorSolver
    from momwire.sinusoidal import SinusoidalSolver

    wires = [
        [(-5.0, 0.0, -0.3), (5.0, 0.0, -0.3)],
        [(5.0, 0.0, -0.3), (5.0, 0.0, 0.0)],
    ]
    kw = dict(
        wires=wires,
        n_per_edge_per_wire=[[21], [3]],
        feeds=[(0, 5.0, 1 + 0j)],
        wavelength=299.792458 / 7.1,
        wire_radius=0.001,
        **_SOIL,
    )
    solver = {
        "bs2": BSplineSolver,
        "razor": RazorSolver,
        "sinusoidal": SinusoidalSolver,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = solver[cls](**kw)
        assert s.soil_ends == ((1, "end"),)
        tol = _ground_spec.ground_touch_tol(np.array(wires[1]))
        assert s.wires_polylines[1][-1, 2] == 0.0 - 10.0 * tol
        y = np.asarray(s.compute_port_solution().y).ravel()[0]
    assert np.isfinite(y) and y.real > 0


# --- C++ == Python ------------------------------------------------------------

acc = _accel.acc


def _blas():
    import numpy

    found = sorted(
        glob.glob(
            str(Path(numpy.__file__).parent.parent / "numpy.libs" / "*openblas64*")
        )
    )
    if not found:
        pytest.skip("no bundled OpenBLAS beside numpy (not a wheel install)")
    lib = ctypes.CDLL(found[0])

    def sym(name):
        for n in (f"scipy_cblas_{name}64_", f"cblas_{name}64_"):
            if hasattr(lib, n):
                return ctypes.cast(getattr(lib, n), ctypes.c_void_p).value
        pytest.skip(f"no {name} in numpy's OpenBLAS")

    return [
        sym(n)
        for n in ("dgemm", "dgemv", "ddot", "zgemm", "zgemv", "zdotu_sub", "zdotc_sub")
    ]


@pytest.mark.skipif(
    acc is None or not hasattr(acc, "bspline_buried_stages"),
    reason="needs the extension's buried stages hook",
)
def test_bs2s_cxx_buried_fill_is_pythons_z_to_the_bit():
    """The C++ front half moves the end as `BSplineSolver.__init__` does, so
    the buried Z is the same bits (`test_crossing_below_member_2192`'s
    harness)."""
    raw = _DECK.format(z="0.").encode("latin-1")
    entries = acc.bspline_front_geometry(raw)
    stages = acc.bspline_buried_stages(raw, _blas(), True)
    got = [(e, st) for e, st in zip(entries, stages, strict=False) if st]
    assert len(got) == 1, len(got)
    entry, st = got[0]
    assert "stopped" not in st, st.get("stopped")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(**entry["kwargs"])
    assert s.soil_ends  # not vacuous: the Python side moved an end
    s._apply_loading = lambda Z, **_k: Z
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Zp = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    n = Zp.shape[0]
    Zc = np.asarray(st["Z"], dtype=np.complex128).reshape(n, n)
    assert np.array_equal(Zp.view(np.uint64), Zc.view(np.uint64))


@pytest.mark.skipif(
    acc is None or not hasattr(acc, "razor_front_build"),
    reason="needs the razor C++ front half",
)
def test_razors_cxx_front_reads_it_buried_and_hands_it_on():
    """The razor front half used to raise the ends-in-plane sentence here;
    now it reads the wire as buried and declines to the Python buried fill,
    as it does for any buried deck."""
    from test_razor_cxx_front import BASE

    kw = {
        **BASE,
        "wires": [
            [(-5.0, 0.0, -0.3), (5.0, 0.0, -0.3)],
            [(5.0, 0.0, -0.3), (5.0, 0.0, 0.0)],
        ],
        "n_per_edge_per_wire": [[21], [3]],
        "feeds": [(0, 5.0, 1.0 + 0j)],
        **_SOIL,
    }
    assert acc.razor_front_build(kw) == {"decline": "buried-fill"}


@pytest.mark.skipif(
    acc is None or not hasattr(acc, "nec4_deck_dump"),
    reason="needs the C++ nec2 / nec4 reader",
)
def test_the_cxx_nec2_reader_says_what_python_says():
    contact = (
        "CE c\nGW 1 9 0 0 0 0 0 10 .001\nGW 2 5 1 0 -.3 4 0 -.3 .001\nGE -1\n"
        "GN 2 0 0 0 13. .005\nEX 0 1 1 0 1.\nFR 0 1 0 0 7.1\nXQ\nEN\n"
    )
    first = acc.nec4_deck_dump(contact.encode("latin-1"), "nec2").split("\n")[0]
    assert first.startswith("parse ! DeckError "), first
    with pytest.raises(DeckError) as exc:
        parse_nec2(contact)
    assert bytes.fromhex(first.split(" ")[3]).decode("utf-8") == str(exc.value)
    served = acc.nec4_deck_dump(_DECK.format(z="0.").encode("latin-1"), "nec2")
    assert "DeckError" not in served.split("\n")[0]
