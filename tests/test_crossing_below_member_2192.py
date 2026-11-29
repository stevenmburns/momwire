"""momwire#2192: a crossing node whose ONE buried member carries a radius the
other buried wires do not.

The class is a ground-mounted vertical whose base runs through a short stub
across the surface into buried radials of a THINNER wire, bonded to the
stub's lower end. Only the stub meets the crossing node; the radials join it
at an ordinary below-below junction at depth. The whole-side rule refused it
("differ within the below wires"). It is the mirror of momwire#1140:

* `a_below`, the radius the node's POINT tests take, is the radius of the one
  below wire standing at the node (`_below_interface.crossing_below_member`);
* the far buried wires' LINE tests keep their own radius in the crossing fill
  (`_crossing_fill.below_line_groups` / `below_node_radii`), the observer-
  radius regularisation every bs2 and SG pair takes; the buried hub's own
  point tests stay at `a_below`, where any one radius is exact because the
  hub's KCL row absorbs a term with one value of Φ there.

A FAN of buried members at different radii all meeting the node stays refused
by name (momwire#1147), as does a two-radius deck with several crossing nodes.

The measurement behind the rule (a differential against a control deck that
shares every card at and above the node, the radials' radius swept) is
`scratch/2192-below-member/`; the licensed NEC-5 printouts of the invented
decks it uses are `tests/fixtures/crossing_below_member_2192/`.
"""

from __future__ import annotations

import ctypes
import glob
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _accel, _below_interface
from momwire import _crossing_fill as cf
from momwire.bspline import BSplineSolver
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve
from momwire.razor import RazorSolver
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

from test_crossing_serve_524 import fan_rise_deck, hub_deck

FIX = Path(__file__).resolve().parent / "fixtures" / "crossing_below_member_2192"
_NUM = r"[-+]?\d\.\d+E[-+]\d+"

A_MAST, A_STUB, A_RADIAL = 0.001, 0.002, 0.0005
N_RAD = 4
# hub_deck: wires 0..3 the radials (far end -> hub), 4 the stub (hub -> node),
# 5 the mast (top -> node)
STUB, MAST = N_RAD, N_RAD + 1
SOLVERS = {
    "bs2": BSplineSolver,
    "sg": SinusoidalGalerkinSolver,
    "razor2p": lambda **k: RazorSolver(**k, n_qp_path=8),
}
# The crossing family's bar against NEC-5 on a RESPONSE, where the node
# convention's own offset cancels (`tests/test_crossing_junction_source_1282.py`,
# SHIFT_OHM): razor, NEC-5's formulation twin, to 0.02 ohm, the Galerkin
# bases to 0.35. Measured here 0.009 / 0.013 (razor2p), 0.12 / 0.18 (bs2) and
# 0.12 / 0.18 (SG) on responses of 7.0 and 10.2 ohm (ratio 4 / 8).
SHIFT_OHM = {"razor2p": 0.02, "bs2": 0.35, "sg": 0.35}


pytestmark = pytest.mark.filterwarnings(
    "ignore::momwire._crossing_fill.CoarseCrossingNode"
)


def _crossing(s):
    """The validated crossing junctions, by whichever name the family has."""
    if hasattr(s, "_crossing_junctions"):
        return s._crossing_junctions()
    return s._crossing_junction_indices()


def _radii(a_radial=A_RADIAL, a_stub=A_STUB, a_mast=A_MAST):
    return [a_radial] * N_RAD + [a_stub, a_mast]


def _hub(**kw):
    return hub_deck(n_radials=N_RAD, wire_radius=_radii(**kw))


def _z(out):
    return complex(out[0] if isinstance(out, tuple) else out)


def _printout_z(name):
    text = (FIX / name).read_text(errors="replace")
    i = text.index("ANTENNA INPUT PARAMETERS")
    for line in text[i:].splitlines()[1:12]:
        nums = re.findall(_NUM, line)
        if len(nums) >= 8:
            return complex(float(nums[4]), float(nums[5]))
    raise AssertionError(f"no impedance row in {name}")


def _serve_z(name, basis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = _serve.serve(parse_nec5((FIX / name).read_text()), basis=basis)
    return complex(run.sources[0].impedance)


# ----------------------------------------------------------------------
# the scope: what is served, what still refuses
# ----------------------------------------------------------------------


@pytest.mark.parametrize("basis", list(SOLVERS))
def test_a_stub_into_thinner_radials_is_served(basis):
    s = SOLVERS[basis](**_hub())
    assert _crossing(s) == (1,)
    assert np.isfinite(_z(s.compute_impedance()))


@pytest.mark.parametrize("a_radial", [A_STUB / 16, A_STUB / 4, A_STUB * 4])
def test_a_below_is_the_node_members_radius_not_the_far_wires(a_radial):
    """The far radius moves 64x and `a_below` stays the stub's."""
    for cls in (BSplineSolver, SinusoidalGalerkinSolver):
        s = cls(**_hub(a_radial=a_radial))
        assert s._two_radius_crossing() == (A_MAST, A_STUB), (cls, a_radial)


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalGalerkinSolver])
def test_the_fill_reads_a_below_from_the_node_member(cls, monkeypatch):
    """ADVERSARIAL, on the production wiring: the radius the crossing fill is
    handed is the stub's, and the far radials reach it only as their own line
    radius. A rule taking `a_below` from a far radial — the side's minimum, a
    mean, the first buried wire listed (wire 0 is a radial here) — fails."""
    seen = []
    real = cf.cross_complete_blocks_two_radius

    def spy(ctx, a_idx, b_idx, *a, **k):
        seen.append((ctx.a_below, cf.below_line_groups(ctx, b_idx)))
        return real(ctx, a_idx, b_idx, *a, **k)

    monkeypatch.setattr(cf, "cross_complete_blocks_two_radius", spy)
    s = cls(**_hub())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.compute_impedance()
    assert len(seen) == 1, seen
    a_below, groups = seen[0]
    assert a_below == A_STUB
    assert [r for r, _segs in groups] == [A_RADIAL, A_STUB]
    geom = s._build_geometry()
    off = np.asarray(
        geom["seg_offsets"]
        if "seg_offsets" in geom
        else np.append(geom["wire_first"], int(geom["n_segs"]))
    )
    stub_segs = np.arange(off[STUB], off[STUB + 1])
    np.testing.assert_array_equal(groups[1][1], stub_segs)


def test_a_fan_of_different_radii_at_the_node_is_still_refused_by_name():
    """momwire#1147: several buried members at different radii all meeting
    the node — the node's point tests would have no one radius to take."""
    deck = fan_rise_deck(n_radials=2, wire_radius=[A_STUB, A_RADIAL, A_MAST])
    for cls in SOLVERS.values():
        # razor refuses at construction, bs2 and SG when the scope is asked
        with pytest.raises(NotImplementedError, match="differ within the below wires"):
            _crossing(cls(**deck))


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_the_fan_deck_still_prints_the_refusal(basis):
    """The deck-level twin, through the NEC-5 seam: the 11-17 census's fan of
    two radials at 2 and 3 mm meeting the node (`tests/fixtures/
    nec5_refusal_sentences_1117/crossing_radius_spread.nec`)."""
    spread = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "nec5_refusal_sentences_1117"
        / "crossing_radius_spread.nec"
    )
    with pytest.raises(_serve.ServeRefusal, match="differ within the below wires"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _serve.serve(parse_nec5(spread.read_text()), basis=basis)


def test_a_fan_at_one_radius_with_far_wires_at_another_is_not_this_rule():
    """The rule names ONE below member; a fan at the node, even at one radius,
    keeps the whole-side rule (the measurement was made on one member)."""
    groups = [[(0, "end"), (1, "end"), (2, "start")]]
    media = ("below", "below", "above", "below")
    assert _below_interface.crossing_below_member((0,), groups, media) is None
    assert _below_interface.crossing_below_member((0, 1), groups * 2, media) is None
    one = [[(0, "end"), (2, "start")]]
    assert _below_interface.crossing_below_member((0,), one, media) == 0


# ----------------------------------------------------------------------
# the derivation, as identities on production
# ----------------------------------------------------------------------


@pytest.mark.parametrize("cls", [BSplineSolver, SinusoidalGalerkinSolver])
def test_the_per_radius_spelling_at_one_radius_is_the_whole_axis_one(cls, monkeypatch):
    """The far rows' sub-axes partition the below axis's nodes, so forcing the
    per-radius spelling onto a deck whose buried wires share `a_below` must
    reproduce the shipped one: measured 6e-16 (bs2) and 4e-15 (SG)."""
    deck = _hub(a_radial=A_STUB)
    z0 = _z(cls(**deck).compute_impedance())
    monkeypatch.setattr(
        cf,
        "below_line_groups",
        lambda ctx, b_idx: [(float(ctx.a_below), np.asarray(b_idx, dtype=np.int64))],
    )
    monkeypatch.setattr(
        cf,
        "below_node_radii",
        lambda ctx, ax: np.full(np.asarray(ax["segof"]).shape, float(ctx.a_below)),
    )
    z1 = _z(cls(**deck).compute_impedance())
    assert abs(z1 - z0) <= 1e-12 * abs(z0), (z0, z1)


def _knot_currents(s, coeffs):
    """{(wire, "start" | "end"): current at that end}, the sign along the
    wire's own direction."""
    pls = s.wires_polylines
    lengths = [float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) for p in pls]
    cur = s.currents_at_knots(coeffs, s_array=[np.array([0.0, L]) for L in lengths])
    return {
        (w, e): complex(np.asarray(cur[w])[i])
        for w in range(len(pls))
        for i, e in enumerate(("start", "end"))
    }


@pytest.mark.parametrize("basis", list(SOLVERS))
def test_current_is_conserved_at_the_hub_and_at_the_crossing(basis):
    """KCL on momwire's own currents. At the hub the radials run INTO it
    (their ends) and the stub OUT of it (its start); at the crossing node the
    stub runs into it (its end) and so does the mast (its end, top-down)."""
    s = SOLVERS[basis](**_hub())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _z_in, coeffs = s.compute_impedance()
    i = _knot_currents(s, coeffs)
    radials = sum(i[(w, "end")] for w in range(N_RAD))
    stub_lo, stub_hi, mast = i[(STUB, "start")], i[(STUB, "end")], i[(MAST, "end")]
    scale = abs(mast)
    assert scale > 0.0
    assert abs(radials - stub_lo) <= 1e-9 * scale, (radials, stub_lo)
    assert abs(stub_hi + mast) <= 1e-9 * scale, (stub_hi, mast)


# ----------------------------------------------------------------------
# against the licensed NEC-5 (GE -1), black box: the fixtures' printouts
# ----------------------------------------------------------------------


@pytest.mark.parametrize("basis", list(SHIFT_OHM))
@pytest.mark.parametrize("stem", ["stub_radials_r4", "stub_radials_r8"])
def test_the_radial_radius_response_tracks_nec5(stem, basis):
    """The differential that decides the class: the spread deck minus its
    control (every card at and above the node shared, the radials a hair off
    the stub's radius), each engine against itself, so the node convention's
    own offset cancels. And so the spread deck sits no farther from NEC-5
    than the control does, give or take that bound: a radius spread among
    the far buried wires costs nothing the shipped class does not already
    pay (bs2 0.54 against 0.61 ohm here, razor2p 0.17 against 0.16)."""
    z, z_ctrl = _serve_z(f"{stem}.nec", basis), _serve_z("stub_radials_ctrl.nec", basis)
    z5, z5_ctrl = _printout_z(f"{stem}.out"), _printout_z("stub_radials_ctrl.out")
    assert abs((z - z_ctrl) - (z5 - z5_ctrl)) <= SHIFT_OHM[basis], (
        z,
        z_ctrl,
        z5,
        z5_ctrl,
    )
    assert abs(z - z5) <= abs(z_ctrl - z5_ctrl) + SHIFT_OHM[basis]


# ----------------------------------------------------------------------
# the executables' twin, bit for bit
# ----------------------------------------------------------------------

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
@pytest.mark.parametrize("stem", ["stub_radials_r4", "stub_radials_ctrl"])
def test_the_cxx_crossing_serve_is_pythons_z(stem, monkeypatch):
    """bs2's C++ crossing serve against `compute_Z_operator_buried`, the whole
    buried Z to the bit (`tests/test_crossing_live_support_cxx_1941.py`'s
    harness): the per-radius below block and the per-node column radii."""
    raw = (FIX / f"{stem}.nec").read_bytes()
    entries = acc.bspline_front_geometry(raw)
    stages = acc.bspline_buried_stages(raw, _blas(), True)
    got = [(e, st) for e, st in zip(entries, stages, strict=False) if st]
    assert len(got) == 1, len(got)
    entry, st = got[0]
    assert "stopped" not in st, st.get("stopped")
    s = BSplineSolver(**entry["kwargs"])
    s._apply_loading = lambda Z, **_k: Z
    g = s._build_geometry()
    supp, polys, *_ = s._build_basis_polynomials(g)
    per_radius = []
    real = cf._below_block_per_radius

    def spy(*a, **k):
        per_radius.append(1)
        return real(*a, **k)

    monkeypatch.setattr(cf, "_below_block_per_radius", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Zp = np.ascontiguousarray(s._compute_Z_operator(g, supp, polys))
    # not vacuous: the spread deck takes the per-radius block, the control too
    # (its radials sit a hair off the stub's radius)
    assert per_radius == [1], per_radius
    n = Zp.shape[0]
    Zc = np.asarray(st["Z"], dtype=np.complex128).reshape(n, n)
    assert np.array_equal(Zp.view(np.uint64), Zc.view(np.uint64)), stem
