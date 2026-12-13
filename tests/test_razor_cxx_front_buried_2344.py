"""momwire#2344: razor2p's C++ front route takes BURIED decks -- a crossing
node, a detached deck and a wholly-below one -- through the core's buried
fill (`_razor_buried_core.h`, the executable's), the below/below table
filled in C++ (`somm_below::fill_source`).

Each case holds, on small invented decks:

* the front route RAN, read off `razor._CXX_FRONT_ROUTE` and
  `razor._CXX_FRONT_BURIED` (the core's name for the deck) before any
  agreement is believed;
* Z, the coefficients and Y equal to the Python route's to the bit (Linux;
  the derived lane tolerance where `_lane_gate.TOLERANT`);
* the cross terms taken by the same route on both sides (the crossing
  table, or the column twin under its size scope), from the two routes'
  own counters;
* what the core does not serve declined BY NAME, the Python route then
  answering; and the Python fill's grazing refusal raised by the core with
  the same type and message, the Python fill never entered.
"""

import warnings

import pytest
from _lane_gate import TOLERANT, lanes_match

from momwire import RazorSolver, razor
from momwire._accel import acc
from momwire._wire_loading import DistributedRLC

pytestmark = pytest.mark.skipif(
    not razor._HAVE_RAZOR_FRONT_CXX, reason="accelerator without razor_front_proto"
)

BASE = dict(
    wire_radius=0.002,
    wavelength=22.0,
    nec5_quadrature=True,
    exact_kernel="auto",
    ground_z=0.0,
    ground_eps=(13.0, 0.005),
    ground_model="sommerfeld",
)

# A buried-hub vertical: a riser, a short stub into the soil and two radials
# from its foot -- one crossing node.
_HUB = [
    [(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)],
    [(0.0, 0.0, 0.0), (0.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (5.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (-5.0, 0.0, -0.1)],
]
# The same riser lifted off the plane: nothing joins the media.
_DETACHED = [
    [(0.0, 0.0, 0.15), (0.0, 0.0, 5.0)],
    [(0.0, 0.0, -0.1), (5.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (-5.0, 0.0, -0.1)],
]
# The riser 30 mm off the plane: its first segment is nearer the radials
# than its own length, so the crossing axes raise its Gauss order
# (`_near_plane_factor`, momwire#2354 follow-up) on both routes.
_DETACHED_NEAR = [
    [(0.0, 0.0, 0.03), (0.0, 0.0, 5.0)],
    [(0.0, 0.0, -0.1), (5.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (-5.0, 0.0, -0.1)],
]
# The hub with radials of two lengths at a right angle: no symmetry.
_LOPSIDED = [
    [(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)],
    [(0.0, 0.0, 0.0), (0.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (5.0, 0.0, -0.1)],
    [(0.0, 0.0, -0.1), (0.0, 3.0, -0.1)],
]
_BELOW = [[(-5.0, 0.0, -0.5), (5.0, 0.0, -0.5)]]

CASES = {
    "crossing": (
        dict(
            wires=_HUB,
            n_per_edge_per_wire=[[8], [2], [8], [8]],
            feeds=[(0, 2.5, 1.0 + 0j)],
        ),
        "crossing",
    ),
    # LD 5 on every wire, as a buried deck nearly always carries.
    "crossing_ld5": (
        dict(
            wires=_HUB,
            n_per_edge_per_wire=[[8], [2], [8], [8]],
            feeds=[(0, 2.5, 1.0 + 0j)],
            wire_conductivity=[5.8e7] * 4,
        ),
        "crossing",
    ),
    "detached_ld5": (
        dict(
            wires=_DETACHED,
            n_per_edge_per_wire=[[8], [8], [8]],
            feeds=[(0, 2.4, 1.0 + 0j)],
            wire_conductivity=[5.8e7, 3.5e7, 3.5e7],
        ),
        "detached",
    ),
    "detached_near": (
        dict(
            wires=_DETACHED_NEAR,
            n_per_edge_per_wire=[[8], [8], [8]],
            feeds=[(0, 2.4, 1.0 + 0j)],
        ),
        "detached",
    ),
    "below_ld5": (
        dict(wires=_BELOW, nsegs=21, feed_arclength=5.0, wire_conductivity=[5.8e7]),
        "below_plane",
    ),
    # LD 2 / 3: a distributed series RLC on the wire.
    "below_rlc": (
        dict(
            wires=_BELOW,
            nsegs=21,
            feed_arclength=5.0,
            distributed_rlc=[DistributedRLC(kind="series", r=2.0, l=1e-7, c=0.0)],
        ),
        "below_plane",
    ),
    # `pair_reuse` on: neither buried fill reads a plan, so it is served.
    "crossing_pair_reuse": (
        dict(
            wires=_HUB,
            n_per_edge_per_wire=[[8], [2], [8], [8]],
            feeds=[(0, 2.5, 1.0 + 0j)],
            pair_reuse=True,
        ),
        "crossing",
    ),
}


@pytest.fixture
def capture(monkeypatch):
    """The Python route's Z as `_lu_solve` receives it, fresh route maps."""
    seen = {}
    orig = razor._bspline._lu_solve

    def lu(Z, rhs, **kw):
        seen["Z"] = Z.copy(order="F")
        return orig(Z, rhs, **kw)

    monkeypatch.setattr(razor._bspline, "_lu_solve", lu)
    monkeypatch.setattr(razor, "_CXX_WANT_Z", True)
    monkeypatch.setattr(razor, "_CXX_ROUTE", {})
    monkeypatch.setattr(razor, "_CXX_FRONT_ROUTE", {})
    monkeypatch.setattr(razor, "_CXX_FRONT_BURIED", {})
    monkeypatch.setattr(razor, "_CROSSING_CHEB_ROUTE", {})
    return seen


def _cheb_counts():
    c = acc.crossing_cheb_counts(True)
    return {k: c[k] for k in ("fills", "small", "declined")}


def _both(monkeypatch, seen, kw):
    kw = {**BASE, **kw}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(razor, "_RAZOR_CXX", False)
        _cheb_counts()
        ref = RazorSolver(**kw)
        py = ref.compute_port_solution()
        cheb_py = _cheb_counts()
        z_py = seen.pop("Z")
        monkeypatch.setattr(razor, "_RAZOR_CXX", True)
        solver = RazorSolver(**kw)
        cx = solver.compute_port_solution()
        cheb_cx = _cheb_counts()
    # The C++ route never reached the Python fill's LU.
    assert "Z" not in seen
    return ref, py, z_py, solver, cx, cheb_py, cheb_cx


def _same(solver, z_py, cx, py):
    if TOLERANT:
        # Windows and macOS need no bit-compatibility (see _lane_gate.py).
        assert lanes_match(solver._cxx_z, z_py)
        assert lanes_match(cx.coeffs, py.coeffs)
        assert lanes_match(cx.y, py.y)
        return
    assert solver._cxx_z.tobytes() == z_py.tobytes()
    assert cx.coeffs.tobytes() == py.coeffs.tobytes()
    assert cx.y.tobytes() == py.y.tobytes()


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_buried_front_route_is_the_python_route_to_the_bit(
    monkeypatch, capture, name
):
    kw, kind = CASES[name]
    ref, py, z_py, solver, cx, cheb_py, cheb_cx = _both(monkeypatch, capture, kw)
    assert razor._CXX_FRONT_ROUTE == {"front": 1}
    assert razor._CXX_FRONT_BURIED == {kind: 1}
    assert razor._CXX_ROUTE == {"cxx-front": 1}
    _same(solver, z_py, cx, py)
    # The cross terms by the same route: under the table's size scope here,
    # so the column twin on both sides; a wholly-below deck has none.
    if kind == "below_plane":
        assert razor._CROSSING_CHEB_ROUTE == {}
        assert cheb_py == cheb_cx == {"fills": 0, "small": 0, "declined": 0}
    else:
        assert razor._CROSSING_CHEB_ROUTE == {"small": 1}
        assert cheb_py == cheb_cx == {"fills": 0, "small": 1, "declined": 0}
    # The fill report: the C++ route, its own clocks, and the reuse entry
    # the Python route writes.
    rep, want = solver.fill_report(), ref.fill_report()
    assert rep["route"] == "cxx" and want["route"] == "dense"
    assert rep["fills"] == want["fills"] == 1
    assert rep["times"]["fill_s"] > 0.0 and rep["times"]["factor_s"] > 0.0
    assert rep["reuse"] == want["reuse"]
    assert solver.pair_reuse_declined == ref.pair_reuse_declined


def test_the_table_route_is_taken_on_both_sides(monkeypatch, capture):
    """With the table's size scope lowered (a test hook both routes read,
    since the Python route's table is the same C++ call), a small crossing
    deck takes the crossing table on both routes, to the bit."""
    old = acc.crossing_cheb_set_min_node_pairs(1)
    try:
        ref, py, z_py, solver, cx, cheb_py, cheb_cx = _both(
            monkeypatch, capture, CASES["crossing_ld5"][0]
        )
    finally:
        acc.crossing_cheb_set_min_node_pairs(old)
    assert razor._CXX_FRONT_BURIED == {"crossing": 1}
    assert razor._CROSSING_CHEB_ROUTE == {"table": 1}
    assert cheb_py == cheb_cx == {"fills": 1, "small": 0, "declined": 0}
    _same(solver, z_py, cx, py)


@pytest.mark.parametrize("table", [False, True], ids=["small", "table"])
def test_the_near_plane_raise_is_taken_on_both_sides(monkeypatch, capture, table):
    """momwire#2354 follow-up: on a detached deck whose riser starts nearer
    the radials than a segment, the Python crossing fill raises that
    segment's Gauss order (`RazorSolver._near_plane_factor`) and the core
    computes the same factors from its own front; both routes' Z is one Z
    to the bit, under the table's size scope and on the table."""
    kw = {**BASE, **CASES["detached_near"][0]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = RazorSolver(**kw)
        factor = probe._near_plane_factor(probe._build_geometry())
    assert factor is not None and int(factor.max()) >= 2, factor
    old = acc.crossing_cheb_set_min_node_pairs(1) if table else None
    try:
        ref, py, z_py, solver, cx, cheb_py, cheb_cx = _both(
            monkeypatch, capture, CASES["detached_near"][0]
        )
    finally:
        if table:
            acc.crossing_cheb_set_min_node_pairs(old)
    assert razor._CXX_FRONT_BURIED == {"detached": 1}
    assert razor._CROSSING_CHEB_ROUTE == {"table" if table else "small": 1}
    _same(solver, z_py, cx, py)
    if table:
        return  # the table is the core's on both routes: one set of factors
    # Under the size scope the Python route fills its own cross terms, so
    # its Z equal to the core's says the core raised: without the raise the
    # Python route's Z differs.
    monkeypatch.setattr(RazorSolver, "_near_plane_factor", lambda self, geom: None)
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        RazorSolver(**kw).compute_port_solution()
    assert capture.pop("Z").tobytes() != z_py.tobytes()


DECLINES = [
    (dict(lumped_loads=[(0, 2.5, 50 + 0j)]), "loading-lumped"),
    (dict(insulation_radius=[0.004] * 4, insulation_eps_r=[2.3] * 4), "loading-jacket"),
    # Asked by the environment on a deck neither symmetry fits, so the dense
    # fill runs (the keyword refuses such a deck; on one that fits, the
    # sector routes run before the front route is asked).
    (dict(wires=_LOPSIDED, env="MOMWIRE_X_ROTATIONAL_SYMMETRY"), "rotational-symmetry"),
    (
        dict(wires=_LOPSIDED, env="MOMWIRE_X_PARTIAL_ROTATIONAL_SYMMETRY"),
        "rotational-symmetry",
    ),
    (dict(crossing_anchors=True), "crossing-anchors"),
    (dict(mixed_lu=True), "mixed-lu"),
    # A lever the solver resolved off that the core's fill would read on.
    (dict(crossing_cheb=False), "levers"),
    (dict(nec5_quadrature=False), "path-rule"),
]


@pytest.mark.parametrize(
    "extra, reason", DECLINES, ids=[r + str(i) for i, (_, r) in enumerate(DECLINES)]
)
def test_what_the_core_does_not_serve_is_declined_by_name(
    monkeypatch, capture, extra, reason
):
    kw = {**CASES["crossing"][0], **extra}
    env = kw.pop("env", None)
    if env is not None:
        monkeypatch.setenv(env, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(razor, "_RAZOR_CXX", True)
        try:
            RazorSolver(**{**BASE, **kw}).compute_port_solution()
        except (NotImplementedError, ValueError) as e:  # pragma: no cover
            pytest.fail(f"the Python route refused the case itself: {e}")
    assert razor._CXX_FRONT_ROUTE == {reason: 1}
    assert razor._CXX_FRONT_BURIED == {}
    assert "cxx-front" not in razor._CXX_ROUTE


def test_the_grazing_refusal_is_the_python_refusal_word_for_word(monkeypatch, capture):
    kw = {**BASE, "wires": [[(-5.0, 0.0, -0.0005), (5.0, 0.0, -0.0005)]], "nsegs": 41}
    kw["feed_arclength"] = 5.0
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    with pytest.raises(ValueError) as want:
        RazorSolver(**kw).compute_port_solution()
    assert "below/below pair elevation" in str(want.value)

    def never(*a, **k):  # pragma: no cover - the C++ route must raise first
        raise AssertionError("the Python fill ran")

    monkeypatch.setattr(razor, "_RAZOR_CXX", True)
    monkeypatch.setattr(RazorSolver, "_assemble_Z_from_prepared", never)
    with pytest.raises(ValueError) as got:
        RazorSolver(**kw).compute_port_solution()
    assert type(got.value) is type(want.value)
    assert str(got.value) == str(want.value)


# "auto"'s skipped wires reach the core (`_cxx_kwargs`): a short-segment
# stub on a skipped wire leaves the exact kernel off on both routes. Before,
# the core never saw the skip list and engaged it (Zin moved 3e-4 ohm above
# ground; a buried deck's whole above block moved).
_STUB = [(1.0, 0.0, 6.0), (1.0, 0.0, 6.02)]


@pytest.mark.parametrize("buried", [False, True], ids=["above", "buried"])
def test_the_auto_skip_list_reaches_the_core(monkeypatch, capture, buried):
    if buried:
        kw = {
            **CASES["crossing"][0],
            "wires": [*_HUB, _STUB],
            "n_per_edge_per_wire": [[8], [2], [8], [8], [5]],
            "exact_kernel_auto_skip": (4,),
        }
    else:
        kw = {
            "wires": [[(0.0, -5.0, 6.0), (0.0, 5.0, 6.0)], _STUB],
            "n_per_edge_per_wire": [[21], [5]],
            "feeds": [(0, 5.0, 1.0 + 0j)],
            "exact_kernel_auto_skip": (1,),
            "ground_z": None,
            "ground_eps": None,
            "ground_model": "refl-coef",
        }
    ref, py, z_py, solver, cx, _, _ = _both(monkeypatch, capture, kw)
    assert ref.exact_kernel is False
    assert razor._CXX_FRONT_ROUTE == {"front": 1}
    assert razor._CXX_FRONT_BURIED == ({"crossing": 1} if buried else {})
    _same(solver, z_py, cx, py)
