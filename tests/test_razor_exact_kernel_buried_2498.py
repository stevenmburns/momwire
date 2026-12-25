"""momwire#2498: razor2p's exact ring kernel on buried wires.

On a wholly buried thick-wire deck razor2p's input impedance collapsed toward
0 once its segments were shorter than about a radius, where the licensed
NEC-5 binary (run as a black box) and bs2 held. "auto", which the NEC-5
drop-in binds, resolved False there: razor2p corrected the above-ground pairs
only (momwire#1619 stage 1), so a deck with nothing above ground filled with
the reduced kernel alone, which has no limit below h ~ a (the #1330 shape).

The fix is bs2's #2418 route carried to razor2p's point moments:

* each medium's own fill is corrected: the above medium's at its real k, the
  buried coaxial pairs at Re(k_m) under the lower medium's permittivity
  (`_exact_kernel_seam.below_kernel_wavenumber` derives the bound,
  O(Im(k_m)|k_m|a^2) relative to the correction); a pair spanning the
  interface keeps the fill's kernel;
* "auto" asks every segment, and on a buried deck also engages on a buried
  port's knot gap (`RazorSolver._exact_kernel_gap_estimates`) whose estimate
  exceeds `EXACT_KERNEL_AUTO_BURIED_GAP_ERROR` (1e-3; the above-ground 5e-6
  is not the buried test): the reduced kernel's gap excess there is ~|eps~|
  times its free-space size, and held the h/a 5.05 decks 1.25-1.62 % off
  NEC-5 (their estimates are ~1);
* the C++ front route and the executable carry the same correction
  (`_razor_buried_core.cpp`), to the bit;
* where the kernel still does not reach a short mesh's pairs (a fill route
  that drops it under "auto", the pair spanning the interface at a crossing
  node) `ExactKernelNotApplied` says so by name.

The decks are invented (tests/data/razor_exact_kernel_buried_2498/): a 0.5 m
dipole 0.5 m deep in soil eps_r 10 at 300 MHz, sigma 1e-3, 1e-2 and 1e-1 S/m,
radius 3 and 10 mm, 33 to 891 segments (h/a 5.05 down to 0.056). Their NEC-5
impedances are in the refs file beside them.
"""

from __future__ import annotations

import builtins
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from _lane_gate import TOLERANT, lanes_match

from momwire import RazorSolver, _ground_refl, _sommerfeld_below, _wire_spec, razor
from momwire import _exact_kernel as EK
from momwire import _exact_kernel_seam as SEAM
from momwire._accel import acc
from momwire.dropin.nec5 import _shell

DATA = Path(__file__).resolve().parent / "data" / "razor_exact_kernel_buried_2498"
# The twin bar at each mesh: half a percent of |Z| (the issue's target). The
# measured worst is 0.35 % (L_s0.1_a0.01_n33): razor2p's free-space floor on
# this dipole at a = 10 mm is 0.16 %, and at sigma 0.1 the Re(k_m)
# evaluation adds up to 0.25 %.
TWIN = 5e-3
C0 = 299792458.0


def _refs():
    out = {}
    for line in (DATA / "nec5_ref.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, re_, im_ = line.split()
        out[name] = complex(float(re_), float(im_))
    return out


REFS = _refs()


def _zin(printout):
    lines = printout.splitlines()
    i = next(j for j, s in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in s)
    for s in lines[i + 1 :]:
        p = s.split()
        if len(p) >= 11 and p[0].isdigit():
            return complex(float(p[-5]), float(p[-4]))
    raise AssertionError("no input impedance row")


def _render(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _shell.render((DATA / name).read_text(), basis="razor2p")


def _h_over_a(name):
    n = int(name.split("_n")[1].split(".")[0])
    a = float(name.split("_a")[1].split("_")[0])
    return 0.5 / n / a


# -- the twin, at every mesh -------------------------------------------------------


@pytest.mark.parametrize("name", sorted(REFS))
def test_razor2p_twins_nec5_on_every_buried_deck(name):
    """Through the drop-in (exact_kernel="auto"), within TWIN of the NEC-5
    binary at every mesh, h/a 5.05 down to 0.056. Before the fix the h/a < 1
    decks read 78-100 % off (S_a0.01_n891: 4.7e9 ohm)."""
    z = _zin(_render(name))
    ref = REFS[name]
    assert abs(z - ref) <= TWIN * abs(ref), (name, _h_over_a(name), z, ref)


ADVERSARY = "S_a0.01_n99.nec"  # h/a 0.505; NEC-5 31.502 - 29.156j


def test_the_correction_is_what_holds_the_twin(monkeypatch):
    """The adversary: at h/a 0.505 the drop-in's answer is within TWIN of
    NEC-5 on the Python route and on the C++ front route (the executable's
    core, proven to have run), and with the buried correction withdrawn the
    same deck collapses (|Z| ~ 4 ohm against NEC-5's 43)."""
    ref = REFS[ADVERSARY]
    assert _h_over_a(ADVERSARY) < 1.0
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    z_py = _zin(_render(ADVERSARY))
    assert abs(z_py - ref) <= TWIN * abs(ref), z_py
    monkeypatch.setattr(razor, "_RAZOR_CXX", True)
    monkeypatch.setattr(razor, "_CXX_FRONT_ROUTE", {})
    monkeypatch.setattr(razor, "_CXX_FRONT_BURIED", {})
    z_cx = _zin(_render(ADVERSARY))
    assert razor._CXX_FRONT_ROUTE == {"front": 1}
    assert razor._CXX_FRONT_BURIED == {"below_plane": 1}
    assert abs(z_cx - ref) <= TWIN * abs(ref), z_cx
    monkeypatch.setattr(RazorSolver, "_serves_exact_kernel_below_buried", False)
    monkeypatch.setattr(razor, "_CXX_FRONT_ROUTE", {})
    z_off = _zin(_render(ADVERSARY))
    assert razor._CXX_FRONT_ROUTE == {"exact-kernel-above-only": 1}
    assert abs(z_off - ref) > 0.5 * abs(ref), z_off


# -- the solver ----------------------------------------------------------------------


def _dipole(n=99, a=0.01, sigma=1e-3, exact="auto", **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RazorSolver(
            wires=[np.array([(-0.25, 0.0, -0.5), (0.25, 0.0, -0.5)])],
            n_per_edge_per_wire=[[n]],
            wire_radius=a,
            wavelength=C0 / 300e6,
            ground_z=0.0,
            ground_eps=(10.0, sigma),
            ground_model="sommerfeld",
            nec5_quadrature=True,
            extended_kernel=True,
            exact_kernel=exact,
            feeds=[(0, None, 1.0 + 0j)],
            **kw,
        )


def _z(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return complex(np.ravel(s.compute_impedance()[0])[0])


def test_a_wholly_buried_deck_is_served():
    s = _dipole(exact=True)
    assert s._exact_kernel_route_refusal(None, False) is None
    assert s._exact_kernel_resolved() == (True, True)
    assert s.exact_kernel_wires() == (True,)
    h, _a, _w = s._exact_kernel_h_and_a()
    assert h.size == 99


def test_auto_engages_on_a_buried_knot_gap_past_three_radii():
    """h/a 5.05: the 3-radii rule is silent, the buried feed's gap estimate
    engages; the same dipole in free space keeps the 3-radii rule (off)."""
    s = _dipole(n=33, a=0.003)
    assert s.exact_kernel is True
    assert s.exact_kernel_gap_estimate_above == 0.0
    assert (
        s.exact_kernel_gap_estimate_below
        > 1e2 * SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        free = RazorSolver(
            wires=[np.array([(-0.25, 0.0, 0.0), (0.25, 0.0, 0.0)])],
            n_per_edge_per_wire=[[33]],
            wire_radius=0.003,
            wavelength=C0 / 300e6,
            nec5_quadrature=True,
            extended_kernel=True,
            exact_kernel="auto",
            feeds=[(0, None, 1.0 + 0j)],
        )
    assert free.exact_kernel is False
    assert free._exact_kernel_gap_estimates() == (0.0, 0.0)


def test_the_gap_estimate_reads_the_feed_knot_at_k_m():
    s = _dipole(n=33, a=0.003)
    geom = s._build_geometry()
    eps_t = _ground_refl.eps_tilde(s.ground_eps, s.omega, s.eps)
    k_m = abs(_sommerfeld_below.k_medium(eps_t, s.k))
    want = SEAM.gap_error_estimate(k_m, 0.003, float(geom["seg_h"][16]))
    assert s._exact_kernel_gap_estimate() == want
    skipped = _dipole(n=33, a=0.003, exact_kernel_auto_skip=(0,))
    assert skipped.exact_kernel is False


def _float_abs(x):
    return abs(complex(x)) if np.iscomplexobj(x) else builtins.float(x)


@pytest.mark.parametrize("sigma", [1e-3, 0.1])
def test_re_k_is_within_its_bound_of_the_complex_k_correction(monkeypatch, sigma):
    """The correction at Re(k_m) against the same correction at k_m itself
    (the numpy kernel run at a complex k): within Im(k_m)|k_m|a^2 of |Z|.
    Measured 0.35 (sigma 1e-3) and 0.20 (sigma 0.1) of the bound here, and
    0.13-0.54 of it over the issue's decks and sigma up to 1 S/m."""
    s = _dipole(sigma=sigma, exact=True)
    z_re = _z(s)
    eps_t = _ground_refl.eps_tilde(s.ground_eps, s.omega, s.eps)
    k_m = _sommerfeld_below.k_medium(eps_t, s.k)
    monkeypatch.setattr(razor, "_HAVE_RAZOR_FRONT_CXX", False)
    monkeypatch.setattr(SEAM, "below_kernel_wavenumber", lambda k: complex(k))
    monkeypatch.setattr(EK, "_USE_ACCEL", False)
    monkeypatch.setattr(EK, "float", _float_abs, raising=False)
    z_c = _z(_dipole(sigma=sigma, exact=True))
    bound = abs(k_m.imag) * abs(k_m) * 0.01**2
    assert abs(z_re - z_c) <= bound * abs(z_c), (z_re, z_c, bound)
    assert abs(z_re - z_c) > 0.05 * bound * abs(z_c)  # not vacuous


def _reduced(z, a, k):
    R = np.sqrt(np.asarray(z) ** 2 + a * a)
    return np.exp(-1j * k * R) / (4 * np.pi * R)


def test_swapped_kernel_reproduces_the_buried_fill(monkeypatch):
    """Hand the correction the reduced kernel as its 'exact' one: Z must not
    move beyond quadrature. The base the buried pass removes is the reduced
    kernel the below block was filled with, at the same Re(k_m)."""
    base = _z(_dipole(n=33, exact=False))
    monkeypatch.setattr(EK, "_USE_ACCEL", False)
    monkeypatch.setattr(EK, "ring_kernel", _reduced)
    monkeypatch.setattr(
        EK,
        "ring_kernel_split",
        lambda z, a, k: (np.zeros(np.shape(z), complex), _reduced(z, a, k)),
    )
    calls = []
    orig = RazorSolver._add_exact_kernel_correction

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("medium"))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(RazorSolver, "_add_exact_kernel_correction", spy)
    swapped = _z(_dipole(n=33, exact=True))
    assert calls == ["below"]
    assert abs(swapped - base) <= 1e-8 * abs(base), (swapped, base)


def test_swept_matches_single_solves():
    s = _dipole(n=33, a=0.003, exact=True)
    ks = np.array([0.95, 1.0]) * s.k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        swept = np.ravel(np.asarray(s.compute_impedance_swept(ks)))
    single = []
    for k in ks:
        si = _dipole(n=33, a=0.003, exact=True)
        si.k = float(k)
        single.append(_z(si))
    assert np.allclose(swept, single, rtol=1e-12, atol=0)


# -- the C++ front route: the same correction, to the bit -----------------------------


_CROSS = [
    [(0.0, 0.0, 0.3), (0.0, 0.0, 0.0)],
    [(0.0, 0.0, 0.0), (0.0, 0.0, -0.3)],
]
_TWO = [
    [(-0.25, 0.0, 0.3), (0.25, 0.0, 0.3)],
    [(-0.25, 0.0, -0.3), (0.25, 0.0, -0.3)],
]
_GROUND = dict(
    wire_radius=0.003,
    wavelength=1.0,
    nec5_quadrature=True,
    extended_kernel=True,
    exact_kernel="auto",
    ground_z=0.0,
    ground_eps=(10.0, 0.01),
    ground_model="sommerfeld",
)
FRONT = {
    # every pair buried, engaged by h/a 0.51
    "below_short": (
        dict(wires=[[(-0.25, 0.0, -0.5), (0.25, 0.0, -0.5)]], nsegs=99, a=0.01),
        "below_plane",
    ),
    # every pair buried, engaged by the gap estimate alone (h/a 5.05)
    "below_gap": (
        dict(wires=[[(-0.25, 0.0, -0.5), (0.25, 0.0, -0.5)]], nsegs=33),
        "below_plane",
    ),
    # a crossing node, the buried half short (h/a 2.2)
    "crossing": (
        dict(wires=_CROSS, n_per_edge_per_wire=[[9], [45]], feeds=[(0, 0.15, 1 + 0j)]),
        "crossing",
    ),
    # a detached deck fed on its buried dipole (h/a 1.68 there)
    "detached": (
        dict(wires=_TWO, n_per_edge_per_wire=[[11], [99]], feeds=[(1, 0.25, 1 + 0j)]),
        "detached",
    ),
}


@pytest.fixture
def capture(monkeypatch):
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
    return seen


def _kw(case):
    kw = {**_GROUND, **dict(case)}
    if "a" in kw:
        kw["wire_radius"] = kw.pop("a")
    if "nsegs" in kw:
        kw["n_per_edge_per_wire"] = [[kw.pop("nsegs")]]
        kw["feeds"] = [(0, None, 1 + 0j)]
    return kw


@pytest.mark.skipif(
    not razor._HAVE_RAZOR_FRONT_CXX, reason="accelerator without razor_front_proto"
)
@pytest.mark.parametrize("name", sorted(FRONT))
def test_the_front_route_is_the_python_route_to_the_bit(monkeypatch, capture, name):
    case, kind = FRONT[name]
    kw = _kw(case)
    calls = []
    orig = RazorSolver._add_exact_kernel_correction

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("medium"))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(RazorSolver, "_add_exact_kernel_correction", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(razor, "_RAZOR_CXX", False)
        ref = RazorSolver(**kw)
        py = ref.compute_port_solution()
        z_py = capture.pop("Z")
        monkeypatch.setattr(razor, "_RAZOR_CXX", True)
        solver = RazorSolver(**kw)
        cx = solver.compute_port_solution()
    assert ref.exact_kernel is True and solver.exact_kernel is True
    assert "below" in calls  # the Python route corrected the buried pairs
    assert "Z" not in capture
    assert razor._CXX_FRONT_ROUTE == {"front": 1}
    assert razor._CXX_FRONT_BURIED == {kind: 1}
    if TOLERANT:
        assert lanes_match(solver._cxx_z, z_py)
        assert lanes_match(cx.coeffs, py.coeffs)
        return
    assert solver._cxx_z.tobytes() == z_py.tobytes()
    assert cx.coeffs.tobytes() == py.coeffs.tobytes()
    assert cx.y.tobytes() == py.y.tobytes()


@pytest.mark.skipif(acc is None, reason="no accelerator")
def test_the_cxx_gap_estimate_is_pythons():
    c = acc.razor_front_constants()
    assert c["gap_estimate_z_over_eta"] == SEAM.GAP_ESTIMATE_Z_OVER_ETA
    assert (
        c["exact_kernel_auto_buried_gap_error"]
        == SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    )
    assert "exact_kernel_auto_gap_error" not in c  # razor's estimate is buried-only
    assert c["gap_excess_reduced"] == [tuple(r) for r in SEAM.GAP_EXCESS_REDUCED]
    for x in np.geomspace(0.05, 5e4, 97):
        for k_abs in (0.07, 19.88, 37.4):
            got = acc.razor_gap_error_estimate(k_abs, 0.003, 0.003 * x)
            want = SEAM.gap_error_estimate(k_abs, 0.003, 0.003 * x)
            assert math.isclose(got, want, rel_tol=4e-16), (x, k_abs)


# -- the buried threshold, on both fronts ------------------------------------------


def _thin(f_hz, exact="auto"):
    """An 11-segment buried dipole, a = 0.1 mm (h/a 455), in LOSSLESS soil
    eps_r 10, so |k_m| = sqrt(10) k and the gap estimate is linear in f."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RazorSolver(
            wires=[np.array([(-0.25, 0.0, -0.5), (0.25, 0.0, -0.5)])],
            n_per_edge_per_wire=[[11]],
            wire_radius=1e-4,
            wavelength=C0 / f_hz,
            ground_z=0.0,
            ground_eps=(10.0, 0.0),
            ground_model="sommerfeld",
            nec5_quadrature=True,
            extended_kernel=True,
            exact_kernel=exact,
            feeds=[(0, None, 1.0 + 0j)],
        )


def _f_at_estimate(target):
    ref = _thin(300e6)
    return 300e6 * target / ref.exact_kernel_gap_estimate_below


@pytest.mark.parametrize("side, want", [(1 - 1e-6, False), (1 + 1e-6, True)])
def test_auto_switches_at_the_buried_threshold_on_the_python_route(side, want):
    """momwire#2498: the buried knot gap's estimate at 1e-3 times 1 -+ 1e-6
    resolves off under, on over; a buried estimate between 5e-6 and 1e-3 is
    off."""
    t = SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR
    s = _thin(_f_at_estimate(t * side))
    assert s.exact_kernel_gap_estimate_below == pytest.approx(t * side, rel=1e-9)
    assert s.exact_kernel_gap_estimate_above == 0.0
    assert s.exact_kernel is want
    mid = _thin(_f_at_estimate(100 * SEAM.EXACT_KERNEL_AUTO_GAP_ERROR))
    assert mid.exact_kernel is False


@pytest.mark.skipif(
    not razor._HAVE_RAZOR_FRONT_CXX, reason="accelerator without razor_front_proto"
)
@pytest.mark.parametrize("side, want", [(1 - 1e-6, False), (1 + 1e-6, True)])
def test_auto_switches_at_the_buried_threshold_on_the_cxx_front(
    monkeypatch, capture, side, want
):
    """The C++ front decides "auto" itself (`Front::exact_gap_estimate`):
    on each side its Z is Python's Z under the explicit value Python's
    "auto" resolved to, to the bit, and not the other one's."""
    f = _f_at_estimate(SEAM.EXACT_KERNEL_AUTO_BURIED_GAP_ERROR * side)
    monkeypatch.setattr(razor, "_RAZOR_CXX", False)
    z = {}
    for ek in (True, False):
        _thin(f, exact=ek).compute_port_solution()
        z[ek] = capture.pop("Z")
    monkeypatch.setattr(razor, "_RAZOR_CXX", True)
    s = _thin(f)
    s.compute_port_solution()
    assert razor._CXX_FRONT_ROUTE == {"front": 1}
    assert razor._CXX_FRONT_BURIED == {"below_plane": 1}
    assert s.exact_kernel is want
    assert not lanes_match(z[True], z[False])
    if TOLERANT:
        assert lanes_match(s._cxx_z, z[want])
        return
    assert s._cxx_z.tobytes() == z[want].tobytes()


# -- where the kernel still does not reach: said by name -----------------------------


def _crossing(n_above, n_below, exact="auto"):
    kw = {**_GROUND, "exact_kernel": exact}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = RazorSolver(
            wires=_CROSS,
            n_per_edge_per_wire=[[n_above], [n_below]],
            feeds=[(0, 0.15, 1 + 0j)],
            **kw,
        )
    return s, [x for x in w if issubclass(x.category, _wire_spec.ExactKernelNotApplied)]


def test_a_short_pair_spanning_the_interface_is_named():
    """At a crossing node the collinear pair across the plane keeps the
    fill's kernel: under two radii that is said once, by name, and it is a
    `ShortSegments` (so a filter on that keeps catching it)."""
    s, named = _crossing(150, 150)  # h/a 0.67 on both sides
    assert s.exact_kernel is True
    assert len(named) == 1
    assert "spanning the ground interface" in str(named[0].message)
    assert issubclass(_wire_spec.ExactKernelNotApplied, _wire_spec.ShortSegments)
    assert _crossing(38, 38)[1] == []  # h/a 2.6
    assert _crossing(150, 150, exact=False)[1] == []  # no exact kernel to miss


def test_a_route_that_drops_auto_on_a_short_mesh_says_so():
    """With "auto" engaged at construction (so `ShortSegments` stayed
    silent), a restricted-row fill drops it: `ExactKernelNotApplied` names
    the route, once, and the kernel is off from there."""
    s = _dipole(n=99)
    assert s.exact_kernel is True
    geom = s._build_geometry()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._compute_Z_operator(geom, rows=np.arange(99))
        s._compute_Z_operator(geom, rows=np.arange(99))
    named = [x for x in w if issubclass(x.category, _wire_spec.ExactKernelNotApplied)]
    assert len(named) == 1
    assert "dense fill only" in str(named[0].message)
    assert s.exact_kernel is False
    # A mesh past the floor drops it silently, as before.
    coarse = _dipole(n=33, a=0.003)
    assert coarse.exact_kernel is True
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        coarse._compute_Z_operator(coarse._build_geometry(), rows=np.arange(33))
    assert not [
        x for x in w if issubclass(x.category, _wire_spec.ExactKernelNotApplied)
    ]
