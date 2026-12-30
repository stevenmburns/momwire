"""momwire#2497: `bend_exact_kernel` on bs2, the exact ring kernel on the near
non-coaxial pairs through bs2's Galerkin moments
(`momwire._bend_exact_kernel_bs2`).

Held here:

- the invented decks of tests/data/bs2_bend_exact_kernel_2497 against
  licensed NEC-5 (a black box), in D = (Y - Y_nec5)/(w eps0 a) less the
  node gap's own constant, 4.77 (momwire#2496: a feed convention, not the
  bend): the loop fed at an interior node lands within 0.1 at every mesh the
  coaxial correction runs on, the loop ladder converges (Aitken on the
  three coarser meshes, the gap's log taken out, predicts the finest), the
  12-gon fed mid-side is no worse than off;
- one deck's answer pinned with the feature on, away from the off answer;
- the base: the fill's own moments on a touching pair, to the close-pair
  rule's 1e-10;
- continuity in the bend angle at one joint, a feed on it (the off route
  jumps where the legs stop being one coaxial line; the feature removes the
  jump), and smoothness through the region's blend;
- a sharp joint: the 90-degree V decks no worse than off at any mesh, a
  fold (120 degrees) settling with the off route, the joint ramp smooth in
  the angle, and a 12-gon fed beside a corner on one wire within 0.06;
- the tapered helix of momwire#2494's fixture, a 1 cm wire, within 0.1 on
  where off is 1.6 to 2 away;
- the switch: on by default (since 2026-12-27), off by the keyword False or
  the variable at "0", line 2, and the step aside where the coaxial
  correction does not run.
"""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _bend_exact_kernel as BK
from momwire import _bend_exact_kernel_bs2 as BB
from momwire._bend_exact_kernel import BendExactKernelDeclined
from momwire._bspline_close_pairs import _gl01, _graded_pair
from momwire.dropin.nec5._shell import close_deck, render
from momwire.hmatrix import HMatrixSolver

pytestmark = pytest.mark.reach(9)

DATA = Path(__file__).resolve().parent / "data" / "bs2_bend_exact_kernel_2497"
ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
EPS0 = 8.854187817e-12
OMEGA = 2 * math.pi * 300e6
# bs2's node-gap shunt susceptance against NEC-5's feed, mesh-independent
# (momwire#2496), in w eps0 a.
GAP = 4.77


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _refs():
    out = {}
    for line in (DATA / "nec5_ref.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, re_, im_ = line.split()
        out[name] = complex(float(re_), float(im_))
    return out


REFS = _refs()


def _input_z(printout):
    lines = printout.splitlines()
    for i, line in enumerate(lines):
        if "ANTENNA INPUT PARAMETERS" in line:
            for row in lines[i + 1 : i + 8]:
                nums = _NUM.findall(row)
                if len(nums) >= 6:
                    return complex(float(nums[4]), float(nums[5]))
    raise AssertionError("no ANTENNA INPUT PARAMETERS row in the printout")


def _render(name, on, monkeypatch):
    """bs2's printout for a fixture deck through the NEC-5 drop-in, its input
    Z, and the pairs the correction took. Off is the variable at "0": the
    feature is on by default."""
    monkeypatch.setenv(ENV, "1" if on else "0")
    BB.clear_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = render(close_deck((DATA / name).read_text()), basis="bs2")
    return _input_z(out), BB.STATS["pairs"], out


def _radius(name):
    return float(re.search(r"_a([0-9.]+)_", name).group(1))


def _junction_bend(theta, on, n=144, a=0.01):
    """Two 0.25 m wires joined at a bend of theta, the node gap at the joint
    (the NEC-5 seam's spelling of a feed beside a joint); Y in w eps0 a."""
    leg = 0.25
    o = np.zeros(3)
    p = np.array([0.0, 0.0, -leg])
    q = np.array([leg * math.sin(theta), 0.0, leg * math.cos(theta)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=[np.array([p, o]), np.array([o, q])],
            n_per_edge_per_wire=[[n // 2], [n // 2]],
            wavelength=1.0,
            wire_radius=a,
            extended_kernel=True,
            exact_kernel=True,
            junctions=[[(0, "end"), (1, "start")]],
            node_gaps=[(0, "end", 1 + 0j)],
            feeds=[],
            bend_exact_kernel=on,
        )
        z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
    return 1 / z / (2 * math.pi * 299792458.0 * EPS0 * a)


def _D(name, z):
    """(Y - Y_nec5)/(w eps0 a) less the node gap's constant."""
    s = OMEGA * EPS0 * _radius(name)
    return (1 / z - 1 / REFS[name]) / s - 1j * GAP


# ------------------------------------------------------------ the decks
@pytest.mark.parametrize(
    "name",
    [
        "Bh_a0.01_n108.nec",
        "Bh_a0.01_n324.nec",
        "Bh_a0.01_n972.nec",
        "Bh_a0.003_n324.nec",
        "Bh_a0.003_n972.nec",
    ],
)
def test_the_loop_lands_on_nec5(name, monkeypatch):
    """Fed at an interior node, on every mesh the coaxial correction runs on
    (h/a < 3): off is 1.15 to 2.2 off, on within 0.1."""
    z_off, _n, _o = _render(name, False, monkeypatch)
    z_on, pairs, _o = _render(name, True, monkeypatch)
    assert pairs > 0
    assert abs(_D(name, z_on)) < 0.1, _D(name, z_on)
    assert abs(_D(name, z_off)) > 1.1, _D(name, z_off)


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("radius", ["0.01", "0.003"])
def test_the_closure_fed_loop_reads_the_interior_fed_one(radius, on, monkeypatch):
    """Fed on segment 1 (node 1, one segment from the GA wire's closure), the
    loop prints the interior-fed loop's Zin, as NEC-5 does. Before the seam
    joined a closed wire through its closure (`_serve._closure_runs`), the
    closure was a C0 junction beside the gap and read a constant 0.34 omega
    eps0 a above it with the feature on (h/a 3 to 0.1)."""
    name = f"B_a{radius}_n108.nec"
    z, _p, _o = _render(name, on, monkeypatch)
    zh, _p, _o = _render(name.replace("B_", "Bh_"), on, monkeypatch)
    assert z == zh


def _ladder_prediction_error(prefix, radius, on, monkeypatch):
    s = OMEGA * EPS0 * float(radius)
    ns = (36, 108, 324, 972)
    hs = [2 * math.pi * 0.16 / n for n in ns]
    ys = [1 / _render(f"{prefix}_a{radius}_n{n}.nec", on, monkeypatch)[0] for n in ns]
    yt = [y + 4j * s * math.log(h) for y, h in zip(ys, hs)]
    r = (yt[2] - yt[1]) / (yt[1] - yt[0])
    pred = yt[2] + (yt[2] - yt[1]) * r - 4j * s * math.log(hs[3])
    return abs(1 / pred - 1 / ys[3]) * abs(ys[3])


# B stays on every PR (bend_exact_kernel is on by default, and this is its
# convergence ladder); Bh, 6.3 s median at 0.111.0, runs in the slow lane.
@pytest.mark.parametrize("prefix", ["B", pytest.param("Bh", marks=pytest.mark.slow)])
def test_the_loop_ladder_converges(prefix, monkeypatch):
    """a = 1 cm, h/a 2.8 to 0.10 (every mesh corrected): with the gap's
    log taken out, Aitken from N 36/108/324 predicts N 972's Zin within
    1e-4 (measured 4e-5); off it misses by 13 to 17 %."""
    assert _ladder_prediction_error(prefix, "0.01", True, monkeypatch) < 1e-4
    assert _ladder_prediction_error(prefix, "0.01", False, monkeypatch) > 0.1


@pytest.mark.parametrize("k", [3, 9, 27, 81])
@pytest.mark.parametrize("radius", ["0.003", "0.01"])
def test_the_12gon_fed_mid_side_is_no_worse(k, radius, monkeypatch):
    name = f"P_mid_a{radius}_k{k}.nec"
    d_off = _D(name, _render(name, False, monkeypatch)[0])
    d_on = _D(name, _render(name, True, monkeypatch)[0])
    assert abs(d_on) <= abs(d_off) + 0.02, (d_off, d_on)


def test_the_12gon_fed_at_its_corner_settles(monkeypatch):
    """Fed beside a 30-degree corner, h/a 0.10: off reads 2.38 (the ladder
    has not settled), on 0.49 (k 27 reads 0.45 on, 0.46 off). The residual
    is the feed sitting on a sharp bend (momwire#2497's report)."""
    name = "P_corner_a0.01_k81.nec"
    d_off = _D(name, _render(name, False, monkeypatch)[0])
    d_on = _D(name, _render(name, True, monkeypatch)[0])
    assert abs(d_off) > 2.0
    assert abs(d_on) < 0.6


@pytest.mark.parametrize("radius", ["0.003", "0.01"])
def test_the_90_degree_v_is_no_worse_than_off(radius, monkeypatch):
    """Fed beside the apex of a 90-degree V (the seam puts bs2's node gap
    on the apex), h/a down to 0.12: off reads 2 to 47 omega eps0 a from
    NEC-5, and the correction, its joint zone left out past 63 degrees
    (`joint_weight`), may not add to that at any mesh. Measured: on is
    0.05 to 0.15 nearer at every corrected mesh. Taken whole, it swung the
    answer from -47 to +35 at N 432."""
    for n in (16, 48, 144, 432):
        name = f"D_a{radius}_n{n}.nec"
        d_off = _D(name, _render(name, False, monkeypatch)[0])
        d_on = _D(name, _render(name, True, monkeypatch)[0])
        assert abs(d_on) <= abs(d_off) + 1e-9, (name, d_off, d_on)


def test_a_fold_settles_with_the_off_route():
    """A 120-degree bend (a V of 60 degrees), fed at the joint: every pair
    near the apex is in the joint's zone or inside the other leg, so on
    reads off to 0.05 omega eps0 a; taken whole it moved 15 to 30 further
    with each threefold mesh where off settled within 5."""
    y_off = _junction_bend(math.radians(120.0), False)
    y_on = _junction_bend(math.radians(120.0), True)
    assert abs(y_on - y_off) < 0.05, (y_off, y_on)


def test_the_joint_ramp_is_smooth_in_the_angle():
    """35 to 75 degrees in 2.5-degree steps, through the ramp (45 to 63.4):
    on, Zin's second difference in the angle stays within 1.5 times the
    off route's (measured 0.375 against 0.263 omega eps0 a)."""
    ths = np.radians(np.arange(35.0, 75.01, 2.5))
    ys = {b: np.array([_junction_bend(t, b) for t in ths]) for b in (False, True)}
    d2 = {b: np.abs(np.diff(ys[b], 2)).max() for b in ys}
    assert d2[True] < 1.5 * d2[False], d2


@pytest.mark.parametrize("k", [27, 81])
def test_the_12gon_fed_beside_a_corner_on_one_wire(k):
    """The P_corner decks' geometry and gap (h from a 30-degree corner) as
    ONE closed wire, the closure at the gap, so no one-segment wire sits
    beside it (the seam's spelling of a segment-1 feed, a junction of two
    cards one segment from the gap, which reads 0.1 to 0.15 above off there
    with the correction on): on is within 0.06 of NEC-5 and no worse than
    off (k 81: 1.62 off, 0.03 on)."""
    a, side = 0.01, 0.16 * 2 * math.sin(math.radians(15))
    h = side / k
    v = [
        np.array(
            [
                0.16 * math.cos(math.radians(30 * i)),
                0,
                0.16 * math.sin(math.radians(30 * i)),
            ]
        )
        for i in range(12)
    ]
    t0 = (v[1] - v[0]) / np.linalg.norm(v[1] - v[0])
    g = v[0] + h * t0
    pts = np.array([g, *v[1:], v[0], g])
    name = f"P_corner_a0.01_k{k}.nec"
    ds = []
    for on in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = BSplineSolver(
                wires=[pts],
                n_per_edge_per_wire=[[k - 1] + [k] * 11 + [1]],
                wavelength=299792458.0 / 300e6,
                wire_radius=a,
                extended_kernel=True,
                exact_kernel="auto",
                junctions=[[(0, "end"), (0, "start")]],
                node_gaps=[(0, "end", 1 + 0j)],
                feeds=[],
                bend_exact_kernel=on,
            )
            ds.append(_D(name, complex(np.atleast_1d(s.compute_impedance()[0])[0])))
    assert abs(ds[1]) < 0.06, ds
    assert abs(ds[1]) <= abs(ds[0]) + 0.01, ds


HELIX = Path(__file__).resolve().parent / "data" / "bend_exact_kernel_2494"


@pytest.mark.parametrize("mesh", ["m9", "m27"])
def test_the_tapered_helix_of_1cm_wire(mesh, monkeypatch):
    """momwire#2494's n10 decks: a five-turn helix of 1 cm wire (the radius
    the deck's GH card builds, as razor2p reads it too) on a thin lead, fed
    near the joint. Off is 1.6 to 2.0 omega eps0 a from NEC-5; on, within
    0.1. (Read with the lead's 1 mm radius instead, the same answers look
    25 to 48 off: the scale, not the solver.)"""
    name = f"n10_{mesh}_wr0.01.nec"
    ref = {}
    for line in (HELIX / "nec5_ref.txt").read_text().splitlines():
        if line.startswith(name):
            ref = complex(float(line.split()[1]), float(line.split()[2]))
    s = OMEGA * EPS0 * 0.01
    zs = []
    for on in (False, True):
        monkeypatch.setenv(ENV, "1" if on else "0")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            zs.append(
                _input_z(render(close_deck((HELIX / name).read_text()), basis="bs2"))
            )
    d_off, d_on = ((1 / z - 1 / ref) / s - 1j * GAP for z in zs)
    assert abs(d_on) < 0.1, d_on
    assert abs(d_off) > 1.5, d_off


def test_one_deck_is_pinned_on_and_away_from_off(monkeypatch):
    """Fails if the correction is disabled or rerouted: the 1 cm loop at
    N 324 fed at an interior node, pinned to its measured value on, which is
    within 0.05 w eps0 a of NEC-5 (after the gap's constant), where off is
    1.29 away."""
    name = "Bh_a0.01_n324.nec"
    z_on, pairs, _o = _render(name, True, monkeypatch)
    z_off, _p, _o = _render(name, False, monkeypatch)
    assert pairs > 0
    assert abs(z_on - complex(62.7565, -87.2137)) < 2e-3, z_on
    assert abs(z_on - z_off) > 2.0
    assert abs(_D(name, z_on)) < 0.05


def test_a_deck_with_no_segment_under_3_radii_is_the_off_answer(monkeypatch):
    """h/a 9.3: "auto" leaves the coaxial correction off, so this steps aside
    and the printout is the off one byte for byte past line 2."""
    name = "B_a0.003_n36.nec"
    z_off, _p, off = _render(name, False, monkeypatch)
    z_on, pairs, on = _render(name, True, monkeypatch)
    assert pairs == 0 and z_on == z_off
    assert on.splitlines()[2:] == off.splitlines()[2:]


def test_line_2_names_it_in_neither_case(monkeypatch):
    # On by default since 2026-12-27: line 2 names only a feature on where
    # its default is off, so neither "1" nor "0" is named, and the default's
    # line 2 is the one "1" prints.
    _z, _p, on = _render("Bh_a0.01_n108.nec", True, monkeypatch)
    _z, _p, off = _render("Bh_a0.01_n108.nec", False, monkeypatch)
    monkeypatch.delenv(ENV)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default = render(
            close_deck((DATA / "Bh_a0.01_n108.nec").read_text()), basis="bs2"
        )
    assert "bend_exact_kernel" not in on.splitlines()[1]
    assert "bend_exact_kernel" not in off.splitlines()[1]
    assert default.splitlines()[1] == on.splitlines()[1]
    assert default.splitlines()[2:] == on.splitlines()[2:]


# ------------------------------------------------------------ the base
@pytest.mark.parametrize(
    ("theta_deg", "h_over_a"), [(90, 0.058), (30, 0.5), (1.1, 0.31)]
)
def test_the_base_is_the_fill_s_own_moments(theta_deg, h_over_a):
    """On a touching pair, the observer rule over the base point moments
    (weight 1) is the close-pair rule's graded moments, which is what the
    fill holds there (momwire#2296), to 1e-9 of the largest."""
    a, k, d = 0.01, 2 * math.pi, 2
    h = h_over_a * a
    th = math.radians(theta_deg)
    li, ri = np.zeros(3), np.array([math.sin(th) * h, 0.0, math.cos(th) * h])
    lj, rj = np.array([0.0, 0.0, -h]), np.zeros(3)
    t, w = _gl01(8)
    graded = _graded_pair(li, ri, lj, rj, a, a, k, True, d, t, w)
    u, W = BB._rule(BB._joint_breaks(h, a, (0,)), BB.NQ_OBS)
    pt = u[:, None] * (ri - li) / h
    z = (pt - lj)[:, 2]
    rho = np.hypot(pt[:, 0], pt[:, 1])
    a1 = np.hypot(rho, a)
    full = np.full(u.size, h)
    rad = np.full(u.size, a)
    nb = BB.base_point_moments(-z, full, a1, rad, rad, k, d + 1, True)
    mine = np.array([[np.sum(W * u**p * nb[q]) for q in range(3)] for p in range(3)])
    assert np.abs(mine - graded).max() < 1e-9 * np.abs(graded).max()


def test_the_rho_to_zero_base_is_the_reduced_kernel():
    """At rho = 0 the base is the fill's reduced kernel at radius a0 on the
    source's axis, and a1 = a0, the exact moments' one-radius limit: the two
    rules see the same observer."""
    a, k, h = 0.01, 2 * math.pi, 0.004
    c = np.array([-0.5 * h, 0.3 * h, -3 * h])
    one = np.ones(3)
    nb = BB.base_point_moments(c, h * one, a * one, a * one, a * one, k, 3, False)
    x, wx = np.polynomial.legendre.leggauss(200)
    for i, ci in enumerate(c):
        v = 0.5 * h * (x + 1)
        R = np.sqrt((ci + v) ** 2 + a * a)
        g = np.exp(-1j * k * R) / (4 * np.pi * R) * 0.5 * h * wx
        for q in range(3):
            assert abs(nb[q, i] - np.sum(g * v**q)) < 1e-12 * abs(nb[0, i])


# ------------------------------------------------------------ continuity
A, L, N, LAM = 0.01, 0.5, 144, 1.0


def _kinked(theta, bend, feed=0.5 * L):
    """One joint of two 72-segment legs (h/a 0.69), the feed on the joint."""
    wire = [
        [0, 0, -L / 2],
        [0, 0, 0],
        [L / 2 * math.sin(theta), 0, L / 2 * math.cos(theta)],
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wires=[np.array(wire, dtype=float)],
            n_per_edge_per_wire=[[N // 2, N // 2]],
            wire_radius=A,
            wavelength=LAM,
            feeds=[(0, feed, 1 + 0j)],
            extended_kernel=True,
            exact_kernel=True,
            bend_exact_kernel=bend,
        )
        z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
    return z, s


def test_zin_is_continuous_through_a_bend_angle_of_zero():
    """At 1e-4 rad the legs have left `coaxial_groups`' one line (their
    centres sit 7e-7 m off it, past its 1e-8 m), and that is the route's
    theta = 0+. There the off route jumps by 0.79 w eps0 a (5.3e-3 of Zin:
    the pairs across the feed's joint leave the exact kernel for the series
    at once); on, the step is below 1e-6 of Zin. To 3e-3 rad the on route
    moves by under 2e-5."""
    z0, _ = _kinked(0.0, False)
    z0_on, s0 = _kinked(0.0, True)
    assert z0_on == z0 and s0.bend_exact_kernel_pairs == 0
    off, _ = _kinked(1e-4, False)
    on, s = _kinked(1e-4, True)
    assert s.bend_exact_kernel_pairs > 0
    jump_off = abs(off - z0) / abs(z0)
    jump_on = abs(on - z0) / abs(z0)
    assert jump_off > 3e-3, jump_off
    assert jump_on < 1e-6, jump_on
    on_far, _ = _kinked(3e-3, True)
    assert abs(on_far - on) / abs(z0) < 2e-5


def test_zin_is_smooth_through_the_region_s_blend():
    """From 5 to 45 degrees the joint's pairs cross the blend (rho from
    under a to past 2 r_b) and the cap: on, Zin's second difference in the
    angle stays within twice the off route's, so no pair enters or leaves
    with a step."""
    ths = np.radians(np.arange(5.0, 45.01, 2.5))
    zs = {b: np.array([_kinked(t, b)[0] for t in ths]) for b in (False, True)}
    d2 = {b: np.abs(np.diff(zs[b], 2)).max() / abs(zs[b][0]) for b in zs}
    assert d2[True] < 2.0 * d2[False] + 1e-6, d2


# ------------------------------------------------------------ the switch
def test_on_by_default_and_the_keyword_wins(monkeypatch):
    # On by default since 2026-12-27 (Steve); the keyword False and the
    # variable at "0" give the route before it, and the keyword wins.
    z_default, s = _kinked(0.3, None)
    assert s.bend_exact_kernel_pairs > 0
    z_off, s = _kinked(0.3, False)
    assert s.bend_exact_kernel_pairs == 0
    assert z_off != z_default
    monkeypatch.setenv(ENV, "0")
    z_env_off, s = _kinked(0.3, None)
    assert s.bend_exact_kernel_pairs == 0
    assert z_env_off == z_off
    _z, s = _kinked(0.3, True)
    assert s.bend_exact_kernel_pairs > 0


def _declined_warnings(make):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        s = make()
        s.compute_impedance()
    return s, [w for w in seen if issubclass(w.category, BendExactKernelDeclined)]


def _bent(radius=0.01, **kw):
    return dict(
        wires=[np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0), (0.26, 0.0, 0.15)])],
        n_per_edge_per_wire=[[50, 50]],
        wire_radius=radius,
        wavelength=2.5,
        feeds=[(0, 0.15, 1 + 0j)],
        extended_kernel=True,
        **kw,
    )


def _bent_buried(**kw):
    return dict(
        wires=[
            np.array([(0.0, 0.0, 0.02), (0.0, 0.0, 0.5)]),
            np.array([(0.0, 0.0, -0.1), (0.4, 0.0, -0.1), (0.4, 0.3, -0.1)]),
        ],
        n_per_edge_per_wire=[[24], [20, 15]],
        wire_radius=0.01,
        wavelength=4.0,
        feeds=[(0, 0.1, 1 + 0j)],
        ground_z=0.0,
        ground_eps=(13.0, 5e-3),
        ground_model="sommerfeld",
        **kw,
    )


@pytest.mark.parametrize("cls", [BSplineSolver, HMatrixSolver])
def test_stepping_aside_where_nothing_is_lost_is_silent(cls):
    """Asked for, no warning: a straight fat wire, a thin bent one ("auto"
    resolves off) and the kernel turned off."""
    straight = _bent(exact_kernel="auto")
    straight["wires"] = [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.3)])]
    straight["n_per_edge_per_wire"] = [[100]]
    for kw in (
        straight,
        _bent(radius=0.0005, exact_kernel="auto"),
        _bent(exact_kernel=False),
    ):
        s, seen = _declined_warnings(lambda kw=kw: cls(**kw, bend_exact_kernel=True))
        assert not seen, [str(w.message) for w in seen]


@pytest.mark.parametrize(
    "cls, kw",
    [
        (BSplineSolver, _bent_buried(exact_kernel=True)),
        (HMatrixSolver, _bent(exact_kernel="auto")),
    ],
    ids=["buried", "hmatrix"],
)
def test_a_route_declining_bent_fat_pairs_warns(cls, kw, monkeypatch):
    def run(bend):
        s, seen = _declined_warnings(lambda: cls(**kw, bend_exact_kernel=bend))
        assert s.bend_exact_kernel_pairs == 0
        return len(seen)

    # Asked for, it warns; on by its default (since 2026-12-27) it steps
    # aside silently, as a declined default-on feature does elsewhere.
    assert run(True) == 1
    assert run(None) == 0 and run(False) == 0
    monkeypatch.setenv(ENV, "1")
    assert run(None) == 1


def test_it_steps_aside_where_the_coaxial_correction_does_not_run():
    kw = dict(
        wires=[np.array([[0, 0, -0.25], [0, 0, 0], [0.1, 0, 0.2]], dtype=float)],
        n_per_edge_per_wire=[[20, 20]],
        wire_radius=0.001,
        wavelength=1.0,
        feeds=[(0, 0.25, 1 + 0j)],
        extended_kernel=True,
    )
    with warnings.catch_warnings():
        # Thin wire, "auto" resolved off: nothing is lost, nothing warns.
        warnings.simplefilter("error", BendExactKernelDeclined)
        s = BSplineSolver(**kw, exact_kernel="auto", bend_exact_kernel=True)
        z = s.compute_impedance()[0]
    assert s.bend_exact_kernel_pairs == 0
    assert s.bend_exact_kernel_declined is not None
    off = BSplineSolver(**kw, exact_kernel="auto", bend_exact_kernel=False)
    assert z == off.compute_impedance()[0]


def test_the_shared_region_is_razor2p_s():
    """One region for both families: the plan's weights are
    `_bend_exact_kernel.region_weight`'s."""
    assert BB._bek is BK
    assert BB._bek.region_weight is BK.region_weight
