"""momwire#2407, #2496: `feed_gap`, a point port that stands for a gap of a
stated width.

The reference here is never a point feed: it is a gap DRAWN on the same wire,
k equal sources across a fixed width on a mesh graded to it, which every
engine converges to (#2496). The correction has no fitted constant, so the
second check is its formula: bs2's own Galerkin on an infinite tube. All
antennas are invented. Study: scratch/2407-gap-width/NOTES.md.
"""

import math
import warnings
from functools import partial

import numpy as np
import pytest

from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire import _feed_gap as FG
from momwire._wire_loading import DistributedRLC

C0 = 299792458.0
pytestmark = pytest.mark.reach(1)
SOIL = (10.0, 0.001)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("MOMWIRE_X_FEED_GAP", raising=False)
    monkeypatch.delenv("MOMWIRE_X_FEED_BREAK", raising=False)


def _dipole(length, a, n, cls=BSplineSolver, at=None, z=0.0, feeds=None, **kw):
    """A dipole at 299.79 MHz (lambda 1 m) fed at segment `at`'s centre."""
    at = (n - 1) // 2 if at is None else at
    kw.setdefault("exact_kernel", "auto")
    return cls(
        wires=[np.array([(0.0, 0.0, z), (0.0, length, z)])],
        n_per_edge_per_wire=[[n]],
        feeds=feeds or [(0, (at + 0.5) * length / n, 1.0)],
        wavelength=1.0,
        wire_radius=a,
        **kw,
    )


def _z(s):
    return complex(np.atleast_1d(s.compute_impedance()[0])[0])


def _drawn(length, a, g, k=9, z=0.0, **kw):
    """Z of a uniform field over the middle g of the dipole: k segments in the
    gap, sizes doubling outward to length/60."""
    edges, h = [], g / k
    half = (length - g) / 2
    used = 0.0
    while h * 2 < length / 60 and used + 10 * h * 2 < half:
        h *= 2
        edges.append((10 * h, 10))
        used += 10 * h
    rest = half - used
    edges.append((rest, math.ceil(rest / (length / 60))))
    runs = edges[::-1] + [(g, k)] + edges
    y = np.concatenate([[0.0], np.cumsum([r[0] for r in runs])])
    pts = np.column_stack([0 * y, y, 0 * y + z])
    s = BSplineSolver(
        wires=[pts],
        n_per_edge_per_wire=[[r[1] for r in runs]],
        feeds=[(0, half + (i + 0.5) * g / k, 1.0 / k) for i in range(k)],
        wavelength=1.0,
        wire_radius=a,
        feed_model="segment",
        exact_kernel=True,
        **kw,
    )
    v = np.full(k, 1.0 / k)
    return 1 / complex(v @ s.compute_y_matrix() @ v)


def _err(z, ref):
    return abs(z - ref) / abs(ref)


# (length, radius, segments): h/a 149, 14.9, 4.5 and 1.5, high impedance
FULLWAVE = [(0.94, 3e-4, 21), (0.94, 3e-3, 21), (0.94, 1e-2, 21), (0.94, 1e-2, 63)]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("g", [2.0, 5.0])
@pytest.mark.parametrize("length, a, n", FULLWAVE)
def test_a_high_impedance_feed_is_the_drawn_gap(length, a, n, g):
    """Under 1 % at every h/a. Without it the break is 2.5 to 60 % off and
    the smooth port 8 to 40 %: no width but the stated one passes here, and a
    correction of the wrong sign doubles the break's error."""
    ref = _drawn(length, a, g * a)
    on = _err(_z(_dipole(length, a, n, feed_gap=True, feed_gap_radii=g)), ref)
    brk = _err(_z(_dipole(length, a, n, feed_break=True)), ref)
    assert on < 0.012
    assert brk > 3 * on


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("n", [21, 63, 189])
def test_the_fat_mesh_no_longer_needs_an_exception(n):
    """A fat half-wave dipole, h/a 2.3, 0.76 and 0.25, where the break alone
    is 16, 22 and 29 % off and the smooth port 3, 9 and 15 %."""
    ref = _drawn(0.48, 1e-2, 2e-2)
    on = _err(_z(_dipole(0.48, 1e-2, n, feed_gap=True)), ref)
    assert on < 0.022
    assert on < _err(_z(_dipole(0.48, 1e-2, n, feed_break=False)), ref)


@pytest.mark.filterwarnings("ignore")
def test_a_buried_feed_takes_the_soils_permittivity():
    """10 times the free-space shift, with its loss."""
    kw = dict(z=-0.25, ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld")
    off = _dipole(0.3, 3e-3, 21, feed_break=True, **kw)
    on = _dipole(0.3, 3e-3, 21, feed_gap=True, **kw)
    ref = _drawn(0.3, 3e-3, 6e-3, **kw)
    assert _err(_z(on), ref) < 0.02 < 0.3 < _err(_z(off), ref)
    d = 1 / _z(on) - 1 / _z(off)
    w = 2 * np.pi * C0
    eps = 10 - 1j * 0.001 / (w * off.eps)
    want = -4j * w * off.eps * eps * 3e-3 * FG.centre_offset(0.3 / 21 / 3e-3, 2.0)
    assert abs(d - want) < 1e-9 * abs(want)


def _fold(n, v):
    return v.reshape(-1, n).sum(0)


def test_the_tables_are_the_tubes_own_integrals():
    """The offset from its formula, no momwire solver in it, at a coarse
    resolution: the folded Galerkin symbol of a uniform knot-broken spline
    (the knot port, one extra function) on the static ring kernel."""
    from scipy.special import i0e, k0e

    for ha in (2.0, 20.0):
        n, p, s = 64, 1500, 0.05
        q = 2 * np.pi * (np.arange(-n * p, n * p) + 0.5) / n
        big = np.sqrt(q * q + s * s)
        w = big * big * i0e(big / ha) * k0e(big / ha) / ha
        # the quadratic B-spline on knots 0..3, and the C0 one on -1, 0, 0, 1,
        # (1 - |x|)^2
        fb = np.sinc(q / 2 / np.pi) ** 3 * np.exp(-1.5j * q)
        fe = 4 * (1 - np.sin(q) / q) / (q * q)
        fold = partial(_fold, n)
        k, b, c = fold(w * abs(fb) ** 2), fold(fb.conj()), fold(fb.conj() * w * fe)
        r = fe.sum() - (c.conj() * b / k).sum()
        y = (abs(b) ** 2 / k).sum() + abs(r) ** 2 / (
            (w * fe * fe).sum() - (abs(c) ** 2 / k).sum()
        )
        y -= (np.sinc(q / ha / np.pi) ** 2 / w).sum()  # a gap of 2 radii
        assert abs(y.real * 0.25 * 2 * np.pi / n - FG.knot_offset(ha, 2.0)) < 0.01


@pytest.mark.parametrize("g", [0.5, 2.0, 5.0])
def test_short_segments_follow_the_log_law(g):
    """One e-fold shorter, one unit of 4 w eps a more, whatever the width."""
    for f in (FG.centre_offset, FG.knot_offset):
        assert f(0.06, g) - f(0.06 * math.e, g) == pytest.approx(1.0, abs=2e-3)
    assert FG.centre_offset(0.06, g) == pytest.approx(
        FG.knot_offset(0.03, g), abs=0.06
    )  # halving the segment is the knot's mesh, half as long


def test_only_the_port_admittance_moves():
    """The current along the wire is the break's own, to the bit, and the
    shift is a pure susceptance in free space."""
    on, off = (
        _dipole(0.94, 3e-3, 21, feed_gap=True),
        _dipole(0.94, 3e-3, 21, feed_break=True),
    )
    p, q = on.compute_port_solution(), off.compute_port_solution()
    assert np.array_equal(p.coeffs, q.coeffs)
    d = complex((p.y - q.y)[0, 0])
    assert d.real == 0.0
    assert d.imag != 0.0
    assert p.port_currents is p.y
    assert 1 / p.y[0, 0] == pytest.approx(_z(on), rel=1e-12)


def test_off_is_the_same_object():
    s = _dipole(0.94, 3e-3, 21, feed_break=True)
    y = np.eye(1)
    assert s._gapped(y) is y
    assert s._feed_gap_offsets() == []


def test_every_route_carries_it():
    """Dense, swept (batched and per k), H-matrix and array-block."""
    kw = dict(feed_gap=True, feed_gap_radii=5.0, exact_kernel=False)
    k = 2 * np.pi * np.array([0.9, 1.0, 1.1])
    s = _dipole(0.94, 1e-3, 21, **kw)
    one = [
        1 / complex(s2.compute_y_matrix()[0, 0])
        for s2 in (
            BSplineSolver(
                wires=[np.array([(0.0, 0.0, 0.0), (0.0, 0.94, 0.0)])],
                n_per_edge_per_wire=[[21]],
                feeds=[(0, 0.47, 1.0)],
                wavelength=2 * np.pi / kk,
                wire_radius=1e-3,
                **kw,
            )
            for kk in k
        )
    ]
    off = _z(_dipole(0.94, 1e-3, 21, feed_break=True, exact_kernel=False))
    assert abs(one[1] - off) > 1e-3 * abs(off)
    assert np.allclose(s.compute_impedance_swept(k), one, rtol=1e-9)
    ys = np.array([y[0, 0] for y in s.compute_y_matrix_swept(k)])
    assert np.allclose(1 / ys, one, rtol=1e-9)
    for cls in (HMatrixSolver, ArrayBlockSolver):
        h = _dipole(0.94, 1e-3, 21, cls=cls, **kw)
        assert _err(_z(h), one[1]) < 1e-5
        assert _err(1 / h.compute_y_matrix()[0, 0], one[1]) < 1e-5


@pytest.mark.filterwarnings("ignore")
def test_a_load_is_a_gap_of_the_same_width():
    """Two 20 kohm traps on a fat full-wave dipole. The ports' own 2-radius
    gaps drawn and converged read 84.9 - 18.2j (scratch/2407-gap-width/
    ports.log); today is 8 to 71 % off as the mesh refines, the break 68 to
    143 %."""
    for m in (1, 3):
        n = 21
        feeds = [(0, (p + 0.5) * 0.94 / n, float(p == 10)) for p in (10, 5, 15)]
        s = _dipole(0.94, 1e-2, n * m, feeds=feeds, feed_gap=True)
        y = s.compute_y_matrix()
        zl = np.diag([2e4, 2e4])
        v = -np.linalg.solve(np.eye(2) + zl @ y[1:, 1:], zl @ y[1:, 0])
        assert _err(1 / (y[0, 0] + y[0, 1:] @ v), 84.9 - 18.2j) < 0.01


@pytest.mark.filterwarnings("ignore")
def test_heavy_distributed_loss_leaves_the_offset_alone():
    """momwire#2410: 1e5 ohm/m holds the current near the feed, so the gap sets
    the answer. At h/a 10 and 3.4 today is 12 and 1 % off the drawn gap and the
    break 9 and 18 %. What is left, 0.1 %, is the loss under the gap itself."""
    loss = DistributedRLC("parallel", r=1e5)
    a = 5e-4
    kw = dict(distributed_rlc=loss)
    ref = _drawn(0.5, a, 2 * a, **kw)
    for n in (99, 297):
        on = _err(_z(_dipole(0.5, a, n, feed_gap=True, **kw)), ref)
        brk = _err(_z(_dipole(0.5, a, n, feed_break=True, **kw)), ref)
        assert on < 0.003
        assert brk > 0.08


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("kind", ["centre", "knot", "split"])
def test_an_extended_kernel_deck_takes_the_exact_kernel_at_the_port(kind):
    """The offset is the exact ring kernel's. An EK deck and the NEC-5 route ask
    for the extended one, under which "auto" left a fed knot at h/a 3.1 to the
    thin-wire kernels, 0.17 of a unit off (momwire#2410)."""
    a, kw = 3e-3, dict(extended_kernel=True, feed_gap=True)
    if kind == "split":
        s = _split(50, a, **kw)
    else:
        n = 100 + (kind == "centre")
        s = _dipole(0.94, a, n, feeds=[(0, 0.47, 1.0)], **kw)
    assert s.exact_kernel
    assert _err(_z(s), _drawn(0.94, a, 2 * a)) < 0.006


def test_a_zero_volt_neighbour_moves_nothing_more_than_the_breaks_own():
    a = _z(_dipole(0.94, 1e-2, 21, feed_gap=True))
    h = 0.94 / 21
    two = _dipole(
        0.94, 1e-2, 21, feeds=[(0, 10.5 * h, 1.0), (0, 11.5 * h, 0.0)], feed_gap=True
    )
    # 1.1 %: the neighbour is broken too, which enlarges the basis (0.7 %
    # with the break alone); a switched-off break would be 7 to 60 %
    assert _err(1 / complex(two.compute_y_matrix()[0, 0]), a) < 0.015


def _split(n, a, a2=None, **kw):
    """The dipole as two wires meeting at the feed, a node gap between."""
    h = 0.47
    return BSplineSolver(
        wires=[
            np.array([(0.0, 0.0, 0.0), (0.0, h, 0.0)]),
            np.array([(0.0, h, 0.0), (0.0, 2 * h, 0.0)]),
        ],
        n_per_edge_per_wire=[[n], [n]],
        feeds=[],
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(1, "start", 1.0)],
        wavelength=1.0,
        wire_radius=a if a2 is None else [a, a2],
        exact_kernel="auto",
        **kw,
    )


@pytest.mark.filterwarnings("ignore")
def test_one_antenna_drawn_three_ways():
    """A segment centre, a knot and two wires: 15 to 36 % apart today."""
    a = 3e-3
    knot = _dipole(0.94, a, 20, feeds=[(0, 0.47, 1.0)], feed_gap=True)
    z = [
        _z(s)
        for s in (
            _dipole(0.94, a, 21, feed_gap=True),
            knot,
            _split(10, a, feed_gap=True),
        )
    ]
    assert max(abs(p - q) for p in z for q in z) < 0.01 * abs(z[0])


def test_a_radius_step_stops_the_log():
    """h is taken no shorter than |a1 - a2|: two tubes never touch."""
    s = _split(200, 1e-3, 6e-3, feed_gap=True)  # h/a 2.35 on the thin side
    ((port, _w, a, d, image),) = s._feed_gap_offsets()
    assert (port, a, image) == (0, 1e-3, 0.0)
    assert d == pytest.approx(FG.knot_offset(5.0, 2.0))


@pytest.mark.filterwarnings("ignore")
def test_a_base_feed_is_half_the_dipole():
    """A monopole on a perfect plane, fed at its end and at its first
    segment's centre, against the free dipole whose gap is the base gap and
    its image."""

    def mono(n, arc):
        return BSplineSolver(
            wires=[np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.47)])],
            n_per_edge_per_wire=[[n]],
            feeds=[(0, arc, 1.0)],
            wavelength=1.0,
            wire_radius=1e-2,
            ground_z=0.0,
            exact_kernel="auto",
            feed_gap=True,
        )

    ref = _drawn(0.94, 1e-2, 4e-2) / 2
    assert _err(_z(mono(60, 0.0)), ref) < 0.02
    assert _err(_z(mono(21, 0.47 / 42)), ref) < 0.02


def test_a_stated_gap_is_not_warned_about():
    """`PointGapConvention` says the answer is the convention's (#2496); with
    the width stated it is not."""
    from momwire._point_gap import PointGapConvention

    with pytest.warns(PointGapConvention):
        _z(_dipole(0.94, 3e-3, 21, feed_break=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error", PointGapConvention)
        _z(_dipole(0.94, 3e-3, 21, feed_gap=True))


def test_a_spread_load_is_not_a_gap():
    h = 0.48 / 21
    s = _dipole(
        0.48,
        1e-3,
        21,
        feeds=[(0, (p + 0.5) * h, float(p == 10)) for p in (10, 4, 5, 6)],
        feed_loads=[None, (1, True), (1, True), (1, True)],
        feed_gap=True,
    )
    assert [o[0] for o in s._feed_gap_offsets()] == [0]


def test_a_port_the_guard_leaves_smooth_is_still_the_stated_gap():
    """No exact kernel, h/a 7.5: `feed_break` declines, and the smooth port is
    17 % off. Its own offset puts it on the drawn gap."""
    ref = _drawn(0.94, 3e-3, 6e-3)
    with pytest.warns(UserWarning, match="without the break"):
        on = _dipole(0.94, 3e-3, 41, feed_gap=True, feed_break=True, exact_kernel=False)
    assert not any(on._feed_break_sites(on._build_geometry()).values())
    off = _dipole(0.94, 3e-3, 41, exact_kernel=False)
    assert _err(_z(on), ref) < 0.01 < 0.1 < _err(_z(off), ref)


def test_the_break_comes_with_it_unless_refused():
    assert _dipole(0.48, 1e-3, 21, feed_gap=True)._feed_break
    off = _dipole(0.48, 1e-3, 21, feed_gap=True, feed_break=False)
    assert not off._feed_break
    assert off._feed_gap_offsets() == []
    assert _z(off) == _z(_dipole(0.48, 1e-3, 21))


def test_the_variable_turns_it_on(monkeypatch):
    off = _z(_dipole(0.94, 1e-2, 21))
    monkeypatch.setenv("MOMWIRE_X_FEED_GAP", "1")
    on = _z(_dipole(0.94, 1e-2, 21))
    assert on == _z(_dipole(0.94, 1e-2, 21, feed_gap=True)) != off
    assert _z(_dipole(0.94, 1e-2, 21, feed_gap=False)) == off


@pytest.mark.parametrize("bad", [0.0, -1.0, 51.0, float("nan")])
def test_the_width_is_checked(bad):
    with pytest.raises(ValueError, match="feed_gap_radii"):
        _dipole(0.48, 1e-3, 21, feed_gap=True, feed_gap_radii=bad)
