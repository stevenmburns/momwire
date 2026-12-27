"""momwire#2497: `bend_exact_kernel` on bs2's routes.

The correction is a Z-level term added after the coaxial correction, from
the pairs' exact moments less the fill's own (`_bend_exact_kernel_bs2`), so
every route that runs bs2's dense Python fill serves it:

- pair reuse on and off agree with it on, to pair reuse's own agreement,
  since reuse shares only the fill's tables and the correction carries its
  own base;
- the sector route (rotational symmetry) takes it on its restricted rows and
  lands on the dense answer;
- over a PEC ground a bent wire clear of the plane is its free-space twin,
  the correction being in the free-space block of both (image pairs keep
  the fill's kernel);
- a buried deck, the H-matrix family and a fill the coaxial correction
  does not run on step aside by name with the off answer;
- the executables carry it (an EXE_FEATURES row, reach 9 on both
  families, on by default since 2026-12-27), and every level from the
  Python routes to nec42-bs2 is certified and on by default, the sinusoidal
  executables not;
- the C++ moments agree with the numpy route at bs2's three moment powers,
  and the plan's C++ geometry passes and assembly (`_accel_bend_bs2.cpp`)
  with their numpy references.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import BSplineSolver
from momwire import _bend_exact_kernel as BK
from momwire import _bend_exact_kernel_bs2 as BB
from momwire import _features
from momwire._bend_exact_kernel import BendExactKernelDeclined
from momwire.hmatrix import HMatrixSolver

pytestmark = pytest.mark.reach(9)

ENV = "MOMWIRE_X_BEND_EXACT_KERNEL"
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _z(solver):
    return complex(np.atleast_1d(_quiet(solver.compute_impedance)[0])[0])


# Two legs at 60 degrees, h/a = 0.6, the exact kernel on.
BENT = dict(
    wires=[np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0), (0.26, 0.0, 0.15)])],
    n_per_edge_per_wire=[[50, 50]],
    wire_radius=0.01,
    wavelength=2.5,
    feeds=[(0, 0.15, 1 + 0j)],
    extended_kernel=True,
    exact_kernel=True,
)


def test_pair_reuse_on_is_off_with_it_on():
    off = _quiet(
        lambda: BSplineSolver(**BENT, bend_exact_kernel=True, pair_reuse=False)
    )
    on = _quiet(lambda: BSplineSolver(**BENT, bend_exact_kernel=True, pair_reuse=True))
    z_off, z_on = _z(off), _z(on)
    assert off.bend_exact_kernel_pairs > 0
    assert on.bend_exact_kernel_pairs == off.bend_exact_kernel_pairs
    assert abs(z_on - z_off) / abs(z_off) < 1e-9


def _star(**kw):
    """A mast over four radials that bend down 40 degrees halfway: fat wire,
    h/a 1, the bends inside the region."""
    wires = []
    for i in range(4):
        th = 2 * math.pi * i / 4
        c, s = round(math.cos(th), 15), round(math.sin(th), 15)
        p1 = (0.12 * c, 0.12 * s, 0.0)
        r2 = 0.12 + 0.12 * math.cos(0.7)
        p2 = (r2 * c, r2 * s, -0.12 * math.sin(0.7))
        wires.append(np.array([(0.0, 0.0, 0.0), p1, p2]))
    wires.append(np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 0.25)]))
    return _quiet(
        lambda: BSplineSolver(
            wires=wires,
            n_per_edge_per_wire=[[12, 12]] * 4 + [[25]],
            wavelength=1.0,
            wire_radius=0.01,
            feeds=[(4, 0.05, 1 + 0j)],
            extended_kernel=True,
            exact_kernel=True,
            **kw,
        )
    )


def test_the_sector_route_lands_on_the_dense_answer():
    """Measured: the two agree to 7e-14 with it on, as with it off (6e-14);
    the feature moves Zin by 1.2e-4."""
    dense = _star(bend_exact_kernel=True)
    sector = _star(bend_exact_kernel=True, rotational_symmetry=True)
    off = _star(bend_exact_kernel=False)
    z_d, z_s, z_o = _z(dense), _z(sector), _z(off)
    assert sector._rotational_map is not None
    assert sector.bend_exact_kernel_pairs == dense.bend_exact_kernel_pairs > 0
    assert abs(z_s - z_d) / abs(z_d) < 1e-12
    assert abs(z_d - z_o) / abs(z_o) > 5e-5


def test_over_pec_a_bent_wire_clear_of_the_plane_is_its_free_space_twin():
    """The bent wire 1 m up and its image, fed antisymmetrically in free
    space: the image pairs are far from the region, so both decks correct
    the same pairs once per wire and the correction moves both alike."""
    up = np.array([0.0, 0.0, 1.0])
    leg = BENT["wires"][0] + up
    mirror = np.array([1.0, 1.0, -1.0])
    drop = ("wires", "feeds", "n_per_edge_per_wire")
    kw = {k: v for k, v in BENT.items() if k not in drop}

    def z(on):
        g = _quiet(
            lambda: BSplineSolver(
                wires=[leg],
                n_per_edge_per_wire=[[50, 50]],
                ground_z=0.0,
                feeds=[(0, 0.15, 1 + 0j)],
                bend_exact_kernel=on,
                **kw,
            )
        )
        t = _quiet(
            lambda: BSplineSolver(
                wires=[leg, leg * mirror],
                n_per_edge_per_wire=[[50, 50], [50, 50]],
                feeds=[(0, 0.15, 1 + 0j), (1, 0.15, -1 + 0j)],
                bend_exact_kernel=on,
                **kw,
            )
        )
        return _z(g), _z(t), g.bend_exact_kernel_pairs, t.bend_exact_kernel_pairs

    g_off, t_off, _, _ = z(False)
    g_on, t_on, n_g, n_t = z(True)
    assert n_g > 0
    assert n_t == 2 * n_g
    shift_g, shift_t = g_on - g_off, t_on - t_off
    assert abs(shift_g) / abs(g_off) > 1e-5
    assert abs(shift_g - shift_t) / abs(g_off) < 1e-10, (shift_g, shift_t)


def test_a_buried_deck_steps_aside_with_the_off_answer():
    kw = dict(
        # A vertical clear of the plane over a detached buried radial.
        wires=[
            np.array([(0.0, 0.0, 0.02), (0.0, 0.0, 0.5)]),
            np.array([(0.0, 0.0, -0.1), (0.4, 0.0, -0.1)]),
        ],
        n_per_edge_per_wire=[[11], [11]],
        wire_radius=0.01,
        wavelength=4.0,
        feeds=[(0, 0.1, 1 + 0j)],
        ground_z=0.0,
        ground_eps=(13.0, 5e-3),
        ground_model="sommerfeld",
        exact_kernel=True,
        extended_kernel=True,
    )
    on = _quiet(lambda: BSplineSolver(**kw, bend_exact_kernel=True))
    with pytest.warns(BendExactKernelDeclined, match="buried"):
        z_on = on.compute_impedance()[0]
    z_off = _quiet(BSplineSolver(**kw, bend_exact_kernel=False).compute_impedance)[0]
    assert "buried" in on.bend_exact_kernel_declined
    assert on.bend_exact_kernel_pairs == 0
    assert np.array_equal(np.atleast_1d(z_on), np.atleast_1d(z_off))


def test_the_hmatrix_family_steps_aside_by_name():
    """The H-matrix fill replaces the dense one and never serves the coaxial
    correction, so "auto" resolves off there and this steps aside."""
    kw = {k: v for k, v in BENT.items() if k != "exact_kernel"}
    with pytest.warns(BendExactKernelDeclined, match="coaxial exact-kernel"):
        h = HMatrixSolver(**kw, exact_kernel="auto", bend_exact_kernel=True)
    assert h.bend_exact_kernel_declined is not None
    assert h.bend_exact_kernel_pairs == 0


def test_the_executables_carry_the_variable():
    """One reach on both families, nec42-bs2's level (9), and an executable
    row, on by default (2026-12-27): nec5-bs2, nec42-bs2 and nec5-razor2p
    run it unless MOMWIRE_X_BEND_EXACT_KERNEL is set off, none ignores it
    (both families honour it), and the certification build no longer names
    it."""
    f = _features.FEATURES["bend_exact_kernel"]
    assert "bspline" in f.solvers and "razor" in f.solvers
    assert f.reach == _features._level("exe-nec42-bs2")
    assert f.default
    header = (ROOT / "standalone" / "exe_features.h").read_text(encoding="utf-8")
    assert '{"bend_exact_kernel", 9, true},' in header
    assert '"bend_exact_kernel"}' not in header  # no EXE_IGNORED row
    for src in ("CMakeLists.txt", "momwire_razor2p.cpp"):
        text = (ROOT / "standalone" / src).read_text(encoding="utf-8")
        assert "MW_EXE_CERTIFY_BEND_EXACT_KERNEL" not in text, src
    row = [r for r in f.families if r.solver == "bspline"]
    assert len(row) == 1 and row[0].reach == f.reach and row[0].kind == "python"


@pytest.mark.skipif(BK._acc is None, reason="momwire C++ accelerators not built")
def test_the_cxx_moments_are_the_numpy_ones_at_three_powers():
    rng = np.random.default_rng(2497)
    n = 64
    a = 0.01
    c = rng.uniform(-0.04, 0.02, n)
    h = rng.uniform(0.002, 0.03, n)
    a1 = np.hypot(rng.uniform(0.0, 0.05, n), a)
    a2 = np.full(n, a)
    k = 2 * math.pi
    cx = BK.pair_moments(c, h, a1, a2, k, nq=3)
    old = BK.USE_ACCEL
    try:
        BK.USE_ACCEL = False
        py = BK.pair_moments(c, h, a1, a2, k, nq=3)
    finally:
        BK.USE_ACCEL = old
    assert cx.shape == (3, n)
    assert np.abs(cx - py).max() < 1e-10 * np.abs(py).max()


def test_a_straight_wire_takes_no_pairs():
    """Every touching pair on a straight wire is coaxial, the coaxial
    correction's: the plan is empty and Z is the off one bit for bit."""
    kw = dict(
        wires=[np.array([(0.0, 0.0, -0.25), (0.0, 0.0, 0.25)])],
        n_per_edge_per_wire=[[99]],
        wire_radius=0.01,
        wavelength=1.0,
        feeds=[(0, 0.25, 1 + 0j)],
        extended_kernel=True,
        exact_kernel=True,
    )
    on = _quiet(lambda: BSplineSolver(**kw, bend_exact_kernel=True))
    off = _quiet(lambda: BSplineSolver(**kw, bend_exact_kernel=False))
    assert _z(on) == _z(off)
    assert on.bend_exact_kernel_pairs == 0
    assert BB.STATS is not None


@pytest.mark.skipif(not BB._HAVE_ACCEL, reason="momwire C++ accelerators not built")
def test_the_cxx_plan_and_assembly_are_the_numpy_ones(monkeypatch):
    """The star: five runs at a hub (right angles, inside the joint zone),
    each radial bent by 40 degrees (outside it). The C++ pair search and
    inside weight give the numpy reference's pairs in its order, and the
    C++ assembly its Z, to the sums' rounding."""
    zs, plans = {}, {}
    for use in (True, False):
        monkeypatch.setattr(BB, "USE_ACCEL", use)
        BB.clear()
        s = _star(bend_exact_kernel=True)
        zs[use] = _z(s)
        plans[use] = next(iter(BB._PLANS.values()))
    a, b = plans[True], plans[False]
    assert a.n_pairs == b.n_pairs > 0
    for name in ("c", "h", "a1", "a0", "b"):
        assert np.allclose(getattr(a, name), getattr(b, name), rtol=0, atol=1e-15)
    assert np.allclose(a.Wu, b.Wu, rtol=1e-14, atol=0)
    assert abs(zs[True] - zs[False]) / abs(zs[False]) < 1e-12


# ---- reach 9 (2026-12-26; Steve 12-25: promote through every level) ----------
#
# Line 2 names `+bend_exact_kernel` with no "uncertified on this platform" on
# every Python and drop-in level (1 to 5, each configuration as
# `current_level` places it), on both families that honour it, and on every
# executable level its routes run on (6 to 9: nec5-bs2 and nec5-razor2p on
# Windows, Linux and macOS, and nec42-bs2). The executables' own line 2 is
# held where the standalone jobs build them (tests/test_standalone_nopython.py,
# tests/test_standalone_nec42.py, and the feature's exe tests). The
# sinusoidal executables (10, 11) are past its reach.

_PY_LEVELS = [
    ("python", "linux", "avx2", "ak-linux-avx2"),
    ("python", "linux", "sse2", "ak-linux-sse2"),
    ("python", "linux", None, "ak-linux-sse2"),
    ("python", "win32", "avx2", "ak-windows"),
    ("python", "win32", "sse2", "ak-windows"),
    ("dropin", "linux", "avx2", "dropin-linux-windows"),
    ("dropin", "win32", "sse2", "dropin-linux-windows"),
    ("python", "darwin", "neon", "macos"),
    ("dropin", "darwin", "neon", "macos"),
]


def _only_bend(monkeypatch):
    for f in _features.FEATURES.values():
        monkeypatch.delenv(f.env, raising=False)
        for alias in f.aliases:
            monkeypatch.delenv(alias, raising=False)
    monkeypatch.setenv(ENV, "1")


@pytest.mark.parametrize(
    ("context", "platform", "variant", "level_id"),
    _PY_LEVELS,
    ids=[f"{c}-{p}-{v}" for c, p, v, _ in _PY_LEVELS],
)
def test_line_2_is_certified_on_every_python_and_dropin_level(
    context, platform, variant, level_id, monkeypatch
):
    F = _features
    _only_bend(monkeypatch)
    monkeypatch.setattr(F.sys, "platform", platform)
    monkeypatch.setattr(F, "_loaded_variant", lambda: variant)
    level = F.current_level(context)
    assert level == F._level(level_id) <= F.FEATURES["bend_exact_kernel"].reach
    # On by default at every such level (2026-12-27), so "1" is the default
    # and line 2 names nothing, "uncertified" included.
    assert F.default_on("bend_exact_kernel", context)
    for basis in ("bs2", "razor2p"):
        assert F.stamp(context, solver=F.basis_solver(basis)) == ""


_EXE_LEVELS = [
    ("nec5-bs2", "win32", None, "exe-nec5-bs2-razor2p-windows"),
    ("nec5-razor2p", "win32", None, "exe-nec5-bs2-razor2p-windows"),
    ("nec5-bs2", "win32", "mingw", "exe-nec5-bs2-razor2p-windows-mingw"),
    ("nec5-razor2p", "win32", "mingw", "exe-nec5-bs2-razor2p-windows-mingw"),
    ("nec5-bs2", "linux", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec5-razor2p", "linux", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec5-bs2", "darwin", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec5-razor2p", "darwin", None, "exe-nec5-bs2-razor2p-linux-macos"),
    ("nec42-bs2", "linux", None, "exe-nec42-bs2"),
]


@pytest.mark.parametrize(
    ("basis", "platform", "toolchain", "level_id"),
    _EXE_LEVELS,
    ids=[f"{b}-{p}-{t or 'default'}" for b, p, t, _ in _EXE_LEVELS],
)
def test_every_executable_level_its_routes_run_on_is_certified(
    basis, platform, toolchain, level_id
):
    F = _features
    kw = dict(basis=basis, platform=platform, toolchain=toolchain)
    assert F.current_level("exe", **kw) == F._level(level_id)
    assert F.certified("bend_exact_kernel", "exe", **kw)
    solver = F.basis_solver(basis.split("-", 1)[1])
    assert F.honours("bend_exact_kernel", solver)
    assert F.certified("bend_exact_kernel", "exe", solver=solver, **kw)


def test_the_reach_stops_short_of_the_sinusoidal_executables():
    F = _features
    for basis in ("nec42-sinusoidal", "nec2c-sinusoidal"):
        assert not F.certified(
            "bend_exact_kernel", "exe", basis=basis, platform="linux"
        )
    assert not F.honours("bend_exact_kernel", F.basis_solver("sinusoidal"))


_BEND_DECK = (
    "CM invented bent fat wire\nCE\n"
    "GW 1 25 0 0 -.3 0 0 0 .01\n"
    "GW 2 25 0 0 0 .26 0 .15 .01\n"
    "GE 0\nFR 0 1 0 0 119.917\nEX 0 1 13 0 1\nXQ\nEN\n"
)


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_the_dropin_entry_names_it_certified(basis, monkeypatch):
    """The real drop-in route (context "dropin", level 4 on Linux): on by
    default (2026-12-27), so "1" prints the default printout, line 2 naming
    neither the feature nor an "uncertified" note, and "0" moves the
    answer."""
    from momwire.dropin.nec5 import _shell

    _only_bend(monkeypatch)
    on = _quiet(lambda: _shell.render(_BEND_DECK, basis=basis))
    monkeypatch.delenv(ENV)
    default = _quiet(lambda: _shell.render(_BEND_DECK, basis=basis))
    monkeypatch.setenv(ENV, "0")
    off = _quiet(lambda: _shell.render(_BEND_DECK, basis=basis))
    line2 = on.split("\n")[1]
    assert "bend_exact_kernel" not in line2 and "uncertified" not in line2, line2
    assert default == on
    assert on.split("\n")[2:] != off.split("\n")[2:]
