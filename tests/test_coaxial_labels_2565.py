"""The exact kernel's coaxial labels agree with each other (momwire#2565).

A bs2 solve aborted the process (SIGABRT) with "exact kernel: graded chunks
from zero": a straight thin wire written as collinear pieces whose rounded
coordinates sit a few nm off one line, and a much fatter wire anywhere in the
deck. The one-radius groups held each pair to tol·a of its own radius and the
lines to tol·max(a) over the whole deck, so the fat wire made the pieces one
line but several groups; their equal-radius pairs then reached the two-radius
kernel, whose graded chunks start at |a1 - a2| = 0, and the throw left an
OpenMP parallel region, which is std::terminate.

Held here:

* the deck solves, through `BSplineSolver` and through the in-process hook
  the bs2 executables' C++ route is built from, each in a subprocess so a
  regression is a failed test and not a dead worker; the two routes agree;
* the groups split the lines by radius: no group straddles two lines, equal
  radii on one line share a group, so no cross job pairs equal radii; on one
  radius the groups are `_ek_axis_groups_coaxial`'s, to the bit;
* the vectorised passes are the one-segment-at-a-time rule the C++ twin
  (`razor::coaxial_labels`) runs, over decks nudged across every tolerance;
* a fat wire off the line does not change a thin wire's labels;
* a kernel's throw inside a parallel evaluation region reaches Python as a
  RuntimeError, for the two-radius Galerkin rows (bs2) and point rows
  (razor2p), at one and at four threads. The throw is the real one: two
  touching equal-radius segments under different labels, the state the
  labels now exclude, handed to the row classes directly.

Why the rounded deck is not held to the exact deck's Zin: rounding moves it
even with the exact kernel off (1.6e-8 relative at 8 decimals), and with it
on, pieces whose axes sit further apart than tol·a (1e-6 of the radius, here
0.6 nm against offsets up to 77 nm) are not coaxial under either rule, so
the pieces take the fill's kernel between them: 4.0e-4 relative, the same
with and without the fat wire. At 11 decimals the offsets are under tol·a
and the two agree to 1.9e-11 (`test_pieces_within_tolerance_agree_with_the_
exact_wire`).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire import _exact_kernel_seam as SEAM
from momwire._bspline_kernels import (
    _ek_axis_groups_coaxial,
    _ek_coaxial_group_labels,
    _ek_coaxial_line_labels,
)

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
WAVELENGTH = 21.4  # 14 MHz
THIN, FAT = 0.000625, 0.03


def deck(decimals=8, fat=True):
    """Invented: a 10.2 m slanted dipole in 13 graded collinear pieces (finer
    toward the ends), its joints rounded to `decimals`, fed at the middle
    piece; with `fat`, a 1 m wire of 30 mm radius 30 m away."""
    d = np.array([0.3, 0.5, 0.8])
    d /= np.linalg.norm(d)
    p0 = np.array([0.1234567891, -0.2345678912, 5.3456789123])
    w = np.geomspace(1.0, 2.0, 7)
    w = np.concatenate([w[::-1], w[1:]])
    cuts = np.concatenate([[0.0], np.cumsum(w) / np.sum(w) * 10.2])
    pts = p0[None, :] + cuts[:, None] * d[None, :]
    if decimals is not None:
        pts = np.round(pts, decimals)
    wires = [np.array([pts[i], pts[i + 1]]) for i in range(13)]
    nseg = [[3]] * 13
    radius = [THIN] * 13
    if fat:
        q = np.array([30.0, 0.0, 5.0])
        wires.append(np.array([q, q + np.array([0.0, 0.0, 1.0])]))
        nseg.append([20])
        radius.append(FAT)
    return dict(
        wires=wires,
        n_per_edge_per_wire=nseg,
        wire_radius=radius,
        junctions=[[(i, "end"), (i + 1, "start")] for i in range(12)],
        feeds=[(6, 0.5 * float(np.linalg.norm(pts[7] - pts[6])), 1.0)],
    )


def nec_text(decimals=8):
    """`deck(decimals)` as a NEC card deck (the executables' input)."""
    dk = deck(decimals)
    lines = ["CM momwire#2565 invented: 13 graded collinear pieces, rounded", "CE"]
    for i, (w, n, a) in enumerate(
        zip(dk["wires"], dk["n_per_edge_per_wire"], dk["wire_radius"], strict=True)
    ):
        coords = ",".join(repr(float(x)) for x in (*w[0], *w[1]))
        lines.append(f"GW {i + 1},{n[0]},{coords},{a}")
    lines += ["GE 0", "FR 0,1,0,0,14.0", "EX 0,7,2,0,1.,0.", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def zin(decimals=8, fat=True):
    from momwire import BSplineSolver

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wavelength=WAVELENGTH, exact_kernel=True, **deck(decimals, fat)
        )
        return complex(np.asarray(s.compute_impedance()[0]).ravel()[0])


def _geometry(decimals=8, fat=True):
    from momwire import BSplineSolver

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = BSplineSolver(
            wavelength=WAVELENGTH, exact_kernel=True, **deck(decimals, fat)
        )
    g = s._build_geometry()
    return g["seg_l"], g["seg_r"], g["tangents"], np.asarray(s._seg_radius(g))


def _child(body):
    """Run `body` in a fresh interpreter with this module as `T`; an abort
    there is a nonzero return code here."""
    code = textwrap.dedent(
        f"""
        import importlib.util
        spec = importlib.util.spec_from_file_location("t2565", {str(HERE)!r})
        T = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(T)
        """
    ) + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=ROOT,
    )


def _last_line(proc):
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    return proc.stdout.strip().splitlines()[-1]


# ---- the deck solves ----------------------------------------------------------


def test_rounded_pieces_beside_a_fat_wire_solve_on_bs2():
    z = complex(_last_line(_child("print(repr(T.zin(8)))")))
    assert np.isfinite(z.real) and np.isfinite(z.imag)
    # The fat wire is not on the pieces' line, so the pieces' labels are the
    # ones they take without it, and the two solves differ by the coupling
    # to a wire 30 m away alone.
    z_alone = zin(8, fat=False)
    assert abs(z - z_alone) / abs(z_alone) < 1e-4


def test_pieces_within_tolerance_agree_with_the_exact_wire():
    z_exact = zin(None)
    z_round = zin(11)
    assert abs(z_round - z_exact) / abs(z_exact) < 1e-9


def test_the_executables_route_solves_as_python():
    proc = _child(
        """
        import importlib.util, warnings
        import numpy as np
        from momwire import _accel, _features
        acc = _accel.acc
        if acc is None or not hasattr(acc, "bspline_nec4_printout"):
            print("SKIP no bspline_nec4_printout hook"); raise SystemExit(0)
        spec = importlib.util.spec_from_file_location(
            "rc2565", T.ROOT / "scripts" / "core_split" / "nec4_run_compare.py")
        rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
        try:
            blas = rc.blas_addresses("bs2")
        except (IndexError, AttributeError, OSError):
            print("SKIP no bundled OpenBLAS"); raise SystemExit(0)
        text = T.nec_text(8)
        _py, py_solves = rc.py_arrays(text)
        version, variant, overlay = rc.pc.stamp()
        tail = _features.stamp(solver=_features.basis_solver("bs2"))
        marker = " ".join(p for p in (overlay, tail) if p)
        ok, out, cx_solves = acc.bspline_nec4_printout(
            text.encode("latin-1"), blas, version, variant, marker, arrays=True)
        assert ok, out
        zp = np.asarray(py_solves[0][0], dtype=complex)
        zc = np.asarray(cx_solves[0][0], dtype=complex)
        print(float(np.max(np.abs(zp - zc)) / np.max(np.abs(zp))))
        """
    )
    line = _last_line(proc)
    if line.startswith("SKIP"):
        pytest.skip(line[5:])
    # the exe == Python tolerance of the bend route's tests
    assert float(line) < 1e-12, line


# ---- the labels ---------------------------------------------------------------


def _invariants(seg_l, seg_r, tangents, seg_a):
    labels, _groups = SEAM.coaxial_groups(seg_l, seg_r, tangents, seg_a)
    line = _ek_coaxial_line_labels(seg_l, seg_r, tangents, seg_a)
    for g in np.unique(labels):
        assert np.unique(line[labels == g]).size == 1, "a group straddles two lines"
    for ln in np.unique(line):
        S = np.flatnonzero(line == ln)
        for a in np.unique(seg_a[S]):
            assert np.unique(labels[S][seg_a[S] == a]).size == 1, "equal radii split"
    for S, lab in SEAM.coaxial_lines(seg_l, seg_r, tangents, seg_a, labels):
        a = seg_a[S]
        cross = lab[:, None] != lab[None, :]
        assert not np.any(cross & (a[:, None] == a[None, :])), (
            "an equal-radius cross pair"
        )
    return labels, line


def test_the_repro_labels_cannot_disagree():
    labels, line = _invariants(*_geometry(8))
    seg_a = _geometry(8)[3]
    thin = seg_a == THIN
    # the pieces' axes are up to 77 nm apart, over tol·a = 0.6 nm: they are
    # off-axis under both rules, and so no line carries a radius step
    assert np.unique(labels[thin]).size > 1
    assert np.array_equal(labels, line)


def test_a_fat_wire_off_the_line_leaves_the_thin_labels_alone():
    with_fat = _geometry(8, fat=True)
    alone = _geometry(8, fat=False)
    n = alone[3].size
    lab_fat, _ = SEAM.coaxial_groups(*with_fat)
    lab_alone, _ = SEAM.coaxial_groups(*alone)
    assert np.array_equal(lab_fat[:n], lab_alone)


def _ref(seg_l, seg_r, tangents, seg_a, tol=1e-6):
    """`razor::coaxial_labels`' loop, one segment at a time against the
    representatives in creation order."""
    c = 0.5 * (np.asarray(seg_l) + np.asarray(seg_r))
    n = c.shape[0]
    line, reps = np.full(n, -1), []
    for i in range(n):
        t = tangents[i]
        for g, r in enumerate(reps):
            d = c[i] - c[r]
            perp = d - ((d[0] * t[0] + d[1] * t[1]) + d[2] * t[2]) * t
            tt = (tangents[r][0] * t[0] + tangents[r][1] * t[1]) + tangents[r][2] * t[2]
            if abs(tt) >= 1.0 - tol and np.sqrt(
                (perp[0] ** 2 + perp[1] ** 2) + perp[2] ** 2
            ) <= tol * max(seg_a[i], seg_a[r]):
                line[i] = g
                break
        else:
            line[i] = len(reps)
            reps.append(i)
    labels, grp = np.full(n, -1), []
    for i in range(n):
        for g, r in enumerate(grp):
            if line[i] == line[r] and abs(seg_a[i] / seg_a[r] - 1.0) <= tol:
                labels[i] = g
                break
        else:
            labels[i] = len(grp)
            grp.append(i)
    return labels, line


def _nudged(seed, radii):
    """Segments on a few lines, nudged across the 1e-6 tolerances (direction,
    axis offset against both the thin and the fat radius, and radius where
    there is more than one) in a random order, so first-match order
    matters. A single radius stays exact: that is the deck on which the
    labels must be `_ek_axis_groups_coaxial`'s, and radii within tol of each
    other are a second radius for that rule's first match."""
    rng = np.random.default_rng(seed)
    base_t = rng.normal(size=(4, 3))
    base_t /= np.linalg.norm(base_t, axis=1)[:, None]
    base_p = rng.normal(size=(4, 3))
    n = 300
    k = rng.integers(0, 4, n)
    s = rng.uniform(-1.0, 1.0, n)
    t = base_t[k] + rng.normal(scale=1.5e-3, size=(n, 3)) * rng.integers(0, 2, (n, 1))
    t /= np.linalg.norm(t, axis=1)[:, None]
    nudge = [0.0, 0.5e-6, 2e-6] if len(radii) > 1 else [0.0]
    a = rng.choice(radii, n) * (1.0 + rng.choice(nudge, n))
    off = (
        rng.normal(size=(n, 3))
        * np.max(radii)
        * rng.choice([0.0, 1e-9, 0.5e-6 * min(radii) / max(radii), 0.5e-6, 2e-6], n)[
            :, None
        ]
    )
    p0 = base_p[k] + s[:, None] * base_t[k] + off
    return p0, p0 + 0.02 * t, t, a


@pytest.mark.parametrize("radii", [(0.01,), (0.001, 0.03), (0.0005, 0.002, 0.03)])
def test_the_passes_are_the_one_segment_rule(radii):
    seg_l, seg_r, tangents, seg_a = _nudged(2565, radii)
    line = _ek_coaxial_line_labels(seg_l, seg_r, tangents, seg_a)
    labels = _ek_coaxial_group_labels(line, seg_a)
    ref_labels, ref_line = _ref(seg_l, seg_r, tangents, seg_a)
    assert np.array_equal(line, ref_line)
    assert np.array_equal(labels, ref_labels)
    _invariants(seg_l, seg_r, tangents, seg_a)
    assert np.unique(labels).size > 4
    if len(radii) == 1:
        # one radius: the rule every other route used, to the bit
        assert np.array_equal(
            labels, _ek_axis_groups_coaxial(seg_l, seg_r, tangents, seg_a)
        )
        assert np.array_equal(line, labels)


# ---- a kernel's throw reaches Python -----------------------------------------

_THROW = """
import numpy as np
from momwire import _exact_kernel as EK
k = 2 * np.pi / 21.4
x0 = np.array([0.0, 0.1, 0.2, 0.3]); h = np.full(4, 0.1); sgn = np.ones(4)
a = np.full(4, 1e-3); lab = np.array([0, 0, 1, 1])
try:
    if {kind!r} == "galerkin":
        if not EK._HAVE_COAXIAL_CROSS_ACCEL:
            print("SKIP no accelerator"); raise SystemExit(0)
        EK.CoaxialCrossRowsAccel(x0, sgn, h, a, lab, k, 3, n_threads={nt}).rows(0, 4)
    else:
        if not EK._HAVE_POINT_CROSS_ACCEL:
            print("SKIP no accelerator"); raise SystemExit(0)
        EK.PointCrossRowsAccel(x0, sgn, h, a, lab, k, 2, n_threads={nt}).rows(
            np.array([0.1, 0.15, 0.2]), np.full(3, 1e-3), np.array([0, 0, 1]))
    print("no exception")
except RuntimeError as e:
    print("RuntimeError", e)
"""


@pytest.mark.parametrize("nt", [1, 4])
@pytest.mark.parametrize("kind", ["galerkin", "point"])
def test_a_throw_in_a_parallel_region_reaches_python(kind, nt):
    line = _last_line(_child(_THROW.format(kind=kind, nt=nt)))
    if line.startswith("SKIP"):
        pytest.skip(line[5:])
    assert line == "RuntimeError exact kernel: graded chunks from zero", line
