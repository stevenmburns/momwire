# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Two near feeds, loads and TL ends as ports, currents along the wire, a
frequency sweep. Reference: drawn 2-radius gaps, x3-refined (drawnref.py)."""

import drawnref as D

D.install()
import numpy as np
from momwire.bspline import BSplineSolver as B

C0 = 299792458.0


def mk(mode, ports, n=21, m=1, a=3e-3, L=0.48, V=None, f=C0, **kw):
    opt = {
        "today": dict(feed_break=False),
        "break": dict(feed_break=True),
        "gap": dict(feed_gap=True),
    }[mode]
    V = V or [1.0] + [0.0] * (len(ports) - 1)
    return B(
        wires=[np.array([(0, 0, 0), (0, L, 0)], float)],
        n_per_edge_per_wire=[[n * m]],
        feeds=[(0, (p + 0.5) * L / n, v) for p, v in zip(ports, V)],
        wavelength=C0 / f,
        wire_radius=a,
        exact_kernel="auto",
        **opt,
        **kw,
    )


def red(Y, ZL):  # load each port past the first
    A = np.linalg.inv(np.linalg.inv(Y[1:, 1:]) + np.diag(ZL)) if 0 else None
    k = len(ZL)
    M = np.eye(k) + np.diag(ZL) @ Y[1:, 1:]  # V=-ZL I, I=Y V
    V = -np.linalg.solve(M, np.diag(ZL) @ Y[1:, 0])
    return 1 / (Y[0, 0] + Y[0, 1:] @ V)


e = lambda z, r: 100 * abs(z - r) / abs(r)
print(
    "A. loaded dipoles and near feeds, |dZ|/|Z| % of Zin: today, break, gap. Ports stay in place as the mesh refines"
)
cases = [
    ("coils 20+800j at 1/4, 3/4", (10, 5, 15), [20 + 800j] * 2, 0.3),
    ("traps 20 kohm at 1/4, 3/4", (10, 5, 15), [2e4] * 2, 0.94),
    ("trap (L||C) 30-3000j", (10, 5, 15), [30 - 3000j] * 2, 0.94),
    ("50 ohm on the next segment", (10, 11), [50.0], 0.48),
    ("3 kohm on the next segment", (10, 11), [3e3], 0.94),
    ("0 V next segment", (10, 11), [0.0], 0.94),
    ("0 V, 2 segments away", (10, 12), [0.0], 0.94),
]
for a in (2e-4, 3e-3, 1e-2):
    for name, p, ZL, L in cases:
        ref = None
        out = []
        for m in (1, 3, 9):
            row = []
            for mo in ("today", "break", "gap"):
                if mo == "today" and m == 1:
                    D.BUILT.clear()
                    s = mk("break", p, m=1, a=a, L=L)
                    try:
                        ref = red(D.drawn_y(D.BUILT[0], 2.0, 4), ZL)
                    except D.Skip as ex:
                        ref = None
                        why = str(ex)
                row.append(red(mk(mo, p, m=m, a=a, L=L).compute_y_matrix(), ZL))
            out.append(row)
        h = L / 21 / a
        print(
            f"a={a:<6g} h/a {h:6.1f} {name:28s} "
            + (
                "ref "
                + f"{ref:.1f}  "
                + "   ".join(
                    f"x{m} " + " ".join(f"{e(z, ref):6.2f}" for z in r)
                    for m, r in zip((1, 3, 9), out)
                )
                if ref
                else "no reference: "
                + why
                + "  gap Z "
                + " ".join(f"{r[2]:.1f}" for r in out)
            ),
            flush=True,
        )
print("B. coupling: max |dY_ij|/|Y_11| %, two ports one segment apart")
for a in (2e-4, 3e-3, 1e-2):
    D.BUILT.clear()
    s = mk("break", (10, 11), a=a, L=0.94)
    try:
        R = D.drawn_y(D.BUILT[0], 2.0, 4)
    except D.Skip as ex:
        print(a, ex)
        continue
    for mo in ("today", "break", "gap"):
        Y = mk(mo, (10, 11), a=a, L=0.94).compute_y_matrix()
        print(
            f"a={a} h/a {0.94 / 21 / a:.1f} {mo:6s} dY11 {100 * abs(Y[0, 0] - R[0, 0]) / abs(R[0, 0]):.2f} dY12 {100 * abs(Y[0, 1] - R[0, 1]) / abs(R[0, 0]):.2f}"
        )
print(
    "C. current along the wire for 1 V at the feed, max |dI|/max|I| % over knots farther than d from the feed, against the drawn gap on a x3 mesh"
)
for a, L in ((2e-4, 0.48), (3e-3, 0.48), (1e-2, 0.48), (3e-3, 0.94)):
    n = 21
    h = L / n

    def cur(s):
        z, c = s.compute_impedance()
        pos, I = None, None
        g = s._build_geometry()
        K = s.currents_at_knots(c)
        return 1 / z if np.ndim(z) == 0 else None, K

    D.BUILT.clear()
    s = mk("break", (10,), a=a, L=L)
    D.drawn_y(D.BUILT[0], 2.0, 1)
    # a drawn reference solver of our own: 7 cells over the gap, x9 mesh near it
    from common import graded

    pts, ns, ge, lo = graded(
        np.array([(0, 0, 0), (0, L, 0)], float), L / 2, 2 * a, 7, h / 3
    )
    r = B(
        wires=[pts],
        n_per_edge_per_wire=[ns],
        feeds=[(0, lo + (i + 0.5) * 2 * a / 7, 1 / 7) for i in range(7)],
        wavelength=1.0,
        wire_radius=a,
        feed_model="segment",
        feed_break=False,
        exact_kernel=True,
    )
    _, c = r.compute_impedance()
    rk = np.asarray(r.currents_at_knots(c)[0])
    ra = np.concatenate(
        [[0]]
        + [
            np.linspace(x0, x1, k + 1)[1:]
            for x0, x1, k in zip(
                np.linalg.norm(pts[:-1] - pts[0], axis=1),
                np.linalg.norm(pts[1:] - pts[0], axis=1),
                ns,
            )
        ]
    )
    xs = np.arange(n + 1) * h
    from scipy.interpolate import CubicSpline

    u = np.concatenate([[True], np.diff(ra) > 1e-12])
    Ir = CubicSpline(ra[u], rk[u])(xs)
    for mo in ("today", "break", "gap"):
        s = mk(mo, (10,), a=a, L=L)
        z, c = s.compute_impedance()
        I = np.asarray(s.currents_at_knots(c)[0])
        d = abs(xs - L / 2)
        print(
            f"a={a} L={L} h/a {h / a:5.1f} {mo:6s} Iport err {100 * abs(1 / z - r_y) / abs(r_y) if (r_y := (lambda Y: np.ones(7) @ Y @ np.ones(7) / 49)(r.compute_y_matrix())) else 0:5.2f}  "
            + "  ".join(
                f">{q}h {100 * max(abs(I - Ir)[d > q * h]) / max(abs(Ir)):.2f}"
                for q in (0.4, 1, 2, 4)
            )
        )
print(
    "D. sweep, 0.2 to 2.2 wavelengths/L in 400 steps: largest jump of Z between neighbours over the local trend, and swept == single"
)
for a in (3e-3, 1e-2):
    f = np.linspace(0.42, 2.3, 400) * C0
    k = 2 * np.pi * f / C0
    for mo in ("today", "break", "gap"):
        s = mk(mo, (10,), a=a, L=0.48)
        Z = np.asarray(s.compute_impedance_swept(k))
        Y = 1 / Z
        d2 = abs(Y[2:] - 2 * Y[1:-1] + Y[:-2]) / abs(Y[1:-1])
        one = mk(mo, (10,), a=a, L=0.48, f=f[200]).compute_impedance()[0]
        ys = np.array([p[0, 0] for p in s.compute_y_matrix_swept(k[190:210])])
        print(
            f"a={a} {mo:6s} max second difference {100 * d2.max():.3f} %  swept-single {abs(Z[200] - one) / abs(one):.1e}  Y swept {max(abs(ys - Y[190:210]) / abs(ys)):.1e}"
        )
print(
    "E. mesh ladder, 11..201 segments (odd), dipole .48 a=3e-3 (h/a 14.5 to 0.8): Z and the largest step"
)
for mo in ("today", "break", "gap"):
    Z = np.array(
        [
            mk(mo, ((n - 1) // 2,), n=n, a=3e-3).compute_impedance()[0]
            for n in range(11, 203, 10)
        ]
    )
    print(
        mo,
        " ".join(f"{z:.1f}" for z in Z[::3]),
        f" range past n=51: {100 * abs(Z[4:] - Z[-1]).max() / abs(Z[-1]):.2f} %, largest step {100 * max(abs(np.diff(Z[1:])) / abs(Z[2:])):.2f} %",
    )
