# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Candidate (B): the source spread over g in the basis. D against a drawn gap
on the same mesh (units 4jwea), straight dipole, feed at a segment centre:
  point        the break as it is (feed_break)
  rhs          uncut spline, drive = mean of the basis over g (box)
  pair C1      the fed segment cut at +-g/2, field uniform on the middle piece
  pair C0      the same with the basis broken at +-g/2
  graded 2     B3: middle piece cut in 2, pieces doubling outward
n+ = unknowns added. g = 2a."""

import numpy as np
import math
from lab import solver, unit, drawn, point


def L(*p):
    return np.array(p, float)


def y(sv, v):
    v = np.asarray(v)
    return v @ sv.compute_y_matrix() @ v


print(
    " h/a   ",
    "  ".join(f"{s:>12s}" for s in ("point", "rhs", "pair C1", "pair C0", "graded 2"))
    + "   n+ graded",
)
for ha, a in (
    (0.7, 1e-2),
    (2.3, 3e-3),
    (4, 3e-3),
    (7.6, 2e-3),
    (23, 1e-3),
    (115, 2e-4),
    (600, 4e-5),
):
    h = ha * a
    n = max(4, round(0.24 / h))
    g = 2 * a
    s = (n + 0.5) * h
    d = dict(wires=[L((0, 0, 0), (0, (2 * n + 1) * h, 0))], n=[[2 * n + 1]], a=a)
    u = unit(d, 0)
    yg = drawn(d, (0, s), g)
    D = lambda q: ((q - yg) / u).real
    out = [D(point(d, (0, s)))]
    # rhs only: many point feeds over the gap on the uncut spline = box average
    k = 40
    f = [(0, s - g / 2 + (i + 0.5) * g / k, 1 / k) for i in range(k)]
    out.append(
        D(y(solver(d, feeds=f, feed_break=False, exact_kernel=True), [1 / k] * k))
    )
    ext = 0
    if g < h:
        w = L(
            (0, 0, 0),
            (0, n * h, 0),
            (0, s - g / 2, 0),
            (0, s + g / 2, 0),
            (0, (n + 1) * h, 0),
            (0, (2 * n + 1) * h, 0),
        )
        out.append(
            D(
                y(
                    solver(
                        d,
                        wires=[w],
                        n=[[n, 1, 1, 1, n]],
                        feeds=[(0, s, 1.0)],
                        feed_model="segment",
                        feed_break=False,
                        exact_kernel=True,
                    ),
                    [1.0],
                )
            )
        )
        ww = [w[:3], w[2:4], w[3:]]
        out.append(
            D(
                y(
                    solver(
                        dict(
                            d,
                            junctions=[
                                [(0, "end"), (1, "start")],
                                [(1, "end"), (2, "start")],
                            ],
                        ),
                        wires=ww,
                        n=[[n, 1], [1], [1, n]],
                        feeds=[(1, g / 2, 1.0)],
                        feed_model="segment",
                        feed_break=False,
                        exact_kernel=True,
                    ),
                    [1.0],
                )
            )
        )
        out.append(D(drawn(d, (0, s), g, k=2, per=1)))
        hh = g / 2
        used = 0
        c = 0
        while hh * 2 < h and used + 2 * hh < (h - g) / 2:
            hh *= 2
            used += hh
            c += 1
        ext = 2 * (c + 1) + 1
    print(f"{ha:6.1f} ", "  ".join(f"{x:12.3f}" for x in out), f"  {ext}", flush=True)
