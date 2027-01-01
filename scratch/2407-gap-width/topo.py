# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The table's D against the measured one, feed by feed."""

import sys
import numpy as np
from canonical import offset
from lab import drawn, point, radius, unit, EPS0, C0
import functools


@functools.lru_cache(None)
def tab(ha, g, kind):
    return offset(ha, (g,), kind, N=128, P=1500 if ha < 50 else 6000)[0]


def L(*p):
    return np.array(p, float)


def decks(a, h):
    """name -> deck, site, kind, h each at the feed. lambda = 1, segments h."""
    n = max(4, round(0.24 / h))
    H = n * h
    st = lambda m: L((0, -m * h, 0), (0, m * h, 0))
    o = {}
    o["straight centre"] = (
        dict(wires=[L((0, 0, 0), (0, (2 * n + 1) * h, 0))], n=[[2 * n + 1]]),
        (0, (n + 0.5) * h),
        "centre",
    )
    o["straight knot"] = (
        dict(wires=[L((0, 0, 0), (0, 2 * n * h, 0))], n=[[2 * n]]),
        (0, n * h),
        "knot",
    )
    # fed segment next to an open end, 2nd, 3rd segment
    o["2nd segment from an end"] = (
        dict(wires=[L((0, 0, 0), (0, 2 * n * h, 0))], n=[[2 * n]]),
        (0, 1.5 * h),
        "centre",
    )
    # 90 and 45 degree bend, feed on the segment beside it
    for ang in (90, 135):
        t = np.radians(ang)
        q = (np.sin(t) * n * h, n * h + (-np.cos(t)) * n * h * -1 * -1, 0)
        q = (np.sin(t) * n * h, n * h + np.cos(t) * n * h, 0)
        d = dict(wires=[L((0, 0, 0), (0, n * h, 0), q)], n=[[n, n]])
        o[f"bend {ang}: segment beside it"] = (d, (0, (n - 0.5) * h), "centre")
        o[f"bend {ang}: 2nd segment"] = (d, (0, (n - 1.5) * h), "centre")
        o[f"bend {ang}: on the bend knot"] = (d, (0, n * h), "knot")
    # collinear junction of two wires, feed on the segment beside it
    d = dict(
        wires=[L((0, 0, 0), (0, n * h, 0)), L((0, n * h, 0), (0, 2 * n * h, 0))],
        n=[[n], [n]],
        junctions=[[(0, "end"), (1, "start")]],
    )
    o["collinear joint: segment beside it"] = (d, (0, (n - 0.5) * h), "centre")
    o["collinear joint: node gap"] = (d, (1, "start"), "knot")
    # one-segment feed wire between two wires (C0 at both its ends)
    d = dict(
        wires=[
            L((0, 0, 0), (0, n * h, 0)),
            L((0, n * h, 0), (0, (n + 1) * h, 0)),
            L((0, (n + 1) * h, 0), (0, (2 * n + 1) * h, 0)),
        ],
        n=[[n], [1], [n]],
        junctions=[[(0, "end"), (1, "start")], [(1, "end"), (2, "start")]],
    )
    o["one-segment feed wire"] = (d, (1, 0.5 * h), "centre")
    # the same, its neighbours at right angles (a hairpin / loop corner)
    d = dict(
        wires=[
            L((n * h, 0, 0), (0, 0, 0)),
            L((0, 0, 0), (0, h, 0)),
            L((0, h, 0), (-n * h, h, 0)),
        ],
        n=[[n], [1], [n]],
        junctions=[[(0, "end"), (1, "start")], [(1, "end"), (2, "start")]],
    )
    o["one-segment wire, both ends bent"] = (d, (1, 0.5 * h), "centre")
    # radius step x2 and x4 at a joint
    for r in (2, 4):
        d = dict(
            wires=[L((0, 0, 0), (0, n * h, 0)), L((0, n * h, 0), (0, 2 * n * h, 0))],
            n=[[n], [n]],
            junctions=[[(0, "end"), (1, "start")]],
            a=[a, a * r],
        )
        o[f"radius step x{r}: thin side"] = (d, (0, (n - 0.5) * h), "centre")
        o[f"radius step x{r}: node gap, thin named"] = (
            dict(d, flip=1),
            (0, "end"),
            "knot",
        )
    # three-wire joint
    d = dict(
        wires=[
            L((0, 0, 0), (0, n * h, 0)),
            L((0, n * h, 0), (0, 2 * n * h, 0)),
            L((0, n * h, 0), (n * h, n * h, 0)),
        ],
        n=[[n], [n], [n]],
        junctions=[[(0, "end"), (1, "start"), (2, "start")]],
    )
    o["3-wire joint: segment beside it"] = (d, (0, (n - 0.5) * h), "centre")
    o["3-wire joint: node gap"] = (d, (0, "end"), "knot")
    # stepped mesh: the fed segment's neighbours 3x longer / shorter
    o["neighbours 3x longer"] = (
        dict(
            wires=[
                L(
                    (0, 0, 0),
                    (0, n * h, 0),
                    (0, (n + 1) * h, 0),
                    (0, (2 * n + 1) * h, 0),
                )
            ],
            n=[[max(1, round(n / 3)), 1, max(1, round(n / 3))]],
        ),
        (0, (n + 0.5) * h),
        "centre",
    )
    o["neighbours 3x shorter"] = (
        dict(
            wires=[
                L(
                    (0, 0, 0),
                    (0, n * h, 0),
                    (0, (n + 1) * h, 0),
                    (0, (2 * n + 1) * h, 0),
                )
            ],
            n=[[3 * n, 1, 3 * n]],
        ),
        (0, (n + 0.5) * h),
        "centre",
    )
    # over ground, 2 segments' height; parallel wire 4a away
    o["parallel wire 6a away"] = (
        dict(
            wires=[
                L((0, 0, 0), (0, (2 * n + 1) * h, 0)),
                L((6 * a, 0, 0), (6 * a, (2 * n + 1) * h, 0)),
            ],
            n=[[2 * n + 1], [2 * n + 1]],
        ),
        (0, (n + 0.5) * h),
        "centre",
    )
    # base feed on PEC
    o["PEC base: 1st segment"] = (
        dict(wires=[L((0, 0, 0), (0, 0, n * h))], n=[[n]], pec=True, base=1),
        (0, 0.5 * h),
        "centre",
    )
    return o


if __name__ == "__main__":
    print(
        "D measured, table, residual in units of 4jwea; and |dZ/Z| % before and after the correction, g = 2a"
    )
    for ha, a in (
        (0.7, 1e-2),
        (2.3, 3e-3),
        (7.6, 2e-3),
        (23, 1e-3),
        (115, 2e-4),
        (600, 4e-5),
    ):
        h = ha * a
        for name, (d, site, kind) in decks(a, h).items():
            if len(sys.argv) > 1 and sys.argv[1] not in name:
                continue
            d = dict(d)
            d.setdefault("a", a)
            if sum(map(sum, d["n"])) > 260:
                continue
            try:
                g = 2 * a
                yp = point(d, site)
                yg = (
                    drawn(d, site, g, one_sided=bool(d.get("base")))
                    if not d.get("base")
                    else drawn(d, (0, "start"), g)
                )
                u = unit(d, site[0]) * (2 if d.get("base") else 1)
                D = (yp - yg) / u
                T = tab(ha, 2.0, kind)
                yc = yp - u * T
                print(
                    f"h/a {ha:6.1f} {name:40s} D {D.real:7.3f}{D.imag:+7.3f}j tab {T:7.3f} resid {D.real - T:+7.3f}  err {100 * abs(yg / yp - 1):6.2f} -> {100 * abs(yg / yc - 1):6.2f} %",
                    flush=True,
                )
            except Exception as e:
                print(f"h/a {ha} {name}: {type(e).__name__} {str(e)[:110]}", flush=True)
