# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The feed offset on any drawing: a point port against a DRAWN gap on the same
mesh, refined only round the feed, so what is left is the feed model's error.

deck = dict(wires=[pts], n=[[counts]], a=radius or [radii], junctions, pec /
soil, f). site = (wire, arclength). D = (Y_point - Y_gap) / (4 j w eps a).
"""

import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from momwire.bspline import BSplineSolver  # noqa: E402

warnings.simplefilter("ignore")
C0 = 299792458.0
EPS0 = 8.8541878188e-12


def ground(d):
    if d.get("pec"):
        return dict(ground_z=0.0)
    if d.get("soil"):
        return dict(ground_z=0.0, ground_eps=d["soil"], ground_model="sommerfeld")
    return {}


def solver(d, **kw):
    w = [np.asarray(p, float) for p in kw.pop("wires", d["wires"])]
    opt = dict(
        wires=w,
        n_per_edge_per_wire=kw.pop("n", d["n"]),
        junctions=d.get("junctions"),
        wavelength=C0 / d.get("f", C0),
        wire_radius=d["a"],
        exact_kernel="auto",
        **ground(d),
    )
    opt.update(kw)
    return BSplineSolver(**opt)


def radius(d, w):
    return d["a"] if np.isscalar(d["a"]) else d["a"][w]


def unit(d, w, er=1.0):
    om = 2 * math.pi * d.get("f", C0)
    if d.get("soil") and np.asarray(d["wires"][w], float)[:, 2].max() < 0:
        er = d["soil"][0] - 1j * d["soil"][1] / (om * EPS0)
    return 4j * om * EPS0 * er * radius(d, w)


def point(d, site, brk=True, **kw):
    """Y of the point port at site = (wire, arclength), or a node gap
    (wire, "start" | "end")."""
    w, s = site
    if isinstance(s, str):
        sv = solver(d, node_gaps=[(w, s, 1.0)], feeds=[], feed_break=brk, **kw)
    else:
        sv = solver(d, feeds=[(w, s, 1.0)], feed_break=brk, **kw)
    y = sv.compute_y_matrix()[0, 0]
    nb = sum(len(v) for v in sv._feed_break_sites(sv._build_geometry()).values())
    if not isinstance(s, str) and brk:
        assert nb >= 1, "not broken"
    return y


def drawn(d, site, g, k=9, per=5, ratio=2.0, one_sided=False, **kw):
    """Y of a uniform field over a gap g at the site. Centred on it, or with a
    node gap / one_sided the first g of the named wire end."""
    w, s = site
    P = np.asarray(d["wires"][w], float)
    E = np.sqrt((np.diff(P, axis=0) ** 2).sum(1))
    cum = np.concatenate([[0], np.cumsum(E)])
    L = cum[-1]
    t = np.concatenate(
        [cum[i] + E[i] * np.arange(c) / c for i, c in enumerate(d["n"][w])] + [[L]]
    )
    if s == "start":
        lo, hi = 0.0, g
    elif s == "end":
        lo, hi = L - g, L
    elif one_sided:
        lo, hi = s, s + g
    else:
        lo, hi = s - g / 2, s + g / 2
    assert lo > -1e-12 and hi < L + 1e-12, "gap off the wire"
    lo, hi = max(lo, 0.0), min(hi, L)
    # the refined region: whole caller segments holding the gap with room
    eps = 1e-9 * L
    i0 = int(np.searchsorted(t, lo - eps, side="right") - 1)
    i1 = int(np.searchsorted(t, hi + eps, side="left"))
    i0, i1 = max(i0, 0), min(i1, len(t) - 1)
    h = (t[i1] - t[i0]) / (i1 - i0)
    while lo - t[i0] < 0.3 * min(h, g) and i0 > 0 and lo - t[i0] > eps:
        i0 -= 1
    while t[i1] - hi < 0.3 * min(h, g) and i1 < len(t) - 1 and t[i1] - hi > eps:
        i1 += 1
    x0, x1 = t[i0], t[i1]
    corners = [c for c in cum[1:-1]]

    def side(length):  # sizes outward from the gap
        out, hh, used = [], g / k, 0.0
        while hh * ratio < h and used + per * hh * ratio < length:
            hh *= ratio
            out.append((per * hh, per))
            used += per * hh
        rest = length - used
        if rest > eps:
            out.append((rest, max(1, math.ceil(rest / min(h, 2 * hh) - 1e-9))))
        return out

    marks = []  # (arclength, count of the run ending there)
    prev = 0.0
    for c, n in zip(cum[1:], d["n"][w], strict=True):  # outside, edge by edge
        hh = (c - prev) / n
        for a_, b_ in ((prev, min(c, x0)), (max(prev, x1), c)):
            if b_ - a_ > eps:
                marks.append((b_, round((b_ - a_) / hh)))
        prev = c
    x = x0
    for ln, n in side(lo - x0)[::-1]:
        x += ln
        marks.append((x, n))
    feeds_cells = []
    # the gap, split at any corner inside it
    cuts = [lo] + [c for c in corners if lo + eps < c < hi - eps] + [hi]
    for a_, b_ in zip(cuts[:-1], cuts[1:], strict=True):
        n = max(1, round(k * (b_ - a_) / g))
        marks.append((b_, n))
        for j in range(n):
            feeds_cells.append((a_ + (j + 0.5) * (b_ - a_) / n, (b_ - a_) / n / g))
    x = hi
    for ln, n in side(x1 - hi):
        x += ln
        marks.append((x, n))
    marks.sort()
    # a corner inside a graded run: split the run there
    out, prev = [], 0.0
    for m, n in marks:
        cs = [c for c in corners if prev + eps < c < m - eps]
        p = prev
        for c in [*cs, m]:
            out.append((c, max(1, math.ceil(n * (c - p) / (m - prev) - 1e-9))))
            p = c
        prev = m

    def at(x):
        i = int(np.clip(np.searchsorted(cum, x, side="right") - 1, 0, len(E) - 1))
        return P[i] + (x - cum[i]) / E[i] * (P[i + 1] - P[i])

    wires = list(d["wires"])
    ns = list(d["n"])
    wires[w] = np.array([P[0]] + [at(m) for m, _ in out[:-1]] + [P[-1]])
    ns[w] = [n for _, n in out]
    sv = solver(
        d,
        wires=wires,
        n=ns,
        feeds=[(w, x, v) for x, v in feeds_cells],
        feed_model="segment",
        feed_break=False,
        exact_kernel=True,
        **kw,
    )
    v = np.array([v for _, v in feeds_cells])
    return v @ sv.compute_y_matrix() @ v
