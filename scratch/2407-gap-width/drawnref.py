# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The drawn-gap reference on ANY solver: its own structure rebuilt with each
port a uniform field over g radii, every wire meshed `m` times finer and
graded to the gaps. `install()` records each BSplineSolver's arguments;
`drawn_y(solver, g, m, k)` is the port admittance matrix; `use(g, m)` makes
every solver answer with it, so a deck's whole network algebra runs on it.

A port `feed_break` leaves smooth (a spread load) keeps a segment-wide gap."""

import functools
import math
import numpy as np
from momwire import _port_solution, bspline
from momwire.bspline import BSplineSolver

B = BSplineSolver
ARGS = {}
MODE = [None]
BUILT = []


class Skip(Exception):
    pass


def install():
    init = B.__init__

    @functools.wraps(init)
    def spy(self, *a, **k):
        init(self, *a, **k)
        if not getattr(self, "_is_ref", False) and MODE[0] != "build":
            self._ref_args = dict(k)
            self._ref_pos = a
            BUILT.append(self)

    B.__init__ = spy


def _runs(L, corners, hloc, gaps, m, k):
    """[(end arclength, count)] over one wire."""
    marks = sorted(set([0.0, L, *corners] + [x for g in gaps for x in g[:2]]))
    eps = 1e-9 * L
    marks = [x for i, x in enumerate(marks) if i == 0 or x - marks[i - 1] > eps]
    edge = {round(x / eps): (g[1] - g[0]) / k for g in gaps for x in g[:2]}
    out = []
    for lo, hi in zip(marks[:-1], marks[1:]):
        mid = (lo + hi) / 2
        ln = hi - lo
        if any(g[0] - eps < lo and hi < g[1] + eps for g in gaps):
            g = next(g for g in gaps if g[0] - eps < lo and hi < g[1] + eps)
            out.append((hi, max(1, round(k * ln / (g[1] - g[0])))))
            continue
        h = hloc(mid) / m
        dl, dh = edge.get(round(lo / eps)), edge.get(round(hi / eps))

        def shells(d, room):
            r = []
            u = 0
            while d and d * 2 < h and u + 5 * d * 2 < room:
                d *= 2
                r.append(5 * d)
                u += 5 * d
            return r, u

        nl, ul = shells(dl, ln / 2 if dh else ln)
        nh, uh = shells(dh, ln / 2 if dl else ln)
        x = lo
        for s in nl:
            x += s
            out.append((x, 5))
        rest = hi - uh - x
        d = min(
            [h]
            + [
                v
                for v in (
                    (nl[-1] / 5 * 2 if nl else (2 * dl if dl else h)),
                    (nh[-1] / 5 * 2 if nh else (2 * dh if dh else h)),
                )
            ]
        )
        if rest > eps:
            x += rest
            out.append((x, max(1, math.ceil(rest / d - 1e-6))))
        for s in nh[::-1]:
            x += s
            out.append((x, 5))
    return out


def drawn_y(s, g=2.0, m=1, k=None, cells=7):
    nf = len(s.feeds)
    s._feed_refine_sites()
    broken = getattr(s, "_feed_break_at", {})
    W = [np.asarray(p, float) for p in s.wires_polylines]
    ports = []

    def geo(w):
        E = np.sqrt((np.diff(W[w], axis=0) ** 2).sum(1))
        return E, np.concatenate([[0], np.cumsum(E)])

    def hloc(w, x):
        E, c = geo(w)
        e = int(np.clip(np.searchsorted(c, x, side="right") - 1, 0, len(E) - 1))
        return E[e] / s.n_per_edge_per_wire[w][e]

    for i, (w, arc, _v) in enumerate(s.feeds):
        w = int(w)
        L = geo(w)[1][-1]
        x = L / 2 if arc is None else float(arc)
        a = float(s._radius_per_wire[w])
        gg = g * a
        h = hloc(w, min(x, L * (1 - 1e-12)))
        if i not in broken:
            if min(x, L - x) < 1e-9 * L:
                lo, hi = (0, gg) if x < L / 2 else (L - gg, L)
            else:
                lo, hi = x - h / 2, x + h / 2
        else:
            lo, hi = x - gg / 2, x + gg / 2
        if lo < 0:
            lo, hi = 0, gg
        if hi > L:
            lo, hi = L - gg, L
        if lo < -1e-12:
            raise Skip("gap longer than its wire")
        ports.append((w, lo, hi))
    if s.junction_ports:
        raise Skip("junction port")
    for w, end, _v in s.node_gaps or ():
        w = int(w)
        L = geo(w)[1][-1]
        gg = g * float(s._radius_per_wire[w])
        if gg > L:
            raise Skip("gap longer than its wire")
        ports.append((w, 0, gg, 1) if end == "start" else (w, L - gg, L, -1))
    wires = []
    ns = []
    feeds = []
    V = []
    for w in range(len(W)):
        E, c = geo(w)
        gaps = sorted(
            (p[1], p[2], j, (p[3] if len(p) > 3 else 1))
            for j, p in enumerate(ports)
            if p[0] == w
        )
        for p, q in zip(gaps[:-1], gaps[1:]):
            if q[0] < p[1] - 1e-9 * c[-1]:
                raise Skip("gaps overlap")
        r = _runs(c[-1], list(c[1:-1]), lambda x: hloc(w, x), gaps, m, cells)
        pts = [W[w][0]]
        x0 = 0
        for x, n in r:
            e = int(
                np.clip(
                    np.searchsorted(c, x - 1e-9 * c[-1], side="right") - 1,
                    0,
                    len(E) - 1,
                )
            )
            near = np.argmin(abs(c - x))
            pts.append(
                W[w][near]
                if abs(c[near] - x) < 1e-9 * c[-1]
                else W[w][e] + (x - c[e]) / E[e] * (W[w][e + 1] - W[w][e])
            )
            for g0, g1, j, sg in gaps:
                if g0 - 1e-9 * c[-1] < x0 and x < g1 + 1e-9 * c[-1]:
                    for t in range(n):
                        feeds.append((w, x0 + (t + 0.5) * (x - x0) / n, 0.0))
                        V.append((len(V), j, sg * (x - x0) / n / (g1 - g0)))
            x0 = x
        wires.append(np.array(pts))
        ns.append([n for _, n in r])
    if sum(map(sum, ns)) > 3500:
        raise Skip("reference too large")
    kw = dict(s._ref_args)
    for bad in (
        "feed_loads",
        "feed_gap",
        "feed_gap_radii",
        "node_gaps",
        "feed_arclength",
        "feed_wire_index",
        "nsegs",
        "rotational_symmetry",
        "partial_rotational_symmetry",
        "cancel",
        "wire_labels",
    ):
        kw.pop(bad, None)
    if s._ref_pos:
        raise Skip("positional arguments")
    if s._wire_dedup is not None:
        raise Skip("deduplicated wires")
    lam = s.wavelength if k is None else 2 * math.pi / k
    kw.update(
        wires=wires,
        n_per_edge_per_wire=ns,
        feeds=feeds,
        feed_model="segment",
        feed_break=False,
        wavelength=lam,
        pair_reuse=False,
    )
    old = MODE[0]
    MODE[0] = "build"
    try:
        r = B(**kw)
        Y = r.compute_port_solution().y
    finally:
        MODE[0] = old
    M = np.zeros((len(V), len(ports)))
    for i, j, v in V:
        M[i, j] = v
    return M.T @ Y @ M


def use(g, m):
    MODE[0] = (g, m)
    gp = B._gapped
    pz = B._per_feed_z

    def _gapped(self, y, k=None):
        if isinstance(MODE[0], tuple) and hasattr(self, "_ref_args"):
            return drawn_y(self, *MODE[0], k=k)
        return gp(self, y, k)

    def _pz(self, c, pv, av):
        if isinstance(MODE[0], tuple) and hasattr(self, "_ref_args"):
            z = _port_solution.port_impedances(av, drawn_y(self, *MODE[0]) @ av)
            return z[0] if len(pv) == 1 else z
        return pz(self, c, pv, av)

    B._gapped = _gapped
    B._per_feed_z = _pz
