# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Shared harness for the feed-gap decision study (momwire#2496, #2407),
from study/feed-gap-decision, with three cases and the "gap" model added.

One antenna, drawn three ways, and a drawn finite gap to compare with.

  centre  one wire, the feed at a segment's centre (every NEC-2 / NEC-4 deck)
  knot    one wire, the feed on an interior knot
  split   two wires meeting at the feed, a node gap between them (what the
          NEC-5 seam makes of a knot feed)

`solve(case, a, spelling, m, model)` with model "smooth" (feed_break=False),
"break" (feed_break=True) or "segment" (feed_model="segment", one segment
wide). `finite_gap(...)` is the reference: a uniform field over a fixed width
g, on a mesh graded towards it. All antennas are invented. Every record
carries what RAN (basis breaks, node gaps), read off the solver.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from momwire.bspline import BSplineSolver  # noqa: E402

warnings.simplefilter("ignore")
C0 = 299792458.0
EPS0 = 8.8541878188e-12
F0 = C0  # lambda = 1 m
SOIL_A = (10.0, 0.001)
SOIL_B = (13.0, 0.005)


def line(p, q):
    return np.array([p, q], dtype=float)


def _square(side, z):
    h = side / 2
    return np.array(
        [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z), (-h, -h, z)], float
    )


# name: polyline, feed arclength, frequency, ground, counts per edge at x1 for
# the centre and knot spellings.
S = 0.262
CASES = {
    "dipole": dict(p=line((0, -0.24, 0), (0, 0.24, 0)), s=0.24, nc=[21], nk=[20]),
    "fullwave": dict(p=line((0, -0.47, 0), (0, 0.47, 0)), s=0.47, nc=[41], nk=[40]),
    "offcentre": dict(p=line((0, -0.24, 0), (0, 0.24, 0)), s=0.144, nc=[25], nk=[20]),
    "loop": dict(p=_square(S, 0.0), s=S / 2, nc=[11] * 4, nk=[10] * 4, closed=True),
    "monopole": dict(
        p=line((0, 0, 0), (0, 0, 0.24)), s=0.0, nc=[11], nk=[10], pec=True
    ),
    "sommerfeld": dict(
        p=line((0, -0.24, 0.2), (0, 0.24, 0.2)), s=0.24, nc=[21], nk=[20], soil=SOIL_B
    ),
    "buried": dict(
        p=line((0, -0.15, -0.25), (0, 0.15, -0.25)),
        s=0.15,
        nc=[21],
        nk=[20],
        soil=SOIL_A,
    ),
    "buried7": dict(
        p=line((0, -5, -0.5), (0, 5, -0.5)),
        s=5.0,
        nc=[21],
        nk=[20],
        soil=SOIL_B,
        f=7.1e6,
    ),
    # added for the stated-gap study: three more high-impedance feeds
    "endfed": dict(p=line((0, -0.24, 0), (0, 0.24, 0)), s=0.024, nc=[30], nk=[20]),
    "halfloop": dict(
        p=_square(0.13, 0.0), s=0.065, nc=[7] * 4, nk=[6] * 4, closed=True
    ),
    "fullmono": dict(
        p=line((0, 0, 0), (0, 0, 0.47)), s=0.0, nc=[21], nk=[20], pec=True
    ),
}


def omega(case):
    return 2 * math.pi * CASES[case].get("f", F0)


def unit(case, a):
    """The point gap's log coefficient per ln h, as a complex admittance:
    j 4 w eps a (8 at a PEC base, soil eps when buried)."""
    c = CASES[case]
    w = omega(case)
    er = 1.0
    if c.get("soil") and c["p"][0, 2] < 0:
        er = c["soil"][0] - 1j * c["soil"][1] / (w * EPS0)
    return 1j * (8 if c.get("pec") else 4) * w * EPS0 * er * a


def _ground(c):
    if c.get("pec"):
        return dict(ground_z=0.0)
    if c.get("soil"):
        return dict(ground_z=0.0, ground_eps=c["soil"], ground_model="sommerfeld")
    return {}


def _run(c, a, wires, npe, feeds=(), node_gaps=None, junctions=None, **kw):
    s = BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=list(feeds),
        node_gaps=node_gaps,
        junctions=junctions,
        wavelength=C0 / c.get("f", F0),
        wire_radius=a,
        exact_kernel=kw.pop("exact_kernel", True),
        **_ground(c),
        **kw,
    )
    z, _ = s.compute_impedance()
    ran = dict(
        breaks=sum(len(v) for v in s._feed_break_sites(s._build_geometry()).values()),
        node_gaps=len(s.node_gaps or []),
        feed_model=s.feed_model,
        nseg=int(sum(sum(n) for n in npe)),
    )
    return np.atleast_1d(np.asarray(z, complex)), ran


def _edges(p):
    return np.sqrt((np.diff(p, axis=0) ** 2).sum(axis=1))


def _at(p, s):
    e = _edges(p)
    cum = np.concatenate([[0], np.cumsum(e)])
    i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(e) - 1))
    return p[i] + (s - cum[i]) / e[i] * (p[i + 1] - p[i]), i


def solve(case, a, spelling, m, model="smooth", **kw):
    """(Y, h at the feed, what ran)."""
    c = CASES[case]
    p, s = c["p"], c["s"]
    closed = c.get("closed")
    counts = [n * m for n in (c["nc"] if spelling == "centre" else c["nk"])]
    _, e = _at(p, s)
    h = _edges(p)[e] / counts[e]
    opt = dict(feed_break=model == "break")
    if model.startswith("gap"):  # feed_gap, e.g. "gap2", "gap5"
        opt = dict(feed_gap=True, feed_gap_radii=float(model[3:]))
    if model == "segment":
        opt["feed_model"] = "segment"
    opt.update(kw)
    if spelling == "split" and not c.get("pec"):
        q, e = _at(p, s)
        cum = np.concatenate([[0], np.cumsum(_edges(p))])
        frac = (s - cum[e]) / _edges(p)[e]
        n1 = round(counts[e] * frac)
        A = np.vstack([p[: e + 1], q])
        B = np.vstack([q, p[e + 1 :]])
        nA, nB = counts[:e] + [n1], [counts[e] - n1] + counts[e + 1 :]
        if closed:  # one polyline round the loop from the feed to the feed
            wires, npe = [np.vstack([B, A[1:]])], [nB + nA]
            junc, gaps = [[(0, "start"), (0, "end")]], [(0, "start", 1.0)]
        else:
            wires, npe = [A, B], [nA, nB]
            junc, gaps = [[(0, "end"), (1, "start")]], [(1, "start", 1.0)]
        z, ran = _run(c, a, wires, npe, node_gaps=gaps, junctions=junc, **opt)
    else:
        arc = s
        if c.get("pec"):
            arc = h / 2 if spelling == "centre" else 0.0
        junc = [[(0, "start"), (0, "end")]] if closed else None
        z, ran = _run(c, a, [p], [counts], feeds=[(0, arc, 1.0)], junctions=junc, **opt)
    return 1 / z[0], h, ran


def graded(p, s, g, k, hmax, per=6, base=False, ratio=2.0, hend=None):
    """The polyline `p` with a gap edge of width g (k segments) at s, and
    edges round it whose segments grow by `ratio` from g/k to hmax. `hend`:
    grade down to it towards the wire's open ends too (where the charge is
    singular and a uniform mesh converges slowly)."""
    cum = np.concatenate([[0], np.cumsum(_edges(p))])
    L = cum[-1]
    lo, hi = (s, s + g) if base else (s - g / 2, s + g / 2)
    _, e = _at(p, s + (1e-12 if base else 0))

    def shells(length, h0):
        """Segment sizes growing from h0: [(length, n), ...] summing to at
        most `length`."""
        out, hh, used = [], h0, 0.0
        while hh * ratio < hmax and used + per * hh * ratio < length:
            hh *= ratio
            out.append((per * hh, per))
            used += per * hh
        return out, used

    def side(length, open_end):
        """Edges from the gap outwards over `length`."""
        near, u = shells(length / 2, g / k)
        far, v = shells(length / 2, hend / ratio) if open_end and hend else ([], 0.0)
        rest = length - u - v
        return near + [(rest, max(1, math.ceil(rest / hmax)))] + far[::-1]

    pts, n = [p[0]], []
    for i in range(e):
        pts.append(p[i + 1])
        n.append(math.ceil((cum[i + 1] - cum[i]) / hmax))
    x = cum[e]
    if not base:
        for length, c in side(lo - cum[e], e == 0 and hend)[::-1]:
            x += length
            pts.append(_at(p, x)[0])
            n.append(c)
    ge = len(n)
    x = hi
    pts.append(_at(p, x)[0])
    n.append(k)
    for length, c in side(cum[e + 1] - hi, e == len(cum) - 2 and hend):
        x += length
        pts.append(_at(p, min(x, L))[0])
        n.append(c)
    for i in range(e + 1, len(cum) - 1):
        pts.append(p[i + 1])
        n.append(math.ceil((cum[i + 1] - cum[i]) / hmax))
    pts = np.array(pts)
    assert abs(_edges(pts).sum() - L) < 1e-9 * L
    return pts, n, ge, lo


def finite_gap(case, a, g, k=9, fine=1, per=6, ratio=2.0, **kw):
    """Y of a uniform field over a gap of width g at the feed: k segments
    each carrying V/k over the whole segment. Y = mean of the k currents."""
    c = CASES[case]
    p = c["p"]
    lam = C0 / c.get("f", F0)
    er = c["soil"][0] if c.get("soil") and p[0, 2] < 0 else 1.0
    hmax = lam / math.sqrt(er) / 45 / fine
    hmax = min(hmax, _edges(p).max() / 12 / fine)
    hend = None if c.get("closed") else max(a, hmax / 32)
    pts, n, ge, lo = graded(
        p, c["s"], g, k, hmax, per * fine, c.get("pec"), ratio, hend
    )
    junc = [[(0, "start"), (0, "end")]] if c.get("closed") else None
    feeds = [(0, lo + (i + 0.5) * g / k, 1.0 / k) for i in range(k)]
    z, ran = _run(
        c,
        a,
        [pts],
        [n],
        feeds=feeds,
        junctions=junc,
        feed_model="segment",
        feed_break=False,
        **kw,
    )
    cur = (1.0 / k) / z
    return cur.mean(), ran


def local_gap(case, a, spelling, m, g, k=9, per=5, ratio=2.0, **kw):
    """Y of a drawn gap of width g on the SAME mesh `solve` uses at `m`,
    refined only inside the segments nearest the feed. Its difference from
    `solve` is the feed model's own error, free of the rest of the mesh's."""
    c = CASES[case]
    p, s = c["p"], c["s"]
    pec = c.get("pec")
    counts = [n * m for n in (c["nc"] if spelling == "centre" else c["nk"])]
    _, e = _at(p, s)
    E = _edges(p)
    cum = np.concatenate([[0], np.cumsum(E)])
    h = E[e] / counts[e]
    # the refined region: q whole segments each side of the feed's own site
    lo_i = (s - cum[e]) / h  # feed position in segments along its edge
    q = 0
    while True:
        if pec:
            i0, i1 = 0, q + 1
            room = (i1 * h) - g
        elif spelling == "centre":
            k0 = round(lo_i - 0.5)
            i0, i1 = k0 - q, k0 + q + 1
            room = (i1 - i0) * h - g
        else:
            k0 = round(lo_i)
            i0, i1 = k0 - q - 1, k0 + q + 1
            room = (i1 - i0) * h - g
        if room > 0.3 * h or room > g:
            break
        q += 1
    assert i0 >= 0 and i1 <= counts[e]
    x0, x1 = cum[e] + i0 * h, cum[e] + i1 * h
    glo, ghi = (s, s + g) if pec else (s - g / 2, s + g / 2)

    def side(length):
        out, hh, used = [], g / k, 0.0
        while hh * ratio < h and used + per * hh * ratio < length:
            hh *= ratio
            out.append((per * hh, per))
            used += per * hh
        rest = length - used
        return out + [(rest, max(1, math.ceil(rest / min(h, 2 * hh))))]

    arcs, n = [], []
    for i in range(e):
        arcs.append(cum[i + 1])
        n.append(counts[i])
    if i0 > 0:
        arcs.append(x0)
        n.append(i0)
    if not pec:
        x = x0
        for length, cc in side(glo - x0)[::-1]:
            x += length
            arcs.append(x)
            n.append(cc)
    arcs.append(ghi)
    n.append(k)
    x = ghi
    for length, cc in side(x1 - ghi):
        x += length
        arcs.append(x)
        n.append(cc)
    if i1 < counts[e]:
        arcs.append(cum[e + 1])
        n.append(counts[e] - i1)
    for i in range(e + 1, len(E)):
        arcs.append(cum[i + 1])
        n.append(counts[i])
    pts = np.array([p[0]] + [_at(p, min(x, cum[-1]))[0] for x in arcs])
    junc = [[(0, "start"), (0, "end")]] if c.get("closed") else None
    feeds = [(0, glo + (i + 0.5) * g / k, 1.0 / k) for i in range(k)]
    z, ran = _run(
        c,
        a,
        [pts],
        [n],
        feeds=feeds,
        junctions=junc,
        feed_model="segment",
        feed_break=False,
        **kw,
    )
    return ((1.0 / k) / z).mean(), ran
