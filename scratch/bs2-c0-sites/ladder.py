"""Q1 and Q2: point gaps inside one wire, and the C1 spline across them.

The invented dipole: 10 m along y, 10 m up, 14 MHz, a = 0.5 mm, free space,
fed at its centre (arclength 5 m). Extra ports sit a sixth of the way in
from an end: Q1 puts a lumped load at 5/3 m, Q2 a two-port network between
5/3 m and 25/3 m (each a segment centre at odd M = 9 * 3^k).

A deck's load or network endpoint reaches bs2 as a zero-volt point gap (a
`feeds` entry) that the consumer closes by port algebra
(`momwire.deck._solver`, "What stays out", and `PortSite.network`), so it is
a point gap in the spline exactly as a feed is. This probe saves the
short-circuit admittance matrix over the ports, per spelling and mesh, and
`analyse.py` closes it (`common.port_z`).

Spellings, M the wire's total segment count:

- even M (a multiple of 6), every port on a knot:
  one_off   bs2 one wire, every gap in the C1 spline (feed_break off)
  one_on    bs2 one wire, feed_break on (it breaks every point gap)
  split     bs2 cut at every port, node gaps there (the C0 spelling)
  hyb       bs2 cut at the feed only (C0); the other ports point gaps inside
            the wire (C1): their fault alone
  bs1       degree 1, one wire (every knot is C0)
  razor2p   RazorSolver(nec5_quadrature=True), one wire, knot gaps
- odd M (9 * 3^k), every port at a segment centre (every NEC-2/4 deck):
  odd_off / odd_on   bs2 one wire
  sin       sinusoidal, one wire

    python ladder.py q1|q2 OUT.json [spelling ...]
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np

from common import y_of

from momwire import BSplineSolver
from momwire.razor import RazorSolver
from momwire.sinusoidal import SinusoidalSolver

F = 14e6
WL = 299.792458e6 / F
A = 5e-4
# Both deck seams solve with the extended thin-wire kernel; so does this.
EK = True
LEN = 10.0
P0 = np.array([0.0, -5.0, 10.0])
DIR = np.array([0.0, 1.0, 0.0])
EVEN = (12, 24, 48, 96, 192, 384, 768)
ODD = (9, 27, 81, 243, 729)
PORTS = {"q1": (5.0, LEN / 6.0), "q2": (5.0, LEN / 6.0, 5.0 * LEN / 6.0)}


def _pt(s):
    return P0 + s * DIR


def _bs(wires, counts, feeds, degree=2, **kw):
    return BSplineSolver(
        wires=wires,
        n_per_edge_per_wire=counts,
        feeds=feeds,
        wavelength=WL,
        wire_radius=A,
        extended_kernel=EK,
        degree=degree,
        **kw,
    )


def one(m, ports, degree=2, feed_break=False):
    s = _bs(
        [np.array([P0, _pt(LEN)])],
        [[m]],
        [(0, p, 1.0 + 0j) for p in ports],
        degree=degree,
        feed_break=feed_break,
    )
    return y_of(s)


def _cut(m, cuts):
    """Wires cut at the sorted arclengths `cuts`; counts by length."""
    edges = [0.0, *sorted(cuts), LEN]
    wires, counts = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        wires.append(np.array([_pt(a), _pt(b)]))
        counts.append([round(m * (b - a) / LEN)])
    junctions = [[(i, "end"), (i + 1, "start")] for i in range(len(wires) - 1)]
    return edges, wires, counts, junctions


def split(m, ports):
    """Cut at every port; the node gap at the cut ending wire i drives along
    +y, as a point gap on the one wire does. Y comes back in port order."""
    edges, wires, counts, junctions = _cut(m, ports)
    node_gaps = [(edges.index(p) - 1, "end", 1.0 + 0j) for p in ports]
    s = _bs(wires, counts, [], junctions=junctions, node_gaps=node_gaps)
    return y_of(s)


def hyb(m, ports):
    """Cut at the feed (ports[0]) only; the rest are point gaps."""
    edges, wires, counts, junctions = _cut(m, ports[:1])
    feeds = []
    for p in ports[1:]:
        w = 0 if p < ports[0] else 1
        feeds.append((w, p - edges[w], 1.0 + 0j))
    s = _bs(wires, counts, feeds, junctions=junctions, node_gaps=[(0, "end", 1.0 + 0j)])
    y = y_of(s)
    # solver order: the point gaps, then the node gap; put the feed first
    order = [len(feeds), *range(len(feeds))]
    return y[np.ix_(order, order)]


def razor(m, ports):
    s = RazorSolver(
        wires=[np.array([P0, _pt(LEN)])],
        n_per_edge_per_wire=[[m]],
        feeds=[(0, p, 1.0 + 0j) for p in ports],
        wavelength=WL,
        wire_radius=A,
        extended_kernel=EK,
        nec5_quadrature=True,
    )
    return y_of(s)


def sin(m, ports):
    s = SinusoidalSolver(
        wires=[np.array([P0, _pt(LEN)])],
        n_per_edge_per_wire=[[m]],
        feeds=[(0, p, 1.0 + 0j) for p in ports],
        wavelength=WL,
        wire_radius=A,
        extended_kernel=EK,
    )
    return y_of(s)


SPELLINGS = {
    "one_off": (EVEN, one),
    "one_on": (EVEN, lambda m, p: one(m, p, feed_break=True)),
    "split": (EVEN, split),
    "hyb": (EVEN, hyb),
    "bs1": (EVEN, lambda m, p: one(m, p, degree=1)),
    "razor2p": (EVEN, razor),
    "odd_off": (ODD, one),
    "odd_on": (ODD, lambda m, p: one(m, p, feed_break=True)),
    "sin": (ODD, sin),
}


def main(argv):
    case, out_path = argv[1], argv[2]
    ports = PORTS[case]
    names = argv[3:] or list(SPELLINGS)
    warnings.simplefilter("ignore")
    res = {}
    for name in names:
        ladder, fn = SPELLINGS[name]
        for m in ladder:
            t = time.perf_counter()
            y = fn(m, ports)
            res.setdefault(name, {})[str(m)] = [[y.real.tolist(), y.imag.tolist()]]
            print(case, name, m, f"{time.perf_counter() - t:.1f}s", flush=True)
            with open(out_path, "w") as fh:
                json.dump(res, fh)


if __name__ == "__main__":
    main(sys.argv)
