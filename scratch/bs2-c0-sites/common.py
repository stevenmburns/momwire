"""Shared helpers for the bs2 C0-sites study (scratch/bs2-c0-sites).

Two ways in:

- the DIRECT API, for spellings no deck can write: bs2's one-wire knot
  spelling (a deck's knot address goes through the NEC-5 seam, which cuts the
  wire), and hybrids that are C0 at one port and C1 at another. Ports are
  point gaps (`feeds`) or node gaps; `port_z` does the port algebra the deck
  front end hands its consumer: Y over the ports, an admittance per port
  for each lumped load, a 2x2 block for each two-port network.
- the DECK path (`render_z`): `momwire.dropin.nec5._shell.render`, the entry
  the launchers use, in the NEC-4.2 (segment centres) or NEC-5 (nodes)
  dialect.

All decks are invented.
"""

from __future__ import annotations

import math
import re

import numpy as np

C0 = 299.792458e6


def tl_y(z0, length, f_hz, vf=1.0):
    """The admittance matrix of a lossless line, ports at its two ends."""
    bl = 2.0 * math.pi * f_hz / (C0 * vf) * length
    return np.array(
        [
            [-1j / (z0 * math.tan(bl)), 1j / (z0 * math.sin(bl))],
            [1j / (z0 * math.sin(bl)), -1j / (z0 * math.tan(bl))],
        ]
    )


def port_z(y, feed, loads=(), networks=()):
    """Input impedance at port `feed` of a structure whose short-circuit
    admittance over its ports is `y`, with `loads` = [(port, Z)] in series in
    their gaps and `networks` = [((p, q), Y2x2)] across pairs of gaps.

    The network side is one admittance matrix Yn over the ports; a gap's
    voltage is the source's less the network's, I = Ya (Vs - Vn), and on
    the ports a network touches its current is the gap's, I = Yn Vn."""
    n = y.shape[0]
    yn = np.zeros((n, n), dtype=complex)
    for p, z in loads:
        yn[p, p] += 1.0 / z
    for (p, q), y2 in networks:
        idx = [p, q]
        for a in range(2):
            for b in range(2):
                yn[idx[a], idx[b]] += y2[a, b]
    vs = np.zeros(n, dtype=complex)
    vs[feed] = 1.0
    # Vn lives on the network ports only: there Y (Vs - Vn) = Yn Vn.
    net = sorted({p for p, _ in loads} | {q for pq, _ in networks for q in pq})
    vn = np.zeros(n, dtype=complex)
    if net:
        ix = np.ix_(net, net)
        vn[net] = np.linalg.solve(y[ix] + yn[ix], (y @ vs)[net])
    current = y @ (vs - vn)
    return 1.0 / current[feed]


def y_of(solver):
    return np.atleast_2d(np.asarray(solver.compute_y_matrix(), dtype=complex))


def series_rlc(f_hz, r=0.0, l=0.0, c=0.0):  # noqa: E741 - inductance
    w = 2.0 * math.pi * f_hz
    z = complex(r, w * l)
    if c:
        z += 1.0 / (1j * w * c)
    return z


def parallel_rlc(f_hz, r=0.0, l=0.0, c=0.0):  # noqa: E741 - inductance
    w = 2.0 * math.pi * f_hz
    y = 0j
    if r:
        y += 1.0 / r
    if l:
        y += 1.0 / (1j * w * l)
    if c:
        y += 1j * w * c
    return 1.0 / y


# --- printouts ------------------------------------------------------------

_NUM = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"


def input_z(printout):
    """Every input impedance the printout's ANTENNA INPUT PARAMETERS tables
    give, in order: [(tag, seg, Z)]. Works on NEC-4.2-, NEC-5- and
    momwire-format printouts."""
    out = []
    lines = printout.splitlines()
    i = 0
    while i < len(lines):
        if "INPUT PARAMETERS" in lines[i]:
            j = i + 1
            started = False
            while j < len(lines):
                nums = re.findall(_NUM, lines[j])
                if len(nums) >= 8 and re.match(r"\s*\d", lines[j]):
                    started = True
                    vals = [float(x.replace("D", "E")) for x in nums]
                    # ... Z re, Z im, Y re, Y im, power: NEC-5 adds a field
                    # after the segment, so read from the right.
                    out.append(
                        (int(vals[0]), int(vals[1]), complex(vals[-5], vals[-4]))
                    )
                elif started:
                    break
                j += 1
            i = j
        else:
            i += 1
    return out


def render_z(deck, basis, dialect):
    """The first input impedance of `deck` rendered by momwire's launcher
    entry, or None with the refusal text."""
    from threadpoolctl import threadpool_limits

    from momwire.dropin.nec5 import _shell

    with threadpool_limits(limits=1):
        text = _shell.render(deck, basis=basis, dialect=dialect)
    rows = input_z(text)
    if not rows:
        return None, text
    return rows[0][2], text


# --- extrapolation ----------------------------------------------------------


def richardson(xs, ratio=2.0):
    """Three-rung Richardson on the last three values of a ladder refined by
    `ratio`: (limit, observed order, |limit - finest|). None when the
    differences do not shrink monotonically (no asymptotic regime)."""
    a, b, c = xs[-3], xs[-2], xs[-1]
    d1, d2 = b - a, c - b
    if d1 == 0 or d2 == 0 or (d2 / d1) <= 0 or abs(d2) >= abs(d1):
        return None
    p = math.log(abs(d1 / d2)) / math.log(ratio)
    lim = c + d2 / (ratio**p - 1.0)
    return lim, p, abs(lim - c)


def fmt(z, nd=3):
    if z is None:
        return "—"
    s = "+" if z.imag >= 0 else "−"
    return f"{z.real:.{nd}f}{s}j{abs(z.imag):.{nd}f}"
