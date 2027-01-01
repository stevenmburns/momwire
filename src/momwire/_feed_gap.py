"""A point port that stands for a gap of a STATED width (momwire#2407, #2496).

A point feed has no width, so its mesh gives it one. Its gap capacitance grows
by ``4 eps a`` for each e-fold the segments at it shrink, and `feed_break`'s
port therefore acts as a gap of about 12 wire radii at h/a 1140, 1.3 at 23 and
0.17 at 2.3 (``h`` the fed segment's length, ``a`` the radius). `feed_gap`
takes that mesh-made capacitance out and puts in a gap's of
``feed_gap_radii * a``, at every mesh, by one formula with no threshold.

## The formula

The difference between two feeds that put the same voltage across the same
place is a charge that stays within a few segments and radii of it: a shunt
capacitance at the port, free of the antenna. So each port's short-circuit
self-admittance moves by

    dY = -4j w eps a * D(h/a, g/a)

and nothing else does: the current along the wire, per volt at the ports, is
the solve's own. ``D`` is the static admittance of bs2's point port on an
infinite straight tube less that of a uniform field over a width ``g`` on the
same tube, in units ``4j w eps a``. With ``W(q) = a q^2 I0(qa) K0(qa)``, the
static exact-ring operator,

    Y_gap(g)/(4j w eps a) = (1/2) Int_0^inf sinc^2(q g / 2) / W(q) dq
    Y_bs2(h)/(4j w eps a) = b^T K^-1 b,  K the Galerkin matrix of W on the
                            quadratic splines with the port's C0 break

Both integrals are about the tube and the basis alone. No antenna, no engine
and no measurement enters, and nothing is fitted. As h/a -> 0, D -> -ln(h/g) +
a constant (the log law of #2496). The `_CENTRE`, `_KNOT` and `_IMAGE` tables
are ``D(h/a, 2)`` from scratch/2407-gap-width/make_table.py; another width adds
:func:`gap_term`, evaluated here by quadrature.

Checked against gaps drawn on the same mesh (scratch/2407-gap-width): within
0.02 on a straight wire, h/a 0.25 to 400; within 0.4 for a segment centre
beside a bend, a joint, a radius step or an open end, h/a above 2. The weak
case is a node gap or fed knot AT a sharp bend or a joint of three wires, whose
local field is not the straight tube's: 2 to 2.5 units are left at h/a 2.3 and
3 at 0.7, about half of what was there.

The tube has no series impedance. 1e5 ohm/m on a 0.5 mm wire at 300 MHz adds
-0.001-0.009j to D at 2 radii and -0.03-0.07j at 10, the loss under the gap
itself (momwire#2410; lossy_theory.py): left out.

The tables are the exact ring kernel's, so `exact_kernel="auto"` runs it at a
corrected port under 20 radii whichever thin-wire kernel was asked for.

## What a port is read as

- a **segment centre**, halved and broken by `feed_break`: ``_CENTRE`` at h/a;
- a **knot**, broken, or a **node gap** between two wires: ``_KNOT`` at the
  mean of the two segments' lengths (for h << a only the sum matters);
- a **radius step** at a node gap: two tubes of different radius never touch,
  so the log stops growing once ``h < |a1 - a2|``: ``h`` is taken no smaller;
- a **base feed** on a ground plane, whose image is a second gap in series
  with the first. A port at the end of the wire, on the plane, is the centre
  knot of the wire and its image, with a gap of ``g`` above the plane and
  ``g`` below. One at the centre of the first segment is two centre ports h
  apart: ``_IMAGE``, and the gap is moved up to rest on the plane when h < g;
- **buried**: eps is the soil's, complex, at the solve's frequency.

- a port `feed_break`'s guard leaves **smooth**, where no exact ring kernel
  runs and h/a is under 8: ``_SMOOTH_CENTRE`` or ``_SMOOTH_KNOT``, the same
  integral without the break, so the guard is no exception here either.

Every port is corrected, 0 V ones included: a lumped load or a TL end is two
terminals with a voltage between them, as a source is, and its point spelling
has the same mesh-made capacitance across it. Not corrected: a member of a
spread load (an impedance along the wire, no gap: `feed_break` leaves it
smooth too), a port on neither a knot nor a segment centre, and a junction
port at a lone end.
Two ports closer than g overlap; their mutual term is under 0.4 of a unit
from h/a 0.3 up and is left out.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import _medium_spec, _point_gap
from ._quadrature import leggauss

#: The stated width when none is given: one wire diameter.
WIDTH_RADII = 2.0
# Widths the quadrature is checked over (tests/test_feed_gap_2407.py). Under
# the low end a gap is far below any real one; over the high end a gap is a
# stretch of the antenna, not a feed.
WIDTH_MIN, WIDTH_MAX = 0.05, 50.0

# log10(h/a) from -1.25 to 5, eight to the decade.
_X0, _PER = -1.25, 8
# fmt: off
_CENTRE = (
    6.1807, 5.8927, 5.6048, 5.3171, 5.0292, 4.7414, 4.4534, 4.1654, 3.8775, 3.5891,
    3.3003, 3.0102, 2.7169, 2.4196, 2.1197, 1.8220, 1.5343, 1.2637, 1.0144, 0.7870,
    0.5795, 0.3887, 0.2110, 0.0427, -0.1223, -0.2818, -0.4412, -0.6032, -0.7705,
    -0.9456, -1.1271, -1.3223, -1.5348, -1.7686, -2.0283, -2.3197, -2.6494, -3.0251,
    -3.4566, -3.9553, -4.5354, -5.2140, -6.0121, -6.9553, -8.0775, -9.4155,
    -11.0177, -12.9436, -15.2624, -18.0725, -21.4937,
)
_KNOT = (
    5.5296, 5.2416, 4.9537, 4.6659, 4.3779, 4.0900, 3.8017, 3.5130, 3.2240, 2.9334,
    2.6409, 2.3456, 2.0481, 1.7530, 1.4679, 1.2002, 0.9539, 0.7296, 0.5250, 0.3365,
    0.1605, -0.0067, -0.1684, -0.3277, -0.4897, -0.6530, -0.8223, -1.0004, -1.1905,
    -1.3956, -1.6159, -1.8592, -2.1304, -2.4356, -2.7818, -3.1777, -3.6353, -4.1639,
    -4.7801, -5.5025, -6.3538, -7.3619, -8.5609, -9.9930, -11.7121, -13.7808,
    -16.2790, -19.3060, -22.9798, -27.4610, -32.9462,
)
_IMAGE = (
    1.9858, 1.6983, 1.4112, 1.1247, 0.8388, 0.5542, 0.2709, -0.0103, -0.2888,
    -0.5651, -0.8406, -1.1206, -1.4141, -1.7345, -2.0970, -2.5163, -3.0078, -3.5908,
    -4.2904, -5.1387, -6.1754, -7.4509, -9.0287, -10.9899, -13.4379,
)
_SMOOTH_CENTRE = (
    3.9968, 3.7088, 3.4209, 3.1332, 2.8453, 2.5577, 2.2698, 1.9820, 1.6945, 1.4070,
    1.1205, 0.8363, 0.5562, 0.2821, 0.0137, -0.2516, -0.5190, -0.7951, -1.0878,
    -1.4063, -1.7609,
)
_SMOOTH_KNOT = (
    3.4576, 3.1697, 2.8818, 2.5942, 2.3065, 2.0192, 1.7319, 1.4452, 1.1596, 0.8756,
    0.5946, 0.3176, 0.0442, -0.2278, -0.5026, -0.7865, -1.0874, -1.4147, -1.7792,
    -2.1937, -2.6736,
)
# fmt: on

_XG, _WG = leggauss(8)
# Past this h/a the image term is flat (-0.03) and its integral oscillates.
_IMAGE_MAX = 50.0


def checked_width(radii):
    """`feed_gap_radii` as a float, `WIDTH_RADII` for None."""
    g = WIDTH_RADII if radii is None else float(radii)
    if not (math.isfinite(g) and WIDTH_MIN <= g <= WIDTH_MAX):
        raise ValueError(
            f"feed_gap_radii must be between {WIDTH_MIN:g} and {WIDTH_MAX:g} wire "
            f"radii, got {radii!r}"
        )
    return g


def _table(col, ha):
    """`col` at h/a, linear in ln(h/a), its end slopes carried on (-1 per
    e-fold at the low end: the log law)."""
    x = (math.log10(ha) - _X0) * _PER
    i = min(max(int(math.floor(x)), 0), len(col) - 2)
    return col[i] + (x - i) * (col[i + 1] - col[i])


@lru_cache(maxsize=1024)
def gap_term(g, apart=0.0):
    """``Y_gap(g) - Y_gap(2)`` in units 4j w eps a: two gaps g radii wide
    whose centres are `apart` radii apart (0: one gap, its self term)."""
    from scipy.special import i0e, k0e

    top = 200.0 / min(1.0, g)
    step = math.pi / (g + apart + 2.0)
    fine = np.arange(1, int(top / step) + 2) * step
    edges = np.concatenate([[0.0], step * np.geomspace(1e-9, 1.0, 40)[:-1], fine])
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    x = (mid[:, None] + half[:, None] * _XG).ravel()
    w = (half[:, None] * _WG).ravel()
    box = (
        np.sinc(x * g / (2 * np.pi)) ** 2 * np.cos(x * apart) - np.sinc(x / np.pi) ** 2
    )
    body = 0.5 * float(w @ (box / (x * x * i0e(x) * k0e(x))))
    # past the top I0 K0 = 1/2x and sin^2 averages 1/2
    last = edges[-1]
    return body + ((1.0 / g**2 if apart == 0.0 else 0.0) - 0.25) / last**2


def centre_offset(ha, g):
    """D of a broken segment-centre port: segments h/a radii, gap g radii."""
    return float(_table(_CENTRE, ha) - gap_term(g))


def knot_offset(ha, g):
    """D of a broken knot, or a node gap."""
    return float(_table(_KNOT, ha) - gap_term(g))


def smooth_offset(ha, g, centre):
    """D of a point port on the unbroken spline, for the one `feed_break`'s
    guard declines (h/a under 8)."""
    return float(_table(_SMOOTH_CENTRE if centre else _SMOOTH_KNOT, ha) - gap_term(g))


def image_offset(ha, g):
    """What the image of a first-segment port in a plane adds to its D."""
    ha = min(ha, _IMAGE_MAX)
    return float(_table(_IMAGE, ha) - gap_term(g, max(ha, g)))


def _on_plane(solver, point, h):
    z = getattr(solver, "ground_z", None)
    return z is not None and abs(float(point[2]) - float(z)) <= 1e-6 * h


def _ends_h(solver, w, end):
    """The length of wire `w`'s segment at its `end`."""
    e = 0 if end == "start" else -1
    p = np.asarray(solver.wires_polylines[w], dtype=float)
    edge = p[1] - p[0] if end == "start" else p[-1] - p[-2]
    return float(np.sqrt(edge @ edge)) / int(solver.n_per_edge_per_wire[w][e])


def offsets(solver, g):
    """``[(port, wire, a, D, D_image), ...]`` for every port the correction
    acts on, ports numbered as `compute_port_solution` does. `D_image` is the
    part that the plane's image carries (its factor is 1 on a perfect plane).
    Geometry alone: one list serves a whole sweep."""
    from .bspline import _feed_half_position

    solver._feed_refine_sites()  # places the breaks (cached)
    broken = getattr(solver, "_feed_break_at", {})
    declined = getattr(solver, "_feed_break_short", frozenset())
    radii = solver._radius_per_wire
    out = []
    for i, (w, arc, _v) in enumerate(solver.feeds):
        w = int(w)
        pl = np.asarray(solver.wires_polylines[w], dtype=float)
        u, h, s = _feed_half_position(pl, solver.n_per_edge_per_wire[w], arc)
        a = float(radii[w])
        if i in declined:
            k = (u - 1) // 2
            ha = float(h[k]) if u % 2 else 0.5 * float(h[u // 2 - 1] + h[u // 2])
            out.append((i, w, a, smooth_offset(ha / a, g, u % 2), 0.0))
        elif i in broken:
            if u % 2:
                k = (u - 1) // 2
                ha = float(h[k]) / a
                image = 0.0
                end = pl[0] if k == 0 else pl[-1] if k == len(h) - 1 else None
                if end is not None and _on_plane(solver, end, h[k]):
                    image = image_offset(ha, g)
                out.append((i, w, a, centre_offset(ha, g), image))
            else:
                ha = 0.5 * float(h[u // 2 - 1] + h[u // 2]) / a
                out.append((i, w, a, knot_offset(ha, g), 0.0))
        elif u is None and solver._feed_break_active():
            # a base feed: the port on the plane, at the wire's own end
            first = s <= 1e-9 * float(h.sum())
            if not first and s < (1 - 1e-9) * float(h.sum()):
                continue
            he = float(h[0] if first else h[-1])
            if _on_plane(solver, pl[0] if first else pl[-1], he):
                d = knot_offset(he / a, min(2 * g, 2 * WIDTH_MAX))
                out.append((i, w, a, d, d))
    first_gap = len(solver.feeds) + len(solver.junction_ports)
    for p, (w, end, _v) in enumerate(solver.node_gaps or ()):
        w = int(w)
        a = float(radii[w])
        members = next((j for j in solver.junctions if (w, end) in map(tuple, j)), ())
        h, step = _ends_h(solver, w, end), 0.0
        if len(members) == 2:
            w2, e2 = next(m for m in map(tuple, members) if m != (w, end))
            h = 0.5 * (h + _ends_h(solver, w2, e2))
            step = abs(float(radii[w2]) - a)
            a = min(a, float(radii[w2]))
        out.append((first_gap + p, w, a, knot_offset(max(h, step) / a, g), 0.0))
    return out


def admittances(solver, k):
    """The correction to each port's self-admittance at the wavenumbers `k`:
    ``(n_k, n_ports)``, zero where it does not act."""
    k = np.atleast_1d(np.asarray(k))
    out = np.zeros((k.size, solver._port_count()), dtype=np.complex128)
    acts = solver._feed_gap_offsets()
    if not acts:
        return out
    media = solver._wire_media()
    for row, kk in zip(out, k, strict=True):
        w = float(np.real(kk)) * solver.c
        soil = _point_gap._solver_ground(solver, w)
        for port, wire, a, d, image in acts:
            eps, gamma = 1.0, 1.0
            if isinstance(soil, complex):
                if media[wire] == _medium_spec.BELOW:
                    eps = soil
                gamma = (soil - 1.0) / (soil + 1.0)
            row[port] = -4j * w * solver.eps * eps * a * (d + gamma * image)
    return out
