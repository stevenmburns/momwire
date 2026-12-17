"""The radius-step node term of `SinusoidalGalerkinSolver`'s direct fill
(momwire#1452).

The direct fill tests the total field, E = -jwA - grad(Phi), along each test
function's support, and it evaluates the field of every source at the
OBSERVER's own radius (`rho' = sqrt(rho^2 + a_obs^2)`, the convention both
sinusoidal lanes and bs2 share). Integrating the -grad(Phi) half by parts
over a test function f_i leaves, at each node its support crosses,

    sum over the node's members m of  s_m * f_im(node) * Phi_j(node; a_m),

with s_m = +1 where the node is member m's plus end and -1 at its minus end.
By KCL sum_m s_m f_im(node) = 0, so the term vanishes wherever the members
share one radius: they evaluate one potential. At a RADIUS STEP each member
reads the potential at its own radius, and Phi(node; a_thin) and
Phi(node; a_thick) are two thin-wire readings of one conductor's potential
that differ by roughly the local charge times ln(a_thick / a_thin). The term
does not shrink under refinement. On a 10:1 step it moved Z by tens of ohms
(momwire#1452, the UR0GT inverted L: 125+j101 against 67+j21).

The mixed-potential fill (`_assemble_Z_mp`, SG's default since #1354) never
has the term: it moves the derivative onto the test function and takes one
potential per node. bs2, razor2p and NEC-5 agree with it, so the direct
fill removes the term to match. Measured on #1452's stepped dipole,
G_direct - G_mp equals (eta/(jk)) * B to 1e-7 relative, where B is the sum
above, so this module builds B and the fill subtracts (eta/(jk)) * B.

Only steps produce a term, so a deck without one gets no call. That keeps
every uniform-radius deck and every mixed-radius deck without a step
byte-identical to the fill before #1452.

The image part (a ground's mirrored sources) is included where the image is
a plain scaled mirror: PEC (coefficient 1) and the Sommerfeld composition's
C2 image. The Sommerfeld remainder is smooth at the node, so moving the
observer from a_thin to a_thick changes it by O(a^2) and it is left out.
The reflection-coefficient ground's dyad-weighted image and the buried
families' images are also left out. Their image sits at least 2h away
(h = the node's height over the interface), so what is dropped is
O((a_thick / 2h)^2) of the image potential.
"""

from __future__ import annotations

import numpy as np

from ._quadrature import leggauss

# Gauss nodes per panel of the graded rule, and the panel width the grading
# stops at, relative to the observer radius. The integrand's only feature is
# 1/sqrt(d^2 + a^2) at the point of the segment nearest the node, of width
# a, so panels that halve toward that point down to a/4 with 16 nodes each
# converge it to roundoff.
_N_PER_PANEL = 16
_FINEST_PANEL_OVER_A = 0.25
# A source segment whose nearest point lies farther than this many of its own
# lengths from the node takes one 16-node panel: its kernel varies on the
# scale of that distance.
_FAR_OVER_H = 4.0


def step_nodes(geom, seg_radius):
    """Every node joining segments of different radius, as
    `[(point (3,), [(segment, s)])]`, with s = +1 where the node is that
    segment's plus end (`seg_r`) and -1 at its minus end (`seg_l`).

    Read off the neighbour tables, so a ground connection (a segment's own
    image) is never a member: it shares the segment's radius."""
    seg_l = np.asarray(geom["seg_l"], dtype=float)
    seg_r = np.asarray(geom["seg_r"], dtype=float)
    a = np.asarray(seg_radius, dtype=float)
    found = {}
    for basis, seg, own_end in (
        (geom["nm_basis"], geom["nm_seg"], -1),
        (geom["np_basis"], geom["np_seg"], +1),
    ):
        basis = np.asarray(basis, dtype=np.int64)
        seg = np.asarray(seg, dtype=np.int64)
        for s in np.unique(basis[a[basis] != a[seg]]):
            point = seg_r[s] if own_end > 0 else seg_l[s]
            members = [(int(s), own_end)]
            for n in seg[basis == s]:
                plus = np.linalg.norm(seg_r[n] - point)
                minus = np.linalg.norm(seg_l[n] - point)
                members.append((int(n), +1 if plus <= minus else -1))
            key = frozenset(members)
            if key not in found:
                found[key] = (point, sorted(members))
    return list(found.values())


def _graded_rule(lo, hi, x0, a, gx, gw):
    """Composite Gauss rule on [lo, hi] with panels halving toward x0 (in
    [lo, hi]) down to `_FINEST_PANEL_OVER_A * a`."""
    edges = [lo, hi, x0]
    finest = _FINEST_PANEL_OVER_A * a
    for end in (lo, hi):
        d = abs(end - x0)
        while d > finest:
            d *= 0.5
            edges.append(x0 + np.sign(end - x0) * d)
    edges = np.unique(np.clip(edges, lo, hi))
    p_lo, p_hi = edges[:-1], edges[1:]
    half = 0.5 * (p_hi - p_lo)
    x = (0.5 * (p_lo + p_hi))[:, None] + half[:, None] * gx[None, :]
    w = half[:, None] * gw[None, :]
    return x.ravel(), w.ravel()


def potential_moments(point, a_obs, src_c, src_t, src_hh, k):
    """`(I_B, I_C)`, each (N,): over each source segment n,

        I_B[n] = int k cos(k xi) g(R) dxi,   I_C[n] = -int k sin(k xi) g(R) dxi,

    with g = exp(-jkR) / (4 pi R) and R = sqrt(|point - r_n(xi)|^2 + a_obs^2),
    xi running over [-hh_n, hh_n] along `src_t[n]` from `src_c[n]`. These are
    the derivative halves of the basis shapes {1, sin k xi, cos k xi - 1}:
    an entry (B, sigma C) on segment n puts B*I_B + sigma C*I_C into the
    potential at `point`, up to the factor the caller applies."""
    gx, gw = leggauss(_N_PER_PANEL)
    n_src = src_c.shape[0]
    I_B = np.zeros(n_src, dtype=np.complex128)
    I_C = np.zeros(n_src, dtype=np.complex128)
    rel = point[None, :] - src_c
    along = np.einsum("nd,nd->n", rel, src_t)
    x0 = np.clip(along, -src_hh, src_hh)
    nearest = np.linalg.norm(rel - x0[:, None] * src_t, axis=1)
    near = nearest <= _FAR_OVER_H * 2.0 * src_hh
    far = np.flatnonzero(~near)
    if far.size:
        xi = src_hh[far, None] * gx[None, :]
        w = src_hh[far, None] * gw[None, :]
        _accumulate(I_B, I_C, far, xi, w, point, a_obs, src_c, src_t, k)
    for n in np.flatnonzero(near):
        xi, w = _graded_rule(-src_hh[n], src_hh[n], x0[n], a_obs, gx, gw)
        _accumulate(
            I_B,
            I_C,
            np.array([n]),
            xi[None, :],
            w[None, :],
            point,
            a_obs,
            src_c,
            src_t,
            k,
        )
    return I_B, I_C


def _accumulate(I_B, I_C, rows, xi, w, point, a_obs, src_c, src_t, k):
    r = src_c[rows][:, None, :] + xi[:, :, None] * src_t[rows][:, None, :]
    R = np.sqrt(((point - r) ** 2).sum(axis=-1) + a_obs * a_obs)
    g = np.exp(-1j * k * R) / (4.0 * np.pi * R)
    kxi = k * xi
    I_B[rows] += (w * k * np.cos(kxi) * g).sum(axis=1)
    I_C[rows] -= (w * k * np.sin(kxi) * g).sum(axis=1)
