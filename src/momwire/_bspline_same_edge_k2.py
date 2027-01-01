"""The same-edge k^2 term in closed form (momwire#2471).

`_bspline_kernels` splits a same-edge moment into the static 1/R part, in
closed form, and a smooth remainder on a Gauss-Legendre product grid of
`n_qp_pair_same_edge` points a side. The remainder's k^2 term is

    -k^2/(8 pi) f(t),   t = s' - s,  R = sqrt(t^2 + a^2),
    f = R                                 (reduced kernel)
    f = R + a^2/(2R) - a^4/(4R^3)         (extended kernel, Eq 89's factor)

and f has the kink |t| at t = 0, rounded only over a width a. On a thin
segment the grid cannot see the rounding, and converges as n^-2 only: about
7e-6 of Z at order 4 on a coarse thin dipole.

So the grid's own sum of that one term is taken back out and its exact moment
put in, on the pairs that hold or touch the kink (a segment with itself and
with its neighbours; two apart, order 4 is below 1e-7 of the term at every
h/a). Nothing else of the remainder moves, whatever evaluated it:

    J += -k^2/(8 pi) [ exact - GL ] of  int int u^p v^q f(v - u + c) dv du.

The exact moment integrates by parts twice. With Phi_n the n-th repeated
antiderivative of f, which has the closed form

    Phi_n(t) = a^(n+1) [ A_n(x) sqrt(1 + x^2) + B_n(x) asinh(x) ],  x = t/a,

the v integral is a finite sum of Phi_(s+1) at the ends of the source segment
and the u integral of each of those a sum of Phi_(r+s+2) at the ends of the
observer segment. The tables are `scripts/derive_same_edge_k2.py`'s; the
derivation and the measurements are in
`docs/2027-01-01-bs2-same-edge-k2-2471.md`.

k enters only through the factor k^2, so a lossy medium's complex k is the
same table.

`_bspline_same_edge_k2_inline.h` is the C++ twin, operation for operation.
It serves every Python fill where the extension has it, so a Python fill and
an executable's agree to the bit; this module is the reference it is gated
against, and the fallback.
"""

import numpy as np

# Widest radius in segment lengths the closed form serves. Past it the kink is
# wider than the segment, order 4 is already below 2e-8 of the term, and the
# closed form's own cancellation, (a/h)^6, would take over by a/h = 10.
K2_MAX_A_OVER_H = 4.0
# A neighbour this much shorter than its pair is left to the grid: the short
# side's moments are differences of the long side's, and lose (ratio)^3.
K2_MIN_H_RATIO = 0.01

# {n: (A_n, B_n)}, coefficients of x^j, x^(j+2), ...: A_n starts at n's
# parity, B_n at the other.
_REDUCED = {
    2: (
        (
            -1.0 / 3.0,
            1.0 / 6.0,
        ),
        (1.0 / 2.0,),
    ),
    3: (
        (
            -13.0 / 48.0,
            1.0 / 24.0,
        ),
        (
            -1.0 / 16.0,
            1.0 / 4.0,
        ),
    ),
    4: (
        (
            1.0 / 45.0,
            -83.0 / 720.0,
            1.0 / 120.0,
        ),
        (
            -1.0 / 16.0,
            1.0 / 12.0,
        ),
    ),
    5: (
        (
            113.0 / 5760.0,
            -97.0 / 2880.0,
            1.0 / 720.0,
        ),
        (
            1.0 / 384.0,
            -1.0 / 32.0,
            1.0 / 48.0,
        ),
    ),
    6: (
        (
            -1.0 / 1575.0,
            593.0 / 67200.0,
            -253.0 / 33600.0,
            1.0 / 5040.0,
        ),
        (
            1.0 / 384.0,
            -1.0 / 96.0,
            1.0 / 240.0,
        ),
    ),
    7: (
        (
            -1873.0 / 3225600.0,
            4327.0 / 1612800.0,
            -551.0 / 403200.0,
            1.0 / 40320.0,
        ),
        (
            -1.0 / 18432.0,
            1.0 / 768.0,
            -1.0 / 384.0,
            1.0 / 1440.0,
        ),
    ),
    8: (
        (
            1.0 / 99225.0,
            -54511.0 / 203212800.0,
            20939.0 / 33868800.0,
            -5309.0 / 25401600.0,
            1.0 / 362880.0,
        ),
        (
            -1.0 / 18432.0,
            1.0 / 2304.0,
            -1.0 / 1920.0,
            1.0 / 10080.0,
        ),
    ),
}
_EXTENDED = {
    2: (
        (
            -13.0 / 12.0,
            1.0 / 6.0,
        ),
        (1.0 / 1.0,),
    ),
    3: (
        (
            -37.0 / 48.0,
            1.0 / 24.0,
        ),
        (
            -5.0 / 16.0,
            1.0 / 2.0,
        ),
    ),
    4: (
        (
            29.0 / 180.0,
            -223.0 / 720.0,
            1.0 / 120.0,
        ),
        (
            -5.0 / 16.0,
            1.0 / 6.0,
        ),
    ),
    5: (
        (
            389.0 / 2880.0,
            -7.0 / 80.0,
            1.0 / 720.0,
        ),
        (
            5.0 / 192.0,
            -5.0 / 32.0,
            1.0 / 24.0,
        ),
    ),
    6: (
        (
            -53.0 / 6300.0,
            1973.0 / 33600.0,
            -241.0 / 12600.0,
            1.0 / 5040.0,
        ),
        (
            5.0 / 192.0,
            -5.0 / 96.0,
            1.0 / 120.0,
        ),
    ),
    7: (
        (
            -24161.0 / 3225600.0,
            28099.0 / 1612800.0,
            -153.0 / 44800.0,
            1.0 / 40320.0,
        ),
        (
            -17.0 / 18432.0,
            5.0 / 384.0,
            -5.0 / 384.0,
            1.0 / 720.0,
        ),
    ),
    8: (
        (
            17.0 / 79380.0,
            -689119.0 / 203212800.0,
            133487.0 / 33868800.0,
            -13103.0 / 25401600.0,
            1.0 / 362880.0,
        ),
        (
            -17.0 / 18432.0,
            5.0 / 1152.0,
            -1.0 / 384.0,
            1.0 / 5040.0,
        ),
    ),
}

_FACT = (1.0, 1.0, 2.0, 6.0)


def _phi(n, t, a, table):
    """Phi_n(t), the n-th repeated antiderivative of f."""
    x = t / a
    x2 = x * x
    A, B = table[n]
    pa = A[-1]
    for c in A[-2::-1]:
        pa = pa * x2 + c
    pb = B[-1]
    for c in B[-2::-1]:
        pb = pb * x2 + c
    if n % 2:
        pa = pa * x
    else:
        pb = pb * x
    scale = a
    for _ in range(n):
        scale = scale * a
    lg = np.arcsinh(abs(x))
    if x < 0.0:
        lg = -lg
    return scale * (pa * np.sqrt(1.0 + x2) + pb * lg)


def k2_exact_moments(hi, hj, c, a, max_d, ek):
    """(max_d+1, max_d+1): int_0^hi int_0^hj u^p v^q f(v - u + c) dv du, in
    closed form. `c` is the source segment's start less the observer's."""
    nd = max_d + 1
    table = _EXTENDED if ek else _REDUCED
    nphi = 2 * max_d + 3
    # Phi at the four corners: [source end][observer end], start 0, end 1
    corner = np.zeros((2, 2, nphi))
    for e in range(2):
        b = c + hj if e else c
        for g in range(2):
            t = b - hi if g else b
            for n in range(2, nphi):
                corner[e, g, n] = _phi(n, t, a, table)
    powi = [1.0]
    powj = [1.0]
    for _ in range(max_d):
        powi.append(powi[-1] * hi)
        powj.append(powj[-1] * hj)

    def outer(p, m, e):
        # int_0^hi u^p Phi_m(b - u) du
        r = _FACT[p] * corner[e, 0, m + p + 1]
        for k in range(p + 1):
            r = r - _FACT[p] / _FACT[p - k] * powi[p - k] * corner[e, 1, m + k + 1]
        return r

    out = np.empty((nd, nd))
    for p in range(nd):
        for q in range(nd):
            s = 0.0
            for k in range(q + 1):
                term = _FACT[q] / _FACT[q - k] * powj[q - k] * outer(p, k + 1, 1)
                s = s - term if k % 2 else s + term
            last = _FACT[q] * outer(p, q + 1, 0)
            out[p, q] = s + last if q % 2 else s - last
    return out


def k2_grid_moments(hi, hj, c, a, max_d, ek, t01, w01):
    """The same moments on the remainder's own Gauss-Legendre grid."""
    nd = max_d + 1
    a2 = a * a
    out = np.zeros((nd, nd))
    for tq, wq in zip(t01, w01):
        u = tq * hi
        wu = wq * hi
        for tr, wr in zip(t01, w01):
            v = tr * hj
            wv = wr * hj
            d = (v - u) + c
            r2 = d * d + a2
            r = np.sqrt(r2)
            f = r
            if ek:
                f = f + a2 / (2.0 * r) - a2 * a2 / (4.0 * r2 * r)
            up = wu * f
            for p in range(nd):
                vq = wv
                for q in range(nd):
                    out[p, q] += up * vq
                    vq = vq * v
                up = up * u
    return out


def k2_pair_moments(hi, hj, c, a, max_d, ek, t01, w01):
    """-(exact - grid)/(8 pi) for one pair: times k^2, what the remainder's
    moments of that pair are short by. None outside the served range."""
    lo, top = min(hi, hj), max(hi, hj)
    if a > K2_MAX_A_OVER_H * top or lo < K2_MIN_H_RATIO * top:
        return None
    scale = -1.0 / (8.0 * np.pi)
    return scale * (
        k2_exact_moments(hi, hj, c, a, max_d, ek)
        - k2_grid_moments(hi, hj, c, a, max_d, ek, t01, w01)
    )


def add_k2(J, ks, arc, rows, cols, a, ek, t01, w01):
    """Add the k^2 term's defect to the remainder's moments `J`, in place.

    `J` is (n_k, nd, nd, n_row, n_col) complex, at the wavenumbers `ks`, for
    observer segments `rows` against source segments `cols` of one straight
    edge with segment ends `arc`. A uniform edge's pairs all take its first
    segment's length, so a pair's value does not depend on the window it is
    asked for in. Returns the number of pairs moved.
    """
    nd = J.shape[1]
    max_d = nd - 1
    if not a > 0.0 or nd > len(_FACT):
        return 0
    h_seg = np.diff(arc)
    uniform = bool(np.allclose(h_seg, h_seg[0], rtol=1e-12, atol=1e-15))
    at = {int(s): x for x, s in enumerate(cols)}
    k2 = [complex(k) * complex(k) for k in ks]
    memo = {}

    def pair(i, j):
        # j = i or i + 1; (i + 1, i) is its transpose
        key = j - i if uniform else (i, j)
        if key not in memo:
            if uniform:
                hi = hj = float(arc[1] - arc[0])
            else:
                hi = float(arc[i + 1] - arc[i])
                hj = float(arc[j + 1] - arc[j])
            memo[key] = k2_pair_moments(
                hi, hj, hi if j > i else 0.0, a, max_d, ek, t01, w01
            )
        return memo[key]

    moved = 0
    for x, i in enumerate(rows):
        i = int(i)
        for j in (i - 1, i, i + 1):
            y = at.get(j)
            if y is None:
                continue
            T = pair(min(i, j), max(i, j))
            if T is None:
                continue
            if j < i:
                T = T.T
            for m, kk in enumerate(k2):
                J[m, :, :, x, y] += kk * T
            moved += 1
    return moved
