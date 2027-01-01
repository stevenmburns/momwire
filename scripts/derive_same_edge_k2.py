"""Derive the same-edge k^2 term's antiderivatives (momwire#2471).

    python scripts/derive_same_edge_k2.py          # needs sympy

Prints the coefficient rows that `src/momwire/_bspline_same_edge_k2.py` and
`src/momwire/_bspline_same_edge_k2_inline.h` both carry, and re-checks each
by differentiation. The derivation is in
`docs/2027-01-01-bs2-same-edge-k2-2471.md`.

With x = t/a, the n-th repeated antiderivative of the k^2 kernel f is

    Phi_n(t) = a^(n+1) [ A_n(x) sqrt(1 + x^2) + B_n(x) asinh(x) ],

A_n and B_n polynomials in x (A_n of n's parity, B_n of the other). Reduced:
f = R. Extended: f = R + a^2/(2R) - a^4/(4R^3).
"""

import sympy as sp

x = sp.Symbol("x", real=True)
c = sp.Symbol("c")
N_MAX = 8  # p + q + 2 at max_d = 3


def integrate_pair(A, B):
    """(A1, B1) with (A1 S + B1 L)' = A S + B L, S = sqrt(1+x^2), L = asinh x."""
    B1 = sp.integrate(B, x)
    n = max(sp.degree(A, x), sp.degree(B, x)) + 1
    cs = sp.symbols(f"y0:{n + 1}")
    A1 = sum(ci * x**i for i, ci in enumerate(cs))
    eq = sp.diff(A1, x) * (1 + x**2) + A1 * x + B1 + c - A * (1 + x**2)
    (s,) = sp.solve(sp.Poly(sp.expand(eq), x).coeffs(), [*cs, c], dict=True)
    return sp.expand(A1.subs(s)), sp.expand((B1 + c).subs(s))


def family(A, B):
    """{n: (A_n, B_n)} for n = 2..N_MAX from Phi_2."""
    out = {2: (sp.expand(A), sp.expand(B))}
    for n in range(3, N_MAX + 1):
        out[n] = integrate_pair(*out[n - 1])
    return out


def check(fam, f):
    S, L = sp.sqrt(1 + x**2), sp.asinh(x)
    for n, (A, B) in fam.items():
        assert sp.simplify(sp.diff(A * S + B * L, x, n) - f) == 0, n


def row(P, parity):
    """P's coefficients of x^parity, x^(parity+2), ... over one denominator."""
    top = int(sp.degree(P, x))
    cs = [sp.Rational(P.coeff(x, k)) for k in range(parity, top + 1, 2)]
    assert sp.expand(P - sum(v * x ** (parity + 2 * i) for i, v in enumerate(cs))) == 0
    return [(int(v.p), int(v.q)) for v in cs]


def main():
    S = sp.sqrt(1 + x**2)
    reduced = family((1 + x**2) / 6 - sp.Rational(1, 2), x / 2)
    extended = family((1 + x**2) / 6 - sp.Rational(5, 4), x)
    check(reduced, S)
    check(extended, S + 1 / (2 * S) - 1 / (4 * S**3))
    for name, fam in (("reduced", reduced), ("extended", extended)):
        for n, (A, B) in fam.items():
            print(name, n, "A", row(A, n % 2), "B", row(B, 1 - n % 2))


if __name__ == "__main__":
    main()
