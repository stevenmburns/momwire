"""HCA3 probe A5: the Hankel form with the POLE PART of H1(2) removed.

½H1(2)(x)/x = j/(pi x^2) + (log + regular).  In integrands 0 and 3 the pole
part multiplies D2 e lam^3, giving (j/(pi rho^2)) D2 e^{-g2 h} lam -- odd in lam
and analytic between the Hankel contour and its reflection (no pole at 0: the
lam^3 kills it), decaying like lam^-2 on any arc in Re lam > 0 even at h = 0.
Its contour integral is therefore EXACTLY zero; numerically it is the
O(1/(k rho^2)) piece that has to cancel down to the O(1/R1) answer.  Same for
integrand 2 (j/(pi x) times D2 g2 e lam^2 -> odd, analytic).  So drop it.
Variants vs the Bessel form (stable D2): ship (shipped tails), pole (pole part
dropped, shipped tails, no other change)."""
import sys
import numpy as np
from scipy.special import hankel2
from momwire import _sommerfeld as S
sys.path.insert(0, ".")
from probeA1 import d12_stable, assemble, EPS_T, K2, CM  # noqa
S._d12 = d12_stable
NEV = [0]
_f6 = S._integrand_six


def f6_pole(lam, rho, h, k1, k2, form):
    if form == "J":
        return _f6(lam, rho, h, k1, k2, form)
    lam = np.asarray(lam, dtype=np.complex128)
    d1, d2, g2 = S._d12(lam, k1, k2)
    e = np.exp(-g2 * h)
    x = lam * rho
    b0 = 0.5 * hankel2(0, x)
    b1x = 0.5 * hankel2(1, x) / x - 1j / (np.pi * x * x)   # pole part removed
    l2 = lam * lam; l3 = l2 * lam; common = d2 * e
    return np.stack([common * (b1x - b0) * l3, common * g2 * g2 * b0 * lam,
                     common * g2 * (b1x * x) * l2, -common * b1x * l3,
                     common * b0 * lam, d1 * e * b0 * lam])

MODE = ["ship"]
def counted(lam, *a):
    NEV[0] += np.size(lam)
    return (f6_pole if MODE[0] == "pole" else _f6)(lam, *a)
S._integrand_six = counted

print("R1       theta  |  ship err  n_eval |  pole err  n_eval")
for r1 in (3e1, 3.0, 0.3, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    for th in (0.0, 0.01, 0.05, 0.2, 0.45, 0.8, 1.0, 1.3):
        rho, h = r1 * np.cos(th), r1 * np.sin(th)
        with np.errstate(all="ignore"):
            MODE[0] = "ship"
            J = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="J") if th >= 0.05 else None
            row = []
            for m in ("ship", "pole"):
                MODE[0] = m; NEV[0] = 0
                v = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H")
                row.append((v, NEV[0]))
        if J is None:
            J = row[1][0]   # th < 0.05: no Bessel reference; report ship vs pole
        errs = [np.max(np.abs(assemble(v, r1) - assemble(J, r1))) / CM for v, _ in row]
        print(f"{r1:8.1e} {th:5.2f} | {errs[0]:8.1e} {row[0][1]:7d} | {errs[1]:8.1e} {row[1][1]:7d}", flush=True)
