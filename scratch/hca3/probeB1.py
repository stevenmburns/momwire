"""HCA3 probe B1: smoothness of the above surfaces near R1 = 0, Hankel band.
Chebyshev coefficient magnitudes (metric |c|/|cm|, max over 4 surfaces) of
 (a) S(R1, .) on theta in [0, atan .5] at fixed R1, degree 24 Lobatto;
 (b) S(., theta) on R1 in [0, R0] at fixed theta, degree 8, R1 = 0 node exact.
Evaluator: C++ with MW_HCA3_EVFIX=3, rtol 1e-12."""
import os
os.environ.setdefault("MW_HCA3_EVFIX", "3")
import numpy as np
from numpy.polynomial import chebyshev as C
from momwire import _sommerfeld as S
F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0); CM = OMEGA * MU0 / (4 * np.pi)
EPS_T = complex(13, -0.005 / (OMEGA * EPS0))
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")
def ev(r1, th):
    d = S.iv_surfaces_direct(EPS_T, K2, np.asarray(r1, float), np.asarray(th, float), rtol=1e-12, omega=OMEGA)
    return np.stack([d[k] for k in KEYS], axis=-1)
def lob(p):
    return np.cos(np.pi * np.arange(p + 1) / p)[::-1]
def decay(vals, p):
    c = np.linalg.solve(C.chebvander(lob(p), p), vals)
    return np.max(np.abs(c), axis=1) / CM
TS = np.arctan(0.5)
print("(a) theta decay on [0, atan .5], |c_n| for n = 0,2,4,...,24")
for r1 in (2e-3, 5e-4, 1e-4, 1e-5):
    th = 0.5 * TS * (1 + lob(24))
    print(f"R1 {r1:7.0e}: " + " ".join(f"{x:7.1e}" for x in decay(ev(np.full(25, r1), th), 24)[::2]))
print("(b) R1 decay on [0, R0], |c_n| n = 0..8")
for R0 in (1e-3, 2e-3):
    for t in (0.0, 0.1, 0.3, 0.45):
        r = 0.5 * R0 * (1 + lob(8))
        print(f"R0 {R0:5.0e} th {t:4.2f}: " + " ".join(f"{x:7.1e}" for x in decay(ev(r, np.full(9, t)), 8)))
print("(c) S - S0 at small R1, theta 0.2: |S(R1)-S(0)|/cm per surface / (k R1)")
for r1 in (1e-3, 1e-4, 1e-5, 1e-6):
    d = (ev([r1], [0.2])[0] - ev([0.0], [0.2])[0]) / CM / (K2 * r1)
    print(f"R1 {r1:6.0e}: " + " ".join(f"{abs(x):9.3e}" for x in d))
