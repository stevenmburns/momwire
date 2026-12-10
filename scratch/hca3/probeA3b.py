"""HCA3 probe A3b (grade2 tails): the Hankel form piece by piece, double (momwire's own
quadrature) vs mpmath on the SAME contour pieces, at one (R1, theta).
usage: probeA3.py R1 THETA"""
import sys
import numpy as np
import mpmath as mp
from momwire import _sommerfeld as S
sys.path.insert(0, ".")
from probeA1 import d12_stable, EPS_T, K2  # noqa
S._d12 = d12_stable
mp.mp.dps = 30
r1 = float(sys.argv[1]); th = float(sys.argv[2])
rho, h = r1 * np.cos(th), r1 * np.sin(th)
k2 = K2
k1 = k2 * np.sqrt(EPS_T)
if k1.imag > 0:
    k1 = np.conj(k1)

# ---- reproduce the waypoints exactly as _six_integrals does
scale = max(rho, h); panel = 0.2 * np.pi / scale
kmax = max(abs(k1), k2); kcap = 1.2 * k2 + 50.0 / scale
r1h = np.hypot(rho, h)
dr = (h - 1j * rho) / r1h; dl = (-h - 1j * rho) / r1h
a = -0.4j * k2; b = (0.6 + 0.2j) * k2; c = (1.02 + 0.2j) * k2
k1_dead = k1.real * h - k1.imag * rho >= 50.0
cap_d = kcap if (k1_dead or abs(k1) > 200 * k2) else max(kcap, 1.01 * k1.real)
d = 1.01 * k1.real + 0.99j * max(k1.imag, -cap_d) if 1.01 * k1.real <= cap_d else cap_d + 0j
if d.real < 1.1 * k2:
    d = 1.1 * k2 + 1j * d.imag

f = lambda lam: S._integrand_six(lam, rho, h, k1, k2, "H")
qtol = 1e-12
pieces = {}
pieces["ab"] = S._adaptive_segment(f, a, b, qtol)
pieces["bc"] = S._adaptive_segment(f, b, c, qtol)
pieces["cd"] = S._adaptive_segment(f, c, d, qtol)
ref = np.max(np.abs(pieces["ab"] + pieces["bc"] + pieces["cd"]))
dist = lambda z: min(abs(z - k1), abs(z - k2), abs(z))
pieces["R"] = S._tail(f, d, dr, panel, 1e-12, ref, panel0=min(0.5 * kmax, dist(d)))
pieces["L"] = -S._tail(f, a, dl, panel, 1e-12, ref, panel0=min(0.5 * kmax, dist(a)))

# ---- mpmath on the same pieces
K1 = mp.mpc(k1.real, k1.imag); K2m = mp.mpf(k2)
def gam(lam, k):
    return mp.sqrt(-1j * (lam - k)) * mp.sqrt(1j * (lam + k))
def F(lam):
    g1 = gam(lam, K1); g2 = gam(lam, K2m)
    k1s, k2s = K1 * K1, K2m * K2m; ks = k1s + k2s
    s = g1 + g2; q = k1s * g2 + k2s * g1
    d1 = 2 * (k1s * g2 - k2s * g1) / (s * g2 * ks)
    d2 = 2 * k2s * (k1s - k2s) / (s * q * g2 * ks)
    e = mp.exp(-g2 * h); x = lam * rho
    b0 = mp.hankel2(0, x) / 2; b1x = mp.hankel2(1, x) / 2 / x
    l2 = lam * lam; l3 = l2 * lam; cc = d2 * e
    return [cc * (b1x - b0) * l3, cc * g2 * g2 * b0 * lam, cc * g2 * (b1x * x) * l2, -cc * b1x * l3, cc * b0 * lam, d1 * e * b0 * lam]
def mq(z0, z1):
    out = []
    cache = {}
    def fc(t):
        key = (t.real, t.imag)
        if key not in cache:
            cache[key] = F(t)
        return cache[key]
    pts = [mp.mpc(z0.real, z0.imag)]
    # split long pieces geometrically
    out = [mp.mpc(0)] * 6
    for q in range(6):
        out[q] = mp.quad(lambda t: fc(t)[q], [mp.mpc(z0.real, z0.imag), mp.mpc(z1.real, z1.imag)])
    return np.array([complex(v) for v in out])
def mtail(z0, direc):
    # integrate z0 -> z0 + direc*T in geometric pieces until negligible
    tot = np.zeros(6, complex); s0 = 0.0; step = min(0.5 * kmax, 0.5 * min(abs(z0 - k1), abs(z0 - k2), abs(z0)))
    for _ in range(200):
        s1 = s0 + step
        c_ = mq(z0 + direc * s0, z0 + direc * s1)
        tot += c_; s0 = s1; step = min(2 * step, panel)
        if np.max(np.abs(c_)) < 1e-22 * max(np.max(np.abs(tot)), 1):
            break
    return tot
mpp = {"ab": mq(a, b), "bc": mq(b, c), "cd": mq(c, d), "R": mtail(d, dr), "L": -mtail(a, dl)}
tot_d = sum(pieces.values()); tot_m = sum(mpp.values())
J = S._six_integrals(EPS_T, k2, rho, h, rtol=1e-12, form="J")
sc = np.max(np.abs(J))
print(f"R1 {r1} th {th}   |J| scale {sc:.3e}")
for k in pieces:
    print(f"  {k:3s} |piece|/scale " + " ".join(f"{x:8.1e}" for x in np.abs(mpp[k]) / sc) + "   dbl-mp " + " ".join(f"{x:8.1e}" for x in np.abs(pieces[k] - mpp[k]) / sc))
print("  sum: mp vs J " + " ".join(f"{x:8.1e}" for x in np.abs(tot_m - J) / sc))
print("  sum: dbl vs J " + " ".join(f"{x:8.1e}" for x in np.abs(tot_d - J) / sc))
