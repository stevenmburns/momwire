"""HCA3 probe A6: the right Hankel tail starts at waypoint d, ~1.6 % of |k1|
from the k1 branch point, and its first panel is one 24-point rule of length
0.5 kmax: a square-root singularity that close to a panel end is not
integrated to 1e-12, and the error is multiplied by the 1/x^2 size of
integrands 0 and 3 (relative ~1/(k rho)).  Probe A3 localised it: right tail
8.4e-7 off mpmath on integrands 0/3, every other piece <= 2e-12.

grade2: each tail's FIRST step = min(0.5 kmax, dist(z0, {k1, k2, 0})), then
the shipped doubling (geometric grading away from the nearest singularity).
Stable D2 throughout.  Reference: the Bessel form (theta >= 0.05) or REF-M.
usage: probeA6.py [out30-G-*.json ...]"""
import glob, json, sys
import numpy as np
from momwire import _sommerfeld as S
sys.path.insert(0, ".")
from probeA1 import d12_stable, assemble, EPS_T, K2, CM  # noqa
S._d12 = d12_stable
NEV = [0]
_f6 = S._integrand_six
def counted(lam, *a):
    NEV[0] += np.size(lam)
    return _f6(lam, *a)
S._integrand_six = counted
_gs = S._gauss_segment; _tail0 = S._tail
K1 = K2 * np.sqrt(EPS_T)
K1 = np.conj(K1) if K1.imag > 0 else K1


def tail_grade2(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
    total = 0.0; quiet = 0; z = z0
    step = panel if panel0 is None else min(panel0, panel)
    if panel0 is not None:
        step = min(step, abs(z0 - K1), abs(z0 - K2), abs(z0))
    for _ in range(max_panels):
        zn = z + step * direction
        c = _gs(f, z, zn)
        total = total + c; z = zn; step = min(2 * step, panel)
        sc = max(np.max(np.abs(total)), ref_scale)
        cm = np.max(np.abs(c))
        if cm == 0.0 or cm < rtol * sc:
            quiet += 1
            if quiet >= 2:
                break
        else:
            quiet = 0
    return total

refm = {}
for pat in sys.argv[1:]:
    for fn in sorted(glob.glob(pat)):
        for r in json.load(open(fn))["res"]:
            refm[(round(np.hypot(r["rho"], r["h"]), 12), round(np.arctan2(r["h"], r["rho"]), 6))] = np.array([complex(*v) for v in r["surf"]])

print("R1       theta  ref |  ship err  n_eval | grade2 err n_eval")
for r1 in (3.0, 0.3, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    for th in (0.0, 0.01, 0.05, 0.2, 0.45, 0.8, 1.0, 1.3):
        rho, h = r1 * np.cos(th), r1 * np.sin(th)
        key = (round(r1, 12), round(th, 6))
        with np.errstate(all="ignore"):
            if key in refm:
                R = refm[key]; src = "M"
            elif th >= 0.05:
                S._tail = _tail0
                R = assemble(S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="J"), r1); src = "J"
            else:
                R = None; src = "-"
            row = []
            for t in (_tail0, tail_grade2):
                S._tail = t; NEV[0] = 0
                v = assemble(S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H"), r1)
                row.append((v, NEV[0]))
        if R is None:
            R = row[1][0]
        e = [np.max(np.abs(v - R)) / CM for v, _ in row]
        print(f"{r1:8.1e} {th:5.2f}  {src}  | {e[0]:8.1e} {row[0][1]:7d} | {e[1]:8.1e} {row[1][1]:7d}", flush=True)
