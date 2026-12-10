"""HCA3 probe A7: what is left of the Hankel floor after grade2 (~6e-14/R1)?
Variants (stable D2): grade2 (first step = dist to {k1,k2,0}), g25 (0.25 dist),
g2ad (grade2 + every ramp panel adaptive at 1e-13), g2adL (grade2 + adaptive
ramp, left tail too)."""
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
_gs = S._gauss_segment; _ad = S._adaptive_segment; _tail0 = S._tail
K1 = K2 * np.sqrt(EPS_T)
K1 = np.conj(K1) if K1.imag > 0 else K1


def make(frac, ad):
    def tail(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
        total = 0.0; quiet = 0; z = z0
        step = panel if panel0 is None else min(panel0, panel)
        if panel0 is not None:
            step = min(step, frac * min(abs(z0 - K1), abs(z0 - K2), abs(z0)))
        for _ in range(max_panels):
            zn = z + step * direction
            c = _ad(f, z, zn, 1e-13) if (ad and step < panel) else _gs(f, z, zn)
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
    return tail

refm = {}
for pat in sys.argv[1:]:
    for fn in sorted(glob.glob(pat)):
        for r in json.load(open(fn))["res"]:
            refm[(round(np.hypot(r["rho"], r["h"]), 12), round(np.arctan2(r["h"], r["rho"]), 6))] = np.array([complex(*v) for v in r["surf"]])
V = {"grade2": make(1.0, False), "g25": make(0.25, False), "g2ad": make(1.0, True)}
print("R1       theta  ref | " + " | ".join(f"{k:>8s} err  n_ev" for k in V) + " |  J err")
for r1 in (1e-3, 1e-4, 1e-5, 1e-6):
    for th in (0.0, 0.45, 1.0, 1.3):
        rho, h = r1 * np.cos(th), r1 * np.sin(th)
        key = (round(r1, 12), round(th, 6))
        if key not in refm:
            continue
        R = refm[key]
        row = []
        with np.errstate(all="ignore"):
            for t in V.values():
                S._tail = t; NEV[0] = 0
                v = assemble(S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H"), r1)
                row.append((np.max(np.abs(v - R)) / CM, NEV[0]))
            S._tail = _tail0
            ej = np.max(np.abs(assemble(S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="J"), r1) - R)) / CM if th > 0.04 else np.nan
        print(f"{r1:8.1e} {th:5.2f}  M  | " + " | ".join(f"{e:8.1e} {n:6d}" for e, n in row) + f" | {ej:8.1e}", flush=True)
