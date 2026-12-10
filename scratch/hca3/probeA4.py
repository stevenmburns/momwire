"""HCA3 probe A4: which Hankel-tail change removes the floor, and at what cost.
Variants (stable D2 kernel throughout), vs the Bessel form (stable D2), which
REF-M confirms to <= 2.4e-12 at theta >= 0.05:
  ship   : as shipped (both tails ramp from 0.5 kmax, one 24-pt rule a panel)
  grade  : each tail's first step = min(0.5 kmax, 0.5 |z0|): panels graded to
           the distance from lam = 0 (H0/H1 log and 1/x^2 point)
  ramp_ad: every ramp panel (step < panel) adaptive at qtol
Prints max over the 4 surfaces |dS|/|cm| vs J, and integrand evaluations."""
import sys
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

def make_tail(mode):
    def tail(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
        total = 0.0; quiet = 0; z = z0
        step = panel if panel0 is None else min(panel0, panel)
        if mode == "grade" and panel0 is not None:
            step = min(step, 0.5 * abs(z0))
        for _ in range(max_panels):
            zn = z + step * direction
            if mode == "ramp_ad" and step < panel:
                c = _ad(f, z, zn, min(rtol, 1e-11))
            else:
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
    return tail

modes = ["ship", "grade", "ramp_ad"]
print("R1       theta  | " + "  ".join(f"{m:>16s}" for m in modes) + "   (err, n_eval)")
for r1 in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    for th in (0.05, 0.2, 0.45, 0.8, 1.0):
        rho, h = r1 * np.cos(th), r1 * np.sin(th)
        with np.errstate(all="ignore"):
            S._tail = _tail0
            J = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="J")
            row = []
            for m in modes:
                S._tail = make_tail(m)
                NEV[0] = 0
                v = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H")
                row.append((np.max(np.abs(assemble(v, r1) - assemble(J, r1))) / CM, NEV[0]))
        print(f"{r1:8.1e} {th:5.2f} | " + "  ".join(f"{e:8.1e} {n:7d}" for e, n in row), flush=True)
