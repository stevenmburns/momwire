"""HCA3 probe A2: where does the Hankel (fig-14) form's ~1/R1 floor come from?
Variants on momwire's Python evaluator at a few REF-M points (stable D2 kernel):
  base   : as shipped
  tailad : every tail panel adaptive (qtol) instead of one 24-pt Gauss rule
  segN   : finite segments adaptive at rtol 1e-14
  wayK   : a, b, c waypoints scaled (contour moved)
  sep    : left/right tail and finite parts printed separately for the 6 integrals
"""
import glob, json, sys
import numpy as np
from momwire import _sommerfeld as S
sys.path.insert(0, ".")
from probeA1 import d12_stable, assemble, EPS_T, K2, CM  # noqa
S._d12 = d12_stable

pts = []
for fn in sorted(glob.glob(sys.argv[1])):
    for r in json.load(open(fn))["res"]:
        pts.append((r["rho"], r["h"], np.array([complex(*v) for v in r["surf"]])))
pts.sort(key=lambda t: (np.hypot(t[0], t[1]), np.arctan2(t[1], t[0])))
want = [(1e-3, 0.05), (1e-3, 0.3), (1e-3, 1.0), (1e-4, 0.3)]
sel = [p for p in pts if any(abs(np.hypot(p[0], p[1]) - a) < 1e-9 and abs(np.arctan2(p[1], p[0]) - t) < 1e-6 for a, t in want)]

_gs = S._gauss_segment
_ad = S._adaptive_segment
def tail_adaptive(f, z0, direction, panel, rtol, ref_scale, panel0=None, max_panels=800):
    total = 0.0; quiet = 0; z = z0
    step = panel if panel0 is None else min(panel0, panel)
    for _ in range(max_panels):
        zn = z + step * direction
        c = _ad(f, z, zn, 1e-13)
        total = total + c; z = zn; step = min(2 * step, panel)
        sc = max(np.max(np.abs(total)), ref_scale)
        if np.max(np.abs(c)) == 0 or np.max(np.abs(c)) < 1e-16 * sc:
            quiet += 1
            if quiet >= 2:
                break
        else:
            quiet = 0
    return total

for rho, h, ref in sel:
    r1, th = np.hypot(rho, h), np.arctan2(h, rho)
    res = {}
    with np.errstate(all="ignore"):
        res["base"] = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H")
        ot = S._tail; S._tail = tail_adaptive
        res["tailad"] = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H")
        S._tail = ot
        S._adaptive_segment = lambda f, z0, z1, rtol, *a, **k: _ad(f, z0, z1, 1e-14, *a, **k)
        res["seg14"] = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="H")
        S._adaptive_segment = _ad
        resJ = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form="J")
    print(f"R1 {r1:.1e} th {th:.2f}")
    for k, v in res.items():
        e = np.abs(assemble(v, r1) - ref) / CM
        print(f"   {k:7s} surf err {np.max(e):.2e}   six rel err vs J: " + " ".join(f"{x:.1e}" for x in np.abs(v - resJ) / np.max(np.abs(resJ))))
