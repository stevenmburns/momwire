"""HCA3 probe A8: the C++ evaluator (somm_six_integrals_batch, OpenMP off: T=1)
with MW_HCA3_EVFIX=$FIX vs REF-M, both forms, plus us/eval.
usage: MW_HCA3_EVFIX=0|3 OMP_NUM_THREADS=1 probeA8.py RTOL out30-*.json"""
import glob, json, sys, time
import numpy as np
from momwire import _sommerfeld as S
sys.path.insert(0, ".")
from probeA1 import assemble, EPS_T, K2, CM  # noqa
rtol = float(sys.argv[1])
rows = []
for pat in sys.argv[2:]:
    for fn in sorted(glob.glob(pat)):
        for r in json.load(open(fn))["res"]:
            rows.append((r["rho"], r["h"], np.array([complex(*v) for v in r["surf"]])))
rows.sort(key=lambda t: (np.hypot(t[0], t[1]), np.arctan2(t[1], t[0])))
print("R1        theta |   auto err  us/ev |  J err     us/ev |  H err     us/ev")
for rho, h, ref in rows:
    r1, th = np.hypot(rho, h), np.arctan2(h, rho)
    out = []
    for form in (None, "J", "H"):
        if form == "J" and th < 0.04:
            out.append((np.nan, np.nan)); continue
        if form == "H" and th > 1.5:
            out.append((np.nan, np.nan)); continue
        t0 = time.perf_counter()
        six = S._acc.somm_six_integrals_batch(EPS_T, K2, np.array([rho]), np.array([h]), rtol, S._FORM_CODE[form], 0)[0]
        dt = time.perf_counter() - t0
        out.append((np.max(np.abs(assemble(six, r1) - ref)) / CM, dt * 1e6))
    print(f"{r1:9.3e} {th:6.3f} | " + " | ".join(f"{e:8.1e} {t:7.0f}" for e, t in out), flush=True)
