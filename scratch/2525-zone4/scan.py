"""momwire#2525 item 3: near-field ground-part error vs height, and the grid's
own surface error along the same query curve, per SommerfeldGrid region.

Reuses the merged gate's known current and direct-integral truth
(tests/test_near_field_direct_sommerfeld_2525.py), with the observers taken
to z = 40 m. The lattice variant comes from the study hook
(MOMWIRE_SOMM_STUDY, see src/momwire/_sommerfeld.py); run with
MOMWIRE_SOMM_CACHE=0 so no disk table filled on another lattice is read.

    python scan.py RHO [--surf] [--json out.json]
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import test_near_field_direct_sommerfeld_2525 as T  # noqa: E402

from momwire import _field_point, _sommerfeld  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rho", type=float)
ap.add_argument("--surf", action="store_true", help="also the raw surface error")
ap.add_argument("--zmax", type=float, default=40.0)
ap.add_argument("--json", default=None)
args = ap.parse_args()

T.Z_OBS = np.arange(0.25, args.zmax + 1e-9, 0.25)
rho = args.rho
lam = T.LAM
print(
    f"rho={rho} m ({rho / lam:.3f} lam)  study={os.environ.get('MOMWIRE_SOMM_STUDY', '')}"
    f"  bucket={_sommerfeld._SOMM_EPS_IM_BUCKET}  cache={os.environ.get('MOMWIRE_SOMM_CACHE')}"
)

t0 = time.perf_counter()
_, z_src, p = T._elements()
ref = T.reflected_reference(T.Z_OBS, rho, z_src, p)
t1 = time.perf_counter()
mw = T.momwire_ground_part(rho)
t2 = time.perf_counter()
print(f"reference {t1 - t0:.1f} s, momwire ground part {t2 - t1:.1f} s")

zc = 0.5 * sum(T.WIRE)
h = T.Z_OBS + zc
r1 = np.hypot(rho, h)
th = np.degrees(np.arctan2(h, rho))

grid = _field_point._reflected_wave_grid(
    np.c_[np.zeros_like(T.Z_OBS), np.full_like(T.Z_OBS, rho), T.Z_OBS],
    np.c_[np.zeros_like(z_src), np.zeros_like(z_src), z_src],
    T.EPS_T,
    0.0,
    T.K,
    T.OMEGA,
    _sommerfeld._MU0,
)
print(
    f"grid r1_max {grid.r1_max / lam:.2f} lam, r_near {grid.r_near / lam:.2f} lam;"
    " regions (R1 lam, theta deg, dR1 lam, dtheta deg, nodes):"
)
for i, reg in enumerate(grid._regions):
    print(
        f"  zone {i + 1}: R1 {reg['r0'] / lam:.3f}..{(reg['r0'] + reg['dr'] * (reg['n_r'] - 1)) / lam:.3f}"
        f"  th {math.degrees(reg['th0']):.0f}..{math.degrees(reg['th0'] + reg['dth'] * (reg['n_th'] - 1)):.0f}"
        f"  dR1 {reg['dr'] / lam:.4f}  dth {math.degrees(reg['dth']):.3f}  nodes {reg['n_r'] * reg['n_th']}"
    )


def zone_of(r, t):
    rb, rn = grid.r_break, grid.r_near
    steep = t >= 30.0
    if r <= rb:
        return 2 if steep else 1
    if r <= rn:
        return 4 if steep else 3
    return 6 if steep else 5


out = {"rho": rho, "study": os.environ.get("MOMWIRE_SOMM_STUDY", ""), "rows": []}
errs = {}
for i, name in enumerate(T.COMPONENTS):
    d = np.abs(mw[i] - ref[i])
    errs[name] = {
        "l2": float(np.linalg.norm(mw[i] - ref[i]) / np.linalg.norm(ref[i])),
        "pt_over_max": d / np.max(np.abs(ref[i])),
        "pt_local": d / np.abs(ref[i]),
    }
print("rel L2: " + "  ".join(f"{n} {errs[n]['l2']:.2e}" for n in T.COMPONENTS))
out["l2"] = {n: errs[n]["l2"] for n in T.COMPONENTS}

surf_err = None
if args.surf:
    # The grid's own error at the wire centre's (R1, theta), against the
    # direct evaluator at the exact eps_t.
    t3 = time.perf_counter()
    direct = _sommerfeld.iv_surfaces_direct(
        T.EPS_T, T.K, r1, np.radians(th), rtol=1e-8, omega=T.OMEGA
    )
    interp = grid.eval(r1, np.radians(th))
    surf_err = {}
    for key in direct:
        if key not in interp:
            continue
        scale = np.max(np.abs(direct[key]))
        surf_err[key] = np.abs(interp[key] - direct[key]) / scale
    print(f"direct surfaces {time.perf_counter() - t3:.1f} s")

# Bin by h in 0.5 lambda bands: worst pointwise |d| / max|ref| per component.
edges = np.arange(0.5, h.max() / lam + 0.5, 0.25) * lam
hdr = f"{'h/lam':>11} {'th deg':>11} {'R1/lam':>11} zone  " + "  ".join(
    f"{n:>8}" for n in T.COMPONENTS
)
if surf_err:
    hdr += "  " + "  ".join(f"{k:>8}" for k in surf_err)
print("worst pointwise |d|/max|ref| per band (surface err: |d|/max over the curve)")
print(hdr)
for a, b in zip(edges[:-1], edges[1:], strict=True):
    m = (h >= a) & (h < b)
    if not m.any():
        continue
    zones = sorted({zone_of(r, t) for r, t in zip(r1[m], th[m], strict=True)})
    row = {
        "h_lo": a / lam,
        "h_hi": b / lam,
        "zones": zones,
        **{n: float(errs[n]["pt_over_max"][m].max()) for n in T.COMPONENTS},
    }
    line = (
        f"{a / lam:5.2f}-{b / lam:5.2f} {th[m].min():5.1f}-{th[m].max():5.1f}"
        f" {r1[m].min() / lam:5.2f}-{r1[m].max() / lam:5.2f} {','.join(map(str, zones)):>4}  "
        + "  ".join(f"{row[n]:8.1e}" for n in T.COMPONENTS)
    )
    if surf_err:
        for k, v in surf_err.items():
            row["s_" + k] = float(v[m].max())
        line += "  " + "  ".join(f"{row['s_' + k]:8.1e}" for k in surf_err)
    out["rows"].append(row)
    print(line)

if args.json:
    Path(args.json).write_text(json.dumps(out, indent=1))
