"""REF-M vs momwire's evaluator (rtol 1e-12, 1e-13, both contour forms) and vs
the atlas, in the stage-1 metric |dS| / |cm| (above). usage: compare_ref.py TABLE out-*.json"""
import glob, json, struct, sys
import numpy as np
from numpy.polynomial import chebyshev as C
from momwire import _sommerfeld as S
F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0); CM = OMEGA * MU0 / (4 * np.pi)
EPS_T = complex(13, -0.005 / (OMEGA * EPS0))
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")
b = open(sys.argv[1], "rb").read(); f, split, n = struct.unpack("<iii", b[4:16]); o = 16; leaves = []
for _ in range(n):
    kind, a0, a1, b0, b1, pa, pb = struct.unpack("<iddddii", b[o:o + 44]); o += 44
    nc = (pa + 1) * (pb + 1) * 4
    leaves.append((a0, a1, b0, b1, np.frombuffer(b[o:o + nc * 16], dtype=np.complex128).reshape(pa + 1, pb + 1, 4))); o += nc * 16
def atlas(r1, th):
    for a0, a1, b0, b1, c in leaves:
        if a0 <= r1 <= a1 and b0 <= th <= b1:
            xa = (2 * r1 - (a0 + a1)) / (a1 - a0); xb = (2 * th - (b0 + b1)) / (b1 - b0)
            return np.einsum("i,ijk,j->k", C.chebvander(np.array([xa]), c.shape[0] - 1)[0], c, C.chebvander(np.array([xb]), c.shape[1] - 1)[0])
    return None
def assemble(six, r1):
    k1s = K2 * K2 * EPS_T; k2s = K2 * K2
    c1 = -1j * OMEGA * MU0 / (4 * np.pi * k2s)
    cp = c1 * r1 * np.exp(1j * K2 * r1)
    v_rr, v_zz, v_rz, v_r1, v, u = six
    return np.array([cp * k1s * v_rz, cp * k1s * (v_zz + k2s * v), cp * k2s * (v_rr + u), -cp * k2s * (v_r1 + u)])
rows = []
for fn in sys.argv[2:]:
    for fns in sorted(glob.glob(fn)):
        for r in json.load(open(fns))["res"]:
            rows.append((r["rho"], r["h"], np.array([complex(*v) for v in r["surf"]])))
rows.sort(key=lambda t: (np.hypot(t[0], t[1]), np.arctan2(t[1], t[0])))
print("  R1[m]    theta  | ev1e-12   ev1e-13   evJ       evH       atlas     (|dS|/|cm| vs REF-M, max over 4 surfaces)")
for rho, h, ref in rows:
    r1, th = np.hypot(rho, h), np.arctan2(h, rho)
    out = []
    for rt in (1e-12, 1e-13):
        d = S.iv_surfaces_direct(EPS_T, K2, np.array([r1]), np.array([th]), rtol=rt, omega=OMEGA)
        v = np.array([d[k][0] for k in KEYS])
        out.append(np.max(np.abs(v - ref)) / CM)
    for form in ("J", "H"):
        try:
            six = S._six_integrals(EPS_T, K2, rho, h, rtol=1e-12, form=form)
            out.append(np.max(np.abs(assemble(six, r1) - ref)) / CM)
        except Exception:
            out.append(np.nan)
    a = atlas(r1, th)
    out.append(np.nan if a is None else np.max(np.abs(a - ref)) / CM)
    print(f"{r1:9.3e} {th:7.4f} | " + " ".join(f"{x:9.2e}" for x in out))
