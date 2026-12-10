"""HCA3: an above atlas (HCA1 file) vs REF-M at every REF-M point, metric
max |dS|/|cm|. usage: compare3.py TABLE out30-*.json"""
import glob, json, struct, sys
import numpy as np
from numpy.polynomial import chebyshev as C
F = 7e6; EPS0 = 8.8541878188e-12; MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6; OMEGA = K2 / np.sqrt(EPS0 * MU0); CM = OMEGA * MU0 / (4 * np.pi)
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
rows = []
for pat in sys.argv[2:]:
    for fn in sorted(glob.glob(pat)):
        for r in json.load(open(fn))["res"]:
            rows.append((np.hypot(r["rho"], r["h"]), np.arctan2(r["h"], r["rho"]), np.array([complex(*v) for v in r["surf"]])))
rows.sort(key=lambda t: (t[0], t[1]))
worst = 0
for r1, th, ref in rows:
    a = atlas(r1, th)
    e = np.nan if a is None else np.max(np.abs(a - ref)) / CM
    worst = max(worst, e) if e == e else worst
    print(f"{r1:9.3e} {th:7.4f}  atlas err {e:9.2e}")
print(f"worst {worst:.2e} over {len(rows)} points")
