"""hca2-1209 cold start: rebuild an atlas's nodes from scratch at a KNOWN layout
(the leaves and degrees of an existing HCA1 table) through momwire's own
batched C++ evaluators, timed, and compare the refit coefficients with the
stored ones.

usage: OMP_NUM_THREADS=T python cold_build.py TABLE FAM(above|below) [RTOL] [NTEST]
"""
import json
import struct
import sys
import time

import numpy as np
from numpy.polynomial import chebyshev as C

from momwire import _sommerfeld as S
from momwire import _sommerfeld_below as B

F = 7e6
EPS0 = 8.8541878188e-12
MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6
OMEGA = K2 / np.sqrt(EPS0 * MU0)
CM = OMEGA * MU0 / (4 * np.pi)
EPS_T = complex(13, -0.005 / (OMEGA * EPS0))
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")

path, fam = sys.argv[1], sys.argv[2]
RTOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-12
NTEST = int(sys.argv[4]) if len(sys.argv) > 4 else 24

b = open(path, "rb").read()
f, split, n = struct.unpack("<iii", b[4:16])
o = 16
leaves = []
for _ in range(n):
    kind, a0, a1, b0, b1, pa, pb = struct.unpack("<iddddii", b[o:o + 44])
    o += 44
    nc = (pa + 1) * (pb + 1) * 4
    c = np.frombuffer(b[o:o + nc * 16], dtype=np.complex128).reshape(pa + 1, pb + 1, 4)
    o += nc * 16
    leaves.append((kind, a0, a1, b0, b1, pa, pb, c))


def lob(p):
    return np.cos(np.pi * np.arange(p + 1) / p)[::-1] if p > 0 else np.array([0.0])


def to_r1th(kind, a, bb):
    if kind == 0:
        return a, bb
    rho = np.exp(a)
    return np.hypot(rho, bb), np.arctan2(bb, rho)


R1, TH, sl = [], [], []
rng = np.random.default_rng(1209)
for kind, a0, a1, b0, b1, pa, pb, c in leaves:
    xa, xb = lob(pa), lob(pb)
    A = 0.5 * (a0 + a1) + 0.5 * (a1 - a0) * xa
    Bv = 0.5 * (b0 + b1) + 0.5 * (b1 - b0) * xb
    AA, BB = np.meshgrid(A, Bv, indexing="ij")
    r1, th = to_r1th(kind, AA.ravel(), BB.ravel())
    ta = a0 + (a1 - a0) * rng.random(NTEST)
    tb = b0 + (b1 - b0) * rng.random(NTEST)
    r1t, tht = to_r1th(kind, ta, tb)
    s0 = len(R1)
    R1 += list(r1) + list(r1t)
    TH += list(th) + list(tht)
    sl.append((s0, len(r1), len(r1t), ta, tb))
R1 = np.array(R1)
TH = np.array(TH)
t0 = time.perf_counter()
if fam == "above":
    d = S.iv_surfaces_direct(EPS_T, K2, R1, TH, rtol=RTOL, omega=OMEGA)
else:
    d = B.iv_surfaces_direct_below(EPS_T, K2, R1, TH, rtol=RTOL, omega=OMEGA)
wall = time.perf_counter() - t0
V = np.stack([d[k] for k in KEYS], axis=1)
# refit and compare: coefficient change and validation error in the metric
worst_c = 0.0
worst_v = 0.0
for (kind, a0, a1, b0, b1, pa, pb, c), (s0, nn, nt, ta, tb) in zip(leaves, sl):
    v = V[s0:s0 + nn].reshape(pa + 1, pb + 1, 4)
    Va = np.linalg.inv(C.chebvander(lob(pa), pa))
    Vb = np.linalg.inv(C.chebvander(lob(pb), pb))
    cn = np.einsum("ia,abk,jb->ijk", Va, v, Vb)
    if fam == "above":
        w = 1.0
        wt = np.ones(nt)
    else:
        r1t, tht = to_r1th(kind, ta, tb)
        wt = np.abs(B.divide_out_below(K2, B.k_medium(EPS_T, K2), r1t * np.cos(tht), r1t * np.sin(tht))) * r1t
        w = wt.max()
    worst_c = max(worst_c, float(np.max(np.abs(cn - c)) * w / CM))
    xa = (2 * ta - (a0 + a1)) / (a1 - a0)
    xb = (2 * tb - (b0 + b1)) / (b1 - b0)
    ev = np.einsum("ni,ijk,nj->nk", C.chebvander(xa, pa), cn, C.chebvander(xb, pb))
    worst_v = max(worst_v, float(np.max(np.abs(ev - V[s0 + nn:s0 + nn + nt]) * wt[:, None]) / CM))
nodes = sum((L[5] + 1) * (L[6] + 1) for L in leaves)
print(json.dumps(dict(table=path, fam=fam, rtol=RTOL, leaves=len(leaves), nodes=nodes,
                      evals=int(R1.size), wall_s=round(wall, 3), us_per_eval=round(1e6 * wall / R1.size, 1),
                      refit_vs_stored_coef=worst_c, refit_validation_err=worst_v)))
