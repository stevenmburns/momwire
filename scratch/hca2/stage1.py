"""PROBE A stage 1: accuracy and node count of 2D Chebyshev box tables of
momwire's four NEC-2 surfaces, above and below, per soil (study only).

usage: python stage1.py SOIL FAMILY [TOL] [RTOL]
  SOIL in rf dry lossless sea; FAMILY in above below
"""
import json
import os
import sys
import time

import numpy as np
from numpy.polynomial import chebyshev as C

from momwire import _sommerfeld as S
from momwire import _sommerfeld_below as B

# The NEC-5 seam's own constants, as the razor2p exe prints them (REF-1
# params line): k from the deck frequency with NEC's c = 299.8e6, omega = c k
# with c = 1/sqrt(EPS MU) (CODATA 2018), eps~ at that omega. A table built at
# k = 2 pi f / 299792458 is a different frequency by 2.5e-5 and moved dip01's
# Zin by 2e-5 -- caught by REF-1, 2026-12-08.
F = 7e6
EPS0 = 8.8541878188e-12
MU0 = 1.25663706127e-6
K2 = 2 * np.pi * F / 299.8e6
OMEGA = K2 / np.sqrt(EPS0 * MU0)
CM = OMEGA * MU0 / (4 * np.pi)
SOILS = {"rf": (13, 0.005), "dry": (4, 0.001), "lossless": (80, 0.0), "sea": (81, 4.0)}
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")

soil, fam = sys.argv[1], sys.argv[2]
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9
RTOL = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-12
er, sig = SOILS[soil]
EPS_T = complex(er, -sig / (OMEGA * EPS0))
K_M = B.k_medium(EPS_T, K2)
N_EVAL = 0
# hca2-1209: FORCE_J_R1=x evaluates every above node with R1 < x on the
# Bessel (fig-13) contour, the Hankel form's small-R1 cancellation measured
# against the fresh reference (REF-M) at 1e-6 there; the Zin move it makes is
# the sensitivity of the decks to that error.
if os.environ.get("FORCE_J_R1") and fam == "above":
    _orig_batch = S._six_integrals_batch
    _xj = float(os.environ["FORCE_J_R1"])
    def _batch_j(eps_t, k2, rho, h, rtol=1e-9, form=None, cancel_flag=0):
        rho = np.asarray(rho, float); h = np.asarray(h, float)
        out = _orig_batch(eps_t, k2, rho, h, rtol, form, cancel_flag)
        m = (np.hypot(rho, h) < _xj) & (rho >= 2 * h) & (h > 0)
        if m.any():
            out[m] = _orig_batch(eps_t, k2, rho[m], h[m], rtol, "J", cancel_flag)
        return out
    S._six_integrals_batch = _batch_j
T0 = time.time()


def exact(r1, th, rtol=RTOL):
    """(n, 4) surfaces and the (n,) metric weight |g R1| (1 above)."""
    global N_EVAL
    r1 = np.asarray(r1, float)
    th = np.asarray(th, float)
    N_EVAL += r1.size
    if fam == "above":
        d = S.iv_surfaces_direct(EPS_T, K2, r1, th, rtol=rtol, omega=OMEGA)
        w = np.ones(r1.size)
    else:
        d = B.iv_surfaces_direct_below(EPS_T, K2, r1, th, rtol=rtol, omega=OMEGA)
        rho = r1 * np.cos(th)
        h = r1 * np.sin(th)
        w = np.abs(B.divide_out_below(K2, K_M, rho, h)) * r1
    return np.stack([d[k] for k in KEYS], axis=1), w


# ---- coordinates: a box is (kind, a0, a1, b0, b1) -------------------------
#  polar: a = R1, b = theta       slab: a = log(rho), b = h
def to_r1th(kind, a, b):
    if kind == "polar":
        return a, b
    rho = np.exp(a)
    return np.hypot(rho, b), np.arctan2(b, rho)


def lob(p):
    return np.cos(np.pi * np.arange(p + 1) / p)[::-1] if p > 0 else np.array([0.0])


def sample(box, pa, pb):
    kind, a0, a1, b0, b1 = box
    xa, xb = lob(pa), lob(pb)
    A = 0.5 * (a0 + a1) + 0.5 * (a1 - a0) * xa
    Bv = 0.5 * (b0 + b1) + 0.5 * (b1 - b0) * xb
    AA, BB = np.meshgrid(A, Bv, indexing="ij")
    r1, th = to_r1th(kind, AA.ravel(), BB.ravel())
    v, _ = exact(r1, th)
    return v.reshape(pa + 1, pb + 1, 4), xa, xb


def coeffs(v, xa, xb):
    """tensor Chebyshev coefficients (pa+1, pb+1, 4) from Lobatto values."""
    Va = np.linalg.inv(C.chebvander(xa, len(xa) - 1))
    Vb = np.linalg.inv(C.chebvander(xb, len(xb) - 1))
    return np.einsum("ia,abk,jb->ijk", Va, v, Vb)


def evalc(c, box, a, b):
    kind, a0, a1, b0, b1 = box
    xa = (2 * a - (a0 + a1)) / (a1 - a0)
    xb = (2 * b - (b0 + b1)) / (b1 - b0)
    Ta = C.chebvander(xa, c.shape[0] - 1)
    Tb = C.chebvander(xb, c.shape[1] - 1)
    return np.einsum("ni,ijk,nj->nk", Ta, c, Tb)


PMAX = 20
NTEST = 24
rng = np.random.default_rng(1208)


def rand_in(box, n):
    kind, a0, a1, b0, b1 = box
    return a0 + (a1 - a0) * rng.random(n), b0 + (b1 - b0) * rng.random(n)


def build(box, depth=0, out=None, tol=None):
    """Adaptive: probe at PMAX, pick the least degrees whose coefficient tail
    is under TOL/8 (in the metric), re-sample at those degrees, validate on
    NTEST random points, raise by 2 on a miss, split on no convergence."""
    if out is None:
        out = []
    if tol is None:
        tol = TOL
    kind, a0, a1, b0, b1 = box
    v, xa, xb = sample(box, PMAX, PMAX)
    # metric weight at the box's worst corner, conservative: max over nodes
    AA, BB = np.meshgrid(0.5 * (a0 + a1) + 0.5 * (a1 - a0) * xa,
                         0.5 * (b0 + b1) + 0.5 * (b1 - b0) * xb, indexing="ij")
    r1n, thn = to_r1th(kind, AA.ravel(), BB.ravel())
    if fam == "above":
        wmax = 1.0
    else:
        wmax = float(np.max(np.abs(B.divide_out_below(K2, K_M, r1n * np.cos(thn), r1n * np.sin(thn))) * r1n))
    c = coeffs(v, xa, xb) * wmax / CM
    mag = np.max(np.abs(c), axis=2)  # (PMAX+1, PMAX+1)
    # tail = largest coefficient at or past index i (a max, not a sum: the
    # reference's own ~1e-11 noise would otherwise add up over 400 entries)
    tail_a = np.array([mag[i:, :].max() for i in range(PMAX + 1)] + [0.0, 0.0])
    tail_b = np.array([mag[:, j:].max() for j in range(PMAX + 1)] + [0.0, 0.0])
    ok_a = np.nonzero(tail_a[1:PMAX + 2] < tol / 8)[0]
    ok_b = np.nonzero(tail_b[1:PMAX + 2] < tol / 8)[0]
    conv_a = ok_a.size and ok_a[0] <= PMAX - 3
    conv_b = ok_b.size and ok_b[0] <= PMAX - 3
    if not (conv_a and conv_b):
        if depth >= 4:
            out.append(dict(box=box, pa=PMAX, pb=PMAX, err=float("nan"), fail=True, c=coeffs(v, xa, xb), tol=tol))
            return out
        if not conv_a and (conv_b or tail_a[PMAX - 3] >= tail_b[PMAX - 3]):
            m = 0.5 * (a0 + a1)
            build((kind, a0, m, b0, b1), depth + 1, out, tol)
            build((kind, m, a1, b0, b1), depth + 1, out, tol)
        else:
            m = 0.5 * (b0 + b1)
            build((kind, a0, a1, b0, m), depth + 1, out, tol)
            build((kind, a0, a1, m, b1), depth + 1, out, tol)
        return out
    pa, pb = max(2, int(ok_a[0])), max(2, int(ok_b[0]))
    a, b = rand_in(box, NTEST)
    r1t, tht = to_r1th(kind, a, b)
    vt, wt = exact(r1t, tht)
    while True:
        vs, xa2, xb2 = sample(box, pa, pb)
        cs = coeffs(vs, xa2, xb2)
        err = np.max(np.abs(evalc(cs, box, a, b) - vt) * wt[:, None]) / CM
        if err < tol or (pa >= PMAX and pb >= PMAX):
            break
        pa, pb = min(PMAX, pa + 2), min(PMAX, pb + 2)
    out.append(dict(box=box, pa=pa, pb=pb, err=float(err), c=cs, fail=bool(err >= tol), tol=tol))
    print(f"leaf {kind} a=[{a0:.4g},{a1:.4g}] b=[{b0:.4g},{b1:.4g}] p=({pa},{pb}) err={err:.2e} evals={N_EVAL} t={time.time()-T0:.0f}s", file=sys.stderr, flush=True)
    return out


HMIN = 5e-4
# the brief's sea domain is rho <= 5 m; sea16's radials reach 13.9 m apart
import os
SEA_RHO = float(os.environ.get('SEA_RHO', '5.0'))


def layout():
    boxes = []
    if fam == "above" or soil == "sea":
        rmax = 31.0 if fam == "above" else np.hypot(SEA_RHO, 2.0)
        r = 1e-3 if fam == "above" else 5e-4
        # hca2-1209: SMALL_K=k builds only the k dyadic shells BELOW 1 mm
        # (R1 in [1e-3 2^-k, 1e-3)), exact doublings onto the main table's
        if fam == "above" and os.environ.get("SMALL_K"):
            r = 1e-3 * 2.0 ** -int(os.environ["SMALL_K"])
            rmax = 1e-3 / 1.0001
        # theta split at atan(1/2): the above evaluator switches contour form
        # (Bessel for rho < 2h, Hankel otherwise) there, and the two forms
        # differ at the 1e-9 level near R1 = 1e-3; a box edge on the seam
        # keeps the seam out of every interpolant.
        ts = np.arctan(0.5) if fam == "above" else None
        while r < rmax:
            r2 = min(2 * r, rmax * 1.0001)
            if ts is None:
                # below: the domain's h >= 5e-4 (the below contour refuses
                # h = 0, its grazing floor is 1/60 deg)
                boxes.append(("polar", r, r2, np.arcsin(min(1.0, HMIN / r2)), np.pi / 2))
            else:
                # 1e-9 rad either side: AT the seam rho < 2h is a rounding
                # coin-flip, and the two forms differ by up to ~1e-8 (in
                # |dS|/cm) at R1 < 5 cm, so an edge node there broke the fit
                # (the six failed leaves of the first build). A query in the
                # 2e-9 rad gap falls back to the grid and is counted.
                boxes.append(("polar", r, r2, 0.0, ts - 1e-9))
                boxes.append(("polar", r, r2, ts + 1e-9, np.pi / 2))
            r = r2
        return boxes
    # below, rf / dry / lossless: polar to 1.2 m (theta capped by h <= 0.3),
    # then (log rho, h) slabs, dyadic in rho, to rho = 20 m
    hmax = 0.3
    r = 5e-4
    while r < 1.2:
        r2 = min(2 * r, 1.2)
        thmax = np.pi / 2 if r2 <= hmax else np.arcsin(min(1.0, hmax / r))
        boxes.append(("polar", r, r2, np.arcsin(min(1.0, HMIN / r2)), thmax))
        r = r2
    rho = np.sqrt(1.2**2 - hmax**2) * 0.999
    while rho < 20.0:
        r2 = min(2 * rho, 20.0 * 1.0001)
        boxes.append(("slab", np.log(rho), np.log(r2), HMIN, hmax))
        rho = r2
    return boxes


def domain_points(n):
    """log-uniform rho in [1e-3, rho_max], s in [5e-4, s_max] (the brief's)."""
    if fam == "above" and os.environ.get("SMALL_K"):
        lo = 1e-3 * 2.0 ** -int(os.environ["SMALL_K"])
        r1 = np.exp(rng.uniform(np.log(lo), np.log(1e-3), n))
        th = rng.uniform(0, np.pi / 2, n)
        return r1 * np.cos(th), r1 * np.sin(th)
    if fam == "above":
        rmx, smx = 20.0, 23.0
    elif soil == "sea":
        rmx, smx = SEA_RHO, 2.0
    else:
        rmx, smx = 20.0, 0.3
    rho = np.exp(rng.uniform(np.log(1e-3), np.log(rmx), n))
    s = np.exp(rng.uniform(np.log(5e-4), np.log(smx), n))
    return rho, s


def locate(leaves, r1, th):
    """value at (r1, th) from the leaf containing it."""
    out = np.full((r1.size, 4), np.nan, complex)
    rho, h = r1 * np.cos(th), r1 * np.sin(th)
    for L in leaves:
        kind, a0, a1, b0, b1 = L["box"]
        if kind == "polar":
            a, b = r1, th
        else:
            a, b = np.log(np.maximum(rho, 1e-300)), h
        m = (a >= a0) & (a <= a1) & (b >= b0) & (b <= b1) & np.isnan(out[:, 0])
        if kind == "slab":
            m &= r1 > 1.2
        elif fam == "below" and soil != "sea":
            m &= r1 <= 1.2
        if m.any():
            out[m] = evalc(L["c"], L["box"], a[m], b[m])
    return out


def noise_floor(box):
    """the reference's own non-smoothness: a degree-8 fit on a box 1e-3 of the
    shell's size (any smooth function is exact there to << 1e-12) misfits
    only by the evaluator's pointwise noise. Three spots, max."""
    kind, a0, a1, b0, b1 = box
    nf = 0.0
    for fa, fb in ((0.3, 0.2), (0.5, 0.6), (0.7, 0.9)):
        ca, cb = a0 + fa * (a1 - a0), b0 + fb * (b1 - b0)
        ha, hb = 5e-4 * (a1 - a0), 5e-4 * (b1 - b0)
        sb = (kind, ca - ha, ca + ha, cb - hb, cb + hb)
        vs, xa2, xb2 = sample(sb, 8, 8)
        cs = coeffs(vs, xa2, xb2)
        a, b = rand_in(sb, 16)
        r1t, tht = to_r1th(kind, a, b)
        vt, wt = exact(r1t, tht)
        nf = max(nf, float(np.max(np.abs(evalc(cs, sb, a, b) - vt) * wt[:, None]) / CM))
    return nf


t0 = time.time()
leaves = []
floors = []
for bx in layout():
    nf = noise_floor(bx)
    tol_eff = max(TOL, 3.0 * nf)
    floors.append((bx[0], bx[1], bx[2], nf, tol_eff))
    print(f"shell {bx[0]} a=[{bx[1]:.4g},{bx[2]:.4g}] noise floor {nf:.2e} tol_eff {tol_eff:.2e}", file=sys.stderr, flush=True)
    leaves += build(bx, tol=tol_eff)
t_build = time.time() - t0
nodes = sum((L["pa"] + 1) * (L["pb"] + 1) for L in leaves)
fails = sum(L["fail"] for L in leaves)

# domain test, independent points, reference at RTOL and RTOL/10
rho, s = domain_points(3000)
r1 = np.hypot(rho, s)
th = np.arctan2(s, rho)
ve, w = exact(r1, th)
ve2, _ = exact(r1, th, rtol=RTOL / 10)
vt = locate(leaves, r1, th)
e = np.abs(vt - ve) * w[:, None] / CM
eref = np.abs(ve2 - ve) * w[:, None] / CM
worst = int(np.nanargmax(np.max(e, axis=1)))
res = dict(
    soil=soil, fam=fam, tol=TOL, rtol=RTOL, eps_t=[EPS_T.real, EPS_T.imag],
    leaves=len(leaves), nodes=nodes, fails=fails, build_s=round(t_build, 1),
    n_exact_evals=N_EVAL,
    domain_max_err=[float(np.nanmax(e[:, k])) for k in range(4)],
    domain_p99_err=[float(np.nanpercentile(e[:, k], 99)) for k in range(4)],
    uncovered=int(np.isnan(vt[:, 0]).sum()),
    ref_rtol_move=[float(np.max(eref[:, k])) for k in range(4)],
    worst_at=dict(rho=float(rho[worst]), s=float(s[worst])),
    degrees=sorted({(L["pa"], L["pb"]) for L in leaves}),
    by_r1_decade={f"{lo:g}-{lo*10:g}": [int(((r1 >= lo) & (r1 < lo * 10)).sum()),
                   float(np.nanmax(np.max(e[(r1 >= lo) & (r1 < lo * 10)], axis=1), initial=0.0)),
                   float(np.max(np.max(eref[(r1 >= lo) & (r1 < lo * 10)], axis=1), initial=0.0))]
                  for lo in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)},
    nodes_by_shell={f"{L0:g}": int(sum((L["pa"] + 1) * (L["pb"] + 1) for L in leaves if L["box"][0] == "polar" and abs(L["box"][1] - L0) < 1e-15 or (L["box"][0] == "polar" and L0 <= L["box"][1] < 2 * L0)))
                    for L0 in sorted({L["box"][1] for L in leaves if L["box"][0] == "polar"})[:0]},
    noise_floors=floors,
    nodes_at_tol=int(sum((L['pa'] + 1) * (L['pb'] + 1) for L in leaves if L['tol'] <= TOL)),
    nodes_noise_limited=int(sum((L['pa'] + 1) * (L['pb'] + 1) for L in leaves if L['tol'] > TOL)),
    fail_leaves=[(L["box"][0], round(L["box"][1], 6), round(L["box"][2], 6), round(L["box"][3], 4), round(L["box"][4], 4), L["err"]) for L in leaves if L["fail"]],
    max_degree=max(max(L["pa"], L["pb"]) for L in leaves),
)
print(json.dumps(res))

# ---- the table for the C++ study hook (binary, little-endian) -------------
# header: b"HCA1", int32 fam (0 above, 1 below), int32 split_polar (1 when the
# below layout switches polar -> slab at R1 = 1.2 m), int32 n_leaves; per leaf:
# int32 kind (0 polar, 1 slab), f64 a0 a1 b0 b1, int32 pa pb, then
# (pa+1)(pb+1)*4 complex128 coefficients in C order (i, j, surface).
import struct

with open(f"runs/table-{soil}-{fam}-{TOL:g}{os.environ.get('TABLE_SUFFIX', '')}.bin", "wb") as fh:
    split = int(fam == "below" and soil != "sea")
    fh.write(b"HCA1" + struct.pack("<iii", 0 if fam == "above" else 1, split, len(leaves)))
    for L in leaves:
        kind, a0, a1, b0, b1 = L["box"]
        fh.write(struct.pack("<iddddii", 0 if kind == "polar" else 1, a0, a1, b0, b1, L["pa"], L["pb"]))
        fh.write(np.ascontiguousarray(L["c"], dtype=np.complex128).tobytes())
