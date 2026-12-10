"""HCA3 atlas builder (study): momwire's C++ evaluator (somm_six_integrals_batch /
below batch, OpenMP across nodes), stable kernel and graded Hankel tail via
MW_HCA3_EVFIX=3 (set by this script unless already set), HCA1 table format.

Two modes:
  adapt  : per box, probe degrees (P, P), keep the least degrees whose coefficient
           tail is < TOL/8 in the metric, validate on NTEST random points, raise
           by 2 on a miss, split on no convergence. Writes TABLE + TABLE.layout.json.
  refit  : take a layout.json (boxes + degrees, R1 in metres at the layout's
           frequency, rescaled by lambda for another frequency) and only evaluate
           its Lobatto nodes (+ NTEST validation points a leaf unless NTEST=0):
           the per-(frequency, soil) COLD cost. Prints one JSON line.

usage:
  build_atlas.py adapt FAM SOIL FREQ_MHZ TOL RTOL OUT [CORE_R0]
  build_atlas.py refit FAM SOIL FREQ_MHZ RTOL LAYOUT OUT [NTEST]
FAM above|below; SOIL rf|dry|lossless|sea. CORE_R0 (above): add core leaves
R1 in [0, CORE_R0] (the R1 = 0 Lobatto row is NEC eqs 169-172, exact).
"""
import json
import os
import struct
import sys
import time

os.environ.setdefault("MW_HCA3_EVFIX", "3")
import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as C  # noqa: E402

from momwire import _sommerfeld as S  # noqa: E402
from momwire import _sommerfeld_below as B  # noqa: E402

EPS0 = 8.8541878188e-12
MU0 = 1.25663706127e-6
SOILS = {"rf": (13, 0.005), "dry": (4, 0.001), "lossless": (80, 0.0), "sea": (81, 4.0)}
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")

mode, fam, soil, fmhz = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
F = fmhz * 1e6
K2 = 2 * np.pi * F / 299.8e6          # the NEC-5 seam's k (HCA2 stage1 note)
OMEGA = K2 / np.sqrt(EPS0 * MU0)
CM = OMEGA * MU0 / (4 * np.pi)
er, sig = SOILS[soil]
EPS_T = complex(er, -sig / (OMEGA * EPS0))
K_M = B.k_medium(EPS_T, K2)
N_EVAL = [0]
T_EVAL = [0.0]
rng = np.random.default_rng(1209)


def exact(r1, th, rtol):
    r1 = np.asarray(r1, float)
    th = np.asarray(th, float)
    N_EVAL[0] += r1.size
    t0 = time.perf_counter()
    if fam == "above":
        d = S.iv_surfaces_direct(EPS_T, K2, r1, th, rtol=rtol, omega=OMEGA)
        w = np.ones(r1.size)
    else:
        d = B.iv_surfaces_direct_below(EPS_T, K2, r1, th, rtol=rtol, omega=OMEGA)
        w = np.abs(B.divide_out_below(K2, K_M, r1 * np.cos(th), r1 * np.sin(th))) * r1
    T_EVAL[0] += time.perf_counter() - t0
    return np.stack([d[k] for k in KEYS], axis=1), w


def to_r1th(kind, a, b):
    if kind == "polar":
        return a, b
    rho = np.exp(a)
    return np.hypot(rho, b), np.arctan2(b, rho)


def lob(p):
    return np.cos(np.pi * np.arange(p + 1) / p)[::-1] if p > 0 else np.array([0.0])


def nodes(box, pa, pb):
    kind, a0, a1, b0, b1 = box
    A = 0.5 * (a0 + a1) + 0.5 * (a1 - a0) * lob(pa)
    Bv = 0.5 * (b0 + b1) + 0.5 * (b1 - b0) * lob(pb)
    AA, BB = np.meshgrid(A, Bv, indexing="ij")
    return to_r1th(kind, AA.ravel(), BB.ravel())


def coeffs(v, pa, pb):
    Va = np.linalg.inv(C.chebvander(lob(pa), pa))
    Vb = np.linalg.inv(C.chebvander(lob(pb), pb))
    return np.einsum("ia,abk,jb->ijk", Va, v.reshape(pa + 1, pb + 1, 4), Vb)


def evalc(c, box, a, b):
    kind, a0, a1, b0, b1 = box
    xa = (2 * a - (a0 + a1)) / (a1 - a0)
    xb = (2 * b - (b0 + b1)) / (b1 - b0)
    return np.einsum("ni,ijk,nj->nk", C.chebvander(xa, c.shape[0] - 1), c, C.chebvander(xb, c.shape[1] - 1))


def rand_in(box, n):
    kind, a0, a1, b0, b1 = box
    return a0 + (a1 - a0) * rng.random(n), b0 + (b1 - b0) * rng.random(n)


def write(path, leaves):
    with open(path, "wb") as f:
        f.write(b"HCA1")
        f.write(struct.pack("<iii", 0 if fam == "above" else 1, int(any(L["box"][0] == "slab" for L in leaves)), len(leaves)))
        for L in leaves:
            kind, a0, a1, b0, b1 = L["box"]
            c = np.ascontiguousarray(L["c"], dtype=np.complex128)
            f.write(struct.pack("<iddddii", 0 if kind == "polar" else 1, a0, a1, b0, b1, c.shape[0] - 1, c.shape[1] - 1))
            f.write(c.tobytes())


def hca2_layout_boxes():
    """HCA2's box layout (stage1.layout), unchanged."""
    boxes = []
    if fam == "above":
        r, rmax, ts = 1e-3, 31.0, np.arctan(0.5)
        while r < rmax:
            r2 = min(2 * r, rmax * 1.0001)
            boxes.append(("polar", r, r2, 0.0, ts))
            boxes.append(("polar", r, r2, ts, np.pi / 2))
            r = r2
        return boxes
    HMIN, hmax = 5e-4, 0.3
    if soil == "sea":
        rmax = np.hypot(float(os.environ.get("SEA_RHO", "5.0")), 2.0)
        r = 5e-4
        while r < rmax:
            r2 = min(2 * r, rmax * 1.0001)
            boxes.append(("polar", r, r2, np.arcsin(min(1.0, HMIN / r2)), np.pi / 2))
            r = r2
        return boxes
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


CORE_PA = int(os.environ.get("HCA3_CORE_PA", "4"))


def adapt(box, tol, rtol, out, depth=0, P=14, ntest=24):
    kind, a0, a1, b0, b1 = box
    core = kind == "polar" and a0 == 0.0
    Pa = CORE_PA if core else P
    if core:  # the core leaf reads R1 down to ~0.1 R0: keep its evaluator tight whatever the table rtol
        rtol = min(rtol, 1e-11)
    r1n, thn = nodes(box, Pa, P)
    v, w = exact(r1n, thn, rtol)
    wmax = float(np.max(w))
    c = coeffs(v, Pa, P)
    mag = np.max(np.abs(c), axis=2) * wmax / CM
    ta = np.array([mag[i:, :].max() for i in range(Pa + 1)] + [0.0])
    tb = np.array([mag[:, j:].max() for j in range(P + 1)] + [0.0])
    oka = np.nonzero(ta[1:] < tol / 8)[0]
    okb = np.nonzero(tb[1:] < tol / 8)[0]
    conv_a = (oka.size and oka[0] <= Pa - 2) or core
    if core and not oka.size:
        oka = np.array([Pa])
    conv_b = okb.size and okb[0] <= P - 2
    if core and not conv_b:
        # probe B1: theta is smooth (|c_n| ~ 1e-10 by n = 8) and the tail past
        # it is the evaluator's floor near R1 = 0, not structure: cap the degree
        okb, conv_b = np.array([12]), True
    if not (conv_a and conv_b):
        if depth >= 5:
            out.append(dict(box=box, pa=P, pb=P, c=c, err=float("nan"), fail=True))
            return
        if not conv_a and (conv_b or ta[P - 2] >= tb[P - 2]):
            m = 0.5 * (a0 + a1)
            adapt((kind, a0, m, b0, b1), tol, rtol, out, depth + 1, P, ntest)
            adapt((kind, m, a1, b0, b1), tol, rtol, out, depth + 1, P, ntest)
        else:
            m = 0.5 * (b0 + b1)
            adapt((kind, a0, a1, b0, m), tol, rtol, out, depth + 1, P, ntest)
            adapt((kind, a0, a1, m, b1), tol, rtol, out, depth + 1, P, ntest)
        return
    pa, pb = max(1, int(oka[0])), max(1, int(okb[0]))
    a, b = rand_in(box, ntest)
    if core:  # validate where the evaluator is quiet (>= 0.1 R0); R1 -> 0 is checked against REF-M
        a = a1 * (0.1 + 0.9 * rng.random(ntest))
    vt, wt = exact(*to_r1th(kind, a, b), rtol)
    while True:
        vs, _ = exact(*nodes(box, pa, pb), rtol)
        cs = coeffs(vs, pa, pb)
        err = float(np.max(np.abs(evalc(cs, box, a, b) - vt) * wt[:, None]) / CM)
        if err < tol or (pa >= 20 and pb >= 20) or (core and pb >= 20):
            break
        pa, pb = (pa if core else min(20, pa + 2)), min(20, pb + 2)
    out.append(dict(box=box, pa=pa, pb=pb, c=cs, err=err, fail=bool(err >= tol)))
    print(f"leaf {kind} a=[{a0:.4g},{a1:.4g}] b=[{b0:.4g},{b1:.4g}] p=({pa},{pb}) err={err:.2e} evals={N_EVAL[0]}",
          file=sys.stderr, flush=True)


if mode == "adapt":
    tol, rtol, outp = float(sys.argv[5]), float(sys.argv[6]), sys.argv[7]
    core_arg = sys.argv[8] if len(sys.argv) > 8 else "0"
    if core_arg == "auto":
        # the R1 -> 0 expansion's first neglected term is ~(|k1| R1)^2 log: keep
        # |k1| R0 <= 7e-4 (rf at 7 MHz: R0 = 1 mm, measured c3 ~1e-9 there)
        core_r0 = 1e-3
        while abs(K_M) * core_r0 > 7e-4:
            core_r0 *= 0.5
    else:
        core_r0 = float(core_arg)
    boxes = hca2_layout_boxes()
    if core_r0 > 0 and fam == "above":
        boxes = [b for b in boxes if b[1] >= core_r0 * 0.999]
        ts = np.arctan(0.5)
        r = core_r0
        extra = []
        while r < 1e-3 * 0.999:   # dyadic shells from R0 up to the layout's 1 mm
            extra += [("polar", r, 2 * r, 0.0, ts), ("polar", r, 2 * r, ts, np.pi / 2)]
            r *= 2
        boxes = extra + boxes
        print(f"core R0 = {core_r0:.4g} m (|k1| R0 = {abs(K_M) * core_r0:.2e}), {len(extra)} extra shells", file=sys.stderr)
        boxes = [("polar", 0.0, core_r0, 0.0, ts), ("polar", 0.0, core_r0, ts, np.pi / 2)] + boxes
    t0 = time.perf_counter()
    leaves = []
    for bx in boxes:
        adapt(bx, tol, rtol, leaves)
    wall = time.perf_counter() - t0
    write(outp, leaves)
    lay = dict(fam=fam, soil=soil, f_mhz=fmhz, tol=tol, rtol=rtol,
               leaves=[dict(box=L["box"], pa=L["pa"], pb=L["pb"]) for L in leaves])
    json.dump(lay, open(outp + ".layout.json", "w"))
    nodes_n = sum((L["pa"] + 1) * (L["pb"] + 1) for L in leaves)
    print(json.dumps(dict(mode="adapt", fam=fam, soil=soil, f_mhz=fmhz, tol=tol, rtol=rtol, leaves=len(leaves),
                          nodes=nodes_n, fails=sum(L["fail"] for L in leaves),
                          worst_err=max((L["err"] for L in leaves if L["err"] == L["err"]), default=0),
                          evals=N_EVAL[0], wall_s=round(wall, 2), eval_s=round(T_EVAL[0], 2))))
else:
    rtol, layp, outp = float(sys.argv[5]), sys.argv[6], sys.argv[7]
    ntest = int(sys.argv[8]) if len(sys.argv) > 8 else 24
    lay = json.load(open(layp))
    scale = lay["f_mhz"] / fmhz       # layouts are lambda-proportional in R1 / rho
    boxes = []
    for L in lay["leaves"]:
        kind, a0, a1, b0, b1 = L["box"]
        if kind == "polar":
            a0, a1 = a0 * scale, a1 * scale
        else:
            a0, a1, b0, b1 = a0 + np.log(scale), a1 + np.log(scale), b0 * scale, b1 * scale
        boxes.append(((kind, a0, a1, b0, b1), L["pa"], L["pb"]))
    t0 = time.perf_counter()
    R1, TH, sl = [], [], []
    for bx, pa, pb in boxes:
        r, t = nodes(bx, pa, pb)
        s0 = len(R1)
        R1 += list(r); TH += list(t)
        if ntest:
            ta, tb = rand_in(bx, ntest)
            r2, t2 = to_r1th(bx[0], ta, tb)
            R1 += list(r2); TH += list(t2)
        else:
            ta = tb = None
        sl.append((s0, (pa + 1) * (pb + 1), ta, tb))
    V, W = exact(np.array(R1), np.array(TH), rtol)
    t_eval = time.perf_counter() - t0
    leaves, worst = [], 0.0
    for (bx, pa, pb), (s0, nn, ta, tb) in zip(boxes, sl):
        cs = coeffs(V[s0:s0 + nn], pa, pb)
        leaves.append(dict(box=bx, c=cs))
        if ntest:
            vt = V[s0 + nn:s0 + nn + ntest]
            wt = W[s0 + nn:s0 + nn + ntest]
            worst = max(worst, float(np.max(np.abs(evalc(cs, bx, ta, tb) - vt) * wt[:, None]) / CM))
    wall = time.perf_counter() - t0
    write(outp, leaves)
    print(json.dumps(dict(mode="refit", fam=fam, soil=soil, f_mhz=fmhz, rtol=rtol, layout=layp, leaves=len(leaves),
                          nodes=sum((p + 1) * (q + 1) for _, p, q in boxes), evals=N_EVAL[0], ntest=ntest,
                          eval_s=round(t_eval, 3), wall_s=round(wall, 3),
                          us_per_eval=round(1e6 * t_eval / max(1, N_EVAL[0]), 1), validation_err=worst,
                          threads=os.environ.get("OMP_NUM_THREADS"), evfix=os.environ.get("MW_HCA3_EVFIX"))))
