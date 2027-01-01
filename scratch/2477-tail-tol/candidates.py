"""Candidate tail stops for the Hankel form (Python twin), digits and panels on
REF-I. usage: candidates.py ref2309_REF-I.json. base: the head-relative stop;
k2R1 / k1R1: rtol scaled by it; runjoint: both tails stop together on their
joint sum; sep3: each stops on the joint sum, capped at its own scale (built)."""

import json
import math
import sys
import numpy as np
import momwire._sommerfeld as S

K2 = 2 * math.pi
OM = K2 * S._C_LIGHT
KEYS = ("IrhoV", "IzV", "IrhoH", "IphiH")
EPS = np.finfo(float).eps
n = [0, 0]
_gs = S._gauss_segment


def gs(f, a, b):
    n[0] += 1
    return _gs(f, a, b)


S._gauss_segment = gs


def mx(v):
    return float(np.max(np.abs(v)))


def six(eps, rho, h, rtol, cand):
    k1 = K2 * np.sqrt(eps)
    k1 = np.conj(k1) if k1.imag > 0 else k1
    r1 = np.hypot(rho, h)

    def f(lam):
        return S._integrand_six(lam, rho, h, k1, K2, "H")

    scale = max(rho, h)
    panel = 0.2 * np.pi / scale
    kmax = max(abs(k1), K2)
    kcap = 1.2 * K2 + 50 / scale
    q = min(rtol, 1e-11)
    dr = (h - 1j * rho) / r1
    dl = (-h - 1j * rho) / r1
    a = -0.4j * K2
    b = (0.6 + 0.2j) * K2
    c = (1.02 + 0.2j) * K2
    cap = max(kcap, 1.01 * k1.real) if not (k1.real * h - k1.imag * rho >= 50) else kcap
    d = (
        1.01 * k1.real + 0.99j * max(k1.imag, -cap)
        if 1.01 * k1.real <= cap
        else cap + 0j
    )
    if d.real < 1.1 * K2:
        d = 1.1 * K2 + 1j * d.imag
    head = (
        S._adaptive_segment(f, a, b, q)
        + S._adaptive_segment(f, b, c, q)
        + S._adaptive_segment(f, c, d, q)
    )
    ref = mx(head)
    p0 = 0.5 * kmax
    pr = S._tail_first_step(p0, d, k1, K2)
    pl = S._tail_first_step(p0, a, k1, K2)
    n0 = n[0]
    if cand in ("base", "k2R1", "k1R1"):
        t = (
            rtol
            * {"base": 1, "k2R1": min(1, K2 * r1), "k1R1": min(1, abs(k1) * r1)}[cand]
        )
        out = (
            head
            + S._tail(f, d, dr, panel, t, ref, panel0=pr)
            - S._tail(f, a, dl, panel, t, ref, panel0=pl)
        )
    elif cand in ("sep2", "sep3"):
        st = [
            [d, dr, min(pr, panel), 1, [np.inf, np.inf], 0 * head, 0],
            [a, dl, min(pl, panel), -1, [np.inf, np.inf], 0 * head, 0],
        ]
        go = [True, True]
        for _ in range(800):
            for i, s in enumerate(st):
                if go[i]:
                    z = s[0] + s[2] * s[1]
                    con = gs(f, s[0], z)
                    s[0] = z
                    s[2] = min(2 * s[2], panel)
                    s[5] = s[5] + con
                    s[4] = [s[4][1], mx(con)]
            tot = head + st[0][5] - st[1][5]
            m = mx(tot)
            for i, s in enumerate(st):
                tol = max(rtol * min(m, max(ref, mx(s[5]))), EPS * ref)
                q_ = max(s[4]) < tol or max(s[4]) == 0
                go[i] = (not q_) if cand == "sep3" else (go[i] and not q_)
            if not any(go):
                break
        out = tot
    else:
        # running: joint march, both tails against the contour's running sum
        tot = head
        st = [
            [d, dr, min(pr, panel), 1, 0, 0 * head],
            [a, dl, min(pl, panel), -1, 0, 0 * head],
        ]
        sep = cand == "runsep"
        for _ in range(800):
            cm = [0, 0]
            for i, s in enumerate(st):
                if sep and s[4] >= 2:
                    continue
                z = s[0] + s[2] * s[1]
                con = gs(f, s[0], z)
                s[0] = z
                s[2] = min(2 * s[2], panel)
                tot = tot + s[3] * con
                s[5] = s[5] + con
                cm[i] = mx(con)
            tol = max(
                rtol * min(mx(tot), max(ref, mx(st[0][5]), mx(st[1][5]))), EPS * ref
            )
            if sep:
                for i, s in enumerate(st):
                    s[4] = (
                        s[4] + 1
                        if cm[i] < tol or cm[i] == 0
                        else (0 if s[4] < 2 else s[4])
                    )
                done = all(s[4] >= 2 for s in st)
            else:
                st[0][4] = st[0][4] + 1 if max(cm) < tol or max(cm) == 0 else 0
                done = st[0][4] >= 2
            if done:
                break
        out = tot
    n[1] = n[0] - n0
    return out


def surf(six, eps, r1):
    c1 = S._c1(K2, OM, S._MU0)
    k1s = K2 * K2 * eps
    k2s = K2 * K2
    p = r1 * np.exp(1j * K2 * r1)
    rr, zz, rz, q, v, u = six
    return np.array(
        [
            c1 * p * k1s * rz,
            c1 * p * k1s * (zz + k2s * v),
            c1 * p * k2s * (rr + u),
            -c1 * p * k2s * (q + u),
        ]
    )


if __name__ == "__main__":
    pts = [p for p in json.load(open(sys.argv[1]))["points"] if p["rho"] >= 2 * p["h"]]
    cands = ["base", "k2R1", "k1R1", "runjoint", "sep3"]
    res = {}
    for rt in (1e-6, 1e-9, 1e-12):
        for p in pts:
            e = complex(*p["eps_t"])
            R = np.array(
                [
                    complex(float(p["surf_ref"][k][0]), float(p["surf_ref"][k][1]))
                    for k in KEYS
                ]
            )
            for cd in cands:
                n[0] = 0
                s = surf(six(e, p["rho"], p["h"], rt, cd), e, p["r1_wl"])
                res[(rt, cd, p["ground"], p["r1_wl"], p["theta"])] = (
                    -math.log10(mx(s - R) / mx(R)),
                    n[1],
                    n[0],
                )
    gs_ = list(dict.fromkeys(p["ground"] for p in pts))
    r1s = sorted({p["r1_wl"] for p in pts})
    ths = sorted({p["theta"] for p in pts})
    for rt in (1e-6, 1e-9, 1e-12):
        print(
            f"\n## rtol {rt:g}: min digits over 3 angles | mean TAIL panels (mean all panels)"
        )
        for g in gs_:
            print(g)
            for r in r1s:
                print(
                    f"{r:8g} "
                    + "  ".join(
                        f"{cd}: {min(res[(rt, cd, g, r, t)][0] for t in ths):5.2f} {np.mean([res[(rt, cd, g, r, t)][1] for t in ths]):5.1f} ({np.mean([res[(rt, cd, g, r, t)][2] for t in ths]):5.1f})"
                        for cd in cands
                    )
                )
        for cd in cands:
            d = [
                res[(rt, cd, g, r, t)][0] - res[(rt, "base", g, r, t)][0]
                for g in gs_
                for r in r1s
                for t in ths
            ]
            print(
                cd,
                "worst change %.3f; cells down >0.05: %d; min digits %.2f; total panels %d (tails %d)"
                % (
                    min(d),
                    sum(x < -0.05 for x in d),
                    min(
                        res[(rt, cd, g, r, t)][0] for g in gs_ for r in r1s for t in ths
                    ),
                    sum(v[2] for k, v in res.items() if k[:2] == (rt, cd)),
                    sum(v[1] for k, v in res.items() if k[:2] == (rt, cd)),
                ),
            )
