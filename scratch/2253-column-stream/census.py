"""momwire#2253: K, the column rule's node count, for every column the buried
fill hands `near_interface_six_columns`, on the reproducer (`repro.py`).

    census.py [repro options] [--top 20]

Each call is recorded through the Python binding and K is counted here by a
mirror of the C++ rule's extents and seeding (`column_extents`,
`column_head_mid`, `sub_seed`, `column_tail` in
`_near_interface_columns_inline.h`): head and mid intervals times 2^p panels
times the caller's ng, tail intervals times 2^p times 16, twice off axis.
Counting only; nothing here changes a value. Steepest-descent (far) columns
are counted as the head / mid / tail rule too, so their K here is what the
rule WOULD be; they are flagged by rho * a_head >= 1 only where that is the
reason, and they are never the large ones (see the README).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro  # noqa: E402

KILL = 60.0
RAYS_FROM_HEAD = 1.0


def sub_seed_count(edges, rho):
    lat = 2.0 * math.pi / rho if rho > 0 else math.inf
    out = [edges[0]]
    for e in edges[1:]:
        while True:
            lo = out[-1]
            step = min(e - lo, lat)
            if lo > 0.0:
                step = min(step, lo)
            if lo + step >= e:
                break
            out.append(lo + step)
        out.append(e)
    return len(out) - 1


def extents(rho, k_p, k_m, s_min, lam_mult):
    kk = max(k_p, abs(k_m))
    a_head = 1.1 * kk
    lam_top = lam_mult * kk
    if s_min > 0.0 and KILL / s_min < lam_top:
        lam_kill = KILL / s_min
        a_head = max(2.2 * k_p, min(a_head, lam_kill))
        lam_top = max(1.5 * a_head, lam_kill)
    if rho > 0.0 and rho * a_head >= RAYS_FROM_HEAD:
        lam_top = a_head
    return a_head, lam_top


def column_K(rho, k_p, k_m, s_min, lam_mult, p, ng):
    a_head, lam_top = extents(rho, k_p, k_m, s_min, lam_mult)
    e = {0.0, a_head} | {a_head * i / 7.0 for i in range(1, 7)}
    for m in (k_p, abs(k_m.real)):
        for w in (0.0, -0.15, 0.15, -0.4, 0.4):
            v = m * (1.0 + w)
            if 0.0 < v < a_head:
                e.add(v)
    nh = sub_seed_count(sorted(e), rho)
    nm = sub_seed_count([a_head, lam_top], rho) if lam_top > a_head else 0
    scale = math.sqrt(2.0) / (s_min + rho)
    step = min(0.25 * scale, lam_top)
    x, nt = 0.0, 0
    while x < KILL * scale:
        x += step
        step *= 2.0
        nt += 1
    pan = 1 << p
    K_hm = (nh + nm) * pan * ng
    K_t = nt * pan * 16 * (2 if rho > 0 else 1)
    return dict(
        K=K_hm + K_t,
        K_head=nh * pan * ng,
        K_mid=nm * pan * ng,
        K_tail=K_t,
        a_head=a_head,
        lam_top=lam_top,
    )


def main():
    ap = argparse.ArgumentParser()
    repro.add_args(ap)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    from momwire import _near_interface as ni
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    nia = ni._nia
    orig = nia.near_interface_six_columns
    cols = []
    calls = []
    stacks = []

    def rec(k_p, k_m, rho, off, z, zp, lam_mult, p, detour, nt, gx, gw, **kw):
        rho = np.asarray(rho, dtype=float)
        off = np.asarray(off)
        ndup = rho.size - np.unique(rho).size
        calls.append((rho.size, ndup, kw.get("cache") is not None))
        if ndup > 50 and kw.get("cache") is not None and len(stacks) < 8:
            import traceback

            stacks.append(
                (
                    rho.size,
                    ndup,
                    [f"{f.name}:{f.lineno}" for f in traceback.extract_stack()[-14:-1]],
                )
            )
        z = np.asarray(z, dtype=float)
        zp = np.asarray(zp, dtype=float)
        for c in range(rho.size):
            lo, hi = int(off[c]), int(off[c + 1])
            if hi == lo:
                continue
            s = z[lo:hi] - zp[lo:hi]
            j = int(np.argmin(s))
            cols.append(
                (
                    float(rho[c]),
                    float(s[j]),
                    float(z[lo + j]),
                    float(zp[lo + j]),
                    hi - lo,
                    complex(k_m),
                    float(k_p),
                    float(lam_mult),
                    int(p),
                    len(gx),
                    kw.get("cache") is not None,
                )
            )
        return orig(k_p, k_m, rho, off, z, zp, lam_mult, p, detour, nt, gx, gw, **kw)

    nia.near_interface_six_columns = rec
    caches = []
    orig_new = ni._new_column_cache

    def new_cache():
        c = orig_new()
        if c is not None:
            caches.append(c)
        return c

    ni._new_column_cache = new_cache
    warnings.simplefilter("ignore")
    serve(parse_nec5(repro.deck_of(a)), basis="bspline")

    for c in caches:
        print(
            f"cache: hits {c.hits:,} misses {c.misses:,} evictions {c.evictions:,} "
            f"fresh_peak {c.fresh_peak / 2**20:,.1f} MiB dropped {c.dropped:,} "
            f"max {c.max_bytes / 2**20:.0f} MiB"
        )
    dup = sorted(calls, key=lambda t: -t[1])[:5]
    for st in stacks:
        print("dup call", st)
    print(f"calls {len(calls)}; most repeated-rho columns in one call: {dup}")
    rows = []
    for rho, s_min, z0, zp0, m, k_m, k_p, lm, p, ng, cached in cols:
        r = column_K(rho, k_p, k_m, s_min, lm, p, ng)
        r.update(
            rho=rho, s_min=s_min, z=z0, zp=zp0, members=m, p=p, ng=ng, cached=cached
        )
        rows.append(r)
    Ks = np.array([r["K"] for r in rows])
    print(
        f"columns {len(rows)}; K total {Ks.sum():,}; max {Ks.max():,}; "
        f"median {int(np.median(Ks)):,}"
    )
    for lo, hi in (
        (0, 1e4),
        (1e4, 1e5),
        (1e5, 1.31072e5),
        (1.31072e5, 1e6),
        (1e6, 1e9),
    ):
        sel = (Ks >= lo) & (Ks < hi)
        print(f"  K in [{lo:.3g}, {hi:.3g}): {int(sel.sum())} columns")
    print(
        f"p {Counter(r['p'] for r in rows)}, ng {Counter(r['ng'] for r in rows)}, "
        f"k_p {rows[0] and cols[0][6]:.6g}, k_m {cols[0][5]:.6g}"
    )
    rows.sort(key=lambda r: -r["K"])
    print(
        f"{'K':>10} {'head':>8} {'mid':>10} {'tail':>6} {'rho m':>10} "
        f"{'s_min m':>10} {'z':>10} {'zp':>10} {'a_head':>8} {'lam_top':>10} "
        f"{'members':>8}"
    )
    for r in rows[: a.top]:
        print(
            f"{r['K']:>10,} {r['K_head']:>8,} {r['K_mid']:>10,} {r['K_tail']:>6,} "
            f"{r['rho']:>10.4g} {r['s_min']:>10.4g} {r['z']:>10.4g} {r['zp']:>10.4g} "
            f"{r['a_head']:>8.4g} {r['lam_top']:>10.4g} {r['members']:>8}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
