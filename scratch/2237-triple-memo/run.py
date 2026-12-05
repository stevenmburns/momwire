"""momwire#2237 step 6: one invented buried deck through the bs2 NEC-5
drop-in, the buried fill's Z hashed (and optionally saved), Zin, wall times,
peak RSS and the cross-family counters. Invented decks only.

usage: run.py KIND N [--digits 17|6|g7] [--r-soil 0.001] [--save Z.npy] [--tag t]
`--digits g7` prints the coordinates as EZNEC does: 7 significant figures,
%G style, trailing zeros and a leading zero dropped (`10.48226`, `.0127`).
KIND: radial | asym | flat | gr | stub (momwire#2192's shape) | offby (radial,
radial 1 scaled by 1 + 2e-5: 10x the snap's bar of 2e-6 of the extent at its
outer end)
MOMWIRE_X_SNAP_CONGRUENT in the environment snaps rotated copies first
(`_snap_congruent`); its counters are recorded. S8_KNOBS, "name=value,...",
sets its measure-only switches (`_SNAP_ANGLES=0`, `_SNAP_PROFILE=reference`).
The switch is MOMWIRE_X_CROSS_TRIPLE_REUSE in the environment (and the coarse
key's, MOMWIRE_X_CROSS_TRIPLE_COARSE). S7_BITS (measure-only, step 7's step
0) keys the keyed fill at 2^-S7_BITS instead of the exact key. S6_KNOBS,
"name=0|1,...", sets `_crossing_fill`'s measure-only switches (`_KEYED_ROUTE`,
`_KEYED_SHEETS`, `_KEYED_MERGE`) for the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
import warnings

import numpy as np

from momwire import _below_interface as bi
from momwire import _crossing_fill as cf
from momwire import _near_interface as ni
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5._serve import serve

DIGITS = 17
PHASE = 0.0  # degrees: the radial field turned, so no radial lies on an axis


def fx(v):
    if DIGITS == "g7":
        return g7(v)
    return repr(float(v)) if int(DIGITS) >= 17 else f"{v:.{DIGITS}f}"


def g7(v):
    """EZNEC's coordinate print: 7 significant figures in %G style, trailing
    zeros dropped, no leading zero."""
    s = f"{float(v):.7G}"
    if "E" not in s:
        if s.startswith("0."):
            s = s[1:]
        elif s.startswith("-0."):
            s = "-" + s[2:]
    return s


def deck_radial(
    N,
    hub=0.25,
    cross=6.0,
    end=12.0,
    depth=0.2,
    H=10.0,
    nair=12,
    nsoil=30,
    nv=20,
    r_soil=0.001,
    scale=None,
    head=None,
):
    L = [
        "CM invented: vertical over N sloped radials entering soil",
        "CE",
        f"GW 1 {nv} 0 0 {hub} 0 0 {H} 0.02",
    ]
    t = 2
    for i in range(N):
        f = 1.0 if scale is None else scale(i)
        ph = 2 * math.pi * i / N + math.radians(PHASE)
        c, s = math.cos(ph), math.sin(ph)
        L.append(
            f"GW {t} {nair} 0 0 {hub} {fx(cross * f * c)} {fx(cross * f * s)} 0 0.001"
        )
        t += 1
        L.append(
            f"GW {t} {nsoil} {fx(cross * f * c)} {fx(cross * f * s)} 0 "
            f"{fx(end * f * c)} {fx(end * f * s)} {-depth} {r_soil}"
        )
        t += 1
    for w in head or ():
        L.append(f"GW {t} {w}")
        t += 1
    L += [
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        "FR 0 1 0 0 7.1 0",
        "EX 0 1 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(L) + "\n"


def flat_head(H=10.0, rise=0.6, step=0.8, zigs=4, nseg=5, r=0.002):
    out = []
    for sgn in (1.0, -1.0):
        x0, z0 = 0.0, H
        for k in range(zigs):
            x1 = sgn * step * (k + 1)
            z1 = H + rise if k % 2 == 0 else H
            out.append(f"{nseg} {x0:.6f} 0 {z0:.6f} {x1:.6f} 0 {z1:.6f} {r}")
            x0, z0 = x1, z1
    return out


def deck_gr(
    N, hub=0.25, cross=6.0, end=12.0, depth=0.2, H=10.0, nair=12, nsoil=30, r_soil=0.001
):
    L = [
        "CM invented: vertical over N sloped radials entering soil, GR-generated",
        "CE",
        f"GW 1 {nair} 0 0 {hub} {fx(cross)} 0 0 0.001",
        f"GW 2 {nsoil} {fx(cross)} 0 0 {fx(end)} 0 {-depth} {r_soil}",
        f"GR 2 {N}",
        f"GW {2 * N + 1} 20 0 0 {hub} 0 0 {H} 0.02",
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        "FR 0 1 0 0 7.1 0",
        f"EX 0 {2 * N + 1} 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(L) + "\n"


def deck_stub(N, H=5.0, stub=0.15, rad=4.0, nv=24, nrad=12, a=0.006, r_rad=0.0015):
    """momwire#2192's shape, invented values: a vertical through a short stub
    into the soil, N thinner buried radials bonded to the stub's lower end."""
    L = [
        "CM invented: vertical, stub through the surface, thinner buried radials",
        "CE",
        f"GW 1 {nv} 0 0 0 0 0 {H} {a}",
        f"GW 2 1 0 0 0 0 0 {-stub} {a}",
    ]
    t = 3
    for i in range(N):
        ph = 2 * math.pi * i / N
        c, s = math.cos(ph), math.sin(ph)
        L.append(
            f"GW {t} {nrad} 0 0 {-stub} {fx(rad * c)} {fx(rad * s)} {-stub} {r_rad}"
        )
        t += 1
    L += [
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        "FR 0 1 0 0 14.1 0",
        "EX 0 1 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(L) + "\n"


def make(kind, N, r_soil):
    if kind == "radial":
        return deck_radial(N, r_soil=r_soil)
    if kind == "asym":
        return deck_radial(N, r_soil=r_soil, scale=lambda i: 1.0 + 0.01 * i)
    if kind == "flat":
        return deck_radial(N, r_soil=r_soil, head=flat_head())
    if kind == "offby":
        return deck_radial(N, r_soil=r_soil, scale=lambda i: 1.0 + 2e-5 * (i == 1))
    if kind == "gr":
        return deck_gr(N, r_soil=r_soil)
    if kind == "stub":
        return deck_stub(N)
    raise SystemExit(f"unknown kind {kind!r}")


def _sha(x):
    h = hashlib.sha1()
    for a in x if isinstance(x, (tuple, list)) else (x,):
        if isinstance(a, np.ndarray):
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main():
    global DIGITS, PHASE
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("N", type=int)
    ap.add_argument("--digits", default="17")
    ap.add_argument("--r-soil", type=float, default=0.001)
    ap.add_argument("--phase", type=float, default=0.0)
    ap.add_argument("--save")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    DIGITS = args.digits
    PHASE = args.phase
    rec = {"fill_s": 0.0, "Z": [], "Zarr": []}
    orig = bi.compute_Z_operator_buried

    def fill(*a, **k):
        t = time.perf_counter()
        out = orig(*a, **k)
        rec["fill_s"] += time.perf_counter() - t
        rec["Z"].append(_sha(out))
        if args.save:
            arrs = [
                x
                for x in (out if isinstance(out, (tuple, list)) else (out,))
                if isinstance(x, np.ndarray)
            ]
            rec["Zarr"].append(arrs[0].copy())
        return out

    bi.compute_Z_operator_buried = fill
    warnings.simplefilter("ignore")
    for kv in filter(None, os.environ.get("S6_KNOBS", "").split(",")):
        name, val = kv.split("=")
        setattr(cf, name, val == "1")
    if os.environ.get("S7_BITS"):
        bits = int(os.environ["S7_BITS"])
        cf._triple_key_bits = lambda: bits
    for k in cf._ROUTES:
        cf._ROUTES[k] = 0
    stats = getattr(cf, "_TRIPLE_KEY_STATS", None)
    try:
        from momwire import _snap_congruent as sc
    except ImportError:
        sc = None
    for kv in filter(None, os.environ.get("S8_KNOBS", "").split(",")):
        name, val = kv.split("=")
        setattr(sc, name, {"0": False, "1": True}.get(val, val))
    if sc is not None:
        for k in sc.SNAP_STATS:
            sc.SNAP_STATS[k] = 0
    t = time.perf_counter()
    rd = serve(parse_nec5(make(args.kind, args.N, args.r_soil)), basis="bspline")
    total = time.perf_counter() - t
    if args.save:
        np.save(args.save, rec["Zarr"][0])
    routes = {
        k: v
        for k, v in cf._ROUTES.items()
        if v
        and (
            k.startswith("two_radius") or k.startswith("far_") or k.startswith("keyed")
        )
    }
    out = dict(
        tag=args.tag,
        kind=args.kind,
        N=args.N,
        digits=args.digits,
        phase=args.phase,
        r_soil=args.r_soil,
        flag=os.environ.get("MOMWIRE_X_CROSS_TRIPLE_REUSE", ""),
        coarse=os.environ.get("MOMWIRE_X_CROSS_TRIPLE_COARSE", ""),
        s7_bits=os.environ.get("S7_BITS", ""),
        Zsha=rec["Z"],
        zin=[repr(complex(s.impedance)) for s in rd.sources],
        fill_s=round(rec["fill_s"], 3),
        serve_s=round(total, 3),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10,
        routes=routes,
        sheet={k: v for k, v in ni._SHEET_STATS.items() if v},
        keyed=None if stats is None else dict(stats),
        snap_env=os.environ.get("MOMWIRE_X_SNAP_CONGRUENT", ""),
        snap=None if sc is None else dict(sc.SNAP_STATS),
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
