"""momwire#2253: an invented buried deck of the issue's shape, through the bs2
NEC-5 drop-in (`serve`), with the buried fill's Z hashed (and optionally
saved), its fill time and the process's peak RSS. Invented deck only.

    repro.py deck [OPTIONS]            # print the deck
    repro.py run [OPTIONS] [--save Z.npy]

The shape: a vertical over N radials, each an air leg from the vertical's
foot down to the interface at `cross` (a 4 % slope at the defaults) and a
buried leg on from there at `slope` to `end`. 20 + N (nair + nsoil)
segments: 1,532 at N = 36.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import time
import warnings

import numpy as np


def deck(
    N=36,
    hub=0.25,
    cross=6.0,
    end=12.0,
    slope=0.033,
    H=10.0,
    nair=12,
    nsoil=30,
    nv=20,
    r_soil=0.001,
    freq=7.1,
    digits=17,
    radii=1,
):
    depth = slope * (end - cross)

    def fx(v):
        return repr(float(v)) if digits >= 17 else f"{v:.{digits}f}"

    L = [
        "CM invented (momwire#2253): a vertical over N sloped radials",
        "CM crossing the interface at a few percent slope",
        "CE",
        f"GW 1 {nv} 0 0 {hub} 0 0 {H} 0.02",
    ]
    t = 2
    for i in range(N):
        ph = 2 * math.pi * i / N
        c, s = math.cos(ph), math.sin(ph)
        ra = 0.001 * (1.0 + 0.25 * (i % radii))
        rs = r_soil * (1.0 + 0.25 * (i % radii))
        L.append(f"GW {t} {nair} 0 0 {hub} {fx(cross * c)} {fx(cross * s)} 0 {ra:g}")
        t += 1
        L.append(
            f"GW {t} {nsoil} {fx(cross * c)} {fx(cross * s)} 0 "
            f"{fx(end * c)} {fx(end * s)} {fx(-depth)} {rs:g}"
        )
        t += 1
    L += [
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        f"FR 0 1 0 0 {freq} 0",
        "EX 0 1 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(L) + "\n"


def deck_hub(
    N=116,
    L=10.0,
    slope=0.03,
    H=10.0,
    nrad=13,
    nv=20,
    a_v=0.02,
    a_r=0.001,
    freq=7.1,
    digits=17,
):
    """The crossing node at the interface: a vertical standing on it and N
    radials leaving it into the soil at `slope`."""

    def fx(v):
        return repr(float(v)) if digits >= 17 else f"{v:.{digits}f}"

    lines = [
        "CM invented (momwire#2253): a vertical on a crossing node at the",
        "CM interface, N buried radials leaving it at a few percent slope",
        "CE",
        f"GW 1 {nv} 0 0 0 0 0 {H} {a_v}",
    ]
    for i in range(N):
        ph = 2 * math.pi * i / N
        lines.append(
            f"GW {i + 2} {nrad} 0 0 0 {fx(L * math.cos(ph))} {fx(L * math.sin(ph))} "
            f"{fx(-slope * L)} {a_r}"
        )
    lines += [
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        f"FR 0 1 0 0 {freq} 0",
        "EX 0 1 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(lines) + "\n"


def deck_comb(
    N=48,
    pitch=0.5,
    cross=6.0,
    end=12.0,
    rise=0.18,
    slope=0.03,
    H=10.0,
    nair=12,
    nsoil=18,
    nv=20,
    a=0.001,
    freq=7.1,
):
    """A vertical over a comb of N parallel wires, each an air leg sloping
    down from a bus at height `rise` to the interface at x = `cross` and a
    buried leg on from there at `slope` to x = `end`; the bus joins the
    wires' starts and the vertical stands on its centre. The wires sit on
    an exact pitch, so the geometry repeats to the bit from wire to wire."""
    ys = [(i - (N - 1) / 2.0) * pitch for i in range(N)]
    depth = slope * (end - cross)
    lines = [
        "CM invented (momwire#2253): a vertical over a comb of parallel wires",
        "CM crossing the interface at a few percent slope",
        "CE",
        f"GW 1 {nv} 0 0 {rise} 0 0 {H} 0.02",
    ]
    t = 2
    for y in ys:
        lines.append(f"GW {t} {nair} 0 {y!r} {rise} {cross} {y!r} 0 {a}")
        lines.append(f"GW {t + 1} {nsoil} {cross} {y!r} 0 {end} {y!r} {-depth!r} {a}")
        t += 2
    # the bus, one segment per pitch, through the vertical's foot at y = 0
    pts = sorted(set(ys) | {0.0})
    for y0, y1 in zip(pts[:-1], pts[1:], strict=True):
        lines.append(f"GW {t} 1 0 {y0!r} {rise} 0 {y1!r} {rise} {a}")
        t += 1
    lines += [
        "GE -1",
        "GN 2 0 0 0 13 0.005",
        f"FR 0 1 0 0 {freq} 0",
        "EX 0 1 1 0 1 0",
        "XQ 0",
        "EN",
    ]
    return "\n".join(lines) + "\n", t - 1, nv + N * (nair + nsoil) + len(pts) - 1


def _sha(a):
    h = hashlib.sha1()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def add_args(ap):
    ap.add_argument("--N", type=int, default=36)
    ap.add_argument("--slope", type=float, default=0.033)
    ap.add_argument("--nsoil", type=int, default=30)
    ap.add_argument("--nair", type=int, default=12)
    ap.add_argument("--freq", type=float, default=7.1)
    ap.add_argument("--digits", type=int, default=17)
    ap.add_argument("--radii", type=int, default=1)
    ap.add_argument("--r-soil", type=float, default=0.001)
    ap.add_argument("--shape", choices=("comb", "hub", "radial"), default="radial")
    ap.add_argument("--nrad", type=int, default=13)


def deck_of(a):
    if a.shape == "comb":
        return deck_comb(N=a.N, slope=a.slope, freq=a.freq)[0]
    if a.shape == "hub":
        return deck_hub(N=a.N, slope=a.slope, nrad=a.nrad, freq=a.freq, digits=a.digits)
    return deck(
        N=a.N,
        slope=a.slope,
        nsoil=a.nsoil,
        nair=a.nair,
        freq=a.freq,
        digits=a.digits,
        radii=a.radii,
        r_soil=a.r_soil,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("deck", "run"))
    add_args(ap)
    ap.add_argument("--save")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    text = deck_of(a)
    if a.cmd == "deck":
        print(text, end="")
        return
    from momwire import _below_interface as bi
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5._serve import serve

    rec = {"fill_s": 0.0, "Z": [], "arr": None}
    orig = bi.compute_Z_operator_buried

    def fill(*args, **kw):
        t = time.perf_counter()
        out = orig(*args, **kw)
        rec["fill_s"] += time.perf_counter() - t
        arrs = [
            x
            for x in (out if isinstance(out, (tuple, list)) else (out,))
            if isinstance(x, np.ndarray)
        ]
        rec["Z"].append(_sha(arrs[0]))
        if a.save and rec["arr"] is None:
            rec["arr"] = arrs[0].copy()
        return out

    bi.compute_Z_operator_buried = fill
    warnings.simplefilter("ignore")
    t = time.perf_counter()
    rd = serve(parse_nec5(text), basis="bspline")
    total = time.perf_counter() - t
    if a.save:
        np.save(a.save, rec["arr"])
    print(
        json.dumps(
            dict(
                tag=a.tag,
                N=a.N,
                slope=a.slope,
                shape=a.shape,
                segments=(
                    deck_comb(N=a.N)[2]
                    if a.shape == "comb"
                    else 20 + a.N * (a.nrad if a.shape == "hub" else a.nair + a.nsoil)
                ),
                Zsha=rec["Z"],
                zin=[repr(complex(s.impedance)) for s in rd.sources],
                fill_s=round(rec["fill_s"], 3),
                serve_s=round(total, 3),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 10,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
