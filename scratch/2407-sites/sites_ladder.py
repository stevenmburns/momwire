"""momwire#2407 Part A: does feed_break help at a lumped load, a TL end and
an NT port? Ladders x1..x81 of three spellings (off / break at the driven
feed only / break at every port), the load or network applied in port
algebra. See PLAN.md. Invented geometry only."""

import json
import math
import sys
import time

import numpy as np

from momwire.bspline import BSplineSolver
from momwire._wire_loading import DistributedRLC

C0 = 299792458.0
F = 14.2e6
WL = C0 / F
OMEGA = 2 * math.pi * F
A = 1e-3
MULTS = [
    int(m)
    for m in (sys.argv[2].split(",") if len(sys.argv) > 2 else "1,3,9,27,81".split(","))
]


class FeedOnly(BSplineSolver):
    """feed_break at the driven port(s) only: the non-driven ports are
    hidden from the two site functions."""

    driven = (0,)

    def _hide(self, fn):
        full = self.feeds
        self.feeds = [f for i, f in enumerate(full) if i in self.driven]
        try:
            return fn()
        finally:
            self.feeds = full

    def _feed_refine_sites(self):
        return self._hide(super()._feed_refine_sites)

    def _feed_break_sites(self, geom):
        return self._hide(lambda: super(FeedOnly, self)._feed_break_sites(geom))


def solve_y(spelling, wires, npe, feeds, **kw):
    cls = FeedOnly if spelling == "feed" else BSplineSolver
    s = cls(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=feeds,
        wavelength=kw.pop("wavelength", WL),
        wire_radius=kw.pop("radius", A),
        feed_break=spelling != "off",
        **kw,
    )
    return np.asarray(s.compute_port_solution().y, dtype=complex)


def zin(Y, Ynet):
    """Port 0 driven at 1 V; every other port closed by Ynet (passive
    admittance in parallel with the structure at the ports)."""
    T = Y + Ynet
    n = T.shape[0]
    if n == 1:
        return 1.0 / T[0, 0]
    rest = np.arange(1, n)
    V = np.zeros(n, dtype=complex)
    V[0] = 1.0
    V[rest] = np.linalg.solve(T[np.ix_(rest, rest)], -T[rest, 0])
    return 1.0 / (T[0] @ V)


def z_series(r=0.0, l=0.0, c=0.0):
    z = r + 1j * OMEGA * l
    if c:
        z += 1.0 / (1j * OMEGA * c)
    return z


def z_parallel(r=0.0, l=0.0, c=0.0):
    y = 0j
    if r:
        y += 1 / r
    if l:
        y += 1 / (1j * OMEGA * l)
    if c:
        y += 1j * OMEGA * c
    return 1 / y


def dipole(length, n):
    return [np.array([(0.0, -length / 2, 0.0), (0.0, length / 2, 0.0)])], [[n]]


def centre_arc(length, n, k):
    """Arc of the centre of 1-based segment k of n."""
    return (k - 0.5) * length / n


def deck_lumped(length, k_load, zl, n0=11):
    def build(m):
        n = n0 * m
        w, npe = dipole(length, n)
        feeds = [(0, length / 2, 1.0 + 0j), (0, centre_arc(length, n0, k_load), 0j)]
        return w, npe, feeds, {}

    def net(Y):
        Yn = np.zeros_like(Y)
        Yn[1, 1] = 1 / zl
        return Yn

    return build, net


def pair(n, sep=3.0, length=10.0):
    w = [
        np.array([(0.0, -length / 2, 0.0), (0.0, length / 2, 0.0)]),
        np.array([(sep, -length / 2, 0.0), (sep, length / 2, 0.0)]),
    ]
    return w, [[n], [n]]


def deck_tl(z0=50.0, ell=4.0, n0=11):
    def build(m):
        w, npe = pair(n0 * m)
        return w, npe, [(0, 5.0, 1.0 + 0j), (1, 5.0, 0j)], {}

    b = OMEGA / C0 * ell

    def net(Y):
        return (1 / z0) * np.array(
            [
                [-1j / math.tan(b), 1j / math.sin(b)],
                [1j / math.sin(b), -1j / math.tan(b)],
            ]
        )

    return build, net


def deck_nt(n0=11):
    def build(m):
        w, npe = pair(n0 * m)
        return w, npe, [(0, 5.0, 1.0 + 0j), (1, 5.0, 0j)], {}

    # a reciprocal reactive 2-port: a series 120 ohm reactance between the
    # ports with a shunt capacitive susceptance at each end
    ys = 1 / (1j * 120.0)
    yh = 1j * 4e-3
    Ynt = np.array([[ys + yh, -ys], [-ys, ys + yh]])
    return build, (lambda Y: Ynt)


def deck_range(r_tot=100.0, length=10.0, n0=11):
    def build(m):
        n = n0 * m
        w, npe = dipole(length, n)
        # a centre feed on the odd mesh; one load port at every OTHER segment
        # centre (the fed one carries the feed)
        kc = (n + 1) // 2
        feeds = [(0, length / 2, 1.0 + 0j)] + [
            (0, centre_arc(length, n, k), 0j) for k in range(1, n + 1) if k != kc
        ]
        return w, npe, feeds, {"_n": n}

    def net_for(n):
        def net(Y):
            Yn = np.zeros_like(Y)
            idx = np.arange(1, Y.shape[0])
            Yn[idx, idx] = 1 / (r_tot / n)
            return Yn

        return net

    return build, net_for


def deck_distributed(r_tot=100.0, length=10.0, n0=11):
    """The range deck's limit: LD 2's per-metre R, no ports but the feed.
    The fed segment's own lumped R (r_tot/n) is missing from the range deck,
    which vanishes in the limit."""

    def build(m):
        n = n0 * m
        w, npe = dipole(length, n)
        return (
            w,
            npe,
            [(0, length / 2, 1.0 + 0j)],
            {
                "distributed_rlc": DistributedRLC(
                    "series", r=r_tot / length, l=0.0, c=0.0
                )
            },
        )

    return build, (lambda Y: np.zeros_like(Y))


YS = {}
CUR = [None]


def ladder(build, net, spellings=("off", "feed", "all"), net_takes_n=False):
    out = {}
    for sp in spellings:
        zs = []
        for m in MULTS:
            w, npe, feeds, kw = build(m)
            n = kw.pop("_n", None)
            t0 = time.time()
            Y = solve_y(sp, w, npe, feeds, **kw)
            z = zin(Y, (net(n) if net_takes_n else net)(Y))
            zs.append(z)
            YS.setdefault(CUR[0], {}).setdefault(sp, []).append(
                Y[:2, :2].tolist() if Y.shape[0] > 1 else Y.tolist()
            )
            print(
                f"  {sp:4s} x{m:<3d} {z.real:12.6f} {z.imag:+12.6f}j  ({time.time() - t0:.1f}s)",
                flush=True,
            )
        out[sp] = zs
    return out


def limit(zs, mults):
    """Richardson from the two finest rungs, the order from the three."""
    z1, z2, z3 = zs[-3], zs[-2], zs[-1]
    ratio = mults[-1] // mults[-2]
    r = abs(z2 - z1) / abs(z3 - z2)
    p = math.log(r) / math.log(ratio)
    return z3 + (z3 - z2) / (ratio**p - 1), p


def report(name, res):
    lims = {sp: limit(zs, MULTS) for sp, zs in res.items()}
    zref = lims["all"][0]
    print(f"== {name}")
    for sp, (zl, p) in lims.items():
        print(
            f"  limit[{sp}] = {zl.real:.6f}{zl.imag:+.6f}j  order {p:.2f}  vs all {abs(zl - zref) / abs(zref):.2e}"
        )
    rows = {}
    for sp, zs in res.items():
        errs = [abs(z - zref) / abs(zref) for z in zs]
        rows[sp] = errs
        print(
            f"  err[{sp:4s}] " + "  ".join(f"x{m}:{e:.2e}" for m, e in zip(MULTS, errs))
        )
    return {
        "limits": {sp: [v[0].real, v[0].imag, v[1]] for sp, v in lims.items()},
        "errs": rows,
        "z": {sp: [[z.real, z.imag] for z in zs] for sp, zs in res.items()},
    }


F28 = 28e6


def pair_hz(n):
    """A 5.2 m half-wave (A, fed) beside a 10.4 m full-wave (B) at 28 MHz,
    2 m apart: B's centre is a ~3 kohm site."""
    w = [
        np.array([(0.0, -2.6, 0.0), (0.0, 2.6, 0.0)]),
        np.array([(2.0, -5.2, 0.0), (2.0, 5.2, 0.0)]),
    ]
    return w, [[n], [n]]


def deck_tl_hz(z0=450.0, ell=3.0, n0=11):
    def build(m):
        w, npe = pair_hz(n0 * m)
        return w, npe, [(0, 2.6, 1.0 + 0j), (1, 5.2, 0j)], {"wavelength": C0 / F28}

    b = 2 * math.pi * F28 / C0 * ell

    def net(Y):
        return (1 / z0) * np.array(
            [
                [-1j / math.tan(b), 1j / math.sin(b)],
                [1j / math.sin(b), -1j / math.tan(b)],
            ]
        )

    return build, net


def deck_nt_hz(n0=11):
    def build(m):
        w, npe = pair_hz(n0 * m)
        return w, npe, [(0, 2.6, 1.0 + 0j), (1, 5.2, 0j)], {"wavelength": C0 / F28}

    ys = 1 / (1j * 800.0)
    yh = 1j * 5e-4
    Ynt = np.array([[ys + yh, -ys], [-ys, ys + yh]])
    return build, (lambda Y: Ynt)


DECKS = {
    "TLhz": deck_tl_hz,
    "NThz": deck_nt_hz,
    "R": lambda: deck_lumped(10.0, 3, z_series(r=50.0)),
    "L": lambda: deck_lumped(6.0, 4, z_series(l=2e-6)),
    "trap": lambda: deck_lumped(
        10.0, 3, z_parallel(r=2e4, l=1e-6, c=1.0 / ((2 * math.pi * 21.2e6) ** 2 * 1e-6))
    ),
    "TL": deck_tl,
    "NT": deck_nt,
}

if __name__ == "__main__":
    which = sys.argv[1].split(",") if len(sys.argv) > 1 else list(DECKS) + ["range"]
    results = {}
    for name in which:
        print(f"-- {name}", flush=True)
        CUR[0] = name
        if name == "range":
            b, nf = deck_range()
            res = ladder(b, nf, net_takes_n=True)
            bd, nd = deck_distributed()
            resd = ladder(bd, nd, spellings=("off", "all"))
            res["LD2_off"] = resd["off"]
            res["LD2_all"] = resd["all"]
            results[name] = report(name, res)
        else:
            b, n = DECKS[name]()
            results[name] = report(name, ladder(b, n))
    json.dump(results, open(f"sites_{'_'.join(which)}.json", "w"), indent=1)
    import pickle

    pickle.dump({"mults": MULTS, "Y": YS}, open(f"sitesY_{'_'.join(which)}.pkl", "wb"))
