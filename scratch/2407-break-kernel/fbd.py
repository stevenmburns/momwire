"""feed_break default study (momwire#2407): one deck, one arm, a mesh ladder.

    python fbd.py OUT.jsonl DECK ARM N1,N2,...

Every deck here is INVENTED (or a momwire test's own invented geometry).
Each record carries the instrument: the class that ran, whether the break is
active, where it was placed (solved-mesh knots), FeedBreakDeclined warnings,
the resolved exact_kernel, and the unknown count, so an arm that silently
declined shows up as such.
"""

import json
import math
import sys
import time
import warnings

import numpy as np

from momwire import BSplineSolver, RazorSolver, SinusoidalGalerkinSolver
from momwire.bspline import FeedBreakDeclined

C0 = 299792458.0
EPS0 = 8.8541878128e-12


def _eps(er, sigma, f):
    return complex(er, -sigma / (2 * np.pi * f * EPS0))


# ---------------------------------------------------------------- decks
# Each returns (kwargs, loads, freq_hz). loads: list of (port index, Z) that
# close extra ports (port 0 is the source); the source is feeds[0].


def d_dip(n, a=1e-3, L=10.0, f=14e6):
    """10 m dipole at 14 MHz, free space, centre fed (knot for even n,
    segment centre for odd n). Invented (momwire#2407's reproducer)."""
    w = [np.array([[0, -L / 2, 10.0], [0, L / 2, 10.0]])]
    return (
        dict(
            wires=w,
            n_per_edge_per_wire=[[n]],
            wire_radius=a,
            wavelength=C0 / f,
            feeds=[(0, L / 2, 1 + 0j)],
        ),
        [],
        f,
    )


def d_fw(n, a=1e-3):
    """21 m centre-fed full wave, 14.2 MHz, free space (high-Z feed)."""
    return d_dip(n, a=a, L=21.0, f=14.2e6)


def _invvee_geom():
    f = 14e6
    wl = C0 / f
    c = 0.19 * wl / math.sqrt(2.0)
    a = 0.3 * wl + c / 2
    return np.array([[-c, 0.0, a - c], [0.0, 0.0, a], [c, 0.0, a - c]]), wl, f


def d_invv(n, ground="refl"):
    """momwire's test_razor_refl_coef_ground inverted-V at 0.3 wl, fed at
    its bend (one three-anchor wire), n even."""
    p, wl, f = _invvee_geom()
    leg = float(np.linalg.norm(p[1] - p[0]))
    kw = dict(
        wires=[p],
        n_per_edge_per_wire=[[n // 2, n // 2]],
        wire_radius=1e-3,
        wavelength=wl,
        feeds=[(0, leg, 1 + 0j)],
    )
    if ground == "refl":
        kw.update(ground_z=0.0, ground_eps=13 - 0.03j)
    return kw, [], f


def d_invvfree(n):
    return d_invv(n, ground="free")


def d_invvsplit(n, ground="refl"):
    """The same inverted-V spelled as two wires meeting at the bend, a node
    gap there (the NEC-5 knot-feed spelling: C0 by construction)."""
    p, wl, f = _invvee_geom()
    kw = dict(
        wires=[p[:2].copy(), p[1:].copy()],
        n_per_edge_per_wire=[[n // 2], [n // 2]],
        wire_radius=1e-3,
        wavelength=wl,
        junctions=[[(0, "end"), (1, "start")]],
        node_gaps=[(0, "end", 1 + 0j)],
        feeds=[],
    )
    if ground == "refl":
        kw.update(ground_z=0.0, ground_eps=13 - 0.03j)
    return kw, [], f


def d_rod(n):
    """momwire's test_sin_crossing_convergence_1223 rod: 2 m above, 1.5 m
    below, soil A Sommerfeld, 7 MHz, fed 1.0 m up (segment centre for odd n,
    knot for even n)."""
    f = 7e6
    wires = [[[0, 0, 0.0], [0, 0, 2.0]], [[0, 0, 0.0], [0, 0, -1.5]]]
    lens = [2.0, 1.5]
    npw = [[max(3, int(round(n * L / 2.0)))] for L in lens]
    return (
        dict(
            wires=wires,
            n_per_edge_per_wire=npw,
            feeds=[(0, 1.0, 1 + 0j)],
            wavelength=C0 / f,
            wire_radius=0.001,
            junctions=[[(0, "start"), (1, "start")]],
            ground_z=0.0,
            ground_eps=_eps(13.0, 0.005, f),
            ground_model="sommerfeld",
        ),
        [],
        f,
    )


def d_vert(n):
    """#2220 d2's fed wire alone in free space: a 10 m vertical, bottom open
    at z=1 m, fed 1/3 m above the open end, 7 MHz. n = 15(2k+1) puts the feed
    on a segment centre, n = 30k on a knot."""
    f = 7e6
    return (
        dict(
            wires=[np.array([[0, 0, 1.0], [0, 0, 11.0]])],
            n_per_edge_per_wire=[[n]],
            wire_radius=0.001,
            wavelength=C0 / f,
            feeds=[(0, 1.0 / 3.0, 1 + 0j)],
        ),
        [],
        f,
    )


def d_bur(n):
    """An invented 0.5 m dipole buried 1 m deep in er 13, 5 mS/m, at
    299.79 MHz, a = 0.5 mm (the 0239-class deck), centre fed."""
    f = 299.7925e6
    return (
        dict(
            wires=[np.array([[0, -0.25, -1.0], [0, 0.25, -1.0]])],
            n_per_edge_per_wire=[[n]],
            wire_radius=0.0005,
            wavelength=C0 / f,
            feeds=[(0, 0.25, 1 + 0j)],
            ground_z=0.0,
            ground_eps=_eps(13.0, 0.005, f),
            ground_model="sommerfeld",
        ),
        [],
        f,
    )


def d_taper(n):
    """Invented stepped-radius 14 MHz dipole: centre 2 m at 10 mm, then 2 m
    of 5 mm, then 1.1 m of 1 mm each side. n = segments on the centre
    section (feed at its centre); the rest scaled by length."""
    f = 14e6
    xs = [-5.1, -3.0, -1.0, 1.0, 3.0, 5.1]
    rad = [1e-3, 5e-3, 10e-3, 5e-3, 1e-3]
    wires, npw = [], []
    for i in range(5):
        wires.append(np.array([[0, xs[i], 10.0], [0, xs[i + 1], 10.0]]))
        npw.append([max(1, int(round(n * (xs[i + 1] - xs[i]) / 2.0)))])
    junc = [[(i, "end"), (i + 1, "start")] for i in range(4)]
    return (
        dict(
            wires=wires,
            n_per_edge_per_wire=npw,
            wire_radius=rad,
            wavelength=C0 / f,
            junctions=junc,
            feeds=[(2, 1.0, 1 + 0j)],
        ),
        [],
        f,
    )


def _trap(n, f):
    """Invented 40/20 m trap dipole: inner 2x5.0 m, parallel-LC traps
    (4.7 uH, 27.1 pF, Q 200 on L) at +-5.0 m, outer 2x1.6 m, 2 mm radius,
    10 m up, free space. One wire; n segments per metre-ish: the inner half
    gets n, the outer 2x1.6 m gets round(0.32 n); traps and the source sit on
    knots for even counts."""
    w = 2 * np.pi * f
    L, C, Q = 4.7e-6, 27.1e-12, 200.0
    zl = complex(w * L / Q, w * L)
    zc = 1 / (1j * w * C)
    ztrap = zl * zc / (zl + zc)
    no = max(1, int(round(0.32 * n)))
    span = [(-6.6, -5.0, no), (-5.0, 0.0, n), (0.0, 5.0, n), (5.0, 6.6, no)]
    pts = [np.array([0, s[0], 10.0]) for s in span] + [np.array([0, 6.6, 10.0])]
    wires = [np.array(pts)]
    npw = [[s[2] for s in span]]
    feeds = [(0, 6.6, 1 + 0j), (0, 1.6, 0j), (0, 11.6, 0j)]
    return (
        dict(
            wires=wires,
            n_per_edge_per_wire=npw,
            wire_radius=2e-3,
            wavelength=C0 / f,
            feeds=feeds,
        ),
        [(1, ztrap), (2, ztrap)],
        f,
    )


def d_trap7(n):
    return _trap(n, 7.1e6)


def d_trap14(n):
    return _trap(n, 14.15e6)


def d_yagi(n):
    """Invented 3-element 14.15 MHz yagi, 6 mm elements, 2.4 m spacings,
    free space; n segments on the driven element (centre fed), others by
    length (parity kept)."""
    f = 14.15e6
    els = [(-2.4, 10.6), (0.0, 10.1), (2.4, 9.6)]
    wires, npw = [], []
    for x, L in els:
        wires.append(np.array([[x, -L / 2, 10.0], [x, L / 2, 10.0]]))
        m = int(round(n * L / 10.1))
        if (m - n) % 2:
            m += 1
        npw.append([m])
    return (
        dict(
            wires=wires,
            n_per_edge_per_wire=npw,
            wire_radius=6e-3,
            wavelength=C0 / f,
            feeds=[(1, 10.1 / 2, 1 + 0j)],
        ),
        [],
        f,
    )


def d_bev(n):
    """momwire's tests/beverage_deck_1187.py Beverage (invented geometry of
    AK's wire.beverage defaults), average soil, scaled: n odd segments on
    each 0.25 m edge (feed at the edge centre), 7n per rod, 126n run."""
    sys.path.insert(0, "momwire/tests")
    import beverage_deck_1187 as B

    kw = B.beverage_deck()
    kw["n_per_edge_per_wire"] = [[7 * n], [n, n, 126 * n, n, n], [7 * n]]
    # the AK design mesh scaled by n (n=1 is the design)
    w1 = kw["wires"][1]
    kw["wires"][1] = np.array([w1[0], w1[1], w1[2], w1[3], w1[4], w1[5]])
    junc = [[(0, "end"), (1, "start")], [(1, "end"), (2, "start")]]
    kw["junctions"] = junc
    run_len = 2.0 * B.HEIGHT_M + B.LENGTH_M
    # two ports: the feed (source) and the term (closed on 500 ohm)
    kw["feeds"] = [(1, 0.5 * B.EDGE_M, 1 + 0j), (1, run_len - 0.5 * B.EDGE_M, 0j)]
    return kw, [(1, complex(B.TERM_R))], B.FREQ_HZ


DECKS = {k[2:]: v for k, v in globals().items() if k.startswith("d_")}

# ---------------------------------------------------------------- arms


class GapBS(BSplineSolver):
    """Scratch prototype (no momwire src edit): a FINITE physical gap of width
    `gap_m` (cos^2 bump of integral 1, momwire's smoothed source with its width
    pinned in metres instead of in segments), with `feed_break` allowed to act
    under it (the shipped class refuses the break on a smoothed source)."""

    def __init__(self, *, gap_m, **kw):
        w_i, arc, _v = kw["feeds"][0]
        npe = kw["n_per_edge_per_wire"][w_i]
        p = np.asarray(kw["wires"][w_i], float)
        lens = np.linalg.norm(np.diff(p, axis=0), axis=1)
        h = np.concatenate([np.full(int(n), L / int(n)) for L, n in zip(lens, npe)])
        edges = np.concatenate([[0.0], np.cumsum(h)])
        s = int(np.clip(np.searchsorted(edges, arc, side="right") - 1, 0, h.size - 1))
        kw["feed_smoothing_factor"] = float(gap_m) / float(h[s])
        super().__init__(**kw)

    def _feed_break_active(self):
        return bool(getattr(self, "_feed_break", False)) and self.degree >= 2


def arm(name):
    if name.startswith("gap"):
        # gap{on,off}  width from GAP_M (env)
        import os

        g = float(os.environ.get("GAP_M", "0.02"))
        return GapBS, dict(exact_kernel="auto", feed_break=name.endswith("on"), gap_m=g)
    if name == "on_ng":
        import momwire.bspline as _b

        _b.FEED_BREAK_MIN_H_OVER_A = 0.0  # scratch: the 4-radius guard removed
        return BSplineSolver, dict(exact_kernel="auto", feed_break=True)
    if name == "on_ng_noek":
        import momwire.bspline as _b

        _b.FEED_BREAK_MIN_H_OVER_A = 0.0
        return BSplineSolver, dict(exact_kernel=False, feed_break=True)
    if name == "on":
        return BSplineSolver, dict(exact_kernel="auto", feed_break=True)
    if name == "off":
        return BSplineSolver, dict(exact_kernel="auto", feed_break=False)
    if name == "on_noek":
        return BSplineSolver, dict(exact_kernel=False, feed_break=True)
    if name == "off_noek":
        return BSplineSolver, dict(exact_kernel=False, feed_break=False)
    if name == "bs1":
        return BSplineSolver, dict(degree=1)
    if name == "sg":
        return SinusoidalGalerkinSolver, {}
    if name == "rz":
        return RazorSolver, dict(nec5_quadrature=True, exact_kernel="auto")
    raise ValueError(name)


def solve(deck, armname, n, **dkw):
    kw, loads, f = DECKS[deck](n, **dkw)
    cls, extra = arm(armname)
    kw = dict(kw, **extra)
    if not issubclass(cls, BSplineSolver):
        kw.pop("feed_break", None)
    rec = {"deck": deck, "arm": armname, "n": n, "cls": cls.__name__}
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        s = cls(**kw)
        if loads or len(kw.get("feeds") or []) > 1 or kw.get("node_gaps"):
            Y = np.asarray(s.compute_y_matrix())
            Z = np.linalg.inv(Y)
            src = 0
            idx = [p for p, _ in loads]
            if idx:
                zl = np.diag([z for _, z in loads])
                Zll = Z[np.ix_(idx, idx)] + zl
                z = Z[src, src] - Z[src, idx] @ np.linalg.solve(Zll, Z[idx, src])
            else:
                z = Z[src, src]
        else:
            z = complex(np.atleast_1d(s.compute_impedance()[0])[0])
    rec["t"] = round(time.time() - t0, 2)
    rec["R"], rec["X"] = float(np.real(z)), float(np.imag(z))
    rec["f"] = f
    rec["warn"] = sorted(
        {
            f"{type(w.message).__name__}: {str(w.message)[:160]}"
            for w in wl
            if issubclass(w.category, (FeedBreakDeclined, UserWarning))
        }
    )
    rec["declined"] = any(issubclass(w.category, FeedBreakDeclined) for w in wl)
    if issubclass(cls, BSplineSolver):
        rec["fsf"] = s.feed_smoothing_factor
        rec["ek"] = repr(getattr(s, "exact_kernel", None))
        rec["fb_active"] = bool(s._feed_break_active())
        try:
            geom = s._build_geometry()
            rec["fb_sites"] = {
                str(k): list(v) for k, v in s._feed_break_sites(geom).items()
            }
            rec["inserted"] = [
                list(map(int, pw.get("inserted_knots", ()))) for pw in geom["per_wire"]
            ]
        except Exception as e:  # noqa: BLE001 — instrument only
            rec["fb_sites"] = f"ERR {e!r}"
    for attr in ("n_unknowns", "_n_unknowns", "N"):
        v = getattr(s, attr, None)
        if isinstance(v, (int, np.integer)):
            rec["unknowns"] = int(v)
            break
    return rec


def main():
    out, deck, armname, ns = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    extra = {}
    for a in sys.argv[5:]:
        k, v = a.split("=")
        if k == "gap":
            import os

            os.environ["GAP_M"] = v
            continue
        extra[k] = float(v) if k == "a" else v
    with open(out, "a") as fh:
        for n in [int(x) for x in ns.split(",")]:
            try:
                rec = solve(deck, armname, n, **extra)
            except Exception as e:  # noqa: BLE001 — a failed rung is recorded, not fatal
                rec = {
                    "deck": deck,
                    "arm": armname,
                    "n": n,
                    "err": f"{type(e).__name__}: {e}"[:400],
                }
            rec.update(extra)
            if armname.startswith("gap"):
                import os

                rec["arm"] = f"{armname}@{os.environ.get('GAP_M', '0.02')}"
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
