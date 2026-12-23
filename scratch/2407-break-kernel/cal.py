"""momwire#2407 PR 2: the break-site exact-kernel estimate against what the
kernel actually moves at a feed_break break.

    python cal.py OUT.jsonl DECK N1,N2,...

Per rung: the "on" arm (feed_break, exact_kernel="auto"), the "noek" arm
(feed_break, exact_kernel=False), and the two without the break, "off"
(exact_kernel=False) and "offT" (exact_kernel=True), each with its instrument (kernel resolved,
break sites, declines); the break-site gap estimate and the smallest h/a of
the break's solved segments; and the measured port admittance move
|Y_noek - Y_on| against the model's predicted shunt w eps a f(h/a). Decks:
fbd.py's, all invented.
"""

import json
import math
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fbd  # noqa: E402
from momwire import BSplineSolver  # noqa: E402
from momwire import _exact_kernel_seam as eks  # noqa: E402
from momwire.bspline import FeedBreakDeclined  # noqa: E402


def port_z(s, kw, loads):
    if loads or len(kw.get("feeds") or []) > 1 or kw.get("node_gaps"):
        Z = np.linalg.inv(np.asarray(s.compute_y_matrix()))
        idx = [p for p, _ in loads]
        if idx:
            zl = np.diag([z for _, z in loads])
            return complex(
                Z[0, 0]
                - Z[0, idx] @ np.linalg.solve(Z[np.ix_(idx, idx)] + zl, Z[idx, 0])
            )
        return complex(Z[0, 0])
    return complex(np.atleast_1d(s.compute_impedance()[0])[0])


def break_info(s):
    geom = s._build_geometry()
    h = np.linalg.norm(geom["seg_r"] - geom["seg_l"], axis=1)
    off = np.asarray(geom["seg_offsets"])
    sites = s._feed_break_sites(geom)
    ha = []
    for w, ks in sites.items():
        a = float(s._radius_per_wire[w])
        for kk in ks:
            ha += [h[off[w] + kk - 1] / a, h[off[w] + kk] / a]
    return {str(k): list(map(int, v)) for k, v in sites.items()}, (
        min(ha) if ha else None
    )


def run(deck, n):
    kw, loads, f = fbd.DECKS[deck](n)
    rec = {"deck": deck, "n": n, "f": f}
    arms = (
        ("on", "auto", True),
        ("noek", False, True),
        ("off", False, False),
        ("offT", True, False),
    )
    for arm, ek, fb in arms:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            t0 = time.time()
            try:
                s = BSplineSolver(**kw, feed_break=fb, exact_kernel=ek)
                z = port_z(s, kw, loads)
            except NotImplementedError as e:
                rec[f"err_{arm}"] = str(e)[:200]
                continue
            rec[f"t_{arm}"] = round(time.time() - t0, 2)
        rec[f"Z_{arm}"] = [z.real, z.imag]
        rec[f"ek_{arm}"] = bool(s.exact_kernel)
        rec[f"declined_{arm}"] = any(
            issubclass(w.category, FeedBreakDeclined) for w in wl
        )
        sites, ha = break_info(s)
        rec[f"sites_{arm}"] = sites
        if arm == "on":
            rec["ha_break"] = ha
            rec["est"] = float(s._exact_kernel_gap_estimate())
            geom = s._build_geometry()
            h = np.linalg.norm(geom["seg_r"] - geom["seg_l"], axis=1)
            rec["ha_min"] = float(
                min(
                    h[geom["seg_offsets"][w] : geom["seg_offsets"][w + 1]].min()
                    / s._radius_per_wire[w]
                    for w in range(len(geom["seg_offsets"]) - 1)
                )
            )
            rec["a"] = (
                float(s._radius_per_wire[int(next(iter(sites)))]) if sites else None
            )
            rec["k"] = abs(complex(s.k))
            rec["unknowns"] = int(getattr(s, "n_basis", 0) or 0)
    zo, zn = complex(*rec["Z_on"]), complex(*rec["Z_noek"])
    rec["rel"] = abs(zn - zo) / abs(zo)
    rec["dY"] = abs(1 / zn - 1 / zo)
    rec["absZ_over_eta"] = abs(zo) / 376.730313668
    if "Z_offT" in rec:
        # the kernel's move WITHOUT the break (its global part), and the
        # break's own share: the on/noek move less the off/offT one, in Y
        zf, zt = complex(*rec["Z_off"]), complex(*rec["Z_offT"])
        rec["rel_global"] = abs(zt - zf) / abs(zf)
        dyb = (1 / zn - 1 / zo) - (1 / zf - 1 / zt)
        rec["dY_break"] = abs(dyb)
        rec["rel_break"] = abs(dyb) * abs(zo)
    if rec.get("ha_break"):
        omega = 2 * math.pi * f
        # the model's shunt at the break: w eps0 a f(h/a), per break segment
        rec["dB_model"] = (
            omega * 8.8541878128e-12 * rec["a"] * eks.gap_excess(rec["ha_break"])
        )
    return rec


def main():
    out, deck, ns = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(out, "a") as fh:
        for n in [int(x) for x in ns.split(",")]:
            try:
                rec = run(deck, n)
            except Exception as e:  # noqa: BLE001 — a failed rung is recorded, not fatal
                rec = {"deck": deck, "n": n, "err": f"{type(e).__name__}: {e}"[:400]}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
