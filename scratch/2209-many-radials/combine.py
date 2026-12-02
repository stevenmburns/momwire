"""Join the momwire halves (Haswell) with NEC-5's (laptop) on deck sha256 and
print the tables PLAN.md's (b) and (c) read.

    python combine.py b  b_diff.json nec5.json
    python combine.py c  c_ladder.json nec5.json
"""

from __future__ import annotations

import json
import sys

import numpy as np


def z(s):
    return complex(s) if s not in (None, "None") else None


def table_b(mw, n5):
    nec = {r["sha"]: z(r["z"]) for r in n5["rows"].values()}
    rows = mw["rows"]
    ctrl = {
        r["name"].replace("far=control", "far=?"): r
        for r in rows
        if r["part"] == "ladder" and "far=control" in r["name"]
    }
    print(
        "== B1: E(c) = [Z_mw(c, SPREAD) - Z_nec5(SPREAD)] - [Z_mw(CTRL) - Z_nec5(CTRL)] =="
    )
    print(
        f"{'deck':<30s} {'S':>8s} {'gap_ctrl':>9s} {'nec5_resp':>9s} | "
        f"{'E_node':>8s} {'E_far':>8s} {'S/E':>7s} verdict | razor2p E"
    )
    out = []
    for r in rows:
        if r["part"] != "ladder" or "far=control" in r["name"]:
            continue
        key = r["name"].split(" far=")[0] + " far=? " + r["name"].split(" ")[-1]
        c = ctrl[key]
        z5s, z5c = nec[r["sha"]], nec[c["sha"]]
        zn, zf, zc = z(r["bs2_node"]), z(r["bs2_far"]), z(c["bs2"])
        gap = zc - z5c
        s = abs(zn - zf)
        en, ef = abs((zn - z5s) - gap), abs((zf - z5s) - gap)
        er = abs((z(r["razor2p"]) - z5s) - (z(c["razor2p"]) - z5c))
        v = "node" if en < ef else "far"
        out.append(dict(name=r["name"], S=s, E_node=en, E_far=ef, SE=s / en, verdict=v))
        print(
            f"{r['name']:<30s} {s:8.4f} {abs(gap):9.3f} {abs(z5s - z5c):9.3f} | "
            f"{en:8.4f} {ef:8.4f} {s / en:7.2f} {v:<7s} | {er:.4f}"
        )
    print("== sweep: |E| over a_above (bs2), n=4 poor soil ==")
    for r in rows:
        if r["part"] != "sweep":
            continue
        key = r["name"].split(" far=")[0] + " far=? m=1"
        c = ctrl[key]
        z5s, z5c = nec[r["sha"]], nec[c["sha"]]
        gap = z(c["bs2"]) - z5c
        xs = np.array(r["xs"])
        es = np.array([abs((z(v) - z5s) - gap) for v in r["bs2"]])
        i = int(np.argmin(es))
        a_n = 1e-2
        j_n = int(np.argmin(abs(xs - a_n)))
        j_f = int(np.argmin(abs(xs - r["a_far"])))
        print(
            f"a_far/a_n={r['a_far'] / a_n:<8.4g} argmin a_above/a_n = {xs[i] / a_n:.4f} "
            f"(|E|={es[i]:.4f}); |E| at a_n {es[j_n]:.4f}, at a_far {es[j_f]:.4f}"
        )
        print("   " + " ".join(f"{x / a_n:.3g}:{e:.3f}" for x, e in zip(xs, es)))
    return out


def table_c(mw, n5):
    nec = {r["sha"]: z(r["z"]) for r in n5["rows"].values()}
    names = {r["sha"]: k for k, r in n5["rows"].items()}
    print("== C: unpatched production ==")
    for r in mw["rows"]:
        if r["part"] == "unpatched":
            print(f"N={r['n']:<3d} {r['basis']:<8s} {(r['why'] or r['z'])[:160]}")
    print("== C: served (P1 + P2) vs NEC-5 ==")
    print(f"{'deck':<12s} {'NEC-5':>22s} | basis    {'Z':>22s}  rel")
    for r in mw["rows"]:
        if r["part"] != "served":
            continue
        z5 = nec.get(r["sha"])
        zm = z(r["z"])
        if zm is None:
            print(f"{r['name']:<12s} {r['basis']:<8s} refused: {r['why'][:140]}")
            continue
        rel = abs(zm - z5) / abs(z5)
        print(
            f"{names[r['sha']][2:]:<12s} {z5.real:10.3f}{z5.imag:+10.3f}j | "
            f"{r['basis']:<8s} {zm.real:10.3f}{zm.imag:+10.3f}j {100 * rel:5.2f}% "
            f"({r['secs']:.0f}s)"
        )


def table_g(mw, n5):
    nec = {r["sha"]: z(r["z"]) for r in n5["rows"].values()}
    print(
        f"{'deck':<22s} {'NEC-5':>18s} | {'bs2 prod':>8s} {'bs2 P4 clamp':>18s} "
        f"{'%':>5s} | {'|P4-P5|':>7s} {'min th':>7s} zeroed | {'razor2p':>18s} {'%':>5s} "
        f"| P4-razor %"
    )
    for r in mw["rows"]:
        z5 = nec[r["sha"]]
        zc, zz, zr = z(r["bs2_clamp"]), z(r.get("bs2_zero")), z(r["razor2p_plain"])
        prod = "served" if z(r["bs2_plain"]) is not None else "REFUSED"
        cnt = r.get("bs2_zero_count", {})
        dz = abs(zc - zz) if (zc is not None and zz is not None) else float("nan")
        print(
            f"{r['name'][2:]:<22s} {z5.real:8.3f}{z5.imag:+8.3f}j | {prod:>8s} "
            f"{zc.real:8.3f}{zc.imag:+8.3f}j {100 * abs(zc - z5) / abs(z5):5.2f} | "
            f"{dz:7.4f} {cnt.get('min_theta_deg', float('nan')):7.4f} "
            f"{cnt.get('zeroed_pairs', 0):6d} | {zr.real:8.3f}{zr.imag:+8.3f}j "
            f"{100 * abs(zr - z5) / abs(z5):5.2f} | {100 * abs(zc - zr) / abs(zr):5.2f}"
        )


def table_h(mw, n5):
    """Option B (production at the change): Z, |Z - Z_P5| and the gaps."""
    nec = {r["sha"]: z(r["z"]) for r in n5["rows"].values()}
    print(
        f"{'deck':<20s} {'NEC-5':>17s} | {'bs2':>17s} {'%':>5s} {'|B-P5|':>7s} "
        f"{'zeroed':>6s} | {'razor2p':>17s} {'%':>5s} {'|B-P5|':>7s} | bs2-razor %"
    )
    for r in mw["rows"]:
        z5 = nec[r["sha"]]
        zb, zbz = z(r["bs2_plain"]), z(r["bs2_zero"])
        zr, zrz = z(r["razor2p_plain"]), z(r["razor2p_zero"])
        cb = r["bs2_zero_count"]
        print(
            f"{r['name'][2:]:<20s} {z5.real:8.3f}{z5.imag:+8.3f}j | "
            f"{zb.real:8.3f}{zb.imag:+8.3f}j {100 * abs(zb - z5) / abs(z5):5.2f} "
            f"{abs(zb - zbz):7.4f} {cb.get('zeroed_pairs', 0):6d} | "
            f"{zr.real:8.3f}{zr.imag:+8.3f}j {100 * abs(zr - z5) / abs(z5):5.2f} "
            f"{abs(zr - zrz):7.4f} | {100 * abs(zb - zr) / abs(zr):5.2f}"
        )


if __name__ == "__main__":
    which, a, b = sys.argv[1:4]
    n5 = json.load(open(b))
    mw = None if which == "h" else json.load(open(a))
    if which == "h":
        rows = []
        for f in a.split(","):
            rows += json.load(open(f))["rows"]
        mw = {"rows": rows}
    {"b": table_b, "c": table_c, "g": table_g, "h": table_h}[which](mw, n5)
