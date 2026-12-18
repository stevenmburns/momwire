"""Tables for momwire#2218's ladder: each family's Z at m = 1, 2, 4, 8, its
observed order and extrapolated limit, and the distances between limits.

  observed order   p = log2(|Z(m) - Z(m/2)| / |Z(2m) - Z(m)|) on the last
                   three rungs (and on the first three, as a check)
  Richardson       Z_inf = Z(m_max) + d / (2^p - 1), d the last step
  Aitken           Z_inf = Z(m_max) - d^2 / (d - d_prev), complex: no
                   assumption that the step is real or monotone

    python table.py results.jsonl nec5.json [nec5_m16.json] [--legs-only] > table.log
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ORDER = (
    "bs2-on",
    "bs2-on-c4",
    "bs2-off",
    "bs2-off-c4",
    "bs1-on",
    "bs1-off",
    "razor2p",
    "sg",
    "sinusoidal",
    "NEC-5",
)


def load(results, nec5, legs_only):
    z = defaultdict(dict)
    err = {}
    for line in Path(results).read_text().splitlines():
        r = json.loads(line)
        if bool(r.get("legs_only")) != legs_only or r.get("parts"):
            continue
        if "error" in r:
            err[(r["engine"], r["n"], r["m"])] = r["error"]
            continue
        z[(r["engine"], r["n"])][r["m"]] = complex(r["re"], r["im"])
    for f in nec5:
        for r in json.loads(Path(f).read_text())["rows"]:
            z[("NEC-5", r["n"])][r["m"]] = complex(r["re"], r["im"])
    return z, err


def extrapolate(zm):
    ms = sorted(zm)
    out = dict(p_last=None, p_first=None, rich=None, aitken=None)
    if len(ms) < 3:
        return out
    a, b, c = (zm[m] for m in ms[-3:])
    d_prev, d = b - a, c - b
    if abs(d) > 0 and abs(d_prev) > 0:
        p = math.log2(abs(d_prev) / abs(d))
        out["p_last"] = p
        if p > 0.05:
            out["rich"] = c + d / (2.0**p - 1.0)
        if abs(d - d_prev) > 0:
            out["aitken"] = c - d * d / (d - d_prev)
    if len(ms) >= 4:
        a0, b0, c0 = (zm[m] for m in ms[:3])
        if abs(c0 - b0) > 0:
            out["p_first"] = math.log2(abs(b0 - a0) / abs(c0 - b0))
    return out


def fz(z):
    return "—" if z is None else f"{z.real:8.3f} {z.imag:+8.3f}j"


def ff(x, fmt="{:.2f}"):
    return "—" if x is None else fmt.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("nec5", nargs="+")
    ap.add_argument("--legs-only", action="store_true")
    args = ap.parse_args()
    z, err = load(args.results, args.nec5, args.legs_only)
    ns = sorted({n for _, n in z})
    lim = {}
    for n in ns:
        print(f"\n### N = {n}\n")
        ms = sorted({m for (e, nn), zm in z.items() if nn == n for m in zm})
        head = " | ".join(f"m = {m}" for m in ms)
        print(f"| engine | {head} | p (1-2-4) | p (last 3) | Richardson | Aitken |")
        print("|---|" + "---|" * (len(ms) + 4))
        for e in ORDER:
            zm = z.get((e, n))
            if not zm:
                if any(k[0] == e and k[1] == n for k in err):
                    m0, msg = next((k[2], v) for k, v in err.items() if k[:2] == (e, n))
                    print(f"| {e} | refused (m = {m0}): {msg[:90]} |")
                continue
            x = extrapolate(zm)
            lim[(e, n)] = x["rich"] if x["rich"] is not None else x["aitken"]
            cells = " | ".join(fz(zm.get(m)) for m in ms)
            print(
                f"| {e} | {cells} | {ff(x['p_first'])} | {ff(x['p_last'])} | "
                f"{fz(x['rich'])} | {fz(x['aitken'])} |"
            )
    print("\n### Pairs at the same mesh (|dZ|/|Z_a|): what B1 and its constant move\n")
    pairs = (("bs2-on", "bs2-off"), ("bs2-on", "bs2-on-c4"), ("bs1-on", "bs1-off"))
    pairs += (("bs2-off", "bs2-off-c4"), ("bs2-on", "sg"), ("bs2-on", "bs1-on"))
    allm = sorted({m for zm in z.values() for m in zm})
    print("| N | a | b | " + " | ".join(f"m = {m}" for m in allm) + " |")
    print("|---|---|---|" + "---|" * len(allm))
    for n in ns:
        for a, b in pairs:
            za, zb = z.get((a, n), {}), z.get((b, n), {})
            cells = [
                f"{abs(za[m] - zb[m]) / abs(za[m]):.1e}" if m in za and m in zb else "—"
                for m in allm
            ]
            if any(c != "—" for c in cells):
                print(f"| {n} | {a} | {b} | " + " | ".join(cells) + " |")
    print("\n### Distance from each limit to razor2p's and NEC-5's (|dZ|/|Z|, %)\n")
    print("| engine | " + " | ".join(f"N={n} vs razor2p | N={n} vs NEC-5" for n in ns))
    print("|---|" + "---|---|" * len(ns))
    for e in ORDER:
        cells = []
        for n in ns:
            zl = lim.get((e, n))
            for ref in ("razor2p", "NEC-5"):
                zr = lim.get((ref, n))
                cells.append(
                    "—"
                    if zl is None or zr is None
                    else f"{100 * abs(zl - zr) / abs(zr):.2f}"
                )
        if any(c != "—" for c in cells):
            print(f"| {e} | " + " | ".join(cells) + " |")
    print(
        "\n### Each rung against the same family's limit (|Z(m) - Z_inf|/|Z_inf|, %)\n"
    )
    for n in ns:
        ms = sorted({m for (e, nn), zm in z.items() if nn == n for m in zm})
        print(f"\nN = {n}\n")
        print("| engine | " + " | ".join(f"m = {m}" for m in ms) + " |")
        print("|---|" + "---|" * len(ms))
        for e in ORDER:
            zm, zl = z.get((e, n)), lim.get((e, n))
            if not zm or zl is None:
                continue
            cells = [
                "—" if m not in zm else f"{100 * abs(zm[m] - zl) / abs(zl):.2f}"
                for m in ms
            ]
            print(f"| {e} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
