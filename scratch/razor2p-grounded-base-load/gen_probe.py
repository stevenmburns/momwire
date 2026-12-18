"""Invented probe decks for momwire#2440: a load on a grounded vertical's
base segment.  0.25 m vertical, radius 0.5 mm, 299.7925 MHz, GE 1 / GN 1.

Usage: gen_probe.py <out dir> [ground]   ground: "pec" (GN 1) or "somm" (GN 2)
Name: n{n}_{feed}_{case}.nec
"""

from __future__ import annotations

import pathlib
import sys

F = "299.7925"
A = ".0005"
H = 0.25

LUMPED = {
    "Lg4": ("LD 4,{a},300.,200.", 0),
    "Lg0": ("LD 0,{a},50.,2.e-7,1.e-11", 0),
    "Lg1": ("LD 1,{a},2000.,5.e-7,0.", 0),
    "L14": ("LD 4,{a},300.,200.", 1),
    "L24": ("LD 4,{a},300.,200.", 2),
}
# distributed: (card, segments per wire, which wire indexes are loaded)
DIST = {
    "B3": ("LD 3,{t},0,0,1.e5,0.,0.", "base"),
    "B2": ("LD 2,{t},0,0,2.e4,5.e-6,0.", "base"),
    "B5": ("LD 5,{t},0,0,100.,0.", "base"),
    "B5c": ("LD 5,{t},0,0,5.8e7,0.", "base"),
    "BN3": ("LD 3,{t},0,0,1.e5,0.,0.", "base2"),
    "N3": ("LD 3,{t},0,0,1.e5,0.,0.", "next"),
    "A3": ("LD 3,{t},0,0,1.e5,0.,0.", "above"),
    "W3": ("LD 3,{t},0,0,1.e5,0.,0.", "whole"),
    "W34": ("LD 3,{t},0,0,1.e4,0.,0.", "whole"),
    "W2": ("LD 2,{t},0,0,2.e4,5.e-6,0.", "whole"),
    "W5": ("LD 5,{t},0,0,1000.,0.", "whole"),
}


def z(k, n):
    return repr(H * k / n)


def wires(n, split):
    """GW cards for a vertical of n segments split into runs `split`."""
    cards, k0 = [], 0
    for t, m in enumerate(split, start=1):
        cards.append(f"GW {t},{m},0.,0.,{z(k0, n)},0.,0.,{z(k0 + m, n)},{A}")
        k0 += m
    return cards


def address(n, split, node):
    """(tag, signed node) for global node `node` (0 = ground)."""
    if node == 0:
        return 1, -1
    k0 = 0
    for t, m in enumerate(split, start=1):
        if node <= k0 + m:
            return t, node - k0
        k0 += m
    raise ValueError(node)


def deck(gw, ld, ex, gn):
    return (
        "CM momwire#2440 grounded-base load probe (invented)\nCE\n"
        + "\n".join(gw + ["GE 1"] + ld + [gn, f"FR 0,1,0,0,{F}"] + ex + ["XQ", "EN"])
        + "\n"
    )


def feeds(n):
    out = {"fB": 0}
    if n >= 2:
        out["fM"] = min(max(1, round(2 * n / 3)), n - 1)
    return out


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    ground = sys.argv[2] if len(sys.argv) > 2 else "pec"
    gn = "GN 1" if ground == "pec" else "GN 2,0,0,0,13.,.005"
    counts = [1, 2, 3, 4, 5, 6, 11, 12, 21, 22, 41]
    if ground != "pec":
        counts = [3, 11, 21]
    out.mkdir(parents=True, exist_ok=True)
    for n in counts:
        for fname, fnode in feeds(n).items():

            def ex(split, fnode=fnode, n=n):
                t, s = address(n, split, fnode)
                return [f"EX 4,{t},{s},0,1.,0."]

            one = [n]
            out.joinpath(f"n{n}_{fname}_u.nec").write_text(
                deck(wires(n, one), [], ex(one), gn)
            )
            for case, (tmpl, lnode) in LUMPED.items():
                if lnode > n - 1 and lnode != 0:
                    continue
                t, s = address(n, one, lnode)
                ld = [tmpl.format(a=f"{t},{s},0")]
                out.joinpath(f"n{n}_{fname}_{case}.nec").write_text(
                    deck(wires(n, one), ld, ex(one), gn)
                )
            for case, (tmpl, where) in DIST.items():
                if where == "whole":
                    split, loaded = [n], [1]
                elif where == "base":
                    if n < 2:
                        split, loaded = [n], [1]
                    else:
                        split, loaded = [1, n - 1], [1]
                elif where == "base2":
                    if n < 3:
                        continue
                    split, loaded = [2, n - 2], [1]
                elif where == "next":
                    if n < 3:
                        continue
                    split, loaded = [1, 1, n - 2], [2]
                elif where == "above":
                    if n < 2:
                        continue
                    split, loaded = [1, n - 1], [2]
                ld = [tmpl.format(t=t) for t in loaded]
                out.joinpath(f"n{n}_{fname}_{case}.nec").write_text(
                    deck(wires(n, split), ld, ex(split), gn)
                )


if __name__ == "__main__":
    main()
