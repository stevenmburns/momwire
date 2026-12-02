"""Tabulate z_ladder.jsonl: Z per engine and the buried wire's contribution
dZ = Z(deck) - Z(no-buried control), at x1 and x3."""

import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
Z = {
    (r["deck"], r["x"], r["engine"]): (complex(*r["Z"]) if "Z" in r else None)
    for r in rows
}
decks = sorted({r["deck"] for r in rows if "noburied" not in r["deck"]})


def f(z):
    return "refused" if z is None else f"{z.real:9.2f}{z.imag:+9.2f}j"


print("| deck | x | engine | Z | dZ (buried) |\n|---|---|---|---|---|")
for d in decks:
    c = d[:-4] + "_noburied.nec"
    for x in sorted({k[1] for k in Z if k[0] == d}):
        for e in ("NEC5", "razor2p", "bs2", "sg"):
            z, z0 = Z.get((d, x, e)), Z.get((c, x, e))
            dz = None if z is None or z0 is None else z - z0
            print(
                f"| {d[:-4]} | x{x} | {e} | {f(z)} | {f(dz) if dz is not None else '-'} |"
            )
