"""momwire#2418 fix: the gap-invariant admittance of the buried ladders.

A C0 gap in a lossy soil adds a shunt admittance j w eps_c C = jB_g (1 - j tan d)
for any gap capacitance C (the reduced kernel excess, or the delta gap own
capacitance, which grows without limit as h -> 0). So G - tan d * B, i.e.
Re(Y (1 + j tan d)), does not see it: it is the quantity with a mesh limit.
Prints it for every engine, NEC-5 from the oracle tables.
"""

import json
import math

EPS0 = 8.8541878128e-12
C0 = 299792458.0
F = {"b300": 299.7925e6, "b715": 7.15e6}
NEC5 = {"b300": "../2418-node-gap/oracle_nec5.tsv", "b715": "oracle_nec5_715.tsv"}
PFX = {"b300": "bur_a0.5_n", "b715": "b715_a1_n"}


def tand(case):
    return 0.005 / (2 * math.pi * F[case] * EPS0 * 13.0)


def q(case, z):
    y = 1 / z
    return y.real - tand(case) * y.imag


table = {}
for line in open("ladders.jsonl"):
    r = json.loads(line)
    if r["case"] not in F:
        continue
    key = (
        r["case"],
        r["solver"]
        + ("" if r["solver"] != "bs2" else "-" + str(r["extra"].get("exact_kernel"))),
    )
    table.setdefault(key, {})[r["n"]] = q(r["case"], complex(r["R"], r["X"]))
for case, path in NEC5.items():
    for line in open(path):
        if not line.startswith(PFX[case]):
            continue
        deck, R, X = line.split()
        n = int(deck[len(PFX[case]) :])
        table.setdefault((case, "NEC-5"), {})[n] = q(case, complex(float(R), float(X)))
for case in F:
    print(f"{case}: tan d = {tand(case):.5f}; Q = G - tan d * B (mS)")
    ns = sorted({n for (c, _s), d in table.items() if c == case for n in d})
    print("  engine        " + "".join(f"{n:>9d}" for n in ns))
    for (c, s), d in sorted(table.items()):
        if c == case:
            print(
                f"  {s:<13s} "
                + "".join(f"{1e3 * d[n]:9.5f}" if n in d else " " * 9 for n in ns)
            )
