import json
import sys

o, n = [json.load(open(f)) for f in sys.argv[1:3]]
print(o["file"], n["file"])


def k(r):
    return (r["g"], r["r"], r["t"])


N = {k(r): r for r in n["rows"]}
O = {k(r): r for r in o["rows"]}
gs = list(dict.fromkeys(r["g"] for r in o["rows"]))
rs = sorted({r["r"] for r in o["rows"]})
ts = sorted({r["t"] for r in o["rows"]})
for rt in ("1e-06", "1e-09", "1e-12"):
    print(f"\n#### rtol {rt}: digits before → after")
    for g in gs:
        print(
            f"\n{g}\n\n| R1/λ | "
            + " | ".join(f"θ={t:g} ({O[(g, rs[0], t)]['form']})" for t in ts)
            + " |\n"
            + "|---" * (len(ts) + 1)
            + "|"
        )
        for r in rs:
            print(
                f"| {r:g} | "
                + " | ".join(
                    f"{O[(g, r, t)][rt]:.2f} → {N[(g, r, t)][rt]:.2f}"
                    if O[(g, r, t)][rt] != N[(g, r, t)][rt]
                    else f"{O[(g, r, t)][rt]:.2f} ="
                    for t in ts
                )
                + " |"
            )
    d = [N[q][rt] - O[q][rt] for q in O]
    H = [q for q in O if O[q]["form"] == "H"]
    print(
        "\nworst change",
        min(d),
        "changed",
        sum(x != 0 for x in d),
        "of",
        len(d),
        "| H min before/after",
        min(O[q][rt] for q in H),
        min(N[q][rt] for q in H),
        "| H min at R1>=0.01 before/after",
        min(O[q][rt] for q in H if q[1] >= 0.01),
        min(N[q][rt] for q in H if q[1] >= 0.01),
        "| R1<=1e-3 after",
        min(N[q][rt] for q in H if q[1] <= 1e-3),
    )
