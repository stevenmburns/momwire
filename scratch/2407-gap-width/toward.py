# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""Do the big movers move toward the drawn 2-radius gap (x3 mesh)? Error of
today / break / gap against corpus_*_ref.jsonl; the worst printed source."""

import json
import sys
import numpy as np
from moves import load

for d in ("nec2", "nec42", "nec5"):
    T, B, G, R = (load(d, x) for x in ("today", "break", "gap", "ref"))
    E = []
    for k, r in R.items():
        if "refused" in r or len(r["z"]) != len(T[k]["z"]) or not r["z"]:
            print("  no ref", d, k.split("/")[-1], r.get("refused", "")[:90])
            continue
        zr = np.array([complex(*x) for x in r["z"]])
        o = zr != 0
        e = [
            100
            * max(abs(np.array([complex(*x) for x in A[k]["z"]]) - zr)[o] / abs(zr[o]))
            for A in (T, B, G)
        ]
        p = next((q for s in T[k]["ran"] for q in s.get("ports", []) if q[1]), None)
        E.append((k.split("/")[-1], *e, p and p[1]))
    a = np.array([x[1:4] for x in E])
    print(
        f"{d}: {len(E)} of the 40 largest movers judged; error median today {np.median(a[:, 0]):.1f} break {np.median(a[:, 1]):.1f} gap {np.median(a[:, 2]):.1f}; gap closer than today {sum(a[:, 2] < a[:, 0])}, closer than break {sum(a[:, 2] < a[:, 1])}"
    )
    for x in E:
        print(
            f"   {x[0]:44s} h/a {x[4]:8.2f}  today {x[1]:7.1f} break {x[2]:7.1f} gap {x[3]:7.1f}"
        )
