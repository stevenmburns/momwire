"""Compare py_gate.py dumps: per deck, max|dZ| / max|Z| and |dZin| / |Zin|,
reuse on against off in HEAD, and each state HEAD against BASE (0 means
byte-identical, which is also checked on the bytes).

    python py_compare.py BASE.npz HEAD.npz
"""

import sys

import numpy as np

base, head = np.load(sys.argv[1]), np.load(sys.argv[2])
decks = sorted({k.split(":")[0] for k in head.files})


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


print(
    f"{'deck':26s} {'on/off Z':>10s} {'on/off Zin':>11s} {'base on/off Z':>14s}  base->head off  base->head on"
)
for d in decks:
    h = {s: (head[f"{d}:{s}:Z"], head[f"{d}:{s}:zin"]) for s in ("off", "on")}
    b = {s: (base[f"{d}:{s}:Z"], base[f"{d}:{s}:zin"]) for s in ("off", "on")}
    same = {
        s: all(x.tobytes() == y.tobytes() for x, y in zip(h[s], b[s], strict=True))
        for s in ("off", "on")
    }
    print(
        f"{d:26s} {rel(h['on'][0], h['off'][0]):10.2e} {rel(h['on'][1], h['off'][1]):11.2e} "
        f"{rel(b['on'][0], b['off'][0]):14.2e}  "
        f"{'identical' if same['off'] else rel(h['off'][0], b['off'][0]):>14}  "
        f"{'identical' if same['on'] else rel(h['on'][0], b['on'][0]):>13}"
    )
