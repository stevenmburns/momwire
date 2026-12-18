"""Fit the base block (a, b, c) to NEC-5 per segment count on the
base-only decks.  Usage: fit.py <decks> <n5.json> case1,case2,... n1 n2 ..."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import r2p  # noqa: E402

X0 = [1 / 6, 1 / 12, 1 / 6, 1 / 3]

decks = pathlib.Path(sys.argv[1])
n5 = json.loads(pathlib.Path(sys.argv[2]).read_text())
cases = sys.argv[3].split(",")
for n in sys.argv[4:]:
    names = [
        f"n{n}_{f}_{c}"
        for f in ("fB", "fM")
        for c in cases
        if (decks / f"n{n}_{f}_{c}.nec").exists()
    ]
    texts = {k: (decks / f"{k}.nec").read_text() for k in names}
    refs = {k: complex(*n5[k]) for k in names}

    def resid(x, texts=texts, refs=refs):
        out = []
        for k, t in texts.items():
            z = r2p.solve(t, tuple(x))
            d = (z - refs[k]) / abs(refs[k])
            out += [d.real, d.imag]
        return np.array(out)

    r = least_squares(resid, X0, diff_step=1e-3, xtol=1e-10)
    worst = np.max(np.abs(r.fun.reshape(-1, 2) @ [1, 1j]))
    print(
        f"n={n}",
        "abc=",
        np.round(r.x, 6),
        "x12=",
        np.round(r.x * 12, 5),
        f"worst={worst:.2e}",
        len(names),
        flush=True,
    )
