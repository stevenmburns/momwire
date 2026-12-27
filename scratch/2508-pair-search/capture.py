"""Hash every array the bend pair search returns, rendering decks through the
NEC-5 drop-in with bend_exact_kernel on (razor2p, bs2 C++, bs2 numpy), and
the printout's input-parameter block: run once on the base commit and once on
the branch, then `cmp.py old.json new.json` (momwire#2508).

The base commit was run from a copy of its src/momwire (with the built .so
files) on PYTHONPATH. `patho` renders the issue's mixed deck at N 1200 and
4800 (the bs2 numpy path skipped at 4800: the base needs over 3 GB there).

Usage: python capture.py <out.json> [patho]
"""

import hashlib
import json
import math
import os
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

os.environ["MOMWIRE_X_BEND_EXACT_KERNEL"] = "1"
from momwire import _bend_exact_kernel as BK  # noqa: E402
from momwire import _bend_exact_kernel_bs2 as BB  # noqa: E402
from momwire.dropin.nec5._shell import close_deck, render  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REC = []


def h(x):
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return f"{a.dtype.str}{a.shape}:" + hashlib.sha256(a.tobytes()).hexdigest()[:16]
    if isinstance(x, (tuple, list)):
        return [h(y) for y in x]
    if isinstance(x, (int, float, np.integer, np.floating, bool)):
        return repr(x)
    if x is None:
        return None
    if isinstance(x, (BK.Plan, BB.Plan)):
        return {
            s: h(getattr(x, s))
            for s in type(x).__slots__
            if s not in ("exact_by_k", "by_k", "terms")
        }
    if isinstance(x, OrderedDict):
        return None
    return repr(type(x))


def wrap(mod, name):
    f = getattr(mod, name)

    def g(*a, **k):
        out = f(*a, **k)
        REC.append((f"{mod.__name__.split('.')[-1]}.{name}", h(out)))
        return out

    setattr(mod, name, g)


for mod, name in (
    (BK, "select_pairs"),
    (BK, "build_plan"),
    (BB, "select_pairs"),
    (BB, "inside_weight"),
    (BB, "_selected"),
    (BB, "build_plan"),
):
    wrap(mod, name)


def patho(n, sides=24):
    r = 1.0 / (2 * math.pi)
    a = 1.0 / n
    per = n // sides
    lines = ["CM invented fat loop and one long thin wire", "CE"]
    for t in range(sides):
        c0, s0 = math.cos(2 * math.pi * t / sides), math.sin(2 * math.pi * t / sides)
        c1, s1 = (
            math.cos(2 * math.pi * (t + 1) / sides),
            math.sin(2 * math.pi * (t + 1) / sides),
        )
        lines.append(
            f"GW {t + 1} {per} {r * c0:.6f} {r * s0:.6f} 0 {r * c1:.6f} {r * s1:.6f} 0 {a:.6g}"
        )
    lines.append(f"GW {sides + 1} 2 0 0 0.05 0 0 1.05 {a:.6g}")
    lines += ["GE 0", "FR 0 1 0 0 299.7925", f"EX 0 1 {per // 2 + 1} 0 1", "XQ", "EN"]
    return "\n".join(lines) + "\n"


def decks(which):
    if which == "patho":
        for n in (1200, 4800):
            yield f"patho_{n}", patho(n)
        return
    for d in (
        "tests/data/bend_exact_kernel_2494",
        "tests/data/bs2_bend_exact_kernel_2497",
        "tests/fixtures/stable_path_bends_2494",
    ):
        for p in sorted((ROOT / d).glob("*.nec")):
            yield f"{d.split('/')[-1]}/{p.name}", close_deck(p.read_text())


out = {}
which = sys.argv[2] if len(sys.argv) > 2 else "all"
for name, deck in decks(which):
    for basis, accel in (("razor2p", True), ("bs2", True), ("bs2", False)):
        if which == "patho" and basis == "bs2" and not accel and "4800" in name:
            continue
        BB.USE_ACCEL = accel
        BK.clear()
        BB.clear()
        REC.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pr = render(deck, basis=basis)
        i = pr.find("ANTENNA INPUT PARAMETERS")
        out[f"{name}|{basis}|{accel}"] = {"rec": list(REC), "zin": pr[i : i + 600]}
        print(name, basis, accel, len(REC), flush=True)
BB.USE_ACCEL = True
json.dump(out, open(sys.argv[1], "w"), indent=0)
