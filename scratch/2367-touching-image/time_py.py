"""momwire#2367: base-vs-change timing of the Python route (the NEC-5 seam,
`_shell.render`, bs2), paired and interleaved in one process.

    python time_py.py OUT.jsonl REPS DECK...

Run once per configuration, with the environment naming it:
MOMWIRE_THREADS / OMP_NUM_THREADS / OPENBLAS_NUM_THREADS = T and, for SSE2,
MOMWIRE_FORCE_VARIANT=sse2 (the extension's override; the row records the
variant that loaded and is refused if it is not the one asked for).

"change" is the shipped record; "base" is the tree before #2367: the
touching image pairs left out of the census (`_bspline_close_pairs.
TOUCHING_IMAGES = False`, which the C++ census takes as its `touching`) and
the module globals `bspline.BURIED_N_QP_PAIR` / `BURIED_PAIR_ORDER_LADDER`
back at 128 / ((0.1, 32), (1.05, 8), (4.0, 4)), which `BSplineSolver.
n_qp_pair` / `pair_order_ladder` read at resolution time. Every render
is checked to have resolved the ladder it was meant to run, and the fill
(`BSplineSolver._compute_Z_operator_buried`) is timed by a wrapper that
also counts its calls, so a render served from a cache cannot report a
fill it never ran. One untimed render of each first, then REPS rounds
alternating base and change.
"""

import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

from momwire import _bspline_close_pairs as cp
from momwire import bspline as bs
from momwire.dropin.nec5 import _printout, _shell

OLD = (128, ((0.1, 32), (1.05, 8), (4.0, 4)), False)
NEW = (bs.BURIED_N_QP_PAIR, bs.BURIED_PAIR_ORDER_LADDER, True)
assert NEW == (8, ((4.0, 4),), True), NEW

out, reps, *decks = sys.argv[1:]
reps = int(reps)
variant = _printout._accelerator_variant()
want = os.environ.get("MOMWIRE_FORCE_VARIANT") or variant
assert variant == want, (variant, want)
T = int(os.environ.get("MOMWIRE_THREADS", "0"))

FILL = []
LADDERS = []
_real = bs.BSplineSolver._compute_Z_operator_buried


def _timed(self, *a, **kw):
    LADDERS.append((self.n_qp_pair, tuple(self.pair_order_ladder)))
    t0 = time.perf_counter()
    try:
        return _real(self, *a, **kw)
    finally:
        FILL.append((time.perf_counter() - t0) * 1e3)


bs.BSplineSolver._compute_Z_operator_buried = _timed


def render(text, side):
    base, ladder, touching = side
    bs.BURIED_N_QP_PAIR = base
    bs.BURIED_PAIR_ORDER_LADDER = ladder
    cp.TOUCHING_IMAGES = touching
    FILL.clear()
    LADDERS.clear()
    t0 = time.perf_counter()
    o = _shell.render(text, basis="bs2", dialect="nec5")
    total = (time.perf_counter() - t0) * 1e3
    assert "INPUT PARAMETERS" in o
    assert FILL, "no buried fill ran"
    assert set(LADDERS) == {(base, ladder)}, (LADDERS, side)
    return dict(fill=sum(FILL), total=total, fills=len(FILL))


warnings.simplefilter("ignore")
for deck in decks:
    text = _shell.read_deck(Path(deck))
    sides = {"base": OLD, "change": NEW}
    for lad in sides.values():
        render(text, lad)
    rows = {s: [] for s in sides}
    for _ in range(reps):
        for s, lad in sides.items():
            rows[s].append(render(text, lad))
    rec = dict(deck=Path(deck).name, variant=variant, threads=T, reps=reps)
    for s in sides:
        for k in ("fill", "total"):
            rec[f"{s}_{k}"] = statistics.median(r[k] for r in rows[s])
        rec[f"{s}_runs"] = rows[s]
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"{rec['deck']:28s} {variant} T={T}  fill {rec['base_fill']:8.2f} -> "
        f"{rec['change_fill']:8.2f} ms  total {rec['base_total']:8.2f} -> "
        f"{rec['change_total']:8.2f} ms",
        flush=True,
    )
