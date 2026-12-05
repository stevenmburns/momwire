"""The Python route's per-frequency fill, three ways, on one deck:

  off       MOMWIRE_X_PAIR_REUSE=0
  served    =1, the plan served (as shipped)
  declined  =1 with the plan declined (the small-deck floor raised past the
            deck by its test hook): the fill reuse-on runs where the census
            declines, the same-edge Toeplitz form (`offset_reuse`) still on

    python fill_modes.py DECK STEPS [REPEATS]

ms per frequency of `_compute_Z_operator` (the fill), median over REPEATS
renders after a warm one, the modes interleaved.
"""

import os
import statistics
import sys
import time
from pathlib import Path

from momwire import _accel, bspline
from momwire.dropin.nec5 import _shell

acc = _accel.acc
path, steps = sys.argv[1], int(sys.argv[2])
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
text = "\n".join(
    " ".join([*ln.split()[:2], str(steps), *ln.split()[3:]])
    if ln.startswith("FR ")
    else ln
    for ln in Path(path).read_text().splitlines()
)
spent = [0.0, 0]
orig = bspline.BSplineSolver._compute_Z_operator
depth = [0]


def timed(self, *a, **k):
    if depth[0]:
        return orig(self, *a, **k)
    depth[0] += 1
    t0 = time.perf_counter()
    try:
        return orig(self, *a, **k)
    finally:
        spent[0] += time.perf_counter() - t0
        spent[1] += 1
        depth[0] -= 1


bspline.BSplineSolver._compute_Z_operator = timed


def mode(name):
    if name == "off":
        os.environ["MOMWIRE_X_PAIR_REUSE"] = "0"
        acc.bspline_reuse_set_small_deck_segs(-1)
    else:
        os.environ["MOMWIRE_X_PAIR_REUSE"] = "1"
        acc.bspline_reuse_set_small_deck_segs(10**9 if name == "declined" else -1)
    acc.bspline_reuse_cache_clear()


res = {m: [] for m in ("off", "served", "declined")}
for m in res:
    mode(m)
    _shell.render(text, basis="bs2")  # warm
for _ in range(reps):
    for m in res:
        mode(m)
        _shell.render(text, basis="bs2")  # the census, once per mode
        spent[:] = [0.0, 0]
        out = _shell.render(text, basis="bs2")
        res[m].append(spent[0] / max(spent[1], 1) * 1e3)
        note = out.splitlines()[2].strip()
        if _ == 0:
            print(f"  {m:9s} line 3: {note}")
row = {m: statistics.median(v) for m, v in res.items()}
print(
    f"{Path(path).stem:12s} fill ms/step  off {row['off']:8.2f}  served {row['served']:8.2f}"
    f"  declined {row['declined']:8.2f}  served/declined {row['served'] / row['declined']:.3f}"
)
