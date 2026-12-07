"""Per-fill wall of razor2p through the NEC-5 drop-in, in this process.

    python stages_razor.py DECK [--reuse 0|1] [--basis razor2p]

Wraps the razor fill (`_assemble_Z_from_prepared`), the plan call
(`razor_reuse_plan`) and the class values (`_pair_reuse_begin`'s share) and
prints one JSON line per fill, then the last plan's stats.
"""

import argparse
import json
import os
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("deck")
ap.add_argument("--reuse", type=int, default=1)
ap.add_argument("--basis", default="razor2p")
a = ap.parse_args()
os.environ["MOMWIRE_X_PAIR_REUSE"] = str(a.reuse)

from momwire import razor  # noqa: E402
from momwire.dropin.nec5 import _shell  # noqa: E402

acc = {}
fills = []


def timed(owner, name, key):
    fn = getattr(owner, name)

    def w(*x, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*x, **kw)
        finally:
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t0

    setattr(owner, name, w)


cls = razor.RazorSolver if hasattr(razor, "RazorSolver") else None
if cls is None:
    for v in vars(razor).values():
        if isinstance(v, type) and hasattr(v, "_assemble_Z_from_prepared"):
            cls = v
            break
orig = cls._assemble_Z_from_prepared


def fill(self, *x, **kw):
    acc.clear()
    t0 = time.perf_counter()
    out = orig(self, *x, **kw)
    fills.append(
        dict(
            wall=round(time.perf_counter() - t0, 4),
            **{k: round(v, 4) for k, v in acc.items()},
            declined=getattr(self, "pair_reuse_declined", None),
        )
    )
    return out


cls._assemble_Z_from_prepared = fill
timed(cls, "_pair_reuse_begin", "begin")
timed(razor._acc, "razor_reuse_plan", "plan")
with tempfile.TemporaryDirectory() as d:
    _shell.main([a.deck, os.path.join(d, "out.txt")], basis=a.basis)
for f in fills:
    print(json.dumps(f))
st = razor._PAIR_REUSE_STATS[0] if getattr(razor, "_PAIR_REUSE_STATS", None) else None
if st:
    print(
        {
            k: st[k]
            for k in (
                "n_seg",
                "pairs",
                "classes",
                "near_pairs",
                "rep_evals",
                "census_seconds",
                "declined",
                "has_image",
                "remainder",
            )
        }
    )
