"""momwire#2367: the above-ground image term's touching pairs (a wire
standing on the ground meets its image at the foot), left out of #2296's
census or graded, at the free-space order and at raised references.

    python probe_above.py MODE OUT.jsonl DECK SETTING [SETTING ...]

MODE `off` (`_bspline_close_pairs.TOUCHING_IMAGES = False`, before #2367)
or `above` (graded, shipped); SETTING `label=BASE:LADDER` as in #2366's probe, read
through the module globals `bspline.DEFAULT_N_QP_PAIR` /
`DEFAULT_PAIR_ORDER_LADDER` (an above-ground deck's), refused unless the
solver resolved them.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2366-buried-orders"))

import probe_orders as po  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402
from momwire import bspline as bs  # noqa: E402


def main():
    warnings.simplefilter("ignore")
    mode, out, deck, *settings = sys.argv[1:]
    assert mode in ("off", "above"), mode
    cp.TOUCHING_IMAGES = mode == "above"
    from threadpoolctl import threadpool_limits

    for s in settings:
        label, base, ladder = po.parse_setting(s)
        bs.DEFAULT_N_QP_PAIR = base
        bs.DEFAULT_PAIR_ORDER_LADDER = ladder
        cp._HAVE_ACCEL_IMAGE = po._CP_ACCEL[1] and base <= 128
        cp._HAVE_ACCEL = po._CP_ACCEL[0] and base <= 128
        want = tuple((r, n) for r, n in ladder if n < base)
        t0 = time.perf_counter()
        with threadpool_limits(limits=1):
            seen = po.run(deck)
        dt = time.perf_counter() - t0
        zs = []
        for q, lad, y in seen:
            if q != base or tuple(lad) != want:
                raise RuntimeError(f"{deck} {label}: resolved {q} {lad}")
            Zp = np.linalg.inv(np.atleast_2d(np.asarray(y, dtype=complex)))
            zs.append([[float(v.real), float(v.imag)] for v in Zp.ravel()])
        row = dict(
            deck=Path(deck).name,
            label=f"{label}@{mode}",
            base=base,
            ladder=[list(x) for x in want],
            Z=zs,
            wall=dt,
        )
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"{Path(deck).name:24s} {label + '@' + mode:14s} "
            f"{complex(*zs[0][0]):.10f} {dt:6.1f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
