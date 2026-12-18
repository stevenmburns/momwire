"""One (engine, N, m) solve of momwire#2218's 1-degree radial deck through
momwire's NEC-5 drop-in, in-process, appended as one JSON line to `--out`.

Engines (the `--engine` value):

  bs2-on      bs2, B1 (`crossing_above_rule`) at its default, on
  bs2-off     bs2, MOMWIRE_X_CROSSING_ABOVE_RULE=0 (the q = 6 route)
  bs2-on-c4   bs2, B1 on, its per-pair listing constant
              (`bspline._REMAINDER_GRADED_C`) four times larger: the
              reference B1's own evidence uses
  bs2-off-c4  bs2, B1 off, the same constant x4 (the control: off must not
              read it on the crossing block)
  bs1-on / bs1-off   the same switch on degree-1 B-splines
  razor2p, sg, sinusoidal   as served (a refusal is recorded, not raised)

Counters prove which route ran: `b1` counts entries to the B1 above-block
route, `lazy` the q = 6 route's lazy above grid, and `c` is the listing
constant the solve read.

    python run_case.py --engine bs2-on --n 4 --m 1 --out results.jsonl
    python run_case.py --engine bs2-on --n 4 --m 1 --legs-only --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import decks

ENV = "MOMWIRE_X_CROSSING_ABOVE_RULE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--legs-only", action="store_true")
    ap.add_argument("--parts", default=None, help="mast,above,buried multipliers")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    eng = args.engine
    basis = eng.split("-")[0]
    if eng.endswith(("-off", "-off-c4")):
        os.environ[ENV] = "0"
    else:
        os.environ.pop(ENV, None)

    import momwire
    from momwire import _below_interface, bspline
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5 import _serve

    seen = {"b1": 0, "lazy": 0}
    real_b1 = _below_interface._crossing_above_remainder
    real_lazy = _below_interface.lazy_above_grid

    def b1(*a, **kw):
        seen["b1"] += 1
        return real_b1(*a, **kw)

    def lazy(*a, **kw):
        seen["lazy"] += 1
        return real_lazy(*a, **kw)

    _below_interface._crossing_above_remainder = b1
    _below_interface.lazy_above_grid = lazy
    if eng.endswith("-c4"):
        bspline._REMAINDER_GRADED_C = 4.0 * bspline._REMAINDER_GRADED_C

    parts = tuple(int(x) for x in args.parts.split(",")) if args.parts else None
    text = decks.deck(args.n, args.m, legs_only=args.legs_only, parts=parts)
    row = dict(
        engine=eng,
        n=args.n,
        m=args.m,
        legs_only=args.legs_only,
        parts=args.parts,
        sha=decks.sha(text),
        momwire=momwire.__file__,
        env=os.environ.get(ENV),
        c=bspline._REMAINDER_GRADED_C,
    )
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = _serve.serve(parse_nec5(text), basis=basis)
        z = complex(run.sources[0].impedance)
        row.update(re=z.real, im=z.imag)
    except Exception as exc:  # noqa: BLE001 — a refusal is a result here
        row.update(error=f"{type(exc).__name__}: {exc}"[:400])
    row.update(seconds=round(time.perf_counter() - t0, 1), **seen)
    print(json.dumps(row), flush=True)
    with args.out.open("a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
