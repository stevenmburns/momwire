"""momwire#2209 (c), the momwire half: the issue's reproduction at N = 8, 16,
24, 32 (`specs.c_deck`), bs2 and razor2p, refine 1, 2 (4 with --m4).

First the deck as production serves it (no patch): the refusal sentence, or
Z. Then with the probe patches P1 (the floor at --sep, default: production's)
and P2, unless --production (src change landed: no patches at all).

    python ladder.py --out F.json [--sep 0.5] [--m4] [--production]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import momwire

import engines
import specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sep", type=float, default=None)
    ap.add_argument("--m4", action="store_true")
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--bases", default="bs2,razor2p")
    ap.add_argument("--ns", default=",".join(map(str, specs.C_NS)))
    ap.add_argument("--reading", choices=("C", "C2"), default="C")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    meta = dict(
        momwire_file=momwire.__file__,
        sep=args.sep,
        production=args.production,
    )
    print(meta, flush=True)
    rows = []
    refine = (1, 2, 4) if args.m4 else (1, 2)
    make = specs.c_deck if args.reading == "C" else specs.c2_deck
    for n in map(int, args.ns.split(",")):
        for basis in args.bases.split(","):
            if not args.production:
                text = make(n, 1)
                try:
                    z = engines.z_momwire(text, basis=basis)
                    why = None
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    z, why = None, f"{type(e).__name__}: {e}"
                rows.append(
                    dict(part="unpatched", n=n, basis=basis, z=repr(z), why=why)
                )
                print(f"N={n} {basis} unpatched: {why or z}", flush=True)
            for m in refine:
                text = make(n, m)
                t0 = time.time()
                kw = {} if args.production else dict(sep=args.sep, members=True)
                try:
                    z = engines.z_momwire(text, basis=basis, **kw)
                    why = None
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    z, why = None, f"{type(e).__name__}: {e}"
                secs = time.time() - t0
                rows.append(
                    dict(
                        part="served",
                        name=f"{args.reading} n={n} m={m}",
                        sha=specs.sha(text),
                        n=n,
                        m=m,
                        basis=basis,
                        z=repr(z),
                        why=why,
                        secs=secs,
                    )
                )
                print(
                    f"N={n} m={m} {basis}: {why or f'{z:.4f}'} ({secs:.0f}s)",
                    flush=True,
                )
                args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    args.out.write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
