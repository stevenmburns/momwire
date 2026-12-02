"""Amendment 5's byte-identity gate: every deck in the list through the
production drop-in (no patch) on bs2, razor2p and sg, Z as repr (17 digits,
so equal text is equal bits) or the refusal sentence. Run at the base SHA
and at the change SHA on the same box; `--diff A B` then lists every deck
SERVED at the base whose Z moved (must be none) and every deck whose
outcome changed from refused to served (the lift).

    python bytes.py --out F.json
    python bytes.py --diff base.json change.json
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import momwire

import specs

BASES = ("bs2", "razor2p", "sg")


def deck_list():
    out = {}
    for n in (8, 16):
        out[f"C n={n} m=1"] = specs.c_deck(n, 1)
        out[f"C2 n={n} m=1"] = specs.c2_deck(n, 1)
        out[f"C2 n={n} m=2"] = specs.c2_deck(n, 2)
    for n in specs.G_NS:
        for sl in specs.G_SLOPES:
            out[f"G n={n} slope={sl:g} m=1"] = specs.g_deck(n, sl, 1)
    for n in (4, 8, 16):
        for sl in specs.H_SLOPES:
            out[f"H n={n} slope={sl:g} m=1"] = specs.h_deck(n, sl, 1)
    for n in specs.R_NS:
        out[f"R n={n} soil=poor far=16th m=1"] = specs.r_deck(n, "poor", specs.A_N / 16)
    return out


def run(out):
    from momwire.deck._nec5 import parse_nec5
    from momwire.dropin.nec5 import _serve

    rows = {}
    for name, text in deck_list().items():
        for b in BASES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    z = repr(
                        complex(
                            _serve.serve(parse_nec5(text), basis=b).sources[0].impedance
                        )
                    )
                except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                    z = f"REFUSED {type(e).__name__}: {str(e)[:90]}"
            rows[f"{name} | {b}"] = z
            print(f"{name:<28s} {b:<8s} {z[:100]}", flush=True)
    Path(out).write_text(
        json.dumps(dict(momwire_file=momwire.__file__, rows=rows), indent=1)
    )


def diff(a, b):
    A, B = json.load(open(a))["rows"], json.load(open(b))["rows"]
    moved = [k for k in A if not A[k].startswith("REFUSED") and A[k] != B[k]]
    lifted = [
        k for k in A if A[k].startswith("REFUSED") and not B[k].startswith("REFUSED")
    ]
    still = [k for k in A if A[k].startswith("REFUSED") and B[k].startswith("REFUSED")]
    served = [k for k in A if not A[k].startswith("REFUSED")]
    print(f"served at base: {len(served)}; of them moved at change: {len(moved)}")
    for k in moved:
        print("  MOVED", k, A[k], "->", B[k])
    print(f"refused at base, served at change: {len(lifted)}")
    for k in lifted:
        print("  LIFT ", k, B[k])
    print(f"refused at both: {len(still)}")
    for k in still:
        print("  STILL", k, B[k][:110])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--diff", nargs=2)
    args = ap.parse_args()
    if args.diff:
        diff(*args.diff)
    else:
        run(args.out)
