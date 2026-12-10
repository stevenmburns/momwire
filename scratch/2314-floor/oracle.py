"""momwire#2314 O: the 32-radial elevated-hub field (PLAN.md) through the
licensed NEC-5 (black box: deck in, printout out, each job in a fresh short
temp dir) and through momwire's NEC-5 drop-in (bs2, sg, razor2p) with the
floor patched to 0 (#2209's P1), the production verdict recorded.

    python oracle.py --a 0.001 --delta 0.05 --f 7 --d 0.5 0.03125 ... --out F.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2209-many-radials"))

import decks  # noqa: E402
import engines  # noqa: E402

NEC5 = "/tmp/n5bin/nec5cl-x13-static"
N_RAD = 32


def deck(a, delta, f, d):
    # Amendment 2 (O-radial): #2209's 0.2 m hub, the buried piece as long
    # as the above one (depth = hub), the node pieces graded to delta
    grade_len = 2.0 * delta
    hub = 0.2
    return decks.radial_field(
        N_RAD,
        r_cross=d / (2.0 * math.sin(math.pi / N_RAD)),
        hub_h=hub,
        depth=hub,
        a_above=a,
        a_below=a,
        grade=True,
        grade_len=grade_len,
        grade_n=2,
        freq=f,
        soil="issue",
        label=f"(momwire#2314 a={a:g} delta={delta:g} d={d:g})",
    )


def z_nec5(text):
    with tempfile.TemporaryDirectory(prefix="n5", dir="/tmp") as td:
        p = Path(td)
        (p / "i.nec").write_text(text)
        subprocess.run(
            [NEC5, "i.nec", "o.nec"], cwd=td, check=True, capture_output=True
        )
        return engines.z_of((p / "o.nec").read_text(errors="replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--d", type=float, nargs="+", required=True)
    ap.add_argument("--bases", nargs="+", default=["razor2p", "bs2", "sg"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rows = []
    for d in args.d:
        text = deck(args.a, args.delta, args.f, d)
        t0 = time.time()
        try:
            zn = z_nec5(text)
            nerr = None
        except Exception as e:  # noqa: BLE001 — a failure is a recorded outcome
            zn, nerr = None, repr(e)[:300]
        row = dict(
            a=args.a, delta=args.delta, f=args.f, d=d, nec5=repr(zn), nec5_err=nerr
        )
        print(
            f"O a={args.a * 1e3:g}mm D={args.delta:g} f={args.f:g} d={d:<10.6g} "
            f"NEC-5 {zn} {nerr or ''} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        for basis in args.bases:
            try:
                engines.z_momwire(text, basis=basis)
                why = None
            except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                why = repr(e)[:300]
            t0 = time.time()
            try:
                z = engines.z_momwire(text, basis=basis, sep=0.0)
                err = None
            except Exception as e:  # noqa: BLE001 — a refusal is a recorded outcome
                z, err = None, repr(e)[:400]
            rel = None if (z is None or zn is None) else abs(z - zn) / abs(zn)
            row[basis] = dict(z=repr(z), err=err, unpatched=why, rel=rel)
            print(
                f"O a={args.a * 1e3:g}mm D={args.delta:g} f={args.f:g} d={d:<10.6g} "
                f"{basis:8s} Z={z if z is None else f'{z:.4f}'} rel={rel} "
                f"{err or ''} unpatched={'REFUSED' if why else 'served'} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
        rows.append(row)
    args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
