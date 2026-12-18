"""Licensed NEC-5 as a black-box witness on momwire#2218's decks: each deck in
a fresh temporary directory, OMP_NUM_THREADS=1, the printout read for the
input impedance only. Run on Haswell under `flock -s ~/timing.lock`.

    python nec5_witness.py --exe ~/stevenmburns/bench-nec42/exe/nec5-ripplefix \
        --out nec5.json [--jobs 4] [--legs-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import decks

_NUM = r"[-+]?\d\.\d+E[-+]\d+"


def z_of(text):
    i = text.index("ANTENNA INPUT PARAMETERS")
    for line in text[i:].splitlines()[1:12]:
        nums = re.findall(_NUM, line)
        if len(nums) >= 8:
            return complex(float(nums[4]), float(nums[5]))
    raise ValueError("no impedance row")


def run(exe, text):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "model.nec").write_text(text)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        subprocess.run(
            [exe],
            input="model.nec\nmodel.out\n",
            text=True,
            cwd=td,
            env=env,
            check=True,
            capture_output=True,
        )
        return z_of((p / "model.out").read_text(errors="replace"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--legs-only", action="store_true")
    ap.add_argument("--ms", default=",".join(map(str, decks.MS)))
    args = ap.parse_args()
    exe = os.path.expanduser(args.exe)
    ms = tuple(int(x) for x in args.ms.split(","))
    cases = [(n, m) for n in decks.NS for m in ms]
    texts = {c: decks.deck(*c, legs_only=args.legs_only) for c in cases}
    with ThreadPoolExecutor(args.jobs) as ex:
        zs = dict(zip(cases, ex.map(lambda c: run(exe, texts[c]), cases)))
    out = {
        "exe_sha256": hashlib.sha256(Path(exe).read_bytes()).hexdigest(),
        "legs_only": args.legs_only,
        "rows": [
            dict(n=n, m=m, sha=decks.sha(texts[(n, m)]), re=z.real, im=z.imag)
            for (n, m), z in zs.items()
        ],
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    for r in out["rows"]:
        print(r["n"], r["m"], f"{r['re']:.3f} {r['im']:+.3f}j")


if __name__ == "__main__":
    main()
