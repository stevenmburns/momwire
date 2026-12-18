"""Compare razor2p (before/after json) to licensed NEC-5 printouts.
Usage: cmp.py <outs dir> <before json> [<after json>]"""

import json
import pathlib
import re
import sys

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def drive_z(t):
    lines = t.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))


outs = pathlib.Path(sys.argv[1])
js = [json.load(open(a)) for a in sys.argv[2:]]
print(
    f"{'deck':24} {'NEC-5':>22} "
    + " ".join(f"{'ours' + str(i):>22} {'gap':>8}" for i in range(len(js)))
)
for p in sorted(outs.glob("*.out")):
    n5 = drive_z(p.read_text(errors="replace"))
    row = f"{p.stem:24} {n5.real:11.5g}{n5.imag:+11.5g}j "
    for j in js:
        z = complex(*j[p.stem])
        row += f"{z.real:11.5g}{z.imag:+11.5g}j {abs(z - n5) / abs(n5) * 100:7.3f}% "
    print(row)
