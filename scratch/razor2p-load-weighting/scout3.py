"""Three weightings of razor2p's series-loading stencil against licensed
NEC-5 (seam.py, Python route, any tree): path (3/8, 1/8, the shipped weights
before momwire#2416), gram (1/3, 1/6, after), and mixed = gram except on
the non-interior tents (junction, grounded, crossing), which keep the path
weights.  If NEC-5 reads gram and not mixed, the special tents need the Gram
too.  Usage: scout3.py <NEC-5 outs dir> <out json> <decks...>"""

import json
import pathlib
import sys

import seam
from probe_ours import drive_z, solve

W = {
    "path": ((0.375, 0.125), None),
    "gram": ((1 / 3, 1 / 6), None),
    "mixed": ((1 / 3, 1 / 6), (0.375, 0.125)),
}
outs, out_json = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
res = {}
for f in sys.argv[3:]:
    p = pathlib.Path(f)
    row = {}
    for m, ((a, b), sp) in W.items():
        seam.SEEN["special_entries"] = 0
        seam.use(a, b, special=sp)
        z = solve(p.read_text())
        row[m] = [z.real, z.imag]
        if sp is not None:
            row["special_entries"] = seam.SEEN["special_entries"]
    seam.restore()
    n5 = drive_z((outs / f"{p.stem}.out").read_text(errors="replace"))
    row["nec5"] = [n5.real, n5.imag]
    res[p.stem] = row
    g = {m: abs(complex(*row[m]) - n5) / abs(n5) * 100 for m in W}
    print(
        f"{p.stem:20} nec5 {n5:.5g}  path {g['path']:7.3f}%  gram {g['gram']:7.3f}%"
        f"  mixed {g['mixed']:7.3f}%  (special entries {row['special_entries']})",
        flush=True,
    )
out_json.write_text(json.dumps(res, indent=1))
