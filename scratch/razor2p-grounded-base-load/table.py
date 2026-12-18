"""Compare razor2p (tree, and reweighted base blocks) with NEC-5 on every deck.
Usage: table.py <decks> <n5.json> <out.json> [a,b,c ...]"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import r2p  # noqa: E402

decks = pathlib.Path(sys.argv[1])
n5 = json.loads(pathlib.Path(sys.argv[2]).read_text())
hyps = [None] + [tuple(eval(s)) for s in sys.argv[4:]]
res = {}
for p in sorted(decks.glob("*.nec")):
    ref = complex(*n5[p.stem])
    row = []
    for h in hyps:
        try:
            z = r2p.solve(p.read_text(), h)
            row.append([z.real, z.imag, abs(z - ref) / abs(ref)])
        except Exception as e:  # noqa: BLE001
            row.append(repr(e)[:80])
    res[p.stem] = {"n5": [ref.real, ref.imag], "r2p": row}
    print(
        p.stem.ljust(16),
        f"{ref:.5g}".ljust(22),
        "  ".join(f"{r[2] * 100:8.4f}%" if isinstance(r, list) else r for r in row),
        flush=True,
    )
pathlib.Path(sys.argv[3]).write_text(json.dumps(res, indent=0))
