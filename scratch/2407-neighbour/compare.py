"""corpus.py's files compared. compare.py A B: decks whose masked printout, Y
or coefficients differ; then, over printed source impedances, the moves."""

import json
import sys

a, b = ({d["deck"]: d for d in map(json.loads, open(p))} for p in sys.argv[1:3])
assert a.keys() == b.keys(), a.keys() ^ b.keys()
bits = [k for k in a if {**a[k], "z": 0} != {**b[k], "z": 0}]
hashes = [
    k
    for k in a
    if [s[0] for s in a[k].get("solves", [])] != [s[0] for s in b[k].get("solves", [])]
    or a[k].get("out") != b[k].get("out")
    or a[k].get("err") != b[k].get("err")
]
solved = sum(bool(d.get("solves")) for d in a.values())
acts = sum(any(s[1] for s in d.get("solves", [])) for d in b.values())
print(
    f"{len(a)} decks, {solved} with a bs2 solve, {acts} with a break in B; "
    f"{len(hashes)} differ in bits, {len(bits)} counting breaks"
)
moves = []
for k in hashes:
    za, zb = a[k].get("z") or [], b[k].get("z") or []
    d = [
        (abs(complex(*q) - complex(*p)) / max(abs(complex(*p)), 1e-30), p, q)
        for p, q in zip(za, zb)
    ]
    n = [max((s[1] for s in d_.get("solves", [])), default=0) for d_ in (a[k], b[k])]
    moves.append((*max(d, default=(-1, None, None)), n, k))
for m, p, q, n, k in sorted(moves, key=lambda t: -t[0]):
    print(f"{m:9.2e} breaks {n[0]}->{n[1]} {p} -> {q}  {k}")
