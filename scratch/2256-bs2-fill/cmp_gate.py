"""momwire#2256: two `py_gate.py` (or `exe_run.sh`) result files, deck by
deck: every recorded hash must be equal. Exit 1 on any difference."""

import json
import sys

KEYS = ("printout", "z", "arrays", "out", "files", "rc")


def load(p):
    return {r["deck"]: r for r in map(json.loads, open(p))}


a, b = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for deck in a:
    ra, rb = a[deck], b.get(deck)
    if (
        rb is None
        or "error" in ra
        or "error" in rb
        or ("out" not in ra and "printout" not in ra)
    ):
        print("MISSING/ERROR", deck)
        bad += 1
        continue
    diff = [k for k in KEYS if ra.get(k) != rb.get(k)]
    nz = len(ra.get("z", []))
    print(
        ("DIFF " + ",".join(diff)) if diff else "same",
        deck,
        "nZ=%d" % nz,
        "calls a=%s b=%s" % (ra.get("calls"), rb.get("calls")) if "calls" in ra else "",
    )
    bad += bool(diff)
print("decks %d, differing %d" % (len(a), bad))
sys.exit(1 if bad else 0)
