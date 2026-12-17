"""Pair base/chg lines of a gate jsonl; print mismatches and a summary."""

import json
import sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(dict)
for r in rows:
    x = r["r"]
    if x is None:
        by[(r["path"], "?", "?", "?", "?")][r["tree"]] = None
        continue
    by[(r["path"], x["cfg"], x["cheb"], x["variant"], x["threads"])][r["tree"]] = x
same = diff = 0
for k, v in by.items():
    b, c = v.get("base"), v.get("chg")
    if b is None or c is None:
        print("MISSING", k, list(v))
        continue
    ok = b["printout"] == c["printout"] and b["zrows"] == c["zrows"]
    same += ok
    diff += not ok
    if not ok or "-v" in sys.argv:
        print(
            "SAME" if ok else "DIFF",
            k,
            b["printout"],
            c["printout"],
            b["zrows"],
            c["zrows"],
            c["book"],
        )
print(f"pairs {same + diff}: same {same}, diff {diff}")
