"""momwire#2373: medians of `rl2373.sh`'s table, one row per deck and thread
count, one column per build, and the printout hashes per deck.
usage: ana2373.py TABLE..."""

import collections
import re
import statistics
import sys

ORDER = ["W105", "W106", "S105", "S106", "S105w", "S106w"]
solve = collections.defaultdict(list)
shas = collections.defaultdict(set)
for path in sys.argv[1:]:
    for line in open(path):
        f = line.strip().split("|")
        if len(f) < 6:
            continue
        deck, basis, build, T = f[0], f[1], f[2], f[3]
        m = re.search(r"solve=([0-9.]+)", f[5])
        if m is None:
            print("FAILED:", line.strip())
            continue
        solve[(deck, basis, T, build)].append(float(m.group(1)))
        shas[(deck, basis, build[1:4] if basis == "bs2" else "")].add(
            re.search(r"sha=(\w+)", f[5]).group(1)
        )

rows = sorted({k[:3] for k in solve})
print("deck basis T | " + " ".join(f"{b:>7}" for b in ORDER) + " | n")
for r in rows:
    cells, n = [], set()
    for b in ORDER:
        v = solve.get((*r, b))
        cells.append(f"{statistics.median(v):7.3f}" if v else "      -")
        if v:
            n.add(len(v))
    print(f"{r[0]} {r[1]} {r[2]} | " + " ".join(cells) + f" | {sorted(n)}")
print()
for k, v in sorted(shas.items()):
    print("sha", k, sorted(v))
