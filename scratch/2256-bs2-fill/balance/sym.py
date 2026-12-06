"""sym.py EXE RAW [RAW...]: the region shim's table, symbolized with
addr2line, sorted by lost thread time. Several RAW files are summed.

busy = body - inbar (per-thread time in the outlined body, less its
in-region barrier waits); lost = nthreads*wall - busy: fork/join, the
end-of-region wait, and the in-region barrier waits.
"""

import re
import subprocess
import sys

exe, raws = sys.argv[1], sys.argv[2:]
rows = {}
hdr = []
for raw in raws:
    for line in open(raw):
        if line.startswith("#"):
            hdr.append(line.strip())
            continue
        f = line.split()
        r = rows.setdefault(
            f[0], dict(off=f[0], calls=0, wall=0, nwall=0, body=0, inbar=0, mm=0)
        )
        r["calls"] += int(f[1])
        for k, i in (("wall", 2), ("nwall", 3), ("body", 4), ("inbar", 5), ("mm", 6)):
            r[k] += float(f[i]) / len(raws)
    r["calls"] //= 1
rows = list(rows.values())
for r in rows:
    o = subprocess.run(
        ["addr2line", "-f", "-C", "-e", exe, r["off"]], capture_output=True, text=True
    ).stdout.splitlines()
    fn = re.sub(r"\(.*\)", "()", o[0]) if o else "?"
    loc = o[1].split("/")[-1] if len(o) > 1 else "?"
    r["name"] = fn[:60] + " @" + loc
tw = sum(r["wall"] for r in rows)
tl = sum(r["nwall"] - r["body"] + r["inbar"] for r in rows)
for h in hdr:
    print(h)
print(
    f"{'wall_ms':>9} {'calls':>7} {'busy_ms':>9} {'lost_ms':>9} {'inbar':>8} {'maxmean':>8}  region"
)
for r in sorted(rows, key=lambda r: -(r["nwall"] - r["body"] + r["inbar"])):
    lost = r["nwall"] - r["body"] + r["inbar"]
    print(
        f"{r['wall']:9.1f} {r['calls'] // len(raws):7d} {r['body'] - r['inbar']:9.1f} {lost:9.1f} "
        f"{r['inbar']:8.1f} {r['mm']:8.1f}  {r['name']}"
    )
print(f"total region wall {tw:.1f} ms, lost thread-ms {tl:.1f}")
