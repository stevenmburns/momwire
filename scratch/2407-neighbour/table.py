"""study.jsonl as one line per case: |dZ|/|Z| in % at x1 against the refined
mesh, broken reference / unbroken reference (and, for a run, the spread one)."""

import json

rows = {}
for ln in open("study.jsonl"):
    d = json.loads(ln)
    rows[d["case"]] = d
R = ("off", "shipped", "chain3", "all", "tagged", "driven")
print(f"{'case':34s}" + "".join(f"{r:>16s}" for r in R))
worst = {r: [] for r in R}
for n, d in rows.items():
    out = []
    for r in R:
        z = complex(*d[r][:2])
        e = [100 * abs(z - complex(*t)) / abs(complex(*t)) for t in d["ref"].values()]
        e = [e[1], e[0]]
        if "spread" in d:
            e.append(100 * abs(z - complex(*d["spread"]["all"])) / abs(z))
        worst[r].append(min(e))
        out.append("/".join(f"{x:.2f}" for x in e))
    print(f"{n:34s}" + "".join(f"{x:>16s}" for x in out))
print(
    "worst over cases, each against its kinder reference: "
    + ", ".join(f"{r} {max(v):.1f}" for r, v in worst.items())
)
print(
    "worst condition number: "
    + ", ".join(f"{r} {max(d[r][4] for d in rows.values()):.1e}" for r in R)
)
