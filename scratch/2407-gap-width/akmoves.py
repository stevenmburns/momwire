# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
import json
import glob
import numpy as np

R = [json.loads(l) for f in ("ak_0.jsonl", "ak_1.jsonl") for l in open(f)]
R = [r for r in R if "gap" in r]
w = lambda p, q: (
    100 * max(abs(complex(*a) - complex(*b)) / abs(complex(*a)) for a, b in zip(p, q))
)
ref = (
    {r["design"]: r for r in map(json.loads, open("ak_ref.jsonl"))}
    if glob.glob("ak_ref.jsonl")
    else {}
)
print(
    len(R),
    "designs; ports",
    sum(len(s["ports"]) for r in R for s in r["gap"]["ran"]),
    "corrected",
    sum(s.get("corrected", 0) for r in R for s in r["gap"]["ran"]),
    "h/a min",
    min(p[1] for r in R for s in r["gap"]["ran"] for p in s["ports"] if p[1]),
)
for n, x, y in (
    ("today -> break", "off", "on"),
    ("today -> gap", "off", "gap"),
    ("break -> gap", "on", "gap"),
):
    v = sorted(((w(r[x]["z"], r[y]["z"]), r["design"]) for r in R), reverse=True)
    u = np.array([a for a, _ in v])
    m = u[u > 1e-3]
    print(
        f"{n}: moved {len(m)} median {np.median(m):.2f} p90 {np.percentile(m, 90):.1f} worst {m.max():.1f}  "
        + ", ".join(f"{d} {a:.0f}" for a, d in v[:8])
    )
    if n == "today -> gap":
        open("ak_top.txt", "w").write("\n".join(d for _, d in v[:30]))
if ref:
    E = []
    for r in R:
        q = ref.get(r["design"])
        if q and "z" in q:
            E.append(
                (r["design"], *[w(q["z"], r[k]["z"]) for k in ("off", "on", "gap")])
            )
        elif q:
            print("no ref", r["design"], q["error"][:90])
    a = np.array([e[1:] for e in E])
    print(
        f"against the drawn gap (x3): {len(E)} designs, median error today {np.median(a[:, 0]):.1f} break {np.median(a[:, 1]):.1f} gap {np.median(a[:, 2]):.1f}; gap closer than today {sum(a[:, 2] < a[:, 0])}, than break {sum(a[:, 2] < a[:, 1])}"
    )
    for e in sorted(E, key=lambda e: -e[1]):
        print(f"   {e[0]:40s} today {e[1]:6.1f} break {e[2]:6.1f} gap {e[3]:6.1f}")
