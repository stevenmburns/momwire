"""Compare the step-6 matrix: flag-off bytes against base, flag-on drift
against the all-exact and the default references."""

import json
import sys
import numpy as np

base, head = sys.argv[1], sys.argv[2]
dense = sys.argv[3] if len(sys.argv) > 3 else None


def load(d):
    out = {}
    for line in open(f"{d}/results.jsonl"):
        if line.startswith("{"):
            r = json.loads(line)
            out[r["tag"]] = r
    return out


B, H = load(base), load(head)
D = load(dense) if dense else {}
decks = sorted({t[: -len("_default")] for t in H if t.endswith("_default")})


def drift(d1, t1, d2, t2, R1, R2):
    a, b = np.load(f"{d1}/{t1}.npy"), np.load(f"{d2}/{t2}.npy")
    z1, z2 = complex(R1[t1]["zin"][0]), complex(R2[t2]["zin"][0])
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b))), abs(z1 - z2) / abs(z2)


print(
    f"{'deck':24s} offbytes  on~nosheet(Z, Zin)        on~default(Z, Zin)        on~dense(Z,Zin)          classes/distinct merged evals  far aca/dense off->on"
)
for d in decks:
    bt, ht = f"{d}_default", f"{d}_default"
    same = B[bt]["Zsha"] == H[ht]["Zsha"] and np.array_equal(
        np.load(f"{base}/{bt}.npy"), np.load(f"{head}/{ht}.npy")
    )
    row = f"{d:24s} {'SAME' if same else 'DIFF':8s}"
    if f"{d}_on_nosheet" in H:
        row += " %.1e %.1e" % drift(head, f"{d}_on_nosheet", base, f"{d}_nosheet", H, B)
    if f"{d}_on" in H:
        row += "   %.1e %.1e" % drift(head, f"{d}_on", base, f"{d}_default", H, B)
    if f"{d}_dense" in D and f"{d}_on" in H:
        row += "   %.1e %.1e" % drift(head, f"{d}_on", dense, f"{d}_dense", H, D)
    else:
        row += "   -               "
    k = H.get(f"{d}_on", {}).get("keyed")
    if k:
        row += f"   {k['classes']}/{k['distinct']} {k['merged']} {k['evaluated']}"
    ro, rn = H[ht]["routes"], H.get(f"{d}_on", {}).get("routes", {})
    row += f"  {ro.get('far_aca_blocks', 0)}/{ro.get('far_dense_blocks', 0)} -> {rn.get('far_aca_blocks', 0)}/{rn.get('far_dense_blocks', 0)}"
    print(row)

print()
print("timing (fill s / peak MB): base default, head default, on, on_nosheet")
for d in decks:
    vals = [
        B.get(f"{d}_default"),
        H.get(f"{d}_default"),
        H.get(f"{d}_on"),
        H.get(f"{d}_on_nosheet"),
    ]
    print(
        f"{d:24s} "
        + "  ".join(
            "-" if v is None else f"{v['fill_s']:7.2f}/{v['peak_rss_mb']}" for v in vals
        )
    )
