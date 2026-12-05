"""momwire#2237 risk 7 step 0: the table. Per deck and key bits: classes,
merged, the decline's sample fraction, buried-fill time, and drift against
the switch-off fill of the same deck; per deck the print rounding, its
switch-off Zin against the d17 deck's."""

import json
import sys

import numpy as np

D = sys.argv[1]
R = {}
for r in map(json.loads, open(f"{D}/results.jsonl")):
    if r["tag"] != "DONE":
        R[r["tag"]] = r


def zin(r):
    return np.array([complex(z) for z in r["zin"]])


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.abs(b)))


decks = sorted({t.rsplit("_", 1)[0] for t in R}, key=lambda s: (s.split("_")[0], s))
print(
    "| deck | key | classes | (vs d17 exact) | merged | sample frac | keyed? | fill s | dZin/Zin vs off | max dZ/max Z vs off | dZin/Zin vs d17 off |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for d in decks:
    off = R.get(f"{d}_off")
    if off is None:
        continue
    zo = np.load(f"{D}/{d}_off.npy")
    kind_n, dig, rs = d.split("_")
    ref = R.get(f"{kind_n}_d17_{rs}_40")
    refc = ref["keyed"]["classes"] if ref and ref["keyed"] else None
    pr = ""
    r17 = R.get(f"{kind_n}_d17_{rs}_off")
    if r17 and dig != "d17":
        pr = f"  print rounding (Zin {dig} vs d17, both off): {rel(zin(off), zin(r17)):.2e}"
    v17 = f"{rel(zin(off), zin(r17)):.2e}" if r17 and dig != "d17" else ""
    print(f"| **{d}** | off | | | | | | {off['fill_s']:.2f} | | | {v17} |{pr}")
    for b in ("40", "24", "22", "20", "18", "16"):
        r = R.get(f"{d}_{b}")
        if r is None:
            continue
        k = r["keyed"] or {}
        keyed = r["routes"].get("keyed_main_splits", 0)
        frac = k.get("sample_classes", 0) / max(k.get("sample_rows", 0), 1)
        z = np.load(f"{D}/{d}_{b}.npy")
        dz = float(np.max(np.abs(z - zo)) / np.max(np.abs(zo)))
        cls = k.get("classes", 0) if keyed else ""
        vs = f"{cls / refc:.3f}" if keyed and refc else ""
        print(
            f"| | 2^-{b} | {cls} | {vs} | {k.get('merged', 0) if keyed else ''} | {frac:.3f} | "
            f"{'yes' if keyed else 'declined'} | {r['fill_s']:.2f} | {rel(zin(r), zin(off)):.2e} | {dz:.2e} | "
            f"{rel(zin(r), zin(r17)) if r17 else float('nan'):.2e} |"
        )
