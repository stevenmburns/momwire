"""momwire#2237 step 8: the snap's tables from step8.sh's results."""

import json
import sys

import numpy as np

D = sys.argv[1]
R = {
    r["tag"]: r
    for r in map(json.loads, open(f"{D}/results.jsonl"))
    if r["tag"] != "DONE"
}


def zin(t):
    return np.array([complex(z) for z in R[t]["zin"]])


def rel(a, b):
    return float(np.max(np.abs(zin(a) - zin(b)) / np.abs(zin(b))))


def cls(t):
    k = R[t]["keyed"] or {}
    return k.get("classes", 0) if R[t]["routes"].get("keyed_main_splits") else 0


print("## Snapped decks, cross_triple_reuse on\n")
print(
    "| deck | wires snapped | max move m | classes unsnapped -> snapped (d17) | ratio | "
    "fill s unsnapped -> snapped (d17) | ratio | dZin snap vs unsnapped (reuse) | "
    "dZin snap+reuse vs off | dZin vs d17: unsnapped / snapped | print rounding |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for t in R:
    deck, mode = t.rsplit("_", 1)
    if mode != "snapreuse" or "_d17_" in deck or not deck.startswith("radial"):
        continue
    kn, dig, rs, ph = deck.split("_")
    d17 = f"{kn}_d17_{rs}_{ph}"
    sn = R[t]["snap"]
    c17 = cls(f"{d17}_reuse")
    f17 = R[f"{d17}_reuse"]["fill_s"]
    print(
        f"| {deck} | {sn['wires']} | {sn['max_move']:.2g} | {cls(deck + '_reuse')} -> {cls(t)} ({c17}) | "
        f"{cls(t) / c17:.4f} | {R[deck + '_reuse']['fill_s']:.2f} -> {R[t]['fill_s']:.2f} ({f17:.2f}) | "
        f"{R[t]['fill_s'] / f17:.3f} | {rel(t, deck + '_reuse'):.1e} | {rel(t, deck + '_off'):.1e} | "
        f"{rel(deck + '_reuse', d17 + '_reuse'):.3e} / {rel(t, d17 + '_reuse'):.3e} | "
        f"{rel(deck + '_off', d17 + '_off'):.1e} |"
    )

print("\n## The snap's choices (both switches on)\n")
print(
    "| deck | shipped (mean, mirror, exact angles) | measured angles | "
    "sector 0's profile | no mirror |"
)
print("|---|---|---|---|---|")
for t in R:
    deck, mode = t.rsplit("_", 1)
    if mode != "ref":
        continue
    kn, dig, rs, ph = deck.split("_")
    d17 = f"{kn}_d17_{rs}_{ph}_reuse"

    def cell(m, deck=deck, d17=d17):
        x = f"{deck}_{m}"
        if x not in R:
            return "-"
        sn = R[x]["snap"]
        return (
            f"{sn['wires']} wires, {cls(x)} classes, {R[x]['fill_s']:.2f} s, "
            f"dZin vs d17 {rel(x, d17):.2e}"
        )

    print(
        f"| {deck} | {cell('snapreuse')} | {cell('noang')} | {cell('ref')} | "
        f"{cell('nomirror')} |"
    )

print("\n## Every run\n")
print(
    "| run | snap wires / orbits / refused | max move | keyed / declined | classes | fill s | peak RSS MB | Z sha |"
)
print("|---|---|---|---|---|---|---|---|")
for t, r in R.items():
    sn = r["snap"] or {}
    ro = r["routes"]
    print(
        f"| {t} | {sn.get('wires', 0)} / {sn.get('orbits', 0)} / {sn.get('refused', 0)} | "
        f"{sn.get('max_move', 0):.2g} | {ro.get('keyed_main_splits', 0)} / {ro.get('keyed_declined', 0)} | "
        f"{cls(t)} | {r['fill_s']:.2f} | {r['peak_rss_mb']} | {r['Zsha'][0][:10]} |"
    )
