"""tabD.py [LOG]: medians of 3 from runs/timingD.log (HCA3 lane D) as markdown tables."""
import re
import statistics as st
import sys
from collections import defaultdict

log = sys.argv[1] if len(sys.argv) > 1 else "runs/timingD.log"
runs = defaultdict(list)     # (tag, deck, T, state) -> [(wall, Z)]
refit = defaultdict(list)    # (tag, fam, soil, T) -> [(wall, evals)]
for line in open(log):
    p = line.split()
    if len(p) < 4 or p[0] in ("START", "TIMINGDONE"):   # a short line: one still being written
        continue
    if p[0].startswith("refit"):
        w = re.search(r'"wall_s": ([0-9.]+)', line)
        ev = re.search(r'"evals": ([0-9]+)', line)
        refit[(p[0], p[1], p[2], p[3])].append((float(w.group(1)) if w else float("nan"), ev.group(1) if ev else "?"))
        continue
    tag, deck, T, state = p[0], p[1], p[2], p[3]
    w = re.search(r"wall=([0-9.]+)", line)
    z = re.search(r"Z=(\S+ \S+|REFUSED\S*)", line)
    runs[(tag, deck, T, state)].append((float(w.group(1)) if w else float("nan"), z.group(1) if z else "?"))

def med(v):
    return st.median(x for x, _ in v) if v else float("nan")

print("## refit (cold atlas build), median wall s\n")
print("| tag | family | soil | T | n | median s | evals |")
print("|---|---|---|---|---|---|---|")
for k in sorted(refit):
    v = refit[k]
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {med(v):.3f} | {v[0][1]} |")

decks = ["rf16", "rf32", "sr32-gn2", "sea16", "rf64"]
cfgs = ["rzship", "rzship-cc", "bs2ship", "bs2ship-cc", "rzatlas-cc", "rzatlas", "bs2atlas-cc", "bs2atlas", "nec5simd"]
for lane, sfx, T in (("T=8 avx2", "avx2", "T=8"), ("T=2 sse2", "sse2", "T=2")):
    print(f"\n## {lane}: median wall s, cold / warm (n), Zin of the first rep\n")
    print("| config | " + " | ".join(decks) + " |")
    print("|---|" + "---|" * len(decks))
    for c in cfgs:
        row = []
        for d in decks:
            cold = runs.get((c + sfx, d, T, "cold"), [])
            warm = runs.get((c + sfx, d, T, "warm"), [])
            if not cold:
                row.append("-")
            elif str(cold[0][1]).startswith("REFUSED"):
                row.append("refused")
            elif warm:
                row.append(f"{med(cold):.2f} / {med(warm):.2f} ({len(cold)})")
            else:
                row.append(f"{med(cold):.2f} ({len(cold)})")
        print(f"| {c} | " + " | ".join(row) + " |")
    print(f"\n### {lane}: Zin (first cold rep)\n")
    print("| config | " + " | ".join(decks) + " |")
    print("|---|" + "---|" * len(decks))
    for c in cfgs:
        row = []
        for d in decks:
            v = runs.get((c + sfx, d, T, "cold"), [])
            row.append(v[0][1].replace(" ", ", ") if v else "-")
        print(f"| {c} | " + " | ".join(row) + " |")
    print(f"\n### {lane}: ratios, atlas / shipped (median walls)\n")
    print("| pair | state | " + " | ".join(decks) + " |")
    print("|---|---|" + "---|" * len(decks))
    for a, s in (("bs2atlas-cc", "bs2ship-cc"), ("bs2atlas", "bs2ship"), ("rzatlas-cc", "rzship-cc"), ("rzatlas", "rzship")):
        for state in ("cold", "warm"):
            row = []
            for d in decks:
                va = runs.get((a + sfx, d, T, state), [])
                vs = runs.get((s + sfx, d, T, state), [])
                if va and vs and not str(vs[0][1]).startswith("REFUSED") and not str(va[0][1]).startswith("REFUSED"):
                    row.append(f"{med(va) / med(vs):.2f}")
                else:
                    row.append("-")
            print(f"| {a} / {s} | {state} | " + " | ".join(row) + " |")
