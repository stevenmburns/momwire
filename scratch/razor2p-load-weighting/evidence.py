"""Evidence table: razor2p before (shipped 3/8, 1/8) and after (Gram 1/3,
1/6) against licensed NEC-5 at the same segmentation, R' from copper to 1e6
ohm/m, n = 11, 21, 41, 81 (the study's two-wire deck).  Plus, for
information only, an extrapolated converged limit per R' (Aitken delta^2 on
n = 21, 41, 81, per weighting; the two weightings' limits agree where the
sequence is in its asymptotic range) and which weighting is closer to it."""

import json
import os
import pathlib
import re

os.chdir(os.path.dirname(os.path.abspath(__file__)))
NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def dz(t):
    lines = t.splitlines()
    at = next(i for i, l in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in l)
    for l in lines[at + 1 :]:
        v = NUM.findall(l)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))


n5 = {k: complex(*v) for k, v in json.load(open("nec5_sweep.json")).items()}
b = {k: complex(*v) for k, v in json.load(open("ours_before_decks_sweep.json")).items()}
a = {k: complex(*v) for k, v in json.load(open("ours_after_decks_sweep.json")).items()}
for n in (11, 21, 41, 81):
    k = f"cu_{n}"
    n5[f"sweep_{n}_cu"] = dz(pathlib.Path(f"outs_cu/{k}.out").read_text())
    b[f"sweep_{n}_cu"] = complex(*json.load(open("ours_before_decks_cu.json"))[k])
    a[f"sweep_{n}_cu"] = complex(*json.load(open("ours_after_decks_cu.json"))[k])
RP = [
    "cu",
    "0.01",
    "1",
    "10",
    "100",
    "300",
    "1000",
    "3000",
    "10000",
    "30000",
    "100000",
    "300000",
    "1e+06",
]


def aitken(z1, z2, z3):
    d1, d2 = z2 - z1, z3 - z2
    r = d2 / d1
    return z3 - d2 * d2 / (d2 - d1), r


def gap(z, ref):
    return abs(z - ref) / abs(ref) * 100


print("| R' (ohm/m) | n | licensed NEC-5 | before | gap | after | gap |")
print("|---|---|---|---|---|---|---|")
lim_rows = []
for rp in RP:
    for n in (11, 21, 41, 81):
        k = f"sweep_{n}_{rp}"
        r = n5[k]
        print(
            f"| {'LD 5 copper' if rp == 'cu' else rp} | {n} | {r.real:.5g}{r.imag:+.5g}j | {b[k].real:.5g}{b[k].imag:+.5g}j | {gap(b[k], r):.3f} % | {a[k].real:.5g}{a[k].imag:+.5g}j | {gap(a[k], r):.3f} % |"
        )
    la, ra = aitken(*(a[f"sweep_{n}_{rp}"] for n in (21, 41, 81)))
    lb, rb = aitken(*(b[f"sweep_{n}_{rp}"] for n in (21, 41, 81)))
    lim_rows.append((rp, la, ra, lb, rb))
print()
print(
    "| R' | limit (Aitken, after) | rate | limit (Aitken, before) | rate | |la-lb|/|la| | closer at n=11 | closer at n=41 | closer at n=81 |"
)
print("|---|---|---|---|---|---|---|---|---|")
for rp, la, ra, lb, rb in lim_rows:
    lim = la

    def closer(n, rp=rp, lim=lim):
        k = f"sweep_{n}_{rp}"
        ga, gb = gap(a[k], lim), gap(b[k], lim)
        return f"{'after' if ga < gb else 'before'} ({gb:.2f} / {ga:.2f} %)"

    print(
        f"| {rp} | {la.real:.5g}{la.imag:+.5g}j | {abs(ra):.2f} | {lb.real:.5g}{lb.imag:+.5g}j | {abs(rb):.2f} | {abs(la - lb) / abs(la) * 100:.2f} % | {closer(11)} | {closer(41)} | {closer(81)} |"
    )

print()
print("closer under BOTH limits (before-Aitken and after-Aitken):")
for rp, la, ra, lb, rb in lim_rows:
    out = []
    for n in (11, 21, 41, 81):
        k = f"sweep_{n}_{rp}"
        v = []
        for lim in (la, lb):
            v.append("after" if gap(a[k], lim) < gap(b[k], lim) else "before")
        d = abs(gap(a[k], la) - gap(b[k], la))
        out.append(f"n={n}: {v[0] if v[0] == v[1] else 'split'} (|diff| {d:.2f} pt)")
    print(rp, "; ".join(out))
