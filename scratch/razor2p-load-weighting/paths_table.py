"""Before/after table for the loading-path decks: before = the shipped
weights (scout3 'path', the unpatched base tree), after = the built change
(probe_ours on the default route), both against licensed NEC-5; plus the
'mixed' seam and the after-vs-seam-gram agreement as controls."""

import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = json.load(open("scout3_paths.json"))
a = json.load(open("ours_after_decks_paths.json"))
fams = {
    "j2": "2-wire junction (L), fed beside it",
    "j3": "3-wire junction (T), fed beside it",
    "gnd": "grounded end (GN 1, GE 1), fed at seg 2",
    "rod": "buried rod across the interface (soil, rod loaded)",
    "rad": "buried radials (all-below, radials loaded)",
    "crs": "crossing tent (rod + vertical both loaded)",
}
print(
    "| deck | NEC-5 | before (3/8,1/8) | after (1/3,1/6) | mixed control | after vs seam-gram |"
)
print("|---|---|---|---|---|---|")
worst = 0
for fam in fams:
    keys = sorted(
        (k for k in s if k.split("_")[0] == fam),
        key=lambda k: (int(k.split("_")[1]), float(k.split("_")[2])),
    )
    for k in keys:
        n5 = complex(*s[k]["nec5"])
        b = complex(*s[k]["path"])
        g = complex(*s[k]["gram"])
        m = complex(*s[k]["mixed"])
        af = complex(*a[k])

        def gap(z, n5=n5):
            return abs(z - n5) / abs(n5) * 100

        ctl = abs(af - g) / abs(g)
        worst = max(worst, ctl)
        print(
            f"| {k} | {n5.real:.5g}{n5.imag:+.5g}j | {gap(b):.3f} % | {gap(af):.3f} % | {gap(m):.3f} % | {ctl:.1e} |"
        )
print("worst after-vs-seam", worst)
