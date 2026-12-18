"""Loading-increment gap, |dZ_ours - dZ_nec5| / |dZ_nec5| with dZ = Z_loaded
- Z_unloaded at the same mesh, before/after, for every loaded path deck."""

import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = json.load(open("scout3_paths.json"))
a = json.load(open("ours_after_decks_paths.json"))
print("| deck | NEC-5 increment | before | after |")
print("|---|---|---|---|")
for k in sorted(
    s, key=lambda k: (k.split("_")[0], int(k.split("_")[1]), float(k.split("_")[2]))
):
    fam, n, rp = k.split("_")
    if rp == "0":
        continue
    u = f"{fam}_{n}_0"
    dn = complex(*s[k]["nec5"]) - complex(*s[u]["nec5"])
    db = complex(*s[k]["path"]) - complex(*s[u]["path"])
    da = complex(*a[k]) - complex(*a[u])

    def f(d, dn=dn):
        return abs(d - dn) / abs(dn) * 100

    print(f"| {k} | {dn.real:.5g}{dn.imag:+.5g}j | {f(db):.3f} % | {f(da):.3f} % |")
