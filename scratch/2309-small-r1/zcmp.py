"""momwire#2309: corpus Z and printout movement, zdump before vs after.

usage: python zcmp.py z-before.json z-after.json
"""

import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path.home() / "sh-22" / "tests"))
from golden_compare import moved_cells  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "golden_printouts", Path.home() / "sh-22" / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


def masked(r):
    t = r["printout"]
    return G.mask_clocks(t) if r["dialect"] == "nec4" else t


def main():
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))
    assert [(r["deck"], r["dialect"], r["basis"]) for r in a] == [
        (r["deck"], r["dialect"], r["basis"]) for r in b
    ]
    print("| deck | slot | basis | max abs(dZ)/abs(Z) | printout |")
    print("|---|---|---|---|---|")
    n_moved = 0
    for ra, rb in zip(a, b):
        rel = 0.0
        for za, zb in zip(ra["z"], rb["z"]):
            za, zb = complex(*za), complex(*zb)
            rel = max(rel, abs(zb - za) / abs(za))
        pa, pb = masked(ra), masked(rb)
        same = pa == pb
        if rel == 0.0 and same:
            continue
        cells = (
            "identical" if same else "; ".join(str(c) for c in moved_cells(pa, pb)[:6])
        )
        n_moved += not same
        zs = f"{rel:.1e}" if ra["z"] else "(NEC-4 slot: printout only)"
        print(f"| {ra['deck']} | {ra['dialect']} | {ra['basis']} | {zs} | {cells} |")
    print(f"\n{len(a)} cases; {n_moved} printouts moved")


if __name__ == "__main__":
    main()
