"""momwire#2367: sweep tables. Every row's port matrix against the deck's
graded reference (ref384@buried, else ref256@buried), and the old one
(ref384@off), with #2366's columns: the error, its growth over today's
(today@off) as a fraction of max|Z|, and the move from today.

    python analyze.py DIR [DIR ...] > tables.md
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(dirs):
    rows = defaultdict(dict)
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                Z = np.array([[complex(*v) for v in z] for z in r["Z"]])
                rows[r["deck"]][r["label"]] = (Z, r["wall"])
    return rows


def ref_of(d, mode):
    for lab in (f"ref384@{mode}", f"ref256@{mode}"):
        if lab in d:
            return lab
    return None


def main():
    rows = load(sys.argv[1:])
    summary = defaultdict(list)
    for deck in sorted(rows):
        d = rows[deck]
        rb, ro = ref_of(d, "buried"), ref_of(d, "off")
        if rb is None or "today@off" not in d:
            continue
        R = d[rb][0]
        mx = float(np.max(np.abs(R)))
        today = float(np.max(np.abs(d["today@off"][0] - R)))
        print(f"## {deck}\n")
        print(f"reference {rb}: Z {R.ravel()[0]:.9f}; max|Z| {mx:.4g}")
        if ro:
            print(f"; {ro} vs it {np.max(np.abs(d[ro][0] - R)):.2e} ohm")
        print()
        print(
            "| setting | Z_in | err vs graded ref (ohm) | err vs old ref | growth / max\\|Z\\| | move from today / max\\|Z\\| | wall (s) |"
        )
        print("|---|---|---|---|---|---|---|")
        for lab, (Z, wall) in d.items():
            if lab.startswith("ref"):
                continue
            e = float(np.max(np.abs(Z - R)))
            eo = float(np.max(np.abs(Z - d[ro][0]))) if ro else float("nan")
            g = (e - today) / mx
            mv = float(np.max(np.abs(Z - d["today@off"][0]))) / mx
            print(
                f"| {lab} | {Z.ravel()[0]:.7f} | {e:.2e} | {eo:.2e} | {g:.1e} | {mv:.1e} | {wall:.1f} |"
            )
            summary[lab].append((g, e / max(today, 1e-300), deck, e, today))
        print()
    print("## per setting, over the decks\n")
    print(
        "| setting | decks | worst growth / max\\|Z\\| (deck) | worst err / today's (deck) |"
    )
    print("|---|---|---|---|")
    for lab, v in summary.items():
        g = max(v, key=lambda x: x[0])
        r = max(v, key=lambda x: x[1])
        print(
            f"| {lab} | {len(v)} | {g[0]:.1e} ({g[2]}) | {r[1]:.3g} ({r[2]}: {r[3]:.1e} vs {r[4]:.1e}) |"
        )


if __name__ == "__main__":
    main()
