"""momwire#2366: tabulate the sweeps (sweep*/<deck>.jsonl) as markdown.

    python analyze.py OUT.md SWEEPDIR [SWEEPDIR ...]

Per deck: the reference is the highest flat order recorded (`refN`, no
ladder; the rows for N = 256 and 384 give its own uncertainty). Per setting:
err = max |Z - Z_ref| over the port matrix (ohm), the same over max|Z_ref|,
and the move from today's setting, max |Z - Z_today| / max |Z_today|.
"""

import json
import sys
from pathlib import Path

import numpy as np

out, *dirs = sys.argv[1:]
rows = {}
for d in dirs:
    for f in sorted(Path(d).glob("*.jsonl")):
        for ln in open(f):
            r = json.loads(ln)
            z = np.array([[complex(*v) for v in m] for m in r["Z"]])
            rows.setdefault(r["deck"], {})[r["label"]] = (z, r)

ORDER = [
    "today",
    "b64",
    "b32",
    "b16",
    "b8",
    "n02",
    "m16",
    "m8",
    "m16from1",
    "f8",
    "m16f8",
    "r4at3",
    "r4at2",
    "b64m16",
]
extra = sorted(
    {lab for d in rows.values() for lab in d}
    - set(ORDER)
    - {"ref128", "ref256", "ref384", "ref512"}
)
ORDER += extra
lines = ["# momwire#2366 sweep", ""]
legend = {}
for d in rows.values():
    for lab, (_z, r) in d.items():
        legend.setdefault(lab, (r["base"], r["ladder"]))
lines.append("| label | base | ladder (as resolved) |")
lines.append("|---|---|---|")
for lab in ORDER + ["ref128", "ref256", "ref384", "ref512"]:
    if lab in legend:
        b, lad = legend[lab]
        lines.append(
            f"| {lab} | {b} | {', '.join(f'({r:g}, {n})' for r, n in lad) or '-'} |"
        )
lines.append("")
summary = []
for deck in sorted(rows):
    d = rows[deck]
    refs = [k for k in ("ref512", "ref384", "ref256") if k in d]
    if not refs or "today" not in d:
        continue
    zr = d[refs[0]][0]
    zmax = float(np.abs(zr).max())
    zt = d["today"][0]
    e_today = float(np.abs(zt - zr).max())
    lines.append(f"## {deck}")
    lines.append("")
    lines.append(
        f"reference {refs[0]}: Z_in {zr.ravel()[0]:.9f}; max|Z| {zmax:.4g}; ports {zr.shape}"
    )
    for other in refs[1:] + (["ref128"] if "ref128" in d else []):
        dz = float(np.abs(d[other][0] - zr).max())
        lines.append(f"; {other} vs it {dz:.2e} ohm")
    lines.append("")
    lines.append(
        "| setting | Z_in | err (ohm) | err / max\\|Z\\| | err / today's | move / max\\|Z\\| | wall (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for lab in ORDER:
        if lab not in d:
            continue
        z, r = d[lab]
        e = float(np.abs(z - zr).max())
        mv = float(np.abs(z - zt).max()) / zmax
        ratio = e / e_today if e_today > 0 else float("nan")
        lines.append(
            f"| {lab} | {z.ravel()[0]:.7f} | {e:.2e} | {e / zmax:.1e} | {ratio:.2f} | {mv:.1e} | {r['wall']:.1f} |"
        )
        summary.append((deck, lab, e, e_today, mv, zmax))
    lines.append("")
# per setting: worst ratio and worst move over the decks
lines.append("## per setting, over the decks")
lines.append("")
lines.append(
    "| setting | decks | worst err / today's (deck) | worst err growth / max\\|Z\\| (deck) | worst move / max\\|Z\\| (deck) |"
)
lines.append("|---|---|---|---|---|")
for lab in ORDER:
    s = [x for x in summary if x[1] == lab]
    if not s:
        continue
    wr = max(s, key=lambda x: x[2] / x[3] if x[3] > 0 else 0)
    wm = max(s, key=lambda x: x[4])
    wg = max(s, key=lambda x: (x[2] - x[3]) / x[5])
    lines.append(
        f"| {lab} | {len(s)} | {wr[2] / wr[3]:.3g} ({wr[0]}) "
        f"| {(wg[2] - wg[3]) / wg[5]:.1e} ({wg[0]}) | {wm[4]:.1e} ({wm[0]}) |"
    )
Path(out).write_text("\n".join(lines) + "\n")
print("\n".join(lines[-len(ORDER) - 3 :]))
