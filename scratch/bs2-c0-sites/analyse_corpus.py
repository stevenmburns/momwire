"""Q5 tables: every moved stable-corpus deck, its limit, and whether
`feed_break` on moves the deck's own mesh toward it.

The quantity is R at each input row, except on a deck whose fed wire is
buried, where gap-fed R has no limit (momwire#2418) and G = Re(1/Z) is
compared instead. The limit is the median of the three-rung Richardson
estimates that exist among: bs2 on, bs2 off and sinusoidal over the 3x
ladder (rungs 1, 3, 9 or 3, 9, 27), momwire's NEC-5 seam (bs2, the split
spelling) over the NEC-5 twin's 4/8/16x; its uncertainty is their spread.
Licensed NEC-4.2 (3x ladder) and NEC-5 (twins) are witnesses.

    python analyse_corpus.py OUTDIR ORACLE42DIR ORACLE5DIR N5DECKDIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import input_z, render_z, richardson

ROOT_FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures"

BURIED = ("0239_dipole-buried-gn3",)
# A rung is used for the limit only while its shortest segment is at least
# this many radii, so the segment `feed_break` halves stays >= 3 radii (the
# extended kernel's validity floor, and the exact kernel's "auto" bar).
MIN_H_OVER_A = 6.0


def min_h_over_a(text):
    """The shortest segment of the deck's GW cards, in its own radii."""
    import math
    import re

    best = math.inf
    for ln in text.splitlines():
        if ln.startswith("GW"):
            t = [float(x) for x in re.split(r"[,\s]+", ln[2:].strip())[:9]]
            n, p, q, a = int(t[1]), t[2:5], t[5:8], t[8]
            length = math.dist(p, q)
            if n > 1 and a > 0:
                best = min(best, length / n / a)
    return best


def rows_of(path):
    p = Path(path)
    if not p.exists():
        return None
    return [z for _t, _s, z in input_z(p.read_text(errors="replace"))]


def main(argv):
    outdir, or42, or5, n5dir = (Path(a) for a in argv[1:5])
    census = json.loads((outdir / "census.json").read_text())
    lad = json.loads((outdir / "ladder.json").read_text())
    summary = []
    for key in sorted(lad):
        stem = Path(key.split(":", 1)[1]).stem
        buried = stem in BURIED
        part = (lambda z: (1.0 / z).real * 1e3) if buried else (lambda z: z.real)
        unit = "mS (G)" if buried else "ohm (R)"
        rungs = sorted(int(k) for k in lad[key])
        deck_text = (ROOT_FIX / key.split(":", 1)[1]).read_text(errors="replace")
        ha = min_h_over_a(deck_text)
        usable = [k for k in rungs if ha / k >= MIN_H_OVER_A]
        n_rows = len(census[key]["off"])
        w42 = {k: rows_of(or42 / f"n42_{stem}_x{k}.out") for k in rungs}
        w5 = {k: rows_of(or5 / f"n5_{stem}_x{k}.out") for k in (2, 4, 8, 16)}
        seam = {}
        for k in (4, 8, 16):
            p = n5dir / f"n5_{stem}_x{k}.nec"
            if p.exists():
                z, _ = render_z(p.read_text(), "bs2", "nec5")
                seam[k] = z
        print(f"\n### {stem} ({unit})\n")
        for r in range(n_rows):
            series = {}
            for lab in ("off", "on", "sin"):
                vals = {}
                for k in rungs:
                    zs = lad[key][str(k)].get(lab) or []
                    if len(zs) > r:
                        vals[k] = complex(*zs[r])
                series[lab] = vals
            series["NEC-4.2"] = {
                k: v[r] for k, v in w42.items() if v is not None and len(v) > r
            }
            series["NEC-5 twin"] = {
                k: v[r] for k, v in w5.items() if v is not None and len(v) > r
            }
            if r == 0:
                series["bs2 seam twin"] = {
                    k: z for k, z in seam.items() if z is not None
                }
            ests = {}
            for lab, ratio in (
                ("on", 3.0),
                ("off", 3.0),
                ("sin", 3.0),
                ("bs2 seam twin", 2.0),
            ):
                ks = sorted(series.get(lab, {}))
                if ratio == 3.0:
                    ks = [k for k in ks if k in usable]
                else:
                    ks = [k for k in ks if ha / k >= MIN_H_OVER_A]
                if len(ks) >= 3:
                    e = richardson([part(series[lab][k]) for k in ks[-3:]], ratio)
                    if e is not None:
                        ests[lab] = e
            if ests:
                vals = [v[0] for v in ests.values()]
                lim = float(np.median(vals))
                unc = max(abs(v - lim) for v in vals)
            else:
                lim, unc = float("nan"), float("nan")
            print(
                f"row {r} (min h/a {ha:.3g}, limit from rungs {usable}): "
                f"limit {lim:.5g} ± {unc:.2g}; "
                + ", ".join(f"{k} {v[0]:.5g} (p={v[1]:.2f})" for k, v in ests.items())
            )
            print()
            labels = ("off", "on", "sin", "NEC-4.2")
            print("| rung | " + " | ".join(labels) + " |")
            print("|---" * (len(labels) + 1) + "|")
            for k in rungs:
                cells = []
                for lab in labels:
                    z = series[lab].get(k)
                    cells.append(
                        f"{z.real:.4f}{z.imag:+.4f}j" if z is not None else "—"
                    )
                print(f"| x{k} | " + " | ".join(cells) + " |")
            if series["NEC-5 twin"]:
                print(
                    "\nNEC-5 twin (x2/x4/x8/x16): "
                    + ", ".join(
                        f"{v.real:.4f}{v.imag:+.4f}j"
                        for _k, v in sorted(series["NEC-5 twin"].items())
                    )
                )
            if r == 0 and series.get("bs2 seam twin"):
                print(
                    "momwire NEC-5 seam bs2 twin (x4/x8/x16): "
                    + ", ".join(
                        f"{v.real:.4f}{v.imag:+.4f}j"
                        for _k, v in sorted(series["bs2 seam twin"].items())
                    )
                )
            z_off, z_on = series["off"].get(1), series["on"].get(1)
            if z_off is not None and z_on is not None and lim == lim:
                e_off = part(z_off) - lim
                e_on = part(z_on) - lim
                if len(ests) < 2 or unc > 0.3 * abs(e_on - e_off):
                    verdict = "no limit"
                else:
                    verdict = "toward" if abs(e_on) < abs(e_off) else "AWAY"
                w = series["NEC-4.2"].get(1)
                e42 = (part(w) - lim) if w is not None else float("nan")
                y_off, y_on = 1.0 / z_off, 1.0 / z_on
                dg = (y_on - y_off).real / y_off.real
                db = (y_on - y_off).imag * 1e3
                summary.append(
                    (stem, r, unit, lim, unc, e_off, e_on, e42, verdict, dg, db)
                )
    print("\n### summary (deck's own mesh, x1)\n")
    print(
        "| deck | row | qty | limit ± | off err | on err | NEC-4.2 err "
        "| on moves | on-off: dG/G | dB (mS) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for stem, r, unit, lim, unc, e_off, e_on, e42, verdict, dg, db in summary:
        print(
            f"| {stem} | {r} | {unit.split()[-1].strip('()')} | {lim:.5g} ± {unc:.2g} | "
            f"{e_off / lim:+.1e} | {e_on / lim:+.1e} | {e42 / lim:+.1e} | {verdict} "
            f"| {dg:+.1e} | {db:+.4f} |"
        )


if __name__ == "__main__":
    main(sys.argv)
