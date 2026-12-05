"""The study's invented decks (free space unless named), written to OUT.

    python make_decks.py OUT

inv2249        the issue's 5-element stepped-taper Yagi, ~4 in segments (373)
inv2249_m1     the same geometry on a ~1 in mesh
inv422         a 4-element deck of the same kind, ~2.6 in segments (422)
lpda15         a 15-element log-periodic, every element its own length and
               spacing (one uniform edge each)
dipole_m1      a 1 in mesh 20 m dipole (one edge: reuse's best case)

Each with FR steps STEPS (default 201) and the issue's pattern card.
"""

import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

# inv2249's elements: (x, tip half-length) with the three inner sections
# 92-66-36 in and radii 1/8, 5/32, 3/16, 7/32 in (diameters in the deck).
YAGI5 = [(0, 154.0), (52, 148.5), (118, 141.0), (205, 139.25), (301, 136.0)]
YAGI4 = [(0, 150.0), (60, 143.0), (140, 137.5), (238, 133.0)]
RADII = (0.125, 0.15625, 0.1875, 0.21875)


def stepped(elements, seg_in, fr_steps, f0, df, ex_tag):
    """GW cards of stepped-taper elements, sections of about `seg_in` each
    (None: the issue deck's own counts)."""
    lines = []
    tag = 0
    issue_counts = {62.0: 15, 56.5: 14, 49.0: 12, 47.25: 12, 44.0: 11}
    for x, half in elements:
        bounds = [-half, -92.0, -66.0, -36.0, 36.0, 66.0, 92.0, half]
        radii = [RADII[0], RADII[1], RADII[2], RADII[3], RADII[2], RADII[1], RADII[0]]
        for i in range(7):
            y0, y1 = bounds[i], bounds[i + 1]
            length = y1 - y0
            if seg_in is None:
                fixed = {26.0: 7, 30.0: 8, 72.0: 19}
                n = (
                    fixed.get(length)
                    or issue_counts.get(length)
                    or max(1, round(length / 4.0))
                )
            else:
                n = max(1, round(length / seg_in))
            tag += 1
            lines.append(f"GW {tag} {n} {x} {y0} 0 {x} {y1} 0 {radii[i]}")
    return lines, ex_tag


def deck(title, gw, ex, fr, gs=0.0254, extra=()):
    return "\n".join(
        [
            f"CM {title}",
            "CE",
            *gw,
            f"GS 0 0 {gs}",
            "GE 0",
            ex,
            *extra,
            fr,
            "RP 0 1 9 1000 90 0 0 45",
            "EN",
            "",
        ]
    )


steps = int(sys.argv[2]) if len(sys.argv) > 2 else 201
fr = f"FR 0 {steps} 0 0 20.5 {2.0 / max(steps - 1, 1):.6g}"

gw, _ = stepped(YAGI5, None, steps, 20.5, 0.01, 11)
(out / "inv2249.nec").write_text(
    deck("invented 5-el stepped-taper Yagi (sweep timing)", gw, "EX 0 11 10 0 1 0", fr)
)
gw, _ = stepped(YAGI5, 1.0, steps, 20.5, 0.01, 11)
# the driven element's centre section is GW 11 either way; its middle segment
mid = int(gw[10].split()[2]) // 2 + 1
(out / "inv2249_m1.nec").write_text(
    deck("invented 5-el stepped-taper Yagi, 1 in mesh", gw, f"EX 0 11 {mid} 0 1 0", fr)
)
gw, _ = stepped(YAGI4, 2.63, steps, 20.5, 0.01, 11)
mid = int(gw[10].split()[2]) // 2 + 1
(out / "inv422.nec").write_text(
    deck(
        "invented 4-el stepped-taper Yagi (sweep timing)",
        gw,
        f"EX 0 11 {mid} 0 1 0",
        fr,
    )
)

# A log-periodic: tau 0.92, sigma 0.06, longest half-element 3.9 m, 21
# segments an element, the feed on the shortest's centre.
tau, sigma, half = 0.92, 0.06, 3.9
x = 0.0
gw = []
for i in range(15):
    gw.append(f"GW {i + 1} 21 {x:.5f} {-half:.5f} 0 {x:.5f} {half:.5f} 0 0.006")
    x += 4 * sigma * half
    half *= tau
(out / "lpda15.nec").write_text(
    "\n".join(
        [
            "CM invented 15-element log-periodic, free space",
            "CE",
            *gw,
            "GE 0",
            "EX 0 15 11 0 1 0",
            "FR 0 %d 0 0 14.0 %.6g" % (steps, 8.0 / max(steps - 1, 1)),
            "RP 0 1 9 1000 90 0 0 45",
            "EN",
            "",
        ]
    )
)
# A 1 in mesh 20 m dipole, 33 ft a side.
(out / "dipole_m1.nec").write_text(
    "\n".join(
        [
            "CM invented 20 m dipole, 1 in mesh",
            "CE",
            "GW 1 793 0 -396.0 0 0 396.0 0 0.04",
            "GS 0 0 0.0254",
            "GE 0",
            "EX 0 1 397 0 1 0",
            "FR 0 %d 0 0 13.9 %.6g" % (steps, 0.6 / max(steps - 1, 1)),
            "RP 0 1 9 1000 90 0 0 45",
            "EN",
            "",
        ]
    )
)
print(sorted(p.name for p in out.glob("*.nec")))
