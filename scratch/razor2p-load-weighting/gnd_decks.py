"""Invented decks for the grounded-end probe: a 0.25 m vertical (radius
0.5 mm, 299.7925 MHz) on perfect ground, GN 1 / GE 1.  Writes decks_gnd/.

  gC_n_R    the whole vertical loaded (LD 3, R ohm/m), fed mid-wire
  gU_n_0    the vertical unloaded, fed at segment 2
  gS_n_0    split at knot 1 into a one-segment base wire (tag 1) and the
            rest (tag 2), unloaded, fed at tag 2's first segment
  gA_n_R    split, tag 2 loaded (base segment unloaded)
  gB_n_R    split, tag 1 loaded (the base segment only)
  gW_n_R    split, both loaded (= the whole vertical)
  gM2_n_R   the mirror dipole of the vertical fed at segment 2: 2n segments,
            -0.25..0.25 m in free space, whole wire loaded when R > 0, two
            sources at segments n+2 and n-2 (gM2_n_0 reads gU_n_0 exactly
            on licensed NEC-5, which fixes the placement)
"""

from __future__ import annotations

import pathlib

OUT = pathlib.Path(__file__).resolve().parent / "decks_gnd"


def card(gw, ld, gn, ex, ge):
    return (
        "CM razor2p load weighting: grounded-end probe\nCE\n"
        + "\n".join(gw + [ge] + ld + [gn, "FR 0,1,0,0,299.7925"] + ex + ["XQ", "EN"])
        + "\n"
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for n in (11, 21):
        g = [f"GW 1,{n},0.,0.,0.,0.,0.,.25,.0005"]
        h = 0.25 / n
        s = [
            f"GW 1,1,0.,0.,0.,0.,0.,{h!r},.0005",
            f"GW 2,{n - 1},0.,0.,{h!r},0.,0.,.25,.0005",
        ]
        d = [f"GW 1,{2 * n},0.,0.,-.25,0.,0.,.25,.0005"]
        for rp in (1e4, 1e5):
            ld = f"LD 3,1,0,0,{rp!r},0.,0."
            ex_mid = [f"EX 4,1,{n // 2 + 1},0,1.,0."]
            (OUT / f"gC_{n}_{rp:g}.nec").write_text(
                card(g, [ld], "GN 1", ex_mid, "GE 1")
            )
            ex2 = ["EX 4,2,1,0,1.,0."]
            ld2 = f"LD 3,2,0,0,{rp!r},0.,0."
            (OUT / f"gA_{n}_{rp:g}.nec").write_text(card(s, [ld2], "GN 1", ex2, "GE 1"))
            (OUT / f"gB_{n}_{rp:g}.nec").write_text(card(s, [ld], "GN 1", ex2, "GE 1"))
            (OUT / f"gW_{n}_{rp:g}.nec").write_text(
                card(s, [ld, ld2], "GN 1", ex2, "GE 1")
            )
        (OUT / f"gU_{n}_0.nec").write_text(
            card(g, [], "GN 1", ["EX 4,1,2,0,1.,0."], "GE 1")
        )
        (OUT / f"gS_{n}_0.nec").write_text(
            card(s, [], "GN 1", ["EX 4,2,1,0,1.,0."], "GE 1")
        )
        for rp in (0, 1e5):
            ld = [f"LD 3,1,0,0,{rp!r},0.,0."] if rp else []
            ex = [f"EX 4,1,{n + 2},0,1.,0.", f"EX 4,1,{n - 2},0,1.,0."]
            (OUT / f"gM2_{n}_{rp:g}.nec").write_text(
                card(d, ld, "GN -1", ex, "GE 0,-1")
            )


if __name__ == "__main__":
    main()
