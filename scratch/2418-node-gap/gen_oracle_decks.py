"""Invented NEC-5 decks for momwire#2418: the 0.5 m dipole split at the feed knot.

Written to the current directory; run each through licensed NEC-5 as a black
box (one deck per fresh directory, OMP_NUM_THREADS=1) and read the ANTENNA
INPUT line. oracle_nec5.tsv holds what it printed on 2026-12-18.
"""

import math

F = 299.7925


def deck(n, a, z, gn, f, note):
    return (
        f"CM momwire#2418 invented 0.5 m dipole {note}, split at the feed knot, "
        f"{n} seg per half\nCE\n"
        f"GW 1,{n},0.,-.25,{z},0.,0.,{z},{a}\n"
        f"GW 2,{n},0.,0.,{z},0.,.25,{z},{a}\nGE 0\n{gn}\n"
        f"FR 0,1,0,0,{f}\nEX 0,1,{n},2,1.,0.\nXQ\nEN\n"
    )


def sets():
    soil = "GN 2,0,0,0,13.,.005"
    for n in (5, 10, 20, 40, 80, 160, 320, 640, 1280):
        yield f"bur_a0.5_n{n}", deck(n, 0.0005, -1.0, soil, F, "1 m deep in 13 / 0.005")
        yield (
            f"hom_a0.5_n{n}",
            deck(n, 0.0005, 0.0, "GN -1", F * math.sqrt(13.0), "at sqrt(13) x 300 MHz"),
        )
        if n <= 640:
            yield (
                f"burl_a0.5_n{n}",
                deck(
                    n, 0.0005, -1.0, "GN 2,0,0,0,13.,0.", F, "1 m deep in lossless 13"
                ),
            )
            yield f"fs_a0.5_n{n}", deck(n, 0.0005, 0.0, "GN -1", F, "in free space")
    for a in (0.00025, 0.001, 0.002):
        for n in (40, 160):
            yield (
                f"bur_a{a * 1e3:g}_n{n}",
                deck(n, a, -1.0, soil, F, "1 m deep in 13 / 0.005"),
            )


if __name__ == "__main__":
    for name, text in sets():
        with open(f"{name}.nec", "w") as fh:
            fh.write(text)
