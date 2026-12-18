"""Invented NEC-5 decks for the momwire#2418 fix: the 7.15 MHz buried dipole.

A 10 m dipole along y, 1 m deep in eps_r 13 / sigma 0.005, a = 1 mm, split at
the feed knot into two wires of n segments, driven at the knot. Written to the
current directory; run each through licensed NEC-5 as a black box (one deck
per fresh directory, OMP_NUM_THREADS=1) and read the ANTENNA INPUT line.
oracle_nec5_715.tsv holds what it printed on 2026-12-18.
"""

NS = (5, 10, 20, 40, 80, 160, 320)


def deck(n):
    return (
        "CM momwire#2418 invented 10 m dipole 1 m deep in 13 / 0.005 at 7.15 MHz, "
        f"split at the feed knot, {n} seg per half\nCE\n"
        f"GW 1,{n},0.,-5.,-1.,0.,0.,-1.,.001\n"
        f"GW 2,{n},0.,0.,-1.,0.,5.,-1.,.001\nGE 0\n"
        "GN 2,0,0,0,13.,.005\n"
        f"FR 0,1,0,0,7.15\nEX 0,1,{n},2,1.,0.\nXQ\nEN\n"
    )


if __name__ == "__main__":
    for n in NS:
        with open(f"b715_a1_n{n}.nec", "w") as fh:
            fh.write(deck(n))
