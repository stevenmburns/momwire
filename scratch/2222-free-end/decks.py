"""Invented decks for momwire#2222: a buried wire whose free end rises to z_end."""

import sys

DECKS = {
    # the issue's deck
    "A": dict(
        gn="GN 2 0 0 0 13.0 0.005",
        fr=7.1,
        cards=lambda z: [
            "GW 1 21 -5. 0. -0.3 5. 0. -0.3 0.001",
            f"GW 2 3 5. 0. -0.3 5. 0. {z!r} 0.001",
        ],
        ex="EX 0 1 11 0 1. 0.",
    ),
    # poor soil, 14.2 MHz, deeper L
    "B": dict(
        gn="GN 2 0 0 0 5.0 0.001",
        fr=14.2,
        cards=lambda z: [
            "GW 1 15 -3. 0. -0.5 3. 0. -0.5 0.0015",
            f"GW 2 5 3. 0. -0.5 3. 0. {z!r} 0.0015",
        ],
        ex="EX 0 1 8 0 1. 0.",
    ),
    # rich soil, 3.6 MHz, two risers (two free ends in the plane)
    "C": dict(
        gn="GN 2 0 0 0 30.0 0.03",
        fr=3.6,
        cards=lambda z: [
            "GW 1 31 -8. 0. -0.2 8. 0. -0.2 0.001",
            f"GW 2 2 8. 0. -0.2 8. 0. {z!r} 0.001",
            f"GW 3 2 -8. 0. -0.2 -8. 0. {z!r} 0.001",
        ],
        ex="EX 0 1 16 0 1. 0.",
    ),
    # rich soil at 3.6 MHz with ONE riser: deck C's two far-apart free ends
    # trip razor2p's grazing floor at every depth tried, so this is C for razor
    "D": dict(
        gn="GN 2 0 0 0 30.0 0.03",
        fr=3.6,
        cards=lambda z: [
            "GW 1 31 -8. 0. -0.2 8. 0. -0.2 0.001",
            f"GW 2 2 8. 0. -0.2 8. 0. {z!r} 0.001",
        ],
        ex="EX 0 1 16 0 1. 0.",
    ),
}


def deck(name, z):
    d = DECKS[name]
    lines = [
        f"CE momwire#2222 deck {name} z_end={z!r}",
        *d["cards"](z),
        "GE -1",
        d["gn"],
        f"FR 0 1 0 0 {d['fr']} 0.",
        d["ex"],
        "XQ 0",
        "EN",
    ]
    return "\n".join(lines) + "\n"


ZS = [-1e-3, -1e-4, 0.0, 1e-4, 1e-3]

if __name__ == "__main__":
    import pathlib

    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for n in DECKS:
        for z in ZS:
            tag = {
                -1e-3: "m1mm",
                -1e-4: "m01mm",
                0.0: "zero",
                1e-4: "p01mm",
                1e-3: "p1mm",
            }[z]
            (out / f"{n}_{tag}.nec").write_text(deck(n, z))
