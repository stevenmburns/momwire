"""Invented decks for the licensed witnesses (and momwire's own launcher
entry): the Q1 loaded dipole and the Q2 networked dipole, in the NEC-5
dialect (nodes, even counts) and the NEC-4.2 dialect (segment centres, odd
counts).

    python decks.py OUTDIR      # writes OUTDIR/<name>.nec
"""

from __future__ import annotations

import sys
from pathlib import Path

EVEN = (12, 24, 48, 96, 192, 384, 768)
ODD = (9, 27, 81, 243, 729)
# LD type, then the three R, L, C fields (NEC: a zero element is absent).
LOAD_CARDS = {
    "R50": (0, "50.", "0.", "0."),
    "L2u": (0, "0.", "2.E-6", "0."),
    "trap": (1, "0.", "1.E-6", "5.7438E-11"),
}
# Q2: one 300 ohm line, 3 m, between the points a sixth of the way in from
# each end; and one NT across the same pair.
TL_CARD = "300.,3.,0.,0.,0.,0."
NT_CARD = "0.,-0.004,0.,0.002,0.,-0.004"


def _head(m):
    return [
        "CM invented: 10 m dipole, 10 m up, 14 MHz, a = 0.5 mm",
        "CE",
        f"GW 1,{m},0.,-5.,10.,0.,5.,10.,.0005",
        "GE 0,-1",
    ]


def _tail(dialect, src):
    lines = ["FR 0,1,0,0,14.", "GN -1", src]
    if dialect == "nec5":
        lines.append("PQ 0")
    lines.append("XQ 0" if dialect == "nec42" else "XQ 0")
    lines.append("EN")
    return lines


def nec5_load(m, kind):
    t, r, l, c = LOAD_CARDS[kind]  # noqa: E741 - inductance
    lines = _head(m)
    lines.append(f"LD {t},1,{m // 6},0,{r},{l},{c}")
    return "\n".join(lines + _tail("nec5", f"EX 4,1,{m // 2},0,1.,0.")) + "\n"


def nec42_load(m, kind):
    t, r, l, c = LOAD_CARDS[kind]  # noqa: E741 - inductance
    seg = (m // 3 + 1) // 2
    lines = _head(m)
    lines.append(f"LD {t},1,{seg},{seg},{r},{l},{c}")
    return "\n".join(lines + _tail("nec42", f"EX 0,1,{(m + 1) // 2},0,1.,0.")) + "\n"


def nec5_net(m, card):
    a, b = m // 6, m - m // 6
    lines = _head(m)
    body = TL_CARD if card == "TL" else NT_CARD
    lines.append(f"{card} 1,{a},1,{b},{body}")
    return "\n".join(lines + _tail("nec5", f"EX 4,1,{m // 2},0,1.,0.")) + "\n"


def nec42_net(m, card):
    a = (m // 3 + 1) // 2
    b = m + 1 - a
    lines = _head(m)
    body = TL_CARD if card == "TL" else NT_CARD
    lines.append(f"{card} 1,{a},1,{b},{body}")
    return "\n".join(lines + _tail("nec42", f"EX 0,1,{(m + 1) // 2},0,1.,0.")) + "\n"


def _bend_pts(kind):
    import math

    drop = math.radians(90.0 if kind == "bent" else 45.0)
    dy, dz = 2.5 * math.cos(drop), 2.5 * math.sin(drop)
    return (
        (0.0, -2.5 - dy, 10.0 - dz),
        (0.0, -2.5, 10.0),
        (0.0, 2.5, 10.0),
        (
            0.0,
            2.5 + dy,
            10.0 - dz,
        ),
    )


def _gw(tag, n, p, q):
    xyz = ",".join(f"{v:.10g}" for v in (*p, *q))
    return f"GW {tag},{n},{xyz},.0005"


def bend_deck(kind, n, dialect):
    """Q4: the bent dipole or the vee, three GW cards; NEC-5 fed at the
    centre run's middle node, NEC-4.2 at its middle segment (2n+1 there)."""
    b0, k0, k1, b1 = _bend_pts(kind)
    mid = 2 * n if dialect == "nec5" else 2 * n + 1
    lines = [
        "CM invented: bent dipole, 14 MHz, a = 0.5 mm",
        "CE",
        _gw(1, n, b0, k0),
        _gw(2, mid, k0, k1),
        _gw(3, n, k1, b1),
        "GE 0,-1",
    ]
    src = f"EX 4,2,{n},0,1.,0." if dialect == "nec5" else f"EX 0,2,{n + 1},0,1.,0."
    return "\n".join(lines + _tail(dialect, src)) + "\n"


def all_decks():
    out = {}
    for kind in LOAD_CARDS:
        for m in EVEN:
            out[f"n5_{kind}_{m}"] = nec5_load(m, kind)
        for m in ODD:
            out[f"n42_{kind}_{m}"] = nec42_load(m, kind)
    for card in ("TL", "NT"):
        for m in EVEN:
            out[f"n5_{card}_{m}"] = nec5_net(m, card)
        for m in ODD:
            out[f"n42_{card}_{m}"] = nec42_net(m, card)
    for kind in ("bent", "vee"):
        for n in (3, 6, 12, 24, 48, 96, 192):
            out[f"n5_{kind}_{n}"] = bend_deck(kind, n, "nec5")
            out[f"n42_{kind}_{n}"] = bend_deck(kind, n, "nec42")
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    for name, text in all_decks().items():
        (d / f"{name}.nec").write_text(text)
