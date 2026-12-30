"""Invented decks: one vertical wire over Sommerfeld ground (NEC-5 dialect GN 0)
and in free space, NE and NH along x=0, y=6 m, z = 0.05 .. 12.05 m."""

N, A, SEP = 136, 5e-4, 6.0
CASES = ((7.0, 9.65), (4.0, 9.65), (4.0, 6.65))
GROUNDS = {
    "somm": "GE 1 0\nGN 0 0 0 0 1.300000E+01 5.000000E-03 1.000000E+00 0.000000E+00 NOFILE",
    "free": "GE 0 0",
}
s = round(3.5 / 8 * N + 0.5)  # feed segment 60
for tag, gnd in GROUNDS.items():
    for zb, top in CASES:
        open(
            f"w1_{tag}_zb{zb:g}_t{top:g}.nec", "w"
        ).write(f"""CM invented single vertical wire, field along x=0 y=6
CE
GW 1 {N} 0 0 {zb:.6E} 0 0 {top:.6E} {A:.6E}
{gnd}
EX 0 1 {s} 2 1.000000E+00 0.000000E+00
FR 0 1 0 0 2.857000E+01 0.000000E+00
NE 0 1 1 241 0 {SEP:.6E} 5.000000E-02 0 0 5.000000E-02
NH 0 1 1 241 0 {SEP:.6E} 5.000000E-02 0 0 5.000000E-02
EN
""")
