"""Shared pieces of the razor2p heavy-LD study.

Invented decks only: the two-wire deck of tests/fixtures/ld_dialect_2416
(wire 1 a 0.5 m dipole, wire 2 a 0.52 m parasite 0.2 m beside it, radius
0.5 mm, 299.7925 MHz, free space), the load card on wire 1, n segments on
each wire.
"""

from __future__ import annotations

import pathlib
import re
import tempfile

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
NS = (11, 21, 41, 81)
# R' in ohm/m, half-decade steps (3 = 10**0.5 rounded) from near copper to 1e6.
RPRIMES = (1e-2, 1.0, 10.0, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6)


def deck(n: int, load: str) -> str:
    return (
        f"CM razor2p heavy LD study n={n}\nCE\n"
        f"GW 1,{n},0.,-.25,0.,0.,.25,0.,.0005\n"
        f"GW 2,{n},.2,-.26,0.,.2,.26,0.,.0005\n"
        f"GE 0,-1\n{load}\nGN -1\nFR 0,1,0,0,299.7925\n"
        f"EX 4,1,{n // 2 + 1},0,1.,0.\nXQ\nEN\n"
    )


def ld3(rp: float) -> str:
    return f"LD 3,1,0,0,{rp!r},0.,0."


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def solve(text: str, basis: str = "razor2p") -> complex:
    """The deck through the NEC-5 dialect's shell on `basis`."""
    from momwire.dropin.nec5 import _shell

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "m.nec").write_text(text)
        code = _shell.main(
            [str(p / "m.nec"), str(p / "m.out")], basis=basis, dialect="nec5"
        )
        assert code == 0, basis
        return drive_z((p / "m.out").read_text())
