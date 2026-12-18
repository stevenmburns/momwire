"""Shared pieces of the momwire#2410 study: deck builders, the in-process
solves on each basis, and the drive-row reader.  Invented decks only."""

from __future__ import annotations

import io
import re
import warnings

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
FREQ_MHZ = 299.7925
LEN = 0.5
RAD = 0.0005


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def two_wire(n: int, load: str) -> str:
    """The 0.5 m dipole with a parasitic neighbour, the load card on wire 1."""
    return (
        "CM study 2410\nCE\n"
        f"GW 1,{n},0.,-.25,0.,0.,.25,0.,.0005\n"
        f"GW 2,{n},.2,-.26,0.,.2,.26,0.,.0005\n"
        f"GE 0\n{load}\nFR 0,1,0,0,299.7925\nGN -1\n"
        f"EX 0,1,{n // 2 + 1},0,1.,0.\nXQ\nEN\n"
    )


def lone(n: int, load: str) -> str:
    """The lone 0.5 m free-space dipole, the load card on every segment."""
    return (
        "CM study 2410\nCE\n"
        f"GW 1,{n},0.,-.25,0.,0.,.25,0.,.0005\n"
        f"GE 0\n{load}\nFR 0,1,0,0,299.7925\n"
        f"EX 0,1,{n // 2 + 1},0,1.,0.\nXQ\nEN\n"
    )


def solve_nec5(deck: str, basis: str) -> complex:
    """The deck through the NEC-5 dialect's shell on ``basis``.  Needed for
    razor2p, which the nec2 dialect refuses (it addresses segment centres)."""
    import pathlib
    import tempfile

    from momwire.dropin.nec5 import _shell

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "m.nec").write_text(deck)
        code = _shell.main(
            [str(p / "m.nec"), str(p / "m.out")], basis=basis, dialect="nec5"
        )
        assert code == 0, basis
        try:
            return drive_z((p / "m.out").read_text())
        except StopIteration:  # the dialect refused the deck: no drive row
            return complex("nan")


def solve(deck: str, basis: str) -> complex:
    """The deck through the nec2 dialect's launcher on ``basis``."""
    from momwire.dropin.nec2c import _portal, engine_scope

    out = io.StringIO()
    with warnings.catch_warnings(), engine_scope():
        warnings.simplefilter("ignore")
        code = _portal.main(
            ["--basis", basis],
            stdin=io.StringIO(deck),
            stdout=out,
            stderr=io.StringIO(),
        )
    assert code == 0, basis
    return drive_z(out.getvalue())
