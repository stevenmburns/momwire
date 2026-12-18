"""razor2p's drive impedance on every deck in a dir, through the NEC-5
dialect's shell (the in-process route), into <label>.json.
Usage: probe_ours.py <decks dir> <out json>"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import tempfile

NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def solve(text: str, basis: str = "razor2p") -> complex:
    from momwire.dropin.nec5 import _shell

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)
        (p / "m.nec").write_text(text)
        code = _shell.main(
            [str(p / "m.nec"), str(p / "m.out")], basis=basis, dialect="nec5"
        )
        assert code == 0, (basis, code)
        return drive_z((p / "m.out").read_text())


def main() -> None:
    decks, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    res = {}
    for p in sorted(decks.glob("*.nec")):
        z = solve(p.read_text())
        res[p.stem] = [z.real, z.imag]
        print(p.stem, z, flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
