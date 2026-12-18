"""Read the licensed NEC-5 printouts of decks/ (answered on Haswell by
run_nec5.sh, copied to nec5_outs/) into nec5.json: name -> [Re, Im] of the
drive row."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from common import drive_z

HERE = Path(__file__).resolve().parent


def main() -> None:
    outs = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "nec5_outs"
    res = {}
    for p in sorted(outs.glob("*.out")):
        z = drive_z(p.read_text(errors="replace"))
        res[p.stem] = [z.real, z.imag]
    (HERE / "nec5.json").write_text(json.dumps(res, indent=1))
    print(len(res), "printouts")


if __name__ == "__main__":
    main()
