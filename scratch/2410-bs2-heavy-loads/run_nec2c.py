"""Run every deck in ./decks through nec2c (Haswell, /usr/bin/nec2c) and write
nec2c_answers.json: {deck stem: [re, im]}.  Black box, numbers only."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from common_2410 import drive_z

HERE = Path(__file__).resolve().parent


def main() -> None:
    res = {}
    for deck in sorted((HERE / "decks").glob("*.nec")):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "m.nec"
            m.write_text(
                "\n".join(ln for ln in deck.read_text().splitlines() if ln.strip())
                + "\n"
            )
            subprocess.run(
                ["nec2c", "-i", str(m), "-o", str(Path(d) / "m.out")],
                check=True,
                capture_output=True,
                cwd=d,
            )
            z = drive_z((Path(d) / "m.out").read_text())
        res[deck.stem] = [z.real, z.imag]
        print(deck.stem, z, flush=True)
    (HERE / "nec2c_answers.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
