"""momwire#2309: every golden-corpus case's printout and full-precision feed Z.

usage: python zdump.py out.json [filter-substring]
Renders each case of both corpora (scripts/golden_printouts.py: CASES and
STABLE_CASES) in the generator's own regime (G.render_raw), and captures the
solved source rows' full-precision impedances by wrapping the NEC-5 seam's
`_shell._answer` for the duration of the render (NEC-4-slot cases print only).
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["MOMWIRE_SOMM_CACHE"] = "0"
ROOT = Path.home() / "sh-22"
spec = importlib.util.spec_from_file_location(
    "golden_printouts", ROOT / "scripts" / "golden_printouts.py"
)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

from momwire.dropin.nec5 import _shell  # noqa: E402

captured = []
_orig = _shell._answer


def _wrap(*a, **k):
    out = _orig(*a, **k)
    if isinstance(out, tuple):
        for run in out[1]:
            for s in run.sources:
                captured.append([s.impedance.real, s.impedance.imag])
    return out


_shell._answer = _wrap


def main():
    dst = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    cases = [(d, "nec5", b) for d, b in G.CASES] + list(G.STABLE_CASES)
    rows = []
    for deck, dialect, basis in cases:
        if filt and filt not in deck:
            continue
        captured.clear()
        t0 = time.perf_counter()
        text = G.render_raw(deck, basis, dialect)
        dt = time.perf_counter() - t0
        rows.append(
            {
                "deck": deck,
                "dialect": dialect,
                "basis": basis,
                "z": list(captured),
                "printout": text,
                "s": dt,
            }
        )
        print(f"{dt:7.2f} s {deck} [{dialect} {basis}] nz={len(captured)}", flush=True)
    json.dump(rows, open(dst, "w"))


if __name__ == "__main__":
    main()
