"""Write tests/fixtures/crossing_below_member_2192/: the issue's invented shape
and our licensed NEC-5's printouts of exactly those decks, black box. Run from
the momwire repo root on a box with ~/bin/nec5-licensed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "scratch/2192-below-member")
import decks  # noqa: E402
import engines  # noqa: E402

OUT = Path("tests/fixtures/crossing_below_member_2192")
OUT.mkdir(parents=True, exist_ok=True)
A_S = 0.006
for stem, a_r in (
    ("stub_radials_r4", A_S / 4),
    ("stub_radials_r8", A_S / 8),
    ("stub_radials_ctrl", A_S * (1 - 1e-9)),
):
    text = decks.deck(a_r=a_r)
    (OUT / f"{stem}.nec").write_text(text)
    out = engines.nec5_printout(text)
    (OUT / f"{stem}.out").write_text(out)
    print(stem, engines.z_of(out))
