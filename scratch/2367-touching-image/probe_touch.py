"""momwire#2367: #2366's probe (`scratch/2366-buried-orders/probe_orders.py`)
with the touching IMAGE pairs graded or not.

    python probe_touch.py MODE OUT.jsonl DECK SETTING [SETTING ...]

MODE is `off` (the census leaves touching image pairs out, as before
#2367: `_bspline_close_pairs.TOUCHING_IMAGES = False`) or `buried` (graded,
the shipped rule). Every row carries the mode in its label as
`<label>@<mode>`. (sweep1 ran on the study tree, where one switch per fill
did this; on a buried deck only the buried fill has image pairs, so the
rows are the same.)
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2366-buried-orders"))

import probe_orders as po  # noqa: E402

from momwire import _bspline_close_pairs as cp  # noqa: E402

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    assert mode in ("off", "buried"), mode
    cp.TOUCHING_IMAGES = mode == "buried"
    sys.argv[3:] = [
        f"{s.split('=', 1)[0]}@{mode}={s.split('=', 1)[1]}" for s in sys.argv[3:]
    ]
    po.main()
