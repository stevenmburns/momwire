"""momwire#2407: on decks A and B of agree.py, the break is what engages
"auto" on the dense solve (the gap estimate, `exact_kernel_gap_estimate`)."""

import sys

sys.path.insert(0, "scratch/2407-sector-ek")

from agree import DECKS, build  # noqa: E402

for name in ("A", "B"):
    make = DECKS[name][0]
    for fb in (False, True):
        DECKS[name] = (make, fb)
        s, _ = build(name, "auto", False)
        print(
            f"{name} feed_break={fb} dense auto -> {s.exact_kernel} "
            f"est {s.exact_kernel_gap_estimate:.3e}"
        )
