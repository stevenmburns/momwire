# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The NEC-5 dialect decks of momwire#2410 with MOMWIRE_X_FEED_GAP=1 on bs2, and
razor2p with the offset it shows at 1e4 ohm/m taken off at 1e5 (and the reverse)."""

import os
import sys

sys.argv = ["x"]
import io
import contextlib

with contextlib.redirect_stdout(io.StringIO()):
    import lossy_rz as Z
import lossy as Q

O = {}
for rp in (0, 1e4, 1e5):
    R = Q.drawn(rp, 1e-3, 0.5 / 240, k=15, per=12, hend=Q.A / 8)
    O[rp] = R
    for n in (11, 33, 99, 297, 891):
        os.environ["MOMWIRE_X_FEED_GAP"] = "1"
        g = Z.run(n, rp, "bs2")
        os.environ["MOMWIRE_X_FEED_GAP"] = "0"
        p = Z.run(n, rp, "bs2")
        r = Z.run(n, rp, "razor2p")
        O[rp, n] = r
        O[rp, n, "g"] = g
        print(
            f"R' {rp:8g} n {n:4d}  bs2 today {100 * abs(R / p - 1):6.2f}%  bs2 feed_gap {100 * abs(R / g - 1):6.2f}%  offset left {(g - R) / Q.U:.3f}  bs2-razor2p today {100 * abs(r / p - 1):6.2f}%",
            flush=True,
        )
for a, b in ((1e4, 1e5), (1e5, 1e4)):
    for n in (33, 99, 297, 891):
        y = O[b, n] - (O[a, n] - O[a])
        print(
            f"razor2p at {b:g} less its offset at {a:g}, n {n}: {100 * abs(O[b] / y - 1):.2f}% off the drawn gap, {100 * abs(O[b, n, 'g'] / y - 1):.2f}% from bs2 feed_gap"
        )
