# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
from canonical import offset_matrix, offset
import numpy as np

print(
    "D00 (alone), D00 with a broken neighbour, D01, at neighbour distance 1, 2, 3; g = 2a"
)
for ha in (0.3, 0.7, 1.5, 2.3, 4, 7.6, 23, 115, 600):
    a = offset(ha, (2.0,), "centre", N=128, P=1500 if ha < 50 else 6000)[0]
    print(
        f"{ha:6.1f} {a:7.3f} ",
        "  ".join(
            "%7.3f %7.3f" % (M[0, 0], M[0, 1])
            for M in (offset_matrix(ha, 2.0, (0, n)) for n in (1, 2, 3))
        ),
        flush=True,
    )
