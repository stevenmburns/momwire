# ruff: noqa: B023, BLE001, E402, E731, F401, F403, F405, F841 - study script, kept as it ran
"""The smooth (unbroken) ports' D, h/a up to 18: what a port the kernel guard
declines is corrected by. Same grid and units as make_table.py."""

import sys
import numpy as np
from scipy.special import i0e, k0e
from canonical import _ft
from scipy.integrate import quad

rows = []
for v in np.linspace(-1.25, 1.25, 21):
    ha = 10**v
    c = min(1.0, ha)
    s = 0.02 * c
    N = int(2 ** round(np.log2(160 / c)))
    P = 1200
    m = np.arange(0, N * P) + 0.5
    q = 2 * np.pi * m / N
    q = np.concatenate([-q[::-1], q])
    Q = np.sqrt(q * q + s * s)
    W = Q * Q * i0e(Q / ha) * k0e(Q / ha) / ha
    w = 0.25 * 2 * np.pi / N
    fold = lambda u: u.reshape(2 * P, N).sum(0)
    z = q / ha
    Yg = ((np.sin(z) / z) ** 2 / W).sum() * w
    K = 2 * np.pi * P
    Yg += 0.5 * ha**2 / (2 * K * K) * 1.0 * 2 / 2
    r = []
    for t in ((-0.5, 0.5, 1.5, 2.5), (0.0, 1.0, 2.0, 3.0)):
        f = _ft(t, q)
        r.append((abs(fold(np.conj(f))) ** 2 / fold(W * abs(f) ** 2)).sum() * w - Yg)
    rows.append(r)
    print(f"# {ha:.4g}", *np.round(r, 5), flush=True)
