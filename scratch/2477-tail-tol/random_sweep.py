import sys
import json
import math
import numpy as np
import momwire._sommerfeld as S

K2 = 2 * math.pi
rng = np.random.default_rng(2477)
out = []
for i in range(400):
    er = rng.uniform(2, 81)
    f = 10 ** rng.uniform(0.25, 2)
    sg = 10 ** rng.uniform(-4, 0.7)
    e = complex(er, -sg / (2 * np.pi * f * 1e6 * 8.8541878128e-12))
    n = 12
    R = 10 ** rng.uniform(-5, math.log10(15), n)
    t = rng.uniform(0, 0.4636, n)
    t[0] = 0
    rho = R * np.cos(t)
    h = R * np.sin(t)
    a = S._six_integrals_batch(e, K2, rho, h, 1e-6)
    b = S._six_integrals_batch(e, K2, rho, h, 1e-12)
    for j in range(n):

        def su(s, e=e, r=R[j]):
            rr, zz, rz, q, v, u = s
            return np.array([e * rz, e * (zz + K2 * K2 * v), rr + u, -(q + u)])

        out.append(
            (
                e.real,
                e.imag,
                R[j],
                t[j],
                float(np.max(np.abs(su(a[j]) - su(b[j]))) / np.max(np.abs(su(b[j])))),
            )
        )
json.dump(out, open(sys.argv[1], "w"))
