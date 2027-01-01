"""Peak of the pieces a contour adds up, over its answer: what a stop on the pieces' size costs."""

import numpy as np
import math
import momwire._sommerfeld_below as B
import momwire._near_interface as N


def mx(v):
    return float(np.max(np.abs(v)))


K = 2 * math.pi
B._use_below_accel = lambda: False
h0 = B._head
rec = []


def h(*a, **k):
    r = h0(*a, **k)
    rec.append(mx(r[0]))
    return r


B._head = h
r0 = N._ray_integral


def ray(*a, **k):
    r = r0(*a, **k)
    rec.append(mx(r))
    return r


N._ray_integral = ray
for e in (complex(13, -6.42), complex(4, -0.642), complex(80, -154)):
    for r1 in (1e-5, 1e-4, 1e-3, 1e-2):
        o = []
        for th in (0.1, 0.45, 1.2):
            rec.clear()
            v = B._six_integrals_below(e, K, r1 * math.cos(th), r1 * math.sin(th))
            b = rec[0] / mx(v)
            rec.clear()
            w = N.six_point(
                e, K, r1 * math.cos(th), r1 * math.sin(th) / 2, -r1 * math.sin(th) / 2
            )
            o.append("%.2g / %.2g" % (b, max(rec) / mx(w)))
        print(
            e,
            r1,
            "below head/answer | near-interface ray/answer at th .1 .45 1.2:",
            " ; ".join(o),
            flush=True,
        )
