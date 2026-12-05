"""Invented decks for momwire#2238 step 2 (the sub-structure split).

A mast on the z axis fed near its base over a radial field of N wires every
2*pi/N, in free space, under three kinds of T:

* (a) `headed`: a flat zig-zag head in the x-z plane on the mast top, two
  mirror-image arms closed by a bar over the axis (the bar is its own image
  under C2, run backwards, so the rotation reading cannot partition the
  deck);
* (b) `counterpoise`: one extra wire from the hub at azimuth pi/N, longer
  than a radial (G trivial);
* (c) `hatted`: a top hat of `n_hat` horizontal wires on the mast top. With
  n_hat = N the whole deck is C_N; with n_hat = 4 it is C_4 and T (mast and
  hat) is C_4-invariant. The rotation reading serves both, so the split
  reaches them only under SUBSTRUCTURE = "prefer".

`sloped` drops each radial's far end by `slope` metres (a sloped field);
0 is a flat one.
"""

import math

import numpy as np


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def field(n, *, arm=5.0, mast=5.0, n_arm=20, n_mast=12, slope=0.0, phase=0.0):
    wires = [np.array([(0.0, 0.0, 0.0), (0.0, 0.0, mast)])]
    npe = [[n_mast]]
    for i in range(n):
        th = phase + 2 * math.pi * i / n
        wires.append(
            np.array(
                [
                    (0.0, 0.0, 0.0),
                    (_c(arm * math.cos(th)), _c(arm * math.sin(th)), -slope),
                ]
            )
        )
        npe.append([n_arm])
    return wires, npe, [(0, 0.2, 1 + 0j)]


def headed(n, *, a=1.2, b=0.5, n_edge=6, n_bar=12, **kw):
    wires, npe, feeds = field(n, **kw)
    top = wires[0][-1]
    x0, y0, z = (float(t) for t in top)
    right = np.array(
        [
            (x0, y0, z),
            (x0 + a, y0, z + b),
            (x0 + a / 3, y0, z + 2 * b),
            (x0 + a, y0, z + 3 * b),
        ]
    )
    left = right.copy()
    left[:, 0] = -left[:, 0]
    wires += [right, left, np.array([left[-1], right[-1]])]
    npe += [[n_edge] * 3, [n_edge] * 3, [n_bar]]
    return wires, npe, feeds


def counterpoise(n, *, length=7.0, n_cp=28, cp_z=-0.3, **kw):
    wires, npe, feeds = field(n, **kw)
    th = math.pi / n
    wires.append(
        np.array(
            [(0.0, 0.0, 0.0), (length * math.cos(th), length * math.sin(th), cp_z)]
        )
    )
    npe.append([n_cp])
    return wires, npe, feeds


def hatted(n, *, n_hat=None, hat=1.5, n_hat_seg=6, **kw):
    wires, npe, feeds = field(n, **kw)
    n_hat = n if n_hat is None else n_hat
    z = float(wires[0][-1][2])
    for i in range(n_hat):
        th = math.pi / n_hat + 2 * math.pi * i / n_hat
        wires.append(
            np.array(
                [(0.0, 0.0, z), (_c(hat * math.cos(th)), _c(hat * math.sin(th)), z)]
            )
        )
        npe.append([n_hat_seg])
    return wires, npe, feeds


DECKS = {"a": headed, "b": counterpoise, "c": hatted}
