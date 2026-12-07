"""Invented decks for momwire#2238 step 3 (the symmetry route over ground and
buried).

The issue's measuring deck, a mast on the z axis fed at its base over a
field of N radials every 2*pi/N from 0, under a flat zig-zag head in the x-z
plane (mirror-symmetric in x), over a Sommerfeld ground (`GE -1`):

* `ground="buried"`: each radial slopes from the hub through the air to the
  surface (`n_air` segments), dips and runs buried (`n_dip` + `n_run`);
* `ground="over"`: the same field held above the ground, every wire in the
  air;
* `ground="image"`: as "over", on the reflection-coefficient ground (the
  image family only, no remainder).

Variants of T: `feedline=True` adds a feed line off one side (a wire from
the hub at an azimuth on no mirror plane, so G is trivial); `farwire=True`
adds an EZNEC-style far wire, a short isolated wire far from the antenna
(the shape EZNEC writes to carry a virtual source).

`perturb` is the adversarial probe: ("radial", mm) lengthens radial 0's
last edge by that many mm; ("head", mm) moves the right arm's far vertex
(and the bar's end on it) by that many mm in y.
"""

import math

import numpy as np

WL = 50.0
SOIL = (13.0, 0.005)
GROUNDS = {
    "buried": dict(ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld"),
    "over": dict(ground_z=0.0, ground_eps=SOIL, ground_model="sommerfeld"),
    "image": dict(ground_z=0.0, ground_eps=SOIL, ground_model="refl-coef"),
    "pec": dict(ground_z=0.0),
    "free": dict(),
}


def _c(x):
    return 0.0 if abs(x) < 1e-15 else x


def _ray(th, r, z):
    return (_c(r * math.cos(th)), _c(r * math.sin(th)), z)


def measuring(
    n=32,
    *,
    ground="buried",
    head=True,
    feedline=False,
    farwire=False,
    perturb=None,
    fine=1.0,
    mast=10.0,
    hub=0.5,
    reach=10.0,
    depth=0.15,
):
    """`(kwargs, info)`: BSplineSolver keyword arguments for the deck, and a
    dict naming its parts. `fine` scales every segment count."""

    def segs(k):
        return max(2, int(round(k * fine)))

    n_air, n_dip, n_run = segs(11), segs(3), segs(30)
    wires = [np.array([(0.0, 0.0, hub), (0.0, 0.0, hub + mast)])]
    npe = [[segs(24)]]
    buried = []
    for i in range(n):
        th = 2 * math.pi * i / n
        if ground == "buried":
            # split AT the interface: an air wire to the surface, and a buried
            # wire from there (a crossing junction, momwire#524)
            air = [(0.0, 0.0, hub), _ray(th, 2.0, 0.0)]
            pts = [_ray(th, 2.0, 0.0), _ray(th, 2.3, -depth), _ray(th, reach, -depth)]
            if perturb is not None and perturb[0] == "radial" and i == 0:
                pts[-1] = _ray(th, reach + perturb[1] * 1e-3, -depth)
            wires.append(np.array(air))
            npe.append([n_air])
            buried.append((np.array(pts), [n_dip, n_run]))
            continue
        pts = [
            (0.0, 0.0, hub + 1.5),
            _ray(th, 2.0, 0.6),
            _ray(th, 2.3, 0.45),
            _ray(th, reach, 0.3),
        ]
        if perturb is not None and perturb[0] == "radial" and i == 0:
            pts[-1] = _ray(th, reach + perturb[1] * 1e-3, pts[-1][2])
        wires.append(np.array(pts))
        npe.append([n_air, n_dip, n_run])
    for pts, e in buried:
        wires.append(pts)
        npe.append(e)
    if ground != "buried":
        # the hub sits 1.5 m up; the mast stands on it
        wires[0] = np.array([(0.0, 0.0, hub + 1.5), (0.0, 0.0, hub + 1.5 + mast)])
    if head:
        x0, y0, z = (float(t) for t in wires[0][-1])
        a, b = 3.0, 1.0
        right = np.array(
            [
                (x0, y0, z),
                (x0 + a, y0, z + b),
                (x0 + a / 3, y0, z + 2 * b),
                (x0 + a, y0, z + 3 * b),
            ]
        )
        left = right.copy()
        left[:, 0] = 2 * x0 - left[:, 0]
        if perturb is not None and perturb[0] == "head":
            right[-1, 1] += perturb[1] * 1e-3
        wires += [right, left, np.array([left[-1], right[-1]])]
        npe += [[segs(15)] * 3, [segs(15)] * 3, [segs(30)]]
    if feedline:
        th = math.radians(5.0)
        base = tuple(float(t) for t in wires[1][0])
        wires.append(np.array([base, _ray(th, 12.0, 0.3)]))
        npe.append([segs(40)])
    if farwire:
        wires.append(np.array([(60.0, 17.0, 1.0), (60.0, 17.0, 1.4)]))
        npe.append([3])
    kwargs = dict(
        wires=wires,
        n_per_edge_per_wire=npe,
        feeds=[(0, 0.25, 1 + 0j)],
        wavelength=WL,
        wire_radius=0.002,
        degree=2,
        **GROUNDS[ground],
    )
    return kwargs, {"n": n, "ground": ground}
