"""momwire#2296 round 2: COAXIAL pairs (two collinear wires, a feed split;
a vertical's segments and their images) at the default order, with the
close-pair rule leaving them out (as shipped in round 1) or covering them,
against the rule off at q = 128 (ladder off). Run on the numpy census so the
coaxial cut can be moved (`COAXIAL_SIN`); `which` picks direct / image."""

import sys
import warnings

import numpy as np

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver

warnings.simplefilter("ignore")
cp._HAVE_ACCEL = False
cp._HAVE_ACCEL_IMAGE = False
SIN0 = cp.COAXIAL_SIN


def deck_split_dipole():
    """a half-wave dipole as two collinear wires meeting at the feed"""
    return dict(
        wires=[
            np.array([[0, 0, -2.5], [0, 0, 0.0]]),
            np.array([[0, 0, 0.0], [0, 0, 2.5]]),
        ],
        nsegs=11,
        node_gaps=[(1, "start", 1 + 0j)],
        wavelength=10.4,
        wire_radius=0.001,
        junctions=[[(0, "end"), (1, "start")]],
    )


def deck_vertical_pec(h=0.05):
    """a vertical in two stacked wires, its foot h above a PEC ground"""
    return dict(
        wires=[
            np.array([[0, 0, h], [0, 0, 1.3]]),
            np.array([[0, 0, 1.3], [0, 0, 2.6]]),
        ],
        nsegs=7,
        feeds=[(0, None, 1 + 0j)],
        wavelength=10.4,
        wire_radius=0.001,
        junctions=[[(0, "end"), (1, "start")]],
        ground_z=0.0,
    )


def z(deck, on, coax_direct=False, coax_image=False, **more):
    cp.ENABLED = on
    saved = cp.close_pair_census_numpy, cp.close_pair_census_image_numpy

    def cen(*a, **k):
        cp.COAXIAL_SIN = -1.0 if coax_direct else SIN0
        try:
            return saved[0](*a, **k)
        finally:
            cp.COAXIAL_SIN = SIN0

    def cen_img(*a, **k):
        cp.COAXIAL_SIN = -1.0 if coax_image else SIN0
        try:
            return saved[1](*a, **k)
        finally:
            cp.COAXIAL_SIN = SIN0

    cp.close_pair_census_numpy, cp.close_pair_census_image_numpy = cen, cen_img
    try:
        return complex(
            np.ravel(BSplineSolver(**deck(), **more).compute_impedance()[0])[0]
        )
    finally:
        cp.ENABLED = True
        cp.close_pair_census_numpy, cp.close_pair_census_image_numpy = saved


for name, deck in (
    ("split dipole", deck_split_dipole),
    ("vertical over PEC, foot 5 cm", deck_vertical_pec),
):
    ref = z(deck, False, n_qp_pair=128, pair_order_ladder=())
    r = abs(ref)
    print(f"{name}: ref(off q128) {ref:.6f}", flush=True)
    for lab, kw in (
        ("off default", dict(on=False)),
        ("on, coaxial out", dict(on=True)),
        ("on, coaxial direct", dict(on=True, coax_direct=True)),
        ("on, coaxial direct+image", dict(on=True, coax_direct=True, coax_image=True)),
    ):
        v = z(deck, **kw)
        print(f"  {lab:26s} {v:.6f}  {abs(v - ref) / r:.2e}", flush=True)
sys.exit(0)
