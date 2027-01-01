"""momwire#2367: bs2 grades the TOUCHING image pairs too.

A wire ending on the ground meets its own image at the node, as does every
other wire there. #2296 left those pairs to the fill's product rule; they
were what bs2's buried base 128 and its 32 rung served, and over a ground
they set a ground-standing wire's answer at the free-space order 8. Now the
image census keeps them, the graded rule integrates them, and the buried
base is 8 (`_buried_quadrature.BSPLINE`). The study is
`scratch/2367-touching-image/`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from momwire import _bspline_close_pairs as cp
from momwire.bspline import BSplineSolver

ROOT = Path(__file__).resolve().parents[1]
SLANT = (
    ROOT / "tests" / "fixtures" / "razor_printout_crossing" / "slant_base_source.nec"
)

# fx_slant_base_source's Z_in at base 384 with no ladder and the touching
# image pairs graded. First measured with bs2's exact kernel off
# (`scratch/2367-touching-image/sweep1`, Rocketlake: 86.621665610 -
# j18.928654567; the old record's 384-point answer sat 4.0e-8 from it, the
# shipped base 128 without the rule 5.3e-3). momwire#2418 turns "auto" on
# here (a buried node gap), which moves Z by 1.1e-4; re-measured then
# (`scratch/2418-fix/slant_limit.txt`, Haswell): 128, 256 and 384 agree to
# 1e-9, and the base 8 sits 4e-9 from them. momwire#2471 puts the same-edge
# k^2 term in closed form, which moves every base by 5.6e-5 relative, toward
# the old grid's own same-edge order 32 (5.7e-7 from it); re-measured then
# (`scratch/2471-same-edge-k2/slant_limit.txt`): 64 and 128 agree to 1e-9, the
# base 8 sits 4e-9 from them. Before it: 86.611828840 - j18.928219736.
SLANT_LIMIT = complex(86.610690613, -18.923421992)


def _sloper(**kw):
    """A 6 m sloper at 30 deg to a PEC ground, its foot on the ground and
    fed there, 3 mm radius, 14 MHz: invented."""
    out = dict(
        wires=[np.array([[0.0, 0.0, 0.0], [5.196, 0.0, 3.0]])],
        nsegs=20,
        feeds=[(0, 0.15, 1 + 0j)],
        wavelength=299792458.0 / 14.0e6,
        wire_radius=0.003,
        ground_z=0.0,
    )
    out.update(kw)
    return out


def _z(solver):
    return complex(np.ravel(solver.compute_impedance()[0])[0])


def test_the_census_keeps_the_touching_pairs_and_the_twins_agree():
    """The sloper's foot segment against its own image touches at the
    ground: kept now (before #2367 the census left out every pair whose
    closest approach was a shared node); the C++ census and terms agree with
    the numpy reference on them, at real k and a soil's complex k."""
    if not cp._HAVE_ACCEL_IMAGE:
        pytest.skip("the accelerator does not carry the close-pair image twin")
    s = BSplineSolver(**_sloper())
    geom = s._build_geometry()
    supp, polys = s._build_basis_polynomials(geom)[:2]
    a_row = s._seg_radius(geom)
    seg_l, seg_r = geom["seg_l"], geom["seg_r"]
    skip = np.full(geom["n_segs_total"], -1, dtype=np.int64)
    I, J = cp.close_pair_census_image(seg_l, seg_r, a_row, 0.0, skip, coaxial=True)
    In, Jn = cp.close_pair_census_image_numpy(
        seg_l, seg_r, a_row, 0.0, skip, coaxial=True
    )
    np.testing.assert_array_equal(I, In)
    np.testing.assert_array_equal(J, Jn)
    foot = int(np.argmin(np.minimum(seg_l[:, 2], seg_r[:, 2])))
    assert (foot, foot) in set(zip(I.tolist(), J.tolist()))
    src_l, src_r = cp.mirror(seg_l, 0.0), cp.mirror(seg_r, 0.0)
    # the kept pairs are genuinely touching ones (closest approach a
    # shared node, up to rounding), the foot against its image among them
    L = np.linalg.norm(seg_r - seg_l, axis=1)
    _s, _t, dm = cp._closest(seg_l[I], seg_r[I], src_l[J], src_r[J])
    touching = dm <= 1e-9 * np.maximum(L[I], L[J])
    assert touching[(I == foot) & (J == foot)].all()
    assert touching.any()
    for k in (s.k, complex(3.7 * s.k, -0.87 * s.k)):
        args = (seg_l, seg_r, src_l, src_r, a_row, I, J, supp, polys, k, 8, False, ())
        got = cp.close_pair_terms(*args)
        ref = cp.close_pair_terms_numpy(*args)
        for x, y in zip(got[:5], ref[:5]):
            np.testing.assert_array_equal(x, y)
        # graded minus product cancels from moments of O(0.1): over eight
        # decks with touching pairs the twins differ by <= 4.4e-15, 4.5e-14
        # of the touching moments (scratch/2367-touching-image/twins_touch.log)
        for x, y in zip(got[5:], ref[5:]):
            assert np.max(np.abs(x - y)) <= 1e-13


def test_a_ground_standing_wire_lands_on_its_quadrature_limit():
    """The foot pair at the free-space order 8 put the sloper 1.9e-2 ohm
    off its 128-point answer; graded, the default order lands on it
    (3.5e-11 ohm, 5e-13 relative)."""
    z8 = _z(BSplineSolver(**_sloper()))
    z128 = _z(BSplineSolver(**_sloper(n_qp_pair=128, pair_order_ladder=())))
    assert abs(z8 - z128) / abs(z128) <= 1e-9, (z8, z128)


def _render_slant():
    from momwire.dropin.nec5 import _serve, _shell

    seen = []
    real = _serve._port_solution

    def spy(solver, shared):
        sol = real(solver, shared)
        seen.append((solver.n_qp_pair, tuple(solver.pair_order_ladder), sol.y))
        return sol

    _serve._port_solution = spy
    try:
        out = _shell.render(_shell.read_deck(SLANT), basis="bs2", dialect="nec5")
    finally:
        _serve._port_solution = real
    assert "INPUT PARAMETERS" in out
    return seen


def test_the_slant_deck_reads_its_limit_at_the_buried_base_8():
    """fx_slant_base_source, whose node segments meet their images at a
    2.29 degree wedge: 5.3e-3 ohm off its limit at the old base 128, now
    within 1e-7 at the base 8 (measured 4.2e-9)."""
    seen = _render_slant()
    assert seen
    for q, lad, y in seen:
        assert (q, lad) == (8, ((4.0, 4),))
        z = complex(1.0 / np.ravel(np.asarray(y))[0])
        assert abs(z - SLANT_LIMIT) <= 1e-7, z
