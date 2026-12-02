"""Near fields (NE/NH) on decks with buried wires, and at points in the soil,
on EZNEC's NEC-4.2 slot (momwire#1659).

The slot reads them through the NEC-5 seam's composition (momwire#1653,
`_near_buried`): the same `_near_readout.near_field_at` call, given the
walk's per-wire edge counts and its resampling. The readout's own gates
(continuity across z = 0, reciprocity, convergence, the far-zone limit, the
above/above route untouched) are `test_near_buried_1653.py`'s, run there on
the sinusoidal basis too, since this slot is what serves buried decks on it.

Here: the slot against licensed NEC-4.2's printouts of the #1653 decks
(`tests/fixtures/near_buried_1653/*.nec42.out`; the owner's `nec42cl` prints
the same numbers to the last digit on all four), and the one cell over a
finite ground that still refuses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_near_buried_1653 import _tables

from momwire.dropin.nec5 import _nec4

FIXTURES = Path(__file__).parent / "fixtures" / "near_buried_1653"

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# Table order in every #1653 deck: NE at z = 1, 0.01, -0.05, -0.5 m (0.5 to
# 19.5 m), NE at z = 1 and -0.05 m (20.5 to 210.5 m), NH at z = 1 and
# -0.05 m, and NE 1 at R = 300 m.
_E_ABOVE = (0, 1, 4, 8)
_E_SOIL = (2, 3, 5)
_H = (6, 7)


def _medians(stem, basis):
    printed = _nec4.render((FIXTURES / f"{stem}.nec42.nec").read_text(), basis=basis)
    assert "NEC ERROR" not in printed, printed[-800:]
    ours = _tables(printed)
    ref = _tables((FIXTURES / f"{stem}.nec42.out").read_text(errors="replace"))
    assert len(ours) == len(ref) == 9
    medians = []
    for (pa, fa), (pb, fb) in zip(ours, ref, strict=True):
        np.testing.assert_allclose(pa, pb, atol=1e-3)
        per_point = np.linalg.norm(fa - fb, axis=1) / np.linalg.norm(fb, axis=1)
        medians.append(float(np.median(per_point)))
    return medians


@pytest.mark.parametrize(
    "stem, basis, e_above, e_soil, h",
    [
        # the slot's sinusoidal solve agrees with NEC-4.2's (Z to 0.17 %):
        # measured E 1.5e-3 / 1.5e-3 / 4.8e-3 / 2.1e-3 above the ground,
        # 1.8e-3 / 1.1e-2 / 2.0e-3 in it, H 2.8e-3 above and 3.6e-2 in it
        ("d2_elev_screen", "sinusoidal", 1e-2, 2e-2, 5e-2),
        # the default basis on the two-member crossing node; its Z sits 2 %
        # from NEC-4.2's, and the tables follow: E 1.6e-2 .. 2.0e-2 on both
        # sides, H 2.1e-2 above and 4.9e-2 in the soil
        ("d3_hub", "bs2", 3e-2, 3e-2, 7e-2),
    ],
)
def test_the_slot_reads_the_nec42_reference_near_fields(
    stem, basis, e_above, e_soil, h, record_property
):
    """Every table of the deck, 1 cm above the surface, 5 cm and 50 cm into
    the soil, out to 210 m and at R = 300 m, against licensed NEC-4.2's
    printout of the same deck: per-table median of |dE| / |E| per point.

    The bar is the SOLVE's, not the readout's. The readout matches NEC-5's
    to 1.8e-4 .. 8.6e-4 (test_near_buried_1653's G6); against NEC-4.2 the
    soil's H runs a few percent wide on every basis, including decks whose
    Z agrees to 0.2 %, which is NEC-4.2's own reading: on d1 its H above
    the ground sits 5 % under both NEC-5's and this slot's, where its E
    does not."""
    medians = _medians(stem, basis)
    record_property("medians", " ".join(f"{m:.1e}" for m in medians))
    assert max(medians[i] for i in _E_ABOVE) < e_above, medians
    assert max(medians[i] for i in _E_SOIL) < e_soil, medians
    assert max(medians[i] for i in _H) < h, medians


_ROD = (
    "CM rod under a vertical\nCE\n"
    "GW 1 20 0 0 0 0 0 10 .001\nGW 2 4 0 0 0 0 0 -1.5 .001\nGE -1\n"
    "FR 0 1 0 0 7.1\nGN 2 0 0 0 13 .005\nEX 0 1 1 0 1 0\n"
)


def test_a_point_in_the_soil_beside_a_buried_rod_is_served():
    """The deck that used to refuse twice over (a buried wire, and points
    under the ground), on both bases the slot serves it with."""
    deck = _ROD + "NE 0 1 1 3 .5 0 -1 0 0 .3\nEN\n"
    for basis in ("bs2", "sinusoidal"):
        printed = _nec4.render(deck, basis=basis)
        assert "NEC ERROR" not in printed, printed[-600:]
        ((points, field),) = _tables(printed)
        assert points.shape == (3, 3) and np.all(points[:, 2] < 0.0)
        assert np.all(np.linalg.norm(field, axis=1) > 0.0)


def test_the_ground_contact_still_refuses_on_a_buried_deck():
    """A point on a wire end standing on the finite ground is the one cell no
    composition answers (its image cancels the contact charge only by
    2 / (1 + eps)); a buried wire beside it does not change that."""
    printed = _nec4.render(_ROD + "NE 0 1 1 1 0 0 0 0 0 0\nEN\n", basis="bs2")
    assert "NEC ERROR" in printed
    assert "stands on the finite ground" in printed
