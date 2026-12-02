"""A buried wire over a reflection-coefficient ground names that ground.

``_razor_front_core.cpp`` prints the perfect-ground "no lower medium" text
for every buried wire it refuses, where ``_medium_spec.wire_media`` picks
between perfect ground and reflection coefficient.  The two agree because the
front core's ``scope`` declines a reflection-coefficient ground
(``refl-coef-ground``) before any buried wire is judged, so the C++ copy only
ever answers for ground_eps being absent.  This pins that precondition: were
the front core to take a reflection-coefficient ground, the perfect-ground
sentence would reach this deck and fail here.
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import BSplineSolver, RazorSolver


@pytest.mark.parametrize("cls", [RazorSolver, BSplineSolver])
def test_a_buried_wire_over_a_reflection_coefficient_ground_names_it(cls):
    wires = [np.array([(0.0, 0.0, -1.0), (0.0, 0.0, -0.2)])]
    with pytest.raises(ValueError, match="refl-coef") as exc:
        cls(
            wires=wires,
            n_per_edge_per_wire=[[4]],
            wavelength=10.0,
            wire_radius=1e-3,
            ground_z=0.0,
            ground_eps=13.0 - 1.0j,
            ground_model="refl-coef",
        ).compute_impedance()
    assert "PERFECTLY CONDUCTING" not in str(exc.value)
