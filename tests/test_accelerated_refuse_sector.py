"""`rotational_symmetry=True` on the accelerated operators is refused by name.

`HMatrixSolver` and `ArrayBlockSolver` run `BSplineSolver`'s constructor, so
the keyword used to be accepted there: a sector map adopted, while the
accelerated solve read none of it and the fill report labelled the H-matrix
fill "sector" (sharing audit SOL-6's probable defect, confirmed on the deck
below). Their `solve_strategy` cell has no "sector", which is what
MOMWIRE_X_ROTATIONAL_SYMMETRY already declines on; the keyword, which
insists, now refuses on the same ground.

The deck is invented: a vertical over four elevated radials, free space.
"""

import math
import warnings

import numpy as np
import pytest

from momwire import ArrayBlockSolver, BSplineSolver, HMatrixSolver
from momwire._rotational_symmetry import RotationalSymmetryRefused

ACCELERATED = [HMatrixSolver, ArrayBlockSolver]


def _screen(**kw):
    wires = [
        np.array([(0.0, 0.0, 3.0), (0.0, 0.0, 13.0)]),
        *(
            np.array(
                [
                    (0.0, 0.0, 3.0),
                    (10 * math.cos(p), 10 * math.sin(p), 3.0),
                ]
            )
            for p in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2)
        ),
    ]
    return dict(
        wires=wires,
        n_per_edge_per_wire=[[11]] + [[7]] * 4,
        wire_radius=1e-3,
        wavelength=40.0,
        degree=2,
        feeds=[(0, 2.0, 1 + 0j)],
        junctions=[tuple((w, "start") for w in range(5))],
        **kw,
    )


def _build(cls, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cls(**_screen(**kw))


def test_the_deck_is_one_the_sector_route_serves():
    # Otherwise the refusal below could be the deck's, not the class's.
    assert _build(BSplineSolver, rotational_symmetry=True)._rotational_map is not None


@pytest.mark.parametrize("cls", ACCELERATED, ids=lambda c: c.__name__)
@pytest.mark.parametrize("kw", ["rotational_symmetry", "partial_rotational_symmetry"])
def test_the_keyword_is_refused_by_name(cls, kw):
    with pytest.raises(RotationalSymmetryRefused) as exc:
        _build(cls, **{kw: True})
    msg = str(exc.value)
    assert msg.startswith("rotational symmetry: ")
    assert f"{cls.__name__} has no sector solve" in msg
    want = ", ".join(cls.capabilities.axes["solve_strategy"])
    assert f"(its solve_strategy is {want})" in msg
    assert "Drop rotational_symmetry=True" in msg
