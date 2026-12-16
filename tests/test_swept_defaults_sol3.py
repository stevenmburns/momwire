"""The swept-entry defaults on `_SweptPortSolutions` (sharing audit SOL-3).

The pulse and Harrington families had no `compute_impedance_swept` at all
(AttributeError). They now take the shared default, a per-k loop over their
own `compute_impedance`, so the swept answer IS the per-frequency answer:
held here byte for byte, at the same k, on one and two feeds. The H-matrix
and array-block accelerated sweeps run the same loop, which polls for
cancellation at the top of each frequency (their own loop did not).

Decks are invented.
"""

import numpy as np
import pytest

from momwire import ArrayBlockSolver, CancelToken, HMatrixSolver, SolveAborted
from momwire._port_solution import NO_DRIVEN_PORT_REFUSAL
from momwire.harrington import HarringtonSolver
from momwire.pulse import PulseSolver

WL = 20.0
HALF = 0.48 * WL / 2
CLASSES = [PulseSolver, HarringtonSolver]


def _deck(feeds):
    return dict(
        wires=[
            np.array([(0.0, -HALF, 0.0), (0.0, HALF, 0.0)]),
            np.array([(3.1, -HALF, 0.0), (3.1, HALF, 0.0)]),
        ],
        n_per_edge_per_wire=[[21], [21]],
        wavelength=WL,
        wire_radius=1e-3,
        feeds=feeds,
    )


ONE = [(0, None, 1.0 + 0j)]
TWO = [(0, None, 1.0 + 0j), (1, HALF * 0.9, 0.5 - 0.25j)]


def _ks(s):
    return s.k * np.array([0.93, 1.0, 1.07])


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("feeds", [ONE, TWO], ids=["one-feed", "two-feed"])
def test_the_swept_z_is_the_per_frequency_z_byte_for_byte(cls, feeds):
    s = cls(**_deck(feeds))
    ks = _ks(s)
    swept = s.compute_impedance_swept(ks)
    assert swept.shape == ((3,) if len(feeds) == 1 else (3, len(feeds)))
    assert swept.dtype == np.complex128
    for i, kk in enumerate(ks):
        t = cls(**_deck(feeds))
        t._set_k(kk)
        z, _ = t.compute_impedance()
        assert np.asarray(swept[i]).tobytes() == np.asarray(z).tobytes()


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_the_swept_z_puts_the_frequency_triple_back(cls):
    s = cls(**_deck(ONE))
    before = (s.k, s.wavelength, s.omega)
    s.compute_impedance_swept(_ks(s))
    assert (s.k, s.wavelength, s.omega) == before


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_an_empty_sweep_has_the_contract_shape(cls):
    assert cls(**_deck(ONE)).compute_impedance_swept([]).shape == (0,)
    assert cls(**_deck(TWO)).compute_impedance_swept([]).shape == (0, 2)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_an_undriven_deck_refuses_even_at_an_empty_sweep(cls):
    s = cls(**_deck([(0, None, 0j)]))
    with pytest.raises(ValueError) as exc:
        s.compute_impedance_swept([])
    assert str(exc.value) == NO_DRIVEN_PORT_REFUSAL


@pytest.mark.parametrize(
    "cls", [HMatrixSolver, ArrayBlockSolver], ids=lambda c: c.__name__
)
def test_the_accelerated_sweep_checks_for_cancellation_before_each_fill(cls):
    """The accelerated per-k loop is the shared one, so it polls the token at
    the top of every frequency: a cancelled sweep builds no operator."""
    token = CancelToken()
    token.cancel()
    s = cls(**_deck(ONE), degree=2, swept_dense_max_bases=0, cancel=token)
    built = []
    real = s._build_operator
    s._build_operator = lambda: built.append(1) or real()
    with pytest.raises(SolveAborted):
        s.compute_impedance_swept(_ks(s))
    assert built == []
