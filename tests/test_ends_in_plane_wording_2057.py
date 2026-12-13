"""A buried wire that only ENDS in the ground plane crosses nothing (momwire#2057).

The wording half of the issue: the refusal says what the deck does, with no
crossing junction at the plane end.  Invented decks only.

Since momwire#2222 a buried wire's FREE end in the plane is served (read as
ending in the soil, `_medium_spec.soil_free_ends`), so the deck that still
earns this sentence joins two buried wires at the plane point: a junction
with nothing above it to cross to (momwire#700).
"""

from __future__ import annotations

import numpy as np
import pytest

from momwire import _medium_spec
from momwire.deck._nec5 import parse_nec5
from momwire.dropin.nec5 import _serve

_ENDS = """CM invented: two buried wires whose ends meet at z = 0
CE
GW 1,11,-2.5,0,3,2.5,0,3,0.001
GW 2,5,0,2,0,4,2,-0.3,0.001
GW 3,5,0,2,0,-4,2,-0.3,0.001
GE -1
FR 0,1,0,0,7.1
GN 2,0,0,0,13.,.005
EX 0,1,6,0,1.,0.
XQ 0
EN
"""


def test_a_wire_ending_in_the_plane_is_not_said_to_cross_it():
    """bs2 says it in Python, razor2p in C++: one sentence.

    Each names the buried wire by its SOLVER polyline index (zero-based).
    Since momwire#2225 bs2 cuts this deck's fed GW 1 at its addressed node,
    as it cuts every deck, so GW 2 is bs2's polyline 2 and razor2p's 1."""
    said = {}
    for basis in ("bs2", "razor2p"):
        # a refusal by name since the second half of momwire#2057: the seam
        # no longer lets the solver's ValueError reach an INTERNAL ERROR frame
        with pytest.raises(_serve.ServeRefusal) as exc:
            _serve.serve(parse_nec5(_ENDS), basis=basis)
        said[basis] = str(exc.value)
    assert said["bs2"] == said["razor2p"].replace("wire 1 ", "wire 2 ", 1)
    out = " ".join(said["razor2p"].split())
    assert out.startswith(
        "wire 1 ends in the ground plane with no crossing junction there "
        "(polyline z runs -0.3 to 0 to ground_z = 0): "
    )
    assert "mid-span" not in out


def test_a_polyline_that_crosses_keeps_the_mid_span_sentence():
    wires = [np.array([(0.0, 0.0, -1.0), (0.0, 0.0, 2.0)])]
    with pytest.raises(ValueError, match="crosses the ground interface mid-span"):
        _medium_spec.wire_media(wires, 0.0, lower_medium=True, pec=False)
    ends = [np.array([(0.0, 0.0, -0.3), (0.0, 0.0, 0.0)])]
    with pytest.raises(ValueError, match="ends in the ground plane with no crossing"):
        _medium_spec.wire_media(ends, 0.0, lower_medium=True, pec=False)
