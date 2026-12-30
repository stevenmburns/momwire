"""The roster constructors' spec normalisation, held to a recorded table
(sharing audit FE-1).

The mesh counts, the feeds, the feed model and the ground keywords were
checked by a copy in each of the four constructor roots (bspline, razor,
sinusoidal, pulse). The copies drifted: which checks run, their order and
their wording differ by family, and each family's behaviour is the contract.
`tests/fixtures/constructor_spec_fe1.json` is what every roster class did
with each spec below BEFORE the copies became `_wire_spec` / `_ground_spec`
helpers: the exception's type and text for a refused spec, the normalised
attributes for an accepted one. A family whose answer moves fails here.

Rewrite the table only for a deliberate change of a family's contract:

    python tests/test_constructor_spec_fe1.py --write

Specs are invented.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from momwire.array_block import ArrayBlockSolver
from momwire.bspline import BSplineSolver
from momwire.harrington import HarringtonSolver
from momwire.hmatrix import HMatrixSolver
from momwire.pulse import PulseSolver
from momwire.razor import RazorSolver
from momwire.sinusoidal import SinusoidalSolver
from momwire.sinusoidal_galerkin import SinusoidalGalerkinSolver

FIXTURE = Path(__file__).parent / "fixtures" / "constructor_spec_fe1.json"

FAMILIES = {
    "bs1": (BSplineSolver, {"degree": 1}),
    "bs2": (BSplineSolver, {"degree": 2}),
    "hmatrix": (HMatrixSolver, {}),
    "arrayblock": (ArrayBlockSolver, {}),
    "razor": (RazorSolver, {}),
    "sinusoidal": (SinusoidalSolver, {}),
    "sg": (SinusoidalGalerkinSolver, {}),
    "pulse": (PulseSolver, {}),
    "harrington": (HarringtonSolver, {}),
}

# A straight wire joined end to start to a bent one, 1 m above z = 0.
W0 = [(0.0, 0.0, 1.0), (0.0, 0.0, 3.0)]
W1 = [(0.0, 0.0, 3.0), (0.0, 0.0, 5.0), (1.0, 0.0, 6.0)]
BASE = {
    "wires": [W0, W1],
    "n_per_edge_per_wire": [5, [4, 3]],
    "wavelength": 21.0,
    "wire_radius": 1e-3,
    "feeds": [(0, None, 1.0)],
}
GE = (13.0, 0.005)


class _NoLen:
    """Iterable, re-iterable, and without ``len``."""

    def __init__(self, items):
        self._items = list(items)

    def __iter__(self):
        return iter(self._items)


# (name, keywords set over BASE).
CASES = [
    ("base", {}),
    # n_per_edge_per_wire
    ("npe-none", {"n_per_edge_per_wire": None}),
    ("npe-none-nsegs-7", {"n_per_edge_per_wire": None, "nsegs": 7}),
    ("npe-none-nsegs-0", {"n_per_edge_per_wire": None, "nsegs": 0}),
    ("npe-none-nsegs-float", {"n_per_edge_per_wire": None, "nsegs": 6.0}),
    ("npe-wire-none", {"n_per_edge_per_wire": [None, [4, 3]]}),
    ("npe-scalars", {"n_per_edge_per_wire": [5, 3]}),
    ("npe-scalar-float", {"n_per_edge_per_wire": [5.7, [4, 3]]}),
    ("npe-seq-floats", {"n_per_edge_per_wire": [[5.0], (4.0, 3.0)]}),
    ("npe-numpy", {"n_per_edge_per_wire": [np.int64(5), np.array([4, 3])]}),
    ("npe-short", {"n_per_edge_per_wire": [5]}),
    ("npe-long", {"n_per_edge_per_wire": [5, 3, 3]}),
    ("npe-edges-short", {"n_per_edge_per_wire": [5, [4]]}),
    ("npe-edges-long", {"n_per_edge_per_wire": [[5, 5], [4, 3]]}),
    ("npe-zero", {"n_per_edge_per_wire": [0, [4, 3]]}),
    ("npe-zero-in-seq", {"n_per_edge_per_wire": [5, [4, 0]]}),
    ("npe-negative", {"n_per_edge_per_wire": [5, [4, -2]]}),
    ("npe-one", {"n_per_edge_per_wire": [1, [1, 1]]}),
    ("npe-string", {"n_per_edge_per_wire": [5, "ab"]}),
    # wires
    ("wires-empty", {"wires": []}),
    ("wires-none", {"wires": None}),
    ("wire-one-point", {"wires": [W0, [(0.0, 0.0, 3.0)]]}),
    ("wire-2d", {"wires": [W0, [(0.0, 3.0), (0.0, 5.0), (1.0, 6.0)]]}),
    # feeds
    ("feeds-none", {"feeds": None}),
    ("feeds-none-fwi-1", {"feeds": None, "feed_wire_index": 1}),
    (
        "feeds-none-fwi-arc",
        {"feeds": None, "feed_wire_index": 1, "feed_arclength": 2.5},
    ),
    ("feeds-none-fwi-2", {"feeds": None, "feed_wire_index": 2}),
    ("feeds-none-fwi-neg", {"feeds": None, "feed_wire_index": -1}),
    ("feeds-empty", {"feeds": []}),
    ("feeds-empty-node-gap", {"feeds": [], "node_gaps": [(0, "end", 1.0)]}),
    ("feeds-empty-junction-port", {"feeds": [], "junction_ports": [(0, 1.0)]}),
    ("feeds-two", {"feeds": [(0, None, 1.0), (1, 2.5, 0.5 - 0.25j)]}),
    ("feeds-int-arc", {"feeds": [(1, 3, 2)]}),
    ("feeds-tuple-of-lists", {"feeds": ([1, 1.25, 1j],)}),
    ("feeds-short-entry", {"feeds": [(0, None)]}),
    ("feeds-long-entry", {"feeds": [(0, None, 1.0, 0.0)]}),
    ("feeds-not-seq", {"feeds": [5]}),
    ("feeds-wire-high", {"feeds": [(2, None, 1.0)]}),
    ("feeds-wire-neg", {"feeds": [(-1, None, 1.0)]}),
    ("feeds-bad-arc", {"feeds": [(0, "x", 1.0)]}),
    ("feeds-bad-volts", {"feeds": [(0, None, "abc")]}),
    ("feeds-second-bad", {"feeds": [(0, None, 1.0), (7, None, 1.0)]}),
    ("feeds-no-len", {"feeds": _NoLen([(1, 2.0, 1.0)])}),
    ("feeds-no-len-empty", {"feeds": _NoLen([])}),
    (
        "feeds-no-len-empty-node-gap",
        {"feeds": _NoLen([]), "node_gaps": [(0, "end", 1.0)]},
    ),
    ("junction-ports-array", {"junction_ports": np.array([[0, 1.0], [0, 2.0]])}),
    (
        "feeds-empty-junction-ports-array",
        {"feeds": [], "junction_ports": np.array([[0, 1.0], [0, 2.0]])},
    ),
    # feed_model
    ("fm-point", {"feed_model": "point"}),
    ("fm-segment", {"feed_model": "segment"}),
    ("fm-bogus", {"feed_model": "gap"}),
    ("fm-none", {"feed_model": None}),
    ("fm-segment-smoothing", {"feed_model": "segment", "feed_smoothing_factor": 2.0}),
    # ground keywords
    ("pec", {"ground_z": 0.0}),
    ("pec-int", {"ground_z": 0}),
    ("pec-string", {"ground_z": "0.5"}),
    ("ground-z-nan", {"ground_z": float("nan")}),
    ("ground-z-inf", {"ground_z": float("inf")}),
    ("refl", {"ground_z": 0.0, "ground_eps": GE}),
    ("refl-complex", {"ground_z": 0.0, "ground_eps": 13.0 - 2.0j}),
    ("somm", {"ground_z": 0.0, "ground_eps": GE, "ground_model": "sommerfeld"}),
    ("eps-without-z", {"ground_eps": GE}),
    ("somm-without-eps", {"ground_z": 0.0, "ground_model": "sommerfeld"}),
    ("somm-without-z-or-eps", {"ground_model": "sommerfeld"}),
    ("model-bogus", {"ground_z": 0.0, "ground_eps": GE, "ground_model": "fresnel"}),
    ("phi-bogus", {"ground_z": 0.0, "ground_eps": GE, "ground_phi_mode": "odd"}),
    ("phi-bogus-no-ground", {"ground_phi_mode": "odd"}),
    # several refused at once: which refusal wins is part of the contract
    ("eps-no-z-model-bogus", {"ground_eps": GE, "ground_model": "fresnel"}),
    ("eps-no-z-phi-bogus", {"ground_eps": GE, "ground_phi_mode": "odd"}),
    ("model-bogus-phi-bogus", {"ground_model": "fresnel", "ground_phi_mode": "odd"}),
    ("nan-z-model-bogus", {"ground_z": float("nan"), "ground_model": "fresnel"}),
    (
        "nan-z-eps-somm",
        {"ground_z": float("nan"), "ground_eps": GE, "ground_model": "sommerfeld"},
    ),
    (
        "all-ground-bad",
        {"ground_eps": GE, "ground_model": "fresnel", "ground_phi_mode": "odd"},
    ),
    ("npe-short-feeds-bad", {"n_per_edge_per_wire": [5], "feeds": [(9, None, 1.0)]}),
    (
        "npe-zero-feeds-bad",
        {"n_per_edge_per_wire": [0, [4, 3]], "feeds": [(9, None, 1.0)]},
    ),
    (
        "wire-bad-ground-bad",
        {"wires": [W0, [(0.0, 0.0, 3.0)]], "ground_model": "fresnel"},
    ),
    (
        "wire-bad-npe-bad",
        {"wires": [W0, [(0.0, 0.0, 3.0)]], "n_per_edge_per_wire": [5]},
    ),
    ("fm-bogus-ground-bad", {"feed_model": "gap", "ground_eps": GE}),
    ("fm-bogus-npe-bad", {"feed_model": "gap", "n_per_edge_per_wire": [5]}),
    ("fm-bogus-feeds-empty", {"feed_model": "gap", "feeds": []}),
    ("feeds-empty-npe-bad", {"feeds": [], "n_per_edge_per_wire": [5, [4]]}),
]


def _plain(v):
    """A JSON-safe record of a value that keeps its type."""
    if isinstance(v, (bool, type(None))):
        return v
    if isinstance(v, (int, float, str, np.integer, np.floating)):
        x = v.item() if isinstance(v, np.generic) else v
        if isinstance(x, float) and not np.isfinite(x):
            x = repr(x)
        return [type(v).__name__, x]
    if isinstance(v, complex):
        return ["complex", v.real, v.imag]
    if isinstance(v, (list, tuple)):
        return [type(v).__name__, [_plain(e) for e in v]]
    return [type(v).__name__, repr(v)]


def _numpy_neutral(msg):
    """``msg`` with numpy's casting-rule name blanked. numpy's own TypeError
    names the rule it checked (``'safe'`` up to 2.5, ``'same_kind'`` from 2.6),
    which records the installed numpy rather than the spec's refusal."""
    return re.sub(
        r"according to the rule '\w+'", "according to the rule <casting>", msg
    )


def _record(name, case):
    cls, fixed = FAMILIES[name]
    kw = {**BASE, **fixed, **case}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            s = cls(**kw)
        except Exception as exc:  # noqa: BLE001 - every refusal is the record
            return {"raises": [type(exc).__name__, _numpy_neutral(str(exc))]}
    return {
        "ok": {
            "n_per_edge_per_wire": _plain(s.n_per_edge_per_wire),
            "feeds": _plain(s.feeds),
            "feed_wire_index": _plain(s.feed_wire_index),
            "feed_arclength": _plain(s.feed_arclength),
            "feed_model": _plain(getattr(s, "feed_model", "<absent>")),
            "ground_z": _plain(s.ground_z),
            "ground_eps": _plain(s.ground_eps),
            "ground_model": _plain(s.ground_model),
            "ground_phi_mode": _plain(getattr(s, "ground_phi_mode", "<absent>")),
        }
    }


def _table():
    return {
        f"{name}/{case}": _record(name, over)
        for name in FAMILIES
        for case, over in CASES
    }


def _recorded():
    return json.loads(FIXTURE.read_text())


@pytest.mark.parametrize("name", list(FAMILIES))
def test_every_spec_is_normalised_or_refused_as_recorded(name):
    recorded = _recorded()
    moved = []
    for case, over in CASES:
        key = f"{name}/{case}"
        got = json.loads(json.dumps(_record(name, over)))
        if got != recorded[key]:
            moved.append(f"{key}: recorded {recorded[key]!r}, got {got!r}")
    assert not moved, "\n".join(moved)


def test_the_table_covers_every_case_and_both_outcomes():
    recorded = _recorded()
    assert sorted(recorded) == sorted(
        f"{name}/{case}" for name in FAMILIES for case, _ in CASES
    )
    for name in FAMILIES:
        outcomes = {next(iter(recorded[f"{name}/{c}"])) for c, _ in CASES}
        assert outcomes == {"ok", "raises"}, name


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python tests/test_constructor_spec_fe1.py --write")
    table = _table()
    lines = [
        f"{json.dumps(k)}: {json.dumps(table[k], sort_keys=True)}"
        for k in sorted(table)
    ]
    FIXTURE.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    print(f"wrote {FIXTURE}")
