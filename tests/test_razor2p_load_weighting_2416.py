"""razor2p's per-length load answers as licensed NEC-5 does AT EACH MESH
(momwire#2416; Steve, 2026-12-18).

razor2p weighted a distributed load by the razor-path integral of the tent,
(3h/8, h/8) per shared segment: a consistent rule that converges to the same
limit as NEC-5 but sits R'h^2-proportionally off it at a finite mesh, 22 %
of the drive resistance on an `LD 3` of 1e6 ohm/m at 11 segments. It now
weights by the tents' Galerkin overlap, (h/3, h/6), which reads the binary's
printout to its rounding (`RazorSolver._loading_stencil`).

The fixture decks are invented (`tests/fixtures/razor2p_load_weighting_2416/
README.txt`), each at 11 and 41 segments with licensed NEC-5's printout
beside it: a heavy load on a lone dipole, on a three-wire junction and on a
grounded vertical whose base segment is unloaded, and the copper control.
The bar is 2e-4 relative on the drive impedance (the printout's five figures,
with room), 5e-4 on the junction, which keeps a small residual at 41
segments (0.030 %, against 0.30 % on the old weights). The old weights miss
every heavy row by 0.25 % to 22 %; the copper rows by nothing a bar sees.

A load ON the grounded base segment is pinned separately: there licensed
NEC-5's monopole is not its own mirror dipole, and razor2p answers as the
monopole (momwire#2440: the grounded row takes half its load over PEC;
`tests/test_razor2p_grounded_base_load_2440.py` holds it on 51 decks).

The Python package runs `_loading_stencil`; the standalone executable runs
its C++ twin `Front::loading_stencil`, which the package reaches only under
the C++ route's opt-in (`razor._RAZOR_CXX`), through its buried fill on a
buried deck. The buried rod pair is pinned on both routes, and asserts which
one ran.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

from momwire import razor
from momwire.dropin.nec5._shell import main

FIX = Path(__file__).resolve().parent / "fixtures" / "razor2p_load_weighting_2416"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
COUNTS = (11, 41)

# deck family -> razor2p's allowed relative gap to licensed NEC-5
BARS = {
    "dip_ld3_heavy": 2e-4,
    "dip_ld5_cu": 2e-4,
    "gndup_ld3_heavy": 2e-4,
    "tee_ld3_heavy": 5e-4,
}
DECKS = [(f"{fam}_{n}", bar) for fam, bar in BARS.items() for n in COUNTS]
GROUNDED = ("gnd_ld3_heavy", "gndmirror_ld3_heavy")
ROD_COUNTS = (20, 40)
ROD = ("rod_ld3_heavy", "rod_unloaded")


def drive_z(printout: str) -> complex:
    lines = printout.splitlines()
    at = next(i for i, ln in enumerate(lines) if "ANTENNA INPUT PARAMETERS" in ln)
    for ln in lines[at + 1 :]:
        v = _NUM.findall(ln)
        if len(v) >= 6:
            return complex(float(v[4]), float(v[5]))
    raise AssertionError("no drive row")


def oracle(name: str) -> complex:
    return drive_z((FIX / f"N5_{name}.out").read_text())


def razor2p(name: str) -> complex:
    with tempfile.TemporaryDirectory() as t:
        deck, out = Path(t, "m.nec"), Path(t, "m.out")
        deck.write_text((FIX / f"N5_{name}.nec").read_text())
        assert main([str(deck), str(out)], basis="razor2p") == 0
        return drive_z(out.read_text())


def _gap(z: complex, ref: complex) -> float:
    return abs(z - ref) / abs(ref)


def test_every_fixture_deck_has_its_printout():
    """The pins read all sixteen pairs: a missing printout cannot pass as a
    deck that was never listed."""
    names = [d for d, _ in DECKS] + [f"{g}_{n}" for g in GROUNDED for n in COUNTS]
    names += [f"{r}_{n}" for r in ROD for n in ROD_COUNTS]
    assert sorted(p.stem for p in FIX.glob("N5_*.nec")) == sorted(
        f"N5_{d}" for d in names
    )
    for d in names:
        assert (FIX / f"N5_{d}.out").is_file(), d


@pytest.mark.parametrize(("name", "bar"), DECKS)
def test_razor2p_reads_licensed_nec5s_drive_impedance(name, bar):
    """Each deck's drive impedance on razor2p is licensed NEC-5's at the same
    segmentation, to the printout's rounding."""
    z, ref = razor2p(name), oracle(name)
    assert _gap(z, ref) < bar, (z, ref)


@pytest.mark.parametrize("n", COUNTS)
def test_the_loaded_grounded_monopole_is_nec5s_own_monopole(n):
    """A load on the grounded base segment: razor2p's monopole is licensed
    NEC-5's MONOPOLE to the printout (0.003 % at 11 segments, 0 at 41), not
    its mirror dipole (all of it loaded, two mirrored sources), which NEC-5
    puts 2.7 % (11) and 4.8 % (41) away. Steve, 2026-12-18: "Razor2p should
    follow nec5 on answers, not always on methods" (momwire#2440). Until
    then razor2p kept image theory here and read the mirror dipole; the
    second assertion is the tripwire for a return to it."""
    z = razor2p(f"gnd_ld3_heavy_{n}")
    mirror, mono = oracle(f"gndmirror_ld3_heavy_{n}"), oracle(f"gnd_ld3_heavy_{n}")
    assert _gap(z, mono) < 2e-4, (z, mono)
    assert _gap(z, mirror) > 0.01, (z, mirror)


@pytest.mark.parametrize(
    "route",
    [
        "python",
        pytest.param(
            "cxx",
            marks=pytest.mark.skipif(
                not razor._HAVE_RAZOR_FRONT_CXX,
                reason="accelerator without razor_front_proto",
            ),
        ),
    ],
)
@pytest.mark.parametrize("n", ROD_COUNTS)
def test_a_loaded_buried_rod_reads_nec5s_increment(monkeypatch, n, route):
    """A 1 m rod into soil under a 5 m vertical, the ROD loaded (3e4 ohm/m):
    the crossing node's tent has its lower wing loaded, the rest of the rod
    is all-below. The loading INCREMENT (loaded minus unloaded, the same
    mesh) is licensed NEC-5's to 2e-3 (0.06 % at 20 segments, 0.02 % at 40;
    the old weights 9.6 % and 9.7 %), the unloaded twin gap in soil (0.75 %
    and 0.32 %) cancelling in the difference. On the "cxx" route both solves
    went through the C++ front's buried fill (the executable's stencil); on
    the "python" route neither did."""
    monkeypatch.setattr(razor, "_RAZOR_CXX", route == "cxx")
    monkeypatch.setattr(razor, "_CXX_FRONT_BURIED", {})
    z = {r: razor2p(f"{r}_{n}") for r in ROD}
    want = {"crossing": 2} if route == "cxx" else {}
    assert razor._CXX_FRONT_BURIED == want, razor._CXX_FRONT_BURIED
    d_ours = z["rod_ld3_heavy"] - z["rod_unloaded"]
    d_ref = oracle(f"rod_ld3_heavy_{n}") - oracle(f"rod_unloaded_{n}")
    assert _gap(d_ours, d_ref) < 2e-3, (d_ours, d_ref)
