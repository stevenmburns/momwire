"""razor2p's load on a grounded base segment answers as licensed NEC-5 does
(momwire#2440; Steve, 2026-12-18: "Razor2p should follow nec5 on answers,
not always on methods").

Licensed NEC-5's loaded grounded monopole is not its own mirror dipole
(2779.5 - j2567.6 against 2676.9 - j2552.0 at 11 segments, the #2416
fixtures). Its answer is the Galerkin load stencil with the grounded tent's
ROW halved over the PEC plane, (h/6, h/12) where the image reading gives
(h/3, h/6), every other row as it was (`RazorSolver._loading_stencil`, and
its C++ twin `Front::loading_stencil`, which the standalone executable
runs). Over the Sommerfeld ground NEC-5 reads the full real half, and so
does razor2p; plain razor keeps the image reading everywhere.

The fixture decks are invented (`tests/fixtures/razor2p_grounded_base_load_
2440/README.txt`, with the binary's sha256 and the run command), each at
11, 21 and 41 segments with licensed NEC-5's printout beside it. The bar is
2e-4 relative on the drive impedance, the printout's five figures with
room; the rule reads them to 0.007 %, the image reading misses by 0.14 %
to 34 %.

The package runs the Python stencil (its C++ front route adds no loading
above ground); the C++ twin is held here through the standalone executable
when MOMWIRE_RAZOR2P_STANDALONE_EXE names a razor2p build, and by
`scripts/core_split/exe_compare.py --standalone` over this directory.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from momwire import RazorSolver
from momwire.dropin.nec5._shell import main

FIX = Path(__file__).resolve().parent / "fixtures" / "razor2p_grounded_base_load_2440"
_NUM = re.compile(r"-?\d\.\d+E[+-]\d\d")
COUNTS = (11, 21, 41)
BAR = 2e-4

# A 0.25 m vertical over PEC: base-fed (fB) or fed two thirds up (fM), the
# load on the base segment only (B*), the base and the next (BN3) or the
# whole wire (W*), and five other grounded shapes.
CASES = ("B3", "B2", "B5", "BN3", "W2", "W5")
SHAPES = ("down_n{n}_W3", "invl_n{n}_V3", "slant_n{n}_W5", "pair_n{n}_both3")
SHAPES += ("mix_n{n}_B3Lg",)
PEC = [f"n{n}_{f}_{c}" for n in COUNTS for f in ("fB", "fM") for c in CASES]
PEC += [s.format(n=n) for n in COUNTS for s in SHAPES]
SOMM = (11, 21)

EXE = os.environ.get("MOMWIRE_RAZOR2P_STANDALONE_EXE")
EXE_IS_RAZOR2P = os.environ.get("MOMWIRE_STANDALONE_BASIS", "razor2p") == "razor2p"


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
    """The pins read every pair: a missing printout cannot pass as a deck
    that was never listed."""
    names = PEC + [f"somm_n{n}_fB_{c}" for n in SOMM for c in ("B3", "u")]
    assert sorted(p.stem for p in FIX.glob("N5_*.nec")) == sorted(
        f"N5_{d}" for d in names
    )
    for d in names:
        assert (FIX / f"N5_{d}.out").is_file(), d


@pytest.mark.parametrize("name", PEC)
def test_razor2p_reads_nec5_with_a_loaded_grounded_base(name):
    """Each deck's drive impedance on razor2p is licensed NEC-5's at the same
    segmentation, to the printout's rounding."""
    z, ref = razor2p(name), oracle(name)
    assert _gap(z, ref) < BAR, (z, ref)


@pytest.mark.parametrize("n", SOMM)
def test_over_sommerfeld_the_grounded_row_keeps_its_whole_load(n):
    """GN 2 (13, 5 mS/m): licensed NEC-5's loading INCREMENT (loaded minus
    unloaded, the same mesh; razor2p's unloaded contact deck is 2.7 % off it
    there) is the image reading's to 0.07 % and 0.05 % (the halved row would
    be 26 % and 25 % off), so the halving is the PEC plane's only."""
    d_ours = razor2p(f"somm_n{n}_fB_B3") - razor2p(f"somm_n{n}_fB_u")
    d_ref = oracle(f"somm_n{n}_fB_B3") - oracle(f"somm_n{n}_fB_u")
    assert _gap(d_ours, d_ref) < 2e-3, (d_ours, d_ref)


def _grounded_row_sum(**kw) -> float:
    n, top = 12, 0.25
    sim = RazorSolver(
        wires=[np.array([[0.0, 0.0, 0.0], [0.0, 0.0, top]])],
        n_per_edge_per_wire=[[n]],
        wire_radius=5e-4,
        wavelength=1.0,
        ground_z=0.0,
        wire_conductivity=1.0,
        **kw,
    )
    geom = sim._build_geometry()
    st = sim._loading_stencil(geom)
    (g,) = geom["grounded_bases"]
    return float(st["vals"][st["rows"] == g].sum()) / (top / n)


@pytest.mark.parametrize(
    ("kw", "want"),
    [
        ({"nec5_quadrature": True}, 0.25),
        (
            {
                "nec5_quadrature": True,
                "ground_eps": (13.0, 0.005),
                "ground_model": "sommerfeld",
            },
            0.5,
        ),
        ({}, 0.5),
    ],
    ids=("razor2p-pec", "razor2p-sommerfeld", "razor-pec"),
)
def test_which_grounded_rows_take_half(kw, want):
    """The grounded row's load in units of h: h/6 + h/12 on razor2p over PEC,
    the whole real half h/3 + h/6 over the Sommerfeld ground, and plain
    razor's 3h/8 + h/8 over PEC."""
    assert _grounded_row_sum(**kw) == pytest.approx(want, rel=1e-13)


@pytest.mark.skipif(
    not (EXE and EXE_IS_RAZOR2P),
    reason="MOMWIRE_RAZOR2P_STANDALONE_EXE does not name a razor2p executable",
)
@pytest.mark.parametrize("name", [p for p in PEC if p.startswith("n41_")])
def test_the_executable_reads_nec5_with_a_loaded_grounded_base(name, tmp_path):
    """The standalone executable's C++ stencil (`Front::loading_stencil`)
    reads the same printouts, on the 41-segment decks."""
    deck, out = tmp_path / "m.nec", tmp_path / "m.out"
    deck.write_text((FIX / f"N5_{name}.nec").read_text())
    r = subprocess.run(
        [EXE, str(deck), str(out)],
        env=dict(os.environ, MOMWIRE_THREADS="1"),
        capture_output=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    z, ref = drive_z(out.read_text()), oracle(name)
    assert _gap(z, ref) < BAR, (z, ref)
