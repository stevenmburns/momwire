"""`import momwire` and a free-space render load no scipy the solve does not use.

momwire#1494.  On Windows the scipy packages' native modules are the biggest
import cost, and Defender scans each on its first load.  The render path is
what EZNEC launches, `momwire.dropin.nec5._shell.render` on a free-space
dipole, so each case runs it in a FRESH interpreter (this process has long
since imported everything) and reads `sys.modules`:

* `import momwire`, and importing every module of the package, loads no scipy
  at all;
* a bs2 and a razor2p render load `scipy.linalg` (the factor's gecon / lange
  come from scipy's LAPACK wrappers, which no momwire code can replace) and
  none of sparse, fft, spatial, special, constants, interpolate, optimize,
  integrate.

The sinusoidal-Galerkin render is not pinned empty: it builds `csc` operators
and classifies near pairs with a `cKDTree`, so sparse and spatial are its own.
What is pinned is that the lazy imports still reach it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parent.parent

# A free-space dipole, 11 segments, 14 MHz.
DECK = (
    "CM dipole\nCE\nGW 1 11 0 0 -5.0 0 0 5.0 0.001\nGE 0\nEX 0 1 6 0 1 0\n"
    "FR 0 1 0 0 14.0 0\nRP 0 19 1 1000 0 0 10 0\nEN\n"
)

PROBE = r"""
import importlib, json, pkgutil, sys, warnings
warnings.simplefilter("ignore")
deck, basis, sweep = json.loads(sys.argv[1])
import momwire
if sweep:
    for m in pkgutil.walk_packages(momwire.__path__, "momwire."):
        try:
            importlib.import_module(m.name)
        except ImportError:
            pass  # the other accelerator variant's module: not built here
if basis:
    from momwire.dropin.nec5 import _shell
    out = _shell.render(deck, basis=basis)
    assert "NEC ERROR" not in out, out[-600:]
scipy = sorted(m for m in sys.modules if m == "scipy" or m.startswith("scipy."))
print(json.dumps(scipy))
"""

# The packages that were imported at module level and that the free-space
# render does not call.  interpolate / optimize are #1492's.
MOVED = (
    "scipy.sparse",
    "scipy.fft",
    "scipy.spatial",
    "scipy.special",
    "scipy.constants",
    "scipy.interpolate",
    "scipy.optimize",
    "scipy.integrate",
)


def _loaded(basis: str | None, sweep: bool = False) -> set[str]:
    run = subprocess.run(
        [sys.executable, "-c", PROBE, json.dumps([DECK, basis, sweep])],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return set(json.loads(run.stdout.strip().splitlines()[-1]))


def _under(loaded: set[str], pkg: str) -> list[str]:
    return sorted(m for m in loaded if m == pkg or m.startswith(pkg + "."))


def test_import_momwire_loads_no_scipy():
    assert _loaded(None) == set()


def test_importing_every_module_loads_no_scipy():
    assert _loaded(None, sweep=True) == set()


@pytest.mark.parametrize("basis", ["bs2", "razor2p"])
def test_a_free_space_render_loads_only_scipy_linalg(basis):
    loaded = _loaded(basis)
    for pkg in MOVED:
        assert _under(loaded, pkg) == [], f"{basis} render imported {pkg}"
    assert _under(loaded, "scipy.linalg"), "the factor's LAPACK wrappers are scipy's"


def test_the_sinusoidal_galerkin_render_still_reaches_its_scipy():
    loaded = _loaded("sg")
    assert _under(loaded, "scipy.sparse")
    assert _under(loaded, "scipy.spatial")
