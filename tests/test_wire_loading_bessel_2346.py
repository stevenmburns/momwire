"""Wire loading's Bessel pair leaves scipy.special unimported (momwire#2346).

`wire_internal_impedance` used to import `scipy.special` on first call, which
cost ~0.17 s of wall per process on every razor2p deck with an LD 5 card. Its
`ive(0, z) / ive(1, z)` now comes from the accelerator's `bessel_ive01`, xsf's
`cyl_bessel_ie` -- the code scipy runs for a complex argument -- so the two
must agree to the last bit; scipy stays a TEST dependency, the oracle here.

Argument range: z = a*sqrt(j w mu0 sigma) lies on the 45 degree ray,
|z| = sqrt(2)*a/delta. A 1e-6 m, 1e-3 S/m conductor at 1 Hz gives |z| ~ 1e-9
and a wide copper wire at 1 GHz ~ 1e3, so the sweep takes |z| from 1e-6 to
1e5, past the large-argument asymptote where `ive` switches expansions.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from momwire import _wire_loading
from momwire._accel import acc

pytestmark = pytest.mark.skipif(
    acc is None or not hasattr(acc, "bessel_ive01"),
    reason="needs the accelerator's bessel_ive01 (pure-Python install: scipy is the implementation)",
)

special = pytest.importorskip("scipy.special")


def _ray(n=40000):
    x = np.logspace(-6, 5, n)
    return x * np.exp(1j * np.pi / 4)


def _ulps(a, b):
    """Largest componentwise ulp distance between complex arrays."""
    worst = 0
    for pa, pb in ((a.real, b.real), (a.imag, b.imag)):
        ia = np.ascontiguousarray(pa).view(np.int64)
        ib = np.ascontiguousarray(pb).view(np.int64)
        ia = np.where(ia < 0, np.int64(-(2**63)) - ia, ia)
        ib = np.where(ib < 0, np.int64(-(2**63)) - ib, ib)
        worst = max(worst, int(np.abs(ia - ib).max()))
    return worst


def test_ive_pair_bit_identical_on_the_ray():
    z = _ray()
    i0, i1 = acc.bessel_ive01(z)
    assert _ulps(i0, special.ive(0, z)) == 0
    assert _ulps(i1, special.ive(1, z)) == 0


def test_ive_pair_bit_identical_off_the_ray():
    # Not the skin-effect ray, but the neighbourhood the series switch sits in:
    # the same modulus range at other phases, the real and imaginary axes.
    rng = np.random.default_rng(2346)
    mod = np.exp(rng.uniform(np.log(1e-6), np.log(1e5), 20000))
    z = mod * np.exp(1j * rng.uniform(-np.pi, np.pi, mod.size))
    z = np.concatenate([z, mod[:2000], 1j * mod[:2000]])
    i0, i1 = acc.bessel_ive01(z)
    assert _ulps(i0, special.ive(0, z)) == 0
    assert _ulps(i1, special.ive(1, z)) == 0


@pytest.mark.parametrize("shape", [(), (7,), (3, 5)])
def test_ive_pair_keeps_the_shape(shape):
    z = np.full(shape, 0.3 + 0.3j)
    i0, i1 = acc.bessel_ive01(z)
    assert i0.shape == shape and i1.shape == shape


def test_internal_impedance_matches_the_scipy_formula_bit_for_bit():
    omega = 2 * np.pi * np.logspace(0, 10, 400)
    for radius, sigma in ((1e-3, 5.8e7), (5e-4, 1.0e6), (2e-2, 1e-1), (1e-6, 1e-3)):
        got = _wire_loading.wire_internal_impedance(omega, radius, sigma)
        kc = np.sqrt(1j * omega * _wire_loading.MU0 * sigma)
        z = kc * radius
        want = (
            kc
            / (2.0 * np.pi * radius * sigma)
            * (special.ive(0, z) / special.ive(1, z))
        )
        assert _ulps(got, want) == 0
    assert np.ndim(_wire_loading.wire_internal_impedance(2e7, 1e-3, 5.8e7)) == 0


def test_solve_path_does_not_import_scipy_special():
    # A fresh interpreter: this process has already imported scipy.special.
    code = textwrap.dedent(
        """
        import sys
        import numpy as np
        from momwire import _wire_loading
        _wire_loading.wire_internal_impedance(2 * np.pi * 14e6, 1e-3, 5.8e7)
        _wire_loading.series_impedance_per_wire(
            2 * np.pi * np.array([7e6, 14e6]), 1e-3,
            np.array([5.8e7]), None, None)
        bad = sorted(m for m in sys.modules if m.startswith("scipy.special"))
        print("BAD" if bad else "OK", bad[:3])
        """
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.startswith("OK"), out
