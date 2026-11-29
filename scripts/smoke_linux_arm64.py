"""Smoke a BUILT Linux aarch64 momwire wheel: the accelerator, and two answers.

Run against an installed wheel on an aarch64 Linux machine, after
`scripts/smoke_wheel.py` (which already asserts the import came from
site-packages and that `momwire.accelerated` is True):

    MOMWIRE_REQUIRE_ACCEL=1 python scripts/smoke_linux_arm64.py

The aarch64 wheels are a one-off build (wheels.yml, dispatch input
`linux_arm64`), not a release platform, so this holds what a first build has
to show and no more:

  * **the accelerated path is the one that loaded, all three extensions of
    it.** A failed import falls back to pure Python by design, and a
    fallback solves the dipole below as well, so a correct impedance alone
    proves nothing about the extension. aarch64 builds ONE
    unsuffixed variant (setup.py's double build is x86-only), which
    `momwire._accel` reports as "legacy"; the two companions must come from
    that same variant.
  * **bs2 and sinusoidal agree with x86.** A half-wave dipole on each, against
    the x86-64 AVX2 build's impedance. The C++ is bit-identical to numpy on
    x86 only; on arm64 the libm, numpy's loops and (macOS arm64's experience)
    FMA contraction differ in the last bits, so this is a tolerance, not a bit
    gate. 1e-9 of |Z| is 300 times the avx2 / sse2 split measured on
    the same x86 box (3.3e-12 for sinusoidal, 2.2e-16 for bs2) and three below
    a five-figure printout (1e-6): drift passes, a wrong kernel does not.

No pytest, no repository fixtures, like smoke_wheel.py.
"""

from __future__ import annotations

import os
import pathlib
import platform

# The x86-64 reference: momwire fed3891a plus this branch's change, `make
# build` (GCC 13.3), the avx2 variant, a Linux laptop, 2026-11-29. The sse2
# variant on the same box: bs2 2.2e-16 of |Z| away, sinusoidal 3.3e-12. The
# dipole is `_dipole()` below.
X86_Z = {
    "bs2": complex(69.66350101916375, -18.365219342145355),
    "sinusoidal": complex(69.6829934836057, -18.71813813987814),
}
REL_TOL = 1e-9


def _dipole():
    import numpy as np

    hd = 0.962 * 22 / 4  # half of 0.962 half-waves at the default 22 m wavelength
    return dict(
        wires=[np.array([[0.0, -hd, 0.0], [0.0, hd, 0.0]])],
        n_per_edge_per_wire=[[21]],
        nsegs=21,
    )


def main() -> int:
    if os.environ.get("MOMWIRE_REQUIRE_ACCEL") != "1":
        raise SystemExit(
            "FAIL: run with MOMWIRE_REQUIRE_ACCEL=1, so a built extension that "
            "fails to import is an error rather than a fallback"
        )
    machine = platform.machine().lower()
    if machine not in ("aarch64", "arm64"):
        raise SystemExit(f"FAIL: this smoke is for aarch64, not {machine!r}")

    import momwire
    from momwire import _accel, _near_interface
    from momwire import bspline as b

    print(f"machine     {machine}")
    print(f"accelerated {momwire.accelerated}  variant {momwire.accelerator_variant}")
    if not (_accel.LOADED and momwire.accelerated):
        raise SystemExit("FAIL: the accelerator did not load; this is pure Python")
    if momwire.accelerator_variant != "legacy":
        raise SystemExit(
            f"FAIL: aarch64 builds one unsuffixed extension, which loads as "
            f"'legacy'; got {momwire.accelerator_variant!r}"
        )
    pkg = pathlib.Path(momwire.__file__).resolve().parent
    for name in (
        "_accelerators",
        "_near_interface_accel",
        "_near_interface_point_accel",
    ):
        files = sorted(p.name for p in pkg.glob(f"{name}.*.so"))
        print(f"  {name:28s} {files}")
        if len(files) != 1 or "aarch64" not in files[0]:
            raise SystemExit(
                f"FAIL: expected one aarch64 {name} extension, found {files}"
            )
    checks = {
        "_accelerators (bs2 assemble)": b._HAVE_BSPLINE_ASSEMBLE_ACCEL,
        "_accelerators (bs2 swept)": b._HAVE_BSPLINE_SWEPT_ASSEMBLE_ACCEL,
        "_near_interface_accel": _near_interface._HAVE_NEAR_INTERFACE_ACCEL,
        "_near_interface_point_accel": _near_interface._HAVE_POINT_COLUMNS_ACCEL,
    }
    for what, ok in checks.items():
        if not ok:
            raise SystemExit(f"FAIL: {what} is not the accelerated path")
    if pathlib.Path(_accel.acc.__file__).name.split(".")[0] != "_accelerators":
        raise SystemExit(f"FAIL: _accel loaded {_accel.acc.__file__}")
    print(f"  loaded      {_accel.acc.__file__}")

    from momwire.bspline import BSplineSolver
    from momwire.sinusoidal import SinusoidalSolver

    worst = 0.0
    for basis, cls in (("bs2", BSplineSolver), ("sinusoidal", SinusoidalSolver)):
        z = complex(cls(**_dipole()).compute_impedance()[0])
        ref = X86_Z[basis]
        rel = abs(z - ref) / abs(ref)
        worst = max(worst, rel)
        print(
            f"{basis:11s} Z = {z.real:.12f} {z.imag:+.12f}j   x86 "
            f"{ref.real:.12f} {ref.imag:+.12f}j   |dZ|/|Z| = {rel:.2e}"
        )
        if not (rel == rel and rel <= REL_TOL):  # NaN fails too
            raise SystemExit(f"FAIL: {basis} is {rel:.2e} off x86, over {REL_TOL:.0e}")
    print(f"OK (worst {worst:.2e}, tolerance {REL_TOL:.0e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
