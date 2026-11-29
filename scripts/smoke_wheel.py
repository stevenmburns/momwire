"""Smoke a BUILT momwire wheel in a fresh interpreter — momwire#1014.

Run this against an installed wheel, not a source checkout:

    pip install wheelhouse/momwire-*-cp314-cp314-win_amd64.whl
    python scripts/smoke_wheel.py

What it checks, and why each one is here rather than assumed:

  * **the import came from the WHEEL.** This script is run from inside the
    repository, where `src/momwire/` exists and can shadow the installed
    package depending on cwd and sys.path. A smoke that imported the checkout
    would pass on a wheel that cannot even be unpacked. So it asserts the
    module resolved into site-packages and NOT into this tree — the whole
    point is to exercise what a user gets.
  * **the accelerator loaded.** `momwire.accelerated` is False whenever the
    extension fails to import, and `setup.py` deliberately falls back to pure
    Python rather than failing, so a wheel with a broken or unvendored runtime
    imports fine and is silently 50x slower. On Windows that means the
    delvewheel-vendored libomp140/msvcp140; on macOS, loading against
    Homebrew's libomp without a private copy.
  * **it solves.** Importing proves the linker was satisfied; it does not prove
    the kernels run. One tiny fill exercises the accelerated path end to end.
  * **bs2's default port solve.** `kcl_nullspace` (momwire#1898) is on by
    default wherever bs2 runs (2026-11-28), and these runners are the Windows
    and macOS Python levels' only solve through the built wheel: a junction
    deck takes the reduction and agrees with the Schur route within the
    registry's drift.

Deliberately has NO test dependencies (no pytest, no scikit-rf) and reads no
repository fixtures: it must run in the same bare environment a user has.
"""

from __future__ import annotations

import pathlib
import sys


def main() -> int:
    import momwire

    here = pathlib.Path(__file__).resolve().parent.parent
    mod = pathlib.Path(momwire.__file__).resolve()
    print(f"python      {sys.version.split()[0]} ({sys.implementation.name})")
    try:
        from importlib.metadata import version as _dist_version

        dist = _dist_version("momwire")
    except Exception:  # noqa: BLE001 — a version we cannot read is not a failure
        dist = "?"
    print(f"momwire     {dist}")
    print(f"imported    {mod}")
    print(f"accelerated {momwire.accelerated}")

    if here in mod.parents:
        raise SystemExit(
            f"FAIL: imported the source checkout at {mod}, not an installed "
            f"wheel. This smoke is meaningless unless it exercises the built "
            f"artefact; run it from outside {here} or with the checkout off "
            f"sys.path."
        )
    if not momwire.accelerated:
        raise SystemExit(
            "FAIL: momwire.accelerated is False — the C++ extension did not "
            "load. The wheel imports (setup.py falls back to pure Python by "
            "design), so this is exactly the failure that stays silent: a "
            "vendored OpenMP/MSVC runtime is missing or the ABI does not match "
            "this interpreter."
        )

    # THE VARIANT, and that the wheel really carries both (momwire#1032).
    #
    # An AVX2-only wheel imports and solves perfectly on every runner we own —
    # all of them have AVX2 — and dies with an illegal instruction on the CPUs
    # this split exists for. So "it worked here" proves nothing about the half
    # that matters; the presence of the baseline .so on disk is the only thing
    # a runner can check on the user's behalf.
    print(f"variant     {momwire.accelerator_variant}")
    pkg = mod.parent
    variants = {
        v: sorted(pkg.glob(f"_accelerators_{v}*"))
        + sorted(pkg.glob(f"_near_interface_accel_{v}*"))
        for v in ("avx2", "sse2")
    }
    for name, files in variants.items():
        print(f"  {name:5s} {len(files)} extension file(s)")

    double_build = bool(variants["avx2"]) or bool(variants["sse2"])
    if double_build:
        if momwire.accelerator_variant != "avx2":
            raise SystemExit(
                f"FAIL: this runner has AVX2, so it must choose the avx2 "
                f"variant; it chose {momwire.accelerator_variant!r}. Either "
                f"the CPU check is wrong or the avx2 extension is missing."
            )
        if len(variants["sse2"]) != 2:
            raise SystemExit(
                "FAIL: the wheel does not carry BOTH baseline extensions "
                f"(found {[f.name for f in variants['sse2']]}). A wheel "
                "without them is the AVX2-only wheel that momwire#1032 is "
                "about, and no runner here can detect that at run time."
            )
    else:
        # macOS and non-x86: one unsuffixed extension, as it has always been.
        print("  (single-variant platform: no AVX2 split)")

    import numpy as np

    from momwire.bspline import BSplineSolver

    # A bare half-wave dipole, coarse. Small enough to be instant on any
    # runner; real enough that a broken kernel cannot return a finite number
    # by accident.
    hd = 0.962 * 22 / 4
    wire = np.array([[0.0, -hd, 0.0], [0.0, hd, 0.0]])
    z, currents = BSplineSolver(
        wires=[wire], n_per_edge_per_wire=[[8]], nsegs=8, degree=1
    ).compute_impedance()

    print(f"solve       Z = {z.real:.3f} {z.imag:+.3f}j  ({currents.size} dof)")
    if not (np.isfinite(z.real) and np.isfinite(z.imag)):
        raise SystemExit(f"FAIL: impedance is not finite: {z!r}")
    # A resonant half-wave dipole is ~70 ohm resistive. The band is wide on
    # purpose -- this is a "the kernels ran" check, not an accuracy gate, and
    # a coarse mesh at degree 1 is legitimately off.
    if not (20.0 < z.real < 200.0):
        raise SystemExit(f"FAIL: Re(Z) = {z.real} is not a plausible dipole")

    # bs2's junction rows eliminated before the factor (`kcl_nullspace`,
    # momwire#1898): on by default since 2026-11-28, reach 9, so this wheel's
    # platform (Windows, macOS) runs it unasked. Held here because no other
    # gate of those levels solves a junction deck through the built wheel:
    # the route really ran (its own record, not an inference from the
    # number), and it agrees with the Schur route within the registry's drift.
    from momwire import _features

    lam = 10.0
    h = 0.24 * lam
    tee = dict(
        wires=[
            np.array([(0.0, 0.0, -h), (0.0, 0.0, h)]),
            np.array([(0.0, 0.0, h), (0.4, 0.0, h)]),
            np.array([(0.0, 0.0, h), (-0.3, 0.2, h)]),
            np.array([(0.5, 0.0, -h), (0.0, 0.0, -h)]),
        ],
        n_per_edge_per_wire=[[21], [4], [3], [5]],
        wavelength=lam,
        wire_radius=1e-3,
        junctions=[
            [(0, "end"), (1, "start"), (2, "start")],
            [(3, "end"), (0, "start")],
        ],
        feeds=[(0, None, 1.0 + 0j)],
    )
    on = BSplineSolver(**tee)
    z_on = on.compute_impedance()[0]
    off = BSplineSolver(**tee, kcl_nullspace=False)
    z_off = off.compute_impedance()[0]
    rel = abs(z_on - z_off) / abs(z_off)
    drift = _features.FEATURES["kcl_nullspace"].drift
    print(
        f"kcl         route {on.kcl_nullspace_route!r}, off {off.kcl_nullspace_route!r},"
        f" |dZ|/|Z| = {rel:.1e} (drift {drift:.0e})"
    )
    if on.kcl_nullspace_route != "reduced" or off.kcl_nullspace_route is not None:
        raise SystemExit(
            "FAIL: kcl_nullspace is bs2's default here, but the tee's port solve "
            f"took {on.kcl_nullspace_route!r} (off: {off.kcl_nullspace_route!r})"
        )
    if not rel <= drift:
        raise SystemExit(f"FAIL: kcl_nullspace moved Zin {rel:.2e}, over {drift:.0e}")

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
