"""momwire#1664 oracle ladders: far field from the trapezoid moment vs the
segment integral, against each basis's own fine-mesh limit and the analytic
pattern where one exists."""

import math
import sys
import numpy as np
from momwire import BSplineSolver, SinusoidalSolver
from momwire._far_readout import pattern_fields, Ground

FREE = Ground("free")


def dipole(L, wl, n, feed_frac=0.5, radius=1e-3):
    w = [np.array([(0, 0, -L / 2), (0, 0, L / 2)], float)]
    return dict(
        wires=w,
        n_per_edge_per_wire=[[n]],
        wavelength=wl,
        wire_radius=radius,
        feeds=[(0, feed_frac * L, 1.0 + 0j)],
    )


def loop(circ, wl, n, radius=1e-4):
    R = circ / (2 * math.pi)
    ph = np.linspace(0, 2 * math.pi, n + 1)
    pts = np.stack([R * np.cos(ph), R * np.sin(ph), 0 * ph], 1)
    pts[-1] = pts[0]
    # one closed wire, one segment per edge; feed on the first edge's centre
    return dict(
        wires=[pts],
        n_per_edge_per_wire=[[1] * n],
        wavelength=wl,
        wire_radius=radius,
        feeds=[(0, 0.5 * np.linalg.norm(pts[1] - pts[0]), 1.0 + 0j)],
        junctions=[[(0, "start"), (0, "end")]],
    )


def gains(cls, kw, thetas, phis, on):
    s = cls(**kw)
    s._far_integrates = on  # off: the trapezoid moment the readout had before
    sol = s.compute_port_solution()
    c = sol.coeffs[:, 0]
    p_in = 0.5 * float(np.real(sol.y[0, 0]))
    mid, mom = s.far_elements(c)
    k = 2 * math.pi / kw["wavelength"]
    _, _, gv, gh = pattern_fields(
        mid, mom, k, thetas, phis, FREE, 0.0, 3e8 / kw["wavelength"], p_in
    )
    # the fine resample of the SAME current: the converged integral
    m2, mo2, _, _ = s.element_currents(c, subdiv=256)
    _, _, gv2, gh2 = pattern_fields(
        m2, mo2, k, thetas, phis, FREE, 0.0, 3e8 / kw["wavelength"], p_in
    )
    return 10 * np.log10(gv + gh), 10 * np.log10(gv2 + gh2)


def ladder(name, make, Ns, thetas, phis, analytic=None):
    print(f"\n## {name}")
    for cls in (BSplineSolver, SinusoidalSolver):
        ref_n = Ns[-1]
        ref, _ = gains(cls, make(ref_n), thetas, phis, True)
        print(
            f"\n### {cls.__name__}  (limit: integrated at N={ref_n}; max-gain row = thetas {list(thetas)})"
        )
        print(
            "| N | trapezoid − limit (dB) | integrated − limit (dB) | integrated − resample256 (dB) |"
        )
        print("|---|---|---|---|")
        for n in Ns[:-1]:
            off, fine = gains(cls, make(n), thetas, phis, False)
            on, fine_on = gains(cls, make(n), thetas, phis, True)
            d_off = np.max(np.abs(off - ref))
            d_on = np.max(np.abs(on - ref))
            d_q = np.max(np.abs(on - fine_on))
            print(f"| {n} | {d_off:.4f} | {d_on:.4f} | {d_q:.1e} |")
        if analytic is not None:
            a = analytic(thetas)
            print(
                f"limit − analytic (dB, max over thetas): {np.max(np.abs(ref.reshape(a.shape[0], -1) - a.reshape(a.shape[0], -1))):.4f}"
            )


th = np.array([10.0, 30.0, 50.0, 70.0, 90.0])
ph = np.array([0.0])


def hw_analytic(t):
    t = np.radians(t)
    F = np.cos(0.5 * math.pi * np.cos(t)) / np.sin(t)
    # D(θ) = 1.6409 F²
    return 10 * np.log10(1.6436 * F**2)


def short_analytic(t):
    return 10 * np.log10(1.5 * np.sin(np.radians(t)) ** 2)


which = (
    (sys.argv[1:] or ["dip10", "half", "endfed", "loop", "short"])
    if __name__ == "__main__"
    else []
)
if "dip10" in which:
    ladder(
        "10 m dipole, 7 MHz, centre-fed, free space",
        lambda n: dipole(10.0, 299.792458 / 7, n),
        [11, 21, 41, 81, 321],
        th,
        ph,
    )
if "half" in which:
    ladder(
        "half-wave dipole (0.5 λ, λ = 10 m, a = 1 mm), centre-fed",
        lambda n: dipole(5.0, 10.0, n, radius=1e-4),
        [11, 21, 41, 81, 321],
        th,
        ph,
        hw_analytic,
    )
if "short" in which:
    ladder(
        "short dipole (0.05 λ, a = 0.1 mm)",
        lambda n: dipole(0.5, 10.0, n, radius=1e-5),
        [11, 21, 41, 161],
        th,
        ph,
        short_analytic,
    )
if "endfed" in which:
    ladder(
        "10 m vertical, 7 MHz, end-fed (first segment), free space",
        lambda n: dipole(10.0, 299.792458 / 7, n, feed_frac=0.5 / n),
        [15, 29, 57, 113, 449],
        th,
        ph,
    )
if "loop" in which:
    ladder(
        "small loop, circumference 0.1 λ (λ = 10 m)",
        lambda n: loop(1.0, 10.0, n),
        [12, 24, 48, 192],
        np.array([30.0, 60.0, 90.0]),
        np.array([0.0, 45.0, 90.0]),
        lambda t: short_analytic(t)[:, None],
    )
