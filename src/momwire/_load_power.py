"""A lumped load's power: the one definition every route reads (momwire#1340).

A lumped load Z_L carrying the peak phasor current I dissipates

    P = ½·Re(V·I*) = ½·Re(Z_L)·|I|²       (V = Z_L·I across the load)

watts, time-averaged. The ½ is because every current and voltage in momwire
is a PEAK phasor, NEC's convention (``INPUT POWER = ½·Re(V·I*)`` in every
printout's budget); an RMS phasor would drop it. Re(Z_L) < 0 reads as a
negative dissipation (an active load) rather than being clipped.

Before #1340 the same expression was written out three times on two routes:

* razor's native loading (`RazorSolver.lumped_load_power`, momwire#433),
  where Z_L sits on the fill's diagonal and I is the load knot's tent
  coefficient, and
* the port algebra every other family serves a load through (bs2, bs1, sg,
  sinusoidal, pulse, hmatrix, and razor at the NEC-5 seam): the load is a
  terminated port and I is that port's current — the nec2 portal's and the
  NEC-5 seam's ``p_load``, and, on the native API,
  `momwire.terminated_load_power` beside `terminate_ports`.

Each of those now reads `lumped_load_power` below, so a load's watts are the
same number whichever route reached it.

**Bits.** ``total`` is ``0.5 * float(np.sum(np.real(z) * np.abs(i) ** 2))``,
literally the expression both seams printed before, and ``per_load`` is
``0.5 *`` the same products. Scaling by 0.5 is exact in binary floating
point (short of the subnormal range, ~1e-308 W), so the per-load shares sum
to the total bit for bit and razor's previous ``per_load.sum()`` is the same
number. The C++ printout cores (`_nec4_run_core.cpp`,
`_nec5_printout_core.cpp`) mirror this expression term for term; the golden
printouts hold the two equal.
"""

from __future__ import annotations

import numpy as np


def lumped_load_power(z_load, current) -> tuple[float, np.ndarray]:
    """``(total_watts, per_load_watts)``: ½·Re(Z_L)·|I|² for each load.

    ``z_load`` and ``current`` are matching 1-D sequences — one impedance
    (ohms) and one PEAK phasor current (amps) per load. A zero impedance, a
    pure reactance, or an unloaded port's 0 contributes exactly 0.0, so a
    caller may pass every port with the unloaded ones at Z = 0. No loads is
    the structurally absent ``(0.0, empty array)``.

    ONE excitation only: a 2-D current block raises rather than
    broadcasting, because a block would sum one load's watts across every
    excitation (the trap `RazorSolver.lumped_load_power` documents).
    """
    z = np.asarray(z_load, dtype=np.complex128)
    i = np.asarray(current, dtype=np.complex128)
    if z.ndim != 1 or i.ndim != 1:
        raise ValueError(
            "lumped_load_power: z_load and current must be 1-D, one entry "
            f"per load, got shapes {z.shape} and {i.shape} — read one "
            "excitation at a time."
        )
    if z.shape != i.shape:
        raise ValueError(
            "lumped_load_power: one current per load, got "
            f"{i.shape[0]} currents for {z.shape[0]} loads"
        )
    watts = np.real(z) * np.abs(i) ** 2
    return 0.5 * float(np.sum(watts)), 0.5 * watts
