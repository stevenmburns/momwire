"""The public multi-port solve result (`stevenmburns/momwire#232`).

A solver family that serves ports builds one right-hand-side column per port,
runs ONE fill and ONE factorisation over all of them, reads the port currents
off the resulting columns — and then used to return only the admittance
matrix, dropping the columns on the floor. Consumers that need the columns (a
NEC-protocol front end sending several `EX` sets against one geometry, a field
evaluation that must not re-solve) were reaching into private per-family
internals to get them back. `PortSolution` is what `compute_port_solution()`
returns instead.

EVERY exported family implements it, as of momwire#564 — and that sentence is
worth stating carefully, because it was false for a year and the previous
version of this paragraph is why. `PulseSolver` and `HarringtonSolver` had
neither this method nor `_port_count`, which is exactly why the pulse family
had no portal surface: `momwire.dropin.nec2c`'s `_y_and_port_coeffs` calls it
unconditionally, so momwire#559's roster entry raised `AttributeError` on
EVERY deck, and an escaping exception is not a refusal — it takes the daemon
down mid-frame while the host waits on a sentinel that never comes. Rostering
the family WAS implementing this method.

So the universal is true now, and it is still not safe to write as one: a
family arrives without it, not with it. `test_refusals_name_working_routes.
test_the_port_solution_roster_is_what_the_docstring_says` pins the roster
class by class in both directions, so the next family to gain or lose the
method has to come here and say so rather than quietly widening or narrowing
this sentence (momwire#604 class 3, whose whole subject is universals over a
roster that has grown an exception).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np


# momwire#1164 / #962. Every family reads its driving-point impedance as
# Z = V/I per port. When no port is driven the solve's RHS is zero, the
# solution is identically zero, every port current reads exactly 0 and the
# division is 0/0: NaN, or `inf` beside a 0 on a two-port. Nothing raised, so
# the deck counted as solved, and one such deck in a census turns every
# median computed over it into noise (NaN sorts nowhere). #1162 refused it on
# SinusoidalGalerkinSolver alone; this is that sentence, owned once, for every
# family. The drive-independent answer, Y, is still served for such a deck,
# so the refusal names it.
NO_DRIVEN_PORT_REFUSAL = (
    "compute_impedance: no port is driven -- every port voltage is 0, so the "
    "solve's current is identically zero and Z = V/I is 0/0. Give a feed or "
    "port a non-zero voltage (a plain-int junction_ports entry drives 0 V; "
    "write junction_ports=[(j, 1)]), or read the drive-independent admittance "
    "from compute_port_solution().y or compute_y_matrix()"
)


def refuse_undriven(voltages) -> None:
    """Raise `NO_DRIVEN_PORT_REFUSAL` when every configured port voltage is 0.

    Cheap and solve-free, so a family calls it before its fill wherever its
    port voltages are known there; `port_impedances` repeats it at the
    division for the families whose voltages are assembled with the drive.
    """
    if not np.any(np.asarray(voltages)):
        raise ValueError(NO_DRIVEN_PORT_REFUSAL)


def port_impedances(voltages, currents):
    """``voltages / currents`` per port, or a refusal by name — never a NaN.

    `currents` is ``(n_ports,)`` for one solve or ``(n_k, n_ports)`` for a
    sweep, with `voltages` broadcasting against it. An all-zero drive is
    `refuse_undriven`'s case. The backstop behind it is a port whose current
    reads exactly 0 on a DRIVEN deck: V/I is not a number there either, and
    handing back `inf` as if it were an impedance is the failure this guards.
    A 0 V port beside a driven one reads 0/I = 0, a number, and passes.
    """
    refuse_undriven(voltages)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.asarray(voltages) / currents
    bad = ~np.isfinite(z)
    if bad.any():
        ports = np.flatnonzero(bad.reshape(-1, z.shape[-1]).any(axis=0))
        raise FloatingPointError(
            f"compute_impedance: port(s) {ports.tolist()} (in the solver's "
            "port order, gap feeds first) read a current of exactly "
            "0, so V/I is not a number there. Read the drive-independent "
            "admittance from compute_port_solution().y instead"
        )
    return z


@dataclass(frozen=True)
class PortSolution:
    """Everything one multi-port solve produced, from one fill + factorisation.

    Ports are ordered exactly as the solver's own port list: the configured
    gap feeds first, then `junction_ports`, then the series node ports —
    `node_gaps` on the B-spline families (#305), `node_ports` then
    `node_gaps` on the sinusoidal-Galerkin family, where wire-end-spelled
    gaps normalize onto the node-port list after any explicit bipartition
    entries. That is the same order `compute_y_matrix` indexes.

    Attributes
    ----------
    y:
        `(n_ports, n_ports)` complex short-circuit admittance matrix. Bit
        identical to `compute_y_matrix()` — the latter is implemented as
        `compute_port_solution().y`, so the two cannot drift apart.
    coeffs:
        `(n_dof, n_ports)` complex. Column *j* is the solution vector for a
        1 V drive at port *j* with every other port shorted, in the basis this
        solver family solves in. Any other excitation is `coeffs @ V` with no
        second fill — that is the point of the class. `n_dof` is the family's
        own degree-of-freedom count (segment amplitudes for the sinusoidal
        families, B-spline amplitudes for the spline families, plus each
        family's port/enrichment blocks where those are active); it is NOT in
        general the number of wire segments.
    port_currents:
        `(n_ports, n_ports)` complex — the current at port *i* under the unit
        drive of port *j*. This IS the admittance matrix; it is carried as its
        own field so a consumer can assert the identity rather than assume it
        (`sol.port_currents is sol.y` holds today).
    basis:
        Opaque per-solve handle carrying whatever context this family needs to
        interpret a column of `coeffs` — geometry tables, the segment view, the
        basis polynomials. **Do not introspect it**: its type and contents are
        private to the solver family and change without notice. Its stability
        contract is exactly this: stable across the ports OF ONE SOLUTION, and
        not stable across solves. Re-solving (a new frequency, a changed
        geometry, a second `compute_port_solution()` call) invalidates it, and
        pairing a `coeffs` column with a `basis` from a different solution is
        undefined. For turning a column into currents on wires today, use the
        solver's public `currents_at_knots(coeffs[:, j])`.
    """

    y: np.ndarray
    coeffs: np.ndarray
    port_currents: np.ndarray
    basis: Any

    @property
    def n_ports(self) -> int:
        """Number of ports — `y.shape[0]`, and `coeffs`' column count."""
        return int(self.y.shape[0])


class _SweptPortSolutions:
    """The swept port entry points, thinned over ONE per-k core (#252).

    `compute_y_matrix_swept` used to carry its own copy of each family's port
    algebra — the drive columns, the junction-port split, the readout — beside
    the copy in `compute_port_solution`. That is exactly the drift #232 closed
    at single k, reopening one level up, and the swept side is where it would
    have gone unnoticed longest (nothing in the tree consumed swept port
    columns). Both public swept port entry points now read the family's
    `_port_solutions_swept` generator and do nothing else.

    A family supplies:

    * `_port_count()` — how many ports `compute_port_solution` would return,
      answered without solving (so an empty sweep still gets its shape).
    * `_port_solutions_swept(k_array)` — ONLY where it has a batched core to
      preserve (or a refusal to raise first): a generator yielding one
      `PortSolution` per wavenumber, in `k_array` order, that puts the
      frequency triple back the way it found it. The default is the plain
      per-k loop over `compute_port_solution`, `_port_solutions_per_k`.
    * `compute_impedance_swept(k_array)` — likewise only to override the
      default per-k loop over `compute_impedance`, `_impedances_per_k`.

    The generator is what bounds memory: `compute_y_matrix_swept` keeps only
    the Y blocks, so a batched family's per-chunk solution columns die with
    their chunk instead of accumulating across the sweep.

    The two per-k loops are the swept cores of every family without a
    batched assembly and of the accelerated operators' own routes. Being the
    single-k entry point in a loop, they cannot drift from the stacked
    single-k answers by so much as an ulp; each checks for cancellation at
    the top of every frequency.
    """

    def _port_solutions_per_k(self, k_array):
        """One `compute_port_solution()` per wavenumber, lazily."""
        with self._k_restored():
            for kk in np.asarray(k_array, dtype=float):
                self._checkpoint()  # top of each frequency iteration
                self._set_k(kk)
                yield self.compute_port_solution()

    def _port_solutions_swept(self, k_array):
        """Per-k `PortSolution` generator: the plain per-k loop unless the
        family overrides it."""
        yield from self._port_solutions_per_k(k_array)

    @staticmethod
    def _swept_z_out(k_array, n_ports):
        """The swept Z array: `(n_k,)` for one port, `(n_k, n_ports)`
        otherwise — the shape `compute_impedance` gives per k, stacked."""
        n_k = k_array.shape[0]
        return np.zeros(n_k if n_ports == 1 else (n_k, n_ports), dtype=np.complex128)

    def _impedances_per_k(self, k_array, z_out):
        """Fill `z_out[i]` with `compute_impedance()` at `k_array[i]`."""
        with self._k_restored():
            for i, kk in enumerate(k_array):
                self._checkpoint()  # top of each frequency iteration
                self._set_k(kk)
                z, _ = self.compute_impedance()
                z_out[i] = z
        return z_out

    def _configured_port_voltages(self):
        """Every port's configured drive, read without a geometry so
        `refuse_undriven` can run ahead of the fill. Here the gap feeds; a
        family with more port kinds extends it."""
        return [v for _, _, v in self.feeds]

    def compute_impedance_swept(self, k_array):
        """Driving-point impedance over a batch of wavenumbers; `[i]` is
        `compute_impedance()[0]` at `k_array[i]`, bit for bit.

        The default: a per-k loop over `compute_impedance` itself. Families
        with a batched assembly override it."""
        # Up front, so an undriven deck refuses even at an empty sweep.
        refuse_undriven(self._configured_port_voltages())  # momwire#1164
        k_array = np.asarray(k_array, dtype=float)
        return self._impedances_per_k(
            k_array, self._swept_z_out(k_array, self._port_count())
        )

    def _port_count(self):
        """Port count without solving — implemented by each family."""
        raise NotImplementedError

    def _set_k(self, kk):
        """Rebind the frequency triple the sweeps mutate in lockstep."""
        self.k = float(kk)
        self.omega = self.k * self.c
        self.wavelength = self.c / (self.omega / (2 * np.pi))

    @contextmanager
    def _k_restored(self):
        """Run a per-k loop with the frequency triple put back on the way out
        — including on an exception, and on an abandoned generator (CPython
        closes it, which raises `GeneratorExit` through this `finally`)."""
        saved = (self.k, self.wavelength, self.omega)
        try:
            yield
        finally:
            self.k, self.wavelength, self.omega = saved

    def iter_port_solutions_swept(self, k_array):
        """Stream one `PortSolution` per wavenumber, in `k_array` order (#1882).

        The public form of the stream `compute_y_matrix_swept` reads: the
        same generator, handed back unconsumed, so a caller that wants the
        port columns of a long sweep without holding all of them at once
        takes each entry and lets it go. Its contract, beside #252's:

        * the ``i``-th entry is what `compute_port_solution()` returns at
          ``k_array[i]`` — same port order, same column conventions, same
          opaque-``basis`` rules (each handle belongs to its own entry). A
          family with a batched sweep core computes it in that core, so an
          entry can differ from a single-point solve in the last digits
          (evaluation order, ~1e-14 relative), exactly as
          `compute_y_matrix_swept` does; it is bit-identical to
          `compute_port_solution_swept`'s entry and to
          `compute_y_matrix_swept`'s block, which read this same stream;
        * ``entry.y`` is ``(n_ports, n_ports)``, ``n_ports`` the count
          `compute_port_solution` would give;
        * the solver's frequency is put back when the stream ends, is closed,
          or raises. Consuming two streams of one solver interleaved is not
          supported: each moves the solver's frequency as it goes.

        Lazy: nothing is solved until the first entry is asked for.
        """
        return self._port_solutions_swept(np.asarray(k_array, dtype=float))

    def compute_port_solution_swept(self, k_array):
        """One `PortSolution` per wavenumber, in `k_array` order (#252).

        The swept twin of `compute_port_solution`: `[i]` is what that method
        returns at `k_array[i]`, same port order, same column conventions,
        same opaque-`basis` rules (each entry's handle belongs to its own
        solve and to no other).

        This materialises every solution column of the whole sweep — for a
        large model that is `n_k · n_dof · n_ports` complex numbers. Callers
        that only want the admittances should use `compute_y_matrix_swept`,
        which streams the same core and keeps only the Y blocks.
        """
        return list(self._port_solutions_swept(np.asarray(k_array, dtype=float)))

    def compute_y_matrix_swept(self, k_array) -> np.ndarray:
        """Per-frequency Y matrices; returns `(n_k, n_ports, n_ports)`.

        `[i]` is `compute_y_matrix()` at `k_array[i]` — this is
        `compute_port_solution_swept`'s `y` field and nothing else, so the two
        cannot drift (#252). Streams the per-k core, so the solution columns
        never accumulate across the sweep.
        """
        k_array = np.asarray(k_array, dtype=float)
        n_p = self._port_count()
        out = np.zeros((k_array.shape[0], n_p, n_p), dtype=np.complex128)
        for i, sol in enumerate(self._port_solutions_swept(k_array)):
            out[i] = sol.y
        return out
