"""The public field-readout hook (`stevenmburns/momwire#251`).

`currents_at_knots()` already hands a consumer the solved current sampled on a
wire, but every field evaluator that has used it since then has had to bolt the
same two steps onto it: resample the mesh at a finer arc spacing than the solve
used, and difference the resulting element currents into the per-knot
continuity steps a scalar potential needs. Both steps read nothing but the
polylines, the resolved per-edge segment counts, and `currents_at_knots` — none
of which is family-specific — so they belong here once rather than twice, and
they belong in momwire rather than in each consumer's copy of the walk.

The mixin lands on the classes that define their own `currents_at_knots`:
`SinusoidalSolver`, `BSplineSolver`, and `RazorSolver` (momwire#309), each
with its own basis-specific readout. The other three public solvers
(`SinusoidalGalerkinSolver`, `HMatrixSolver`, `ArrayBlockSolver`) inherit
`currents_at_knots` from `SinusoidalSolver` or `BSplineSolver` and pick up
this mixin unchanged along with it.
"""

from __future__ import annotations

import numpy as np
from . import _mesh_walk

# The far field's sources on each mesh segment (`far_elements`, momwire#1664):
# the 4-point Gauss-Legendre rule on [0, 1], its points as fractions of the
# segment and its weights, written out so the executables' copy
# (`_nec5_printout_core.cpp`, FAR_GAUSS_T / FAR_GAUSS_W) is the same numbers
# (numpy's `leggauss(4)` mapped by t = (1 + x) / 2, w / 2). Exact for bs2's
# quadratic current without the phase factor; with it, the closed-form
# integral of the solved current to 1e-15 on the oracle decks
# (tests/test_far_segment_integral_1664.py).
FAR_GAUSS_T = (
    0.06943184420297371,
    0.33000947820757187,
    0.6699905217924281,
    0.9305681557970262,
)
FAR_GAUSS_W = (
    0.17392742256872679,
    0.3260725774312732,
    0.3260725774312732,
    0.17392742256872679,
)
FAR_GAUSS_POINTS = len(FAR_GAUSS_T)


class _ElementCurrents:
    """Mixin adding `element_currents()` to a solver family.

    Requires of the host class only `wires_polylines`, the post-`__init__`
    `n_per_edge_per_wire` (already normalised to one int per edge per wire),
    and a `currents_at_knots(coeffs, s_array=None)`.
    """

    def _caller_walk(self):
        """`(polylines, per_edge)` in the CALLER's wires, as every readout
        here walks them."""
        polylines, per_edge = self.wires_polylines, self.n_per_edge_per_wire
        dedup = getattr(self, "_wire_dedup", None)
        if dedup is not None:
            # A wire listed twice was solved once (momwire#1042): walk the
            # CALLER's wires, the dropped copy over its twin's knots (reversed
            # when it runs the other way), so `currents_at_knots` — which
            # answers in the caller's numbering, the copy at zero current —
            # lines up wire for wire.
            polylines = dedup.to_input(
                list(polylines), lambda r, v, rev: v[::-1] if rev else v
            )
            per_edge = dedup.to_input(
                list(per_edge), lambda r, v, rev: list(v)[::-1] if rev else v
            )
        return polylines, per_edge

    def _far_halved_caller(self):
        """Per CALLER wire, the indices of its mesh segments the far field
        integrates as two halves (momwire#1664): the segments the host's
        `_far_halved()` names on its solved wires (bspline's `feed_break`
        halves a fed segment and breaks the basis at its centre, so the
        current there has a slope kink), a dropped copy none (it carries no
        current). Empty everywhere for a host without the hook."""
        halved = getattr(self, "_far_halved", None)
        per_solved = halved() if halved is not None else None
        if not per_solved or not any(per_solved):
            return None
        dedup = getattr(self, "_wire_dedup", None)
        if dedup is not None:
            per_solved = dedup.to_input(list(per_solved), lambda r, v, rev: ())
        return per_solved

    def far_elements(self, coeffs, *, segment_mids=False):
        """`(mid, moment)`: the far-field sum's point sources (momwire#1664).

        A family whose current curves inside a segment (bs2 and the other
        degree >= 2 splines, sinusoidal and Sinusoidal-Galerkin: the host sets
        `_far_integrates`) carries `FAR_GAUSS_POINTS` sources per segment, at
        its Gauss-Legendre points, each the solved current there times its
        weight times the chord. Summed through the far-field phase factor that
        is the segment integral `∫ I(s) e^{jk r̂·r(s)} ds` of the current the
        solve found, read as the basis defines it. bs2's current is a
        quadratic inside each segment and sinusoidal's A + B sin ks + C cos
        ks, so the trapezoid moment (the mean of the two end-knot currents
        times the chord, which is the integral only of a LINEAR current)
        missed part of it at a coarse mesh, by ≈ N⁻²: 0.06 dB on an
        11-segment dipole.

        A segment the basis breaks inside (`feed_break`'s fed segment: a knot
        of multiplicity d at its centre, so the current is C0 with a slope
        kink there) is integrated as its two halves, the rule on each, so the
        sum stays the exact integral of a current smooth on each half.

        Every other family keeps the trapezoid: `element_currents(coeffs)`'s
        first two arrays, bit for bit. For razor2p and bs1 the current is
        linear between knots, so that IS its integral; pulse's expansion is
        piecewise constant, and the trapezoid is kept as its established
        readout.

        `segment_mids=True` adds a third array: per source, the midpoint of
        the mesh segment it lies on. NEC picks a cliff's medium per SEGMENT
        (`_far_readout._cliff_medium_2`), so the cliff mask reads that, not
        the source's own point.

        Only the far field reads these. The ground image and a buried
        element's transmitted factors act per source as before; the near
        fields keep `element_currents(subdiv=...)`.
        """
        if not getattr(self, "_far_integrates", False):
            mid, moment, _nodes, _delta = self.element_currents(coeffs)
            return (mid, moment, mid) if segment_mids else (mid, moment)
        coeffs = np.asarray(coeffs)
        if coeffs.ndim != 1:
            raise ValueError(
                "far_elements takes ONE solution vector; got coeffs with "
                f"shape {coeffs.shape}"
            )
        polylines, per_edge = self._caller_walk()
        knots, offs = _mesh_walk.wire_knots(polylines, per_edge, 1)
        arc = _mesh_walk.wire_arcs(knots, offs)
        lo, hi = _mesh_walk.interior_pairs(offs)
        t, w = np.array(FAR_GAUSS_T), np.array(FAR_GAUSS_W)
        n_wires = offs.size - 1
        seg_off = np.zeros(n_wires + 1, dtype=np.int64)
        np.cumsum(np.maximum(np.diff(offs) - 1, 0), out=seg_off[1:])
        # The pieces each segment is integrated over, as (segment, start,
        # width) in fractions of its chord: the whole segment, or its two
        # halves where the basis breaks at its centre. Segment-major, so
        # each wire's pieces stay contiguous and in arc order.
        n_seg = lo.size
        piece_seg = np.arange(n_seg)
        t0 = np.zeros(n_seg)
        dt = np.ones(n_seg)
        halved = self._far_halved_caller()
        if halved is not None:
            mark = np.zeros(n_seg, dtype=bool)
            for wi, segs in enumerate(halved):
                for q in segs:
                    mark[seg_off[wi] + int(q)] = True
            reps = np.where(mark, 2, 1)
            piece_seg = np.repeat(np.arange(n_seg), reps)
            first = np.r_[True, piece_seg[1:] != piece_seg[:-1]]
            t0 = np.where(first, 0.0, 0.5)
            dt = np.where(mark[piece_seg], 0.5, 1.0)
        tp = t0[:, None] + dt[:, None] * t[None, :]  # (n_piece, p)
        wp = dt[:, None] * w[None, :]
        k_lo = knots[lo][piece_seg]
        chord = (knots[hi] - knots[lo])[piece_seg]  # (n_piece, 3)
        seg_len = (arc[hi] - arc[lo])[piece_seg]
        # Each wire's Gauss points, in arc order: piece-major, point-minor.
        s = (arc[lo][piece_seg][:, None] + seg_len[:, None] * tp).ravel()
        p = FAR_GAUSS_POINTS
        piece_off = np.searchsorted(piece_seg, seg_off)
        currents = self.currents_at_knots(
            coeffs,
            [s[p * a : p * b] for a, b in zip(piece_off[:-1], piece_off[1:])],
        )
        if len(currents) != n_wires:
            raise ValueError(
                f"currents_at_knots answered {len(currents)} wires for {n_wires} walked"
            )
        cur = (
            np.concatenate([np.asarray(c) for c in currents])
            if currents
            else np.zeros(0, dtype=np.complex128)
        ).reshape(-1, p)
        if cur.shape[0] != chord.shape[0]:
            raise ValueError(
                f"currents_at_knots answered {cur.shape[0]} pieces for "
                f"{chord.shape[0]} walked"
            )
        mids = (k_lo[:, None, :] + chord[:, None, :] * tp[:, :, None]).reshape(-1, 3)
        moments = ((cur * wp)[:, :, None] * chord[:, None, :]).reshape(-1, 3)
        if not segment_mids:
            return mids, moments
        seg_mid = np.repeat((0.5 * (knots[hi] + knots[lo]))[piece_seg], p, axis=0)
        return mids, moments, seg_mid

    def element_currents(self, coeffs, subdiv: int = 1):
        """`(mid, moment, nodes, delta)` — the field evaluator's source terms.

        Walks the mesh as a chain of straight ELEMENTS (knot to knot) and
        returns, for the whole structure with every wire concatenated in
        `wires_polylines` order:

        `mid` : `(n_elem, 3)` float
            Element midpoints.
        `moment` : `(n_elem, 3)` complex
            The current moment `I·dl` of each element: the element's current
            (the mean of its two end-knot currents) times its vector length.
            These are the terms of the far-field sum.
        `nodes` : `(n_knots, 3)` float
            The knots themselves, `n_knots = n_elem + n_wires`.
        `delta` : `(n_knots,)` complex
            The current STEP across each knot — current arriving minus current
            leaving — which is the discrete continuity charge the near-field
            scalar potential is built from.

        Delta convention. A wire's two endpoint knots get the full current of
        their single adjacent element, because nothing carries current past a
        wire end. Two wires meeting at a junction therefore contribute one knot
        EACH at the same point, with the outflow of each; the knots are not
        merged and their steps are not summed here, because the sum is over
        coincident positions and every consumer of `delta` is already summing
        over positions. A wire's own steps telescope, so each wire's slice of
        `delta` sums to zero up to round-off.

        Subdivision. `subdiv=1` (the default) samples exactly the mesh the
        solve used. `subdiv=k` splits every mesh segment into `k` elements and
        resamples the solved current at the intermediate arc positions via
        `currents_at_knots(coeffs, s_array=...)`. The far field never needs it
        — every mesh segment is already electrically small and only the
        radiation-zone limit survives — but a near-field observer a metre from
        a half-metre segment resolves the current variation along it.

        `coeffs` is one solution vector in this family's own basis: a column of
        `compute_port_solution().coeffs` is a valid input, as is anything else
        `currents_at_knots` accepts. It must be 1-D — pass `sol.coeffs[:, j]`,
        not `sol.coeffs`.
        """
        subdiv = int(subdiv)
        if subdiv < 1:
            raise ValueError(f"subdiv must be >= 1, got {subdiv}")
        coeffs = np.asarray(coeffs)
        if coeffs.ndim != 1:
            raise ValueError(
                "element_currents takes ONE solution vector; got coeffs with "
                f"shape {coeffs.shape}. For a multi-port solution pass a single "
                "column, e.g. compute_port_solution().coeffs[:, j]."
            )

        polylines, per_edge = self._caller_walk()

        # The knot walk over every edge of every wire at once
        # (`_mesh_walk.wire_knots`, bit for bit the per-edge linspace walk).
        knots, offs = _mesh_walk.wire_knots(polylines, per_edge, subdiv)
        if subdiv == 1:
            # The mesh knots by name, so the sample positions are the
            # solver's own, bit for bit.
            currents = self.currents_at_knots(coeffs, None)
        else:
            # Arc measured along the CHORDS, matching how both families
            # accumulate `arc_at_knot` from the per-segment lengths.
            arc = _mesh_walk.wire_arcs(knots, offs)
            currents = self.currents_at_knots(
                coeffs, [arc[a:b] for a, b in zip(offs[:-1], offs[1:])]
            )
        if len(currents) != offs.size - 1:
            raise ValueError(
                f"currents_at_knots answered {len(currents)} wires for "
                f"{offs.size - 1} walked"
            )
        cur = (
            np.concatenate([np.asarray(c) for c in currents])
            if currents
            else np.zeros(0, dtype=np.complex128)
        )
        if cur.shape[0] != knots.shape[0]:
            raise ValueError(
                f"currents_at_knots answered {cur.shape[0]} knots for "
                f"{knots.shape[0]} walked"
            )
        # Per wire: element = mean of its two end knots, mid the same of the
        # knots, moment = element * chord, and the step at each knot (the
        # current arriving minus the current leaving, 0 past either end).
        lo, hi = _mesh_walk.interior_pairs(offs)
        element = 0.5 * (cur[hi] + cur[lo])
        mids = 0.5 * (knots[hi] + knots[lo])
        moments = element[:, None] * (knots[hi] - knots[lo])
        arriving = np.zeros(knots.shape[0], dtype=np.result_type(element, 0j))
        leaving = np.zeros(knots.shape[0], dtype=arriving.dtype)
        arriving[hi] = element
        leaving[lo] = element
        return mids, moments, knots, arriving - leaving
