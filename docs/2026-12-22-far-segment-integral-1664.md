# Far field: the segment integral of the solved current (momwire#1664), 2026-12-22

## Summary

Every far field momwire printed (RP on the NEC-2 portal, the NEC-5 and NEC-4.2
slots' patterns, the buried transmitted pattern) summed one source per mesh
segment. That source was the TRAPEZOID moment: the mean of the segment's two
end-knot currents times its chord. It is the integral only of a current that
is linear inside the segment. bs2's current is a quadratic there, and
sinusoidal's is A + B sin ks + C cos ks, so at a coarse mesh the pattern
sat low, by about N⁻².

The far field now puts four Gauss–Legendre sources on each segment
(`_ElementCurrents.far_elements` in Python, `far_gauss_elements` in C++).
Each one is the solved current at its point, as the basis defines it, times
its weight and the chord. Summed through the far-field phase factor, that is
the segment integral ∫ I(s) e^{jk r̂·r(s)} ds. This is the default path, not
a feature: Steve's decision on the issue (12-18) was "go ahead: integrate the
solved current along each segment for the far field, with evidence that it
moves toward the converged answer. The pattern goldens move."

Where it applies:

- **bs2** (degree ≥ 2) and **sinusoidal** (and sinusoidal-Galerkin, which
  inherits it): the integral.
- **razor2p, bs1, pulse**: unchanged, bit for bit. Their current is linear
  inside a segment, so the trapezoid already is the integral;
  `far_elements` returns `element_currents`' `(mid, moment)` for them
  (`test_a_linear_current_keeps_the_trapezoid_bit_for_bit`).

Nothing else moves: impedance, currents, near fields (which already
resample, `NEAR_FIELD_SUBDIV = 8`), and the ground image and transmitted
factors, which act per source as before. In the regenerated goldens the only
lines that changed are pattern rows, AVERAGE POWER GAIN and the radiated
power read from the pattern.

## Oracles

### 1. Closed form of the solved current (`test_the_pattern_is_the_closed_form_integral_of_the_solved_current`)

The test fits each segment's current exactly from three samples of
`currents_at_knots`: a quadratic for bs2, {1, sin ku, cos ku} for
sinusoidal. A fourth sample checks that the current really has that shape.
The test then integrates the fit against e^{jαu} in closed form, with sinc
for the sinusoidal terms and a converged power series for uⁿ. No quadrature
reads the current. The deck is the 10 m dipole at 7 MHz with N = 11, both
upright and tilted.

| | integral vs closed form | trapezoid vs closed form |
|---|---|---|
| bs2 | 1.4e-15 / 1.9e-15 | 6.7e-3 / 6.5e-3 |
| sinusoidal | 7.1e-15 / 8.0e-15 | 6.5e-3 / 6.3e-3 |

(max |ΔE|/max|E| over θ = 10…90°, φ = 0, 40°.) Four Gauss points are exact
to round-off here: the phase over one segment of 0.023 λ is that smooth.

### 2. bs2's power identity (`test_bs2s_pattern_carries_the_input_power`)

bs2 is Galerkin. Its input power Re(V I*)/2 is exactly the power its current
radiates, so in free space the pattern of that current must average to unit
gain over the sphere (48 × 48 Gauss/uniform).

| deck | N | trapezoid avg gain − 1 | integral avg gain − 1 |
|---|---|---|---|
| dipole | 11 | −1.37e-2 | 5.0e-9 |
| dipole | 21 | −4.0e-3 | 5.0e-9 |
| dipole | 41 | −1.1e-3 | 5.0e-9 |
| bent wire | 11 | −8.1e-3 | 5.0e-9 |
| bent wire | 41 | −6.4e-4 | 5.0e-9 |

The 5e-9 is constant in N: it is the rounding of the constants. Sinusoidal
is point-matched and has no such identity, but its error still shrinks about
5×, from −1.6e-2 to −2.8e-3 at N = 11.

The corpus shows the same thing. Free-space RP decks' printed AVERAGE POWER
GAIN moves to 1 with the integral. On the NEC-5 seam:

| deck | trapezoid | integral |
|---|---|---|
| 0013 VHF ground plane | 0.979 | 0.9997 |
| 0035 five-element Yagi | 0.990 | 0.9998 |

On the NEC-4.2 bs2 slot, 0238 dipole goes from 0.9817 to 1.0002.

### 3. Convergence ladders (bs2's and sinusoidal's own fine-mesh limit)

The table gives the max |ΔG| in dB over θ = 10, 30, 50, 70, 90° (φ = 0)
against the same basis with the integral at the finest N. The script is
`scratch/1664-far-integral/ladder.py`.

| deck | N | bs2 trap | bs2 integral | sin trap | sin integral |
|---|---|---|---|---|---|
| 10 m dipole, 7 MHz, centre-fed (limit N = 321) | 11 | 0.0645 | 0.0005 | 0.0748 | 0.0125 |
| | 21 | 0.0183 | 0.0003 | 0.0209 | 0.0035 |
| | 41 | 0.0050 | 0.0002 | 0.0056 | 0.0010 |
| | 81 | 0.0014 | 0.0001 | 0.0016 | 0.0003 |
| half-wave dipole, a = 0.1 mm (limit 321) | 11 | 0.0869 | 0.0016 | 0.0942 | 0.0138 |
| | 41 | 0.0058 | 0.0005 | 0.0065 | 0.0012 |
| short dipole 0.05 λ (limit 161) | 11 | 0.0542 | 0.0000 | 0.0650 | 0.0121 |
| | 41 | 0.0043 | 0.0000 | 0.0050 | 0.0008 |
| 10 m vertical, end-fed first segment (limit 449) | 15 | 0.2376 | 0.0133 | 0.2107 | 0.0156 |
| | 29 | 0.1257 | 0.0069 | 0.0986 | 0.0155 |
| | 57 | 0.0673 | 0.0033 | 0.0431 | 0.0171 |
| | 113 | 0.0366 | 0.0015 | 0.0172 | 0.0148 |
| small loop, C = 0.1 λ, 1 segment / edge (limit 192) | 12 | 0.0467 | 0.0306 | 0.0497 | 0.0299 |
| | 48 | 0.0060 | 0.0063 | 0.0060 | 0.0063 |

- On every dipole the integral converges faster: 100× closer for bs2 at
  N = 11. For sinusoidal it is 5–6× closer; what is left is the current's own
  convergence.
- On the half-wave and short dipoles the bs2 limit sits 0.068 dB and
  0.014 dB from the ideal sinusoidal-current and Hertzian patterns. That is
  the real current's departure from the idealisation, and the same for both
  routes.
- **The loop is not helped.** Its current is nearly uniform, so the
  trapezoid is already close to the integral. What is left is the polygon's
  own mesh error, the same for both routes. The test suite does not claim a
  loop.
- **Sinusoidal on the end-fed vertical** plateaus at 0.015 dB from its N = 449
  value. The trapezoid's error shrinks toward that plateau too. It is the
  basis's end-feed convergence, not the readout.

### 4. Public NEC-2 black box (`test_the_nec42_sinusoidal_slot_prints_nec2cs_row`, `test_every_bs2_door_prints_the_converged_row`)

This is the issue's 10 m dipole with N = 11: total gain at θ = 10/30/50/70°.
nec2c 1.3.1's values are the ones recorded on the issue (2026-10-23).

| route | gain |
|---|---|
| NEC-4.2 slot, sinusoidal, before | −13.84 / −4.56 / −0.71 / +1.18 |
| NEC-4.2 slot, sinusoidal, **now** | **−13.78 / −4.50 / −0.65 / +1.24** |
| nec2c 1.3.1 | −13.78 / −4.50 / −0.65 / +1.24 |
| NEC-4.2 slot bs2 and the NEC-2 portal (bs2), now | −13.76 / −4.49 / −0.64 / +1.25 |
| NEC-5 slot bs2, before → now | −13.77 / −4.50 / −0.65 / +1.25 → −13.77 / −4.49 / −0.64 / +1.25 |
| nec2c 1.3.1 at N = 81 (converged) | −13.76 / −4.49 / −0.64 / +1.25 |

The sinusoidal lane now prints nec2c's row to the digit. nec2c solves the
same basis, so the 0.06 dB was momwire's readout. Every bs2 door prints
nec2c's converged row at N = 11. The nec2c rows are the witness recorded on
the issue on 2026-10-23; nec2c is a public NEC-2 code.

### 5. The whole RP corpus, before and after (Python slots)

Every deck with an RP card in `scripts/nightly/corpus.txt` (249 decks) was
rendered with the trapezoid and with the integral, through the Python slots,
at 185c0f8d (the same arithmetic, then behind a switch). 310 runs printed a pattern.
The others were refused by the slot (as today) or carry no pattern row. The
scripts are `scratch/1664-far-integral/corpus.py` and `summ.py`.

| slot | runs | moved | median ΔG at max | max ΔG at max | max ΔG any row |
|---|---|---|---|---|---|
| NEC-5, bs2 | 102 | 98 | 0.03 dB | 1.22 dB | 3.51 dB |
| NEC-4.2, bs2 | 104 | 101 | 0.06 dB | 3.81 dB | 6.39 dB |
| NEC-4.2, sinusoidal | 104 | 100 | 0.05 dB | 3.04 dB | 5.26 dB |

The NEC-5 seam moves less: it already cuts a knot feed into a node gap, so
its fed segments are already split. The largest moves are on these decks:

| deck | slot | max gain before → after | after vs 64-way resample |
|---|---|---|---|
| eznec_nec42/probes/p46_ga_arc (GA, 9 seg over 270°) | 4.2 bs2 | −0.96 → 2.85 | ≤ 0.01 dB |
| same | 4.2 sinusoidal | −0.45 → 2.59 | 0.00 |
| razor_printout_3a/two_current_sources_cancel_1563 | NEC-5 bs2 | 1.18 → 2.40 | ≤ 0.01 dB |
| eznec_ld5_1082/synthetic_ld5 (4 seg) | 4.2 bs2 | 1.20 → 1.61 | 0.00 |
| transmitted_mixed/m8_pattern (buried) | 4.2 bs2 | −2.31 → −1.93 | 0.00 |
| eznec/decks/0082 n4pc loop over ground | NEC-5 bs2 | 7.06 → 7.18 | 0.00 |

The resample column replaces `far_elements` with
`element_currents(subdiv=64)`: the same current, integrated by brute force.
Every outlier's new pattern is that integral to the printed digit. The
trapezoid is what was wrong on coarse decks, cancelling sources and buried
wires. Outside the pattern rows, only AVERAGE POWER GAIN and the radiated
power (read from the pattern) moved, on 13 + 22 + 22 runs.

## Pattern goldens: what moved

Regenerated with `scripts/golden_printouts.py` (both corpora). Before
regenerating, `--check` reported **24 of 108** NEC-5 goldens and **56 of 95**
stable-path goldens moved. Census by `scratch/1664-far-integral/golden_deltas.py`
over the 80 printouts: 28,844 pattern-row lines, 15 AVERAGE POWER GAIN lines,
15 radiated-power lines, and **no other line** (no stamp, no impedance, no
current). Per lane:

| lane | goldens | moved |
|---|---|---|
| golden_printouts/bs2 (NEC-5 seam) | 54 | 24 |
| golden_printouts/razor2p | 54 | **0** |
| stable nec4-bs2 | 36 | 24 |
| stable nec4-sinusoidal | 32 | 21 |
| stable nec4-sg | 4 | 4 |
| stable nec5-bs2 | 6 | 3 |
| stable nec5-sg | 12 | 4 |
| stable nec5-razor2p | 5 | **0** |

razor2p moves nowhere, as its linear current says it must. The largest moves (max |ΔTOTAL| on any row, and the pattern
maximum before → after, dB):

| golden | max row Δ | max gain |
|---|---|---|
| golden_printouts/bs2 eznec_gyrator_1134 Cardioidmodnec2 | 0.60 | 6.72 → 6.78 |
| golden_printouts/bs2 0027 cardioid with feed system | 0.35 | 8.15 → 8.21 |
| golden_printouts/bs2 eznec_load_probes_1110 0202 | 0.32 | 6.75 → 6.81 |
| golden_printouts/bs2 0032 cardioid | 0.31 | 8.18 → 8.24 |
| golden_printouts/bs2 0031 40 m four-square | 0.23 | 5.32 → 5.39 |
| stable nec5-bs2 0080 k5rp | 0.23 | 1.49 → 1.50 |
| stable nec4-bs2 stable_path_loops_2444 hexagon_fed_seg1 | 0.22 | 3.08 → 3.30 |
| stable nec4-bs2 / nec4-sinusoidal probes p1_junction | 0.15 / 0.13 | 1.55 → 1.68 / 1.44 → 1.56 |
| stable nec5-bs2 0084 n4pc loop | 0.15 | 7.38 → 7.50 |
| stable nec4-bs2 and nec4-sinusoidal 10 m dipole family (0223–0238, p2, p7) | 0.09 | +0.07 to +0.08 at max |

The 10 m dipole family moving +0.08 dB at its maximum on both NEC-4.2
lanes is the black box in oracle 4, deck by deck. The cardioid and
four-square arrays move most because their pattern is a near-cancellation
of several coarse elements, where a per-source error of 1e-2 is a row error
of tenths of a dB. The census lists every one of the 80.

## The end-fed bs2 deck the issue flagged

The issue measured that resampling moves bs2 about 0.2 dB away from NEC-5
at 15 segments on an end-fed vertical. The ladder shows that move is toward
bs2's own converged limit: the trapezoid is 0.24 dB from it and the
integral 0.013 dB. Under the working rule (bs2 is compared against its own
converged limit), that is the expected direction.

## Executables: parity

The C++ far-field readout does the same arithmetic. `far_gauss_elements`
(`_nec5_printout_core.cpp`) samples each basis' `CurrentSampler` at the same
four points with the same constants, and three call sites use it when the
engine reports `far_integrates`:

- the NEC-5 printout (nec5-bs2; nec5-razor2p reports false);
- the NEC-4.2 slot `pattern()` (nec42-bs2, nec42-sinusoidal);
- the NEC-2 portal's `PortalSolve::far_elements` (nec2c-sinusoidal).

Measured on Rocketlake (avx2), with the four no-Python executables built
from this branch:

| gate | result |
|---|---|
| `nec4_run_compare.py`, in-process C++ vs Python, sinusoidal, 64 corpus dirs | 841 printed, 0 mismatches |
| the same, bs2 | 839 printed, 0 mismatches |
| `test_standalone_nopython.py`, nec5-bs2 exe vs launcher | 123 passed, 8 skipped (razor2p-only) |
| `test_standalone_nec42.py`, nec42-sinusoidal exe vs launcher | 1282 passed, 6 skipped |
| `test_standalone_nec42.py`, nec42-bs2 exe vs launcher | 1277 passed, 11 skipped |
| `test_standalone_nec2c.py`, nec2c-sinusoidal exe vs launcher | 191 passed |
| nec5-bs2 exe vs launcher, every RP deck of the nightly corpus (line 2 and timing masked) | 198 of 198 byte-equal |

## Front ends

antennaknobs' own pattern (`MomwireEngine._segment_dipoles`) builds its own
trapezoid from `currents_at_knots` and never reads `far_elements`, so the
hosted app's pattern does not move with this change. The AK follow-up is to
read `sim.far_elements(coeffs)`.
